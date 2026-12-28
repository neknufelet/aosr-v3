"""第三階段搜尋的工作紀錄（``job.json``）、寫檔的兩支，開不了時的兩種拒收，與開跑輸入的指紋；``gradient_jobs`` 原名轉出。

工作紀錄有兩版（#2208）：v1 是舊替身流程寫的，只准讀；v2 是直解寫的，沒有替身那一格，另外綁開跑輸入的版本與分派
（:func:`dispatch_fingerprint`：哪一份方案、哪個起點、哪張卡、跟誰同一次），事後改掉任一樣就讀不回來。
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, model_validator

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gradient import folder_files
from aosr.gui.gradient_cards import ActionRefused
from aosr.gui.gradient_plan import DirectPlan, SearchPlan
from aosr.gui.zone_design import DesignSettings
from aosr.materials.library import LibraryEntry, dump_user_library

JOB_VERSION: Final = "aosr.gui.gradient_job.v1"
DIRECT_JOB_VERSION: Final = "aosr.gui.gradient_job.v2"
StepKind = Literal["start", "resume", "endpoint"]


class ReadOnlyJob(ActionRefused):
    """這一份工作只准看：舊流程的、新舊混在一起的、或認不出的（#2208）。丟出來之前什麼檔都沒寫。"""


def job_admitted(directory: Path) -> bool:
    """這一份工作准不准動；只讀。"""
    return folder_files.admits(folder_files.job_standing(directory))


def refuse_read_only(directory: Path, *, new: bool = False) -> None:
    """要在這一份工作裡寫任何東西之前叫：不准動就丟 :class:`ReadOnlyJob`。``new``：還沒寫下任何紀錄的新資料夾也准。"""
    standing = folder_files.job_standing(directory)
    if not folder_files.admits(standing) and not (new and standing == "missing"):
        raise ReadOnlyJob(str(folder_files.ReadOnlyFolder(standing)))


def refuse_old_writer(version: str) -> None:
    """要寫出去的工作紀錄必須是直解那一版；舊版不再寫新的（舊的開跑、接續、終點都在這裡停下）。"""
    try:
        folder_files.require_writable_version("job", version)
    except folder_files.ReadOnlyFolder as refused:
        raise ReadOnlyJob(str(refused)) from refused


class NeedsSurrogate(ValueError):
    """這份切法還沒有替身；``slot`` 是該放的位置（1-6c 建好放進去）。"""

    def __init__(self, message: str, slot: Path) -> None:
        super().__init__(message)
        self.slot = slot


class JobBusy(ValueError):
    """有別的在算，這一件開不了。``card``：擋住的那一件就在要用的那張卡上才有，是那張卡的編號（0 起算）；
    沒有就是它佔了整台。``text``：另外寫好的整句原因（例如每張卡都有人用）。那一句會印在畫面上，不寫工作代號與服務名；
    是哪一件另外放在 ``job_id``。"""

    def __init__(self, job_id: str, card: int | None = None, text: str | None = None) -> None:
        whole = "已經有一跑在算，整台機器同時只跑一跑，等它做完或先停掉"
        super().__init__(text or (whole if card is None else f"卡 {card + 1} 正在跑別的搜尋，等它做完或先停掉"))
        self.job_id, self.card, self.text = job_id, card, text

    def extra(self) -> dict[str, object]:
        """回覆裡除了 ``error`` 之外的那幾格。"""
        return {"busy": self.job_id, **({} if self.card is None else {"busy_card": self.card}),
                **({} if self.text is None else {"busy_text": self.text})}


class JobStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: StepKind
    unit: str = Field(min_length=1)
    launched_at: float
    argv: tuple[str, ...]
    stop_requested: bool = False


class NotOpened(BaseModel):
    """同一次的兩份裡沒開起來的那一份（#2081），記在另一份上。``job_id`` 只有「還沒送出」才有：送第一份之前先記下
    第二份準備好的資料夾，送出後就拿掉；中途關站時留著，重開看得出第二份還沒送出。``card``：沒指定卡的是 None。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    card: int | None = Field(ge=0)
    start_from: dict[str, str]
    detail: str
    job_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", exclude_if=lambda value: value is None)


class StartedWith(BaseModel):
    """這一跑用的三樣：替身摘要、計算程式指紋、完整設定指紋（命令列也各記一格在 ``project.json``）。同樣輸入、三樣也相同，
    再跑才會得到一樣的結果。替身摘要讀不到、設定接不上材料時是 None。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    surrogate: str | None
    program: str
    settings: str | None


def dispatch_fingerprint(*, input_version: str, scheme_id: str, plan: DirectPlan, batch: str | None,
                         start_from: dict[str, str] | None) -> str:
    """直解工作的分派指紋：開跑輸入那一版，加上這一份真的怎麼分（方案、整份搜尋參數含卡號與起點、同一次的代號）。"""
    content = json.dumps({"input_version": input_version, "scheme_id": scheme_id, "plan": plan.model_dump(mode="json"),
                          "batch": batch, "start_from": start_from}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class GradientJob(BaseModel):
    """``batch`` 起的四格只有兩張卡的電腦才會有（#2081），沒有時不寫進存檔：舊的紀錄照樣讀得到。

    ``batch`` 相同的是同一次（兩份不同起點）；沒有這一格的自己一組。``start_from`` 是每一面從哪種材料開始（顯示名）。
    ``started_with`` 是開跑那一刻網頁算的那三樣：命令列還沒寫 ``project.json`` 之前靠它比是不是同一個搜尋。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.gradient_job.v2", "aosr.gui.gradient_job.v1"] = JOB_VERSION
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    created_at: float
    plan: SerializeAsAny[SearchPlan]
    surrogate: str | None = Field(default=None, exclude_if=lambda value: value is None)
    input_version: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    dispatch: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None)
    steps: tuple[JobStep, ...] = ()
    batch: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", exclude_if=lambda value: value is None)
    start_from: dict[str, str] | None = Field(default=None, exclude_if=lambda value: value is None)
    not_opened: NotOpened | None = Field(default=None, exclude_if=lambda value: value is None)
    started_with: StartedWith | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def _plan_by_version(cls, value: object) -> object:
        """先看版本再決定用哪一種格式讀搜尋參數：v2 只交給直解的格式，舊的不會被當成新的收下。"""
        if isinstance(value, dict) and value.get("schema_version") == DIRECT_JOB_VERSION and isinstance(value.get("plan"), dict):
            return {**value, "plan": DirectPlan.model_validate_json(json.dumps(value["plan"]))}
        return value

    @model_validator(mode="after")
    def _version_matches_content(self) -> Self:
        bound = (self.input_version, self.dispatch)
        if self.schema_version == JOB_VERSION:
            if self.surrogate is None or isinstance(self.plan, DirectPlan) or any(item is not None for item in bound):
                raise ValueError("舊版工作紀錄要記替身的位置，不可帶直解的格子")
            return self
        if self.surrogate is not None or not isinstance(self.plan, DirectPlan) or self.input_version is None:
            raise ValueError("直解的工作紀錄要記開跑輸入的版本，不可帶替身的位置或舊的搜尋參數")
        if self.dispatch != dispatch_fingerprint(input_version=self.input_version, scheme_id=self.scheme_id, plan=self.plan,
                                                 batch=self.batch, start_from=self.start_from):
            raise ValueError("直解工作紀錄的分派跟它記的指紋對不上")
        return self

    @property
    def group(self) -> str:
        return self.batch or self.job_id

    def with_stop(self, units: Collection[str]) -> GradientJob:
        """這幾步記成「要停」，其餘不動。"""
        steps = tuple(step.model_copy(update={"stop_requested": True}) if step.unit in units else step for step in self.steps)
        return self.model_copy(update={"steps": steps})


def input_version(text: str, design: DesignSettings | None, entries: tuple[LibraryEntry, ...],
                  settings: MaterialGradientSettings) -> str:
    """開跑輸入這一版的指紋，預覽與開跑之間有沒有被改存就比這一格。點的前面是方案快照、設計設定（沒有就空字串）與使用者材料庫
    （有才放；別的分頁收窄了材料的可調範圍，開跑就搜另一組範圍，逐塊審主線第一步 #7）的 SHA-256；後面是搜尋設定檔的指紋
    （只改厚度、空腔的數字一樣搜另一組，#2102；只改註解不算）。"""
    parts = [text, None if design is None else design.model_dump_json(), *((dump_user_library(entries),) if entries else ())]
    payload = json.dumps(parts, ensure_ascii=False)
    return f"{hashlib.sha256(payload.encode('utf-8')).hexdigest()}.{settings.full_fingerprint}"


def only_settings_changed(before: str, now: str | None) -> bool:
    """兩版 :func:`input_version` 只差搜尋設定檔。"""
    return now is not None and before != now and before.partition(".")[0] == now.partition(".")[0]


@contextmanager
def editing(directory: Path) -> Iterator[None]:
    """讀、改、寫一份工作紀錄的那一小段：鎖工作資料夾本身，別的網頁行程也排得到（#2095）。不可以巢狀。"""
    handle = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_snapshot_atomic(path: Path, text: str) -> None:
    """方案快照照位元組寫：不論哪個平台都不轉換行，網頁存的方案原樣進快照（命令列記的 scheme_sha256 對得回原檔）。"""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(text.encode("utf-8"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
