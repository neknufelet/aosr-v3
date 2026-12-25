"""第三階段搜尋的工作紀錄（``job.json``）、寫檔的兩支，開不了時的兩種拒收，與開跑輸入的指紋；``gradient_jobs`` 原名轉出。"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gui.gradient_plan import SearchPlan
from aosr.gui.zone_design import DesignSettings
from aosr.materials.library import LibraryEntry, dump_user_library

JOB_VERSION: Final = "aosr.gui.gradient_job.v1"
StepKind = Literal["start", "resume", "endpoint"]


class NeedsSurrogate(ValueError):
    """這份切法還沒有替身；``slot`` 是該放的位置（1-6c 建好放進去）。"""

    def __init__(self, message: str, slot: Path) -> None:
        super().__init__(message)
        self.slot = slot


class JobBusy(ValueError):
    """有別的在算，這一件開不了。``card``：擋住的那一件就在要用的那張卡上才有，是那張卡的編號（0 起算）；
    沒有就是它佔了整台。``text``：照代號翻不出來的整句原因（例如每張卡都有人用），畫面照原文講。"""

    def __init__(self, job_id: str, card: int | None = None, text: str | None = None) -> None:
        whole = f"已經有一跑在算（{job_id}）：整台機器同時只跑一跑，等它做完或先停掉"
        super().__init__(text or (whole if card is None else f"卡 {card + 1} 正在跑別的搜尋（{job_id}），等它做完或先停掉"))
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
    第二份準備好的資料夾，送出後就拿掉；中途關站時留著，重開看得出第二份還沒送出。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    card: int = Field(ge=0)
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


class GradientJob(BaseModel):
    """``batch`` 起的四格只有兩張卡的電腦才會有（#2081），沒有時不寫進存檔：舊的紀錄照樣讀得到。

    ``batch`` 相同的是同一次（兩份不同起點）；沒有這一格的自己一組。``start_from`` 是每一面從哪種材料開始（顯示名）。
    ``started_with`` 是開跑那一刻網頁算的那三樣：命令列還沒寫 ``project.json`` 之前靠它比是不是同一個搜尋。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.gradient_job.v1"] = JOB_VERSION
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    created_at: float
    plan: SearchPlan
    surrogate: str
    steps: tuple[JobStep, ...] = ()
    batch: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", exclude_if=lambda value: value is None)
    start_from: dict[str, str] | None = Field(default=None, exclude_if=lambda value: value is None)
    not_opened: NotOpened | None = Field(default=None, exclude_if=lambda value: value is None)
    started_with: StartedWith | None = Field(default=None, exclude_if=lambda value: value is None)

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
