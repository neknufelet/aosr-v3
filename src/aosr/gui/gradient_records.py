"""第三階段搜尋的工作紀錄（``job.json``）、寫檔的兩支，與開不了時的兩種拒收；``gradient_jobs`` 原名轉出。"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.gui.gradient_plan import SearchPlan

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
    """同一次按下去的兩份裡沒開起來的那一份（#2081）：它的資料夾已經清掉，原因記在開成的那一份。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    card: int = Field(ge=0)
    start_from: dict[str, str]
    detail: str


class GradientJob(BaseModel):
    """``batch``、``start_from``、``not_opened`` 只有指定了卡的搜尋才有（#2081），沒有時不寫進存檔：舊的紀錄照樣讀得到。

    ``batch`` 相同的是同一次（兩份不同起點）；沒有這一格的自己一組。``start_from`` 是每一面從哪種材料開始（顯示名）。"""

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

    @property
    def group(self) -> str:
        return self.batch or self.job_id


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
