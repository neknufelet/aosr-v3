"""第一階段細算摘要、原子保存與獨立讀回核對。"""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.reporting.stage_one_result import StageOneComparisonIdentity, StageOneResult, load_stage_one_result
from aosr.search.outer_status import OUTER_MESSAGES, OuterConclusion
from aosr.search.refine_run import _job
from aosr.search.run import ComputeFailed
from aosr.search.stage_one_nearby_record import NearbyPlacements
from aosr.search.stage_one_real_walls import RealWallsCheck
from aosr.search.stage_one_reflections_record import ReflectionDigest
from aosr.search.stage_one_selection_contract import FROZEN, StageOneSelection, big_peak
from aosr.search.stage_one_worker import check_stage_one_result
from aosr.search.store import SearchStore

PENDING_CHECK = "入選後檢查見下一段"
# 第一階段細算的三種收尾各對一個外圈結論；外圈快照只記第二階段的細算，細算重跑後要拿這張表核結論過期沒有。
REFINE_CONCLUSIONS: dict[str, Literal["complete", "refine_failed", "refine_interrupted"]] = {
    "done": "complete", "failed": "refine_failed", "interrupted": "refine_interrupted"}
STALE_CONCLUSION = "外圈結論：未判定（判定之後第一階段細算的狀態又變了）"


def stale_conclusion_lines(conclusion: OuterConclusion | None, refine_state: str | None) -> tuple[str, str] | None:
    """細算收尾推出來的外圈結論，細算之後重跑、失敗或讀不回就不再成立；網頁與命令列報告共用這一道核對（#895）。

    refine_state：第一階段細算摘要現在的狀態，沒有或讀不回給 None。過期回兩行（未判定、標已過期的先前結論），沒過期回 None。
    """
    if conclusion is None or conclusion not in REFINE_CONCLUSIONS.values():
        return None
    if refine_state is not None and REFINE_CONCLUSIONS.get(refine_state) == conclusion:
        return None
    return STALE_CONCLUSION, f"先前結論（已過期）：{OUTER_MESSAGES[conclusion]}"


class RefinedSeat(BaseModel):
    """單份驗證結果的狀態；對照保留數值但不佔重排名額。"""

    model_config = FROZEN
    trial_number: int
    result_file: str
    state: Literal["pending", "scored", "unassessed", "incomparable", "unreadable"] = "pending"
    reason: str = ""
    score: float | None = None  # 只有改成三項並排以前的摘要才有
    big_peak_db: float | None = None
    seconds: float | None = None
    refine_rank: int | None = None
    # 統一空殼在驗證軸的三項；層只在前 N 席之間分（對照不佔名次），真牆對照也只有前 N 席有（#1966）。
    axis_low: float | None = Field(default=None, exclude_if=lambda value: value is None)
    axis_mid: float | None = Field(default=None, exclude_if=lambda value: value is None)
    axis_seat: float | None = Field(default=None, exclude_if=lambda value: value is None)
    pareto_layer: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    pareto_front: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    real_walls: RealWallsCheck | None = Field(default=None, exclude_if=lambda value: value is None)
    # 兩份只提醒的附件（#1991）：同樣只有前 N 席有，不影響名次、分層與比較身分；以前的摘要沒有這兩格。
    nearby_placements: NearbyPlacements | None = Field(default=None, exclude_if=lambda value: value is None)
    early_reflections: ReflectionDigest | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def axes(self) -> tuple[float, float, float] | None:
        if self.axis_low is None or self.axis_mid is None or self.axis_seat is None:
            return None
        return self.axis_low, self.axis_mid, self.axis_seat


class StageOneRefineStatus(BaseModel):
    """可完整重建選席與接續；比較身分只屬於驗證軸。"""

    model_config = FROZEN
    selection: StageOneSelection
    results: tuple[RefinedSeat, ...]
    comparison_trial: int | None = None
    comparison_identity: StageOneComparisonIdentity | None = None
    state: Literal["selected", "done", "interrupted", "failed"]
    message: str


def write_atomic(path: Path, text: str) -> None:
    """同目錄暫存、同步後原子替換；失敗只清這次自己的暫存檔。細算摘要與決賽的旁掛附件共用。"""
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_stage_one_refine(store: SearchStore, status: StageOneRefineStatus) -> StageOneRefineStatus:
    write_atomic(store.path / "stage_one_refine.json", status.model_dump_json())
    return status


def read_stage_one_refined_result(store: SearchStore, number: int) -> StageOneResult:
    """細算自己的讀回入口：出處、驗證代號、軸、方案及搜尋快照都要相符。"""
    job = _job(store, number, readback=True)
    result = load_stage_one_result(job.result_path)
    check_stage_one_result(result, job, store.search_id, store.identity)
    if result.low_frequency_axis != LowFrequencyAxis.VERIFICATION or result.scheme != job.scheme:
        raise ComputeFailed("細算結果的驗證軸或方案跟工作不同")
    try:
        big_peak(result)
    except ValueError as error:
        raise ComputeFailed(f"細算結果的峰谷摘要壞了：{error}") from error
    return result
