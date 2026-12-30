"""決賽那幾間換回使用者自己的牆與門窗、在驗證軸重算一次（#1966，老闆 2026-12-16 第 2 波第 2 題）。

只放在旁邊對照：真牆算出來最差、不可估或沒算成，那一間都照樣留在入選名單，名次與前緣只看統一空殼那一份。
"""
from __future__ import annotations

import errno
from collections.abc import Generator
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import StageOneResult, load_stage_one_result
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged
from aosr.search.stage_one_pareto import Axes, axes_text, stage_one_axes
from aosr.search.stage_one_trial import real_walls_scheme
from aosr.search.stage_one_worker import StageOneComputeFunction, StageOneTimedOut, check_stage_one_result
from aosr.search.store import SearchStore, refine_scheme_id
from aosr.search.worker import OwnFile

PREFIX = "refined-real-walls-"


class RealWallsCheck(BaseModel):
    """一間決賽房換回真牆的結果；沒有三項數字就一定寫明原因。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    state: Literal["pending", "scored", "unassessed", "failed"] = "pending"
    result_file: str
    axis_low: float | None = Field(default=None, ge=0.0)
    axis_mid: float | None = Field(default=None, ge=0.0)
    axis_seat: float | None = Field(default=None, ge=0.0)
    reason: str = ""
    seconds: float | None = None

    @model_validator(mode="after")
    def _numbers_or_reason(self) -> Self:
        filled = [value is not None for value in (self.axis_low, self.axis_mid, self.axis_seat)]
        if any(item != (self.state == "scored") for item in filled):
            raise ValueError("真牆重算：算出來才有三項數字，而且三項要齊")
        if (self.state in ("unassessed", "failed")) != bool(self.reason):
            raise ValueError("真牆重算：不可估或沒算成要寫原因，其餘不寫")
        return self

    @property
    def axes(self) -> Axes | None:
        if self.axis_low is None or self.axis_mid is None or self.axis_seat is None:
            return None
        return self.axis_low, self.axis_mid, self.axis_seat


def real_walls_result_path(store: SearchStore, number: int) -> Path:
    """真牆重算自己一個檔，不跟空殼那一份搶名字；方案檔與錯誤輸出照結果檔名排在旁邊。"""
    return store.refine_dir / f"{PREFIX}{store.refine_result_path(number).name}"


def pending_check(store: SearchStore, number: int) -> RealWallsCheck:
    return RealWallsCheck(result_file=real_walls_result_path(store, number).relative_to(store.path).as_posix())


def failed_check(store: SearchStore, number: int, error: Exception) -> RealWallsCheck:
    return RealWallsCheck(state="failed", result_file=pending_check(store, number).result_file,
                          reason=f"真牆重算沒算成：{error or type(error).__name__}")


def real_walls_job(store: SearchStore, number: int) -> CandidateJob:
    """決賽那一間換回真牆、在驗證軸（每 1 Hz 一點）重算的工作。"""
    real = real_walls_scheme(store, number)
    scheme = Scheme.model_validate(real.model_copy(update={
        "scheme_id": f"{refine_scheme_id(store.search_id, number)}-real-walls",
        "scene": real.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION})}).model_dump())
    return CandidateJob(number, scheme, real_walls_result_path(store, number))


def ruler_of(result: StageOneResult) -> str:
    """這份結果是用哪一把三項低頻尺量的；沒有三項尺的舊結果不能並列。"""
    if result.three_axis_settings is None:
        raise ComputeFailed("結果檔沒有三項低頻尺的設定")
    return result.three_axis_settings.fingerprint


def _ruler_versions(result: StageOneResult) -> tuple[str | None, str | None]:
    return (None if result.three_axis_evaluation is None else result.three_axis_evaluation.evaluator_version,
            None if result.three_axis is None else result.three_axis.score_version)


def _same_ruler(result: StageOneResult, shell: StageOneResult) -> None:
    """真牆要跟那一席的空殼驗證結果用同一把三項尺才能並列；兩邊的牆本來就不同，不比牆。"""
    if ruler_of(result) != ruler_of(shell):
        raise ComputeFailed("三項低頻尺的設定指紋跟這一席的空殼驗證結果不同，不能並列")
    if _ruler_versions(result) != _ruler_versions(shell):
        raise ComputeFailed("三項低頻尺的量測或分數版本跟這一席的空殼驗證結果不同，不能並列")


class LinkedResult(ComputeFailed):
    """結果檔是連結：內容是別的檔的，那一份隨時會變或消失。"""


def read_verified(store: SearchStore, job: CandidateJob, shell: StageOneResult, *, shown_only: bool = False) -> StageOneResult:
    """存檔要是這一間、這一份真牆方案、這個程式、同一把三項尺算的；對不上就不收。讀顯示、沿用、新算都走這一支，附近擺位也是。

    結果檔是連結就丟 :class:`LinkedResult`，由系統在打開的當下擋。``shown_only`` 只給不記帳的顯示用：每次都現讀現核、
    什麼都不存，連結指到的內容沒了當場就顯示讀不回，所以照舊看得到。"""
    try:
        result = load_stage_one_result(job.result_path if shown_only else OwnFile(job.result_path))
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise LinkedResult(f"「{job.result_path.name}」是連結，可能連到別間的檔，不讀") from error
        raise
    check_stage_one_result(result, job, store.search_id, store.identity)
    if result.low_frequency_axis != LowFrequencyAxis.VERIFICATION or result.scheme != job.scheme:
        raise ComputeFailed("真牆結果的驗證軸或方案跟工作不同")
    _same_ruler(result, shell)
    return result


def _checked(store: SearchStore, number: int, result: StageOneResult, seconds: float | None) -> RealWallsCheck:
    axes, blank = stage_one_axes(result), pending_check(store, number)
    if axes is None:
        assert result.three_axis is not None
        codes = "、".join(code.value for code in result.three_axis.reason_codes)
        return RealWallsCheck(state="unassessed", result_file=blank.result_file, reason=f"不可估：{codes}", seconds=seconds)
    return RealWallsCheck(state="scored", result_file=blank.result_file, axis_low=axes[0], axis_mid=axes[1],
                          axis_seat=axes[2], seconds=seconds)


def _no_links(store: SearchStore, job: CandidateJob) -> None:
    """要寫的三個檔名有一個是連結就不送算，免得白算一片。這裡只是先講；真正擋住誤讀誤寫的是打開檔案那一刻（:mod:`aosr.search.worker`）。"""
    for path in (job.result_path, store.scheme_path_for(job.result_path), store.stderr_path_for(job.result_path)):
        if path.is_symlink():
            raise ComputeFailed(f"「{path.name}」是連結，可能連到別間的檔，不算也不寫")


def run_real_walls(store: SearchStore, number: int, compute: StageOneComputeFunction, seconds: float | None,
                   shell: StageOneResult) -> RealWallsCheck:
    """已核對的存檔直接用（秒數沿用上次記的），壞掉、放錯、換了一把尺或缺席才重算。停止與程式換過照舊往外丟。
    結果檔是連結就不沿用也不送算：它可能連到別間的錯誤紀錄，現在讀得到、等一下就沒了。

    ``shell`` 是這一席已核對的空殼驗證結果。"""
    job = real_walls_job(store, number)
    try:
        return _checked(store, number, read_verified(store, job, shell), seconds)
    except LinkedResult:
        raise
    except (OSError, ValueError, ComputeFailed, IdentityChanged):
        pass
    _no_links(store, job)
    store.refine_dir.mkdir(exist_ok=True)
    results = compute((job,), store.settings.max_workers)
    try:
        returned = list(results)
    finally:
        if isinstance(results, Generator):
            results.close()
    if len(returned) != 1 or isinstance(returned[0], StageOneTimedOut) or returned[0].job != job:
        raise ComputeFailed("真牆重算沒有交回剛好這一題")
    if read_verified(store, job, shell) != returned[0].result:
        raise ComputeFailed("交回結果與存檔不同")
    return _checked(store, number, returned[0].result, returned[0].seconds)


def shown_real_walls(store: SearchStore, number: int, recorded: RealWallsCheck | None) -> RealWallsCheck | None:
    """要給人看之前重讀存檔；檔壞了、被換過或換了一把尺就照實說讀不回，不拿摘要記的舊數字或舊原因充數。"""
    from aosr.search.stage_one_refine_record import read_stage_one_refined_result  # 那一支的摘要型別要用這裡的，只能用到時才取

    if recorded is None or recorded.state not in ("scored", "unassessed"):
        return recorded
    try:
        result = read_verified(store, real_walls_job(store, number), read_stage_one_refined_result(store, number), shown_only=True)
        if _checked(store, number, result, recorded.seconds) != recorded:
            raise ValueError("存檔跟細算摘要記的三項不同（細算後被換過），要重跑細算")
    except (OSError, ValueError, KeyError, ComputeFailed, IdentityChanged) as error:
        return RealWallsCheck(state="failed", result_file=recorded.result_file, reason=f"真牆結果讀不回：{error}")
    return recorded


def real_walls_text(check: RealWallsCheck | None) -> str:
    """報告與清單同一句：三項數字，或沒有數字的原因。"""
    if check is None:
        return "不適用"
    return "尚未完成" if check.state == "pending" else axes_text(check.axes) if check.axes else "；".join(check.reason.splitlines())
