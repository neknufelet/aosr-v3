"""有限元素替身方程式（投影式降階）建模設定的唯讀載入（#561）。

路徑必給（``docs/decisions/config-loaders-keep-path-required.md``）；正式檔是
``config_path("fem_reduced.toml")``。這裡只有建模的選點與截斷設定，替身準不準的尺住精度契約登記簿。
完整解的收解上限（``full_solve_max_relative_residual``）正本在 ``full_solve.toml``（#2208），讀的時候補進同一個欄位，
舊讀者與已存的建模帳欄位不變。非長方形（切角）房間的預設停止殘差另住 ``[plan_room]`` 一節（#1503），只准比 ``[build]`` 那一格嚴。
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.full_solve import load_full_solve_settings
from aosr.config.paths import config_path

FULL_SOLVE_KEY = "full_solve_max_relative_residual"


class ReducedModelSettings(BaseModel):
    """起點、殘差貪婪補點、完整解殘差上限與截斷比例；凍結、拒收未登記欄位。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    initial_impedance_count: int = Field(strict=True, ge=1)
    initial_frequency_count: int = Field(strict=True, ge=1)
    candidates_per_round: int = Field(strict=True, ge=1)
    batch: int = Field(strict=True, ge=1)
    stop_residual: float = Field(gt=0.0, lt=1.0)
    max_full_solves: int = Field(strict=True, ge=1)
    full_solve_max_relative_residual: float = Field(gt=0.0, lt=1.0)
    svd_relative_cutoff: float = Field(gt=0.0, lt=1.0)
    greedy_seed: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def _batch_within_candidates(self) -> ReducedModelSettings:
        if self.batch > self.candidates_per_round:
            raise ValueError("batch 不能大於 candidates_per_round")
        return self


class PlanRoomSettings(BaseModel):
    """非長方形房間換掉的那幾格；凍結、拒收未登記欄位。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    stop_residual: float = Field(gt=0.0, lt=1.0)


def load_reduced_model_settings(path: str | Path, *, plan_room: bool = False) -> ReducedModelSettings:
    """讀 ``[build]`` 一節；缺節或欄位不合就報錯。

    ``plan_room`` 為真（方案是非長方形房間）時停止殘差換成 ``[plan_room]`` 那一格，其餘照 ``[build]``；
    那一節缺了、或那一格比 ``[build]`` 鬆就報錯（長方體不讀那一節，逐位不變）。
    """
    resolved = Path(path)
    with resolved.open("rb") as config_file:
        data = tomllib.load(config_file)
    try:
        section = data["build"]
    except KeyError as exc:
        raise ValueError(f"{resolved} 必須有 [build] 一節") from exc
    if FULL_SOLVE_KEY in section:
        raise ValueError(f"{resolved} 的 [build] 不准再寫 {FULL_SOLVE_KEY}：正本搬到 full_solve.toml，兩處都寫會各走各的")
    limit = load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual
    settings = ReducedModelSettings(**section, full_solve_max_relative_residual=limit)
    if not plan_room:
        return settings
    try:
        plan = PlanRoomSettings(**data["plan_room"])
    except KeyError as exc:
        raise ValueError(f"{resolved} 必須有 [plan_room] 一節（非長方形房間的預設停止殘差）") from exc
    if plan.stop_residual > settings.stop_residual:
        raise ValueError(f"{resolved} 的 [plan_room] 停止殘差 {plan.stop_residual:g} 不能比 [build] 的 "
                         f"{settings.stop_residual:g} 鬆：放寬替身建模要另外拍板")
    return settings.model_copy(update={"stop_residual": plan.stop_residual})
