"""完整解的共用設定（``full_solve.toml``）的唯讀載入（#2208）：收解上限的正本在這裡。

第四步正式重算、直解搜尋與舊替身建模都讀這一份，不各存一個數字。路徑必給
（``docs/decisions/config-loaders-keep-path-required.md``）；正式檔是 ``config_path("full_solve.toml")``。
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class FullSolveSettings(BaseModel):
    """凍結、拒收未登記欄位：建模選點那一類設定寫進來就報錯。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    full_solve_max_relative_residual: float = Field(strict=True, gt=0.0, lt=1.0)


def load_full_solve_settings(path: str | Path) -> FullSolveSettings:
    """讀 ``[full_solve]`` 一節；缺節、多出別的節或欄位不合就報錯。"""
    resolved = Path(path)
    with resolved.open("rb") as config_file:
        data = tomllib.load(config_file)
    if set(data) != {"full_solve"}:
        raise ValueError(f"{resolved} 必須有而且只有 [full_solve] 一節，讀到 {sorted(data)}")
    return FullSolveSettings(**data["full_solve"])
