"""音色平衡量法設定讀取、目標曲線與平滑依賴範圍；由原評估器原文拆出。"""
from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from aosr.config.quality_targets import (
    QualityPurpose,
    SettingEntry,
    TargetEntry,
    Unit,
    load_quality_targets,
)
from aosr.scoring.contract import FrequencyRange
from aosr.scoring.unit_contract import SETTING_UNITS, TIMBRE_TARGET_UNITS

_PREFIX: Final[str] = "timbre_balance."
_SETTING_NAMES: Final[tuple[str, ...]] = (
    "coverage_range_hz",
    "tilt_fit_range_hz",
    "ripple_range_hz",
    "feature_range_hz",
    "smoothing_width_octave_tilt",
    "smoothing_width_octave_ripple",
    "feature_min_width_octave",
    "min_points",
)
_TARGET_TILT_KEY: Final[str] = _PREFIX + "target_tilt_db_per_octave"
# 這個評估器讀的登記簿條目；吃逐座位音色的別類照它宣告依賴（#633），不另外手抄一份。
SETTING_KEYS: Final[tuple[str, ...]] = (
    *(_PREFIX + name for name in _SETTING_NAMES),
    _TARGET_TILT_KEY,
)
# 這兩格准填 0：起伏不平滑、窄峰不刪（票 #432）。
_MAY_BE_ZERO: Final[frozenset[str]] = frozenset(
    {"smoothing_width_octave_ripple", "feature_min_width_octave"}
)
_TARGET_TILT_UNIT: Final[Unit] = TIMBRE_TARGET_UNITS[_TARGET_TILT_KEY]
# 分數八度視窗邊界的捨入護欄：1/24 與 1/48 八度軸上視窗邊緣剛好落在格點，對數頻率的捨入
# 會讓同一個距離一側算進、一側算不進（視窗歪一格，平滑值就跳）。護欄只吸收機器捨入
# （epsilon，機器精度），不是品質門檻。
_WINDOW_ROUNDING_OCT: Final[float] = 64.0 * float(np.finfo(float).eps)

FloatArray = NDArray[np.float64]
_DependencyRanges = tuple[FrequencyRange, FrequencyRange, FrequencyRange]


class TargetCurve(BaseModel):
    """事先指定的目標曲線：flat（水平）或 sloped（對數頻率上的固定傾斜）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["flat", "sloped"]
    tilt_db_per_octave: float

    @model_validator(mode="after")
    def _kind_matches_tilt(self) -> Self:
        """flat 的傾斜必須是零、sloped 必須不是零；一條曲線只有一種寫法。"""
        if (self.kind == "flat") != (self.tilt_db_per_octave == 0.0):
            raise ValueError("flat 目標的傾斜必須為 0，sloped 目標的傾斜必須非 0")
        return self


class TimbreSettings(BaseModel):
    """評估這一次用到的登記簿條目，收成有名字的欄位；#558 起也供左右匹配共用。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    coverage_range_hz: tuple[float, float]
    tilt_fit_range_hz: tuple[float, float]
    ripple_range_hz: tuple[float, float]
    feature_range_hz: tuple[float, float]
    smoothing_width_octave_tilt: float
    smoothing_width_octave_ripple: float
    feature_min_width_octave: float
    min_points: int
    target: TargetCurve
    any_baseline: bool
    fingerprint: str


def _setting_entry(
    purpose: QualityPurpose, name: str, expected_unit: Unit
) -> SettingEntry:
    entry = purpose.entry(_PREFIX + name)
    if not isinstance(entry, SettingEntry):
        raise TypeError(f"{_PREFIX + name} 應該是量法設定（setting）")
    if entry.unit != expected_unit:
        raise ValueError(
            f"{entry.key} 單位應為 {expected_unit}，登記簿寫 {entry.unit}"
        )
    return entry


def _range_value(entry: SettingEntry) -> tuple[float, float]:
    value = entry.value
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{entry.key} 必須是兩個數的頻率範圍")
    lower, upper = float(value[0]), float(value[1])
    if not 0.0 < lower < upper:
        raise ValueError(f"{entry.key} 必須是遞增的正頻率範圍")
    return lower, upper


def _scalar_value(entry: SettingEntry | TargetEntry) -> float:
    value = entry.value
    if isinstance(value, tuple):
        raise ValueError(f"{entry.key} 必須是單一數值")
    return float(value)


def load_timbre_settings(
    path: str | Path, purpose_name: str, target: TargetCurve | None = None
) -> TimbreSettings:
    """讀登記簿裡 timbre_balance.* 那幾條；目標沒給才讀預設目標，也才算「用到」那一條。"""
    registry = load_quality_targets(path)
    purpose = registry.purpose(purpose_name)
    ranges = {
        name: _setting_entry(purpose, name, SETTING_UNITS[_PREFIX + name])
        for name in ("coverage_range_hz", "tilt_fit_range_hz", "ripple_range_hz", "feature_range_hz")
    }
    widths = {
        name: _setting_entry(purpose, name, SETTING_UNITS[_PREFIX + name])
        for name in (
            "smoothing_width_octave_tilt",
            "smoothing_width_octave_ripple",
            "feature_min_width_octave",
        )
    }
    min_points_entry = _setting_entry(
        purpose, "min_points", SETTING_UNITS[_PREFIX + "min_points"]
    )
    if not isinstance(min_points_entry.value, int) or min_points_entry.value < 2:
        raise ValueError(f"{min_points_entry.key} 必須是至少 2 的整數（兩點才定得出一條線）")
    used: list[SettingEntry | TargetEntry] = [*ranges.values(), *widths.values(), min_points_entry]
    if target is None:
        target_entry = purpose.entry(_TARGET_TILT_KEY)
        if not isinstance(target_entry, TargetEntry):
            raise TypeError("timbre_balance.target_tilt_db_per_octave 應該是目標（target）")
        if target_entry.unit != _TARGET_TILT_UNIT:
            raise ValueError(
                f"{target_entry.key} 單位應為 {_TARGET_TILT_UNIT}，"
                f"登記簿寫 {target_entry.unit}"
            )
        tilt = _scalar_value(target_entry)
        target = TargetCurve(kind="flat" if tilt == 0.0 else "sloped", tilt_db_per_octave=tilt)
        used.append(target_entry)
    for name, entry in widths.items():
        # 傾斜的平滑寬度必須為正（傾斜是對平滑後的走勢擬合）；起伏的平滑寬度與峰谷最小寬度准填 0
        # ＝看原始曲線、不刪窄峰（老闆 2026-09-22 拍，票 #432）。負的一律紅。
        floor = 0.0 if name in _MAY_BE_ZERO else None
        value = _scalar_value(entry)
        if value < 0.0 or (floor is None and value <= 0.0):
            raise ValueError(f"{entry.key} 必須為{'非負' if floor is not None else '正'}")
    return TimbreSettings(
        coverage_range_hz=_range_value(ranges["coverage_range_hz"]),
        tilt_fit_range_hz=_range_value(ranges["tilt_fit_range_hz"]),
        ripple_range_hz=_range_value(ranges["ripple_range_hz"]),
        feature_range_hz=_range_value(ranges["feature_range_hz"]),
        smoothing_width_octave_tilt=_scalar_value(widths["smoothing_width_octave_tilt"]),
        smoothing_width_octave_ripple=_scalar_value(widths["smoothing_width_octave_ripple"]),
        feature_min_width_octave=_scalar_value(widths["feature_min_width_octave"]),
        min_points=min_points_entry.value,
        target=target,
        any_baseline=any(entry.status == "baseline" for entry in used),
        fingerprint=registry.model_copy(update={"purposes": (purpose,)}).fingerprint,
    )


def _in_range(frequencies: FloatArray, bounds: tuple[float, float]) -> NDArray[np.bool_]:
    return (frequencies >= bounds[0]) & (frequencies <= bounds[1])


def _smoothing_half_width_octave(width_octave: float) -> float:
    """回平滑實際使用的半窗；捨入護欄只在這裡算一次，依賴範圍與平滑共用。

    不平滑（寬度 0）沒有視窗、也就沒有邊緣要護：半窗剛好是 0，依賴範圍等於計分範圍本身。
    否則護欄會把依賴上界推高一根頭髮，資料剛好量到計分上界（例如到 8000 Hz）就被判有缺。
    """
    if width_octave <= 0.0:
        return 0.0
    return 0.5 * width_octave + _WINDOW_ROUNDING_OCT


def _smoothing_factor(width_octave: float) -> float:
    """平滑視窗把計分範圍往外擴的倍數：2 的半窗（含捨入護欄）次方。下界除以它、上界乘以它；依賴範圍
    （:func:`_dependency_ranges`）與結果頁的下緣（:func:`smoothed_lower_edge_hz`）共用這一條，不各寫一次（#1468 結果頁線審查第 3 條）。"""
    return float(2.0 ** _smoothing_half_width_octave(width_octave))


def smoothed_lower_edge_hz(purpose: QualityPurpose, lower_hz: float, width_name: str) -> float:
    """計分範圍下界 ``lower_hz`` 經平滑視窗往低頻外擴後，音色實際讀到的下緣（Hz）。

    平滑寬度讀登記簿 ``timbre_balance.<width_name>``（單位八度）；外擴倍數跟 :func:`_dependency_ranges` 共用 :func:`_smoothing_factor`
    （半窗含捨入護欄）。給結果頁標記「含界線以下」用（src/aosr/gui/reference_only.py），不在畫面那一支再抄一次（#1523-r1）。
    """
    width = _scalar_value(
        _setting_entry(purpose, width_name, SETTING_UNITS[_PREFIX + width_name])
    )
    return lower_hz / float(_smoothing_factor(width))


def _smoothing_dependency_range(bounds: FrequencyRange, width_octave: float) -> FrequencyRange:
    factor = _smoothing_factor(width_octave)
    return bounds[0] / factor, bounds[1] * factor


def _dependency_ranges(settings: TimbreSettings) -> _DependencyRanges:
    """從本次登記設定現算傾斜與起伏各自真正讀到的頻率範圍。

    #558：判定分三段——傾斜依賴、起伏直接範圍外擴、峰谷依賴；起伏酬載另記含擬線依賴的外包。
    """

    return (
        _smoothing_dependency_range(settings.tilt_fit_range_hz, settings.smoothing_width_octave_tilt),
        _smoothing_dependency_range(settings.ripple_range_hz, settings.smoothing_width_octave_ripple),
        _smoothing_dependency_range(settings.feature_range_hz, settings.smoothing_width_octave_ripple),
    )
