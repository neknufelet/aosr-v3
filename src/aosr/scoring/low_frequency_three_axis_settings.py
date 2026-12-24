"""三項低頻尺的登記簿讀法（票 #1977）：第一階段那一段、鍵前綴 ``low_frequency_three_axis.``；程式裡不寫任何頻率、比例或權重。

指紋只雜湊自己讀的這幾格（照 ``stage_one_score``），第二階段低頻頻響類存的就是它。整份登記簿的指紋不收這一段，
第三階段目標指紋收它（``gradient_objective_settings``，#2142 起搜尋讀同一把尺）：改這把尺，舊的材料搜尋不能接續。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final, get_args

from aosr.config.quality_targets import EntryStatus, QualityPurpose, QualityTargets, SettingEntry, TargetEntry, Unit
from aosr.scoring.cost_shapes import target, weight_table
from aosr.scoring.low_frequency_three_axis_contract import (
    AXIS_COMPONENTS,
    THREE_AXIS_SCORE_VERSION,
    AxisName,
    ComponentName,
    ThreeAxisMeasureSettings,
)

PREFIX: Final = "low_frequency_three_axis."
SUM_WEIGHTS_KEY: Final[str] = PREFIX + "sum3_weights"
# 量法設定的欄名（就是鍵的尾巴）與單位。
_MEASURE_UNITS: Final[dict[str, Unit]] = {
    "line_fit_range_hz": "Hz", "low_band_hz": "Hz", "mid_band_hz": "Hz", "bass_range_hz": "Hz",
    "bass_reference_range_hz": "Hz", "seat_range_hz": "Hz", "smoothing_width_octave": "oct", "trim_per_end": "1",
}
_COMPONENTS: Final[tuple[ComponentName, ...]] = get_args(ComponentName)
_AXES: Final[tuple[AxisName, ...]] = tuple(AXIS_COMPONENTS)
SETTING_KEYS: Final[tuple[str, ...]] = (
    *(PREFIX + name for name in (*_MEASURE_UNITS, *_COMPONENTS)), *(f"{PREFIX}{axis}_weights" for axis in _AXES), SUM_WEIGHTS_KEY,
)


@dataclass(frozen=True)
class ThreeAxisSettings:
    """怎麼量、每個細項的目標與權重、三軸相加的權重；``status`` 是讀到的格子裡最低的狀態。"""

    purpose: str
    measure: ThreeAxisMeasureSettings
    targets: tuple[tuple[ComponentName, TargetEntry], ...]
    weights: tuple[tuple[ComponentName, float], ...]
    axis_weights: tuple[tuple[AxisName, float], ...]
    status: EntryStatus
    fingerprint: str

    def __post_init__(self) -> None:
        if tuple(name for name, _ in self.targets) != _COMPONENTS or tuple(name for name, _ in self.weights) != _COMPONENTS:
            raise ValueError(f"三項低頻尺的目標與權重必須剛好是 {list(_COMPONENTS)} 各一次")
        # 指紋收單位與鍵，但存檔只留指紋字串、算不回來，所以存下的每一格自己要對得上；只看名字，不查現行登記簿。
        if any(entry.unit != "dB" for _, entry in self.targets):
            raise ValueError("三項低頻尺每個細項目標的單位必須是 dB")
        if any(entry.key != PREFIX + name for name, entry in self.targets):
            raise ValueError(f"三項低頻尺每個細項目標的鍵必須是 {PREFIX} 加上那一項自己的名字")
        if any(entry.cost_shape != "less_is_better" for _, entry in self.targets):
            raise ValueError("三項低頻尺每個細項的代價形狀都必須是 less_is_better")
        if len({entry.worse_reference for _, entry in self.targets}) != 1:
            raise ValueError("三項低頻尺各細項的較差參考必須相等：不相等時權重的比例就不是登記的那個比例")

    def target(self, name: ComponentName) -> TargetEntry:
        return dict(self.targets)[name]

    def weight(self, name: ComponentName) -> float:
        return dict(self.weights)[name]

    def axis_weight(self, name: AxisName) -> float:
        return dict(self.axis_weights)[name]


def three_axis_settings(registry: QualityTargets, purpose_name: str) -> ThreeAxisSettings:
    """讀這個用途的第一階段那一段。"""
    return three_axis_settings_from_section(registry.stage_one(purpose_name))


def _measure_entry(section: QualityPurpose, name: str, unit: Unit) -> SettingEntry:
    entry = section.entry(PREFIX + name)
    if not isinstance(entry, SettingEntry):
        raise TypeError(f"{entry.key} 不是量法設定")
    if entry.unit != unit:
        raise ValueError(f"{entry.key} 單位應為 {unit}，登記簿寫 {entry.unit}")
    return entry


def _weights(section: QualityPurpose, key: str, names: tuple[str, ...]) -> dict[str, tuple[float, EntryStatus]]:
    rows = {item.name: (float(item.value), item.status) for item in weight_table(section, key).item}
    if set(rows) != set(names):
        raise ValueError(f"{key} 的分項必須剛好是 {sorted(names)}，登記簿寫 {sorted(rows)}")
    return rows


def three_axis_settings_from_section(section: QualityPurpose) -> ThreeAxisSettings:
    """從已取出的第一階段那一段讀；少一格就點名報錯，不補零、不給預設。"""
    present = {entry.key for entry in section.entries}
    missing = [key for key in SETTING_KEYS if key not in present]
    if missing:
        raise ValueError(f"評分設定缺這一格：{'、'.join(missing)}（用途 {section.name} 的第一階段那一段）")
    measured = {name: _measure_entry(section, name, unit) for name, unit in _MEASURE_UNITS.items()}
    targets = tuple((name, target(section, PREFIX + name, "dB")) for name in _COMPONENTS)
    rows: dict[str, tuple[float, EntryStatus]] = {}
    for axis, names in AXIS_COMPONENTS.items():
        rows |= _weights(section, f"{PREFIX}{axis}_weights", names)
    sums = _weights(section, SUM_WEIGHTS_KEY, _AXES)
    statuses = {entry.status for entry in measured.values()} | {entry.status for _, entry in targets}
    statuses |= {status for _, status in (*rows.values(), *sums.values())}
    canonical = json.dumps({
        "score_version": THREE_AXIS_SCORE_VERSION,
        "measure": {name: [entry.value, entry.unit, entry.status] for name, entry in measured.items()},
        "targets": {name: [entry.value, entry.unit, entry.cost_shape, entry.worse_reference, entry.status]
                    for name, entry in targets},
        "weights": rows, "sum3_weights": sums,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ThreeAxisSettings(
        purpose=section.name,
        measure=ThreeAxisMeasureSettings.model_validate({name: entry.value for name, entry in measured.items()}),
        targets=targets, weights=tuple((name, rows[name][0]) for name in _COMPONENTS),
        axis_weights=tuple((axis, sums[axis][0]) for axis in _AXES),
        status="baseline" if "baseline" in statuses else "calibrated",
        fingerprint=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
