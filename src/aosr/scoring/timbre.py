"""音色平衡第一層評估器（票 #345）：只量、不打分。

吃一份「候選 × 喇叭 × 接收點」的細軸總能量曲線，照票上拍板的五格量法回三件事：
整體傾斜、扣掉傾斜擬合線之後的局部起伏（均方根與峰谷完整清單）、對指定目標曲線的偏差。
輸出照 :mod:`aosr.scoring.contract` 的凍結契約回一條 ``CategoryEvaluation``（類別評估），
狀態只會是 measured（已量未算代價）或 unavailable（不可估），不回總分、不算代價。

三個分支（傾斜、起伏、對目標偏差）各自從原始能量另起，不共用平滑過的中間結果；
入口只在本模組內除掉共同音量（相對量），不回寫輸入。所有範圍、平滑寬度、最小寬度、
最少點數與預設目標都從品質登記簿讀，這裡不寫任何 dB 或八度數字。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies, octave_cells_in_range
from aosr.config.quality_targets import (
    QualityPurpose,
    SettingEntry,
    TargetEntry,
    Unit,
    load_quality_targets,
)
from aosr.physics.report_io import ReportOutput
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION,
    CategoryEvaluation,
    EvaluationState,
    Feature,
    Flag,
    FrequencyRange,
    InputProvenance,
    ModelValidationFrequencyRange,
    ModelValidationStatus,
    QualityCategory,
    RawQuantity,
    ReasonCode,
    TimbrePayload,
)
from aosr.scoring.placement import Placement, point_placement
from aosr.physics.report_source import SourceModelSection
from aosr.scoring.source_model_identity import source_model_fingerprint, timbre_directivity_flags
from aosr.scoring.furniture_model_state import furniture_model_state
from aosr.scoring.unit_contract import SETTING_UNITS, TIMBRE_TARGET_UNITS


TIMBRE_EVALUATOR_VERSION: Final[str] = "aosr.scoring.timbre.v13"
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


class TimbreInput(BaseModel):
    """一份候選 × 喇叭 × 接收點的細軸總能量；原始資料保留共同基準，不在入口扣平均。

    ``total_energy`` 准收非有限值與非正值——那是評估器要回「不可估」的情形，
    不在建構時就把證據擋掉；頻率軸、聲源與接收點座標則必須有限。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=True)

    candidate_id: str = Field(min_length=1)
    source_model: SourceModelSection
    scene_fingerprint: str = Field(
        min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$"
    )
    speaker_id: str = Field(min_length=1)
    receiver_id: str = Field(min_length=1)
    source_position_m: tuple[float, float, float]
    receiver_position_m: tuple[float, float, float]
    frequencies_hz: tuple[float, ...] = Field(min_length=2)
    total_energy: tuple[float, ...]
    # 報表頂欄宣告的低頻軸身分（#943）：有給才逐點核對；直接呼叫評估器、沒有宣告時留 None。
    low_frequency_axis: LowFrequencyAxis | None = None
    source_reference: str = Field(min_length=1)
    report_flags: tuple[Flag, ...]
    model_validation_status: ModelValidationStatus
    model_validation_frequency_range_hz: ModelValidationFrequencyRange
    provenance: InputProvenance

    @model_validator(mode="after")
    def _capability_range_matches_status(self) -> Self:
        unchecked = self.model_validation_status is ModelValidationStatus.UNCHECKED
        if unchecked != (not self.model_validation_frequency_range_hz):
            raise ValueError("能力範圍是空的若且唯若狀態是 unchecked")
        return self

    @model_validator(mode="after")
    def _axis_is_finite_and_ascending(self) -> Self:
        """頻率軸要有限、為正、嚴格遞增，而且與能量等長；座標要有限。"""
        if len(self.total_energy) != len(self.frequencies_hz):
            raise ValueError("total_energy 必須與 frequencies_hz 等長")
        for name, position in (
            ("source_position_m", self.source_position_m),
            ("receiver_position_m", self.receiver_position_m),
        ):
            if not all(math.isfinite(value) for value in position):
                raise ValueError(f"{name} 必須是有限值")
        axis = self.frequencies_hz
        if not all(math.isfinite(value) and value > 0.0 for value in axis):
            raise ValueError("frequencies_hz 必須是有限的正頻率")
        if any(upper <= lower for lower, upper in zip(axis, axis[1:], strict=False)):
            raise ValueError("frequencies_hz 必須嚴格遞增")
        return self

    @property
    def placement(self) -> Placement:
        """這份單點輸入的真實代號與座標表。"""
        return point_placement(
            self.speaker_id,
            self.source_position_m,
            self.receiver_id,
            self.receiver_position_m,
        )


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


def timbre_input_from_report(
    report: ReportOutput,
    *,
    candidate_id: str,
    speaker_id: str,
    receiver_id: str,
    source_reference: str,
    provenance: InputProvenance,
) -> TimbreInput:
    """從報表收場景、聲源與接收點座標、細軸頻率、總能量與能力宣告。

    候選、喇叭與接收點代號仍由呼叫端負責真實；場景指紋、聲源與接收點座標只認報表
    ``scene``，不開呼叫端覆寫口。聲源基準與出身仍由呼叫端給，不猜、不填零、不寫
    unknown。``report_flags`` 的家具近似只讀路徑表表頭；沒有路徑表視為沒有家具是安全的，
    因為產品編排 ``evaluation.build_pair_window`` 遇到沒有路徑表會丟錯。能力狀態與範圍只從
    報表拿；頂欄宣告的低頻軸身分也一起帶進輸入，讓缺段判定能對它逐點核對（#943）。
    聲源模型整節從 scene 抄入，指紋與旗標由評估器同源計算。只讀，不改報表。
    """
    if report.points is None:
        raise ValueError("報表沒有細軸逐點表（產生報表時沒開 --points），收不到音色曲線")
    return TimbreInput(
        candidate_id=candidate_id,
        scene_fingerprint=report.scene.scene_fingerprint,
        source_model=report.scene.source_model,
        speaker_id=speaker_id,
        receiver_id=receiver_id,
        source_position_m=(
            report.scene.source_m.x,
            report.scene.source_m.y,
            report.scene.source_m.z,
        ),
        receiver_position_m=(
            report.scene.receiver_m.x,
            report.scene.receiver_m.y,
            report.scene.receiver_m.z,
        ),
        frequencies_hz=tuple(row.frequency_hz for row in report.points),
        total_energy=tuple(row.total_energy for row in report.points),
        low_frequency_axis=report.top.low_frequency_axis,
        source_reference=source_reference,
        report_flags=furniture_model_state(report.path_table)[1],
        model_validation_status=ModelValidationStatus(report.capability.status),
        model_validation_frequency_range_hz=report.capability.frequency_hz,
        provenance=provenance,
    )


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


def _octave_weights(octaves: FloatArray) -> FloatArray:
    """回每一點代表的八度寬度，讓每一八度等權而不是每一取樣點一票。

    內點以左右鄰居中點為界，首尾用單側間距；最後正規化到整條軸的八度跨度。
    只有一點沒有跨度可量時回 1。平滑只傳入該量依賴範圍內的軸；計分範圍內的權重另由
    :func:`_weights_in_range` 把格子切到範圍邊界上算。
    """
    values = np.asarray(octaves, dtype=np.float64)
    if len(values) == 0:
        return np.asarray([], dtype=np.float64)
    if len(values) == 1:
        return np.ones(1, dtype=np.float64)
    weights = np.empty_like(values)
    weights[0] = values[1] - values[0]
    weights[-1] = values[-1] - values[-2]
    weights[1:-1] = 0.5 * (values[2:] - values[:-2])
    weights *= (values[-1] - values[0]) / float(np.sum(weights))
    return np.asarray(weights, dtype=np.float64)


def _weights_in_range(
    octaves: FloatArray, mask: NDArray[np.bool_], bounds_hz: FrequencyRange
) -> FloatArray:
    """範圍內每一點代表的八度寬度：格子邊界取鄰居中點，再切到範圍的上下界。

    不直接拿整軸權重的子集，因為邊緣那一點的格子會伸到範圍外的鄰點——鄰點離多遠、
    它的權重就多大（找碴席算過：資料在上界之後只剩一個一八度外的點時，邊緣點的權重
    放大約 12 倍）。切到範圍邊界後，範圍外的資料不會改變範圍內的尺。
    """
    values = np.asarray(octaves, dtype=np.float64)
    selected = values[mask]
    if len(selected) == 0:
        return np.asarray([], dtype=np.float64)
    lower_bound, upper_bound = np.log2(bounds_hz[0]), np.log2(bounds_hz[1])
    left = np.empty_like(selected)
    right = np.empty_like(selected)
    left[1:] = 0.5 * (selected[1:] + selected[:-1])
    right[:-1] = left[1:]
    left[0] = lower_bound
    right[-1] = upper_bound
    left = np.maximum(left, lower_bound)
    right = np.minimum(right, upper_bound)
    widths = right - left
    if len(selected) == 1 or not bool(np.all(widths > 0.0)):
        # 只有一點、或格子退化到零寬（範圍窄到只含一點）：退回每點等權，免得除以零。
        return np.ones_like(selected)
    return np.asarray(widths, dtype=np.float64)


def _octave_cells_in_range(
    frequencies_hz: FloatArray, bounds_hz: FrequencyRange
) -> FloatArray:
    """整條軸每一點在範圍內代表的八度寬度；範圍外的點是 0（聲道匹配的寬頻音量，#450）。

    格子只由範圍內的點組成：內點以鄰居中點為界，兩端各往外延半個鄰距、再切到範圍邊界。
    跟 :func:`_weights_in_range` 不同的是兩端不直接伸到範圍邊界——這裡不要求資料蓋滿範圍，
    資料只到 100–200 Hz 時，伸到 20 與 8000 Hz 會讓兩端點的權重放大好幾倍。
    範圍外的點不組格子，所以範圍外的資料不會改變範圍內的尺。範圍用 Hz 判斷、不用對數值：
    取對數會把剛好超出邊界一點點的頻率捨入成邊界本身，跟寬頻支撐的記錄對不上（找碴席抓到）。
    """
    # 兩點近到取對數後分不開、格子退化成零寬：退回範圍內每點等權，免得除以零（同 _weights_in_range）。
    return np.asarray(
        octave_cells_in_range(tuple(float(f) for f in frequencies_hz), bounds_hz),
        dtype=np.float64,
    )


def _octave_mean_level_db(
    frequencies_hz: FloatArray, energy: FloatArray, bounds_hz: FrequencyRange
) -> float:
    """範圍內每八度等權的平均能量（dB）；聲道匹配的寬頻音量與聽音區的整體音量共用（#450、#455）。

    先除以範圍內的最大能量再加總、最後把它加回 dB：輸入驗證收的是任意有限正值，直接加總時
    1e308 會溢位成無限大、5e-324 乘上很小的格子會下溢成 0，評估器就當掉而不是回結果（找碴席抓到）。
    呼叫端要先確認範圍內有資料。
    """
    weights = _octave_cells_in_range(frequencies_hz, bounds_hz)
    inside = weights > 0.0
    values = np.asarray(energy, dtype=np.float64)[inside]
    peak = float(np.max(values))
    mean = float(np.sum(weights[inside] * (values / peak))) / float(np.sum(weights[inside]))
    return 10.0 * math.log10(peak) + 10.0 * math.log10(mean)


def _smooth_energy(
    octaves: FloatArray,
    energy: FloatArray,
    width_octave: float,
) -> FloatArray:
    """能量域的分數八度平滑：對數頻率上以每一點為中心、寬 ``width_octave`` 的移動平均。

    每點按它代表的八度寬度加權；視窗碰到資料端點就只平均資料內的點（截短、不外插）。
    """
    if width_octave <= 0.0:
        # 不平滑就是原始曲線本身：不走加總，逐位元保留 raw（原始）曲線。
        return np.asarray(energy, dtype=np.float64)
    point_weights = _octave_weights(octaves)
    half = _smoothing_half_width_octave(width_octave)
    lower = np.searchsorted(octaves, octaves - half, side="left")
    upper = np.searchsorted(octaves, octaves + half, side="right")
    weighted_energy = point_weights * energy
    energy_sums = np.asarray(
        [np.sum(weighted_energy[start:stop]) for start, stop in zip(lower, upper, strict=True)]
    )
    weight_sums = np.asarray(
        [np.sum(point_weights[start:stop]) for start, stop in zip(lower, upper, strict=True)]
    )
    return np.asarray(energy_sums / weight_sums, dtype=np.float64)


def _fit_line(
    x: FloatArray, y: FloatArray, weights: FloatArray
) -> tuple[float, float]:
    """每八度等權的加權最小平方直線；平直資料回剛好是零的斜率。"""
    x_mean = float(np.average(x, weights=weights))
    y_mean = float(np.average(y, weights=weights))
    centered = x - x_mean
    covariance = np.sum(weights * centered * (y - y_mean))
    variance = np.sum(weights * centered * centered)
    slope = float(covariance / variance)
    return slope, y_mean - slope * x_mean


def _half_depth_crossing(
    octaves: FloatArray, residual: FloatArray, index: int, half: float, step: int
) -> float | None:
    """從極值往一側走，找殘差回到 ``half``（半深度）的位置，在對數頻率上線性內插；
    走到評估範圍（或資料）邊上都沒回到就回 None（這一側邊界不完整）。"""
    sign = 1.0 if half > 0.0 else -1.0
    current = index
    while 0 <= current + step < len(residual):
        following = current + step
        if sign * residual[following] <= sign * half:
            span = residual[following] - residual[current]
            fraction = (half - residual[current]) / span
            return float(octaves[current] + fraction * (octaves[following] - octaves[current]))
        current = following
    return None


def _extremum_kind(residual: FloatArray, index: int) -> Literal["peak", "dip"] | None:
    """嚴格局部極大且在線上方＝峰、嚴格局部極小且在線下方＝谷；平台取左端那一點。"""
    left, here = residual[index - 1], residual[index]
    if here == left:
        return None
    end = index + 1
    while end < len(residual) and residual[end] == here:
        end += 1
    if end == len(residual):
        return None
    right = residual[end]
    if here > 0.0 and here > left and here > right:
        return "peak"
    if here < 0.0 and here < left and here < right:
        return "dip"
    return None


# 半深度寬度不到相鄰兩點距離的這個倍數，就是軸上點太少、峰高可能沒抓準（票 #432）。
_AXIS_RESOLUTION_POINTS: Final[float] = 2.0


def _features(
    frequencies: FloatArray, residual: FloatArray, min_width_octave: float
) -> tuple[Feature, ...]:
    """起伏評估範圍（#558 起獨立為峰谷範圍）內殘差的每一個局部極值各成一個特徵；各自照半深度量寬、不做巢狀。

    兩端點只看得到一側，不算局部極值。任一側找不到半深度交點的寬度記 None 並標邊界不完整。
    兩種寬度標記：比登記簿的最小寬度窄的標 ``FEATURE_TOO_NARROW``（代價會略過它；老闆
    2026-09-22 拍板最小寬度設 0、這個標記今天不會出現）；半深度寬度不到相鄰軸點距離的
    ``_AXIS_RESOLUTION_POINTS`` 倍（相鄰指峰左右那兩點、取較大的一邊）的標 ``FEATURE_NARROWER_THAN_AXIS``——照樣列、照樣計分，
    只是提醒這個峰窄到現在的頻率軸可能沒量準峰頂。
    """
    octaves = np.log2(frequencies)
    found: list[Feature] = []
    for index in range(1, len(residual) - 1):
        kind = _extremum_kind(residual, index)
        if kind is None:
            continue
        depth = float(residual[index])
        left = _half_depth_crossing(octaves, residual, index, 0.5 * depth, -1)
        right = _half_depth_crossing(octaves, residual, index, 0.5 * depth, 1)
        flags: tuple[Flag, ...] = ()
        width: float | None = None
        if left is None or right is None:
            flags = (Flag.FEATURE_BOUNDARY_INCOMPLETE,)
        else:
            width = right - left
            marks: list[Flag] = []
            if width < min_width_octave:
                marks.append(Flag.FEATURE_TOO_NARROW)
            # 尺是這個峰左右相鄰兩點的距離（取較大的那一邊），不是整條軸的中位數——軸可以不等距。
            local_step = float(max(octaves[index] - octaves[index - 1], octaves[index + 1] - octaves[index]))
            if width < _AXIS_RESOLUTION_POINTS * local_step:
                marks.append(Flag.FEATURE_NARROWER_THAN_AXIS)
            flags = tuple(marks)
        found.append(
            Feature(
                kind=kind,
                center_frequency_hz=float(frequencies[index]),
                depth_db=depth,
                width_octave=width,
                flags=flags,
            )
        )
    return tuple(found)


def _summary_index(features: Sequence[Feature], kind: Literal["peak", "dip"]) -> int | None:
    """最高峰（深度最大）或最深谷（深度最小）在清單裡的位置；只是摘要。"""
    candidates = [index for index, item in enumerate(features) if item.kind == kind]
    if not candidates:
        return None
    sign = 1.0 if kind == "peak" else -1.0
    return max(candidates, key=lambda index: sign * features[index].depth_db)


def _rms(values: FloatArray, weights: FloatArray) -> float:
    """每八度等權的加權均方根。"""
    return float(np.sqrt(np.sum(weights * values * values) / np.sum(weights)))


def _unavailable(
    data: TimbreInput, settings: TimbreSettings, reason: ReasonCode, flags: tuple[Flag, ...]
) -> CategoryEvaluation:
    """不可估：payload 空、沒有原始量、不填零也不捏造，只帶原因與可回查的身分。"""
    return CategoryEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION,
        candidate_id=data.candidate_id,
        scene_fingerprint=data.scene_fingerprint,
        source_model_fingerprint=source_model_fingerprint(data.source_model),
        placement=data.placement,
        category=QualityCategory.TIMBRE_BALANCE,
        state=EvaluationState.UNAVAILABLE,
        payload=None,
        raw_quantities=(),
        category_cost=None,
        flags=flags,
        reason_codes=(reason,),
        evaluator_version=TIMBRE_EVALUATOR_VERSION,
        settings_fingerprint=settings.fingerprint,
        provenance=data.provenance,
    )


# 起伏不平滑（寬度 0）時的缺段尺：正式軸用宣告的正常間距，自訂軸保留既有局部判法。
# 少一個軸點距離是正常間距的 2 倍，1.5 倍把「少一點」判成洞（票 #432）。
_RAW_GAP_STEPS: Final[float] = 1.5


def _advances_have_isolated_skip(advances: NDArray[np.int64]) -> bool:
    """缺口兩側都還是相鄰宣告點（advance 1）才算少一點；整條較粗軸的均勻跳點不算。"""
    return any(
        advances[index - 1] == 1 and advances[index + 1] == 1
        for index in np.flatnonzero(advances > 1)
        if 0 < index < len(advances) - 1
    )


def _declared_axis_gap(
    frequencies: FloatArray, declared_axis: LowFrequencyAxis | None = None
) -> bool | None:
    """用宣告軸逐點核對資料有沒有缺段；核對不了回 None，由呼叫端照實標示。

    有明給宣告軸（報表頂欄那一格）時，資料必須都落在這條軸上；中間少任何一個宣告點就是缺段，
    不再看缺口兩側的間距比例——300 Hz 由密變疏的交界少一點時，1 Hz 那一格只有交界步距的
    0.49 倍，兩步加起來湊不到 1.5 倍，舊尺會放過（票 #943）。整條粗軸（例如合法的每八度 6 點
    軸）跟宣告軸之間每個實點都隔著宣告點、沒有一對相鄰實點，認不出是同一條軸，回 None。
    沒給宣告軸時由實點推認：整條資料剛好落在某一條正式軸上時，缺口兩側都還是相鄰宣告點才算
    缺段；較粗的合法軸（例如 24 點軸落在 48 點軸裡）是均勻跳點，不算缺段，交給局部判法。
    推認不出正式軸、或宣告軸與逐點表無法逐點相等時回 None，不冒充有洞、也不默默當成完整。
    """
    axes = (declared_axis,) if declared_axis is not None else tuple(LowFrequencyAxis)
    for axis in axes:
        declared = np.asarray(low_frequency_axis_frequencies(axis)[1], dtype=np.float64)
        indices = np.searchsorted(declared, frequencies)
        if np.any(indices >= len(declared)) or not np.array_equal(declared[indices], frequencies):
            continue
        advances = np.diff(indices)
        if not np.any(advances == 1):
            continue
        if declared_axis is not None:
            return bool(np.any(advances > 1))
        if not np.any(advances > 1):
            return False
        # 缺口兩側都還是相鄰宣告點時，直接算缺段：300 Hz 交界那一步的兩側間距比例
        # 湊不到 1.5 倍，不能只靠下面的比例尺。
        if _advances_have_isolated_skip(advances):
            return True
        octaves = np.log2(declared)
        for index in np.flatnonzero(advances > 1):
            steps = np.diff(octaves[indices[index]:indices[index + 1] + 1])
            if np.sum(steps) > _RAW_GAP_STEPS * np.max(steps):
                return True
        return False
    return None


def _has_gap(
    frequencies: FloatArray,
    width_octave: float,
    *,
    check_runs: bool = True,
    declared_axis: LowFrequencyAxis | None = None,
) -> bool:
    """資料軸中間有沒有洞。

    有平滑：相鄰兩點有一點的平滑視窗收不到另一點就是洞，平滑值只剩這一側（票 #401：原本的尺是
    整個視窗寬，寬一倍）。半窗（含捨入護欄）跟 :func:`_smooth_energy` 同一支
    :func:`_smoothing_half_width_octave` 算，比法也一樣是中心加減半窗再跟鄰點比——先相減再比半窗，
    浮點上會差一個捨入，把平滑收得到的鄰點判成洞（審查席實測）。不平滑（寬度 0）先看有沒有宣告軸：
    有就逐點核對（:func:`_declared_axis_gap`）；核對不了（回 None）時仍保留真實相鄰頻點的
    局部間距檢查（尺一律是 ``_RAW_GAP_STEPS``），同時由 :func:`evaluate_timbre` 照樣掛出
    既有的覆蓋不足旗標。沒有宣告軸才由實點推認，推認不出也走同一套局部間距判法。
    """
    octaves = np.log2(frequencies)
    steps = np.diff(octaves)
    if len(steps) == 0:
        return False
    if width_octave > 0.0:
        half = _smoothing_half_width_octave(width_octave)
        left, right = octaves[:-1], octaves[1:]
        return bool(np.any((right > left + half) | (left < right - half)))
    if check_runs:
        declared_gap = _declared_axis_gap(frequencies, declared_axis)
        if declared_gap is not None:
            return declared_gap
    if len(steps) == 1:
        return False
    left = np.concatenate(([steps[1]], steps[:-1]))
    right = np.concatenate((steps[1:], [steps[-2]]))
    neighbours = np.maximum(left, right)
    return bool(np.any(steps > _RAW_GAP_STEPS * neighbours))


def _dependency_range_has_gap(
    frequencies: FloatArray,
    bounds: tuple[float, float],
    width_octave: float,
    declared_axis: LowFrequencyAxis | None = None,
) -> bool:
    """資料要完整包住依賴範圍，範圍裡不准有洞；尺是這一段自己的平滑半窗（:func:`_has_gap`）。

    範圍兩端判兩次、任一有洞就是洞（票 #419）：①上下界當虛擬點接在範圍內的點兩端；②改接範圍外
    最近的真實點（界上剛好有點就是那一點）。只判①，緊貼界內那一點缺了，前一點到虛擬界還不到鄰距
    1.5 倍就放過（8000 Hz 前那一點，實測）；只判②，範圍外那一點離得遠時，界內緊鄰的缺點會被當成
    「由疏變密」放過（顧問席造的例）。取或只會比只判①嚴。②的代價：範圍外緊鄰那一點缺了、或範圍外
    本來就疏，跨界那一步也可能超出這一段的尺而判洞——判不出缺的那一點落在界內還是界外，寧可不估。
    不平滑那一段把宣告軸傳進去，實點那一次逐點核對；虛擬界不是宣告點，只走原本的邊界判法。
    """
    if frequencies[0] > bounds[0] or frequencies[-1] < bounds[1]:
        return True
    scoped = frequencies[_in_range(frequencies, bounds)]
    with_boundaries = np.concatenate(([bounds[0]], scoped, [bounds[1]]))
    lower = int(np.searchsorted(frequencies, bounds[0], side="right")) - 1
    upper = int(np.searchsorted(frequencies, bounds[1], side="left"))
    # 虛擬界的短步只供原本逐步邊界判法；連續缺段須以真實軸兩側鄰距判定。
    return _has_gap(with_boundaries, width_octave, check_runs=False) or _has_gap(
        frequencies[lower:upper + 1], width_octave, declared_axis=declared_axis
    )


def _dependency_gap_widths(settings: TimbreSettings) -> tuple[float, float, float]:
    """三段依賴各自判洞的尺，順序同 :func:`_dependency_ranges`：傾斜用傾斜平滑寬度，起伏與峰谷用起伏的。"""
    return (settings.smoothing_width_octave_tilt, settings.smoothing_width_octave_ripple,
            settings.smoothing_width_octave_ripple)


def _dependency_ranges_have_gap(
    frequencies: FloatArray,
    dependency_ranges: _DependencyRanges,
    settings: TimbreSettings,
    declared_axis: LowFrequencyAxis | None = None,
) -> bool:
    """傾斜那一段用傾斜平滑的半窗判、起伏那一段用起伏的寬度判——起伏是 0 時就是「少一點就是洞」。

    #558 峰谷依賴另成第三段，也用起伏平滑寬度，低頻少一點仍須拒算。不平滑的段落
    把宣告軸傳進去逐點核對（#943）。
    """
    return any(
        _dependency_range_has_gap(frequencies, bounds, width, declared_axis)
        for bounds, width in zip(dependency_ranges, _dependency_gap_widths(settings), strict=True)
    )


def _unique_flags(flags: Sequence[Flag]) -> tuple[Flag, ...]:
    return tuple(dict.fromkeys(flags))


def _model_is_validated(
    data: TimbreInput, dependency_ranges: _DependencyRanges
) -> bool:
    """狀態是驗過，而且報表宣告的範圍把三段計分依賴範圍各自完整包住（含端點）才成立。

    payload 照抄報表的原始狀態與宣告範圍、不降級；「這一次評估算不算驗過」只看旗標。
    """
    declared = data.model_validation_frequency_range_hz
    if data.model_validation_status is not ModelValidationStatus.VALIDATED or not declared:
        return False
    return all(
        declared[0] <= lower and declared[1] >= upper
        for lower, upper in dependency_ranges
    )


def _smoothed_db_in_range(
    frequencies: FloatArray,
    relative: FloatArray,
    bounds: FrequencyRange,
    width_octave: float,
) -> FloatArray:
    """先限定支撐，再算八度權重；最外側的格子只用範圍內的單側鄰距。"""
    support = _in_range(frequencies, _smoothing_dependency_range(bounds, width_octave))
    scoped_frequencies = frequencies[support]
    energy = _smooth_energy(np.log2(scoped_frequencies), relative[support], width_octave)
    return 10.0 * np.log10(energy[_in_range(scoped_frequencies, bounds)])


def _tilt_and_line(
    frequencies: FloatArray,
    relative: FloatArray,
    settings: TimbreSettings,
) -> tuple[float, float]:
    """傾斜分支：能量域平滑 → dB → 在擬合範圍對 log2(f) 擬直線；回斜率與截距。"""
    octaves = np.log2(frequencies)
    bounds = settings.tilt_fit_range_hz
    smoothed_db = _smoothed_db_in_range(
        frequencies, relative, bounds, settings.smoothing_width_octave_tilt,
    )
    mask = _in_range(frequencies, bounds)
    return _fit_line(octaves[mask], smoothed_db, _weights_in_range(octaves, mask, bounds))


def _ripple(
    frequencies: FloatArray,
    relative: FloatArray,
    line: tuple[float, float],
    settings: TimbreSettings,
) -> tuple[float, tuple[Feature, ...]]:
    """起伏分支：從原始能量另起平滑 → dB → 扣傾斜擬合線 → 範圍內均方根與峰谷清單。"""
    octaves = np.log2(frequencies)
    line_db = line[0] * octaves + line[1]
    width = settings.smoothing_width_octave_ripple
    bounds = settings.ripple_range_hz
    mask = _in_range(frequencies, bounds)
    residual = _smoothed_db_in_range(frequencies, relative, bounds, width) - line_db[mask]
    feature_mask = _in_range(frequencies, settings.feature_range_hz)
    feature_residual = (
        _smoothed_db_in_range(frequencies, relative, settings.feature_range_hz, width) - line_db[feature_mask]
    )
    features = _features(frequencies[feature_mask], feature_residual, settings.feature_min_width_octave)
    return _rms(residual, _weights_in_range(octaves, mask, bounds)), features


def timbre_ripple_coverage_reason(
    frequencies: FloatArray, bounds: FrequencyRange, settings: TimbreSettings,
) -> ReasonCode | None:
    """指定起伏範圍的可估性；左右匹配走原有不可估路徑，不捏造稀疏／缺段資料的數字。"""
    dependencies = _dependency_ranges(settings.model_copy(update={"ripple_range_hz": bounds}))[:2]
    if any(np.count_nonzero(_in_range(frequencies, span)) < settings.min_points
           for span in (*dependencies, settings.tilt_fit_range_hz, bounds)):
        return ReasonCode.INSUFFICIENT_COVERAGE
    widths = (settings.smoothing_width_octave_tilt, settings.smoothing_width_octave_ripple)
    if any(_dependency_range_has_gap(frequencies, span, width)
           for span, width in zip(dependencies, widths, strict=True)):
        return ReasonCode.TIMBRE_SCORING_RANGE_GAP
    return None


@dataclass(frozen=True)
class TimbreRippleMeasurement:
    """起伏均方根，以及音色酬載還需要的同次擬線／峰谷／相對能量；避免主線重做另一條路。"""

    residual_rms_db: float
    tilt_db_per_octave: float
    features: tuple[Feature, ...]
    relative_energy: FloatArray


def measure_timbre_ripple(
    frequencies: FloatArray, energy: FloatArray, bounds: FrequencyRange, settings: TimbreSettings,
) -> TimbreRippleMeasurement:
    """同一條音色起伏路徑：除最大能量、按音色設定擬線、扣線後每八度等權的均方根。

    呼叫端先檢查正有限能量與覆蓋；範圍由呼叫端明交，音色與左右匹配共用本函式（#558）。
    回均方根並保留本次中間量，讓音色主線的傾斜、峰谷與目標偏差也取同一次計算的原料。
    """
    relative = energy / float(np.max(energy))
    line = _tilt_and_line(frequencies, relative, settings)
    rms, features = _ripple(frequencies, relative, line,
                            settings.model_copy(update={"ripple_range_hz": bounds}))
    return TimbreRippleMeasurement(rms, line[0], features, relative)


def _target_deviation(
    frequencies: FloatArray,
    relative: FloatArray,
    settings: TimbreSettings,
) -> tuple[float, tuple[tuple[float, float], ...]]:
    """對目標分支：不平滑的原始 dB 減目標曲線，扣掉覆蓋範圍內的平均（不管音量）再算均方根。"""
    mask = _in_range(frequencies, settings.coverage_range_hz)
    covered = frequencies[mask]
    covered_weights = _weights_in_range(np.log2(frequencies), mask, settings.coverage_range_hz)
    target_db = settings.target.tilt_db_per_octave * np.log2(covered)
    difference = 10.0 * np.log10(relative[mask]) - target_db
    deviation = difference - float(np.average(difference, weights=covered_weights))
    curve = tuple(
        (float(frequency), float(value)) for frequency, value in zip(covered, deviation, strict=True)
    )
    return _rms(deviation, covered_weights), curve


def _raw_quantities(payload: TimbrePayload) -> tuple[RawQuantity, ...]:
    return (
        RawQuantity(
            name="tilt_db_per_octave",
            value=payload.tilt_db_per_octave,
            unit=TIMBRE_TARGET_UNITS[_TARGET_TILT_KEY],
        ),
        RawQuantity(
            name="target_deviation_rms_db",
            value=payload.target_deviation_rms_db,
            unit=TIMBRE_TARGET_UNITS["timbre_balance.target_deviation_rms_db"],
        ),
        RawQuantity(
            name="residual_rms_db",
            value=payload.residual_rms_db,
            unit=TIMBRE_TARGET_UNITS["timbre_balance.residual_rms_db"],
        ),
        RawQuantity(name="feature_count", value=float(len(payload.features)), unit="1"),
    )


def _measurement_support(frequencies: FloatArray, settings: TimbreSettings) -> tuple[float, ...]:
    """有覆蓋外依賴才另存完整支撐；否則偏差曲線已足以重建，保留舊輸出形狀。"""
    coverage = _in_range(frequencies, settings.coverage_range_hz)
    selected = coverage.copy()
    for bounds in _dependency_ranges(settings):
        selected |= _in_range(frequencies, bounds)
    if not np.any(selected & ~coverage):
        return ()
    return tuple(float(value) for value in frequencies[selected])


def _measured(
    data: TimbreInput,
    settings: TimbreSettings,
    payload: TimbrePayload,
    flags: Sequence[Flag],
) -> CategoryEvaluation:
    return CategoryEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION,
        candidate_id=data.candidate_id,
        scene_fingerprint=data.scene_fingerprint,
        source_model_fingerprint=source_model_fingerprint(data.source_model),
        placement=data.placement,
        category=QualityCategory.TIMBRE_BALANCE,
        state=EvaluationState.MEASURED,
        payload=payload,
        raw_quantities=_raw_quantities(payload),
        category_cost=None,
        flags=_unique_flags(flags),
        reason_codes=(),
        evaluator_version=TIMBRE_EVALUATOR_VERSION,
        settings_fingerprint=settings.fingerprint,
        provenance=data.provenance,
    )


def evaluate_timbre(
    data: TimbreInput, *, purpose: str, quality_targets_path: str | Path,
    target_curve: TargetCurve | None = None,
) -> CategoryEvaluation:
    """量一份曲線的傾斜、起伏與對目標偏差，回 measured 或 unavailable 的類別評估。

    ``target_curve`` 沒給就用登記簿該用途的預設目標傾斜。登記簿路徑由呼叫端必給。
    """
    settings = load_timbre_settings(quality_targets_path, purpose, target_curve)
    dependency_ranges = _dependency_ranges(settings)
    frequencies = np.asarray(data.frequencies_hz, dtype=np.float64)
    energy = np.asarray(data.total_energy, dtype=np.float64)
    data_range = (float(frequencies[0]), float(frequencies[-1]))
    flags: list[Flag] = [*data.report_flags, *timbre_directivity_flags(data.source_model.kind)]
    coverage = settings.coverage_range_hz
    if not _model_is_validated(data, dependency_ranges):
        flags.append(Flag.UNVALIDATED)
    narrowest = min(settings.smoothing_width_octave_tilt, settings.smoothing_width_octave_ripple)
    # 宣告軸與逐點表無法逐點相等時核對不了（None）：照實掛覆蓋不足，不默默當成完整。
    unverifiable = data.low_frequency_axis is not None and _declared_axis_gap(
        frequencies, data.low_frequency_axis
    ) is None
    if data_range[0] > coverage[0] or data_range[1] < coverage[1] or unverifiable or _has_gap(
        frequencies, narrowest, declared_axis=data.low_frequency_axis
    ):
        flags.append(Flag.DATA_COVERAGE_SHORT)
    if settings.any_baseline:
        flags.append(Flag.BASELINE_SETTINGS)
    if not bool(np.all(np.isfinite(energy) & (energy > 0.0))):
        return _unavailable(data, settings, ReasonCode.NON_POSITIVE_ENERGY, _unique_flags(flags))
    # 三段依賴都守最少點數，也保留名義擬合／起伏／峰谷點數下限，鄰窗點不能冒充擬合點。
    for bounds in (*dependency_ranges, settings.tilt_fit_range_hz, settings.ripple_range_hz, settings.feature_range_hz):
        if int(np.count_nonzero(_in_range(frequencies, bounds))) < settings.min_points:
            return _unavailable(data, settings, ReasonCode.INSUFFICIENT_COVERAGE, _unique_flags(flags))
    if _dependency_ranges_have_gap(frequencies, dependency_ranges, settings, data.low_frequency_axis):
        return _unavailable(
            data, settings, ReasonCode.TIMBRE_SCORING_RANGE_GAP, _unique_flags(flags)
        )
    # 只在模組內除掉共同音量（除以最大能量）：相對量不帶絕對級，平直曲線因此剛好是零 dB。
    measurement = measure_timbre_ripple(frequencies, energy, settings.ripple_range_hz, settings)
    features = measurement.features
    deviation_rms, deviation_curve = _target_deviation(
        frequencies, measurement.relative_energy, settings
    )
    payload = TimbrePayload(
        category="timbre_balance",
        tilt_db_per_octave=measurement.tilt_db_per_octave,
        tilt_fit_range_hz=settings.tilt_fit_range_hz,
        tilt_dependency_range_hz=dependency_ranges[0],
        target_tilt_db_per_octave=settings.target.tilt_db_per_octave,
        target_deviation_rms_db=deviation_rms,
        deviation_curve=deviation_curve,
        measurement_support_hz=_measurement_support(frequencies, settings),
        residual_rms_db=measurement.residual_rms_db,
        ripple_range_hz=settings.ripple_range_hz,
        ripple_dependency_range_hz=(
            min(dependency_ranges[0][0], dependency_ranges[1][0]),
            max(dependency_ranges[0][1], dependency_ranges[1][1]),
        ),
        feature_range_hz=settings.feature_range_hz,
        feature_dependency_range_hz=dependency_ranges[2],
        features=features,
        strongest_peak_index=_summary_index(features, "peak"),
        deepest_dip_index=_summary_index(features, "dip"),
        data_range_hz=data_range,
        coverage_range_hz=coverage,
        model_validation_status=data.model_validation_status,
        model_validation_frequency_range_hz=data.model_validation_frequency_range_hz,
    )
    flags.extend(flag for feature in features for flag in feature.flags)
    return _measured(data, settings, payload, flags)
