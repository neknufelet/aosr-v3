"""單位契約：同一條登記簿鍵的預期單位只住在這裡（票 #405）。

代價端讀登記簿時拿這裡的預期單位核；評估器交出的原始量（``RawQuantity``）也從這裡蓋單位；
資格規則的頻率單位另外由 ``quality_targets.QUALIFICATION_UNITS`` 在載入時核。
同一條鍵不准在第二個地方再寫一次預期單位。
"""
from __future__ import annotations

from typing import Final

from aosr.config.quality_targets import QUALIFICATION_UNITS, Unit


# 量法設定（setting）的預期單位。音色與聲道匹配共用同一個鍵
# ``timbre_balance.smoothing_width_octave_ripple``；它只在這裡出現一次。
SETTING_UNITS: Final[dict[str, Unit]] = {
    "timbre_balance.coverage_range_hz": "Hz",
    "timbre_balance.tilt_fit_range_hz": "Hz",
    "timbre_balance.ripple_range_hz": "Hz",
    "timbre_balance.feature_range_hz": "Hz",
    "timbre_balance.smoothing_width_octave_tilt": "oct",
    "timbre_balance.smoothing_width_octave_ripple": "oct",
    "timbre_balance.feature_min_width_octave": "oct",
    "timbre_balance.min_points": "1",
    "channel_matching.broadband_range_hz": "Hz",
    "channel_matching.ripple_range_hz": "Hz",
    "channel_matching.direct_time_cost_enabled": "1",
}

# 品質目標（target）的預期單位；鍵就是登記簿鍵。
TIMBRE_TARGET_UNITS: Final[dict[str, Unit]] = {
    "timbre_balance.target_tilt_db_per_octave": "dB/oct",
    "timbre_balance.residual_rms_db": "dB",
    "timbre_balance.target_deviation_rms_db": "dB",
    "timbre_balance.peak_depth_db": "dB",
    "timbre_balance.dip_depth_db": "dB",
}
LISTENING_AREA_TARGET_UNITS: Final[dict[str, Unit]] = {
    "listening_area_stability.tilt_weighted_mean_deviation": "dB/oct",
    "listening_area_stability.ripple_rms_weighted_mean_deviation": "dB",
    "listening_area_stability.overall_level_weighted_mean_deviation": "dB",
    "listening_area_stability.tilt_worst_deviation": "dB/oct",
    "listening_area_stability.ripple_rms_worst_deviation": "dB",
    "listening_area_stability.overall_level_worst_deviation": "dB",
}
# 聲道匹配的代價表以量法名稱為鍵；目標鍵由 ``channel_matching.{name}_weighted_mean`` 等組出來。
CHANNEL_MATCHING_METRIC_UNITS: Final[dict[str, Unit]] = {
    "tilt_difference": "dB/oct",
    "ripple_rms_difference": "dB",
    "broadband_level_difference": "dB",
    "direct_time_difference": "ms",
}

# 同一條登記簿鍵不准有第二個預期單位；匯入時自己核一次，重複就大聲紅。
_OWNED_KEYS: Final[tuple[str, ...]] = (
    *SETTING_UNITS,
    *TIMBRE_TARGET_UNITS,
    *LISTENING_AREA_TARGET_UNITS,
    *CHANNEL_MATCHING_METRIC_UNITS,
    *QUALIFICATION_UNITS,
)
if len(_OWNED_KEYS) != len(set(_OWNED_KEYS)):
    raise RuntimeError("單位契約有重複的鍵：同一條鍵只能有一個預期單位")
