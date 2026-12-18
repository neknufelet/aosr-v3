"""02 擺位卡片與並排比要的兩樣數字（#2009）：低頻三項拆項、四區各自最強的早期反射。

都從細算結果檔存下的量測讀，不重求解：三項拆項用評分那一支 ``score_three_axis`` 照現在登記簿合成（排名也是這樣算，
``ranking`` 讀第一階段那一段），四區最強那一條直接挑存下的反射路徑。門檻與合格與否不在這裡判：畫面拿登記簿的兩套門檻自己對照。

並排比另外三列（殘響時間、音色平衡、左右聲道匹配；指揮 12-18 核准做法 C）只照結果檔存下的原始量顯示，不算代價、不發明分數：
殘響時間＝500 與 1000 Hz 的 T20 平均（秒）、音色平衡＝主位頻響扣掉斜率後的殘差 RMS 左右平均（dB）、左右聲道匹配＝兩聲道
全頻位準差的加權平均（dB）。缺哪一個量就回 None，畫面寫「未提供」，不補 0。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, load_quality_targets
from aosr.scoring.contract import CandidateEvaluation, CategoryEvaluation, QualityCategory
from aosr.scoring.low_frequency_response_contract import LegacyLowFrequencyResponsePayload, LowFrequencyResponsePayload
from aosr.scoring.low_frequency_three_axis import score_three_axis
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload

ZONES = ("front", "lateral", "rear", "vertical")
OLD_RULER = "這一組是改用三項低頻尺之前存的，沒有三項拆項"
NO_LOW = "這一組沒有算低頻"
UNMEASURED = "這一組的低頻三項量不到"
OTHER_MEASURE = "這一組的低頻是照舊的量法量的，跟現在的三項低頻尺對不上"


def candidate_of(document: Mapping[str, object]) -> CandidateEvaluation:
    """結果檔裡的評估（驗一次、一組裡大家共用：一份要驗四分之一秒，逐項各驗一次整頁就慢好幾秒）。"""
    return CandidateEvaluation.model_validate(document["candidate"])


def evaluation_of(candidate: CandidateEvaluation, category: QualityCategory) -> CategoryEvaluation | None:
    return next((item for item in candidate.evaluations if item.category == category), None)


def payload_of(candidate: CandidateEvaluation, category: QualityCategory) -> object:
    found = evaluation_of(candidate, category)
    return None if found is None else found.payload


def read_registry() -> QualityTargets:
    """現在的登記簿：每叫一次就重讀、重剖一次整份檔（一次約 12 ms）。"""
    return load_quality_targets(config_path("quality_targets.toml"))


def three_axes(candidate: CandidateEvaluation, purpose: str,
               registry: Callable[[], QualityTargets] = read_registry) -> dict[str, object]:
    """超低頻、中低頻、座位穩定度三項（越低越好）與合計，連同各自的頻段（Hz，取自登記簿的量法）。量不到照講原因、不補 0。
    ``registry``：真的要用登記簿才叫（舊尺、沒算低頻的不讀）；一次列好幾組的呼叫端給同一支只讀一次的（#2017）。"""
    payload = payload_of(candidate, QualityCategory.LOW_FREQUENCY_RESPONSE)
    if isinstance(payload, LegacyLowFrequencyResponsePayload):
        return {"state": "old", "reason": OLD_RULER}
    if not isinstance(payload, LowFrequencyResponsePayload):
        return {"state": "none", "reason": NO_LOW}
    settings = three_axis_settings(registry(), purpose)
    try:
        score = score_three_axis(payload.evaluation, settings)
    except ValueError:
        return {"state": "none", "reason": OTHER_MEASURE}
    if score.state != "scored" or score.sum3 is None:
        return {"state": "none", "reason": UNMEASURED}
    measure = settings.measure
    return {"state": "scored", "reason": "", "low": score.axis_low, "mid": score.axis_mid, "seat": score.axis_seat,
            "total": score.sum3, "bands_hz": {"low": list(measure.low_band_hz), "mid": list(measure.mid_band_hz),
                                              "seat": list(measure.seat_range_hz)}}


def zone_strongest(candidate: CandidateEvaluation, names: Mapping[str, str]) -> dict[str, object] | None:
    """主位窗內四區各自最強的那一條（兩支喇叭都算）：比直達聲低多少、晚幾毫秒、第一面是哪一面；那一區窗內沒有就是 None。
    這一組沒存反射資料回 None（不是「四區都沒有」）。"""
    payload = payload_of(candidate, QualityCategory.REFLECTIONS_AND_ECHO)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return None
    found: dict[str, object] = {zone: None for zone in ZONES}
    best: dict[str, float] = {}
    for channel in payload.channels:
        if not channel.is_primary:
            continue
        for path in channel.reflections:
            level = path.broadband_level_db
            if not path.within_window or level is None or level <= best.get(path.zone.value, -float("inf")):
                continue
            best[path.zone.value] = level
            found[path.zone.value] = {"level_db": level, "delay_ms": path.relative_direct_delay_s * 1000,
                                      "walls": [names.get(wall, wall) for wall in path.wall_sequence]}
    return {"window_ms": payload.window_upper_ms, "zones": found}


_REVERB = ("500Hz.t20_s", "1000Hz.t20_s")
_TIMBRE = ("left.residual_rms_db", "right.residual_rms_db")
_CHANNEL = ("comparison.0.broadband_level_difference.weighted_mean_absolute_difference",)


def _mean(candidate: CandidateEvaluation, category: QualityCategory, names: tuple[str, ...]) -> float | None:
    """那一類存下的幾個原始量的平均；有一個缺（或那一類沒量）就是 None，不拿剩下的湊。"""
    found = evaluation_of(candidate, category)
    raw = {} if found is None else {item.name: item.value for item in found.raw_quantities}
    if any(name not in raw or not math.isfinite(raw[name]) for name in names):
        return None
    return sum(raw[name] for name in names) / len(names)


def measured_extras(candidate: CandidateEvaluation) -> dict[str, float | None]:
    """並排比的三列原始量：殘響時間（秒）、音色平衡殘差（dB）、左右聲道位準差（dB）。"""
    return {"reverb_s": _mean(candidate, QualityCategory.REVERBERATION, _REVERB),
            "timbre_db": _mean(candidate, QualityCategory.TIMBRE_BALANCE, _TIMBRE),
            "channel_db": _mean(candidate, QualityCategory.CHANNEL_MATCHING, _CHANNEL)}
