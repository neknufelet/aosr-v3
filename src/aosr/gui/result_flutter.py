"""顫動回音判到什麼程度：04 第一句、顫動那一格與全部明細的警戒那一節讀同一份，不各判各的（#1843）。"""
from __future__ import annotations

from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from aosr.scoring.reflections_cost import _flutter_reason


def flutter_gap(result: SchemeResult) -> tuple[bool, int]:
    """顫動警戒那幾個頻帶：有沒有判得了的、有幾個頻帶量不到。沒有反射評估或那一類整類不可估是（沒有、0）。"""
    payload = next((item.payload for item in result.candidate.evaluations
                    if item.category is QualityCategory.REFLECTIONS_AND_ECHO), None)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return False, 0
    bands = [band for pair in payload.wall_pairs for band in pair.bands
             if band.nominal_center_hz in payload.flutter_alert_band_centers_hz]
    missing = {band.nominal_center_hz for band in bands if _flutter_reason(band) is not None}
    return any(_flutter_reason(band) is None for band in bands), len(missing)


def flutter_gap_text(result: SchemeResult) -> str:
    """沒判到的那一句；每一帶都判得了是空字串。"""
    judged, missing = flutter_gap(result)
    if not judged:
        return "顫動回音量不到"
    return f"顫動回音還有 {missing} 個頻帶量不到" if missing else ""
