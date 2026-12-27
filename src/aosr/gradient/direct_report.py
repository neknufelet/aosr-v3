"""梯度搜尋資料夾的文字報告：直接求解的，與舊流程留下的（#2208 M1）。只讀，不求值、不寫檔。

終點那一節把選定規格與原牆兩份正式 04 的六類並排：各代價多少、有沒有評出來、比原牆改善多少、搜尋跟正式差多少，照存的印。
舊流程的只印它自己紀錄裡寫的選擇與分數；完整的舊報告（:mod:`aosr.gradient.report`）要載入舊替身那一套，新的命令列不接。
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Final

from aosr.gradient.folder_files import ENDPOINT_FILE, LEDGER_FILE, PROJECT_FILE, RESULT_FILE, TEMPLATES_FILE, ReadOnlyFolder, folder_standing
from aosr.gradient.formal_records import LOW_BAND_HZ, FloorBreach, FormalScores, PressureGap
from aosr.gradient.legacy_documents import read_legacy_endpoint, read_legacy_project, read_legacy_result
from aosr.gradient.result_documents import (
    Components, DirectEndpointRecord, GradientResult, endpoint_stale_reasons, file_sha256, read_direct_endpoint, read_direct_project,
    read_result,
)

_CATEGORIES: Final = (
    ("音色平衡", "timbre_cost"), ("聆聽區穩定性", "listening_cost"), ("反射與回聲", "reflections_cost"), ("殘響", "reverberation_cost"),
    ("聲道匹配", "matching_cost"), ("低頻響應", "low_frequency_cost"))
NOT_FINISHED: Final = "還沒有選定結果（搜尋沒跑完）"
NO_ENDPOINT: Final = "終點還沒做"
# 終點那一節的字。顯示用的整套換算在報表資料夾，直接求解這一側不去拿，只寫這裡用得到的幾個；其他原因照印代號。
_FORMAL_LABELS: Final = {
    "timbre_balance": "音色平衡", "listening_area_stability": "聆聽區穩定性", "reflections_and_echo": "反射與回聲", "reverberation": "殘響",
    "channel_matching": "聲道匹配", "low_frequency_response": "低頻頻響"}
_WORDS: Final = {
    "eliminated": "淘汰", "not_evaluated": "未評估", "not_comparable": "不可同表比較", "illegal": "方案不合法", "rankable": "可排名",
    "measured": "已量", "costed": "已算代價", "unavailable": "不可估",
    "channel_matching_tilt_worst_beyond_limit": "聲道傾斜差超線", "channel_matching_ripple_worst_beyond_limit": "聲道起伏差超線",
    "channel_matching_level_worst_beyond_limit": "聲道音量差超線", "channel_matching_direct_time_worst_beyond_limit": "聲道直達時間差超線",
    "left": "左聲道", "right": "右聲道", "dB/oct": "dB／八度", "ms": "毫秒"}


def report_text(folder: Path) -> str:
    """人看的一頁；認不出、混在一起的資料夾照講原因，不猜。"""
    standing = folder_standing(folder)
    if standing == "legacy":
        return _lines(_legacy(folder))
    if standing == "missing":
        raise FileNotFoundError(f"找不到這一次的紀錄：{folder / PROJECT_FILE}")
    if standing != "direct":
        raise ReadOnlyFolder(standing)
    return _lines(_direct(folder))


def _lines(found: Iterable[str]) -> str:
    return "\n".join(found) + "\n"


def _number(value: float | None) -> str:
    return "沒有" if value is None else f"{value:.12g}"


def _surface(name: str, preset: str | None, thickness_m: float | None, cavity_m: float | None, extras: dict[str, float] | None) -> str:
    if preset is None:
        return f"  {name}：保留原牆"
    size = "" if thickness_m is None else f"，厚 {thickness_m * 1000:g} mm"
    gap = "" if cavity_m is None else f"，空腔 {cavity_m * 1000:g} mm"
    more = "" if not extras else "，" + "、".join(f"{key} {value:g}" for key, value in extras.items())
    return f"  {name}：{preset}{size}{gap}{more}"


def _direct(folder: Path) -> list[str]:
    project = read_direct_project(folder)
    lines = [f"搜尋 {project.gradient_id}（直接求解）", f"開始 {project.started_at}，用途 {project.purpose}"]
    if not (folder / RESULT_FILE).is_file():
        return [*lines, NOT_FINISHED]
    result = read_result(folder)
    if stale := _stale(folder, result):
        return [*lines, stale]
    lines += [f"搜尋總分 {_number(result.value)}，停在：{result.stop_reason}", *_scores(result.components),
              f"最大殘差 {_number(result.max_residual)}，最多修正 {result.max_refinement_steps} 步", "選定的配置："]
    lines += [_surface(item.surface_id, item.fixed_material_id or item.preset_id, item.thickness_m, item.cavity_m, item.extras)
              for item in result.surfaces]
    if not (folder / ENDPOINT_FILE).is_file():
        return [*lines, NO_ENDPOINT]
    record = read_direct_endpoint(folder)
    if changed := endpoint_stale_reasons(folder, project.gradient_id, record):
        return [*lines, f"終點算的是另一份結果，已經過期：{'、'.join(changed)}"]
    return [*lines, *endpoint_lines(record)]


def _stale(folder: Path, result: GradientResult) -> str | None:
    """結果檔跟兩本帳對不上就不印分數。"""
    books = ((LEDGER_FILE, result.ledger_sha256), (TEMPLATES_FILE, result.template_ledger_sha256))
    changed = [name for name, digest in books if file_sha256(folder / name) != digest]
    return f"選定結果跟帳本對不上（{'、'.join(changed)} 改過），不印分數" if changed else None


def _scores(components: Components) -> list[str]:
    return [f"  {label} {_number(getattr(components, name))}" for label, name in _CATEGORIES]


def _legacy(folder: Path) -> list[str]:
    project = read_legacy_project(folder)
    lines = [f"搜尋 {project.gradient_id}（舊流程，只能看）", f"開始 {project.started_at}，用途 {project.purpose}"]
    if not (folder / RESULT_FILE).is_file():
        return [*lines, NOT_FINISHED]
    result = read_legacy_result(folder)
    lines += [f"搜尋總分 {_number(result.value)}，停在：{result.stop_reason}", "選定的配置："]
    lines += [_surface(item.surface_id, item.preset_id, item.thickness_m, item.cavity_m, None) for item in result.surfaces]
    if not (folder / ENDPOINT_FILE).is_file():
        return [*lines, NO_ENDPOINT]
    return [*lines, f"終點 {read_legacy_endpoint(folder).finished_at}：當時匯出的方案還在，可以另外算 04"]


# ---- 終點：兩份正式 04 並排 ----

def _word(code: str) -> str:
    return _WORDS.get(code, code)


def _total(scores: FormalScores) -> str:
    return f"沒有總分（{_word(scores.status.value)}）" if scores.total is None else _number(scores.total)


def _state(scores: FormalScores, key: str) -> str:
    state, reasons = _word(scores.states[key]), "、".join(map(_word, dict.fromkeys(scores.reasons.get(key, ()))))
    return f"{state}（{reasons}）" if reasons else state


def _gained(original: float | None, chosen: float | None) -> str:
    return "不可估" if original is None or chosen is None else f"{original - chosen:+.12g}"


def _cost(value: float | None) -> str:
    return "不可估" if value is None else f"{value:.12g}"


def _breach(breach: FloorBreach) -> str:
    """一條硬底線：哪一項、最差多少、上限多少、哪兩支聲道、哪個座位；沒有數字的只印哪一項。"""
    if breach.worst is None or breach.limit is None:
        return _word(breach.reason)
    where = "，".join(part for part in ("對".join(map(_word, breach.roles or ())), f"座位 {breach.receiver_id}" if breach.receiver_id else "") if part)
    unit = _word(breach.unit or "")
    return f"{_word(breach.reason)}：最差 {breach.worst:.6g} {unit}，上限 {breach.limit:.6g} {unit}" + (f"（{where}）" if where else "")


def _pressure_line(gap: PressureGap | None) -> str:
    if gap is None:
        return "  低頻聲壓：這一次沒有搜尋的複數聲壓可以對，沒有比"
    low = "沒有這一段的頻率" if gap.max_below_100_hz_db is None else f"{gap.max_below_100_hz_db:.6g} dB"
    return (f"  低頻聲壓（搜尋對正式 04，逐喇叭、逐座位、逐頻，只列出來、不拿來擋）：平均差 {gap.mean_db:.6g} dB、"
            f"最大差 {gap.max_db:.6g} dB（{gap.max_at_hz:g} Hz）、{LOW_BAND_HZ:g} Hz 以下最大差 {low}")


def endpoint_lines(record: DirectEndpointRecord) -> list[str]:
    """直接求解的終點一節：選定規格與原牆兩份正式 04 的六類、有沒有評出來、比原牆改善多少、搜尋跟正式差多少。照存的印，不求值。"""
    head = f"終點正式 04 重算（{record.finished_at}，引擎 {record.engine_commit or '沒記'}）："
    files = f"  選定規格的正式 04 在 {record.chosen.report_file}，原牆的在 {record.original.report_file}"
    chosen, original = record.chosen.scores, record.original.scores
    if chosen is None or original is None:
        return [head, files, "  這份終點沒有抄分數，請開那兩份 04 報告看"]
    lines = [head, files, "  兩份各自完整重算一次，低頻是照真的厚度重新解的，沒有用搜尋算過的數字",
             f"  總分（越低越好）：選定規格 {_total(chosen)}、原牆 {_total(original)}；改善（原牆減選定，正數是變好）"
             f"{_gained(original.total, chosen.total)}",
             "  逐類表：類別｜選定規格代價｜原牆代價｜改善｜選定規格評出來沒有｜原牆評出來沒有"]
    lines += [f"    {label}｜{_cost(chosen.categories[key])}｜{_cost(original.categories[key])}｜"
              f"{_gained(original.categories[key], chosen.categories[key])}｜{_state(chosen, key)}｜{_state(original, key)}"
              for key, label in _FORMAL_LABELS.items()]
    for name, scores in (("選定規格", chosen), ("原牆", original)):
        if scores.floor_breaches:
            lines += [f"  {name}超過硬底線，正式評分淘汰、不排名：", *(f"    {_breach(item)}" for item in scores.floor_breaches)]
    lines += [f"  搜尋的總分 {_cost(record.search_total)}；搜尋減正式 {_gained(record.search_total, chosen.total)}（只列出來，好壞以正式 04 為準）",
              _pressure_line(record.pressure_gap)]
    if reused := [name for name, run in (("選定規格", record.chosen), ("原牆", record.original)) if run.reused]:
        lines.append(f"  {'、'.join(reused)}沿用同一版、同一份內容算好的 04，這一次沒有重算")
    return [*lines, f"  匯出方案：{record.exported_scheme}（SHA-256 {record.exported_scheme_sha256}）",
            *([] if record.seconds is None else [f"  秒數：{record.seconds:.1f}"])]
