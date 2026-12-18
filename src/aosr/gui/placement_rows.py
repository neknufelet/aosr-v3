"""02「搜擺位結果」（#1342 設計稿 IA02）：一場第二階段搜擺位的收斂、細算前 5 組，與選中那一組的兩張圖。

收斂：搜尋帳裡每一題的分數（越低越好）、目前第一名是第幾題、之後連續幾題沒更好（照搜尋狀態檔）。
前 5 組：細算帳裡有分數的照總代價排，逐組挑相隔至少 20 公分的擺位（原方案有分也一起排）；每組列三個距離、合分、
主位低頻起伏（兩支取較差）、座位間差異（兩支取較差）、主位窗內最強反射（兩支取較強）。
選中那一組：主位與每一個周圍座位 20～200 Hz 頻響（左右兩支能量平均成一條），主位早期反射每一條一根（牆名照前後左右），
顫動回音照評分那一道的警戒列出是哪兩面牆。數字都是細算結果檔自己的，這裡不重算。
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import TracebackType

import pydantic_core
from pydantic import TypeAdapter

from aosr.config.quality_targets import QualityPurpose
from aosr.gui.labels import LABELS
from aosr.gui.placement_figures import candidate_of, measured_extras, payload_of, read_registry, three_axes, zone_strongest
from aosr.gui.plan_objects import plan_objects
from aosr.gui.plan_view import plan_outline
from aosr.gui.result_view import frequency_responses_for
from aosr.gui.search_best import _check_origin, _setting
from aosr.gui.search_clock import search_clock
from aosr.gui.search_openings import purpose_label
from aosr.gui.wall_words import front_wall_guess, reflection_words
from aosr.reporting.display import level_db
from aosr.reporting.result import PairResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.contract import CandidateEvaluation, QualityCategory
from aosr.scoring.low_frequency_response_contract import LegacyLowFrequencyResponsePayload, LowFrequencyResponsePayload
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from aosr.scoring.reflections_cost import _flutter_reason, _flutter_scan
from aosr.search import ledger
from aosr.search.placement_distance import PlacementCm, is_distinct, placement_cm
from aosr.search.refine import RefineLedger
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore

TOP = 5
LOW_HZ, HIGH_HZ = 20.0, 200.0
ZONES = ("front", "lateral", "rear", "vertical")


class PlacementRefused(ValueError):
    """搜擺位結果讀不出來的原因（白話，直接給人看）。"""


def _status(store: SearchStore) -> SearchStatus:
    try:
        return SearchStatus.model_validate_json(store.status_path.read_bytes())
    except FileNotFoundError:
        return SearchStatus()


def _read_trials(store: SearchStore) -> tuple[ledger.LedgerRow, ...]:
    """帳還沒建就是空的。"""
    try:
        _, rows = ledger.Ledger.read(store.ledger_path)
    except FileNotFoundError:
        return ()
    return tuple(rows)


_FAST_DIGITS = 4300  # pydantic 解析器自己寫死的數字長度上限（pydantic_core 2.46.5 實測，不跟 Python 的整數上限走）


def _decode(raw: bytes) -> object:
    """結果檔的 JSON（一份約 12 MB）。先用 pydantic 帶的解析器（快約 4 倍，#2017）：它收下的，標準庫一定也收、而且讀到的逐位相同
    （考卷 ``test_gui_placement_rows_decode``）；它不收的（壞檔，以及 BOM、UTF-16、單獨的代理字元、太深的巢狀這幾種標準庫照收的）
    一律交回標準庫重讀，收不收、讀到什麼、讀不到那一句都跟原本一樣。
    這一個行程把 Python 的整數位數上限調得比 pydantic 那一支還嚴時，它會收下標準庫拒收的長整數，所以直接用標準庫（不動全域上限）。"""
    limit = sys.get_int_max_str_digits()
    if 0 < limit < _FAST_DIGITS:
        return json.loads(raw)
    try:
        return pydantic_core.from_json(raw)
    except ValueError:
        return json.loads(raw)


def _once[T](read: Callable[[], T]) -> Callable[[], T]:
    """一次讀結果裡只真的讀一次（#2017：登記簿原本每一組重讀一次）。讀不到的那個錯也記著：之後每一組叫到照樣丟同一個錯，
    跟原本每組各讀一次一樣逐組進讀不到；沒有一組叫到就不讀。每次丟之前把堆疊與 args 還原成第一次的樣子：
    同一個錯重丟會一層層疊堆疊，呼叫端改了 args 也會帶到下一組。"""
    kept: list[T] = []
    failed: list[tuple[Exception, TracebackType | None, tuple[object, ...]]] = []

    def cached() -> T:
        if not kept and not failed:
            try:
                kept.append(read())
            except Exception as error:
                failed.append((error, error.__traceback__, error.args))
        if failed:
            remembered, trace, args = failed[0]
            remembered.args = args
            raise remembered.with_traceback(trace)
        return kept[0]
    return cached


def _document(store: SearchStore, trial: int | None) -> dict[str, object]:
    document = _decode(store.refine_result_path(trial).read_bytes())
    if not isinstance(document, dict):
        raise PlacementRefused("細算結果檔不是一份結果")
    return document


def _low_frequency(document: dict[str, object]) -> tuple[float | None, float | None]:
    """結果檔那一份（照舊的呼叫法）：主位低頻起伏與座位間差異（dB），見 :func:`_low_frequency_of`。"""
    return _low_frequency_of(candidate_of(document))


def _low_frequency_of(candidate: CandidateEvaluation) -> tuple[float | None, float | None]:
    """主位低頻起伏與座位間差異（dB），兩支各自量、取較差；這一類沒算出來就空著。"""
    payload = payload_of(candidate, QualityCategory.LOW_FREQUENCY_RESPONSE)
    if not isinstance(payload, LowFrequencyResponsePayload | LegacyLowFrequencyResponsePayload):
        return None, None
    return max(payload.ripples_db.values(), default=None), max(payload.seat_differences_db.values(), default=None)


def _strongest(candidate: CandidateEvaluation) -> float | None:
    payload = payload_of(candidate, QualityCategory.REFLECTIONS_AND_ECHO)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return None
    levels = [path.broadband_level_db for channel in payload.channels if channel.is_primary
              for path in channel.reflections if path.within_window and path.broadband_level_db is not None]
    return max(levels) if levels else None


def placement_progress(store: SearchStore, status: SearchStatus) -> dict[str, object]:
    """畫面需要的題數與最佳紀錄，保留搜尋自己存下的判斷。"""
    return {"asked": status.asked, "budget": store.settings.budget, "best_trial": status.best_trial,
            "best_score": status.best_score, "streak": status.streak, "search_state": status.state,
            "scored": status.computed - sum(status.excluded.values()), "skipped": status.illegal,
            "search_seconds": sum(status.search_seconds.values()) if status.timed_from_start else None,
            "excluded": sum(status.excluded.values()), "timed_out": len(status.timed_out),
            **search_clock(status, store.settings.budget)}


def read_placement_progress(folder: Path) -> dict[str, object]:
    store = SearchStore.open(folder)
    return placement_progress(store, SearchStatus.model_validate_json(store.status_path.read_bytes()))


def placement_rows(folder: Path) -> dict[str, object]:
    """回收斂、初搜與可用的細算擺位，以及讀不回的細算名次與原因。"""
    store = SearchStore.open(folder)
    status = _status(store)
    trials = _read_trials(store)
    params = {row.trial_number: dict(row.params_m) for row in trials}
    scored_trials = [(row.trial_number, row.score) for row in trials if row.outcome == "scored" and row.score is not None]
    ranking = sorted(scored_trials, key=lambda item: (item[1], item[0]))[:TOP]
    progress = {**placement_progress(store, status), "trials": [[trial, score] for trial, score in scored_trials],
                "search_rows": [{"trial": trial, "total": score, "params": params[trial]} for trial, score in ranking]}
    try:
        book = RefineLedger.read_status(store.refine_ledger_path)
    except FileNotFoundError:
        return {"rows": [], **progress}
    scored = sorted((row for row in book.rows if row.outcome == "scored" and row.total_cost is not None),
                    key=lambda row: (row.total_cost,))
    rows: list[dict[str, object]] = []
    read_errors: list[dict[str, object]] = []
    selected: list[PlacementCm] = []
    locked, registry = store.settings.layout.seat_locked, _once(read_registry)
    for rank, row in enumerate(scored, start=1):
        item: dict[str, object] = {"trial": row.trial_number, "total": row.total_cost,
                                   "params": params.get(row.trial_number) if row.trial_number is not None else None}
        try:
            document = _document(store, row.trial_number)
            scheme = Scheme.model_validate(document["scheme"])
            points = placement_cm(scheme, seat_locked=locked)
            candidate = candidate_of(document)
            ripple, seats = _low_frequency_of(candidate)
            item |= {"ripple_db": ripple, "seats_db": seats, "reflection_db": _strongest(candidate),
                     # 卡片與並排比（#2009）：三項低頻拆項、四區各自最強的早期反射、另外三類存下的原始量。
                     "axes": three_axes(candidate, store.project.purpose, registry), "measured": measured_extras(candidate),
                     "zones": zone_strongest(candidate, reflection_words(scheme))}
        except (OSError, ValueError, KeyError) as error:
            read_errors.append({"rank": rank, "trial": row.trial_number, "problem": f"細算結果讀不到：{error}"})
            continue
        if not is_distinct(points, selected):
            continue
        selected.append(points)
        rows.append(item)
        if len(rows) == TOP:
            break
    note = ""
    if status.refine.state == "stopped" and len(rows) < TOP:
        has_alternative = len(rows) > 1 or bool(rows and read_errors and read_errors[0]["rank"] == 1)
        note = ("其餘" if has_alternative else "") + "沒有明顯不同的備選"
    return {"rows": rows, "read_errors": read_errors, "alternatives_note": note, **progress, **_searched_purpose(store)}


def _searched_purpose(store: SearchStore) -> dict[str, object]:
    """這一場搜尋是照哪一套用途搜的、當時快照裡的四區門檻（#2009：比較表並列「搜尋時用」與「目前檢視」）。"""
    purpose = QualityPurpose.model_validate(store.identity.purpose_settings.content)
    try:
        thresholds: dict[str, float] | None = {zone: _setting(purpose, f"zone_threshold_db.{zone}", "dB") for zone in ZONES}
    except ValueError:
        thresholds = None
    return {"searched_purpose": {"name": store.project.purpose, "label": purpose_label(store.project.purpose),
                                 "thresholds_db": thresholds}}


def _seat_curves(document: dict[str, object]) -> list[dict[str, object]]:
    """每一個座位一條（主位在前）：左右兩支的能量平均，只留 20～200 Hz。"""
    scheme = Scheme.model_validate(document["scheme"])
    pairs = TypeAdapter(tuple[PairResult, ...]).validate_python(document["pairs"])
    responses = frequency_responses_for(scheme, pairs)
    primary = scheme.receiver_set.primary.receiver_id
    seats: dict[str, dict[float, list[float]]] = {}
    for response in responses:
        bucket = seats.setdefault(response.receiver_id, {})
        for point in response.points:
            if LOW_HZ <= point.frequency_hz <= HIGH_HZ and (point.level_db is None or math.isfinite(point.level_db)):
                bucket.setdefault(point.frequency_hz, []).append(
                    0.0 if point.level_db is None else 10 ** (point.level_db / 10))
    curves = []
    for receiver, levels in sorted(seats.items(), key=lambda item: (item[0] != primary, item[0])):
        points = [[frequency, level_db(sum(values) / len(values))] for frequency, values in sorted(levels.items())]
        curves.append({"receiver": receiver, "primary": receiver == primary, "points": points})
    return curves


def _reflections(document: dict[str, object], purpose: QualityPurpose,
                 candidate: CandidateEvaluation | None = None) -> dict[str, object]:
    """主位窗內的每一條反射（兩支喇叭都列）：延遲、比直達聲低多少、是哪幾面牆、有沒有超過那一區的門檻。"""
    payload = payload_of(candidate or candidate_of(document), QualityCategory.REFLECTIONS_AND_ECHO)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return {"error": "這一組沒有存反射資料"}
    names = reflection_words(Scheme.model_validate(document["scheme"]))
    thresholds = {zone: _setting(purpose, f"zone_threshold_db.{zone}", "dB") for zone in ZONES}
    paths = []
    for channel in payload.channels:
        if not channel.is_primary:
            continue
        for path in channel.reflections:
            if not path.within_window or path.broadband_level_db is None:
                continue
            paths.append({"delay_ms": path.relative_direct_delay_s * 1000, "level_db": path.broadband_level_db, "zone": path.zone.value,
                          "order": path.order, "walls": [names.get(wall, wall) for wall in path.wall_sequence],
                          "over": path.broadband_level_db > thresholds[path.zone.value]})
    alerts, unassessed = _flutter_scan(payload, purpose)
    flutter = sorted({"–".join(names.get(wall, wall) for wall in alert.walls) for alert in alerts})
    evaluated = any(band.nominal_center_hz in payload.flutter_alert_band_centers_hz and _flutter_reason(band) is None
                    for pair in payload.wall_pairs for band in pair.bands)
    return {"error": "", "window_ms": payload.window_upper_ms,
            "threshold_db": next(iter(thresholds.values())) if len(set(thresholds.values())) == 1 else None,
            "thresholds_db": thresholds, "threshold_labels": {zone: LABELS[zone] for zone in ZONES},
            "paths": paths, "flutter": flutter,
            "flutter_evaluated": evaluated, "flutter_unassessed_bands": len(unassessed)}


def placement_detail(folder: Path, trial: int | None) -> dict[str, object]:
    """選中那一組的兩張圖要的數字；只給細算過的那幾組。"""
    store = SearchStore.open(folder)
    try:
        book = RefineLedger.read_status(store.refine_ledger_path)
    except FileNotFoundError as error:
        raise PlacementRefused("這一場還沒有細算結果") from error
    if not any(row.trial_number == trial and row.outcome == "scored" for row in book.rows):
        raise PlacementRefused(f"試算 {trial} 沒有細算結果")
    document = _document(store, trial)
    purpose = QualityPurpose.model_validate(store.identity.purpose_settings.content)
    front = None if trial is None else store.settings.layout.front_wall
    return _placement_view(document, store, purpose, front)


def search_placement(folder: Path, trial: int) -> dict[str, object]:
    """搜尋中目前最好的那一題，用已存的資料畫。"""
    store = SearchStore.open(folder)
    document = _decode(store.candidate_path(trial).read_bytes())
    if not isinstance(document, dict):
        raise PlacementRefused("搜尋結果檔不是一份結果")
    _check_origin(document, store.search_id, str(trial))
    purpose = QualityPurpose.model_validate(store.identity.purpose_settings.content)
    return _placement_view(document, store, purpose, store.settings.layout.front_wall)


def placement_for_trial(folder: Path, trial: str) -> dict[str, object]:
    search_trial = trial.removeprefix("search-")
    if search_trial != trial and search_trial.isascii() and search_trial.isdigit():
        return search_placement(folder, int(search_trial))
    if trial == "baseline" or (trial.isascii() and trial.isdigit()):
        return placement_detail(folder, None if trial == "baseline" else int(trial))
    raise PlacementRefused("試算編號要是整數或 baseline")


def _placement_view(
    document: dict[str, object], store: SearchStore, purpose: QualityPurpose, front: str | None,
) -> dict[str, object]:
    candidate = candidate_of(document)
    ripple, seats = _low_frequency_of(candidate)
    result = {"curves": _seat_curves(document), "reflections": _reflections(document, purpose, candidate),
              "placed": _placed(document, front), "ripple_db": ripple, "seats_db": seats,
              "reflection_db": _strongest(candidate)}
    try:
        baseline = _decode(store.baseline_path.read_bytes())
        if not isinstance(baseline, dict):
            raise PlacementRefused("原方案結果檔不是一份結果")
        _check_origin(baseline, store.search_id, "baseline")
        original = next((curve for curve in _seat_curves(baseline) if curve["primary"]), None)
    except (OSError, ValueError, KeyError):
        original = None
    return {**result, "original": original}


def _placed(document: dict[str, object], front: str | None) -> dict[str, object]:
    """寫回方案用的前牆、喇叭與座位座標。原方案的前牆沿用 02 依主位面向判定的規則。"""
    scheme = Scheme.model_validate(document["scheme"])
    return {"front_wall": front or front_wall_guess(scheme),
            "speakers": {key: {"x": point.x, "y": point.y, "z": point.z} for key, point in scheme.speakers.items()},
            "receivers": {point.receiver_id: list(point.position_m) for point in scheme.receiver_set.points},
            "primary_m": list(scheme.receiver_set.primary.position_m),
            "scene": scheme.scene.model_dump(mode="json"),
            "channel_group": scheme.channel_group.model_dump(mode="json"),
            "receiver_set": scheme.receiver_set.model_dump(mode="json"),
            "speaker_setup": scheme.speaker_setup.model_dump(mode="json") if scheme.speaker_setup else None,
            "plan": {"outline": plan_outline(scheme), **plan_objects(scheme)},
            "furniture": [item.model_dump(mode="json") for item in scheme.furniture or ()]}
