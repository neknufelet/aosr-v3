"""從同一場已存細算與擺位檢查，整理 04 可以切換的方案。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path

import pydantic_core

from aosr.config.quality_targets import QualityTargets
from aosr.gui.build_list import build_list
from aosr.gui.result_summary import _low_frequency_figure, _reflection, build_summary
from aosr.gui.result_view import ResultView, _frequency_plot_data, frequency_responses_for
from aosr.gui.search_view import search_path
from aosr.gui.zone_result import BaselineRefused, derive_baseline, is_zoned
from aosr.reporting.result import PurposeSettings, ResultOrigin, SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.contract import QualityCategory
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.low_frequency_response_cost import settings_fingerprint as low_frequency_settings_fingerprint
from aosr.scoring.low_frequency_three_axis_contract import THREE_AXIS_EVALUATOR_VERSION, THREE_AXIS_SCORE_VERSION
from aosr.search.labels import STABILITY_LIMITATION
from aosr.search.placement_stability import PointOutcome, StabilityArithmetic, report_arithmetic
from aosr.search.placement_stability_attach import _read_refined, fresh_summary
from aosr.search.placement_stability_record import (
    PointRecord, StabilitySummary, attachment_path, is_stale, read_summary, scheme_hash,
)
from aosr.search.refine import RefineRow
from aosr.search.report_comparison import read_refinement_rows, scored_refinements
from aosr.search.run import IdentityChanged, SearchStatus
from aosr.search.store import SearchIdentity, SearchStore


GROUP_NAMES = ("A 組", "B 組", "C 組")
_SEARCH_ORIGINS = ("search_candidate", "search_baseline")
# 名次不是現在的低頻尺排的（#2161）：頁面上的分數用現在的尺重量過，兩邊不能講誰好誰壞。
OLD_RULER_NOTICE = "這幾組的低頻評分條件和現在不同，原搜尋名次只供查閱。"
# 有一組不是這場搜尋那一版程式（或那一份物理）算的：讀不進來，剩下的也湊不成完整的名次。
MIXED_NOTICE = "有一組和這場搜尋的計算條件不同，原搜尋名次只供查閱。"
_READING_NOTE = "原搜尋的候選，只供查閱。"
_STABILITY_UNCONFIRMED = "無法確認 2 公分擺位檢查和現在的評分條件相同，因此不列出。"


@dataclass(frozen=True)
class _ChoiceSet:
    ranked: tuple[RefineRow, ...]
    arithmetic: StabilityArithmetic | None
    available: tuple[tuple[str, RefineRow, SchemeResult], ...]
    stability_unconfirmed: bool  # 有做完的 2 公分檢查，核不出跟現在同一把尺，沒採用
    mixed: bool  # 有一組不是這場搜尋的程式或物理算的


def present_low_fingerprint(registry: QualityTargets, purpose: str) -> str | None:
    """現在的登記簿量這個用途的低頻會記的設定指紋；查不到就是 None，任何存檔都對不上。"""
    try:
        return low_frequency_settings_fingerprint(registry.stage_one(purpose))
    except (KeyError, TypeError, ValueError):
        return None


def _low_on_present_ruler(outer: str | None, payload: object, present: str | None) -> bool:
    """存的低頻分數是不是現在這把三項低頻尺算的：類別外層、低頻資料裡兩份設定指紋與量測、分數版本都要對上。

    不可估（沒有數字進總分）的就沒有兩把尺的問題。"""
    return payload is None or (
        isinstance(payload, LowFrequencyResponsePayload) and present is not None
        and outer == payload.settings_fingerprint == present
        and payload.evaluation.evaluator_version == THREE_AXIS_EVALUATOR_VERSION and payload.score_version == THREE_AXIS_SCORE_VERSION)


@dataclass(frozen=True)
class _PointIdentity:
    origin: ResultOrigin
    identity: SearchIdentity
    scheme_hash: str
    present: bool


def _part(document: object, name: str) -> object:
    if not isinstance(document, dict) or name not in document:
        raise ValueError(f"移位點檔缺 {name}")
    return document[name]


def _point_on_present_ruler(document: object, present: str | None) -> bool:
    """移位點檔裡每一筆低頻頻響都要過；其他類不看。"""
    evaluations = _part(_part(document, "candidate"), "evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("移位點檔的各類結果不是清單")
    for item in evaluations:
        if _part(item, "category") != QualityCategory.LOW_FREQUENCY_RESPONSE.value:
            continue
        saved, outer = _part(item, "payload"), _part(item, "settings_fingerprint")
        payload = None if saved is None else LowFrequencyResponsePayload.model_validate_json(json.dumps(saved))
        if not _low_on_present_ruler(outer if isinstance(outer, str) else None, payload, present):
            return False
    return True


@lru_cache(maxsize=1024)
def _point_identity(path: Path, _stamp: tuple[int, int, int, int], present: str | None) -> _PointIdentity:
    """一場最多幾十個點檔，同一份檔只讀一次；鍵同 search_best.BestCache。

    只驗認出處、程式與低頻尺要看的幾格，各用原本的型別；其餘（逐點聲場等十幾 MB）不建。"""
    document: object = pydantic_core.from_json(path.read_bytes())
    identity = SearchIdentity(str(_part(document, "physics_identity")), str(_part(document, "program_fingerprint")),
                              PurposeSettings.model_validate(_part(document, "purpose_settings")))
    return _PointIdentity(ResultOrigin.model_validate(_part(document, "origin")), identity,
                          scheme_hash(Scheme.model_validate(_part(document, "scheme"))), _point_on_present_ruler(document, present))


def _point_confirmed(store: SearchStore, point: PointRecord, present: str | None) -> bool:
    """這個移位點是這場搜尋、這個移位、現在的低頻尺算的；沒有存檔的點（放不下，沒有算）只要沒有分數就不必核。"""
    if point.result_file is None:
        return point.total_cost is None
    path = attachment_path(store.path, point.result_file)
    stat = path.stat()
    stored = _point_identity(path, (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns), present)
    expected = ResultOrigin.model_validate({"kind": "search_placement_shift", "search_id": store.search_id,
                                            "trial_number": point.trial_number, "shift_name": point.shift_name})
    return stored == _PointIdentity(expected, store.identity, point.scheme_hash or "", True)


def _stability_confirmed(store: SearchStore, saved: StabilitySummary, present: str | None) -> bool:
    """摘要的結論真的是它記的那些點算出來的，而且每個點都是現在的尺：摘要自己不記低頻尺，要看點檔（#2161 審查第二輪）。"""
    try:
        outcomes: dict[int | None, dict[str, PointOutcome]] = {}
        for point in saved.points:
            outcomes.setdefault(point.trial_number, {})[point.shift_name] = point.as_outcome()
        return (report_arithmetic(saved.selection.finalists, outcomes) == saved.arithmetic
                and all(_point_confirmed(store, point, present) for point in saved.points))
    except (OSError, ValueError, KeyError):
        return False


def _stability(store: SearchStore, present: str | None) -> tuple[StabilityArithmetic | None, bool]:
    """可以採用的 2 公分檢查；另回「有做完的檢查、但核不出跟現在同一把尺」。"""
    try:
        saved = read_summary(store.path)
        if saved is None or saved.state != "done" or saved.arithmetic is None:
            return None, False
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
        if is_stale(saved, fresh_summary(store, status)):
            return None, False
    except (OSError, ValueError):
        return None, False
    return (saved.arithmetic, False) if _stability_confirmed(store, saved, present) else (None, True)


def _saved(store: SearchStore, number: int | None) -> SchemeResult | None:
    try:
        path = store.refine_result_path(number)
        if path.is_symlink() or path.parent.is_symlink() or store.scheme_path_for(path).is_symlink():
            return None
        return _read_refined(store, number)[1]
    except (OSError, ValueError):
        return None


def _preview(saved: SchemeResult) -> dict[str, object]:
    responses = tuple(item for item in frequency_responses_for(saved.scheme, saved.pairs)
                      if item.receiver_role == "primary")
    pieces = None
    if is_zoned(saved.scheme):
        try:
            pieces = build_list(derive_baseline(saved.scheme), saved.scheme, ())
        except BaselineRefused:
            pass
    return {
        "frequency_responses": [item.model_dump(mode="json") for item in responses],
        "frequency_plot_data": _frequency_plot_data(responses),
        "figures": [figure.model_dump() for figure in (
            _low_frequency_figure(saved, "low_frequency"), _low_frequency_figure(saved, "seats"), _reflection(saved))],
        "build": pieces.model_dump() if pieces is not None else None,
    }


def _comparison(row: RefineRow, recommended: RefineRow, worst: dict[int | None, float]) -> str:
    better, worse = [], []
    score, rec_score = row.total_cost, recommended.total_cost
    if score is not None and rec_score is not None:
        if score < rec_score:
            better.append("原擺位扣分較少")
        elif score > rec_score:
            worse.append("原擺位扣分較多")
    moved, rec_moved = worst.get(row.trial_number), worst.get(recommended.trial_number)
    if moved is None or rec_moved is None:
        worse.append("挪 2 公分缺完整對照")
    elif moved < rec_moved:
        better.append("挪 2 公分時最差扣分較少")
    elif moved > rec_moved:
        worse.append("挪 2 公分時最差扣分較多")
    return f"優點 {'、'.join(better) or '這兩項沒有領先'}，代價 {'、'.join(worse) or '這兩項沒有較差'}。"


def _stability_note(arithmetic: StabilityArithmetic | None, groups: dict[int | None, str]) -> str:
    winner = arithmetic.minimax_winner if arithmetic else None
    if winner is None or arithmetic is None:
        return "沒有存下可用的 2 公分擺位檢查。"
    bounds = next((item for item in arithmetic.finalists if item.finalist == winner), None)
    costs = f"（原擺位扣分 {winner.original_cost:.4f}，挪動後最差 {bounds.worst:.4f}）" if bounds else ""
    name = groups.get(winner.trial_number, "另一組")
    return f"擺位搜尋時 {name} 最穩{costs}。貼材後尚未另存擺位檢查。{STABILITY_LIMITATION}"


def _ordered_choices(store: SearchStore, ranked: tuple[RefineRow, ...],
                     arithmetic: StabilityArithmetic | None, unconfirmed: bool) -> _ChoiceSet:
    winner = arithmetic.minimax_winner if arithmetic else None
    stable_row = next((row for row in ranked if winner is not None and row.trial_number == winner.trial_number), None)
    ordered = (stable_row, *(row for row in ranked if row != stable_row)) if stable_row is not None else ranked
    available, mixed = [], False
    for name, row in zip(GROUP_NAMES, ordered):
        try:
            saved = _saved(store, row.trial_number)
        except IdentityChanged:
            mixed = True
            continue
        # 逐點資料是預覽的必要條件；略過讀不全的一組也保留其他組的名稱。
        if saved is not None and all(pair.report.points is not None for pair in saved.pairs):
            available.append((name, row, saved))
    return _ChoiceSet(ranked, arithmetic, tuple(available), unconfirmed, mixed)


def _on_present_ruler(saved: SchemeResult, registry: QualityTargets) -> bool:
    """這一組存的低頻分數是不是現在這把三項低頻尺算的；沒評低頻那一類的就沒有兩把尺的問題。"""
    present = present_low_fingerprint(registry, saved.scheme.purpose)
    return all(_low_on_present_ruler(item.settings_fingerprint, item.payload, present) for item in saved.candidate.evaluations
               if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE)


def _reading_cards(opened: SchemeResult, choices: _ChoiceSet) -> dict[str, object]:
    """名次不能跟現在的分數配：各組照樣能切換查閱，不標推薦與最好，也不講誰扣分多。"""
    cards: list[dict[str, object]] = []
    for name, _row, saved in choices.available:
        current = saved.origin == opened.origin
        cards.append({"label": name, "current": current, "recommended": False, "top_score": False,
                      "note": _READING_NOTE, "preview": None if current else _preview(saved)})
    checked = choices.arithmetic is not None or choices.stability_unconfirmed
    return {"cards": cards, "notice": MIXED_NOTICE if choices.mixed else OLD_RULER_NOTICE,
            "stability_note": _STABILITY_UNCONFIRMED if checked else _stability_note(None, {})}


def _cards(opened: SchemeResult, choices: _ChoiceSet, registry: QualityTargets) -> dict[str, object]:
    if choices.mixed or not all(_on_present_ruler(saved, registry) for _name, _row, saved in choices.available):
        return _reading_cards(opened, choices)
    recommended = choices.available[0][1]
    arithmetic = choices.arithmetic
    winner = arithmetic.minimax_winner if arithmetic else None
    stable = winner is not None and recommended.trial_number == winner.trial_number
    incomplete = {item.finalist.trial_number for item in arithmetic.minimax_incomplete} if arithmetic else set()
    worst = {item.finalist.trial_number: item.worst for item in arithmetic.finalists
             if item.finalist.trial_number not in incomplete and isfinite(item.worst)} if arithmetic else {}
    cards: list[dict[str, object]] = []
    for name, row, saved in choices.available:
        current = saved.origin == opened.origin
        recommendation = "挪 2 公分時最差扣分最少。" if stable else "讀得到的細算裡分數最高。"
        note = recommendation if row == recommended else _comparison(row, recommended, worst)
        cards.append({"label": name, "current": current, "recommended": row == recommended,
                      "top_score": row == choices.ranked[0], "note": note, "preview": None if current else _preview(saved)})
    groups = {row.trial_number: name for name, row, _saved_result in choices.available}
    return {"cards": cards, "stability_note": _STABILITY_UNCONFIRMED if choices.stability_unconfirmed
            else _stability_note(arithmetic, groups)}


def _result_choices(data_dir: Path, opened: SchemeResult, present: str | None) -> _ChoiceSet | None:
    """只有結果出處能對上同一場、同一組細算，才帶回其他候選。單跑不靠房名猜配對。``present`` 是現在的低頻設定指紋。"""
    origin = opened.origin
    if origin.search_id is None or origin.kind not in _SEARCH_ORIGINS:
        return None
    try:
        store = SearchStore.open(search_path(data_dir / "searches", origin.search_id))
        saved = _saved(store, origin.trial_number)
        if saved is None or (saved.scheme, saved.pairs, saved.physics_identity, saved.purpose_settings) != (
                opened.scheme, opened.pairs, opened.physics_identity, opened.purpose_settings):
            return None
        ranked = tuple(row for row in scored_refinements(read_refinement_rows(store))
                       if row.total_cost is not None and isfinite(row.total_cost))
        choices = _ordered_choices(store, ranked, *_stability(store, present))
        return choices if choices.available else None
    except (OSError, ValueError, IdentityChanged):  # 打開的這一組在搜尋資料夾裡已經換成別版程式算的
        return None


def result_group(data_dir: Path, opened: SchemeResult, present: str | None) -> str:
    choices = _result_choices(data_dir, opened, present)
    if choices is None:
        return ""
    return next((name for name, _row, saved in choices.available if saved.origin == opened.origin), "")


def result_summary_fields(data_dir: Path, result: SchemeResult, view: ResultView,
                          registry: QualityTargets) -> dict[str, object]:
    fields: dict[str, object] = {"summary": build_summary(result, view, registry).model_dump()}
    if choices := _result_choices(data_dir, result, present_low_fingerprint(registry, result.scheme.purpose)):
        fields["result_choices"] = _cards(result, choices, registry)
    elif result.origin.kind in _SEARCH_ORIGINS:
        fields["result_choices"] = {"cards": [], "notice": "讀不到搜尋推薦。"}
    return fields
