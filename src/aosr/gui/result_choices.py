"""從同一場已存細算與擺位檢查，整理 04 可以切換的方案。"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from aosr.config.quality_targets import QualityTargets
from aosr.gui.build_list import build_list
from aosr.gui.result_summary import _low_frequency_figure, _reflection, build_summary
from aosr.gui.result_view import ResultView, _frequency_plot_data, frequency_responses_for
from aosr.gui.search_view import search_path
from aosr.gui.zone_result import BaselineRefused, derive_baseline, is_zoned
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.low_frequency_response_cost import settings_fingerprint as low_frequency_settings_fingerprint
from aosr.scoring.low_frequency_three_axis_contract import THREE_AXIS_EVALUATOR_VERSION, THREE_AXIS_SCORE_VERSION
from aosr.search.labels import STABILITY_LIMITATION
from aosr.search.placement_stability import StabilityArithmetic
from aosr.search.placement_stability_attach import _read_refined, fresh_summary
from aosr.search.placement_stability_record import is_stale, read_summary
from aosr.search.refine import RefineRow
from aosr.search.report_comparison import read_refinement_rows, scored_refinements
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore


GROUP_NAMES = ("A 組", "B 組", "C 組")
_SEARCH_ORIGINS = ("search_candidate", "search_baseline")
# 名次與擺位檢查是舊低頻尺排的（#2161）：頁面上的分數用現在的尺重量過，兩邊不能講誰好誰壞。
OLD_RULER_NOTICE = "這場搜尋用的是舊的低頻算法，名次不能跟現在的分數比；這幾組只供查閱。"
_OLD_RULER_NOTE = "原搜尋的候選，只供查閱。"
_OLD_RULER_STABILITY = "擺位搜尋時的 2 公分檢查也是舊的低頻算法，不列出。"


@dataclass(frozen=True)
class _ChoiceSet:
    ranked: tuple[RefineRow, ...]
    arithmetic: StabilityArithmetic | None
    available: tuple[tuple[str, RefineRow, SchemeResult], ...]


def _stability(store: SearchStore) -> StabilityArithmetic | None:
    try:
        saved = read_summary(store.path)
        if saved is None or saved.state != "done" or saved.arithmetic is None:
            return None
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
        return None if is_stale(saved, fresh_summary(store, status)) else saved.arithmetic
    except (OSError, ValueError):
        return None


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
                     arithmetic: StabilityArithmetic | None) -> _ChoiceSet:
    winner = arithmetic.minimax_winner if arithmetic else None
    stable_row = next((row for row in ranked if winner is not None and row.trial_number == winner.trial_number), None)
    ordered = (stable_row, *(row for row in ranked if row != stable_row)) if stable_row is not None else ranked
    available = []
    for name, row in zip(GROUP_NAMES, ordered):
        saved = _saved(store, row.trial_number)
        # 逐點資料是預覽的必要條件；略過讀不全的一組也保留其他組的名稱。
        if saved is not None and all(pair.report.points is not None for pair in saved.pairs):
            available.append((name, row, saved))
    return _ChoiceSet(ranked, arithmetic, tuple(available))


def _on_present_ruler(saved: SchemeResult, registry: QualityTargets) -> bool:
    """這一組存的低頻分數是不是現在這把三項低頻尺算的：設定指紋、量測版本、分數版本都要對上。

    沒評低頻那一類、或那一類不可估（沒有數字進總分）的，就沒有兩把尺的問題；登記簿查不到這個用途一律當不是。"""
    low = [item for item in saved.candidate.evaluations
           if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE and item.payload is not None]
    try:
        present = low_frequency_settings_fingerprint(registry.stage_one(saved.scheme.purpose)) if low else ""
    except (KeyError, TypeError, ValueError):
        return False
    return all(item.settings_fingerprint == present and isinstance(item.payload, LowFrequencyResponsePayload)
               and item.payload.evaluation.evaluator_version == THREE_AXIS_EVALUATOR_VERSION
               and item.payload.score_version == THREE_AXIS_SCORE_VERSION for item in low)


def _reading_cards(opened: SchemeResult, choices: _ChoiceSet) -> dict[str, object]:
    """名次是舊尺排的：各組照樣能切換查閱，不標推薦與最好，也不講誰扣分多。"""
    cards: list[dict[str, object]] = []
    for name, _row, saved in choices.available:
        current = saved.origin == opened.origin
        cards.append({"label": name, "current": current, "recommended": False, "top_score": False,
                      "note": _OLD_RULER_NOTE, "preview": None if current else _preview(saved)})
    return {"cards": cards, "notice": OLD_RULER_NOTICE,
            "stability_note": _OLD_RULER_STABILITY if choices.arithmetic else _stability_note(None, {})}


def _cards(opened: SchemeResult, choices: _ChoiceSet, registry: QualityTargets) -> dict[str, object]:
    if not all(_on_present_ruler(saved, registry) for _name, _row, saved in choices.available):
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
    return {"cards": cards, "stability_note": _stability_note(arithmetic, groups)}


def _result_choices(data_dir: Path, opened: SchemeResult) -> _ChoiceSet | None:
    """只有結果出處能對上同一場、同一組細算，才帶回其他候選。單跑不靠房名猜配對。"""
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
        choices = _ordered_choices(store, ranked, _stability(store))
        return choices if choices.available else None
    except (OSError, ValueError):
        return None


def result_group(data_dir: Path, opened: SchemeResult) -> str:
    choices = _result_choices(data_dir, opened)
    if choices is None:
        return ""
    return next((name for name, _row, saved in choices.available if saved.origin == opened.origin), "")


def result_summary_fields(data_dir: Path, result: SchemeResult, view: ResultView,
                          registry: QualityTargets) -> dict[str, object]:
    fields: dict[str, object] = {"summary": build_summary(result, view, registry).model_dump()}
    if choices := _result_choices(data_dir, result):
        fields["result_choices"] = _cards(result, choices, registry)
    elif result.origin.kind in _SEARCH_ORIGINS:
        fields["result_choices"] = {"cards": [], "notice": "讀不到搜尋推薦。"}
    return fields
