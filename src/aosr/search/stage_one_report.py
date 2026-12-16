"""只讀第一階段搜尋帳本、狀態與候選結果；不求解。"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from aosr.reporting.result import ResultOrigin
from aosr.reporting.stage_one_result import StageOneResult, load_stage_one_result, wall_assumption_text
from aosr.reporting.stage_one_walls import uniform_absorption_shell_scheme
from aosr.scoring.contract import Feature
from aosr.scoring.contract_base import Flag
from aosr.scoring.stage_one_low_frequency_contract import IDEAL_SOURCE_ASSUMPTION_TEXT, StageOneSpeakerPayload
from aosr.search import ledger
from aosr.search.labels import SEARCH_STATES, counts_text, plan_cells_text
from aosr.search.crossover_record import TITLE as CROSSOVER_TITLE
from aosr.search.outer_status import conclusion_message
from aosr.search.report_crossover import STAGE_ONE_OUT_OF_SCOPE as CROSSOVER_OUT_OF_SCOPE
from aosr.search.report_stability import STAGE_ONE_OUT_OF_SCOPE as STABILITY_OUT_OF_SCOPE, TITLE as STABILITY_TITLE
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore
from aosr.search.stage_one_pareto import AXES_TEXT, axes_text, layer_text, pareto_layers, pareto_order
from aosr.search.stage_one_refine_report import stage_one_refine_lines
from aosr.search.stage_one_refine_record import StageOneRefineStatus, stale_conclusion_lines
from aosr.search.stage_one_post_check_report import stage_one_post_check_lines
from aosr.search.stage_one_shortlist import stage_one_shortlist_lines
from aosr.search.stage_one_time_limit import time_limit_lines
from aosr.search.stage_one_trial import single_score_folder

DECAY_NOTICE = "低頻拖尾不進自動排名，入選後要另外檢查"


@dataclass(frozen=True)
class StageOneReportRow:
    """保留帳本與讀回錯誤，壞掉的一列不妨礙其他候選。"""

    trial_number: int
    row: ledger.LedgerRow
    result: StageOneResult | None
    error: str | None
    layer: int | None = None  # 帕累托第幾層（1＝前緣）；改成三項並排以前的資料夾與不可排名的列沒有


@dataclass(frozen=True)
class StageOneSearchReport:
    """第一階段完整名次與不可排名列。"""

    wall_text: str
    status: SearchStatus
    ranked: tuple[StageOneReportRow, ...]
    excluded: tuple[StageOneReportRow, ...]
    refine_lines: tuple[str, ...] = ()
    post_check_lines: tuple[str, ...] = ()
    time_limit_lines: tuple[str, ...] = ()
    room_range: bool = False
    shortlist_lines: tuple[str, ...] = ()
    refine_state: str | None = None  # 第一階段細算摘要現在的狀態；沒有或讀不回是 None，外圈結論照網頁同一條判過期
    front_wall: Literal["x0", "xL", "y0", "yL"] | None = None  # 搜尋設定的前牆；房型格判哪個角真的切了要用
    single_score: bool = False  # 改成三項並排以前的資料夾：照舊印單一合分


def _read(store: SearchStore, row: ledger.LedgerRow, layer: int | None = None) -> StageOneReportRow:
    """結果檔要對回這一列的試算與搜尋快照；放錯檔不准把別人的峰谷印在這一列。"""
    number = row.trial_number
    try:
        result = load_stage_one_result(store.candidate_path(number))
        origin = ResultOrigin(kind="search_candidate", search_id=store.search_id, trial_number=number)
        if result.origin != origin or result.scheme.scheme_id != f"{store.search_id}-trial-{number:06d}":
            raise ValueError("結果檔的出處或方案代號不是這一列的試算")
        if (result.physics_identity, result.program_fingerprint) != (
                store.identity.physics_identity, store.identity.program_fingerprint):
            raise ValueError("結果檔的物理身分或整支程式指紋跟搜尋快照不同")
        return StageOneReportRow(number, row, result, None, layer)
    except (OSError, ValueError) as error:
        return StageOneReportRow(number, row, None, f"結果讀回失敗：{error}", layer)


def _ranked(store: SearchStore, rows: Sequence[ledger.LedgerRow]) -> tuple[StageOneReportRow, ...]:
    """三項並排：照帕累托分層的確定性順序。改成三項以前的資料夾照舊單一合分由小到大，沒有層。"""
    scored = {row.trial_number: row for row in rows if row.outcome == "scored"}
    if single_score_folder(rows):
        old = sorted(scored.values(), key=lambda row: (row.score if row.score is not None else float("inf"), row.trial_number))
        return tuple(_read(store, row) for row in old)
    points = {number: row.scores for number, row in scored.items() if row.scores is not None}
    layers = pareto_layers(points)
    return tuple(_read(store, scored[number], layers[number]) for number in pareto_order(points))


def stage_one_ranked(store: SearchStore) -> tuple[StageOneReportRow, ...]:
    """報告的順序與讀回守門；挑席只拿這一段，不碰細算摘要（壞的摘要不准擋住重新挑席）。"""
    return _ranked(store, ledger.read_for(store).rows)


def _wall_text(store: SearchStore, single_score: bool, shown: Sequence[StageOneReportRow]) -> str:
    """講搜尋真的拿去算的那一種牆：讀得回的候選自己說；都讀不回時，舊資料夾是使用者原本的牆、新的是統一空殼。"""
    if single_score:
        return wall_assumption_text(store.project)
    result = next((item.result for item in shown if item.result is not None), None)
    return wall_assumption_text(uniform_absorption_shell_scheme(store.project) if result is None else result.scheme)


def build_stage_one_report(store: SearchStore) -> StageOneSearchReport:
    """順序採帳本的三項，分項與峰谷只讀已存結果。"""
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    rows = ledger.read_for(store).rows
    single = single_score_folder(rows)
    ranked = _ranked(store, rows)
    excluded = tuple(_read(store, row) for row in sorted((row for row in rows if row.outcome == "excluded"),
                                                         key=lambda row: row.trial_number))
    return StageOneSearchReport(_wall_text(store, single, (*ranked, *excluded)), status, ranked, excluded,
        stage_one_refine_lines(store), stage_one_post_check_lines(store), time_limit_lines(store),
        room_range=store.settings.layout.room_range is not None, shortlist_lines=stage_one_shortlist_lines(store),
        refine_state=_refine_state(store), front_wall=store.settings.layout.front_wall, single_score=single)


def _refine_state(store: SearchStore) -> str | None:
    try:
        return StageOneRefineStatus.model_validate_json((store.path / "stage_one_refine.json").read_bytes()).state
    except (OSError, ValueError):
        return None


def _feature(feature: Feature) -> str:
    width = "量不到" if feature.width_octave is None else f"{feature.width_octave:.2f} 八度"
    if Flag.FEATURE_NARROWER_THAN_AXIS in feature.flags:
        width += "（窄於頻率軸）"
    if Flag.FEATURE_BOUNDARY_INCOMPLETE in feature.flags:
        width += "（邊界不完整）"
    return f"{feature.center_frequency_hz:.2f} Hz，{feature.depth_db:.2f} dB，{width}"


def _selected(payload: StageOneSpeakerPayload, index: int | None) -> str:
    return "無" if index is None else _feature(payload.features[index])


def _speaker_lines(result: StageOneResult) -> list[str]:
    lines = []
    for speaker in result.evaluation.speakers:
        payload = speaker.payload
        if payload is None:
            lines.append(f"  {speaker.speaker_id}：不可估；原因 {','.join(code.value for code in speaker.reason_codes)}")
        else:
            lines.append(f"  {speaker.speaker_id}：主項 {payload.own_line_ripple_rms_db:.6f} dB；"
                f"穩健性 {payload.seat_robustness_rms_db:.6f} dB；"
                f"最強峰 {_selected(payload, payload.strongest_peak_index)}；"
                f"最深谷 {_selected(payload, payload.deepest_dip_index)}")
    return lines


def _unassessed_reason(result: StageOneResult, single_score: bool) -> str:
    """不可估的原因跟著排名用的那把尺走：現在是三項低頻尺，舊資料夾是單一合分。"""
    three = result.three_axis
    codes = result.score.reason_codes if single_score or three is None or not three.reason_codes else three.reason_codes
    return ",".join(code.value for code in codes)


def _conclusion_lines(report: StageOneSearchReport) -> tuple[str, ...]:
    line = f"外圈結論：{conclusion_message(report.status)}"
    stale = stale_conclusion_lines(report.status.outer.conclusion, report.refine_state)
    return stale if stale is not None and not line.startswith("外圈結論：未判定") else (line,)


def render_stage_one_text(report: StageOneSearchReport) -> str:
    """明列所有排得進去的候選，峰谷高度對每支喇叭自己那條直線量。"""
    status = report.status
    reasons = counts_text(dict(sorted(status.illegal_reasons.items())))
    lines = [report.wall_text, IDEAL_SOURCE_ASSUMPTION_TEXT, DECAY_NOTICE,
        f"停止原因：{SEARCH_STATES.get(status.state, status.state)}；{status.message}",
        *_conclusion_lines(report),
        f"問過 {status.asked}；算完 {status.computed}；不合法 {status.illegal}（各原因：{reasons}）；"
        f"不可估 {status.excluded.get('unassessed', 0)}；不能同表 {status.excluded.get('incomparable', 0)}",
        # 單題超時（#1646）：有才印一行，沒有的報告逐字照舊。
        *((f"超時跳過 {len(status.timed_out)} 題（超過單題成本上限，不列入排名，搜尋照常往下）："
           f"{'、'.join(map(str, status.timed_out))} 號",) if status.timed_out else ()),
        "名次｜試算編號｜離前牆／喇叭間距／聆聽距離（公尺）｜"
        + ("房間 長×寬×高（公尺）｜" if report.room_range else "")
        + ("合分" if report.single_score else f"{AXES_TEXT}（越小越好、並排不打總分）｜帕累托"),
        "每支喇叭：主項／穩健性；最強峰／最深谷（頻率 Hz、高度 dB 對自己那條直線、寬度八度）"]
    for rank, item in enumerate(report.ranked, 1):
        meters = item.row.params_m
        room = (f"{meters['room_Lx']:.6f}×{meters['room_Ly']:.6f}×{meters['room_Lz']:.6f}{plan_cells_text(meters, report.front_wall)}｜"
                if report.room_range else "")
        lines.append(f"{rank}｜試算 {item.trial_number}｜{meters['front_distance']:.6f}／"
            f"{meters['spacing']:.6f}／{meters['listening_distance']:.6f}｜{room}"
            + (str(item.row.score) if report.single_score else f"{axes_text(item.row.scores)}｜{layer_text(item.layer)}"))
        if item.error:
            lines.append(f"試算 {item.trial_number}：{item.error}")
        elif item.result is not None:
            lines.extend(_speaker_lines(item.result))
    lines.append("不可排名候選（不給名次）")
    for item in report.excluded:
        label = "不可估" if item.row.reason == "unassessed" else "不能同表"
        if item.error:
            detail = item.error
        elif item.result is not None:
            detail = _unassessed_reason(item.result, report.single_score)
        else:
            detail = "缺少結果"
        meters = item.row.params_m
        room = (f"；房間 長×寬×高（公尺）：{meters['room_Lx']:.6f}×{meters['room_Ly']:.6f}×{meters['room_Lz']:.6f}"
                f"{plan_cells_text(meters, report.front_wall)}" if report.room_range else "")
        lines.append(f"試算 {item.trial_number}：{label}；{detail}{room}")
    lines.extend(report.time_limit_lines)
    lines.extend(report.refine_lines)
    lines.extend(report.shortlist_lines)
    lines.extend(report.post_check_lines)
    lines.extend((CROSSOVER_TITLE, CROSSOVER_OUT_OF_SCOPE, STABILITY_TITLE, STABILITY_OUT_OF_SCOPE))
    return "\n".join(lines) + "\n"
