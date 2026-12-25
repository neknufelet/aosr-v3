"""從已驗結果挑出結果頁資料；畫面不重算聲學量或門檻。"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from math import dist
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.capabilities import load_capabilities
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.config.paths import config_path
from aosr.gui.measured_view import MeasuredWallView, build_measured_view
from aosr.gui.result_flutter import flutter_gap_text
from aosr.gui.room_words import FOUR_WALLS, size_words, treated_words
from aosr.gui.wall_words import wall_words
from aosr.gui.construction_notes_view import construction_notes as _construction_notes
from aosr.gui import reference_only
from aosr.gui.capability_view import capability_lists
from aosr.gui.caveats import CaveatItem, result_caveat, result_caveats
from aosr.gui.furniture_view import furniture_rows, furniture_surface, has_furniture_paths
from aosr.config.quality_targets import QualityTargets, TargetEntry, load_quality_targets
from aosr.gui.labels import (
    DIRECTIONS, LABELS as LABELS, FLAG_TEXTS as FLAG_TEXTS, LISTENING_POINTS, WALLS, listening_point_label, speaker_label,
)
from aosr.reporting.compare import compare_results
from aosr.reporting.display import (
    BASELINE_NOTE, LOW_FREQUENCY_DECAY_NOTE,
    REVERBERATION_ROOM_NOTE, SPATIAL_IMPRESSION_NOTE, level_db,
    FURNITURE_BOUNDARY_NOTE, FURNITURE_COVERAGE_NOTE, FURNITURE_DIRECTIVITY_NOTE,
    FURNITURE_FINITE_SIZE_NOTE, FURNITURE_FLUTTER_NOTE, FURNITURE_MODEL_NOTE, FURNITURE_REASON,
    FURNITURE_REFLECTION_NOTE, FURNITURE_REVERBERATION_NOTE, FURNITURE_TRANSMISSION_NOTE,
    FURNITURE_SCATTERING_NOTE, FURNITURE_VALIDATION_NOTE, furniture_ranking_note,
)
from aosr.reporting.evaluation import (
    evaluate_point_timbres, read_registry_settings, receiver_point_results,
)
from aosr.reporting.result import PairResult, SchemeResult, Timings
from aosr.reporting.low_frequency_display import low_frequency_response_note
from aosr.reporting.scheme import Scheme
from aosr.search.labels import speaker_setup_text
from aosr.scoring.contract import (
    CategoryEvaluation, CostDirection, ListeningAreaChannelsPayload, QualityCategory,
    ReverberationBand, ReverberationPayload,
)
from aosr.scoring.listening_area import listening_area_pair_deviations
from aosr.scoring.listening_area_contract import DeviationAggregate
from aosr.scoring.ranking_alerts import collect_review_alerts
from aosr.scoring.ranking_models import EliminatedRow, MissingCategory, NotEvaluatedRow, RankingResult
from aosr.scoring.reflections_contract import ReflectionPath, ReflectionsAndEchoPayload
from aosr.scoring.review_alert import FlutterReviewAlert, ListeningAreaReviewAlert, PeakDipReviewAlert
from aosr.scoring.reverberation_cost import target_intervals
from aosr.scoring.stage_one_low_frequency_contract import IDEAL_SOURCE_ASSUMPTION_TEXT


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ViewModel(BaseModel):
    model_config = FROZEN


class FrequencyPoint(ViewModel):
    frequency_hz: float
    level_db: float | None
    frequency_text: str
    level_text: str


class FrequencyResponse(ViewModel):
    role: str
    speaker_id: str
    receiver_id: str
    receiver_role: str
    receiver_label: str
    points: tuple[FrequencyPoint, ...]


class ScoredCurve(ViewModel):
    """低頻計分用的那一條：存檔逐點的有限元素能量換成 dB；沒有那個能量的頻率點不在裡面。"""

    role: str
    receiver_id: str
    receiver_role: str
    frequencies_hz: tuple[float, ...]
    level_db: tuple[float | None, ...]


class CategoryView(ViewModel):
    category: str
    state: str
    state_label: str
    cost: float | None
    cost_text: str
    flags: tuple[str, ...]
    # 旗標的白話，給主表用；flags 原代號與 reason_codes、evaluator_version 留給「技術細節」。
    flags_text: str
    reason_codes: tuple[str, ...]
    evaluator_version: str | None
    note: str


class AlertView(ViewModel):
    """峰谷與聆聽區警戒（跟喇叭、座位有關的那幾種）；牆間顫動另外按牆對合併，見 FlutterGroupView。"""

    kind: str
    # 標題由伺服器拼好：警戒種類、喇叭顯示名；喇叭不明時只有種類，不留空的分隔號。
    heading_text: str
    # 在哪裡：峰谷是一個座位，聆聽區是一對座位；都用顯示名。
    place_text: str
    category: str
    speaker_id: str | None
    role: str | None
    receiver_id: str | None
    reference_id: str | None
    fields: tuple[tuple[str, str], ...]
    excess_text: str | None
    baseline_note: str | None


class FlutterBandView(ViewModel):
    """一對牆在一個頻帶的顫動明細（收在摺疊區裡）。"""

    nominal_text: str
    center_text: str
    duration_text: str
    room_t20_text: str
    excess_text: str


class FlutterGroupView(ViewModel):
    """同一對牆的顫動警戒合成一筆：頻帶範圍、帶數、持續度、本房同帶 T20、超出多少。"""

    walls: tuple[str, str]
    heading_text: str
    summary_text: str
    fields: tuple[tuple[str, str], ...]
    detail_summary_text: str
    bands: tuple[FlutterBandView, ...]


class ReverberationBandView(ViewModel):
    center_frequency_hz: float
    center_text: str
    t20_text: str
    t30_text: str
    t20_state: str
    t30_state: str
    t20_reason_codes: tuple[str, ...]
    t30_reason_codes: tuple[str, ...]
    target_low_text: str | None
    target_high_text: str | None
    schroeder_position: str
    model_validation_status: str
    # 跟目標比：within_range／below_range／above_range，T20 量不到是 unavailable，沒登記目標是 no_target。
    verdict: str
    verdict_text: str
    # T20、T30 各自量不量得到（取代原本的「已量、已量」）。
    measured_text: str


class ReverberationView(ViewModel):
    role: str
    receiver_id: str
    note: str
    # 表頭說明：房間統計量那句，加上取自哪支喇叭、哪個座位（顯示名）。
    caption_text: str
    # 「跟目標比」那一欄比的是哪個值、判定從哪裡來。
    compare_note: str
    bands: tuple[ReverberationBandView, ...]


class ReflectionPathView(ViewModel):
    surface_text: str = ""
    delay_text: str
    level_text: str
    level_db_raw: float | None = None
    azimuth_text: str
    elevation_text: str
    zone: str
    wall_sequence: tuple[str, ...]
    within_window: bool


class ReflectionView(ViewModel):
    coverage_text: str = ""
    validation_text: str = ""
    role: str
    speaker_id: str
    receiver_id: str
    # 「左聲道喇叭 → 主位」：喇叭與座位的顯示名。
    heading_text: str
    coverage: str
    validation: str
    state: str
    reason_codes: tuple[str, ...]
    flags: tuple[str, ...]
    # 注意事項的白話句子，跟各類結果主表同一份 FLAG_TEXTS（兩處不會一處白話、一處短代稱）。
    flags_text: str
    # 時間窗內的路徑直接列；窗外的收進摺疊區，摘要行說有幾條。沒有路徑表時兩句都是空字串。
    window_text: str
    outside_summary_text: str
    paths: tuple[ReflectionPathView, ...]


class PairView(ViewModel):
    role: str
    speaker_id: str
    metric: str
    group: str
    receiver_id: str
    reference_id: str
    value: float
    value_text: str
    unit: str
    limit: float
    limit_text: str
    excess_text: str
    over_limit: bool
    baseline_note: str
    status_text: str


class SummaryView(ViewModel):
    role: str
    speaker_id: str
    metric: str
    group: str
    weighted_mean_text: str
    worst_receiver_id: str
    worst_reference_id: str
    # 最差那一對的顯示名（主位 ↔ 主位左方）。
    worst_pair_text: str
    worst_value_text: str
    unit: str
    limit_text: str
    over_limit: bool
    excess_text: str
    baseline_note: str


class PairChoiceView(ViewModel):
    """聆聽區一個可選的位置對：主位對周圍點做成按鈕，周圍點彼此放進下拉選單。"""

    role: str
    group: str
    receiver_id: str
    reference_id: str
    # 整對的名字（主位 ↔ 主位前方）：明細標題與下拉選單用。
    text: str
    # 按鈕上的字：主位對周圍點那一組前面已有組名，按鈕只寫周圍點那一端（六顆才排得進一列）；其他同 text。
    button_text: str


class ListeningAreaView(ViewModel):
    scope_note: str
    state: str
    reason_codes: tuple[str, ...]
    summaries: tuple[SummaryView, ...]
    pairs: tuple[PairView, ...]
    pair_choices: tuple[PairChoiceView, ...]


class ResultView(ViewModel):
    material_research_notice: str | None = Field(default=None, exclude_if=lambda value: value is None)
    speaker_setup_line: str = ""
    # 結果頁開頭的一句（#1134）：這一間多大、哪幾面貼了吸音材料（跟首頁同一支 room_words）。
    room_line: str = ""
    furniture: tuple[tuple[str, str, str], ...] = ()
    furniture_reason: str = ""
    furniture_notes: tuple[str, ...] = ()
    construction_notes: tuple[str, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    measured_walls: tuple[MeasuredWallView, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    furniture_flutter_text: str = ""
    frequency_note: str = ""
    ranking_approximation_text: str = ""
    not_modeled: tuple[str, ...] = ()
    manual_checks: tuple[str, ...] = ()
    scheme_id: str
    engine_commit: str
    # 主畫面只印前 7 碼，完整的留在 engine_commit。
    engine_commit_text: str
    run_date: date
    timings: Timings
    timing_texts: dict[str, str]
    labels: dict[str, str]
    # 顯示名：喇叭按聲道代號、座位按座位代號；表上沒有的照原代號。
    speaker_names: dict[str, str]
    point_names: dict[str, str]
    frequency_responses: tuple[FrequencyResponse, ...]
    frequency_plot_data: dict[str, tuple[tuple[float | None, ...], ...]]
    ranking_status: str
    ranking_reasons: tuple[str, ...]
    missing_categories: tuple[str, ...]
    # 排名那一行的白話：排名位置、有才說的淘汰原因與擋住排名的類、沒有代價的類不算進總代價。
    ranking_text: str
    # 第一階段那句理想聲源標示（老闆原話逐字，字串只住第一階段契約）：喇叭模型在 40 Hz 以下照樣全力發聲，
    # 起伏原自票 #668 起從 20 Hz 算；#558（2026-10-25）改為音色起伏 300～8000 Hz、
    # 峰谷 20～8000 Hz、左右匹配起伏 20～8000 Hz，第二階段排名只適用於所記錄的設定。
    ideal_source_note: str
    cost_note: str
    categories: tuple[CategoryView, ...]
    alerts: tuple[AlertView, ...]
    flutter_groups: tuple[FlutterGroupView, ...]
    # 顫動有頻帶沒判時警戒那一節要講的那一句（跟 04 第一句同一份，#1843）；每一帶都判得了就不寫出來。
    flutter_gap_text: str = Field(default="", exclude_if=lambda value: not value)
    reverberation: ReverberationView
    reflections: tuple[ReflectionView, ...]
    listening_area: ListeningAreaView
    # 存的方案裡有「鋼板直接貼在棉上」的構造才有（#1208 第 2 支，字與要標的類別都在 reference_only.result_block）；
    # 沒有就不出現在回覆裡。放在各類那幾列外面：比較頁拿的是 categories，不受影響。
    reference_only: dict[str, object] | None = Field(default=None, exclude_if=lambda value: value is None)
    # 這份結果有哪些不確定（三層的第二層，字住 src/aosr/gui/caveats.py）：同一件事只一條、標它影響哪幾類。
    # 畫面還沒用它；今天的主表、表頭句子照舊。
    caveats: tuple[CaveatItem, ...] = ()


def _text(value: float | None, unit: str = "") -> str:
    if value is None:
        return "—"
    digits = 3 if unit == "秒" else 4
    return f"{value:.{digits}f}{(' ' + unit) if unit else ''}"


def _fixed(value: float | None, digits: int, unit: str) -> str:
    if value is None:
        return "—"
    shown = f"{value:.{digits}f}"
    if float(shown) == 0.0:
        shown = f"{0.0:.{digits}f}"
    return f"{shown} {unit}"


def _measure(value: float, unit: str) -> str:
    return f"{value:.3f}" if unit == "dB/oct" else f"{value:.2f}"


def _excess(value: float, unit: str = "") -> str:
    if value <= 0:
        return "未超過"
    digits = 3 if unit == "dB/oct" else 2
    while float(f"{value:.{digits}f}") == 0.0 and digits < 12:
        digits += 1
    if float(f"{value:.{digits}f}") == 0.0:
        return "小於 0.000000000001"
    return f"{value:.{digits}f}"


def _label(code: str) -> str:
    return LABELS.get(code, "尚無中文標籤")


COST_NOTE = "代價越低越好，0 表示沒有扣分"


def _flags_text(flags: tuple[str, ...]) -> str:
    return "；".join(FLAG_TEXTS.get(flag, _label(flag)) for flag in flags)


def _speaker_names(result: SchemeResult) -> dict[str, str]:
    return {channel.role: speaker_label(channel.role) for channel in result.scheme.channel_group.channels}


def _point_names(result: SchemeResult) -> dict[str, str]:
    """座位顯示名：主位叫主位，有相對主位方向就照方向取（4a 13），沒設才查代號表。"""
    return {point.receiver_id: (
        LABELS["primary"] if point.role.value == "primary"
        else DIRECTIONS[point.direction_relative_to_primary][1]
        if point.direction_relative_to_primary in DIRECTIONS
        else listening_point_label(point.receiver_id))
        for point in result.scheme.receiver_set.points}


def _point_label(point_id: str, point_names: Mapping[str, str] | None = None) -> str:
    return point_names[point_id] if point_names and point_id in point_names else listening_point_label(point_id)


def _point_order(receiver_id: str) -> tuple[int, str]:
    """座位排序：主位、前、後、左、右、上、下；表上沒有的排最後、照代號。"""
    order = list(LISTENING_POINTS)
    return (order.index(receiver_id), "") if receiver_id in order else (len(order), receiver_id)


def _frequency_plot_data(responses: tuple[FrequencyResponse, ...]
                         ) -> dict[str, tuple[tuple[float | None, ...], ...]]:
    plots: dict[str, tuple[tuple[float | None, ...], ...]] = {}
    for role in {item.role for item in responses}:
        group = tuple(item for item in responses if item.role == role)
        axis = tuple(sorted({point.frequency_hz for item in group for point in item.points}))
        values = tuple(tuple({point.frequency_hz: point.level_db for point in item.points}.get(x)
                             for x in axis) for item in group)
        plots[role] = (axis, *values)
    return plots


def _frequency_responses(result: SchemeResult) -> tuple[FrequencyResponse, ...]:
    return frequency_responses_for(result.scheme, result.pairs)


def frequency_responses_for(scheme: Scheme, pairs: tuple[PairResult, ...]) -> tuple[FrequencyResponse, ...]:
    """只轉換存下的報表逐點值，供結果頁與搜尋進度頁共用。"""
    roles = {point.receiver_id: point.role.value for point in scheme.receiver_set.points}
    labels = {"primary": "主位", "surrounding": "周圍點", "other_seat": "其他座位"}
    responses: list[FrequencyResponse] = []
    for pair in pairs:
        if pair.report.points is None:
            raise ValueError(f"{pair.speaker_id} 到 {pair.receiver_id} 缺逐點頻響")
        responses.append(FrequencyResponse(
            role=pair.role, speaker_id=pair.speaker_id, receiver_id=pair.receiver_id,
            receiver_role=roles[pair.receiver_id], receiver_label=labels[roles[pair.receiver_id]],
            points=tuple(FrequencyPoint(
            frequency_hz=point.frequency_hz, level_db=level_db(point.total_energy),
            frequency_text=_text(point.frequency_hz, "Hz"),
            level_text=_text(level_db(point.total_energy), "dB"),
            ) for point in pair.report.points),
        ))
    return tuple(responses)


def scored_low_frequency_curves(result: SchemeResult) -> tuple[ScoredCurve, ...]:
    """每支喇叭到每個位置一條，只轉換存下的逐點值、不重算（#2163）；頻響那一份是總能量，高頻含幾何聲學。"""
    roles = {point.receiver_id: point.role.value for point in result.scheme.receiver_set.points}
    curves = []
    for pair in result.pairs:
        rows = [(point.frequency_hz, level_db(point.fem_energy)) for point in pair.report.points or ()
                if point.fem_energy is not None]
        curves.append(ScoredCurve(role=pair.role, receiver_id=pair.receiver_id, receiver_role=roles[pair.receiver_id],
                                  frequencies_hz=tuple(frequency for frequency, _ in rows),
                                  level_db=tuple(level for _, level in rows)))
    return tuple(curves)


def ranked_categories(ranking: RankingResult, candidate_id: str
                      ) -> tuple[dict[QualityCategory, float], dict[QualityCategory, CategoryEvaluation]]:
    """排名層重新評分過的分項（類 → 代價、類 → 評估）：排得上的照那一列；被淘汰或缺類的照它所在那一列記的評估，
    已算出的分項代價照印（沒有總分與名次）。逐塊審主線第四步 Astra 高 4a-02：修前只從排得上的列取，被淘汰的
    方案分項退回「已量 —」，比較頁取同一份也跟著空。"""
    row = next((item for item in ranking.rankable if item.candidate_id == candidate_id), None)
    if row is not None:
        return ({line.identity.category: line.category_cost for line in row.categories},
                {line.identity.category: line.evaluation for line in row.categories})
    others: tuple[EliminatedRow | NotEvaluatedRow, ...] = (*ranking.eliminated, *ranking.not_evaluated)
    other = next((item for item in others if item.candidate_id == candidate_id), None)
    return {}, ({item.category: item for item in other.evaluations} if other is not None else {})


def _categories(result: SchemeResult, costs: dict[QualityCategory, float],
                ranked: dict[QualityCategory, CategoryEvaluation], registry: QualityTargets) -> tuple[CategoryView, ...]:
    evaluations = {item.category: item for item in result.candidate.evaluations}
    evaluations.update(ranked)
    notes = {QualityCategory.LOW_FREQUENCY_DECAY: LOW_FREQUENCY_DECAY_NOTE,
             QualityCategory.SPATIAL_IMPRESSION: SPATIAL_IMPRESSION_NOTE}
    notes[QualityCategory.LOW_FREQUENCY_RESPONSE] = low_frequency_response_note(
        evaluations.get(QualityCategory.LOW_FREQUENCY_RESPONSE), registry, result.scheme.purpose)
    if result.scheme.furniture:
        notes[QualityCategory.REVERBERATION] = FURNITURE_REVERBERATION_NOTE
    labels = {"measured": "已量", "costed": "已算代價", "unavailable": "不可估"}
    return tuple(CategoryView(
        category=category.value,
        state=item.state.value if item else "not_evaluated",
        state_label=labels[item.state.value] if item else
            "不計分" if category is QualityCategory.LOW_FREQUENCY_DECAY else "尚未評估",
        cost=costs.get(category) if category in costs else
             (item.category_cost.value if item and item.category_cost else None),
        cost_text=_text(costs.get(category) if category in costs else
                        (item.category_cost.value if item and item.category_cost else None)),
        flags=tuple(flag.value for flag in item.flags) if item else (),
        flags_text=_flags_text(tuple(flag.value for flag in item.flags)) if item else "",
        reason_codes=tuple(code.value for code in item.reason_codes) if item else (),
        evaluator_version=item.evaluator_version if item else None,
        note=notes.get(category, ""),
    ) for category in QualityCategory for item in (evaluations.get(category),))


def _alert_fields(data: dict[str, object]) -> tuple[tuple[str, str], ...]:
    kind = data["kind"]
    if kind == "listening_area_worst_deviation":
        unit = "dB/oct" if data["metric"] == "tilt" else "dB"
        return (("量", _label(str(data["metric"]))), ("組", _label(str(data["group"]))),
                ("差值", f"{_measure(float(str(data['deviation'])), unit)} {unit}"),
                ("暫定線", f"{_measure(float(str(data['limit'])), unit)} {unit}"))
    depth = float(str(data["depth_db"]))
    return (("中心頻率", f"{float(str(data['center_frequency_hz'])):.2f} Hz"),
            ("峰谷量", f"谷深 {abs(depth):.2f} dB" if kind == "dip" else f"{depth:.2f} dB"),
            ("警戒線", f"{_measure(float(str(data['limit_db'])), 'dB')} dB"),
            ("寬度", "不可估" if data["width_octave"] is None else
             f"{float(str(data['width_octave'])):.3f} 八度"),
            ("窄於頻率軸", "是" if data["narrower_than_axis"] else "否"))


def _alert_entry(data: dict[str, object], registry: QualityTargets | None,
                 purpose_name: str | None) -> TargetEntry | None:
    """這一筆警戒用的那條線在登記簿的那一列；沒有登記簿時回 None。"""
    if registry is None or purpose_name is None:
        return None
    kind = data["kind"]
    key = (f"listening_area_stability.{next(target for metric, _, target in _METRICS if metric == data['metric'])}"
           if kind == "listening_area_worst_deviation" else
           "timbre_balance.peak_depth_db" if kind == "peak" else "timbre_balance.dip_depth_db")
    entry = registry.purpose(purpose_name).entry(key)
    if not isinstance(entry, TargetEntry):
        raise ValueError("警戒線登記格式無效")
    return entry


def _alert_baseline(data: dict[str, object], registry: QualityTargets | None,
                    purpose_name: str | None) -> str | None:
    entry = _alert_entry(data, registry, purpose_name)
    if entry is None:
        return BASELINE_NOTE
    return BASELINE_NOTE if entry.status == "baseline" else None


def _alert_excess(data: dict[str, object], excess: float, registry: QualityTargets | None,
                  purpose_name: str | None) -> str:
    """超出多少：單位跟著那條線。"""
    entry = _alert_entry(data, registry, purpose_name)
    unit = entry.unit if entry is not None else ""
    text = _excess(excess, unit)
    return text if text == "未超過" or not unit else f"{text} {unit}"


def _alert_place(data: dict[str, object], point_names: Mapping[str, str] | None = None) -> str:
    """峰谷警戒在一個座位，聆聽區警戒在一對座位；都印顯示名。"""
    receiver = _point_label(str(data["receiver_id"]), point_names)
    if data.get("reference_id") is None:
        return f"位置：{receiver}"
    return f"位置對：{_point_label(str(data['reference_id']), point_names)} ↔ {receiver}"


def _alerts(alerts: tuple[PeakDipReviewAlert | ListeningAreaReviewAlert, ...],
            registry: QualityTargets | None = None, purpose_name: str | None = None, *,
            roles: dict[str, str] | None = None, point_names: Mapping[str, str] | None = None) -> tuple[AlertView, ...]:
    views: list[AlertView] = []
    for alert in alerts:
        data = alert.model_dump(mode="json", exclude={"note"})
        excess = (data["deviation"] - data["limit"] if data["kind"] == "listening_area_worst_deviation"
                  else abs(data["depth_db"]) - data["limit_db"])
        speaker_id = str(data["speaker_id"])
        role = data.get("role") or (roles or {}).get(speaker_id)
        views.append(AlertView(
            kind=data["kind"],
            heading_text=f"{_label(data['kind'])}・{speaker_label(role) if role else speaker_id}",
            place_text=_alert_place(data, point_names),
            category=data["category"], speaker_id=speaker_id, role=role,
            receiver_id=data.get("receiver_id"), reference_id=data.get("reference_id"),
            fields=_alert_fields(data),
            excess_text=_alert_excess(data, excess, registry, purpose_name),
            baseline_note=_alert_baseline(data, registry, purpose_name),
        ))
    return tuple(views)


def _flutter_digits(alert: FlutterReviewAlert) -> int:
    """毫秒印幾位：持續度跟本房 T20 要看得出不同、超出量不准印成 0，最少一位。"""
    t20 = alert.room_t20_s * 1000.0
    digits = 1
    if alert.decay_duration_s is not None:
        value = alert.decay_duration_s * 1000.0
        excess = (alert.decay_duration_s - alert.room_t20_s) * 1000.0
        while (f"{value:.{digits}f}" == f"{t20:.{digits}f}" or
               float(f"{excess:.{digits}f}") == 0.0) and digits < 12:
            digits += 1
    return digits


def _flutter_excess(alert: FlutterReviewAlert, digits: int) -> str:
    if alert.decay_duration_s is None:
        return "持續度無限長"
    excess = alert.decay_duration_s - alert.room_t20_s
    if excess <= 0:
        return "未超過"
    shown = _fixed(excess * 1000.0, digits, "毫秒")
    return shown if float(shown.split()[0]) > 0 else "小於 0.000000000001 毫秒"


def _flutter_band(alert: FlutterReviewAlert, digits: int) -> FlutterBandView:
    return FlutterBandView(
        nominal_text=f"{alert.nominal_center_hz} Hz",
        center_text=f"{alert.center_frequency_hz:.2f} Hz",
        duration_text=(_fixed(alert.decay_duration_s * 1000.0, digits, "毫秒")
                       if alert.decay_duration_s is not None else "全反射，持續度無限長"),
        room_t20_text=_fixed(alert.room_t20_s * 1000.0, digits, "毫秒"),
        excess_text=_flutter_excess(alert, digits),
    )


def _span(low: str, high: str) -> str:
    """兩端已格式化好的值：一樣就只印一個；同單位的數字印「低–高 單位」，其他印「低 到 高」。"""
    if low == high:
        return low
    low_number, _, low_unit = low.rpartition(" ")
    high_unit = high.rpartition(" ")[2]
    if low_unit == high_unit and low_number.replace(".", "", 1).isdigit():
        return f"{low_number}–{high}"
    return f"{low} 到 {high}"


def _with_infinite_note(shown: str, infinite: int) -> str:
    return f"{shown}；另有 {infinite} 帶全反射，持續度無限長" if infinite else shown


def _flutter_duration_text(alerts: list[FlutterReviewAlert], digits: int) -> str:
    durations = [alert.decay_duration_s * 1000.0 for alert in alerts if alert.decay_duration_s is not None]
    if not durations:
        return "全反射，持續度無限長"
    shown = _span(_fixed(min(durations), digits, "毫秒"), _fixed(max(durations), digits, "毫秒"))
    return _with_infinite_note(shown, len(alerts) - len(durations))


def _flutter_group(walls: tuple[str, str], alerts: list[FlutterReviewAlert],
                   names: Mapping[str, str] = WALLS) -> FlutterGroupView:
    """同一對牆的各帶合成一筆；位數取各帶需要的最多位，逐帶明細才對得齊、分得出。"""
    ordered = sorted(alerts, key=lambda alert: alert.nominal_center_hz)
    digits = max(_flutter_digits(alert) for alert in ordered)
    finite = [alert for alert in ordered if alert.decay_duration_s is not None]
    infinite = len(ordered) - len(finite)

    def excess(alert: FlutterReviewAlert) -> float:
        return cast(float, alert.decay_duration_s) - alert.room_t20_s

    t20s = [alert.room_t20_s * 1000.0 for alert in ordered]
    bands = _span(f"{ordered[0].nominal_center_hz} Hz", f"{ordered[-1].nominal_center_hz} Hz")
    decays = {alert.decay_db for alert in ordered}
    decay = f" {next(iter(decays)):g} dB " if len(decays) == 1 else ""
    walls_text = "、".join(names.get(wall, _label(wall)) for wall in walls)
    return FlutterGroupView(
        walls=walls, heading_text=f"{_label('flutter')}・{walls_text}",
        summary_text=f"這對牆之間來回反射，衰減{decay}所需的時間（持續度）比本房同一頻帶的 T20 長，待複核",
        fields=(("頻帶", f"{bands}，共 {len(ordered)} 個三分之一八度帶"),
                ("持續度", _flutter_duration_text(ordered, digits)),
                ("本房同帶 T20", _span(_fixed(min(t20s), digits, "毫秒"), _fixed(max(t20s), digits, "毫秒"))),
                ("超出多少", _with_infinite_note(
                    _span(_flutter_excess(min(finite, key=excess), digits),
                          _flutter_excess(max(finite, key=excess), digits)), infinite)
                 if finite else "持續度無限長")),
        detail_summary_text=f"逐帶明細（{len(ordered)} 帶）",
        bands=tuple(_flutter_band(alert, digits) for alert in ordered),
    )


def _flutter_groups(alerts: tuple[FlutterReviewAlert, ...],
                    names: Mapping[str, str] = WALLS) -> tuple[FlutterGroupView, ...]:
    """牆間顫動按牆對合併：一對牆一筆，照第一次出現的順序；牆名照 ``names``（#1134 跟著方案排的前後左右）。"""
    grouped: dict[tuple[str, str], list[FlutterReviewAlert]] = {}
    for alert in alerts:
        grouped.setdefault(alert.walls, []).append(alert)
    return tuple(_flutter_group(walls, items, names) for walls, items in grouped.items())


def _alert_sections(alerts: tuple[PeakDipReviewAlert | FlutterReviewAlert | ListeningAreaReviewAlert, ...],
                    registry: QualityTargets, purpose_name: str, roles: dict[str, str],
                    names: Mapping[str, str] = WALLS, point_names: Mapping[str, str] | None = None
                    ) -> tuple[tuple[AlertView, ...], tuple[FlutterGroupView, ...]]:
    """警戒分兩區：跟喇叭、座位有關的逐筆列；牆間顫動按牆對合併，排在後面。"""
    seats = tuple(alert for alert in alerts
                  if isinstance(alert, PeakDipReviewAlert | ListeningAreaReviewAlert))
    flutter = tuple(alert for alert in alerts if isinstance(alert, FlutterReviewAlert))
    return _alerts(seats, registry, purpose_name, roles=roles, point_names=point_names), _flutter_groups(flutter, names)


VERDICT_TEXTS = {"within_range": "在目標內", "below_range": "低於下限", "above_range": "高於上限",
                 "unavailable": "T20 量不到，無法比", "no_target": "這個頻帶沒有登記目標"}
_COMPARED_VALUE = "「跟目標比」看的是 T20（T30 只當參考，不計入代價）"
EVALUATOR_VERDICT_NOTE = f"{_COMPARED_VALUE}；判定照殘響評分自己逐帶算代價時的結果"
DIRECT_VERDICT_NOTE = (f"{_COMPARED_VALUE}；殘響這一類沒有算出代價，判定是直接拿 T20 跟目標上下限比"
                       "（剛好等於上下限算在目標內）")


def _band_verdict(band: ReverberationBand, targets: dict[float, tuple[float, float]],
                  directions: dict[str, CostDirection] | None) -> str:
    """逐帶判定：有評分自己的方向就用它；沒有才直接比，比法跟評分一樣（閉區間）。"""
    value = band.t20.value
    if value is None:
        return "unavailable"
    if band.center_frequency_hz not in targets:
        return "no_target"
    if directions is not None:
        return directions[f"t20_target_interval.{band.center_frequency_hz:g}Hz"]
    lower, upper = targets[band.center_frequency_hz]
    return "below_range" if value < lower else "above_range" if value > upper else "within_range"


def _measured_text(band: ReverberationBand) -> str:
    if band.t20.state.value == band.t30.state.value == "measured":
        return "T20、T30 都量到"
    return "；".join(
        f"{name} 量到" if metric.state.value == "measured" else
        f"{name} {_label(metric.state.value)}（{'、'.join(_label(code.value) for code in metric.reason_codes)}）"
        for name, metric in (("T20", band.t20), ("T30", band.t30)))


def _reverberation(result: SchemeResult, registry: QualityTargets,
                   costed: CategoryEvaluation | None = None,
                   point_names: Mapping[str, str] | None = None) -> ReverberationView:
    """costed 是排名算過代價的殘響評估；它帶逐帶方向時「跟目標比」照它，否則直接比並在說明寫明。"""
    evaluation = next(item for item in result.candidate.evaluations
                      if item.category is QualityCategory.REVERBERATION)
    payload = evaluation.payload
    assert isinstance(payload, ReverberationPayload)
    targets = target_intervals(registry.purpose(result.scheme.purpose))
    directions = (costed.category_cost.component_directions
                  if costed is not None and costed.category_cost is not None else None)
    bands = tuple(ReverberationBandView(
        center_frequency_hz=band.center_frequency_hz,
        center_text=f"{band.center_frequency_hz:g} Hz",
        t20_text=_text(band.t20.value, "秒"), t30_text=_text(band.t30.value, "秒"),
        t20_state=band.t20.state.value, t30_state=band.t30.state.value,
        t20_reason_codes=tuple(code.value for code in band.t20.reason_codes),
        t30_reason_codes=tuple(code.value for code in band.t30.reason_codes),
        target_low_text=_text(targets[band.center_frequency_hz][0], "秒")
        if band.center_frequency_hz in targets else None,
        target_high_text=_text(targets[band.center_frequency_hz][1], "秒")
        if band.center_frequency_hz in targets else None,
        schroeder_position=band.schroeder_position.value,
        model_validation_status=band.model_validation_status.value,
        verdict=verdict, verdict_text=VERDICT_TEXTS[verdict], measured_text=_measured_text(band),
    ) for band in payload.bands for verdict in (_band_verdict(band, targets, directions),))
    first = result.scheme.channel_group.channels[0].role
    primary = result.scheme.receiver_set.primary.receiver_id
    return ReverberationView(
        role=first, receiver_id=primary, note=REVERBERATION_ROOM_NOTE,
        caption_text=f"{REVERBERATION_ROOM_NOTE}；取自{speaker_label(first)} → {_point_label(primary, point_names)}"
        + (f"；{FURNITURE_REVERBERATION_NOTE}" if result.scheme.furniture else ""),
        compare_note=EVALUATOR_VERDICT_NOTE if directions is not None else DIRECT_VERDICT_NOTE,
        bands=bands)


def _reflection_path(path: ReflectionPath, pair: PairResult, scheme: Scheme) -> ReflectionPathView:
    names = wall_words(scheme)
    return ReflectionPathView(
        surface_text=furniture_surface(path, pair, scheme),
        delay_text=_fixed(path.relative_direct_delay_s * 1000.0, 2, "毫秒"),
        level_text=_fixed(path.broadband_level_db, 1, "dB"),
        level_db_raw=path.broadband_level_db,
        azimuth_text=_fixed(path.listening_azimuth_deg, 1, "度"),
        elevation_text=_fixed(path.listening_elevation_deg, 1, "度"),
        zone=path.zone.value, wall_sequence=tuple(names.get(wall, _label(wall)) for wall in path.wall_sequence),
        within_window=path.within_window,
    )


def _reflection_texts(paths: tuple[ReflectionPathView, ...], window_ms: float) -> tuple[str, str]:
    """時間窗那一句與窗外摺疊區的摘要；窗外沒有路徑時摘要是空字串（不畫摺疊區）。"""
    inside = sum(path.within_window for path in paths)
    outside = len(paths) - inside
    window = f"{window_ms:g} 毫秒"
    return (f"時間窗：直達音後 {window}內；窗內有 {inside} 條反射路徑，列在下表",
            f"時間窗外（晚於直達音 {window}）的反射路徑 {outside} 條，點開看" if outside else "")


def _reflections(result: SchemeResult, point_names: Mapping[str, str] | None = None) -> tuple[ReflectionView, ...]:
    evaluation = next(item for item in result.candidate.evaluations
                      if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    payload = evaluation.payload
    primary = result.scheme.receiver_set.primary.receiver_id
    flags_text = _flags_text(tuple(flag.value for flag in evaluation.flags))
    if payload is None:
        return tuple(ReflectionView(
            role=channel.role, speaker_id=channel.speaker_id, receiver_id=primary,
            heading_text=f"{speaker_label(channel.role)} → {_point_label(primary, point_names)}",
            coverage="unavailable", validation="unavailable", state="unavailable",
            coverage_text=_label("unavailable"), validation_text=_label("unavailable"),
            reason_codes=tuple(code.value for code in evaluation.reason_codes),
            flags=tuple(flag.value for flag in evaluation.flags), flags_text=flags_text,
            window_text="", outside_summary_text="", paths=(),
        ) for channel in result.scheme.channel_group.channels)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        raise ValueError("反射資料格式無效")
    views: list[ReflectionView] = []
    for channel in (item for item in payload.channels if item.is_primary):
        pair = next(pair for pair in result.pairs if
                    (pair.speaker_id, pair.receiver_id) == (channel.speaker_id, channel.receiver_id))
        paths = tuple(_reflection_path(path, pair, result.scheme) for path in
                      sorted(channel.reflections, key=lambda item: item.relative_direct_delay_s))
        window_text, outside_text = _reflection_texts(paths, payload.window_upper_ms)
        coverage_text = _label(channel.coverage)
        validation_text = _label(channel.validation)
        if result.scheme.furniture:
            coverage_text = ((FURNITURE_COVERAGE_NOTE if channel.coverage == "approximate"
                              else coverage_text) + f"；{FURNITURE_REFLECTION_NOTE}")
            validation_text = f"牆面：{validation_text}"
            if has_furniture_paths(pair):
                validation_text += f"；{FURNITURE_VALIDATION_NOTE}"
        views.append(ReflectionView(
            coverage_text=coverage_text, validation_text=validation_text,
            role=channel.role, speaker_id=channel.speaker_id, receiver_id=channel.receiver_id,
            heading_text=f"{speaker_label(channel.role)} → {_point_label(channel.receiver_id, point_names)}",
            coverage=channel.coverage, validation=channel.validation, state=channel.state.value,
            reason_codes=tuple(code.value for code in channel.reason_codes),
            flags=tuple(flag.value for flag in evaluation.flags), flags_text=flags_text,
            window_text=window_text, outside_summary_text=outside_text, paths=paths,
        ))
    return tuple(views)


_METRICS = (("tilt", "tilt_stability", "tilt_worst_deviation"),
            ("ripple_rms", "ripple_rms_stability", "ripple_rms_worst_deviation"),
            ("overall_level", "overall_level_stability", "overall_level_worst_deviation"))


def _summary_view(role: str, speaker_id: str, metric: str, group: str,
                  aggregate: DeviationAggregate, target: TargetEntry,
                  point_names: Mapping[str, str] | None = None) -> SummaryView:
    assert isinstance(target.value, float | int)
    limit = float(target.value)
    worst = aggregate.worst_deviation
    reference, receiver = worst.reference.receiver_id, worst.receiver.receiver_id
    first, second = sorted((reference, receiver), key=_point_order)
    return SummaryView(
        role=role, speaker_id=speaker_id, metric=metric,
        group=group, weighted_mean_text=_measure(aggregate.weighted_mean_deviation, target.unit),
        worst_receiver_id=receiver, worst_reference_id=reference,
        worst_pair_text=f"{_point_label(first, point_names)} ↔ {_point_label(second, point_names)}",
        worst_value_text=_measure(worst.value, target.unit), unit=target.unit,
        limit_text=_measure(limit, target.unit),
        # 剛好超線時兩格位數一樣看不出超了：另給有沒有超與超出多少（位數夠看得出來）。
        over_limit=worst.value > limit,
        excess_text=_excess(worst.value - limit, target.unit),
        baseline_note=BASELINE_NOTE if target.status == "baseline" else "",
    )


_PAIR_GROUPS = ("primary_to_surrounding", "surrounding_to_surrounding")


def _pair_order(choice: PairChoiceView) -> tuple[object, ...]:
    ends = sorted((choice.reference_id, choice.receiver_id), key=_point_order)
    group = _PAIR_GROUPS.index(choice.group) if choice.group in _PAIR_GROUPS else len(_PAIR_GROUPS)
    return (group, *(_point_order(end) for end in ends))


def _pair_choices(pairs: tuple[PairView, ...], primary: str,
                  point_names: Mapping[str, str] | None = None) -> tuple[PairChoiceView, ...]:
    """每支喇叭的每一對座位一個選項（三種量共用同一對）；主位對周圍點在前，座位照顯示順序。"""
    choices: dict[tuple[str, str, str, str], PairChoiceView] = {}
    for pair in pairs:
        key = (pair.role, pair.group, pair.receiver_id, pair.reference_id)
        if key not in choices:
            first, second = sorted((pair.reference_id, pair.receiver_id), key=_point_order)
            text = f"{_point_label(first, point_names)} ↔ {_point_label(second, point_names)}"
            ends = {pair.reference_id, pair.receiver_id} - {primary}
            short = (_point_label(ends.pop(), point_names) if pair.group == "primary_to_surrounding"
                     and primary in (pair.reference_id, pair.receiver_id) and len(ends) == 1 else text)
            choices[key] = PairChoiceView(
                role=pair.role, group=pair.group, receiver_id=pair.receiver_id,
                reference_id=pair.reference_id, text=text, button_text=short)
    return tuple(sorted(choices.values(), key=_pair_order))


def _listening_area(result: SchemeResult, path: Path, registry: QualityTargets,
                    point_names: Mapping[str, str] | None = None) -> ListeningAreaView:
    evaluation = next(item for item in result.candidate.evaluations
                      if item.category is QualityCategory.LISTENING_AREA_STABILITY)
    payload = evaluation.payload
    primary = result.scheme.receiver_set.primary.position_m
    radius = max((dist(primary, point.position_m) for point in result.scheme.receiver_set.points
                  if point.role.value == "surrounding"), default=0.0)
    scope = f"周圍點離主位最遠 {radius:.2f} 公尺；其他座位本版未評"
    if payload is None:
        return ListeningAreaView(scope_note=scope, state="unavailable",
                                 reason_codes=tuple(code.value for code in evaluation.reason_codes),
                                 summaries=(), pairs=(), pair_choices=())
    if not isinstance(payload, ListeningAreaChannelsPayload):
        raise ValueError("聆聽區資料格式無效")
    purpose = registry.purpose(result.scheme.purpose)
    settings = read_registry_settings(path, result.scheme.purpose)
    pair_map = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    timbres = evaluate_point_timbres(result, path)
    summaries: list[SummaryView] = []
    pairs: list[PairView] = []
    for channel in payload.channels:
        points = receiver_point_results(result.scheme, pair_map, timbres, channel.role)
        deviations = listening_area_pair_deviations(
            result.scheme.receiver_set, points, broadband_range_hz=settings.broadband_range_hz)
        for metric, field, target_key in _METRICS:
            target = purpose.entry(f"listening_area_stability.{target_key}")
            assert isinstance(target, TargetEntry) and isinstance(target.value, float | int)
            limit = float(target.value)
            for group in ("primary_to_surrounding", "surrounding_to_surrounding"):
                aggregate = getattr(getattr(channel.payload, field), group)
                if aggregate is not None:
                    summaries.append(_summary_view(channel.role, channel.speaker_id, metric, group,
                                                   aggregate, target, point_names))
            pairs.extend(PairView(
                role=channel.role, speaker_id=channel.speaker_id, metric=metric,
                group=item.group, receiver_id=item.receiver_id, reference_id=item.reference_id,
                value=item.value, value_text=_measure(item.value, item.unit), unit=item.unit,
                limit=limit, limit_text=_measure(limit, item.unit),
                excess_text=_excess(item.value - limit, item.unit),
                over_limit=item.value > limit,
                baseline_note=BASELINE_NOTE if target.status == "baseline" else "",
                status_text=("超過暫定線" if item.value > limit else "未超過") +
                (f"；{BASELINE_NOTE}" if target.status == "baseline" else ""),
            ) for item in deviations if item.metric == metric)
    return ListeningAreaView(scope_note=scope, state=evaluation.state.value,
                             reason_codes=tuple(code.value for code in evaluation.reason_codes),
                             summaries=tuple(summaries), pairs=tuple(pairs),
                             pair_choices=_pair_choices(tuple(pairs),
                                                        result.scheme.receiver_set.primary.receiver_id, point_names))


def _ranking_text(status: str, reasons: tuple[str, ...], missing: tuple[MissingCategory, ...],
                  categories: tuple[CategoryView, ...]) -> str:
    """排名那一行：淘汰原因、擋住排名的類有才說；其餘沒有代價的類照狀態列出，可排名時註明不算進總代價。"""
    parts = [f"排名位置：{_label(status)}"]
    if reasons:
        parts.append(f"淘汰原因：{'、'.join(_label(reason) for reason in reasons)}")
    if missing:
        parts.append("擋住排名的類：" + "、".join(
            f"{_label(item.category.value)}（{_label(item.reason.value)}）" for item in missing))
    blocked = {item.category.value for item in missing}
    uncounted: dict[str, list[str]] = {}
    for item in categories:
        if item.category == QualityCategory.LOW_FREQUENCY_DECAY.value:
            parts.append(LOW_FREQUENCY_DECAY_NOTE)
            continue
        if item.cost is None and item.category not in blocked:
            uncounted.setdefault(item.state_label, []).append(_label(item.category))
    counted = "、不算進總代價" if status == "rankable" else ""
    parts.extend(f"{state}{counted}：{'、'.join(names)}" for state, names in uncounted.items())
    return "；".join(parts)


def build_result_view(result: SchemeResult, *, quality_targets_path: Path) -> ResultView:
    """只接受先經 load_result 驗證的結果；呼叫端負責拒收錯誤。"""
    from aosr.physics.report_research_text import komatsu_research_notice

    registry = load_quality_targets(quality_targets_path)
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    costs, ranked = ranked_categories(ranking, result.scheme.scheme_id)
    alert_rows = tuple(ranking.rankable) + tuple(ranking.eliminated)
    alerts = next((item.review_alerts for item in alert_rows
                   if item.candidate_id == result.scheme.scheme_id), ())
    eliminated = next((item for item in ranking.eliminated
                       if item.candidate_id == result.scheme.scheme_id), None)
    not_evaluated = next((item for item in ranking.not_evaluated
                          if item.candidate_id == result.scheme.scheme_id), None)
    if not_evaluated:  # 沒評完的那一列不帶警戒：用排名那一支照同一份評估收，明細才不會說「沒有警戒」（#1843）
        alerts = collect_review_alerts(not_evaluated.evaluations, registry.purpose(result.scheme.purpose))
    missing = eliminated.missing if eliminated else not_evaluated.missing if not_evaluated else ()
    responses = _frequency_responses(result)
    categories = _categories(result, costs, ranked, registry)
    status = ranking.status_of(result.scheme.scheme_id).value
    reasons = tuple(reason.value for reason in eliminated.reasons) if eliminated else ()
    point_names = _point_names(result)
    seat_alerts, flutter_groups = _alert_sections(
        alerts, registry, result.scheme.purpose,
        {channel.speaker_id: channel.role for channel in result.scheme.channel_group.channels},
        wall_words(result.scheme), point_names)
    capabilities = capability_lists(load_capabilities(config_path("capabilities.toml")))
    research_notice = komatsu_research_notice(result.scheme.scene.surface_zones_by_wall, web=True)
    construction_notes = _construction_notes(result)
    vpr_walls = reference_only.scheme_walls(result.scheme)
    vpr_block = reference_only.result_block(vpr_walls, {row.category: row.state for row in categories}, registry,
                                            result.scheme.purpose)
    return ResultView(
        material_research_notice=research_notice,
        speaker_setup_line=speaker_setup_text(result.scheme.speaker_setup) if result.scheme.speaker_setup else "",
        room_line=f"{size_words(result.scheme)}；{treated_words(result.scheme)}",
        furniture=furniture_rows(result),
        construction_notes=construction_notes or None,
        measured_walls=build_measured_view(result),
        furniture_reason=FURNITURE_REASON if result.scheme.furniture else "",
        furniture_notes=(FURNITURE_TRANSMISSION_NOTE, FURNITURE_DIRECTIVITY_NOTE,
                         FURNITURE_BOUNDARY_NOTE, FURNITURE_SCATTERING_NOTE,
                         FURNITURE_FINITE_SIZE_NOTE) if result.scheme.furniture else (),
        furniture_flutter_text=FURNITURE_FLUTTER_NOTE if result.scheme.furniture else "",
        frequency_note=FURNITURE_MODEL_NOTE if result.scheme.furniture else "",
        ranking_approximation_text=furniture_ranking_note(tuple(_label(row.category) for row in categories
            if "furniture_model_approximate" in row.flags)),
        not_modeled=capabilities["not_modeled"], manual_checks=capabilities["manual_checks"],
        scheme_id=result.scheme.scheme_id, engine_commit=result.engine_commit,
        engine_commit_text=result.engine_commit[:7],
        run_date=result.run_date, timings=result.timings,
        timing_texts={name: _text(getattr(result.timings, name), "秒") for name in
                      ("solve_s", "output_s", "evaluate_s", "total_s")},
        labels=LABELS, speaker_names=_speaker_names(result), point_names=point_names,
        frequency_responses=responses, frequency_plot_data=_frequency_plot_data(responses),
        ranking_status=status, ranking_reasons=reasons,
        missing_categories=tuple(item.category.value for item in missing),
        ranking_text=_ranking_text(status, reasons, missing, categories),
        ideal_source_note=IDEAL_SOURCE_ASSUMPTION_TEXT,
        cost_note=COST_NOTE, categories=categories,
        alerts=seat_alerts, flutter_groups=flutter_groups, flutter_gap_text=flutter_gap_text(result),
        reverberation=_reverberation(result, registry, ranked.get(QualityCategory.REVERBERATION), point_names),
        reflections=_reflections(result, point_names),
        listening_area=_listening_area(result, quality_targets_path, registry, point_names),
        reference_only=vpr_block,
        caveats=_caveats(categories, research_notice is not None, bool(construction_notes), vpr_block, registry),
    )


def _caveats(categories: tuple[CategoryView, ...], komatsu: bool, extrapolated: bool,
             vpr_block: dict[str, object] | None, registry: QualityTargets) -> tuple[CaveatItem, ...]:
    """第二層那幾條：各類的旗標併成一份，再加上整份結果那幾條（理想聲源每一份都有；其餘有才加）。"""
    extra = [result_caveat("ideal_source")]
    if vpr_block is not None:
        marked = vpr_block["categories"]
        assert isinstance(marked, list)
        extra.append(result_caveat("vpr_low_frequency", (str(item) for item in marked),
                                   band=f"{reference_only.registry_band_hz(registry):g}"))
    if komatsu:
        lower = load_porous_model_ranges(config_path("porous_model_ranges.toml")).komatsu.measured_frequency_min_hz
        extra.append(result_caveat("komatsu_range", lower=f"{lower:g}"))
    if extrapolated:
        extra.append(result_caveat("construction_notes"))
    return result_caveats(((row.category, row.flags) for row in categories), extra)
