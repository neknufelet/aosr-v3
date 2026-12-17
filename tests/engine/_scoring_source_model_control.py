"""#505 第三刀控制組的管線：兩個全向候選的報表（幾何路真算；有限元素與兩支晚期用替身），六類評估、裝候選包、排名，再攤平成可比的形狀。

答案住 ``_scoring_source_model_answers.py``，是主對話在改動前的主線上用這一支實跑錄下的，不是被測函式現算的。
這一支只呼叫正式入口（報表、補算窗、牆對篩檢、三分之一八度衰減、六個評估器、候選包、排名），
自己不建任何一類評估結果，所以評估結果多一格之後這一支一字不改還能跑。
有限元素、晚期衰減、晚期混響逐階能量沿用第二刀控制組的三個替身（真的那兩支晚期解特徵值與線性方程組，
不同機器最後幾位會不同）。右喇叭放角落、周圍點偏一邊，五類代價都不是 0。

每一段攤平成兩半：每個路徑、順序、非浮點與機器無關浮點留骨架逐字比雜湊；
只有機器相關浮點換佔位字，依葉子順序逐格記 float.hex()，用評分層③級比。
頻率鍵、輸入與只經四則／sqrt 的延遲留骨架；math／cmath 超越函式、陣列函式庫與
未知浮點逐格比。欄位分類與程式來源完整列在 test_scoring_source_model_control.py 的檔頭。
此題證明骨架逐字與機器相關浮點在③級內，不證明跨處理器逐位相同；不用分組和。
按設計會變的格子明列在 ``EVALUATOR_VERSION``、``VERSION_FOLDING_CATEGORIES``、``SKIPPED_KEYS``；
品質登記簿整份的指紋在 ``version_folding`` 換成佔位字（#577）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from datetime import date
from typing import Final

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.evaluation import read_registry_settings
from aosr.physics import report_io, three_lane_report, three_lane_report_batch
from aosr.physics.report_io import ReportOutput
from aosr.scoring.channel_group import ChannelComparison, ChannelDefinition, ChannelGroup
from aosr.scoring.channel_matching import (
    ChannelPointInput, ChannelResponse, evaluate_channel_matching,
)
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION, CandidateEvaluation, CategoryEvaluation, InputProvenance,
    ListeningAreaChannelsPayload,
)
from aosr.scoring.listening_area import ReceiverPointResult, evaluate_listening_area
from aosr.scoring.listening_area_channels import evaluate_listening_area_channels
from aosr.scoring.ranking import RankingContext, RankingResult, rank_candidates
from aosr.scoring.receiver_set import ReceiverPoint, ReceiverRole, ReceiverSet
from aosr.scoring.reflections import ReflectionInput, evaluate_reflections
from aosr.scoring.reverberation import evaluate_reverberation
from aosr.scoring.timbre import evaluate_timbre, timbre_input_from_report
from aosr.scoring.timbre_channels import evaluate_timbre_channels
from aosr.scoring.timbre_settings import load_timbre_settings
from tests.engine import _source_model_control as stand_ins
from tests.engine._directivity import DIRECTIVITY
from tests.engine._report_cache import shared_control_pair

PURPOSE: Final[str] = "dedicated_two_channel_listening_room"
TARGETS = config_path("quality_targets.toml")
# 補算窗跟著登記簿那一把走（#1468 起 20 ms）；登記簿改了窗，這裡不用另改字面值。
WINDOW_S: Final[float] = read_registry_settings(TARGETS, PURPOSE).window_s
SPEAKERS: Final[dict[str, dict[str, float]]] = {
    "left": {"x": 1.15, "y": 0.95, "z": 1.2},
    "right": {"x": 0.6, "y": 3.6, "z": 1.25},
}
RECEIVERS: Final[dict[str, dict[str, float]]] = {
    "main": {"x": 4.35, "y": 2.05, "z": 1.05},
    "front": {"x": 3.3, "y": 1.6, "z": 1.05},
}
IMPEDANCE_MULTIPLES: Final[dict[str, float]] = {"wall-1": 1.0, "wall-2": 2.0}
STAND_INS = (
    (three_lane_report, "_solve_fem_energy", stand_ins.fake_fem_energy),
    (three_lane_report, "_solve_report_late_decay", stand_ins.fast_late_decay),
    (three_lane_report_batch, "solve_geometric_late_energy", stand_ins.fake_late_energy),
)
# 第三刀按設計會變的格子，逐一列；其餘每一格照舊比：
#   評估器版本字串：六個評估器都升版——值裡的「.v<數字>」換成「.v*」，出現在哪一格都一樣（含音色比較支撐
#     那段 JSON）；只認這六個評估器的名字，契約與排名的版本字串不在內、照舊逐字比。
#   聆聽區與聲道匹配的設定指紋：這兩支把上游評估器版本折進去（listening_area.py、channel_matching.py 的
#     _settings_fingerprint），值換成「<類名 settings>」，出現在哪一格都一樣；其他設定指紋不折版本，照舊比。
#   反射 payload 的 includes_speaker_directivity 換型成 source_model_kind、評估結果與比較身分新的
#     source_model_fingerprint：整格跳過（這幾格的值由新考卷守）。
# #577 起另有一種：品質登記簿整份的指紋（音色設定指紋、代價設定指紋、排名表頭）在 version_folding 換成「<registry>」。
EVALUATOR_VERSION = re.compile(
    r"(aosr\.scoring\.(?:timbre|timbre_channels|listening_area|channel_matching|reflections|reverberation))"
    r"\.v[0-9]+"
)
VERSION_FOLDING_CATEGORIES: Final[tuple[str, ...]] = ("listening_area_stability", "channel_matching")
SKIPPED_KEYS: Final[frozenset[str]] = frozenset({
    "includes_speaker_directivity", "source_model_kind", "source_model_fingerprint",
})
# #518（聆聽區左右各算）按設計會變的格子：聆聽區由單支換成左右彙總，整段換形——兩個候選與排名表的
#   聆聽區段不比；表頭 main_table_identity 裡聆聽區那一格、每一列的 total_cost 拿掉。那幾格的新值由
#   headline 的逐一記守（答案是改動前主線上左右兩支單錄、手算平均，不是被測函式現算的），另有
#   test_listening_area_channels 守彙總本身。
REPLACED_BY_518: Final[str] = "listening_area_stability"


def _inputs(candidate: str, speaker: str, receiver: str) -> report_io.ReportInput:
    walls = stand_ins.SCENE_WITHOUT_SOURCE_MODEL["impedance_pa_s_per_m_by_wall"]
    assert isinstance(walls, dict)
    return report_io.load_input_document({
        **stand_ins.SCENE_WITHOUT_SOURCE_MODEL,
        "source_model": {"kind": "omnidirectional"},
        "source_m": SPEAKERS[speaker], "receiver_m": RECEIVERS[receiver],
        "impedance_pa_s_per_m_by_wall": {
            wall: IMPEDANCE_MULTIPLES[candidate] * value for wall, value in walls.items()
        },
    }, load_capabilities(config_path("capabilities.toml")), DIRECTIVITY)


def _provenance(speaker: str, receiver: str) -> InputProvenance:
    return InputProvenance(report_id=f"report-{speaker}-{receiver}", engine_commit="control",
                           speaker_id=speaker, receiver_id=receiver)


def _solve(candidate: str, speaker: str, receiver: str) -> tuple[ReportOutput, ReflectionInput]:
    inputs = _inputs(candidate, speaker, receiver)
    physical = shared_control_pair(inputs, WINDOW_S)
    report = physical.report
    record = ReflectionInput(
        role=speaker, receiver_id=receiver, report=report,
        screen=physical.screen, window=physical.window,
        third_octave_decay=physical.third_octave_decay,
        report_id=f"report-{speaker}-{receiver}", engine_commit="control", speaker_id=speaker,
    )
    return report, record


def receivers() -> ReceiverSet:
    main, front = RECEIVERS["main"], RECEIVERS["front"]
    return ReceiverSet(points=(
        ReceiverPoint(receiver_id="main", position_m=(main["x"], main["y"], main["z"]),
                      role=ReceiverRole.PRIMARY, importance=1.0),
        ReceiverPoint(receiver_id="front", position_m=(front["x"], front["y"], front["z"]),
                      role=ReceiverRole.SURROUNDING, importance=1.0,
                      direction_relative_to_primary="front"),
    ))


def group() -> ChannelGroup:
    return ChannelGroup(
        channels=(ChannelDefinition(role="left", speaker_id="left"),
                  ChannelDefinition(role="right", speaker_id="right")),
        comparisons=(ChannelComparison(left_role="left", right_role="right"),),
        feature_match_tolerance_hz=10.0,
    )


def _distance(report: ReportOutput) -> float:
    source, receiver = report.scene.source_m, report.scene.receiver_m
    return math.dist((source.x, source.y, source.z), (receiver.x, receiver.y, receiver.z))


def _curve(report: ReportOutput) -> tuple[tuple[float, ...], tuple[float, ...]]:
    assert report.points is not None
    return (tuple(point.frequency_hz for point in report.points),
            tuple(point.total_energy for point in report.points))


def _channel_points(reports: dict[tuple[str, str], ReportOutput],
                    timbres: dict[tuple[str, str], CategoryEvaluation],
                    listening: CategoryEvaluation) -> tuple[ChannelPointInput, ...]:
    return tuple(ChannelPointInput(
        receiver_id=receiver, receiver_set_fingerprint=receivers().fingerprint,
        timbre_settings_fingerprint=timbres[("left", receiver)].settings_fingerprint,
        listening_area_settings_fingerprint=listening.settings_fingerprint,
        channel_group_fingerprint=group().fingerprint,
        responses=tuple(ChannelResponse(
            role=role, timbre_evaluation=timbres[(role, receiver)],
            frequencies_hz=_curve(reports[(role, receiver)])[0],
            total_energy=_curve(reports[(role, receiver)])[1],
            direct_distance_m=_distance(reports[(role, receiver)]),
        ) for role in ("left", "right")),
    ) for receiver in RECEIVERS)


def candidate(name: str) -> CandidateEvaluation:
    """一個候選：四份本跑共用的報表（含替身）、每次自己跑六個評估器、裝成候選包。"""
    solved = {(speaker, receiver): _solve(name, speaker, receiver)
              for speaker in SPEAKERS for receiver in RECEIVERS}
    reports = {key: report for key, (report, _) in solved.items()}
    timbres = {key: evaluate_timbre(timbre_input_from_report(
        report, candidate_id=name, speaker_id=key[0], receiver_id=key[1],
        source_reference="三路接合報表共同能量基準", provenance=_provenance(*key),
    ), purpose=PURPOSE, quality_targets_path=TARGETS) for key, report in reports.items()}
    scene = timbres[("left", "main")].scene_fingerprint
    timbre_settings = timbres[("left", "main")].settings_fingerprint
    # #518：聆聽區左右各量一支（跟音色同一套聲道），再由彙總器收成候選的一格。
    singles = {role: evaluate_listening_area(
        receivers(), tuple(ReceiverPointResult(
            receiver_id=receiver, receiver_set_fingerprint=receivers().fingerprint,
            timbre_evaluation=timbres[(role, receiver)],
            frequencies_hz=_curve(reports[(role, receiver)])[0],
            total_energy=_curve(reports[(role, receiver)])[1],
        ) for receiver in RECEIVERS),
        candidate_id=name, speaker_id=role, timbre_settings_fingerprint=timbre_settings,
        scene_fingerprint=scene, feature_match_tolerance_hz=10.0, broadband_range_hz=(20.0, 8000.0),
    ) for role in SPEAKERS}
    listening = evaluate_listening_area_channels(
        group(), receivers(), singles, candidate_id=name, scene_fingerprint=scene,
        listening_area_settings_fingerprint=singles["left"].settings_fingerprint,
    )
    reflections = evaluate_reflections(
        group(), tuple(record for _, record in solved.values()), primary_receiver_id="main",
        candidate_id=name, purpose=PURPOSE, quality_targets_path=TARGETS,
    )
    evaluations = (
        evaluate_timbre_channels(
            group(), "main", {role: timbres[(role, "main")] for role in SPEAKERS},
            candidate_id=name, scene_fingerprint=scene, timbre_settings_fingerprint=timbre_settings,
        ),
        listening,
        reflections,
        evaluate_channel_matching(
            receivers(), _channel_points(reports, timbres, listening), candidate_id=name,
            scene_fingerprint=scene, timbre_settings_fingerprint=timbre_settings,
            listening_area_settings_fingerprint=listening.settings_fingerprint,
            channel_group=group(), purpose=PURPOSE, quality_targets_path=TARGETS,
            reflections=reflections, sound_speed_m_s=343.0,
        ),
        evaluate_reverberation(reports[("left", "main")], candidate_id=name,
                               provenance=_provenance("left", "main"), logarithm_base=2.0),
    )
    return CandidateEvaluation(schema_version=CONTRACT_SCHEMA_VERSION, candidate_id=name,
                               scene_fingerprint=scene, evaluations=evaluations)


def run() -> tuple[tuple[CandidateEvaluation, ...], RankingResult]:
    """兩個候選加排名；呼叫端先掛好 ``STAND_INS``。"""
    candidates = tuple(candidate(name) for name in IMPEDANCE_MULTIPLES)
    ranking = rank_candidates(candidates, load_quality_targets(TARGETS), RankingContext(
        purpose=PURPOSE, receiver_set_fingerprint=receivers().fingerprint,
        channel_group_fingerprint=group().fingerprint, run_date=date(2026, 9, 27),
        engine_version="scoring-source-model-control",
    ))
    return candidates, ranking


def version_folding(candidates: tuple[CandidateEvaluation, ...]) -> dict[str, str]:
    """聆聽區與聲道匹配的設定指紋 → 佔位字；兩個候選的設定相同，指紋也相同。

    #577 起品質登記簿整份的指紋也換成佔位字（音色的設定指紋、代價設定指紋、排名表頭都是它）：
    它是登記簿內容的身分標籤，不是計算答案；登記簿刪掉沒有評估器讀的格時只有它會變，
    分數、旗標、狀態、原因碼照舊由其餘各格守。#1984 起登記簿有兩個用途，音色那一支只收自己用途的指紋、跟整份不同，
    兩個都是登記簿內容的身分標籤，換成同一個佔位字。
    """
    folding = {load_quality_targets(TARGETS).fingerprint: "<registry>",
               load_timbre_settings(TARGETS, PURPOSE).fingerprint: "<registry>"}
    folding.update({evaluation.settings_fingerprint: f"<{evaluation.category.value} settings>"
                    for item in candidates for evaluation in item.evaluations
                    if evaluation.category.value in VERSION_FOLDING_CATEGORIES})
    return folding


def _leaves(node: object, path: str, folding: dict[str, str]) -> Iterator[tuple[str, object]]:
    if isinstance(node, dict):
        for key in sorted(node):
            if key not in SKIPPED_KEYS:
                yield from _leaves(node[key], f"{path}.{key}", folding)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _leaves(item, f"{path}[{index}]", folding)
    elif isinstance(node, str):
        yield path, EVALUATOR_VERSION.sub(r"\1.v*", folding.get(node, node))
    else:
        yield path, node


def _pattern(path: str) -> str:
    return re.sub(r"\[[0-9]+\]", "[]", path)


def _value_at(document: object, path: str) -> object:
    """從帶索引的葉子路徑取父節點，供泛名 value 讀同列量名。"""
    node = document
    for key, index in re.findall(r"\.([^.[\]]+)|\[([0-9]+)\]", path):
        if key:
            assert isinstance(node, dict)
            node = node[key]
        else:
            assert isinstance(node, list)
            node = node[int(index)]
    return node


def machine_float(path: str, document: object) -> bool:
    """只放行已核對的鍵、輸入與基本算術；泛名依同列量名，未知保守逐格。"""
    pattern = _pattern(path)
    names = set(re.findall(r"\.([^.[\]]+)", path))
    if "deviation_curve" in names:
        return not path.endswith("[0]")
    if names & {"frequency_hz", "frequencies_hz", "timbre_frequencies_hz",
                "overall_level_frequencies_hz", "center_frequency_hz", "primary_center_frequency_hz",
                "lower_center_frequency_hz", "upper_center_frequency_hz", "lowest_frequency_hz",
                "highest_frequency_hz", "lower_hz", "upper_hz", "band_range_hz"}:
        return False
    if names & {"coverage_range_hz", "data_range_hz", "ripple_range_hz", "tilt_fit_range_hz",
                "frequency_range_hz", "speaker_positions_m", "receiver_positions_m", "importance",
                "window_upper_s", "window_upper_ms", "zone_limits", "target_tilt_db_per_octave",
                "logarithm_base", "category_weight", "limit_db", "decay_db"}:
        return False
    relative_path = pattern.removeprefix(".evaluation")
    if relative_path in {
        ".payload.channels[].reflections[].relative_direct_delay_s",
        ".payload.channels[].zones[].points[].strongest_delay_s",
        ".payload.reflection_asymmetry.points[].left.delay_s",
        ".payload.reflection_asymmetry.points[].right.delay_s",
        ".payload.wall_pairs[].round_trip_delay_s.value",
    }:
        return False
    if pattern in {".components[].weight", ".eligibility_rules[].value[]"}:
        return False
    if relative_path in {
        ".payload.peak_dip_consistency.primary_to_surrounding.weighted_mean_deviation",
        ".payload.peak_dip_consistency.primary_to_surrounding.worst_deviation.value",
    }:
        return False
    if path.endswith(".value") and "raw_quantities" in names:
        parent = _value_at(document, path.rsplit(".", 1)[0])
        assert isinstance(parent, dict)
        name = parent["name"]
        assert isinstance(name, str)
        if name.split(".")[-1] in {"feature_count", "band_count", "assessed_point_count"}:
            return False
        if name.startswith("round_trip_delay_"):
            return False
    return True


def flatten(document: object, folding: dict[str, str]) -> dict[str, object]:
    """骨架保留路徑、順序與值；機器相關浮點佔位，另依葉子順序存逐格 hex 答案。"""
    exact: list[tuple[str, object]] = []
    floats: list[tuple[str, str]] = []
    for path, value in _leaves(document, "", folding):
        if isinstance(value, float) and machine_float(path, document):
            exact.append((path, "<float>"))
            floats.append((path, value.hex()))
        else:
            exact.append((path, value))
    text = json.dumps(exact, ensure_ascii=False, separators=(",", ":"))
    return {"exact": hashlib.sha256(text.encode("utf-8")).hexdigest(), "floats": floats}


def sections(candidates: tuple[CandidateEvaluation, ...],
             ranking: RankingResult) -> dict[str, dict[str, object]]:
    """每個候選每一類的評估一段；排名拆成表頭、每一列（不含逐類）、每一列每一類、其餘四塊。
    每段由 flatten 分成含鍵／輸入的逐字骨架與按葉子順序的機器相關逐格答案，不再分組。

    #518 按設計會變的幾格照 ``REPLACED_BY_518`` 拿掉：兩個候選與排名表的聆聽區段整段不比、表頭
    ``main_table_identity`` 裡聆聽區那一格與每一列的 ``total_cost`` 拿掉，其餘照舊比；聆聽區左右兩支
    各自的完整單支結果（payload、出身、旗標）另成一段照舊比。
    """
    folding = version_folding(candidates)
    parts: dict[str, object] = {
        f"{item.candidate_id}/{evaluation.category.value}": evaluation.model_dump(mode="json")
        for item in candidates for evaluation in item.evaluations
        if evaluation.category.value != REPLACED_BY_518
    }
    # 聆聽區外殼換形不比，左右兩支的完整單支結果照舊逐格釘在主線上（答案是改動前的單支評估錄的）。
    for item in candidates:
        for evaluation in item.evaluations:
            if isinstance(evaluation.payload, ListeningAreaChannelsPayload):
                for channel in evaluation.payload.channels:
                    parts[f"{item.candidate_id}/{REPLACED_BY_518}/{channel.role}"] = {
                        "payload": channel.payload.model_dump(mode="json"),
                        "provenance": channel.provenance.model_dump(mode="json"),
                        "flags": [flag.value for flag in channel.flags],
                    }
    document = ranking.model_dump(mode="json")
    header = document.pop("header")
    header["main_table_identity"] = [cell for cell in header["main_table_identity"]
                                     if cell["category"] != REPLACED_BY_518]
    parts["ranking/header"] = header
    for row in document.pop("rankable"):
        for line in row.pop("categories"):
            if line["evaluation"]["category"] != REPLACED_BY_518:
                parts[f"ranking/{row['candidate_id']}/{line['evaluation']['category']}"] = line
        row.pop("total_cost")
        parts[f"ranking/{row['candidate_id']}/row"] = row
    parts["ranking/rest"] = document
    return {name: flatten(part, folding) for name, part in parts.items()}


def headline(ranking: RankingResult) -> dict[str, object]:
    """分數本身逐一記：總代價、每類的類代價、權重、加權代價、分項代價、原始量。"""
    return {row.candidate_id: {
        "total_cost": row.total_cost.hex(),
        "categories": {line.evaluation.category.value: {
            "category_cost": line.category_cost.hex(),
            "category_weight": line.category_weight.hex(),
            "weighted_cost": line.weighted_cost.hex(),
            "components": {item.name: item.cost.hex() for item in line.components},
            "raw_quantities": {item.name: item.value.hex() for item in line.evaluation.raw_quantities},
        } for line in row.categories},
    } for row in ranking.rankable}


def summary(candidates: tuple[CandidateEvaluation, ...], ranking: RankingResult) -> dict[str, object]:
    """給人看、也逐字比的一小段：每類的狀態、旗標、原因碼；每列的名次與合起來的旗標；其餘三塊有誰。"""
    return {
        "evaluations": {f"{item.candidate_id}/{evaluation.category.value}": [
            evaluation.state.value, [flag.value for flag in evaluation.flags],
            [code.value for code in evaluation.reason_codes],
        ] for item in candidates for evaluation in item.evaluations},
        "rows": {row.candidate_id: [row.rank, [flag.value for flag in row.flags]]
                 for row in ranking.rankable},
        "other_blocks": [[row.candidate_id for row in ranking.eliminated],
                         [row.candidate_id for row in ranking.not_evaluated],
                         [row.candidate_id for row in ranking.not_comparable.rows]],
    }
