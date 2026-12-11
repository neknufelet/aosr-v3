"""#1838 舊座椅結果相容分支的三個修復驗證考卷。"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.result_summary import build_summary
from aosr.gui.result_view import ResultView, build_result_view
from aosr.physics.report_validation import ReportInputError
from aosr.reporting.evaluation import (
    LoadedResult,
    ResultStanding,
    evaluate_point_timbres,
    load_result,
    purpose_settings,
    read_registry_settings,
    receiver_point_results,
    reevaluate,
)
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import Scheme, absolute_furniture
from aosr.scoring.channel_matching import ChannelPointInput, ChannelResponse, evaluate_channel_matching
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION,
    CandidateEvaluation,
    CategoryEvaluation,
    ListeningAreaChannelsPayload,
    QualityCategory,
    RawQuantity,
    TimbrePayload,
)
from aosr.scoring.listening_area import evaluate_listening_area, listening_area_pair_deviations
from aosr.scoring.listening_area_channels import evaluate_listening_area_channels
from aosr.scoring.receiver_set import ReceiverRole
from aosr.scoring.timbre import evaluate_timbre, timbre_input_from_report
from aosr.scoring.timbre_channels import evaluate_timbre_channels
from tests.engine import _scoring_source_model_control as control
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import relative_item
from tests.engine.test_scheme_pipeline import _analytic_scheme, shared_control_result, shared_control_scheme_result

OLD_PHYSICS = "phys-v1:" + "f" * 64


@pytest.fixture(scope="module")
def base_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _copy_doc(document: dict[str, object]) -> dict[str, object]:
    raw: object = json.loads(json.dumps(document))
    assert isinstance(raw, dict)
    return {str(key): value for key, value in raw.items()}


def _with_legacy_chair(document: dict[str, object]) -> dict[str, object]:
    updated = _copy_doc(document)
    scheme_doc = updated["scheme"]
    assert isinstance(scheme_doc, dict)
    scheme_doc["furniture"] = [relative_item(furniture_id="old-chair", kind="chair")]
    scheme = Scheme.model_validate(scheme_doc)
    chairs = absolute_furniture(scheme, include_chairs=True)
    assert chairs is not None
    chair_docs = [chair.model_dump(mode="json") for chair in chairs]
    pairs = updated["pairs"]
    assert isinstance(pairs, list)
    for pair in pairs:
        assert isinstance(pair, dict)
        inp = pair["input_document"]
        assert isinstance(inp, dict)
        inp["furniture"] = chair_docs
    updated["physics_identity"] = OLD_PHYSICS
    return updated


def _tune_surrounding_tilt_for_v13(
    result: SchemeResult, role: str, primary_id: str, surrounding_id: str, desired_diff: float,
) -> SchemeResult:
    """調高周圍點對數斜率，讓現行 v13 重算的傾斜差剛好落在 desired_diff（1.4999956 < 1.5）。"""
    timbres = evaluate_point_timbres(result, control.TARGETS)
    primary_payload = timbres[role, primary_id].payload
    assert isinstance(primary_payload, TimbrePayload)
    target_tilt = primary_payload.tilt_db_per_octave + desired_diff
    target_pair = next(p for p in result.pairs if p.role == role and p.receiver_id == surrounding_id)
    assert target_pair.report.points is not None
    orig_points = target_pair.report.points

    def measure(slope: float) -> float:
        scaled = tuple(
            pt.model_copy(update={"total_energy": pt.total_energy * (10.0 ** (slope * math.log2(pt.frequency_hz / 1000.0) / 10.0))})
            for pt in orig_points
        )
        report = target_pair.report.model_copy(update={"points": scaled})
        ev = evaluate_timbre(
            timbre_input_from_report(
                report, candidate_id=result.scheme.scheme_id, speaker_id=target_pair.speaker_id,
                receiver_id=target_pair.receiver_id, source_reference="三路接合報表共同能量基準",
                provenance=target_pair.provenance(result.engine_commit),
            ),
            purpose=result.scheme.purpose, quality_targets_path=control.TARGETS,
        )
        assert isinstance(ev.payload, TimbrePayload)
        return ev.payload.tilt_db_per_octave

    lo, hi = -4.0, 4.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if measure(mid) < target_tilt:
            lo = mid
        else:
            hi = mid
    slope = 0.5 * (lo + hi)
    tuned_points = tuple(
        pt.model_copy(update={"total_energy": pt.total_energy * (10.0 ** (slope * math.log2(pt.frequency_hz / 1000.0) / 10.0))})
        for pt in orig_points
    )
    new_pair = target_pair.model_copy(update={"report": target_pair.report.model_copy(update={"points": tuned_points})})
    pairs = tuple(new_pair if (p.role, p.receiver_id) == (role, surrounding_id) else p for p in result.pairs)
    return result.model_copy(update={"pairs": pairs})


def _replace_tilt(evaluation: CategoryEvaluation, new_tilt: float, version: str) -> CategoryEvaluation:
    payload = evaluation.payload
    assert isinstance(payload, TimbrePayload)
    new_payload = payload.model_copy(update={"tilt_db_per_octave": new_tilt})
    new_raw = tuple(
        item.model_copy(update={"value": new_tilt}) if item.name == "tilt_db_per_octave" else item
        for item in evaluation.raw_quantities
    )
    return evaluation.model_copy(update={"payload": new_payload, "raw_quantities": new_raw, "evaluator_version": version})


def _channel_points_for_matching(
    result: SchemeResult,
    timbres: dict[tuple[str, str], CategoryEvaluation],
    listening: CategoryEvaluation,
) -> tuple[ChannelPointInput, ...]:
    scheme = result.scheme
    pair_map = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    first = scheme.channel_group.channels[0].role
    t_fp = timbres[first, scheme.receiver_set.primary.receiver_id].settings_fingerprint
    return tuple(
        ChannelPointInput(
            receiver_id=pt.receiver_id, receiver_set_fingerprint=scheme.receiver_set.fingerprint,
            timbre_settings_fingerprint=t_fp, listening_area_settings_fingerprint=listening.settings_fingerprint,
            channel_group_fingerprint=scheme.channel_group.fingerprint,
            responses=tuple(
                ChannelResponse(
                    role=ch.role, timbre_evaluation=timbres[ch.role, pt.receiver_id],
                    frequencies_hz=tuple(p.frequency_hz for p in pair_map[ch.role, pt.receiver_id].report.points or ()),
                    total_energy=tuple(p.total_energy for p in pair_map[ch.role, pt.receiver_id].report.points or ()),
                    direct_distance_m=math.dist(
                        pair_map[ch.role, pt.receiver_id].report.scene.source_m.as_tuple(),
                        pair_map[ch.role, pt.receiver_id].report.scene.receiver_m.as_tuple(),
                    ),
                )
                for ch in scheme.channel_group.channels
            ),
        )
        for pt in scheme.receiver_set.points
    )


def _rebuild_v12_candidate(
    result: SchemeResult, role: str, primary_id: str, surrounding_id: str, stored_diff: float,
) -> CandidateEvaluation:
    """從同一組曲線構造存檔時的 v12 候選包，讓周圍點傾斜差為 stored_diff（1.5000040 > 1.5）。"""
    timbres_v13 = evaluate_point_timbres(result, control.TARGETS)
    prim_payload = timbres_v13[role, primary_id].payload
    assert isinstance(prim_payload, TimbrePayload)
    stored_tilt = prim_payload.tilt_db_per_octave + stored_diff
    timbres_v12 = {
        key: (
            _replace_tilt(ev, stored_tilt, "aosr.scoring.timbre.v12")
            if key == (role, surrounding_id)
            else ev.model_copy(update={"evaluator_version": "aosr.scoring.timbre.v12"})
        )
        for key, ev in timbres_v13.items()
    }
    scheme = result.scheme
    pair_map = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    settings = read_registry_settings(control.TARGETS, scheme.purpose)
    first = scheme.channel_group.channels[0].role
    scene = timbres_v12[first, primary_id].scene_fingerprint
    t_fp = timbres_v12[first, primary_id].settings_fingerprint
    singles = {
        ch.role: evaluate_listening_area(
            scheme.receiver_set, receiver_point_results(scheme, pair_map, timbres_v12, ch.role),
            candidate_id=scheme.scheme_id, speaker_id=ch.speaker_id, timbre_settings_fingerprint=t_fp,
            scene_fingerprint=scene, feature_match_tolerance_hz=scheme.channel_group.feature_match_tolerance_hz,
            broadband_range_hz=settings.broadband_range_hz,
        )
        for ch in scheme.channel_group.channels
    }
    listening = evaluate_listening_area_channels(
        scheme.channel_group, scheme.receiver_set, singles, candidate_id=scheme.scheme_id,
        scene_fingerprint=scene, listening_area_settings_fingerprint=singles[first].settings_fingerprint,
    )
    ch_points = _channel_points_for_matching(result, timbres_v12, listening)
    reflections = next(item for item in result.candidate.evaluations if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    timbre_ch = evaluate_timbre_channels(
        scheme.channel_group, primary_id,
        {ch.role: timbres_v12[ch.role, primary_id] for ch in scheme.channel_group.channels},
        candidate_id=scheme.scheme_id, scene_fingerprint=scene, timbre_settings_fingerprint=t_fp,
    )
    matching = evaluate_channel_matching(
        scheme.receiver_set, ch_points, candidate_id=scheme.scheme_id, scene_fingerprint=scene,
        timbre_settings_fingerprint=t_fp, listening_area_settings_fingerprint=listening.settings_fingerprint,
        channel_group=scheme.channel_group, purpose=scheme.purpose, quality_targets_path=control.TARGETS,
        reflections=reflections, sound_speed_m_s=scheme.scene.sound_speed_m_s,
    )
    kept = tuple(
        ev for ev in result.candidate.evaluations
        if ev.category not in {QualityCategory.TIMBRE_BALANCE, QualityCategory.LISTENING_AREA_STABILITY, QualityCategory.CHANNEL_MATCHING}
    )
    return CandidateEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION, candidate_id=scheme.scheme_id,
        scene_fingerprint=scene, evaluations=(timbre_ch, listening, matching, *kept),
    )


def _legacy_v12_chair_document(base_result: SchemeResult) -> tuple[dict[str, object], str, str, str]:
    role = base_result.scheme.channel_group.channels[0].role
    primary_id = base_result.scheme.receiver_set.primary.receiver_id
    surr_id = next(pt.receiver_id for pt in base_result.scheme.receiver_set.points if pt.role is ReceiverRole.SURROUNDING)
    tuned = _tune_surrounding_tilt_for_v13(base_result, role, primary_id, surr_id, desired_diff=1.4999956)
    v12_cand = _rebuild_v12_candidate(tuned, role, primary_id, surr_id, stored_diff=1.5000040)
    legacy = _with_legacy_chair(tuned.model_copy(update={"candidate": v12_cand}).model_dump(mode="json"))
    return legacy, role, primary_id, surr_id


def _load_saved_doc(tmp_path: Path, document: dict[str, object], *, targets: Path = control.TARGETS) -> LoadedResult:
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return load_result(
        path, capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=DIRECTIVITY, quality_targets_path=targets,
        physics_identity="phys-v1:" + "0" * 64,
    )


def _drop_channel_matching_registry(tmp_path: Path) -> Path:
    text = control.TARGETS.read_text(encoding="utf-8")
    needle = '  "channel_matching",\n'
    assert needle in text
    path = tmp_path / "targets_no_cm.toml"
    path.write_text(text.replace(needle, "", 1), encoding="utf-8")
    return path


def _assert_tilt_summary_and_pair_agree(view: ResultView, role: str, primary_id: str, surr_id: str) -> None:
    summary = next(
        s for s in view.listening_area.summaries
        if s.role == role and s.metric == "tilt" and s.group == "primary_to_surrounding"
    )
    pair = next(
        p for p in view.listening_area.pairs
        if p.role == role and p.metric == "tilt" and p.group == "primary_to_surrounding"
        and p.receiver_id == surr_id and p.reference_id == primary_id
    )
    assert summary.over_limit is True
    assert summary.worst_value_text == "1.500"
    assert pair.value == pytest.approx(1.5000040)
    assert pair.value_text == summary.worst_value_text
    assert pair.over_limit is summary.over_limit
    assert "超過暫定線" in pair.status_text


def test_legacy_chair_listening_area_summary_and_pairs_keep_stored_timbre_version(
    tmp_path: Path, base_result: SchemeResult,
) -> None:
    """#1838 第 1 條：含座椅舊結果走照存檔顯示時，摘要與逐座位明細必須使用同一版存檔量法。"""
    document, role, primary_id, surr_id = _legacy_v12_chair_document(base_result)
    loaded = _load_saved_doc(tmp_path, document)
    assert loaded.standing is ResultStanding.NEEDS_PHYSICS
    assert loaded.shown_as_stored is True
    view = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    _assert_tilt_summary_and_pair_agree(view, role, primary_id, surr_id)


def test_legacy_chair_dropped_channel_matching_uses_stored_candidate_via_api(
    tmp_path: Path, base_result: SchemeResult, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """登記簿不再列聲道匹配時，結果頁 API 仍透過 stored_candidate 保留舊音色逐座位明細。"""
    document, role, primary_id, surr_id = _legacy_v12_chair_document(base_result)
    dropped_registry = _drop_channel_matching_registry(tmp_path)
    monkeypatch.setattr("aosr.gui.app.config_path",
                        lambda name: dropped_registry if name == "quality_targets.toml" else config_path(name))
    run_id = "d" * 32
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{run_id}.json").write_text(json.dumps(document), encoding="utf-8")
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, runner=(sys.executable,))),
                    base_url="http://localhost") as client:
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 200, response.text
        data = response.json()
        summary = next(
            s for s in data["listening_area"]["summaries"]
            if s["role"] == role and s["metric"] == "tilt" and s["group"] == "primary_to_surrounding"
        )
        pair = next(
            p for p in data["listening_area"]["pairs"]
            if p["role"] == role and p["metric"] == "tilt" and p["group"] == "primary_to_surrounding"
            and p["receiver_id"] == surr_id and p["reference_id"] == primary_id
        )
        assert summary["over_limit"] is True and summary["worst_value_text"] == "1.500"
        assert pair["value"] == pytest.approx(1.5000040)
        assert pair["value_text"] == summary["worst_value_text"]
        assert pair["over_limit"] is summary["over_limit"]


@pytest.mark.parametrize("bad_field", ["beta_corner_hz", "beta_exponent"])
def test_legacy_chair_does_not_skip_unrelated_physics_input_validation(
    tmp_path: Path, base_result: SchemeResult, bad_field: str,
) -> None:
    """#1838 第 2 條：含座椅舊結果仍必須對無關座椅的物理輸入做正式驗證，不可靜靜通過。"""
    document = _with_legacy_chair(base_result.model_dump(mode="json"))
    scheme_doc = document["scheme"]
    assert isinstance(scheme_doc, dict)
    scheme_doc["source_model"] = "product_default"
    pairs = document["pairs"]
    assert isinstance(pairs, list)
    for target_pair in pairs:
        assert isinstance(target_pair, dict)
        inp = target_pair["input_document"]
        assert isinstance(inp, dict)
        inp["source_model"] = {
            "kind": "analytic_axisymmetric_two_parameter_v1",
            "parameters": {
                "beta_limit": 0.5,
                "beta_corner_hz": -1.0 if bad_field == "beta_corner_hz" else 1000.0,
                "beta_exponent": -1.0 if bad_field == "beta_exponent" else 1.0,
                "power_floor_limit_db": -6.0, "power_floor_corner_hz": 1000.0, "power_floor_exponent": 1.0,
            },
            "aim_m": {"x": 3.0, "y": 4.0, "z": 1.2},
        }
    path = tmp_path / "invalid_physics_chair.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=bad_field):
        load_result(
            path, capabilities=load_capabilities(config_path("capabilities.toml")),
            directivity=DIRECTIVITY, quality_targets_path=control.TARGETS,
            physics_identity=base_result.physics_identity,
        )
    with pytest.raises(ValueError, match=bad_field):
        load_result(
            path, capabilities=load_capabilities(config_path("capabilities.toml")),
            directivity=DIRECTIVITY, quality_targets_path=control.TARGETS,
            physics_identity=OLD_PHYSICS,
        )


@pytest.mark.parametrize("contract_break", ["obsolete_version", "renamed_category"])
def test_legacy_chair_with_obsolete_candidate_opens_result_and_provides_rerun(
    tmp_path: Path, base_result: SchemeResult, contract_break: str,
) -> None:
    """#1838 第 3 條：含座椅且舊評分契約解不開時，結果頁不崩潰且仍提供 rerun_url 重算入口。"""
    document = _with_legacy_chair(base_result.model_dump(mode="json"))
    candidate = document["candidate"]
    assert isinstance(candidate, dict)
    if contract_break == "obsolete_version":
        candidate["schema_version"] = "aosr.candidate_evaluation.v3"
    else:
        candidate["evaluations"][0]["category"] = "renamed_category"

    loaded = _load_saved_doc(tmp_path, document)
    assert loaded.standing is ResultStanding.NEEDS_PHYSICS
    assert loaded.stored_candidate is None
    assert loaded.result.candidate.evaluations == ()
    assert "座椅不計入" in loaded.note

    view = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    summary = build_summary(loaded.result, view, load_quality_targets(control.TARGETS))
    assert view.reverberation.bands == ()
    assert view.reflections and all(item.state == "not_evaluated" for item in view.reflections)
    assert view.listening_area.state == "not_evaluated"
    assert view.listening_area.summaries == () and view.listening_area.pairs == ()
    assert summary.figures

    run_id = "c" * 32
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    save_result(loaded.result, results_dir / f"{run_id}.json")
    (results_dir / f"{run_id}.json").write_text(json.dumps(document), encoding="utf-8")
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, runner=(sys.executable,))),
                    base_url="http://localhost") as client:
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["standing"] == "needs_physics"
        assert data["rerun_url"] == f"/api/results/{run_id}/rerun"


@pytest.fixture(scope="module")
def analytic_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_scheme_result(tmp_path_factory, worker_id, "compat-analytic", _analytic_scheme())


def _withdrawn_directivity_table() -> CapabilityTable:
    table = load_capabilities(config_path("capabilities.toml"))
    entry = table.for_entry("source_directivity")
    updated_caps = tuple(
        row.model_copy(update={"status": "unsupported", "note": "compat test: withdrawn source"})
        if row.materials == "analytic_axisymmetric_two_parameter_v1" else row
        for row in entry.capability
    )
    updated_entry = entry.model_copy(update={"capability": updated_caps})
    return table.model_copy(update={
        "entry": tuple(updated_entry if item.name == "source_directivity" else item for item in table.entry)
    })


def _with_partial_chair(document: dict[str, object], chair_index: int) -> dict[str, object]:
    updated = _with_legacy_chair(document)
    pairs = updated["pairs"]
    assert isinstance(pairs, list)
    for index, pair in enumerate(pairs):
        if index != chair_index:
            assert isinstance(pair, dict)
            inp = pair["input_document"]
            assert isinstance(inp, dict)
            inp.pop("furniture", None)
    return updated


@pytest.mark.parametrize("control_name", ["wall-1", "wall-2"])
def test_normal_control_listening_area_pairs_match_registered_broadband_bounds(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str, control_name: str,
) -> None:
    """#1838 補充 A：無座椅正常結果的逐座位音量差必須用登記的 20–8000 Hz 邊界，與主線逐位相同。"""
    result = shared_control_result(tmp_path_factory, worker_id, control_name)
    path = tmp_path / f"{control_name}.json"
    save_result(result, path)
    loaded = load_result(
        path, capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=DIRECTIVITY, quality_targets_path=control.TARGETS,
        physics_identity=result.physics_identity,
    )
    assert loaded.standing is ResultStanding.CURRENT
    assert loaded.shown_as_stored is False
    view = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    settings = read_registry_settings(control.TARGETS, loaded.result.scheme.purpose)
    assert settings.broadband_range_hz == (20.0, 8000.0)
    pair_map = {(pair.role, pair.receiver_id): pair for pair in loaded.result.pairs}
    timbres = evaluate_point_timbres(loaded.result, control.TARGETS)
    listening = next(
        item for item in loaded.result.candidate.evaluations
        if item.category is QualityCategory.LISTENING_AREA_STABILITY
    )
    assert isinstance(listening.payload, ListeningAreaChannelsPayload)
    for channel in listening.payload.channels:
        points = receiver_point_results(loaded.result.scheme, pair_map, timbres, channel.role)
        expected = listening_area_pair_deviations(
            loaded.result.scheme.receiver_set, points, broadband_range_hz=settings.broadband_range_hz,
        )
        actual_by_key = {
            (p.metric, p.group, p.receiver_id, p.reference_id): p
            for p in view.listening_area.pairs if p.role == channel.role
        }
        assert len(actual_by_key) == len(expected)
        for item in expected:
            seen = actual_by_key[item.metric, item.group, item.receiver_id, item.reference_id]
            assert seen.value == item.value
        level_pairs = [
            p.value for p in view.listening_area.pairs
            if p.role == channel.role and p.metric == "overall_level" and p.group == "primary_to_surrounding"
        ]
        assert max(level_pairs) == channel.payload.overall_level_stability.primary_to_surrounding.worst_deviation.value


@pytest.mark.parametrize("with_chair", [False, True])
@pytest.mark.parametrize("bad_input", ["beta_limit", "aim_m"])
def test_withdrawn_source_still_validates_non_chair_physics_inputs(
    tmp_path: Path, analytic_result: SchemeResult, with_chair: bool, bad_input: str,
) -> None:
    """#1838 補充 B：能力表停用聲源時，有效參數對照照存檔顯示，越界或損壞的非座椅物理輸入必須拒收。"""
    withdrawn = _withdrawn_directivity_table()
    withdrawn_identity = physics_identity(capabilities=withdrawn, directivity=DIRECTIVITY)
    base_doc = (
        _with_partial_chair(analytic_result.model_dump(mode="json"), chair_index=0)
        if with_chair
        else _copy_doc(analytic_result.model_dump(mode="json"))
    )
    control_path = tmp_path / "withdrawn_valid.json"
    control_path.write_text(json.dumps(base_doc), encoding="utf-8")
    loaded = load_result(
        control_path, capabilities=withdrawn, directivity=DIRECTIVITY,
        quality_targets_path=control.TARGETS, physics_identity=withdrawn_identity,
    )
    assert loaded.standing is ResultStanding.NEEDS_PHYSICS
    assert loaded.shown_as_stored is True
    view = build_result_view(
        loaded.result, quality_targets_path=control.TARGETS, stored_candidate=loaded.stored_candidate,
    )
    assert view.ranking_status == "rankable"

    corrupted_doc = _copy_doc(base_doc)
    pairs = corrupted_doc["pairs"]
    assert isinstance(pairs, list)
    target_pair = pairs[-1]
    assert isinstance(target_pair, dict)
    inp = target_pair["input_document"]
    assert isinstance(inp, dict)
    source = inp["source_model"]
    assert isinstance(source, dict)
    if bad_input == "beta_limit":
        params = source["parameters"]
        assert isinstance(params, dict)
        params["beta_limit"] = DIRECTIVITY.allowed_range.beta_max + 1.0
    else:
        source["aim_m"] = {"x": -1.0, "y": 4.0, "z": 1.2}
    bad_path = tmp_path / "withdrawn_bad.json"
    bad_path.write_text(json.dumps(corrupted_doc), encoding="utf-8")
    with pytest.raises(ReportInputError, match=bad_input):
        load_result(
            bad_path, capabilities=withdrawn, directivity=DIRECTIVITY,
            quality_targets_path=control.TARGETS, physics_identity=withdrawn_identity,
        )


def _listening_eval(candidate: CandidateEvaluation) -> CategoryEvaluation:
    return next(
        item for item in candidate.evaluations
        if item.category is QualityCategory.LISTENING_AREA_STABILITY
    )


def _historic_targets_file(tmp_path: Path, name: str, bounds_hz: tuple[float, float]) -> Path:
    original = control.TARGETS.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(key = "channel_matching\.broadband_range_hz"\nvalue = )\[[^\n]+\]',
        lambda match: f"{match[1]}[{bounds_hz[0]!r}, {bounds_hz[1]!r}]",
        original,
    )
    assert count == 1
    path = tmp_path / name
    path.write_text(updated, encoding="utf-8")
    return path


def _assert_right_overall_matches_summary(
    view: ResultView, expected_value: float,
) -> None:
    summary = next(
        item for item in view.listening_area.summaries
        if item.role == "right" and item.metric == "overall_level"
        and item.group == "primary_to_surrounding"
    )
    pair = next(
        item for item in view.listening_area.pairs
        if item.role == "right" and item.metric == "overall_level"
        and item.group == "primary_to_surrounding"
    )
    assert pair.value == expected_value
    assert pair.value_text == summary.worst_value_text


def test_legacy_chair_historical_broadband_summary_matches_pair(
    tmp_path: Path, base_result: SchemeResult,
) -> None:
    """#1838 r3 審查情境：以舊頻帶（20–7896.119426088657 Hz）評估的舊座椅存檔，明細與摘要一致。"""
    current = load_capabilities(config_path("capabilities.toml"))
    payload = _listening_eval(base_result.candidate).payload
    assert isinstance(payload, ListeningAreaChannelsPayload)
    axis = payload.channels[0].payload.frequency_support.overall_level_frequencies_hz
    historic_targets = _historic_targets_file(tmp_path, "historic_axis_targets.toml", (axis[0], axis[-1]))
    stored = reevaluate(
        base_result, quality_targets_path=historic_targets,
        capabilities=current, directivity=DIRECTIVITY,
    )
    document = _with_partial_chair(
        base_result.model_copy(update={"candidate": stored}).model_dump(mode="json"), 0,
    )
    path = tmp_path / "historical.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded = load_result(
        path, capabilities=current, directivity=DIRECTIVITY,
        quality_targets_path=control.TARGETS,
        physics_identity=physics_identity(capabilities=current, directivity=DIRECTIVITY),
    )
    assert loaded.shown_as_stored is True
    assert _listening_eval(loaded.result.candidate) == _listening_eval(stored)
    stored_payload = _listening_eval(stored).payload
    assert isinstance(stored_payload, ListeningAreaChannelsPayload)
    right = next(channel for channel in stored_payload.channels if channel.role == "right")
    stored_value = right.payload.overall_level_stability.primary_to_surrounding.worst_deviation.value
    view_with_stored = build_result_view(
        loaded.result, quality_targets_path=control.TARGETS, stored_candidate=loaded.stored_candidate,
    )
    _assert_right_overall_matches_summary(view_with_stored, stored_value)
    view_without_stored = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    _assert_right_overall_matches_summary(view_without_stored, stored_value)


@pytest.mark.parametrize("with_chair", [True, False])
def test_broadband_range_follows_stored_purpose_only_when_shown_as_stored(
    tmp_path: Path, base_result: SchemeResult, with_chair: bool,
) -> None:
    """#1838 r3：照存檔顯示用存檔記錄的頻帶（含 purpose_settings）；重評結果用現行登記頻帶。"""
    current = load_capabilities(config_path("capabilities.toml"))
    historic_targets = _historic_targets_file(tmp_path, "historic_band_targets.toml", (40.0, 4000.0))
    stored_cand = reevaluate(
        base_result, quality_targets_path=historic_targets,
        capabilities=current, directivity=DIRECTIVITY,
    )
    stored_purpose = purpose_settings(historic_targets, base_result.scheme.purpose)
    updated = base_result.model_copy(update={"candidate": stored_cand, "purpose_settings": stored_purpose})
    document = (
        _with_partial_chair(updated.model_dump(mode="json"), 0)
        if with_chair else _copy_doc(updated.model_dump(mode="json"))
    )
    path = tmp_path / "historical_purpose.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded = load_result(
        path, capabilities=current, directivity=DIRECTIVITY,
        quality_targets_path=control.TARGETS,
        physics_identity=physics_identity(capabilities=current, directivity=DIRECTIVITY),
    )
    expected_cand = stored_cand if with_chair else base_result.candidate
    expected_payload = _listening_eval(expected_cand).payload
    assert isinstance(expected_payload, ListeningAreaChannelsPayload)
    right = next(channel for channel in expected_payload.channels if channel.role == "right")
    expected_value = right.payload.overall_level_stability.primary_to_surrounding.worst_deviation.value
    if with_chair:
        assert loaded.shown_as_stored is True
    else:
        assert loaded.shown_as_stored is False
        assert loaded.standing is ResultStanding.REMEASURED
    view = build_result_view(
        loaded.result, quality_targets_path=control.TARGETS, stored_candidate=loaded.stored_candidate,
    )
    _assert_right_overall_matches_summary(view, expected_value)
