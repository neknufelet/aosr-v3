"""#1852 無法證實舊寬頻帶邊界時，照存檔顯示不得冒用現行頻帶算明細。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting.evaluation import (
    LoadedResult,
    ResultStanding,
    evaluate_point_timbres,
    listening_area_deviations_by_role,
    load_result,
    read_registry_settings,
    receiver_point_results,
    reevaluate,
)
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult, save_result
from aosr.scoring.contract import (
    CandidateEvaluation,
    CategoryEvaluation,
    ListeningAreaChannelsPayload,
    QualityCategory,
)
from aosr.scoring.listening_area import listening_area_pair_deviations
from tests.engine import _scoring_source_model_control as control
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_legacy_chair_compat import _copy_doc, _with_partial_chair
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def wall1_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _historic_targets_file(tmp_path: Path, bounds_hz: tuple[float, float]) -> Path:
    original = control.TARGETS.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(key = "channel_matching\.broadband_range_hz"\nvalue = )\[[^\n]+\]',
        lambda match: f"{match[1]}[{bounds_hz[0]!r}, {bounds_hz[1]!r}]",
        original,
    )
    assert count == 1
    path = tmp_path / "historic_40_4000.toml"
    path.write_text(updated, encoding="utf-8")
    return path


def _listening_eval(candidate: CandidateEvaluation) -> CategoryEvaluation:
    return next(
        item for item in candidate.evaluations
        if item.category is QualityCategory.LISTENING_AREA_STABILITY
    )


def _unverified_40_4000_doc(
    tmp_path: Path,
    base_result: SchemeResult,
    *,
    evaluator_version: str | None = None,
) -> tuple[dict[str, object], dict[str, float], dict[str, float]]:
    """製作 #1852 情境：40–4000 Hz 量出，快照記 20–8000 Hz，取樣軸末點為 3948.06 Hz。"""
    current = load_capabilities(config_path("capabilities.toml"))
    historic_targets = _historic_targets_file(tmp_path, (40.0, 4000.0))
    stored_cand = reevaluate(
        base_result, quality_targets_path=historic_targets,
        capabilities=current, directivity=DIRECTIVITY,
    )
    # 故意保留 base_result（20–8000 Hz）的 purpose_settings，使快照與 40–4000 Hz 不符。
    updated = base_result.model_copy(update={"candidate": stored_cand})
    document = _with_partial_chair(updated.model_dump(mode="json"), 0)
    if evaluator_version is not None:
        cand_doc = document["candidate"]
        assert isinstance(cand_doc, dict)
        evals = cand_doc["evaluations"]
        assert isinstance(evals, list)
        for ev in evals:
            if isinstance(ev, dict) and ev.get("category") == "listening_area_stability":
                pl = ev["payload"]
                assert isinstance(pl, dict)
                pl["listening_area_evaluator_version"] = evaluator_version
    stored_payload = _listening_eval(stored_cand).payload
    assert isinstance(stored_payload, ListeningAreaChannelsPayload)
    stored_worst = {
        ch.role: ch.payload.overall_level_stability.primary_to_surrounding.worst_deviation.value
        for ch in stored_payload.channels
    }
    current_payload = _listening_eval(base_result.candidate).payload
    assert isinstance(current_payload, ListeningAreaChannelsPayload)
    current_worst = {
        ch.role: ch.payload.overall_level_stability.primary_to_surrounding.worst_deviation.value
        for ch in current_payload.channels
    }
    return document, stored_worst, current_worst


def _load_doc(tmp_path: Path, document: dict[str, object]) -> LoadedResult:
    path = tmp_path / "unverified.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    current = load_capabilities(config_path("capabilities.toml"))
    return load_result(
        path, capabilities=current, directivity=DIRECTIVITY,
        quality_targets_path=control.TARGETS,
        physics_identity=physics_identity(capabilities=current, directivity=DIRECTIVITY),
    )


def _assert_view_marks_unverified_overall(
    view: ResultView, stored_worst: dict[str, float], current_worst: dict[str, float],
) -> None:
    for role in ("right", "left"):
        summary = next(
            item for item in view.listening_area.summaries
            if item.role == role and item.metric == "overall_level"
            and item.group == "primary_to_surrounding"
        )
        assert summary.worst_value_text == f"{stored_worst[role]:.2f}"
        overall_pairs = [
            item for item in view.listening_area.pairs
            if item.role == role and item.metric == "overall_level"
        ]
        for pair in overall_pairs:
            assert pair.value != pytest.approx(current_worst[role])
        assert not overall_pairs
        for metric in ("tilt", "ripple_rms"):
            metric_summary = next(
                item for item in view.listening_area.summaries
                if item.role == role and item.metric == metric
                and item.group == "primary_to_surrounding"
            )
            metric_pairs = [
                item for item in view.listening_area.pairs
                if item.role == role and item.metric == metric
                and item.group == "primary_to_surrounding"
            ]
            assert metric_pairs
            assert max(p.value_text for p in metric_pairs) == metric_summary.worst_value_text
    assert "需要重算" in getattr(view.listening_area, "detail_note", "")
    assert {
        (item.role, item.group, item.receiver_id, item.reference_id)
        for item in view.listening_area.pair_choices
    } == {
        (item.role, item.group, item.receiver_id, item.reference_id)
        for item in view.listening_area.pairs
    }


@pytest.mark.parametrize("eval_version", [None, "aosr.scoring.listening_area.v6"])
def test_unverified_broadband_band_does_not_show_current_band_detail(
    tmp_path: Path, wall1_result: SchemeResult, eval_version: str | None,
) -> None:
    """#1852：無法從指紋證實舊寬頻帶時，明細不得出現現行頻帶算出的數字，須標成需要重算。"""
    document, stored_worst, current_worst = _unverified_40_4000_doc(
        tmp_path, wall1_result, evaluator_version=eval_version,
    )
    assert stored_worst["right"] != pytest.approx(current_worst["right"])
    loaded = _load_doc(tmp_path, document)
    assert loaded.standing is ResultStanding.NEEDS_PHYSICS
    assert loaded.shown_as_stored is True

    view_with_stored = build_result_view(
        loaded.result, quality_targets_path=control.TARGETS,
        stored_candidate=loaded.stored_candidate,
    )
    _assert_view_marks_unverified_overall(view_with_stored, stored_worst, current_worst)

    view_without_stored = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    _assert_view_marks_unverified_overall(view_without_stored, stored_worst, current_worst)


def test_unverified_broadband_band_api_response_marks_recalculation(
    tmp_path: Path, wall1_result: SchemeResult,
) -> None:
    """結果頁 API 回應 HTTP 200、保留摘要與重算入口，overall_level 明細不給數字且標需要重算。"""
    document, stored_worst, current_worst = _unverified_40_4000_doc(tmp_path, wall1_result)
    run_id = "e" * 32
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{run_id}.json").write_text(json.dumps(document), encoding="utf-8")
    with TestClient(
        create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, runner=(sys.executable,))),
        base_url="http://localhost",
    ) as client:
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["standing"] == "needs_physics"
        assert data["rerun_url"] == f"/api/results/{run_id}/rerun"
        area = data["listening_area"]
        for role in ("right", "left"):
            summary = next(
                s for s in area["summaries"]
                if s["role"] == role and s["metric"] == "overall_level"
                and s["group"] == "primary_to_surrounding"
            )
            assert summary["worst_value_text"] == f"{stored_worst[role]:.2f}"
            overall_pairs = [
                p for p in area["pairs"] if p["role"] == role and p["metric"] == "overall_level"
            ]
            for pair in overall_pairs:
                assert pair["value"] != pytest.approx(current_worst[role])
            assert not overall_pairs
        assert "需要重算" in area.get("detail_note", "")


def test_listening_area_deviations_by_role_omits_unverified_overall_level(
    tmp_path: Path, wall1_result: SchemeResult,
) -> None:
    """底層頻帶選擇找不到可證實頻帶時，不回傳冒用現行頻帶的 overall_level，只保留已驗證音色差。"""
    document, _, _ = _unverified_40_4000_doc(tmp_path, wall1_result)
    loaded = _load_doc(tmp_path, document)
    listening = _listening_eval(loaded.result.candidate)
    payload = listening.payload
    assert isinstance(payload, ListeningAreaChannelsPayload)
    deviations_by_role = listening_area_deviations_by_role(
        loaded.result, listening, payload,
        quality_targets_path=control.TARGETS, stored_candidate=loaded.stored_candidate,
    )
    pair_map = {(pair.role, pair.receiver_id): pair for pair in loaded.result.pairs}
    timbres = evaluate_point_timbres(loaded.result, control.TARGETS)
    current_range = read_registry_settings(control.TARGETS, loaded.result.scheme.purpose).broadband_range_hz
    for ch in payload.channels:
        devs = deviations_by_role[ch.role]
        assert all(item.metric != "overall_level" for item in devs)
        expected = [
            item for item in listening_area_pair_deviations(
                loaded.result.scheme.receiver_set,
                receiver_point_results(loaded.result.scheme, pair_map, timbres, ch.role),
                broadband_range_hz=current_range,
            )
            if item.metric != "overall_level"
        ]
        assert list(devs) == expected


def test_results_script_displays_listening_detail_note() -> None:
    from aosr.gui.app import STATIC

    script = (STATIC / "results.js").read_text(encoding="utf-8")
    assert "view.listening_area.detail_note" in script
    assert "if (view.listening_area.detail_note)" in script


@pytest.mark.parametrize("control_name", ["wall-1", "wall-2"])
def test_normal_controls_unchanged_with_verified_broadband_band(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str, control_name: str,
) -> None:
    """無座椅正常控制組的頻帶可證實，結果頁資料不帶重算提示且數值逐位一致。"""
    result = shared_control_result(tmp_path_factory, worker_id, control_name)
    path = tmp_path / f"{control_name}.json"
    save_result(result, path)
    current = load_capabilities(config_path("capabilities.toml"))
    loaded = load_result(
        path, capabilities=current, directivity=DIRECTIVITY,
        quality_targets_path=control.TARGETS, physics_identity=result.physics_identity,
    )
    assert loaded.standing is ResultStanding.CURRENT
    view = build_result_view(loaded.result, quality_targets_path=control.TARGETS)
    assert getattr(view.listening_area, "detail_note", "") == ""
    assert "detail_note" not in view.model_dump(mode="json")["listening_area"]
    assert all(pair.value is not None for pair in view.listening_area.pairs)
    _copy_doc(view.model_dump(mode="json"))
