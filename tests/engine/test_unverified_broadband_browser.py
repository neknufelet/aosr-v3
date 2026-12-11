"""#1852 r2：混合驗證狀態（僅單聲道無法證實舊寬頻帶）結果頁瀏覽器考卷。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.reporting.evaluation import (
    _listening_evaluation,
    evaluate_point_timbres,
    read_registry_settings,
    reevaluate,
)
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import ListeningAreaChannelsPayload
from tests.engine import _scoring_source_model_control as control
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_gui_browser import (
    RUN_ID,
    _assert_quiet,
    _assert_text_is_formatted,
    _open,
    _serve,
    _wait_for_lines,
    browser as browser,
)
from tests.engine.test_legacy_chair_compat import _with_partial_chair
from tests.engine.test_scheme_pipeline import shared_control_result
from tests.engine.test_unverified_broadband_compat import (
    _historic_targets_file,
    _unverified_40_4000_doc,
)

HISTORIC = (40.0, 4000.0)
GROUP = "primary_to_surrounding"


@pytest.fixture(scope="module")
def wall1_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _mixed_axis_doc(tmp_path: Path, base_result: SchemeResult) -> dict[str, object]:
    """僅左聲道取樣軸補上 40 與 4000 Hz（右聲道仍為 3948.06 Hz 無法證實）。"""
    pairs = []
    for pair in base_result.pairs:
        if pair.role == "left":
            assert pair.report.points is not None
            points = list(pair.report.points)
            for bound in HISTORIC:
                if any(point.frequency_hz == bound for point in points):
                    continue
                nearest = min(points, key=lambda point: abs(point.frequency_hz - bound))
                points.append(nearest.model_copy(update={"frequency_hz": bound}))
            points.sort(key=lambda point: point.frequency_hz)
            pair = pair.model_copy(update={"report": pair.report.model_copy(update={"points": tuple(points)})})
        pairs.append(pair)
    result = base_result.model_copy(update={"pairs": tuple(pairs), "physics_identity": "phys-v1:" + "0" * 64})
    targets = _historic_targets_file(tmp_path, HISTORIC)
    current = load_capabilities(config_path("capabilities.toml"))
    candidate = reevaluate(result, quality_targets_path=targets, capabilities=current, directivity=DIRECTIVITY)
    timbres = evaluate_point_timbres(result, control.TARGETS)
    first = result.scheme.channel_group.channels[0].role
    primary = result.scheme.receiver_set.primary.receiver_id
    point = timbres[first, primary]
    listening = _listening_evaluation(
        result.scheme,
        {(pair.role, pair.receiver_id): pair for pair in pairs},
        timbres,
        read_registry_settings(targets, result.scheme.purpose),
        point.scene_fingerprint,
        point.settings_fingerprint,
    )
    candidate = candidate.model_copy(update={"evaluations": tuple(
        listening if ev.category == listening.category else ev for ev in candidate.evaluations
    )})
    payload = listening.payload
    assert isinstance(payload, ListeningAreaChannelsPayload)
    axes = {ch.role: ch.payload.frequency_support.overall_level_frequencies_hz for ch in payload.channels}
    assert (axes["left"][0], axes["left"][-1]) == HISTORIC
    assert (axes["right"][0], axes["right"][-1]) != HISTORIC
    return _with_partial_chair(result.model_copy(update={"candidate": candidate}).model_dump(mode="json"), 0)


def _mixed_support_doc(tmp_path: Path, base_result: SchemeResult) -> dict[str, object]:
    """在無法證實存檔中僅將左聲道 frequency_support 首尾補齊為 40 與 4000 Hz。"""
    document, _, _ = _unverified_40_4000_doc(tmp_path, base_result)
    candidate = cast(dict[str, object], document["candidate"])
    evaluations = cast(list[dict[str, object]], candidate["evaluations"])
    listening = next(ev for ev in evaluations if ev.get("category") == "listening_area_stability")
    payload = cast(dict[str, object], listening["payload"])
    channels = cast(list[dict[str, object]], payload["channels"])
    axes: dict[str, list[float]] = {}
    for ch in channels:
        ch_payload = cast(dict[str, object], ch["payload"])
        support = cast(dict[str, object], ch_payload["frequency_support"])
        axes[str(ch["role"])] = cast(list[float], support["overall_level_frequencies_hz"])
    lower, upper = HISTORIC
    axes["left"][:] = [lower, *(hz for hz in axes["left"] if lower < hz < upper), upper]
    assert (axes["right"][0], axes["right"][-1]) != HISTORIC
    SchemeResult.model_validate(document)
    return document


def _read_channel_ui(page: Page, area: dict[str, object], overall_label: str, role: str) -> tuple[str, str, str, list[str]]:
    summaries = cast(list[dict[str, object]], area["summaries"])
    choices = cast(list[dict[str, object]], area["pair_choices"])
    summary = next(
        s for s in summaries if (s["role"], s["metric"], s["group"]) == (role, "overall_level", GROUP)
    )
    choice = next(
        c for c in choices
        if (c["role"], c["group"], c["receiver_id"], c["reference_id"])
        == (role, GROUP, summary["worst_receiver_id"], summary["worst_reference_id"])
    )
    page.locator(f"#speaker-buttons button[data-role={role}]").click()
    _wait_for_lines(page)
    value_text = str(summary["worst_value_text"])
    assert f"{value_text} dB" in page.locator("#summary").inner_text()
    page.locator("#pair-buttons").get_by_role("button", name=str(choice["button_text"]), exact=True).click()
    status_text = page.locator("#listening-status").inner_text()
    detail_text = page.locator("#pair-detail").inner_text()
    metrics = page.locator("#pair-detail table tr td:first-child").all_inner_texts()
    assert overall_label in metrics or "需要重算" in detail_text
    return value_text, status_text, detail_text, metrics


@pytest.mark.parametrize("variant", ["mixed-axis", "mixed-support", "unknown"])
def test_mixed_broadband_verification_matches_selected_channel_in_browser(
    tmp_path: Path, browser: Browser, wall1_result: SchemeResult, variant: str,
) -> None:
    """所選聲道的狀態列與明細提示必須各自對上該聲道，左聲道已證實時不得殘留右聲道重算提示。"""
    if variant == "mixed-axis":
        document = _mixed_axis_doc(tmp_path, wall1_result)
    elif variant == "mixed-support":
        document = _mixed_support_doc(tmp_path, wall1_result)
    else:
        document, _, _ = _unverified_40_4000_doc(tmp_path, wall1_result)
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{RUN_ID}.json").write_text(json.dumps(document), encoding="utf-8")

    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        expect(page.locator("#summary tr").first).to_be_visible()
        data = cast(dict[str, object], page.request.get(f"{base}/api/results/{RUN_ID}").json())
        assert data["standing"] == "needs_physics"
        assert data["rerun_url"] == f"/api/results/{RUN_ID}/rerun"
        area = cast(dict[str, object], data["listening_area"])
        overall_label = str(cast(dict[str, object], data["labels"])["overall_level"])

        for role in ("right", "left", "right"):
            value_text, status_text, detail_text, metrics = _read_channel_ui(page, area, overall_label, role)
            if variant.startswith("mixed-") and role == "left":
                assert overall_label in metrics
                assert f"{value_text} dB" in detail_text
                assert "需要重算" not in status_text
                assert "需要重算" not in detail_text
            else:
                assert overall_label not in metrics
                assert "需要重算" in status_text
                assert "需要重算" in detail_text

        assert page.locator("#loading").is_hidden()
        assert page.locator("#rejection").is_hidden(), page.locator("#reject-reason").inner_text()
        _assert_text_is_formatted(page)
        _assert_quiet(watched)
