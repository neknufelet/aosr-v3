"""#1843 迴歸考卷：淘汰＋缺測的結果總結，以及部分頻帶不可測時的顫動回音（04 頁與 02 頁）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.placement_rows import _reflections
from aosr.gui.result_summary import NOTHING_OVER, build_summary
from aosr.gui.result_view import build_result_view
from aosr.physics.report_io import BandRow
from aosr.physics.third_octave_decay import ThirdOctaveDecayRow
from aosr.reporting.compare import compare_results
from aosr.reporting.evaluation import load_result, reevaluate
from aosr.reporting.result import PairResult, SchemeResult
from aosr.scoring.category_registry import EliminationReason, NotEvaluatedReason
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_gui_placement_rows import Record, _fix_render
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _band_row(band: BandRow, unavailable: bool) -> BandRow:
    if unavailable:
        return band.model_copy(update={"t20_s": None, "t20_unavailable_reason": "insufficient_decay_range"})
    return band.model_copy(update={"t20_s": 0.45, "t20_unavailable_reason": None})


def _decay_row(row: ThirdOctaveDecayRow, unavailable: bool) -> ThirdOctaveDecayRow:
    if unavailable:
        return row.model_copy(update={
            "t20_s": None, "t20_unavailable_reason": "衰減深度不足", "t20_unavailable_cause": "octave_band"})
    return row.model_copy(update={"t20_s": 10.0, "t20_unavailable_reason": None, "t20_unavailable_cause": None})


def _reevaluate_clean(
    base: SchemeResult, *, channel_mismatch_db: float = 0.0,
    unavailable_reverb_bands: tuple[float, ...] = (),
    unavailable_flutter_bands: tuple[int, ...] = (),
) -> SchemeResult:
    """從合法報表經真正 ``reevaluate()`` 產出乾淨基準，只留指定條件。"""
    targets = config_path("quality_targets.toml")
    updated_pairs: list[PairResult] = []
    for pair in base.pairs:
        assert pair.report.points is not None
        assert pair.third_octave_decay is not None
        energy = 10.0 ** (channel_mismatch_db / 10.0) if (pair.role == "right" and channel_mismatch_db) else 1.0
        points = tuple(point.model_copy(update={"total_energy": energy}) for point in pair.report.points)
        bands = tuple(_band_row(band, band.center_frequency_hz in unavailable_reverb_bands)
                      for band in pair.report.bands)
        rows = tuple(_decay_row(row, row.band.nominal_center_hz in unavailable_flutter_bands)
                     for row in pair.third_octave_decay.rows)
        report = pair.report.model_copy(update={"points": points, "bands": bands})
        decay = pair.third_octave_decay.model_copy(update={"rows": rows})
        updated_pairs.append(pair.model_copy(update={"report": report, "third_octave_decay": decay}))
    mutated = base.model_copy(update={"pairs": tuple(updated_pairs)})
    candidate = reevaluate(mutated, quality_targets_path=targets,
                           capabilities=load_capabilities(config_path("capabilities.toml")), directivity=DIRECTIVITY)
    return mutated.model_copy(update={"candidate": candidate})


def test_issue_1843_eliminated_and_missing_states_both_in_summary(result: SchemeResult) -> None:
    """#1843 第 4 條：淘汰（聲道差 8 dB）同時帶缺測（125 Hz 殘響不可用）時，總結第一句不能說沒超線。"""
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    changed = _reevaluate_clean(result, channel_mismatch_db=8.0, unavailable_reverb_bands=(125.0,))
    ranking = compare_results((changed,), quality_targets=registry, run_date=changed.run_date)
    assert ranking.not_evaluated == ()
    assert len(ranking.eliminated) == 1
    row = ranking.eliminated[0]
    assert EliminationReason.CHANNEL_MATCHING_LEVEL_WORST_BEYOND_LIMIT in row.reasons
    assert any(item.reason is NotEvaluatedReason.REVERBERATION_CRITICAL_BAND_UNAVAILABLE for item in row.missing)

    view = build_result_view(changed, quality_targets_path=targets)
    summary = build_summary(changed, view, registry)
    assert summary.issues_text != NOTHING_OVER
    assert not summary.issues_text.startswith(NOTHING_OVER)
    assert "還沒評估" in summary.issues_text
    assert "聲道音量差超線" in summary.issues_text


def test_issue_1843_eliminated_without_missing_does_not_say_nothing_over(result: SchemeResult) -> None:
    """#1843 第 4 條延伸：只踩聲道底線淘汰、沒有峰谷超線也沒有缺測時，總結第一句也要說超線，不說沒超線。"""
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    changed = _reevaluate_clean(result, channel_mismatch_db=8.0)
    ranking = compare_results((changed,), quality_targets=registry, run_date=changed.run_date)
    assert ranking.not_evaluated == () and len(ranking.eliminated) == 1 and ranking.eliminated[0].missing == ()

    view = build_result_view(changed, quality_targets_path=targets)
    summary = build_summary(changed, view, registry)
    assert summary.issues_text != NOTHING_OVER
    assert "聲道音量差超線" in summary.issues_text


def test_issue_1843_partial_unassessed_flutter_page04_marks_unassessed(result: SchemeResult) -> None:
    """#1843 第 5 條（04 頁）：顫動回音選定頻帶只有 1000 Hz 不可測、其餘無警報時，不可顯示「沒有」或 within。"""
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    changed = _reevaluate_clean(result, unavailable_flutter_bands=(1000,))
    view = build_result_view(changed, quality_targets_path=targets)
    assert view.ranking_status == "rankable"
    assert view.flutter_groups == ()

    summary = build_summary(changed, view, registry)
    flutter = summary.figures[-1]
    assert flutter.key == "flutter"
    assert flutter.value_text != "沒有"
    assert flutter.verdict != "within"
    assert flutter.value_text == "部分未判" and flutter.verdict == "none"
    assert "1" in flutter.detail_text and "量不到" in flutter.detail_text
    assert summary.issues_text != NOTHING_OVER


def test_issue_1843_partial_unassessed_flutter_page02_backend_and_frontend(result: SchemeResult) -> None:
    """#1843 第 5 條（02 頁）：部分頻帶不可測時，後端不報 fully evaluated，前端不顯示「無／量不到」且要標出未判帶數。"""
    targets = config_path("quality_targets.toml")
    purpose = load_quality_targets(targets).purpose(result.scheme.purpose)
    changed = _reevaluate_clean(result, unavailable_flutter_bands=(1000,))

    detail = _reflections({"candidate": changed.candidate, "scheme": changed.scheme}, purpose)
    assert detail["flutter"] == []
    assert detail["flutter_unassessed_bands"] == 1
    assert detail["flutter_evaluated"] is False
    assert detail.get("flutter_partial") is True

    rendered = str(cast(Record, _fix_render("reflectionChart", detail)["pr-refl-sum"])["textContent"])
    assert "顫動回音 無" not in rendered and "顫動回音 量不到" not in rendered
    assert "部分未判" in rendered and "1 帶量不到" in rendered

    legacy_partial = {"error": "", "paths": [], "flutter": [], "flutter_evaluated": True,
                      "flutter_unassessed_bands": 1, "window_ms": 20.0, "threshold_db": -10.0}
    legacy_text = str(cast(Record, _fix_render("reflectionChart", legacy_partial)["pr-refl-sum"])["textContent"])
    assert "顫動回音 無" not in legacy_text and "1 帶量不到" in legacy_text

    alert_and_partial = {"error": "", "paths": [], "flutter": ["前牆–後牆"], "flutter_evaluated": False,
                         "flutter_partial": True, "flutter_unassessed_bands": 1,
                         "window_ms": 20.0, "threshold_db": -10.0}
    alert_text = str(cast(Record, _fix_render("reflectionChart", alert_and_partial)["pr-refl-sum"])["textContent"])
    assert "前牆–後牆" in alert_text and "1 帶量不到" in alert_text


def test_issue_1843_partial_flutter_preserved_when_not_evaluated_after_roundtrip(
    result: SchemeResult, tmp_path: Path
) -> None:
    """#1843 補審：125 Hz 必要殘響缺測＋只有 1000 Hz T20 不可用，經存檔讀回後 04 頁仍保留未評估並標出顫動部分未判。"""
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    changed = _reevaluate_clean(result, unavailable_reverb_bands=(125.0,), unavailable_flutter_bands=(1000,))
    saved = tmp_path / "result.json"
    saved.write_text(changed.model_dump_json(), encoding="utf-8")
    loaded = load_result(
        saved,
        capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=DIRECTIVITY,
        quality_targets_path=targets,
        physics_identity=changed.physics_identity,
    ).result

    ranking = compare_results((loaded,), quality_targets=registry, run_date=loaded.run_date)
    assert len(ranking.not_evaluated) == 1 and not ranking.eliminated
    assert any(item.reason is NotEvaluatedReason.REVERBERATION_CRITICAL_BAND_UNAVAILABLE
               for item in ranking.not_evaluated[0].missing)

    detail = _reflections({"candidate": loaded.candidate, "scheme": loaded.scheme},
                          registry.purpose(loaded.scheme.purpose))
    assert detail["flutter"] == [] and detail["flutter_partial"] is True and detail["flutter_unassessed_bands"] == 1
    rendered = str(cast(Record, _fix_render("reflectionChart", detail)["pr-refl-sum"])["textContent"])
    assert "部分未判（還有 1 帶量不到）" in rendered

    view = build_result_view(loaded, quality_targets_path=targets)
    assert view.ranking_status == "not_evaluated"
    summary = build_summary(loaded, view, registry)
    assert "還沒評估" in summary.issues_text
    assert "部分未判" in summary.issues_text and "1 個頻帶量不到" in summary.issues_text
    flutter = summary.figures[-1]
    assert flutter.key == "flutter"
    assert flutter.value_text == "部分未判" and flutter.verdict == "none"
    assert "1" in flutter.detail_text and "量不到" in flutter.detail_text
