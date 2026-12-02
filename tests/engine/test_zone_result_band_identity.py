"""改善表逐類要先核評分身分（Astra 補審第十二批 #1096 第 5 條）。

修前逐類直接相減：原牆缺 4 kHz、設計缺 1 kHz，兩邊各自算得出殘響代價，但計入的頻帶不同；共同頻帶都 1.0 s、
原牆 1 kHz 是 2.4 s，表上報「改善 …（少 100.0%）」，其實設計那一邊只是沒算 1 kHz。總分那一格早就核同表，逐類沒核。
"""
from __future__ import annotations

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.zone_result import improvement
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import CategoryEvaluation, ReverberationPayload
from tests.engine.test_reverberation_cost import _bands, _changes
from tests.engine.test_scheme_pipeline import shared_control_result

REGISTRY = load_quality_targets(config_path("quality_targets.toml"))


@pytest.fixture(scope="module")
def control_pair(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    return (shared_control_result(tmp_path_factory, worker_id, "wall-1"),
            shared_control_result(tmp_path_factory, worker_id, "wall-2"))


def _with_reverberation(result: SchemeResult, values: dict[float, float | None]) -> SchemeResult:
    """把這一份的殘響換成考卷自己寫的 T20（沒列的帶 1.0 s、列成 None 的帶不可估），其他類原樣。"""
    evaluations = []
    for item in result.candidate.evaluations:
        if item.category.value == "reverberation":
            assert isinstance(item.payload, ReverberationPayload)
            centers = tuple(band.center_frequency_hz for band in item.payload.bands)
            t20 = tuple(values.get(center, 1.0) for center in centers)
            document = item.model_dump(mode="json")
            document.update(state="measured", category_cost=None, payload={
                "category": "reverberation", "bands": _bands(centers, t20, 1.1),
                "adjacent_band_changes": _changes(centers, t20), "logarithm_base": 2.0})
            item = CategoryEvaluation.model_validate(document)
        evaluations.append(item)
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})


def test_a_category_scored_on_different_bands_is_shown_side_by_side_not_subtracted(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """抓逐類不核評分身分：計入頻帶不同還照減，報殘響改善（少 100%）。"""
    first, second = control_pair
    design = _with_reverberation(first, {1000.0: None})
    baseline = _with_reverberation(second, {1000.0: 2.4, 4000.0: None})
    row = next(item for item in improvement(design, baseline, REGISTRY).rows if item.category == "殘響")
    assert (row.change, row.verdict) == ("評分條件不同（例如計入的頻帶），不能直接比", "incomparable")
    assert "—" not in (row.baseline, row.design)


def test_the_same_bands_still_subtract(control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """同一組頻帶照舊相減：原牆 1 kHz 2.4 s、設計全 1.0 s，殘響是改善。"""
    first, second = control_pair
    design = _with_reverberation(first, {})
    baseline = _with_reverberation(second, {1000.0: 2.4})
    row = next(item for item in improvement(design, baseline, REGISTRY).rows if item.category == "殘響")
    assert row.verdict == "better" and row.change.startswith("改善")
