"""低頻類的比較身分要帶實際計分的量法（逐塊審主線第六步 Astra 高 6-01）。

同一條曲線用「每八度 24 點」與「每 1 Hz 細算」兩條軸各評一次，代價差上千倍；修前低頻類沒有比較支撐，
兩邊身分一樣，排名表與改善表會把量法不同當成變好或變差直接相減。
"""
from __future__ import annotations

import json
from math import exp

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.contract import CategoryEvaluation
from aosr.scoring.contract_base import InputProvenance
from aosr.scoring.low_frequency_input import low_frequency_input
from aosr.scoring.low_frequency_response import evaluate_low_frequency_response
from aosr.scoring.low_frequency_response_cost import cost_evaluation
from aosr.scoring.placement import point_placement
from aosr.scoring.ranking import category_identity
from aosr.scoring.receiver_set import primary_cross


def _costed(axis: LowFrequencyAxis, offset_m: float = 0.1) -> CategoryEvaluation:
    registry = load_quality_targets(config_path("quality_targets.toml"))
    name = registry.purposes[0].name
    receivers = primary_cross(primary_position_m=(1.0, 1.0, 1.0), offset_m=offset_m)
    frequencies = low_frequency_axis_frequencies(axis)[0]
    curve = tuple(10 ** (2 * exp(-(((value - 100.0) / 0.3) ** 2))) for value in frequencies)
    data = low_frequency_input(
        candidate_id="a", speaker_ids=["L", "R"], receiver_set=receivers, axis=axis,
        energies={(speaker, point.receiver_id): curve for speaker in ("L", "R") for point in receivers.points},
        frequency_hex=tuple(value.hex() for value in frequencies))
    evaluation = evaluate_low_frequency_response(
        data, registry=registry, purpose=name, scene_fingerprint="a" * 64,
        placement=point_placement("L", (0.0, 0.0, 0.0), "main", (1.0, 1.0, 1.0)),
        provenance=InputProvenance(report_id="r", engine_commit="a", speaker_id="L", receiver_id="main"))
    return cost_evaluation(evaluation, registry.stage_one(name), registry.fingerprint)


def test_two_sampling_axes_are_not_the_same_comparison_identity() -> None:
    search, verification = _costed(LowFrequencyAxis.SEARCH), _costed(LowFrequencyAxis.VERIFICATION)
    assert search.category_cost is not None and verification.category_cost is not None
    assert search.category_cost.value != verification.category_cost.value
    assert category_identity(search) != category_identity(verification)
    support = json.loads(category_identity(search).assessed_support)
    assert support["low_frequency_axis"] == LowFrequencyAxis.SEARCH.value
    # 同一條軸、同一組座位評兩次，身分一樣（不會因為多一個欄位就永遠分表）。
    assert category_identity(_costed(LowFrequencyAxis.SEARCH)) == category_identity(search)
