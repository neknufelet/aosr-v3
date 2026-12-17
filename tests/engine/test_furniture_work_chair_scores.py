"""工作方案帶舊座椅時，重錄已核准的評分答案。"""
from __future__ import annotations

from datetime import date

from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.compare import compare_results
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.scheme import Scheme, expected_pairs
from aosr.scoring.ranking_models import CandidateStatus
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._gui_furniture_drawings import working_document


def test_work_scheme_with_saved_chair_uses_accepted_new_scores() -> None:
    scheme = Scheme.model_validate(working_document())
    fem = {(speaker, receiver): (1.0,) * len(FEM_LANE_FREQUENCIES_HZ)
           for speaker, receiver, _ in expected_pairs(scheme)}
    run_date = date(2026, 12, 11)
    targets = config_path("quality_targets.toml")
    result = run_scheme(
        scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY,
        quality_targets_path=targets, engine_commit="control",
        program_fingerprint="calc-v1:" + "0" * 64,
        physics_identity="phys-v1:" + "0" * 64, run_date=run_date,
        fem_energies=fem,
    )
    ranking = compare_results((result,), quality_targets=load_quality_targets(targets),
                              run_date=run_date)
    (row,) = ranking.rankable
    costs = {line.evaluation.category.value: format(line.category_cost, ".5f")
             for line in row.categories}

    assert row.status is CandidateStatus.RANKABLE
    assert costs["reverberation"] == "0.22538"
    assert costs["timbre_balance"] == "0.80877"
    # #1984（早期反射時間權重、家用側牆 −6 dB，Florian 2026-12-16）：只換回舊登記簿數字同跑仍是 1.13087；新值只有反射那一類
    # 從 0.09672 變 0.09534（直接從路徑表逐條手算相同），總代價跟著少 0.00138。
    assert costs["reflections_and_echo"] == "0.09534"
    assert format(row.total_cost, ".5f") == "1.12949"
