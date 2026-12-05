"""換一面前牆搜尋時，主表不用面向舊牆的原方案釘（逐塊審主線第六步 Astra 高 6b-01）。

周圍座位跟著面向轉，聆聽區的比較身分（座位相對佈局）也跟著變：修前原方案面向 x0、先釘了主表，
面向 y0 的候選彼此可比卻都過不了原方案那一關，整場一個可排名的都沒有。決策紙：長短邊各自搜尋、各自排名。
"""
from __future__ import annotations

from pathlib import Path

from aosr.search.refine import RefineLedger
from tests.engine._search_refine_cases import RefineCompute, SearchCompute, refine
from tests.engine._search_run_cases import FakeCompute, make_store, rows, run


def test_a_search_on_another_front_wall_still_ranks_its_own_candidates(tmp_path: Path) -> None:
    store, registry = make_store(tmp_path, budget=8, layout_changes={"front_wall": "y0"})
    status = run(store, registry, FakeCompute(store, layout_identity=True))
    outcomes = [row.outcome for row in rows(store)]
    assert "scored" in outcomes, (outcomes, status.message)
    # 原方案照樣算、記結果，只是不釘主表；主表由第一個可排名的候選釘。
    assert status.baseline_outcome == "scored" and status.comparison_trial is not None


def test_the_same_front_wall_still_pins_the_baseline(tmp_path: Path) -> None:
    store, registry = make_store(tmp_path, budget=8)
    status = run(store, registry, FakeCompute(store, layout_identity=True))
    assert "scored" in [row.outcome for row in rows(store)]
    assert status.comparison_trial is None


def test_refine_after_a_turned_search_is_not_pinned_by_the_baseline(tmp_path: Path) -> None:
    # 細算也一樣：原方案面向舊牆、只記「不可比」，主表由第一個細算的候選釘，最好的候選照樣排得出來。
    store, registry = make_store(tmp_path, budget=12, refine={"budget": 50, "convergence_run": 50},
                                 layout_changes={"front_wall": "y0"})
    assert run(store, registry, SearchCompute(store, layout_identity=True)).state == "budget_exhausted"
    status = refine(store, registry, RefineCompute(store, {None: 4.0}, layout_identity=True))
    _, ledger = RefineLedger.read(store.refine_ledger_path)
    outcomes = {row.trial_number: row.outcome for row in ledger}
    assert outcomes[None] == "not_comparable", (outcomes, status.message)
    best = status.refine.best
    assert isinstance(best, int) and outcomes[best] == "scored", (status.refine, outcomes)
