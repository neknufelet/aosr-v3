"""#1874：02 搜擺位細算名單的每一組都要跟其他組至少相隔 20 公分。"""
from itertools import combinations
from math import dist
from pathlib import Path

import pytest

from aosr.reporting.scheme import Scheme
from aosr.search.store import SearchStore
from tests.engine._search_furniture_cases import enqueue_hand_placements
from tests.engine._search_refine_cases import RefineCompute, SearchCompute, refine
from tests.engine._search_run_cases import make_store, run
from tests.engine._seat_locked_cases import LOCKED


def _movement_cm(first: Scheme, second: Scheme) -> float:
    return 100 * max(
        dist(first.speakers["left"].as_tuple(), second.speakers["left"].as_tuple()),
        dist(first.speakers["right"].as_tuple(), second.speakers["right"].as_tuple()),
        dist(first.receiver_set.primary.position_m, second.receiver_set.primary.position_m),
    )


def test_refinement_skips_candidates_close_to_any_earlier_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, registry = make_store(tmp_path, budget=5, batch=1,
                                 refine={"budget": 5, "convergence_run": 5})
    # 試算 1 靠近 0，試算 3 離 0 夠遠但靠近 2。排名與位置分開指定。
    enqueue_hand_placements(monkeypatch, placements=[(front, 1.5) for front in (1.0, 1.07, 1.4, 1.32, 1.65)])
    search = SearchCompute(store, values={number: float(number + 1) for number in range(5)})
    assert run(store, registry, search).state == "budget_exhausted"
    compute = RefineCompute(store, {})
    assert refine(store, registry, compute).refine.state == "stopped"
    picked = [job for job in compute.jobs if job.trial_number is not None]
    too_close = [(first.trial_number, second.trial_number, round(movement, 2))
                 for first, second in combinations(picked, 2)
                 if (movement := _movement_cm(first.scheme, second.scheme)) < 20]
    assert too_close == [], f"細算名單中相距少於 20 公分的組合（試算、試算、公分）：{too_close}"
    assert [job.trial_number for job in picked] == [0, 2, 4]


@pytest.mark.parametrize("locked, expected", [(False, [0, 1, 2]), (True, [0, 2])])
def test_refinement_ignores_primary_movement_only_when_seat_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked: bool, expected: list[int],
) -> None:
    store, registry = make_store(tmp_path, budget=3, batch=1, layout_changes=LOCKED if locked else None,
                                 refine={"budget": 5, "convergence_run": 5})
    enqueue_hand_placements(monkeypatch, placements=[(front, 1.5) for front in (1.0, 1.07, 1.4)])
    search = SearchCompute(store, values={0: 1.0, 1: 2.0, 2: 3.0})
    assert run(store, registry, search).state == "budget_exhausted"
    # 讓兩個喇叭差 7 公分、但主位差 30 公分，單獨驗鎖定旗標會不會略過主位。
    first, second = (SearchStore.scheme_path_for(store.candidate_path(n)) for n in (0, 1))
    previous = Scheme.model_validate_json(first.read_bytes())
    candidate = Scheme.model_validate_json(second.read_bytes())
    receivers = candidate.receiver_set.model_dump()
    primary = previous.receiver_set.primary.position_m
    for point in receivers["points"]:
        if point["receiver_id"] == candidate.receiver_set.primary.receiver_id:
            point["position_m"] = (primary[0] + 0.30, *primary[1:])
    changed = Scheme.model_validate(candidate.model_dump() | {"receiver_set": receivers})
    second.write_text(changed.model_dump_json(), encoding="utf-8")

    compute = RefineCompute(store, {})
    status = refine(store, registry, compute)
    assert status.refine.stop_reason == "candidates_exhausted"
    assert [job.trial_number for job in compute.jobs if job.trial_number is not None] == expected
