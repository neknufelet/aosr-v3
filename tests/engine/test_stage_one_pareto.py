"""#1966：第一階段三項低頻尺的帕累托分層、確定性排序、多目標取樣與帳本。

答案照定義另外硬算（兩兩互比、逐層剝），不拿受測那一支的中間值；分數全是編的。新符號在題目裡才取，改動前的主線逐題各自紅。
"""
from __future__ import annotations

import importlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from types import ModuleType

import pytest
from pydantic import ValidationError

from aosr.search import ledger
from aosr.search.run import SearchStatus
from aosr.search.sampler import (
    Excluded, Illegal, Outcome, Proposal, RankingZone, ReplayMismatch, SamplerAdapter, SamplerSettings, Scored, TimedOut,
)

Axes = tuple[float, float, float]
SPACE = {name: (0.0, 1.0) for name in ("a", "b", "c", "d")}
SETTINGS = SamplerSettings(seed=1966, n_startup_trials=4)


def _pareto() -> ModuleType:
    return importlib.import_module("aosr.search.stage_one_pareto")


def _beats(one: Axes, other: Axes) -> bool:
    """帕累托支配的定義：三項都不比較差、至少一項比較好（越小越好）。"""
    return one != other and all(a <= b for a, b in zip(one, other, strict=True))


def _peeled(points: Mapping[int, Axes]) -> dict[int, int]:
    """照定義一層一層剝：沒人支配的是第 1 層，拿掉之後再剝下一層。"""
    left, layers, depth = dict(points), {}, 0
    while left:
        depth += 1
        front = [n for n, mine in left.items() if not any(_beats(other, mine) for other in left.values())]
        layers.update(dict.fromkeys(front, depth))
        left = {n: value for n, value in left.items() if n not in front}
    return layers


def _cloud(seed: int, count: int, *, steps: int) -> dict[int, Axes]:
    """格點少就會大量同分、整組重複；編號不連續，排錯鍵才會露出來。"""
    rng = random.Random(seed)
    numbers = rng.sample(range(500), count)
    return {n: (rng.randrange(steps) / 4, rng.randrange(steps) / 4, rng.randrange(steps) / 4) for n in numbers}


@pytest.mark.parametrize("steps", [3, 6, 4000])
def test_layers_match_the_definition(steps: int) -> None:
    for seed in range(12):
        points = _cloud(seed, 40, steps=steps)
        layers = _pareto().pareto_layers(points)
        assert layers == _peeled(points)
        assert not any(_beats(points[a], points[b]) for a in points for b in points if layers[a] == layers[b])


@pytest.mark.parametrize("steps", [3, 6, 4000])
def test_order_goes_layer_by_layer_with_the_three_best_first(steps: int) -> None:
    for seed in range(12):
        points = _cloud(seed, 40, steps=steps)
        layers = _peeled(points)
        order = _pareto().pareto_order(points)
        assert sorted(order) == sorted(points)
        depths = [layers[n] for n in order]
        assert depths == sorted(depths)  # 被支配的絕不排到前一層前面
        for depth in set(depths):
            members = [n for n in order if layers[n] == depth]
            anchors = []
            for axis in range(3):
                turned = {n: (points[n][axis], *(v for i, v in enumerate(points[n]) if i != axis), n) for n in members}
                best = min(members, key=turned.__getitem__)
                if best not in anchors:
                    anchors.append(best)
            assert members[:len(anchors)] == anchors
        shuffled = list(points.items())
        random.Random(seed + 99).shuffle(shuffled)
        assert _pareto().pareto_order(dict(shuffled)) == order  # 誰先算完不影響


def test_rest_of_a_layer_prefers_the_loneliest_then_the_smaller_number() -> None:
    """一條直線上的一層（低頻越好、中頻越差，座位都一樣）：兩端是錨點，中間看左右鄰居離多遠。"""
    low = {30: 0.0, 4: 1.0, 9: 2.0, 2: 6.0, 7: 7.0, 50: 10.0}
    points: dict[int, Axes] = {n: (value, 10.0 - value, 1.0) for n, value in low.items()}
    # 左右鄰居相隔：4→2.0、9→5.0、2→5.0、7→4.0；9 與 2 平手，編號小的先。座位項全部同分，錨點是低頻最好的 30，不重複佔席。
    assert _pareto().pareto_order(points) == (30, 50, 2, 9, 7, 4)


def test_identical_scores_share_a_layer_and_follow_the_number() -> None:
    points: dict[int, Axes] = {8: (1.0, 1.0, 1.0), 3: (1.0, 1.0, 1.0), 5: (2.0, 2.0, 2.0)}
    assert _pareto().pareto_layers(points) == {8: 1, 3: 1, 5: 2}
    assert _pareto().pareto_order(points) == (3, 8, 5)


@pytest.mark.parametrize("bad", [(1.0, 2.0), (1.0, 2.0, math.nan), (1.0, math.inf, 2.0)])
def test_layers_refuse_anything_but_three_finite_numbers(bad: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="三項"):
        _pareto().pareto_layers({0: bad})


def test_empty_pool_has_no_layers() -> None:
    assert _pareto().pareto_layers({}) == {} and _pareto().pareto_order({}) == ()


def test_streak_only_resets_when_something_new_reaches_the_front() -> None:
    """照編號走：被支配、或跟前緣某一個三項全同，都不算新進前緣；不可估與超時照算一次沒有進展；不合法不算。"""
    rows: list[tuple[Outcome, int, tuple[int, ...]]] = [
        (Scored((2.0, 2.0, 2.0)), 0, (0,)), (Scored((3.0, 2.0, 2.0)), 1, (0,)), (Scored((2.0, 2.0, 2.0)), 2, (0, 2)),
        (Illegal("wall_gap", 0.1), 2, (0, 2)), (Excluded(RankingZone.UNASSESSED), 3, (0, 2)), (TimedOut(), 4, (0, 2)),
        (Scored((1.0, 5.0, 5.0)), 0, (0, 2, 6)), (Scored((1.5, 1.5, 1.5)), 0, (6, 7))]
    book: list[ledger.LedgerRow] = []
    for number, (outcome, streak, front) in enumerate(rows):
        file = f"candidates/trial-{number:06d}.json" if isinstance(outcome, (Scored, Excluded)) else None
        book.append(ledger.row_from_outcome(batch_index=0, proposal=_proposal(number), params_m=dict.fromkeys(UNIT, 1.0),
                                            outcome=outcome, seconds=0.0, result_file=file))
        status = _pareto().pareto_progress(SearchStatus(), tuple(reversed(book)))
        assert (status.streak, tuple(sorted(status.pareto_front))) == (streak, front)
        assert status.best_score is None  # 沒有單一總分
        assert status.best_trial in front


# ---- 取樣器 ----

def _outcome(proposal: Proposal) -> Outcome:
    """合成答案：大多有三項分數，其餘輪流不合法、不可估、超時。"""
    number, p = proposal.trial_number, proposal.params
    if number % 7 == 3:
        return Illegal("wall_gap", 0.1 + p["a"])
    if number % 7 == 5:
        return Excluded(RankingZone.UNASSESSED) if number % 2 else TimedOut()
    return Scored((abs(p["a"] - 0.3) + p["b"], abs(p["c"] - 0.6) + 1.0 - p["b"], p["d"] ** 2))


def _asked(adapter: SamplerAdapter, batches: int) -> list[tuple[tuple[Proposal, ...], dict[int, Outcome]]]:
    history = []
    for _ in range(batches):
        proposals = adapter.ask_batch(4)
        outcomes = {item.trial_number: _outcome(item) for item in proposals}
        adapter.tell_batch(outcomes)
        history.append((proposals, outcomes))
    return history


def _hex(proposals: Sequence[Proposal]) -> list[dict[str, str]]:
    return [{key: value.hex() for key, value in item.params.items()} for item in proposals]


def test_three_objectives_replay_bit_by_bit() -> None:
    first = SamplerAdapter(SPACE, SETTINGS, n_objectives=3)
    first.enqueue(dict.fromkeys(SPACE, 0.5))
    history = _asked(first, 9)
    again = SamplerAdapter(SPACE, SETTINGS, n_objectives=3)
    again.enqueue(dict.fromkeys(SPACE, 0.5))
    again.replay(history)
    assert _hex(first.ask_batch(4)) == _hex(again.ask_batch(4))
    done = [item for item in again.trial_snapshots if item.state.name == "COMPLETE"]
    assert done and all(len(item.values) == 3 for item in done)
    # 前面某一題的某一項分數改一點點，後面要到的題就對不上：三項真的都進了取樣器。
    for axis in range(3):
        changed = [(proposals, dict(outcomes)) for proposals, outcomes in history]
        for _, outcomes in changed:
            for number, outcome in outcomes.items():
                if isinstance(outcome, Scored) and isinstance(outcome.value, tuple):
                    values = list(outcome.value)
                    values[axis] = 5.0 - values[axis]
                    outcomes[number] = Scored(tuple(values))
        other = SamplerAdapter(SPACE, SETTINGS, n_objectives=3)
        other.enqueue(dict.fromkeys(SPACE, 0.5))
        with pytest.raises(ReplayMismatch):
            other.replay(changed)


@pytest.mark.parametrize("objectives,value", [(1, (1.0, 2.0, 3.0)), (3, 1.0), (3, (1.0, 2.0))])
def test_wrong_number_of_scores_is_refused_before_anything_is_told(objectives: int, value: float | tuple[float, ...]) -> None:
    adapter = SamplerAdapter(SPACE, SETTINGS, n_objectives=objectives)
    proposals = adapter.ask_batch(2)
    good = Scored(1.0) if objectives == 1 else Scored((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="objective"):
        adapter.tell_batch({proposals[0].trial_number: good, proposals[1].trial_number: Scored(value)})
    assert adapter.trials_told == 0


def test_multi_score_refuses_bad_numbers_and_single_reading() -> None:
    for bad in ((1.0, math.nan, 2.0), (1.0, math.inf, 2.0), ()):
        with pytest.raises(ValueError):
            Scored(bad)
    with pytest.raises(TypeError):
        Scored((1.0, 2.0, 3.0)).single  # 三項沒有單一分數可讀：不准安靜拿第一項或整組去比大小
    assert Scored(2.5).single == 2.5


def test_single_objective_is_the_default_and_still_the_same_draws() -> None:
    """第二階段那一種：不寫幾項就是一項；抽到的每一題與改動前的主線逐位相同（答案在 b76058526 上抽好）。"""
    adapter = SamplerAdapter(SPACE, SETTINGS)
    asked: list[Proposal] = []
    for _ in range(6):
        proposals = adapter.ask_batch(4)
        asked.extend(proposals)
        adapter.tell_batch({item.trial_number: Illegal("wall_gap", 0.1) if item.trial_number % 5 == 4
                            else Scored(sum(item.params.values())) for item in proposals})
    assert [item.params["a"].hex() for item in asked[-4:]] == SINGLE_OBJECTIVE_DRAWS


SINGLE_OBJECTIVE_DRAWS = ["0x1.a931bb834f108p-2", "0x1.509bf4db5b412p-2", "0x1.0a8970fb857e4p-1", "0x1.6b46e1ed7adcep-2"]


# ---- 帳本 ----

UNIT = ("front_distance", "spacing", "listening_distance")


def _proposal(number: int) -> Proposal:
    return Proposal(number, dict.fromkeys(UNIT, 0.5))


def _row(outcome: Outcome, file: str | None = f"candidates/trial-{2:06d}.json") -> ledger.LedgerRow:
    return ledger.row_from_outcome(batch_index=0, proposal=_proposal(2), params_m=dict.fromkeys(UNIT, 1.0),
                                   outcome=outcome, seconds=0.5, result_file=file)


def test_ledger_row_keeps_three_scores_and_no_total() -> None:
    axes = (0.1 + 0.2, 1.0 / 3.0, 7.25)
    row = _row(Scored(axes))
    document = json.loads(row.model_dump_json())
    assert document["scores"] == list(axes) and document["score"] is None
    back = ledger.LedgerRow.model_validate_json(row.model_dump_json())
    assert back == row and ledger.row_outcome(back) == Scored(axes)


def test_single_score_row_is_written_exactly_as_before() -> None:
    row = _row(Scored(1.25))
    assert "scores" not in json.loads(row.model_dump_json())
    assert ledger.row_outcome(ledger.LedgerRow.model_validate_json(row.model_dump_json())) == Scored(1.25)


@pytest.mark.parametrize("change", [{"score": 1.0}, {"scores": None}, {"scores": [1.0]}, {"scores": [1.0, None, 2.0]},
                                    {"outcome": "excluded", "reason": "unassessed"}, {"outcome": "timed_out", "result_file": None}])
def test_row_with_mixed_or_missing_scores_is_refused(change: dict[str, object]) -> None:
    document = json.loads(_row(Scored((1.0, 2.0, 3.0))).model_dump_json())
    with pytest.raises(ValidationError):
        ledger.LedgerRow.model_validate(document | change)


def test_second_stage_status_file_has_no_new_field() -> None:
    assert "pareto_front" not in json.loads(SearchStatus().model_dump_json())
