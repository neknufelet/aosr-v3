"""#2208 §5：第四、五道交接的固定樣本重播——評分交給找法、找法交給保存。

第四道用手寫的折線目標：不開顯卡、不求解、不讀帳本，只看投影與回溯走出來的每一步。第五道用固定的時鐘跑一整場，
在每一次求值之前各停一次再接，兩本帳與結果檔都要跟一口氣跑完的逐位元相同，事件不重記。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import numpy as np
import pytest

from aosr import runtime
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._replay_samples import Record, rejects, sample


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module", autouse=True)
def shared_plan() -> Iterator[None]:
    from tests.engine._direct_search_case import one_plan

    with one_plan():
        yield


# ---- 3.1 → 3.2：值、分項、梯度、折點 ----

def _descend(case: str, *, should_stop: Callable[[], bool] | None = None, **changes: object) -> tuple[object, object]:
    from aosr.config.material_gradient import DescentSettings
    from aosr.gradient.descent import DepthLimit, projected_descent
    from tests.engine._hand_objective import HandObjective

    given = cast(Record, sample("kink_steps")["input"])
    item = cast(Record, given[case])
    settings = DescentSettings.model_validate(cast(Record, given["settings"]) | {name: item[name] for name in ("initial_step",) if name in item})
    curves = {int(index): curve for index, curve in cast("dict[str, list[list[float]]]", item["curves"]).items()}
    objective = HandObjective(curves, **changes)  # type: ignore[arg-type]  # expires=2027-12-31 reason=反例的幾種改法從樣本檔來，由建構式自己收，這裡刻意不逐格轉型
    low, high = (np.asarray(side) for side in cast(list[list[float]], item["bounds"]))
    limits = [DepthLimit(int(first), int(second), top) for first, second, top in cast(list[list[float]], item["limits"])]
    found = projected_descent(objective, np.asarray(cast(list[float], item["start"])), (low, high), settings, limits=limits, should_stop=should_stop)
    return found, objective


def _norm(written: object, side: str) -> float:
    left, right = cast(list[float], cast(Record, sample("kink_steps")["expected"])["slopes_at_kink"])
    return {"sqrt2": math.sqrt(2.0), "slope": abs(right if side == "right" else left)}[written] if isinstance(written, str) else cast(float, written)


@pytest.mark.parametrize(("case", "side"), (("kink", "right"), ("kink", "left"), ("depth", "right")))
def test_kink_and_depth_edge_give_the_hand_traced_steps(case: str, side: str) -> None:
    """每一步的位置、值、投影梯度、步長，與停止原因、求值次數都是手算；折點上不管拿哪一側的斜率，都停在同一個候選。"""
    from aosr.gradient.descent import DescentResult
    from tests.engine._hand_objective import HandObjective

    wanted = cast(Record, cast(Record, sample("kink_steps")["expected"])[case])
    result, objective = _descend(case, kink=side)
    found, asked = cast(DescentResult, result), cast(HandObjective, objective).asked
    steps = [[list(step.theta), step.value, step.gradient_norm, step.step_size] for step in found.steps]
    hand = [[theta, value, pytest.approx(math.sqrt(2.0) if norm == "sqrt2" else _norm(norm, side)), size]
            for theta, value, norm, size in cast(list[list[object]], wanted["steps"])]
    assert steps == hand and (found.stop_reason, found.evaluations, len(asked)) == (wanted["stop"], wanted["evaluations"], wanted["evaluations"])
    if case == "kink":
        assert [place for place, in asked[-5:]] == cast(Record, wanted["tried"])[side]
    assert all(step.solve is not None and step.solve.max_residual == 1e-13 for step in found.steps)  # 診斷跟著每一步走


def test_kink_sample_reports_both_slopes() -> None:
    """樣本自己的左右斜率：折點上兩側不同，離開折點兩側相同。"""
    from tests.engine._hand_objective import slopes_at

    document = sample("kink_steps")
    curve = cast("dict[str, list[list[float]]]", cast(Record, cast(Record, document["input"])["kink"])["curves"])["0"]
    assert list(slopes_at(curve, 4.0)) == cast(Record, document["expected"])["slopes_at_kink"]
    assert slopes_at(curve, 3.0) == (-1.0, -1.0) and slopes_at(curve, 5.0) == (0.5, 0.5)


@pytest.mark.parametrize(("name", "item"), rejects("kink_steps"), ids=[name for name, _ in rejects("kink_steps")])
def test_kink_counterexamples_never_yield_a_false_step(name: str, item: Record) -> None:
    """錯號不會走出一步、算不出來的點不當成候選、起點算不出來不給任何一步、叫停就停。"""
    from aosr.gradient.descent import DescentResult, SearchStopped

    if after := item.get("stopped_after"):
        asked: list[int] = []

        def should_stop() -> bool:
            asked.append(1)
            return len(asked) > cast(int, after)
        with pytest.raises(SearchStopped):
            _descend("kink", should_stop=should_stop)
        assert len(asked) == cast(int, after) + 1
        return
    changes = {key: tuple(value) if isinstance(value, list) else value for key, value in item.items() if key in ("flipped", "blank")}
    found = cast(DescentResult, _descend("kink", **changes)[0])  # type: ignore[arg-type]  # expires=2027-12-31 reason=反例的幾種改法從樣本檔來，鍵只有 flipped、blank 兩種，上一行已篩過
    assert (found.stop_reason, len(found.steps)) == (item["stop"], item["kept"])
    assert found.unestimable_trials == item.get("unestimable", 0)
    assert all(step.value < 9.0 for step in found.steps[1:])


CHILD = """
import sys
import aosr.gradient.descent
loaded = [name for name in sys.modules if name.startswith(("aosr.physics.direct", "aosr.physics.fem", "aosr.physics.gpu", "cupy", "pydiso"))
          or name.endswith(("_ledger", "search_steps", "folder_files", "result_documents"))]
print(sorted(loaded))
"""


def test_kink_side_opens_no_card_and_reads_no_book() -> None:
    """找法那一側單獨載入，不帶任何求解器、顯卡或帳本。"""
    done = subprocess.run([sys.executable, "-B", "-c", CHILD], capture_output=True, text=True, timeout=120,
                          env=forward_cpu_pins(runtime.child_process_env(threads=1)))
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr


# ---- 3.2 → 3.3：決策事件與兩本帳 ----

BOOKS = ("ledger.jsonl", "templates.jsonl", "result.json")


@pytest.fixture
def ticking(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """搜尋那幾支看的時鐘換成「每看一次走半秒」；回一支把它歸零的。"""
    from aosr.gradient import descent, material_gradient_loop, search_steps, template_rounds

    tick = cast(float, cast(Record, sample("search_events")["input"])["tick_s"])
    now = [0.0]

    def look() -> float:
        now[0] += tick
        return now[0]
    for module in (descent, material_gradient_loop, search_steps, template_rounds):
        monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=look))
    return lambda: now.__setitem__(0, 0.0)


def _problem(folder: Path, **changes: object) -> tuple[object, object]:
    from aosr.gradient.descent import SolveNote
    from tests.engine._direct_search_case import SIGMA, hand_problem, written_project
    from tests.engine._hand_objective import HandObjective

    given = cast(Record, sample("search_events")["input"])
    notes = {float(place): SolveNote(worst, int(steps)) for place, (worst, steps) in cast("dict[str, tuple[float, float]]", given["notes"]).items()}
    objective = HandObjective({SIGMA: cast(list[list[float]], given["curve"])}, notes=notes)
    return hand_problem(written_project(folder, **changes), objective), objective


def _whole(folder: Path) -> dict[str, bytes]:
    return {name: (folder / name).read_bytes() for name in BOOKS if (folder / name).is_file()}


ASKED = "問停"


def _run(folder: Path, *, stop_at: int | None = None, resume: bool = False) -> list[object]:
    """跑一場（或接一場），照先後回每一次問「要不要停」（``ASKED``）與每一次求值的位置；``stop_at`` 是第幾次問就說要停。"""
    from aosr.gradient import search_steps
    from aosr.gradient.descent import SearchStopped
    from tests.engine._hand_objective import HandObjective

    problem, objective = _problem(folder)
    log: list[object] = []
    evaluate = cast(HandObjective, objective).aosr_compiled_evaluator

    def evaluated(theta: jax.Array) -> object:
        log.append(float(theta[2]))
        return evaluate(theta)
    vars(objective)["aosr_compiled_evaluator"] = evaluated

    def should_stop() -> bool:
        log.append(ASKED)
        return log.count(ASKED) == stop_at
    call = search_steps.continue_search if resume else search_steps.start_search
    try:
        call(folder, cast(search_steps.GradientProblem, problem), should_stop=should_stop)
    except SearchStopped:
        assert stop_at is not None
    return log


def _decided(folder: Path, book: str) -> Record:
    """磁碟上那本帳最後一列的決定。"""
    return cast(Record, json.loads((folder / book).read_bytes().splitlines()[-1])["decision"])


def _events(content: bytes) -> list[list[object]]:
    rows = [json.loads(line) for line in content.splitlines()[1:]]
    return [[row["phase"], float.fromhex(row["theta_hex"][2]), row["value"], row["stop_reason"], row["seconds"]] for row in rows]


def test_events_of_one_run_are_the_hand_written_ones(tmp_path: Path, ticking: Callable[[], None]) -> None:
    from aosr.gradient.result_documents import read_result

    wanted = cast(Record, sample("search_events")["expected"])
    folder = tmp_path / "run"
    _run(folder)
    books = _whole(folder)
    assert _events(books["ledger.jsonl"]) == wanted["ledger"] and _events(books["templates.jsonl"]) == wanted["templates"]
    result = read_result(folder)
    assert {name: getattr(result, name) for name in cast(Record, wanted["result"])} == wanted["result"]
    written = cast(Record, json.loads((folder / "result.json").read_bytes()))
    counts = written["evaluations"], written["template_evaluations"]
    assert counts == (_decided(folder, "ledger.jsonl")["total_evaluations"], _decided(folder, "templates.jsonl")["total_evaluations"])
    assert counts == tuple(cast(list[int], wanted["counted"]))


def test_events_survive_a_stop_before_every_single_evaluation(tmp_path: Path, ticking: Callable[[], None]) -> None:
    """每一次求值（下降、取規格、重調、一輪一輪的迴圈，照手寫的帳本一列一次）之前都剛好問一次停。在每一次各停一回再接：
    停的那一刻不再多算，兩本帳、結果檔逐位元相同，沒有重記也沒有漏記的事件。"""
    wanted = cast(Record, sample("search_events")["expected"])
    places = [row[1] for row in cast(list[list[object]], wanted["ledger"])]
    whole = tmp_path / "whole"
    log, count = _run(whole), cast(int, wanted["evaluations"])
    kept = _whole(whole)
    assert log == [item for place in places for item in (ASKED, place)] and len(places) == count and set(kept) == set(BOOKS)
    for stop_at in range(1, count + 1):
        ticking()
        folder = tmp_path / f"stop-{stop_at}" / "whole"
        assert _run(folder, stop_at=stop_at) == log[: 2 * stop_at - 1]
        assert "result.json" not in _whole(folder)
        _run(folder, resume=True)
        found = _whole(folder)
        for name in ("ledger.jsonl", "templates.jsonl"):
            assert found[name] == kept[name], (stop_at, name)
        named = {"gradient_id": json.loads(kept["result.json"])["gradient_id"]}  # 搜尋代號帶方案檔的位置，兩個資料夾本來就不同
        assert json.loads(found["result.json"]) | named == json.loads(kept["result.json"])
        _run(folder, resume=True)
        assert _whole(folder) == found  # 做完了再接一次：一列都不多


def test_events_after_a_torn_last_line_are_written_once(tmp_path: Path, ticking: Callable[[], None]) -> None:
    """斷電留下半列：接續丟掉那半列、重做那一段，事件跟一口氣跑完的相同。"""
    whole, torn = tmp_path / "whole", tmp_path / "torn"
    _run(whole)
    _run(torn)
    path = torn / "ledger.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    for name in ("templates.jsonl", "result.json"):
        (torn / name).unlink()
    path.write_bytes(b"".join(lines[:4]) + lines[4][:40])
    _run(torn, resume=True)
    assert _events(path.read_bytes()) == _events((whole / "ledger.jsonl").read_bytes())
    assert _events((torn / "templates.jsonl").read_bytes()) == _events((whole / "templates.jsonl").read_bytes())


@pytest.mark.parametrize(("name", "item"), rejects("search_events"), ids=[name for name, _ in rejects("search_events")])
def test_events_of_another_run_are_refused(tmp_path: Path, ticking: Callable[[], None], name: str, item: Record) -> None:
    """換了輸入版本或固定模型、從頭開已經有帳的、帳本中間少一列：都不接、帳本一個位元不動。"""
    from aosr.gradient import search_steps

    folder = tmp_path / "run"
    _run(folder)
    (folder / "result.json").unlink()
    if (row := item.get("drop_row")) is not None:
        lines = (folder / "ledger.jsonl").read_bytes().splitlines(keepends=True)
        (folder / "ledger.jsonl").write_bytes(b"".join(lines[: cast(int, row) + 1] + lines[cast(int, row) + 2:]))
    before = _whole(folder)
    problem = cast(search_steps.GradientProblem, _problem(folder, **cast(Record, item.get("changes", {})))[0])
    call = search_steps.start_search if item.get("restart") else search_steps.continue_search
    with pytest.raises((ValueError, OSError), match=str(item["says"])):
        call(folder, problem, should_stop=None)
    assert _whole(folder) == before
