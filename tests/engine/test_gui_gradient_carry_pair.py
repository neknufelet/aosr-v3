"""最佳化材料做完自動接著做，兩張卡各一份的那幾題（#2114；#2127 從 ``test_gui_gradient_carry.py`` 原樣搬來，單檔秒數各自在警戒線內）。

假的開服務層、接續那一支怎麼演、房間都跟那一支共用。開跑前「畫面會列哪幾份」每一題的佈置都一樣，所以同一個行程只真的問一次
（:func:`_listed`）；每一次開跑照樣拿它跟當下分到的核對，對不上就不開。
"""
from __future__ import annotations

import functools
import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui import gradient_exec
from aosr.gui.app import STATIC
from aosr.gui.gradient_cards import ActionRefused
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_start import SeenRun
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_gui_gradient_carry import Chain, _adopted, _carry, _manager, _recalculated, _searched, chain as chain
from tests.engine.test_gui_gradient_jobs import NAME, Record, _data
from tests.engine.test_gui_gradient_two_starts import _known_surrogate, _listed_now


@functools.cache
def _listed() -> tuple[SeenRun, ...]:
    """兩張空卡、這間房，畫面會列的那兩份：照 :func:`_two` 的佈置真的問一次預覽（只有卡號與起點，不含資料夾，可以共用）。"""
    with tempfile.TemporaryDirectory() as folder:
        data_dir = _data(Path(folder))
        _known_surrogate(data_dir)
        return _listed_now(_manager(data_dir, Chain(), 2))


# ---- 兩張卡各一份 ----

def _two(tmp_path: Path, chain: Chain) -> tuple[Path, GradientJobs, list[str]]:
    """一次開兩份，照卡的順序。"""
    data_dir = _data(tmp_path)
    _known_surrogate(data_dir)
    jobs = _manager(data_dir, chain, 2)
    jobs.start(NAME, GradientRequest(), auto=True, seen=_listed(), carry_on=True)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    return data_dir, jobs, [unit.split("-")[2] for unit, *_ in sorted(chain.launched, key=lambda item: item[0][-1])]


@pytest.mark.parametrize("last", [0, 1])
@pytest.mark.parametrize(("ended", "goes_on"), [
    ((3.0, 2.0), 1), ((2.0, 3.0), 0), ((None, 2.0), 1), ((3.0, None), 0), (("failed", 2.0), 1), ((2.0, "failed"), 0), ((2.0, 2.0), None),
])
def test_two_runs_only_the_better_one_goes_on(tmp_path: Path, chain: Chain, ended: tuple[object, object], goes_on: int | None,
                                               last: int) -> None:
    """兩份都結束才接，只接較好的那一份；一份沒算成、或讀不到分數，就接算成的那一份；一樣時接一份就好。誰先做完都一樣。"""
    data_dir, jobs, ids = _two(tmp_path, chain)
    for which in (1 - last, last):
        value = ended[which]
        if value == "failed":
            chain.ends(ids[which], 1)
        else:
            _searched(data_dir, ids[which], cast(float | None, value))
            chain.ends(ids[which])
        if which != last:
            assert len(chain.launched) == 2  # 另一份還在跑：先等
            if value != "failed":
                first = jobs.get(ids[which])
                assert _carry(first)[0] == "waiting" and cast(Record, first["carry"])["follow"] == ids[last]
    assert len(chain.launched) == 3
    chosen = chain.launched[2][0].split("-")[2]
    assert chosen in ids and (goes_on is None or chosen == ids[goes_on]) and chain.launched[2][0] == f"aosr-gradient-{chosen}-1"
    other = next(one for one in ids if one != chosen)
    _recalculated(data_dir, chosen)
    chain.ends(chosen)
    assert _adopted(data_dir, chosen) is not None and _adopted(data_dir, other) is None and len(chain.launched) == 3
    view = jobs.get(other)
    if view["state"] == "searched":  # 另一份留著，人要收尾還是可以
        assert _carry(view)[0] == "passed" and cast(Record, view["carry"])["follow"] == chosen
        jobs.endpoint(other)
        _recalculated(data_dir, other)
        chain.ends(other)
        assert _adopted(data_dir, other) is not None


def test_stopping_the_last_of_two_does_not_open_anything(tmp_path: Path, chain: Chain) -> None:
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one in (first, second):
        _searched(data_dir, one)
    chain.ends(first)
    jobs.stop(second)
    chain.ends(second, EXIT_STOPPED)
    assert len(chain.launched) == 2
    state, text = _carry(jobs.get(first))
    assert state == "held" and "另一份被停掉" in str(text)


def test_stopping_the_first_of_two_lets_the_other_go_on(tmp_path: Path, chain: Chain) -> None:
    """只停掉一張卡：另一張自己好好做完就照樣接下去，兩步之間畫面也寫正在接，不寫停掉了。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one in (first, second):
        _searched(data_dir, one)
    jobs.stop(first)
    chain.ends(first, EXIT_STOPPED)
    seen: list[object] = []
    chain.ends(second, between=lambda: seen.append(_carry(jobs.get(second))))
    assert seen == [("going", None)] and [unit for unit, *_ in chain.launched[2:]] == [f"aosr-gradient-{second}-1"]


# ---- 兩張卡各一份的時間差（獨立審查 r1 三條）：紀錄先寫好、接續那一支晚一點才動手 ----

def _refused_or_ok(press: Callable[[], object]) -> str:
    """按下去的回覆：受理是空字串，被擋就是那句話。"""
    try:
        press()
    except ActionRefused as error:
        return str(error)
    return ""


def test_stopping_the_last_one_also_holds_the_one_already_waiting(tmp_path: Path, chain: Chain) -> None:
    """第一份做完、它的接續還沒動手，人停掉還在跑的第二份：抓第一份隨後照樣自己開算。人再按接著跑，兩份都好了才又自己接。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    _searched(data_dir, first, 1.0)

    def stop_the_other() -> None:
        assert _carry(jobs.get(first))[0] == "waiting"
        assert _refused_or_ok(lambda: jobs.stop(second)) == ""
        chain.ends(second, EXIT_STOPPED)

    chain.ends(first, between=stop_the_other)
    assert len(chain.launched) == 2
    view = jobs.get(first)
    state, text = _carry(view)
    assert state == "held" and "另一份被停掉" in str(text) and cast(Record, view["actions"])["endpoint"] is True
    _searched(data_dir, second, 7.0)
    jobs.resume(second)
    chain.ends(second)
    assert [unit for unit, *_ in chain.launched[2:]] == [f"aosr-gradient-{second}-1-gpu1", f"aosr-gradient-{first}-1"]


@pytest.mark.parametrize("pressed", ["the one on screen", "the one that just ended"])
def test_a_stop_the_screen_offers_is_taken_while_the_other_one_carries(tmp_path: Path, chain: Chain, pressed: str) -> None:
    """較好的那一份先做完，正由後做完那一份的服務替它接：畫面寫停得掉，抓按了被回「不用停」、隨後又開算。
    畫面慢一步、按的是剛做完的那一份也一樣算數。"""
    data_dir, jobs, (better, last) = _two(tmp_path, chain)
    _searched(data_dir, better, 1.0)
    _searched(data_dir, last, 7.0)
    chain.ends(better)
    replies: list[str] = []

    def press() -> None:
        view = jobs.get(better)
        assert _carry(view)[0] == "going" and cast(Record, view["actions"])["stop"] is True
        replies.append(_refused_or_ok(lambda: jobs.stop(better if pressed == "the one on screen" else last)))

    chain.ends(last, between=press)
    assert replies == [""] and len(chain.launched) == 2
    view = jobs.get(better)
    assert _carry(view) == ("held", "你按了停止")
    assert cast(Record, view["actions"]) == {"stop": False, "resume": False, "endpoint": True}
    with pytest.raises(ActionRefused):
        jobs.stop(better)  # 已經停下來了：沒有東西可以再停
    jobs.endpoint(better)
    assert chain.launched[-1][0] == f"aosr-gradient-{better}-1"


@pytest.mark.parametrize("why", ["busy", "no answer", "no answer, both at once"])
def test_once_it_could_not_go_on_the_other_service_does_not_try_again(tmp_path: Path, chain: Chain, monkeypatch: pytest.MonkeyPatch,
                                                                      why: str) -> None:
    """兩份都做完、兩支接續先後（或同時）動手：第一支接不下去、原因寫好了，抓第二支又替它開一次。人按才開。"""
    data_dir, jobs, (better, last) = _two(tmp_path, chain)
    _searched(data_dir, better, 1.0)
    _searched(data_dir, last, 7.0)
    other, asked, seen = "aosr-gradient-" + "e" * 32 + "-0", list[threading.Thread](), list[str]()
    answer = chain.active_units

    def no_answer() -> set[str]:
        monkeypatch.setattr(chain, "active_units", answer)  # 只有這一次問不到
        if why.endswith("at once"):
            asked.append(threading.Thread(target=lambda: chain.ends(last)))
            asked[0].start()
            asked[0].join(timeout=1.0)  # 第二支這時已經動手（該在鎖外等）
        raise LaunchFailed("查詢服務狀態逾時")

    def first_try() -> None:
        if why == "busy":
            chain.active.add(other)
        else:
            monkeypatch.setattr(chain, "active_units", no_answer)
        chain.ends(better)
        chain.active.discard(other)
        seen.append((data_dir / "gradient" / better / "carry.json").read_text(encoding="utf-8"))

    if why.endswith("at once"):
        gradient_exec.write_exit(Path(chain.launched[1][1][3]), gradient_exec.StepExit(exit_code=0, finished_at=time.time()))
        first_try()
        asked[0].join(timeout=30)
    else:
        chain.ends(last, between=first_try)
    reason = "別的計算正在跑" if why == "busy" else "查詢服務狀態逾時"
    assert reason in seen[0] and len(chain.launched) == 2
    view = jobs.get(better)
    state, text = _carry(view)
    assert state == "held" and reason in str(text) and cast(Record, view["actions"])["endpoint"] is True
    jobs.endpoint(better)
    _recalculated(data_dir, better)
    chain.ends(better)
    assert _adopted(data_dir, better) is not None and len(chain.launched) == 3


@pytest.mark.parametrize("scores", [(1.0, 7.0), (7.0, 1.0)])
def test_not_knowing_whether_the_other_one_still_runs_is_a_try_too(tmp_path: Path, chain: Chain, monkeypatch: pytest.MonkeyPatch,
                                                                   scores: tuple[float, float]) -> None:
    """第一份做完時問不到另一份還在不在：原因寫好了，另一份隨後做完也不替誰自動再試，不管哪一份較好；兩份都看得到原因。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one, value in zip((first, second), scores, strict=True):
        _searched(data_dir, one, value)

    def no_answer(unit: str) -> bool:
        raise LaunchFailed("查詢服務狀態逾時")

    with monkeypatch.context() as patch:
        patch.setattr(chain, "is_active", no_answer)
        chain.ends(first)
    assert "查詢服務狀態逾時" in (data_dir / "gradient" / first / "carry.json").read_text(encoding="utf-8")
    chain.ends(second)
    assert len(chain.launched) == 2
    for one in (first, second):
        state, text = _carry(jobs.get(one))
        assert state == "held" and "查詢服務狀態逾時" in str(text)
    jobs.endpoint(second)
    assert len(chain.launched) == 3


# 搬到伺服器之前那一頁自己判的（gradient_pair.js，提交 7c8cfc849），照抄、不改。
_OLD_BETTER = r"""
const SEARCHED = new Set(["searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
  "endpoint_failed", "endpoint_blocked", "done"]);
function lastValue(job) {
  const value = job.score ? job.score.value : job.progress ? job.progress.last_value : null;
  return Number.isFinite(value) ? value : null;
}
function oldBetterOf(members) {
  if (members.length < 2 || !members.every((job) => SEARCHED.has(job.state) && job.score && job.score.final)) return null;
  const best = Math.min(...members.map(lastValue));
  const winners = members.filter((job) => lastValue(job) === best);
  return winners.length === 1 ? winners[0].job_id : "same";
}
"""
_COMPARE = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
globalThis.document = {getElementById: () => null, addEventListener() {}, body: null};
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const now = vm.createContext({window: {}, document: globalThis.document});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), now);
now.cases = cases;
const old = vm.createContext({cases});
vm.runInContext(process.argv[2], old);
process.stdout.write(JSON.stringify([vm.runInContext("cases.map(oldBetterOf)", old), vm.runInContext("cases.map(betterOf)", now)]));
"""


def test_the_better_one_is_the_same_as_before_it_moved_to_the_server(tmp_path: Path, chain: Chain) -> None:
    """「哪一份較好」搬到伺服器前後，同一組資料選的是同一份：高低兩種、一樣、一份沒算成、一份讀不到分數、一份還在跑、只有一份。"""
    ended: list[tuple[object, object]] = [(3.0, 2.0), (2.0, 3.0), (2.0, 2.0), (2.0, "failed"), (None, 2.0), (2.0, "running"), (None, None)]
    cases, wanted = [], []
    for index, pair in enumerate(ended):
        chain.launched.clear()
        chain.active.clear()
        data_dir = _data(tmp_path / str(index))
        _known_surrogate(data_dir)
        jobs = _manager(data_dir, chain, 2)
        jobs.start(NAME, GradientRequest(), auto=True, seen=_listed())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退；開關沒開也要標
        ids = [unit.split("-")[2] for unit, *_ in sorted(chain.launched, key=lambda item: item[0][-1])]
        for one, value in zip(ids, pair, strict=True):
            if value == "failed":
                chain.ends(one, 1)
            elif value != "running":
                _searched(data_dir, one, cast(float | None, value))
                chain.ends(one)
        views = {str(view["job_id"]): view for view in cast(list[Record], jobs.listing()["jobs"])}
        cases.append([views[one] for one in ids])
        wanted.append({0: ids[1], 1: ids[0], 2: "same"}.get(index))
    cases.append(cases[0][:1])
    wanted.append(None)
    done = subprocess.run(["node", "-e", _COMPARE, str(STATIC / "gradient_pair.js"), _OLD_BETTER], input=json.dumps(cases),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    before, now = json.loads(done.stdout)
    assert before == now == wanted
