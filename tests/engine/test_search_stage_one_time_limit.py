"""搜尋成本上限：真子行程替身、獨立手算時間與整群清理；超過上限的題只停它自己、記成超時跳過（#1646）。"""
import json
import os
import signal
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from threading import current_thread, main_thread, local
import subprocess
from pathlib import Path

import pytest

from aosr.search import worker as slices, stage_one_worker as candidates
from aosr.search.stage_one_worker import StageOneCompute, StageOneComputed, StageOneTimedOut, _StampedQueue
from aosr.search.run import CandidateJob
from aosr.search.worker import _Active
from tests.engine.test_search_stage_one_worker import _second_job, setup

SCRIPT = '''
import os, sys, time
from pathlib import Path
phase = sys.argv[1]
args = sys.argv[2:]
root = Path(args[args.index('--capabilities') + 1])
out = Path(args[args.index('--out') + 1])
pid_file = root / (phase + '-' + str(os.getpid()) + '.pid')
staged = pid_file.with_suffix('.pidtmp')
staged.write_text(str(os.getpid()))
os.replace(staged, pid_file)
delay = root / (phase + '-sleep')
if phase == 'slices':
    # 只給第一個搶到的分片睡：搶到的那一片把檔名改成帶自己 pid，考卷才分得出是哪一片。
    claimed = root / ('slices-claimed-' + str(os.getpid()))
    try:
        os.rename(root / 'slices-sleep-once', claimed)
        delay = claimed
    except FileNotFoundError:
        pass
if phase == 'candidates':
    number = args[args.index('--trial-number') + 1]
    specific_delay = root / ('candidates-' + number + '-sleep')
    if specific_delay.exists():
        delay = specific_delay
    # 卡住到考卷放行（最多十秒）：用來確定「交回別題的那一刻，這一題還活著」。
    if (root / ('candidates-' + number + '-hold')).exists():
        deadline = time.monotonic() + 10
        while not (root / ('candidates-' + number + '-go')).exists() and time.monotonic() < deadline:
            time.sleep(.01)
if delay.exists():
    time.sleep(float(delay.read_text()))
(root / (phase + '-' + str(os.getpid()) + '.done')).write_text('')
if phase == 'slices':
    out.write_text('{}')
else:
    number = args[args.index('--trial-number') + 1]
    if (root / ('candidates-' + number + '-fail')).exists():
        sys.exit(7)
    if (root / ('candidates-' + number + '-changed')).exists():
        sys.stderr.write('AOSR_IDENTITY_CHANGED' + chr(10) + '程式改了' + chr(10))
        sys.exit(3)
    specific = root / ('template-' + number)
    out.write_bytes((specific if specific.exists() else root / 'template').read_bytes())
'''

Outcome = StageOneComputed | StageOneTimedOut


def capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: float | None) -> tuple[StageOneCompute, CandidateJob]:
    worker, job = setup(tmp_path, monkeypatch)
    script = tmp_path / "clock-child.py"
    script.write_text(SCRIPT)
    return StageOneCompute(capabilities_path=tmp_path, engine_commit="test", search_id="test",
        fem_root=tmp_path / "parts", identity=worker.identity, search_cap_s=cap, poll_s=.005,
        runner=(sys.executable, str(script), "candidates"), slice_runner=(sys.executable, str(script), "slices")), job


def assert_no_children(tmp_path: Path) -> None:
    pids = tuple(tmp_path.glob("*.pid"))
    assert pids
    for path in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)


def nth_job(tmp_path: Path, job: CandidateJob, number: int, name: str, *, other_scene: bool = False) -> CandidateJob:
    """第 number 題：同一份方案（或換一個場景、自成一組），另寫一份出處題號對得上的結果樣板，算完才交得回來。"""
    scheme = job.scheme
    if other_scene:
        scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"reflection_order_k": 3})})
    document = json.loads((tmp_path / "template").read_bytes())
    document["origin"]["trial_number"] = number
    (tmp_path / f"template-{number}").write_text(json.dumps(document), encoding="utf-8")
    return CandidateJob(number, scheme, tmp_path / name)


def other_scene(job: CandidateJob) -> CandidateJob:
    """同一題換一個場景：分片自成一組。"""
    return CandidateJob(job.trial_number, job.scheme.model_copy(update={
        "scene": job.scheme.scene.model_copy(update={"reflection_order_k": 3})}), job.result_path)


def computed(outcome: Outcome) -> StageOneComputed:
    assert isinstance(outcome, StageOneComputed), f"試算 {outcome.job.trial_number} 應該算完交回，卻是 {outcome!r}"
    return outcome


def timed_out(outcome: Outcome) -> StageOneTimedOut:
    assert isinstance(outcome, StageOneTimedOut), f"試算 {outcome.job.trial_number} 應該記成超時，卻是 {outcome!r}"
    return outcome


def by_trial(outcomes: Iterable[Outcome]) -> dict[int | None, Outcome]:
    """按題號收齊：同一題只准交回一次。"""
    collected = list(outcomes)
    found = {outcome.job.trial_number: outcome for outcome in collected}
    assert len(found) == len(collected), f"同一題交回兩次：{collected!r}"
    return found


def capture_starts(monkeypatch: pytest.MonkeyPatch, worker: StageOneCompute,
                   after: Callable[[CandidateJob], None] | None = None) -> list[_Active]:
    """記下每一支開出來的候選子行程（照開的先後）；after 在開完之後呼叫，用來推進假時鐘。"""
    launched: list[_Active] = []
    start = worker.processes._start
    def capture(job: CandidateJob, parts: Sequence[Path] = ()) -> _Active:
        item = start(job, parts)
        launched.append(item)
        if after is not None:
            after(job)
        return item
    monkeypatch.setattr(worker.processes, "_start", capture)
    return launched


def stamp_candidates(monkeypatch: pytest.MonkeyPatch, main: Callable[[], float], ends: Mapping[int, float]) -> None:
    """候選段假時鐘：主執行緒讀 main()；完成通知入列那一刻照題號蓋 ends 那一格（被停掉的題沒列就蓋 99，反正不採用）。"""
    thread_time = local()
    monkeypatch.setattr(candidates, "_clock", lambda: main() if current_thread() is main_thread() else float(thread_time.value))
    put = _StampedQueue.put
    def stamped(self: _StampedQueue, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        number = item.job.trial_number
        assert number is not None
        thread_time.value = ends.get(number, 99.)
        put(self, item, block, timeout)
    monkeypatch.setattr(_StampedQueue, "put", stamped)


def test_slice_overrun_stops_only_its_group_and_other_group_still_computes(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = capped(tmp_path, monkeypatch, 1.)
    other = other_scene(_second_job(tmp_path, job))
    # 只有第一組（第 0 題那一組）的分片睡十秒；一個工人時兩組依序跑。
    (tmp_path / "slices-sleep-once").write_text("10")
    launched = capture_starts(monkeypatch, worker)
    results = by_trial(worker((job, other), 1))
    # 超限那一組的題記成超時，秒數是那一組到被停下為止最長的一片：過了上限、遠不到十秒。
    stopped = timed_out(results[0])
    assert stopped.job == job and 1. < stopped.seconds < 10.
    # 另一組照算、照開候選、照交回。
    assert computed(results[1]).job == other
    assert [item.job.trial_number for item in launched] == [1]
    assert not job.result_path.exists()
    (claimed,) = tmp_path.glob("slices-claimed-*")
    pid = claimed.name.removeprefix("slices-claimed-")
    # 分片還在睡就被停掉，不是等它自己算完才發現超限；另一組那一片有算完。
    assert not (tmp_path / f"slices-{pid}.done").exists()
    assert len(tuple(tmp_path.glob("slices-*.done"))) == 1
    assert_no_children(tmp_path)


@pytest.mark.parametrize("cap", [0., -1., float("inf"), float("nan")])
def test_invalid_search_cap_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    worker, _ = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="search_cap_s"):
        StageOneCompute(capabilities_path=tmp_path, engine_commit="test", search_id="test",
            fem_root=tmp_path / "parts", identity=worker.identity, search_cap_s=cap)


@pytest.mark.parametrize("candidate_end,over", [(10., False), (10.25, True)])
def test_exact_service_boundary_and_completed_overrun_is_timed_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 candidate_end: float, over: bool) -> None:
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    launched = capture_starts(monkeypatch, worker)
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    # 分片 4 秒；第 0 題從 4 算到 candidate_end（服務剛好 10 或 10.25），第 1 題從 4 算到 5。
    stamp_candidates(monkeypatch, lambda: 4., {0: candidate_end, 1: 5.})
    results = list(worker((job, other), 1))
    if over:
        # 算完但服務秒數超過上限：記成超時、不交回結果。
        first = timed_out(results[0])
        assert first.job == job and first.seconds == 10.25
    else:
        # 剛好等於上限不算超過。
        first_result = computed(results[0])
        assert first_result.job == job and first_result.seconds == candidate_end - 4.
    # 不管第 0 題有沒有超時，第 1 題照開、照交回。
    second = computed(results[1])
    assert second.job == other and second.seconds == 1.
    assert len(results) == 2
    assert [item.job.trial_number for item in launched] == [0, 1]
    assert_no_children(tmp_path)


@pytest.mark.parametrize("payload", [
    {"extra": "拒收"}, {"cap_s": float("inf")}, {"cap_s": float("nan")},
    {"candidates": [{"trial_number": 0, "state": "超限", "service_s": float("nan")}]},
])
def test_pause_record_rejects_extra_and_nonfinite_values(payload: dict[str, object]) -> None:
    from pydantic import ValidationError
    from aosr.search.stage_one_time_limit import StageOneTimeLimit
    with pytest.raises(ValidationError):
        StageOneTimeLimit.model_validate({"cap_s": 600., "phase": "slices", "candidates": [], "groups": []} | payload)


def test_queued_candidate_completion_time_does_not_include_consumer_wait(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Semaphore
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    now = [4.]
    queued = Semaphore(0)
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    monkeypatch.setattr(candidates, "_clock", lambda: now[0] if current_thread() is main_thread() else 10.)
    put = _StampedQueue.put
    def counted(self: _StampedQueue, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        put(self, item, block, timeout)
        queued.release()
    monkeypatch.setattr(_StampedQueue, "put", counted)
    results = worker((job, other), 2)
    first = next(results)
    assert queued.acquire(timeout=2.) and queued.acquire(timeout=2.)
    now[0] = 1000.
    remaining = list(results)
    assert {result.job.trial_number for result in (first, *remaining)} == {0, 1}
    assert all(computed(result).seconds == 6. for result in (first, *remaining))
    assert_no_children(tmp_path)


def test_candidate_overrun_stops_only_itself_and_pending_still_launch(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = capped(tmp_path, monkeypatch, 10.)
    second = _second_job(tmp_path, job)
    third = nth_job(tmp_path, job, 2, "third.json")
    fourth = nth_job(tmp_path, job, 3, "fourth.json")
    now = [4.]
    advance = [False]
    def after(_: CandidateJob) -> None:
        if advance[0]:
            now[0] = 11.
    launched = capture_starts(monkeypatch, worker, after)
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    stamp_candidates(monkeypatch, lambda: now[0], {0: 5., 2: 12., 3: 12.})
    (tmp_path / "candidates-1-sleep").write_text("10")
    results = worker((job, second, third, fourth), 2)
    first = computed(next(results))
    assert first.job == job and first.seconds == 1.
    # 第一題交回後第二題已服務 7 秒；第三題此時（第 8 秒）才開始，開完時鐘跳到 11：第二題服務 4＋7＝11 超過上限。
    now[0] = 8.
    advance[0] = True
    rest = by_trial(results)
    assert sorted(number for number in rest if number is not None) == [1, 2, 3]
    stopped = timed_out(rest[1])
    assert stopped.job == second and stopped.seconds == 11.
    # 同批還在算的第三題沒被一起停下，算完照交回；沒開的第四題照開。
    assert computed(rest[2]).seconds == 4.
    assert computed(rest[3]).seconds == 1.
    assert [item.job.trial_number for item in launched] == [0, 1, 2, 3]
    assert third.result_path.exists() and fourth.result_path.exists()
    # 只有超限那一支被停掉：還在睡就被殺，沒有寫出結果。
    with pytest.raises(ProcessLookupError):
        os.kill(launched[1].process.pid, 0)
    assert not (tmp_path / f"candidates-{launched[1].process.pid}.done").exists()
    assert not second.result_path.exists()
    assert_no_children(tmp_path)


def test_disabled_cap_returns_identical_jobs_and_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = capped(tmp_path, monkeypatch, None)
    other = _second_job(tmp_path, job)
    expected = {item.job.trial_number: (item.job, computed(item).result.model_dump_json())
        for item in worker((job, other), 2)}
    worker.search_cap_s = 600.
    actual = {item.job.trial_number: (item.job, computed(item).result.model_dump_json())
        for item in worker((job, other), 2)}
    assert actual == expected


def test_two_groups_use_own_longest_slice_and_report_queue_window(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.worker import _Slice, _SliceStampedQueue
    from aosr.search.stage_one_time_limit import TimeLimitTracker
    worker, job = capped(tmp_path, monkeypatch, 100.)
    other = other_scene(_second_job(tmp_path, job))
    third = CandidateJob(2, job.scheme, tmp_path / "third.json")
    jobs = (job, other, third)
    workers = 2
    # 組一：0→8、2→11，最長 9、窗口 11、排隊 2。
    # 組二：20→25、25→31，最長 6、窗口 11、排隊 5。
    schedule = iter(((8., 2.), (11., 20.), (25., 25.), (31., 40.)))
    now = [0.]
    ends: dict[int, float] = {}
    thread_time = local()
    spawn = worker.processes._spawn
    def timed_spawn(command: Sequence[str], stderr: Path) -> subprocess.Popen[bytes]:
        process = spawn(command, stderr)
        end, following = next(schedule)
        ends[process.pid] = end
        now[0] = following
        return process
    put = _SliceStampedQueue.put
    def stamped(self: _SliceStampedQueue, item: _Slice, block: bool = True, timeout: float | None = None) -> None:
        thread_time.value = ends[item.process.pid]
        put(self, item, block, timeout)
    monkeypatch.setattr(worker.processes, "_spawn", timed_spawn)
    monkeypatch.setattr(_SliceStampedQueue, "put", stamped)
    monkeypatch.setattr(slices, "_clock", lambda: now[0] if current_thread() is main_thread() else float(thread_time.value))
    tracker = TimeLimitTracker(jobs, 100.)
    def wake(now: float) -> set[str]:
        found = tracker.over_cap_groups(now)
        assert not found
        return found
    parts = worker.processes._parts_or_abandoned(jobs, workers, observe=tracker.observe, wake=wake)
    record = tracker.snapshot("slices", 40.)
    assert None not in parts
    assert parts[0] == parts[2] and parts[0] != parts[1]
    assert [(group.trial_numbers, group.longest_slice_s, group.window_s, group.queue_s) for group in record.groups] == [
        ((0, 2), 9., 11., 2.), ((1,), 6., 11., 5.)]
    assert all(group.slices == workers and group.completed_slices == workers for group in record.groups)
    assert [(row.trial_number, row.slice_s, row.candidate_s, row.service_s) for row in record.candidates] == [
        (0, 9., None, 9.), (1, 6., None, 6.), (2, 9., None, 9.)]
    # 候選段每一題加上去的分片秒數，是自己那一組的最長一片，不是全批最長。
    assert [tracker.slice_seconds(item, 40.) for item in jobs] == [9., 6., 9.]
    assert_no_children(tmp_path)


def test_completed_slice_overrun_uses_stamp_and_other_group_still_runs(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.worker import _Slice, _SliceStampedQueue
    worker, job = capped(tmp_path, monkeypatch, 10.)
    same = _second_job(tmp_path, job)
    later = nth_job(tmp_path, job, 2, "later.json", other_scene=True)
    # 一個工人時兩組各一片、依序跑：第一組那一片入列戳記 10.25（超限），第二組那一片 3。
    # 主執行緒時鐘一直是 0：判得出超限只能是照完成戳記算，不是照讀到的時間。
    spawned: list[int] = []
    slice_ends = (10.25, 3.)
    thread_time = local()
    spawn = worker.processes._spawn
    def recorded(command: Sequence[str], stderr: Path) -> subprocess.Popen[bytes]:
        process = spawn(command, stderr)
        spawned.append(process.pid)
        return process
    put = _SliceStampedQueue.put
    def stamped(self: _SliceStampedQueue, item: _Slice, block: bool = True, timeout: float | None = None) -> None:
        thread_time.value = slice_ends[spawned.index(item.process.pid)]
        put(self, item, block, timeout)
    monkeypatch.setattr(worker.processes, "_spawn", recorded)
    monkeypatch.setattr(_SliceStampedQueue, "put", stamped)
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else float(thread_time.value))
    monkeypatch.setattr(candidates, "_clock", lambda: 3. if current_thread() is main_thread() else 4.)
    launched = capture_starts(monkeypatch, worker)
    results = by_trial(worker((job, same, later), 1))
    assert [(number, timed_out(results[number]).seconds) for number in (0, 1)] == [(0, 10.25), (1, 10.25)]
    # 超限那一組不擋另一組：第二組照開分片、照開候選，服務 3＋1 交回。
    assert computed(results[2]).job == later and computed(results[2]).seconds == 1.
    # 兩組各開了一片分片（候選子行程也走 _spawn，所以數分片自己留的 pid 檔）。
    assert len(tuple(tmp_path.glob("slices-*.pid"))) == 2
    assert [item.job.trial_number for item in launched] == [2]
    assert_no_children(tmp_path)


def test_completed_earlier_group_is_not_marked_as_stopped_mid_computation(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_time_limit import TimeLimitTracker
    from aosr.search.worker import _Slice
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = CandidateJob(1, job.scheme.model_copy(update={
        "scene": job.scheme.scene.model_copy(update={"reflection_order_k": 3})}), tmp_path / "other.json")
    tracker = TimeLimitTracker((job, other), 10.)
    with subprocess.Popen((sys.executable, "-c", "pass")) as process:
        process.wait()
        for candidate, seconds in ((job, 4.), (other, 11.)):
            tracker.observe((candidate,), 1, None)
            tracker.observe((candidate,), 1, _Slice(0, process, tmp_path / "stderr", started=0., ended=seconds))
        record = tracker.slices_limit(11.)
    assert record is not None
    assert [(row.trial_number, row.state) for row in record.candidates] == [(0, "沒開始"), (1, "超限")]


@pytest.mark.parametrize("fails", [False, True])
def test_queued_overrun_is_timed_out_by_its_stamp_not_returned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            fails: bool) -> None:
    from threading import Event, Semaphore
    from aosr.search.run import ComputeFailed
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    if fails:
        (tmp_path / "candidates-1-fail").write_text("")
    first_queued, queued = Event(), Semaphore(0)
    thread_time = local()
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    monkeypatch.setattr(candidates, "_clock", lambda: 4. if current_thread() is main_thread() else float(thread_time.value))
    put, get = _StampedQueue.put, _StampedQueue.get
    def stamped(self: _StampedQueue, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        thread_time.value = 5. if item.job.trial_number == 0 else 10.25
        put(self, item, block, timeout)
        queued.release()
        if item.job.trial_number == 0:
            first_queued.set()
    start = worker.processes._start
    def after_first(job: CandidateJob, parts: Sequence[Path] = ()) -> _Active:
        if job.trial_number == 1:
            assert first_queued.wait(timeout=2.)
        return start(job, parts)
    ready = [False]
    def both_ready(self: _StampedQueue, block: bool = True, timeout: float | None = None) -> _Active:
        if not ready[0]:
            assert queued.acquire(timeout=2.) and queued.acquire(timeout=2.)
            ready[0] = True
        return get(self, block, timeout)
    monkeypatch.setattr(worker.processes, "_start", after_first)
    monkeypatch.setattr(_StampedQueue, "put", stamped)
    monkeypatch.setattr(_StampedQueue, "get", both_ready)
    results = worker((job, other), 2)
    first = computed(next(results))
    assert first.job == job and first.seconds == 1.
    if fails:
        # 審查 #1646 高 3：第二題是在「超限一律停掉」那一圈被處理的；它是自己失敗結束的，照舊丟錯，不蓋成超時。
        with pytest.raises(ComputeFailed, match="試算 1"):
            next(results)
        assert_no_children(tmp_path)
        return
    # 兩筆完成通知都已排隊、主執行緒時鐘一直是 4：第二題照它的入列戳記算出服務 4＋6.25 超限，記成超時、不交回結果。
    returned = timed_out(next(results))
    assert returned.job == other and returned.seconds == 10.25
    assert list(results) == []
    assert_no_children(tmp_path)


def test_slice_finishing_between_reads_is_not_cached_short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_time_limit import TimeLimitTracker
    from aosr.search.worker import _Slice
    _, job = capped(tmp_path, monkeypatch, 600.)

    class FinishesWhileRead(_Slice):
        """第一次讀 ended 時還沒算完、讀完那一刻才蓋上 601：看守執行緒剛好在快照中途寫入。"""

        def __getattribute__(self, name: str) -> object:
            value = super().__getattribute__(name)
            if name == "ended" and value is None:
                object.__setattr__(self, "ended", 601.)
            return value

    tracker = TimeLimitTracker((job,), 600.)
    with subprocess.Popen((sys.executable, "-c", "pass")) as process:
        process.wait()
        tracker.observe((job,), 1, None)
        tracker.observe((job,), 1, FinishesWhileRead(0, process, tmp_path / "stderr", started=0.))
        # 第一次讀到還在算：當下是 599 秒、同批一起停下，而且不准把 599 存成最終值。
        assert [(row.state, row.service_s) for row in tracker.snapshot("slices", 599.).candidates] == [("一起停下", 599.)]
        record = tracker.slices_limit(599.5)
    assert record is not None
    assert [(group.longest_slice_s, group.completed_slices) for group in record.groups] == [(601., 1)]
    assert [(row.trial_number, row.state, row.service_s) for row in record.candidates] == [(0, "超限", 601.)]


@pytest.mark.parametrize("candidate_end,over", [(10., False), (10.25, True)])
def test_failed_candidate_raises_only_when_not_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   candidate_end: float, over: bool) -> None:
    from aosr.search.run import ComputeFailed
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    (tmp_path / "candidates-0-fail").write_text("")
    launched = capture_starts(monkeypatch, worker)
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    stamp_candidates(monkeypatch, lambda: 4., {0: candidate_end, 1: 5.})
    results = worker((job, other), 1)
    # 自己失敗的題不管有沒有超過上限都照舊是計算失敗、整批中斷（審查 #1646 高 3：超時不准把錯誤吞掉）；
    # 一個工人時下一題還沒開。
    del over
    with pytest.raises(ComputeFailed, match="試算 0"):
        next(results)
    assert not other.result_path.exists()
    assert [item.job.trial_number for item in launched] == [0]
    assert_no_children(tmp_path)


def test_slice_paths_use_keys_planned_before_slices_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = capped(tmp_path, monkeypatch, None)
    scattering = {"floor": .1}
    scheme = job.scheme.model_copy(update={"scene": job.scheme.scene.model_copy(update={"scattering_by_wall": scattering})})
    jobs = (CandidateJob(0, scheme, tmp_path / "a.json"), CandidateJob(1, scheme, tmp_path / "b.json"))
    planned: list[tuple[Path, ...]] = []
    plan, spawn = worker.processes._slice_commands, worker.processes._spawn
    def recorded(group: Sequence[CandidateJob], workers: int) -> tuple[tuple[Path, ...], tuple[tuple[str, ...], ...]]:
        parts, commands = plan(group, workers)
        planned.append(parts)
        return parts, commands
    def mutating(command: Sequence[str], stderr: Path) -> subprocess.Popen[bytes]:
        scattering["ceiling"] = .2
        return spawn(command, stderr)
    monkeypatch.setattr(worker.processes, "_slice_commands", recorded)
    monkeypatch.setattr(worker.processes, "_spawn", mutating)
    parts = worker.processes._parts_by_job(jobs, 1)
    assert "ceiling" in scattering
    assert parts == (planned[0], planned[0]) and planned == [planned[0]]
    assert_no_children(tmp_path)


def test_queued_overrun_does_not_block_launching_pending_candidate(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event, Semaphore
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    third = nth_job(tmp_path, job, 2, "third.json")
    first_queued, queued = Event(), Semaphore(0)
    thread_time = local()
    ends = {0: 5., 1: 10.25, 2: 6.}
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    monkeypatch.setattr(candidates, "_clock", lambda: 4. if current_thread() is main_thread() else float(thread_time.value))
    put, get = _StampedQueue.put, _StampedQueue.get
    def stamped(self: _StampedQueue, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        number = item.job.trial_number
        assert number is not None
        thread_time.value = ends[number]
        put(self, item, block, timeout)
        queued.release()
        if number == 0:
            first_queued.set()
    start = worker.processes._start
    launched: list[int | None] = []
    def after_first(job: CandidateJob, parts: Sequence[Path] = ()) -> _Active:
        launched.append(job.trial_number)
        if job.trial_number == 1:
            assert first_queued.wait(timeout=2.)
        return start(job, parts)
    ready = [False]
    def both_ready(self: _StampedQueue, block: bool = True, timeout: float | None = None) -> _Active:
        if not ready[0]:
            assert queued.acquire(timeout=2.) and queued.acquire(timeout=2.)
            ready[0] = True
        return get(self, block, timeout)
    monkeypatch.setattr(worker.processes, "_start", after_first)
    monkeypatch.setattr(_StampedQueue, "put", stamped)
    monkeypatch.setattr(_StampedQueue, "get", both_ready)
    results = worker((job, other, third), 2)
    assert computed(next(results)).job == job
    # 第一題交回後空出一個位置，第二題超限的完成通知已在排隊：第二題記成超時，第三題照開、照交回。
    rest = by_trial(results)
    assert sorted(number for number in rest if number is not None) == [1, 2]
    assert timed_out(rest[1]).seconds == 10.25
    assert computed(rest[2]).seconds == 2.
    assert launched == [0, 1, 2]
    assert third.result_path.exists()
    assert_no_children(tmp_path)


def test_overrun_result_does_not_stop_running_peer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    # 第二題卡住到考卷放行，確定交回第一題那一刻它還在算。
    (tmp_path / "candidates-1-hold").write_text("")
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    stamp_candidates(monkeypatch, lambda: 4., {0: 10.25, 1: 5.})
    launched = capture_starts(monkeypatch, worker)
    results = worker((job, other), 2)
    stopped = timed_out(next(results))
    assert stopped.job == job and stopped.seconds == 10.25
    # 交回「算完但超限」那題的時候，同批還在算的那題沒有被一起停下。
    assert [item.job.trial_number for item in launched] == [0, 1]
    assert launched[1].process.poll() is None
    (tmp_path / "candidates-1-go").write_text("")
    rest = list(results)
    assert len(rest) == 1
    assert computed(rest[0]).job == other and computed(rest[0]).seconds == 1.
    assert other.result_path.exists()
    assert (tmp_path / f"candidates-{launched[1].process.pid}.done").exists()
    assert_no_children(tmp_path)


def test_middle_trial_over_cap_is_skipped_while_neighbours_return(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """真時鐘：三題同時跑，中間那題睡十秒、上限 1 秒；只有它被停掉記成超時，前後兩題照交回結果。"""
    worker, job = capped(tmp_path, monkeypatch, 1.)
    second = _second_job(tmp_path, job)
    third = nth_job(tmp_path, job, 2, "third.json")
    (tmp_path / "candidates-1-sleep").write_text("10")
    launched = capture_starts(monkeypatch, worker)
    results = by_trial(worker((job, second, third), 3))
    assert sorted(number for number in results if number is not None) == [0, 1, 2]
    assert computed(results[0]).job == job
    stopped = timed_out(results[1])
    assert stopped.job == second and 1. < stopped.seconds < 10.
    assert computed(results[2]).job == third
    middle = next(item for item in launched if item.job.trial_number == 1)
    with pytest.raises(ProcessLookupError):
        os.kill(middle.process.pid, 0)
    assert not (tmp_path / f"candidates-{middle.process.pid}.done").exists()
    assert job.result_path.exists() and third.result_path.exists()
    assert not second.result_path.exists()
    assert_no_children(tmp_path)


def test_program_change_wins_over_the_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """超過上限的那一題若是因為「程式或物理身分改了」而結束：照舊停下整場（身分中斷），不准蓋成超時跳過繼續搜。"""
    from aosr.search.run import IdentityChanged
    worker, job = capped(tmp_path, monkeypatch, 10.)
    other = _second_job(tmp_path, job)
    (tmp_path / "candidates-0-changed").write_text("")
    monkeypatch.setattr(slices, "_clock", lambda: 0. if current_thread() is main_thread() else 4.)
    stamp_candidates(monkeypatch, lambda: 4., {0: 10.25, 1: 5.})
    with pytest.raises(IdentityChanged):
        list(worker((job, other), 1))
    assert_no_children(tmp_path)


def test_abandoned_group_still_reports_a_slice_that_failed_on_its_own(tmp_path: Path) -> None:
    """審查 #1646 高 2：同一組裡 A 片自己失敗（完成通知已排隊）、B 片剛好超過上限，整組被放棄時 A 的失敗照舊丟出，
    不准跟著整組被當成超時吞掉；B 是我們停掉的，不算失敗。"""
    from aosr.search.run import ComputeFailed
    from aosr.search.worker import _Slice, _SliceRun
    with (tmp_path / "a.stderr").open("wb") as stderr:
        failed = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"], start_new_session=True,
                                  stderr=stderr)
        failed.wait(timeout=10)
    asleep = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    a = _Slice(0, failed, tmp_path / "a.stderr")
    a.ended = 1.0
    b = _Slice(1, asleep, tmp_path / "b.stderr")
    run = _SliceRun(lambda now: {"group"})
    run.add(a, "group")
    run.add(b, "group")
    with pytest.raises(ComputeFailed, match="分片 0 離開碼 7"):
        run.woke()
    assert asleep.poll() is not None and run.active == []
    # 對照：完成通知還沒排隊的（我們停掉的）不丟錯。
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    quiet = _SliceRun(lambda now: {"group"})
    quiet.add(_Slice(2, sleeper, tmp_path / "c.stderr"), "group")
    quiet.woke()
    assert sleeper.poll() is not None and quiet.active == [] and quiet.abandoned == {"group"}


def test_abandoned_group_reports_a_failed_slice_even_before_its_completion_is_stamped(tmp_path: Path) -> None:
    """審查 #1646 第二輪：A 片已自己失敗、看守執行緒還沒蓋完成戳記（ended 還是空的）時整組被放棄，A 的失敗照舊丟出。"""
    from aosr.search.run import ComputeFailed
    from aosr.search.worker import _Slice, _SliceRun
    with (tmp_path / "a.stderr").open("wb") as stderr:
        failed = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"], start_new_session=True,
                                  stderr=stderr)
        os.waitid(os.P_PID, failed.pid, os.WEXITED | os.WNOWAIT)  # 已結束、還沒收屍，也還沒蓋戳記
    run = _SliceRun(lambda now: {"group"})
    run.add(_Slice(0, failed, tmp_path / "a.stderr"), "group")
    with pytest.raises(ComputeFailed, match="分片 0 離開碼 7"):
        run.woke()


def test_abandoned_group_reports_a_slice_killed_from_outside(tmp_path: Path) -> None:
    """審查 #1646 第三輪：A 片在我們動手之前就被外面用 SIGKILL 殺掉（例如記憶體不夠被系統殺）；離開碼一樣是 -9，
    但不是我們停的，整組被放棄時照舊丟錯，不准當成超時吞掉。"""
    from aosr.search.run import ComputeFailed
    from aosr.search.worker import _Slice, _SliceRun
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    os.kill(victim.pid, signal.SIGKILL)
    os.waitid(os.P_PID, victim.pid, os.WEXITED | os.WNOWAIT)  # 已被外面殺掉、還沒收屍
    run = _SliceRun(lambda now: {"group"})
    run.add(_Slice(0, victim, tmp_path / "a.stderr"), "group")
    (tmp_path / "a.stderr").write_text("", encoding="utf-8")
    with pytest.raises(ComputeFailed, match="分片 0 離開碼 -9"):
        run.woke()


@pytest.mark.parametrize("ending", ["exit-7", "outside-sigkill"])
def test_over_cap_candidate_that_ended_on_its_own_raises_even_before_its_stamp(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
    """審查 #1646 第三輪（候選那一邊）：超限的候選在我們動手之前已經自己失敗、或被外面用 SIGKILL 殺掉，
    看守執行緒還沒蓋完成戳記；「超限一律停掉」那一圈處理到它時照舊丟錯，不准記成超時。"""
    from aosr.search.run import ComputeFailed
    from aosr.search.stage_one_time_limit import TimeLimitTracker
    from aosr.search.worker import _Active
    worker, job = capped(tmp_path, monkeypatch, 10.)
    stderr_path = tmp_path / "candidate.stderr"
    with stderr_path.open("wb") as stderr:
        code = "import sys; sys.exit(7)" if ending == "exit-7" else "import time; time.sleep(30)"
        process = subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stderr=stderr)
    if ending == "outside-sigkill":
        os.kill(process.pid, signal.SIGKILL)
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)  # 已結束、還沒收屍、還沒蓋戳記
    item = _Active(job, process, stderr_path)
    tracker = TimeLimitTracker((job,), 10.)
    monkeypatch.setattr(tracker, "over_cap_candidates", lambda *args: {id(item): 12.})
    active = [item]
    expected = "離開碼 7" if ending == "exit-7" else "離開碼 -9"
    with pytest.raises(ComputeFailed, match=expected):
        list(worker._reap(None, active, {id(item): 0.}, _StampedQueue(), tracker))
    assert active == []



def test_r6e_gpu_wait_601_seconds_then_one_second_is_under_cap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from queue import Queue
    from threading import Lock
    from aosr.runtime import FemCompute
    from aosr.search.stage_one_time_limit import TimeLimitTracker
    from aosr.search.worker import _Slice

    worker, job = capped(tmp_path, monkeypatch, 600.0)
    worker.processes.fem = FemCompute("gpu", 1)
    script = tmp_path / "lock-child.py"
    script.write_text("import os, sys\nfrom pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "target = Path(os.environ['AOSR_FEM_LOCK_WAIT_PATH'])\n"
        "temporary = target.with_suffix('.tmp')\n"
        "temporary.write_text('{\"waiting_since\": 0.0, \"acquired\": 601.0}', encoding='utf-8')\n"
        "temporary.replace(target)\n"
        "root = Path(sys.argv[sys.argv.index('--capabilities') + 1])\n"
        "(root / 'lock-child.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "out.write_text('{}', encoding='utf-8')\n", encoding="utf-8")
    worker.processes.slice_runner = (sys.executable, str(script))
    monkeypatch.setattr(worker.processes, "_slice_workers", lambda count: 1)
    monkeypatch.setattr(slices, "checked_fem_compute", lambda *args, **kwargs: None)
    now = [0.0]
    spawn = worker.processes._spawn
    def acquired(command: Sequence[str], stderr: Path) -> subprocess.Popen[bytes]:
        process = spawn(command, stderr)
        assert process.wait(timeout=10) == 0
        now[0] = 601.0
        return process
    tracker = TimeLimitTracker((job,), 600.0)
    watch = slices._watch
    def after_wait(item: _Slice, completed: Queue[_Slice], order: Lock) -> None:
        assert tracker.over_cap_groups(601.0) == set()
        assert tracker.slice_seconds(job, 601.0) == 0.0
        watch(item, completed, order)
    monkeypatch.setattr(worker.processes, "_spawn", acquired)
    monkeypatch.setattr(slices, "_watch", after_wait)
    monkeypatch.setattr(slices, "_clock", lambda: now[0] if current_thread() is main_thread() else 602.0)
    parts = worker.processes._parts_or_abandoned((job,), 1, observe=tracker.observe)
    assert parts[0] is not None
    assert tracker.over_cap_groups(602.0) == set()
    assert tracker.slice_seconds(job, 602.0) == pytest.approx(1.0)
    assert_no_children(tmp_path)


def test_r6e_gpu_child_reports_acquisition_after_blocking_lock(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl
    from aosr.physics import fem_sweep

    marker = tmp_path / "acquired"
    monkeypatch.setenv("AOSR_FEM_LOCK_WAIT_PATH", str(marker))
    monkeypatch.setattr(fem_sweep._GpuFactory, "lock_path", tmp_path / "card.lock")
    now = [0.0]
    def flock(descriptor: int, operation: int) -> None:
        if operation & fcntl.LOCK_NB:
            raise BlockingIOError
        assert json.loads(marker.read_text(encoding="utf-8")) == {"waiting_since": 0.0}
        now[0] = 601.0
    monkeypatch.setattr(fcntl, "flock", flock)
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    sweep = fem_sweep.GpuSweep(max_relative_residual=1.0)
    try:
        sweep._take_card()
        assert marker.exists(), "子行程拿到鎖後沒有回報"
        assert json.loads(marker.read_text(encoding="utf-8")) == {"waiting_since": 0.0, "acquired": 601.0}
    finally:
        sweep.close()


@pytest.mark.parametrize("record, ended, now, expected", [
    (None, 602., 700., 602.),
    ({"waiting_since": 0.5, "acquired": 600.5}, 602., 700., 2.),
    ({"waiting_since": 1.}, None, 700., 1.),
])
def test_slice_service_subtracts_only_actual_lock_wait(
        tmp_path: Path, record: dict[str, float] | None,
        ended: float | None, now: float, expected: float) -> None:
    """沒有等鎖的 602 秒不能漏算；已拿鎖與仍在等只扣等待區間。"""
    from aosr.search.stage_one_time_limit import _Group
    from aosr.search.worker import _Slice

    marker = tmp_path / "wait.json"
    if record is not None:
        marker.write_text(json.dumps(record), encoding="utf-8")
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        item = _Slice(0, process, tmp_path / "stderr", started=0., ended=ended, lock_wait_path=marker)
        timing = _Group((1,), 1, [item]).snapshot(now)
    assert timing.longest_slice_s == expected
    assert timing.longest_slice_s is not None
    assert (timing.longest_slice_s > 600.) is (expected > 600.)


def test_slice_lock_wait_is_clipped_at_snapshot_time(tmp_path: Path) -> None:
    """快照取在第 2 秒、讀檔時子行程已在第 4 秒拿到鎖：只扣到快照那一刻（1 秒），不扣未來的等待（六戊複查）。"""
    from aosr.search.stage_one_time_limit import _Group
    from aosr.search.worker import _Slice

    marker = tmp_path / "wait.json"
    marker.write_text(json.dumps({"waiting_since": 1.0, "acquired": 4.0}), encoding="utf-8")
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        item = _Slice(0, process, tmp_path / "stderr", started=0., ended=None, lock_wait_path=marker)
        assert item.lock_wait_s(2.0) == 1.0
        assert _Group((1,), 1, [item]).snapshot(2.0).longest_slice_s == 1.0
        marker.write_text(json.dumps({"waiting_since": 3.0}), encoding="utf-8")
        assert item.lock_wait_s(2.0) == 0.0  # 快照之後才開始等：不扣成負的


def test_slice_lock_wait_rejects_corrupt_json(tmp_path: Path) -> None:
    """原子替換排除半寫；壞 JSON 是錯誤，不能靜默當成沒等待。"""
    from aosr.search.stage_one_time_limit import _Group
    from aosr.search.worker import _Slice

    marker = tmp_path / "wait.json"
    marker.write_text("{", encoding="utf-8")
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        item = _Slice(0, process, tmp_path / "stderr", started=0., ended=602., lock_wait_path=marker)
        with pytest.raises(json.JSONDecodeError):
            _Group((1,), 1, [item]).snapshot(700.)


def test_card_wait_marker_uses_real_contended_handles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """兩個真 handle 搶同一檔：第一個不寫檔，第二個阻塞前後分別回報等待與取得。"""
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from aosr.physics import fem_sweep

    marker = tmp_path / "wait.json"
    monkeypatch.setenv("AOSR_FEM_LOCK_WAIT_PATH", str(marker))
    monkeypatch.setattr(fem_sweep._GpuFactory, "lock_path", tmp_path / "card.lock")
    blocking = Event()
    real_flock = fcntl.flock
    def observed_flock(descriptor: int, operation: int) -> None:
        if operation == fcntl.LOCK_EX:
            blocking.set()
        real_flock(descriptor, operation)
    monkeypatch.setattr(fcntl, "flock", observed_flock)
    first = fem_sweep.GpuSweep(max_relative_residual=1.)
    second = fem_sweep.GpuSweep(max_relative_residual=1.)
    future = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            first._take_card()
            assert not marker.exists(), "沒等鎖不能寫等待檔"
            future = pool.submit(second._take_card)
            assert blocking.wait(timeout=10)
            waiting = json.loads(marker.read_text(encoding="utf-8"))
            assert set(waiting) == {"waiting_since"}
            first.close()
            future.result(timeout=10)
            acquired = json.loads(marker.read_text(encoding="utf-8"))
            assert set(acquired) == {"waiting_since", "acquired"}
            assert acquired["waiting_since"] == waiting["waiting_since"]
            assert acquired["acquired"] >= waiting["waiting_since"]
        finally:
            first.close()
            try:
                if future is not None:
                    future.result(timeout=10)
            finally:
                second.close()
