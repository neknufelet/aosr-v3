"""第一階段兩波計算：共用有限元素分片，再只合併與合分。"""
from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
from typing import TypeAlias

from aosr.reporting.result import ResultOrigin
from aosr.reporting.stage_one_result import StageOneResult, load_stage_one_result
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged, UserStopped
from aosr.runtime import FemCompute
from aosr.search.store import SearchIdentity
from aosr.search.worker import CardTally, OwnFile, SubprocessCompute, _Active, _check_exit, _stop_all, _watch, still_running, stopped_by_us
from aosr.search.stage_one_time_limit import TimeLimitTracker


@dataclass(frozen=True)
class StageOneComputed:
    """完整第一階段結果與第二波候選自己的牆鐘秒數。"""

    job: CandidateJob
    result: StageOneResult
    seconds: float


@dataclass(frozen=True)
class StageOneTimedOut:
    """單題超過搜尋成本上限、被停掉的題（#1646）：只交回服務秒數（自己那一組最長一片＋自己），沒有結果檔。"""

    job: CandidateJob
    seconds: float


StageOneComputeFunction: TypeAlias = Callable[[Sequence[CandidateJob], int],
                                              Iterator[StageOneComputed | StageOneTimedOut]]
_clock = time.monotonic


class _StampedQueue(Queue[_Active]):
    """完成通知排進佇列那一刻記牆鐘；父行程多久之後才讀出來，不算進候選秒數。

    鍵用工作物件本身的身分（id）：行程已收掉、通知還在佇列時，pid 可能被下一個候選重用。
    """

    def __init__(self) -> None:
        super().__init__()
        self.ended: dict[int, float] = {}

    def put(self, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        self.ended[id(item)] = _clock()
        super().put(item, block, timeout)


def check_stage_one_result(result: StageOneResult, job: CandidateJob, search_id: str, identity: SearchIdentity) -> None:
    """候選出處、代號與計算快照核對；第一階段合分設定由程式指紋涵蓋。"""
    origin = ResultOrigin(kind="search_candidate", search_id=search_id, trial_number=job.trial_number)
    if result.origin != origin or result.scheme.scheme_id != job.scheme.scheme_id:
        raise ComputeFailed("結果出處或方案代號跟工作不同")
    if result.physics_identity != identity.physics_identity or result.program_fingerprint != identity.program_fingerprint:
        raise IdentityChanged(f"試算 {job.trial_number} 的物理身分或整支程式指紋跟搜尋快照不同")


class StageOneCompute:
    """組合既有子行程計算器，重用分片、啟動、監看與停止規則。"""

    def __init__(self, *, capabilities_path: Path, engine_commit: str, search_id: str, fem_root: Path,
                 identity: SearchIdentity,
                 runner: Sequence[str] = (sys.executable, "-m", "aosr.reporting.scheme_cli", "stage-one"),
                 slice_runner: Sequence[str] = (sys.executable, "-m", "aosr.reporting.scheme_cli", "fem-slice"),
                 poll_s: float = .5, lock_fd: int | None = None, search_cap_s: float | None = None,
                 fem: FemCompute | None = None, should_stop: Callable[[], bool] | None = None) -> None:
        if search_cap_s is not None and (not math.isfinite(search_cap_s) or search_cap_s <= 0):
            raise ValueError("search_cap_s 必須有限且為正數")
        self.search_cap_s = search_cap_s
        self.should_stop = should_stop
        self.identity, self.search_id = identity, search_id
        self.processes = SubprocessCompute(capabilities_path=capabilities_path, engine_commit=engine_commit,
            search_id=search_id, fem_root=fem_root, runner=runner, slice_runner=slice_runner, poll_s=poll_s, lock_fd=lock_fd,
            fem=fem, fem_stage="room_search_fem", should_stop=self._is_stopped)

    def rooms_at_once(self, rooms: int, max_workers: int) -> int:
        """決賽 ``rooms`` 間同時算幾間（#2235）。顯卡一間一片，照規定表那一段准幾支上卡；處理器一間就用滿規定的核數，一間一間來。

        這裡只說上限，不留紀錄：有存檔的那幾間不會真的算。實際同時幾片在 :meth:`stopping_on` 那一份開片時才數、才核、才記。"""
        fem = self.processes.fem
        if fem is None or fem.device != "gpu":
            return 1
        return min(rooms, self.processes._slice_workers(max_workers))

    def stopping_on(self, stop: Callable[[], bool]) -> StageOneCompute:
        """同一套設定、多看一個停止條件的另一份；原來那一份不動。這一份給好幾間分頭用，顯卡同時幾片由它合起來數。"""
        other, own = copy(self), self.should_stop
        other.should_stop = lambda: stop() or (own is not None and own())
        other.processes = copy(self.processes)
        other.processes.should_stop = other._is_stopped
        if other.processes.fem is not None and other.processes.fem.device == "gpu":
            other.processes.card_tally = CardTally(other.processes.fem_stage)
        return other

    def _is_stopped(self) -> bool:
        return self.should_stop is not None and self.should_stop()

    def _check_stop(self) -> None:
        if self._is_stopped():
            raise UserStopped()

    def _result(self, item: _Active, seconds: float) -> StageOneComputed:
        _check_exit(item, f"試算 {item.job.trial_number}")
        try:
            result = load_stage_one_result(OwnFile(item.job.result_path))
        except (OSError, ValueError) as error:
            raise ComputeFailed(f"試算 {item.job.trial_number} 結果讀回失敗：{error}") from error
        check_stage_one_result(result, item.job, self.search_id, self.identity)
        return StageOneComputed(item.job, result, seconds)

    def __call__(self, jobs: Sequence[CandidateJob],
                 max_workers: int) -> Generator[StageOneComputed | StageOneTimedOut, None, None]:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers 必須為正整數")
        if not jobs:
            return
        if any(job.trial_number is None or job.shift_name is not None for job in jobs):
            raise ValueError("第一階段搜尋只收候選試算")
        self._check_stop()
        if self.search_cap_s is not None:
            yield from self._capped(jobs, max_workers, self.search_cap_s)
            return
        parts_by_job = self.processes._parts_by_job(jobs, max_workers, should_stop=self.should_stop)
        self._check_stop()
        pending = iter(zip(jobs, parts_by_job, strict=True))
        active: list[_Active] = []
        starts: dict[int, float] = {}
        completed = _StampedQueue()
        order = Lock()
        exhausted = False
        try:
            while active or not exhausted:
                while len(active) < max_workers and not exhausted:
                    self._check_stop()
                    task = next(pending, None)
                    if task is None:
                        exhausted = True
                    else:
                        job, parts = task
                        started = _clock()
                        item = self.processes._start(job, parts)
                        active.append(item)
                        starts[id(item)] = started
                        _watch(item, completed, order)
                if not active:
                    break
                self._check_stop()
                try:
                    finished = completed.get(timeout=self.processes.poll_s)
                except Empty:
                    self._check_stop()
                    continue
                self._check_stop()
                result = self._result(finished, completed.ended.pop(id(finished)) - starts.pop(id(finished)))
                _stop_all((finished,))
                active.remove(finished)
                yield result
        finally:
            _stop_all(active)

    def _limited_parts(self, jobs: Sequence[CandidateJob], max_workers: int,
                       tracker: TimeLimitTracker) -> tuple[tuple[Path, ...] | None, ...]:
        """分片段：哪一組的分片超過上限就只停那一組（那一組的題回 ``None``），其他組照算。"""
        return self.processes._parts_or_abandoned(jobs, max_workers, observe=tracker.observe,
                                                  wake=tracker.over_cap_groups, should_stop=self.should_stop)

    def _capped(self, jobs: Sequence[CandidateJob], max_workers: int,
                cap_s: float) -> Generator[StageOneComputed | StageOneTimedOut, None, None]:
        """有上限的一批（#1646，老闆 12-04「標示說這張超時，然後就跳過就好了」）：超過上限的題只停它自己、交回
        :class:`StageOneTimedOut`，其他題照算、沒開的照開；已交回但服務秒數超過上限的同樣算超時，上限照舊。"""
        tracker = TimeLimitTracker(jobs, cap_s)
        parts = self._limited_parts(jobs, max_workers, tracker)
        self._check_stop()
        runnable: list[tuple[CandidateJob, tuple[Path, ...]]] = []
        for job, paths in zip(jobs, parts, strict=True):
            if paths is None:
                yield StageOneTimedOut(job, tracker.slice_seconds(job, _clock()))
            else:
                runnable.append((job, paths))
        self._check_stop()
        pending = iter(runnable)
        active: list[_Active] = []
        starts: dict[int, float] = {}
        completed = _StampedQueue()
        order = Lock()
        exhausted = False
        try:
            while active or not exhausted:
                while len(active) < max_workers and not exhausted:
                    self._check_stop()
                    task = next(pending, None)
                    if task is None:
                        exhausted = True
                    else:
                        started = _clock()
                        item = self.processes._start(*task)
                        active.append(item)
                        starts[id(item)] = started
                        _watch(item, completed, order)
                if not active:
                    break
                self._check_stop()
                try:
                    finished = completed.get(timeout=self.processes.poll_s)
                except Empty:
                    finished = None
                self._check_stop()
                yield from self._reap(finished, active, starts, completed, tracker)
        finally:
            _stop_all(active)

    def _reap(self, finished: _Active | None, active: list[_Active], starts: dict[int, float],
              completed: _StampedQueue, tracker: TimeLimitTracker) -> Iterator[StageOneComputed | StageOneTimedOut]:
        """收這一次讀到的那一支，再把超過上限的停掉、記成超時；已停掉的那一支晚到的完成通知只略過。"""
        if finished is not None and not any(item is finished for item in active):
            return
        over = tracker.over_cap_candidates(active, starts, completed.ended, _clock())
        if finished is not None:
            seconds = completed.ended.pop(id(finished)) - starts.pop(id(finished))
            _stop_all((finished,))
            active.remove(finished)
            if id(finished) in over:
                yield self._over(finished, over.pop(id(finished)))
            else:
                result = self._result(finished, seconds)
                tracker.accept(finished, result.seconds)
                yield result
        for item in [item for item in active if id(item) in over]:
            running = {id(item)} if still_running(item) else set()
            _stop_all((item,))
            active.remove(item)
            starts.pop(id(item))
            completed.ended.pop(id(item), None)
            # 停之前還在跑、停完是 -SIGKILL 的才是我們停的；其他的是它在我們動手前自己結束（或被外面殺掉）的。
            yield self._over(item, over[id(item)], stopped_by_us=stopped_by_us(item, running))

    @staticmethod
    def _over(item: _Active, seconds: float, *, stopped_by_us: bool = False) -> StageOneTimedOut:
        """服務秒數超過上限的那一支：自己失敗或身分改了照舊丟錯（超時不准把錯誤吞掉，審查 #1646 高 3）；
        我們停掉的、或自己算完的才記成超時，結果不收、留下的結果檔也清掉，免得日後被當成這一題的結果讀走。"""
        if not stopped_by_us and item.process.returncode != 0:
            _check_exit(item, f"試算 {item.job.trial_number}")
        item.job.result_path.unlink(missing_ok=True)
        return StageOneTimedOut(item.job, seconds)
