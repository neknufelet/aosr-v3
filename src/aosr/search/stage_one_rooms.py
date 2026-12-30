"""決賽各間分頭送算（#2235）：好幾間同時在算，每一間還是自己一次呼叫。

**不併。** 每一間各叫一次計算器，送出去的分片跟一間一間算時一樣：場景恰好相同的兩間也不會被排進同一片。
**同時幾間由計算器說。** 只有 :class:`SideBySide` 的計算器才分頭；沒說的（注入的替身、手動工具）與只准一間的（處理器），
就在呼叫端那條執行緒一間一間來。
**一間出事只記它自己。** 停止、程式換過、鍵盤中斷才停下全部：哪一間先遇到，就在它自己那條執行緒當場通知其他間，不等主執行緒
存完檔才發現；還在算的停乾淨，沒開的不再開，已經算完的照樣交回去存，再往上丟最早那個原因。
存檔與摘要只在呼叫端那條執行緒動；背後的執行緒只跑 ``run``，各碰各的檔。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from functools import partial
from threading import Event, Lock
from typing import Protocol, TypeVar, runtime_checkable

from aosr.search.run import CandidateJob, IdentityChanged, UserStopped
from aosr.search.stage_one_worker import StageOneComputed, StageOneComputeFunction, StageOneTimedOut

_Done = TypeVar("_Done")


@runtime_checkable
class SideBySide(Protocol):
    """能同時算好幾間的計算器。"""

    def rooms_at_once(self, rooms: int, max_workers: int) -> int:
        """``rooms`` 間要算，同時最多幾間；不超過這台准的上限。"""

    def stopping_on(self, stop: Callable[[], bool]) -> StageOneComputeFunction:
        """同一套設定、多看一個停止條件的另一份。"""


def run_rooms(numbers: Sequence[int], run: Callable[[int, StageOneComputeFunction], _Done],
              settle: Callable[[int, _Done | Exception], None], *, compute: StageOneComputeFunction,
              max_workers: int, check_stop: Callable[[], None]) -> None:
    """每一間跑一次 ``run``，算完一間交給 ``settle`` 一間（沒算成就交那個錯）；開下一間之前與全部算完之後各看一次停止。"""
    if numbers and isinstance(compute, SideBySide) and (at_once := compute.rooms_at_once(len(numbers), max_workers)) > 1:
        _side_by_side(numbers, run, settle, compute=compute, at_once=at_once, max_workers=max_workers, check_stop=check_stop)
    else:
        for number in numbers:
            check_stop()
            settle(number, _outcome(partial(run, number, compute)))
    check_stop()


class _Halt:
    """全部停下的訊號與最早的原因。開下一間與發訊號搶同一把鎖：訊號發出之後，一間都不會再開。"""

    def __init__(self) -> None:
        self.opening = Lock()
        self.first: BaseException | None = None
        self._called = Event()

    def called(self) -> bool:
        return self._called.is_set()

    def call(self, error: BaseException) -> BaseException:
        """記下原因、通知其他間；已經有人先喊過就留先前那個。回最早的原因。"""
        with self.opening:
            if self.first is None:
                self.first = error
            self._called.set()
            return self.first


def _side_by_side(numbers: Sequence[int], run: Callable[[int, StageOneComputeFunction], _Done],
                  settle: Callable[[int, _Done | Exception], None], *, compute: SideBySide, at_once: int,
                  max_workers: int, check_stop: Callable[[], None]) -> None:
    halt = _Halt()
    each = compute.stopping_on(halt.called)
    share = max(1, max_workers // at_once)  # 同時幾間就分幾份，合起來開的子行程不超過原本准的

    def limited(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed | StageOneTimedOut]:
        return each(jobs, min(workers, share))

    def one(number: int) -> _Done:
        try:
            if halt.called():
                raise UserStopped()  # 排進去了還沒開始就被喊停
            return run(number, limited)
        except BaseException as error:
            if isinstance(error, (UserStopped, IdentityChanged)) or not isinstance(error, Exception):
                halt.call(error)  # 其他的是這一間自己沒算成，別間照算
            raise

    waiting, running = iter(numbers), dict[Future[_Done], int]()
    with ThreadPoolExecutor(max_workers=at_once, thread_name_prefix="finalist") as pool:
        try:
            while True:
                while len(running) < at_once and (number := next(waiting, None)) is not None:
                    check_stop()
                    with halt.opening:
                        if halt.first is not None:
                            raise halt.first
                        running[pool.submit(one, number)] = number
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in [item for item in running if item in done]:
                    number, found = running.pop(future), _outcome(future.result)
                    settle(number, found)
        except BaseException as error:
            first = halt.call(error)
            wait(running)
            for future, number in running.items():
                if future.exception() is None:
                    settle(number, future.result())
            if first is error or not isinstance(error, Exception):
                raise
            raise first  # 主執行緒先讀到的可能是被連帶停下的那一間


def _outcome(call: Callable[[], _Done]) -> _Done | Exception:
    """停止、程式換過與鍵盤中斷照舊往外丟；其他錯是那一間自己沒算成。"""
    try:
        return call()
    except (UserStopped, IdentityChanged):
        raise
    except Exception as error:
        return error
