"""產品計算：先共用有限元素分片，再每個候選獨立子行程，完成一個交回一個。

沒有退回機制：失敗就報錯，不重試、不換解法。單緒與網頁一致，避免數值庫
依執行緒數改變最後一位。停止整個行程群組，讓工作派生的子行程也一起停止。
父行程的通知執行緒只等待退出、不求解；完成通知排隊，呼叫端暫停讀取也不打亂順序。
結果檔 timings 與帳本秒數只記第二波候選子行程自己的時間；共用有限元素時間不分攤、不平均。
兩波中間補一次房間預備（#1974）：只看房間與材料的那一段，同一次搜尋只算一次、存檔給後面的候選唯讀；它的時間一樣不分攤。
"""

from __future__ import annotations

import errno
import io
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from typing import TYPE_CHECKING, BinaryIO, IO, Literal, TypeVar, overload
from uuid import uuid4

from aosr.config.compute_devices import ActualCompute, checked_compute, checked_reflections, stage_gpu_processes
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.reporting.result import ResultOrigin, SchemeResult
from aosr.reporting.room_prep_name import room_prep_name
from aosr.reporting.scheme_cli import PROGRAM_CHANGED_EXIT, PROGRAM_CHANGED_MARKER
from aosr.reporting.fem_devices import FemStage, checked_fem_compute
from aosr.runtime import FemCompute, child_process_env, inherited_jax_cache_dir
from aosr.search.run import CandidateJob, ComputedCandidate, ComputeFailed, IdentityChanged, UserStopped
from aosr.search.store import JSON_SUFFIX, SearchIdentity, SearchStore, reject_linked_room_prep

_clock = time.monotonic
_WORKER_THREADS = 1
_PATH_REPLACE = Path.replace


@dataclass
class _Active:
    job: CandidateJob
    process: subprocess.Popen[bytes]
    stderr_path: Path
    watcher: Thread | None = None
    lock: Lock = field(default_factory=Lock)


@dataclass
class _Slice:
    slice_index: int
    process: subprocess.Popen[bytes]
    stderr_path: Path
    watcher: Thread | None = None
    lock: Lock = field(default_factory=Lock)
    started: float | None = None
    ended: float | None = None
    lock_wait_path: Path | None = None

    def lock_wait_s(self, until: float) -> float:
        """只扣子行程真正等鎖的區間；沒有等鎖檔就沒有等待，壞 JSON 直接報錯。"""
        if self.lock_wait_path is None:
            return 0.0
        try:
            record: dict[str, float] = json.loads(self.lock_wait_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0.0
        # 父行程的快照時間可能早於子行程寫下的拿鎖時間：等待終點截在 until，不扣未來的等待。
        return max(0.0, min(record.get("acquired", until), until) - record["waiting_since"])


class _SliceStampedQueue(Queue[_Slice]):
    """只有搜尋成本觀測路徑使用，完成通知入列時凍結分片耗時。"""

    def put(self, item: _Slice, block: bool = True, timeout: float | None = None) -> None:
        item.ended = _clock()
        super().put(item, block, timeout)


def _raise_if_stopped(should_stop: Callable[[], bool] | None) -> None:
    if should_stop is not None and should_stop():
        raise UserStopped()


_Process = TypeVar("_Process", _Active, _Slice)


def _kill_new_process(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def _kill_group(item: _Active | _Slice) -> None:
    """還沒收掉的首領才送訊號（呼叫端拿著 item.lock）：沒收掉時編號一定還是它的（活著或殭屍），
    收掉之後編號可能已經給了別的行程，再殺整群會殺錯（#689）。"""
    if item.process.returncode is not None:
        return
    try:
        os.killpg(item.process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _notify_finished(item: _Process, completed: Queue[_Process], order: Lock) -> None:
    """持續接收完成通知；不能等呼叫端讀下一筆時才猜退出先後。

    只等不收（WNOWAIT），先殺整群（派生行程不留）再收首領，收完才通知。同一批共用 order：
    收掉與排進佇列在同一段鎖裡，先收掉的一定先排，別的首領看見它收掉之後才結束，也排不到它前面。
    """
    try:
        os.waitid(os.P_PID, item.process.pid, os.WEXITED | os.WNOWAIT)
    except ChildProcessError:
        pass  # 已經被 _stop_all 收掉。
    with order:
        with item.lock:
            _kill_group(item)
            item.process.wait()
        completed.put(item)


def _stop_all(active: Sequence[_Active | _Slice]) -> None:
    """即使群組首領已結束仍殺整群，避免派生行程在錯誤或關閉後繼續計算；已經收掉的不再送訊號。"""
    for item in active:
        with item.lock:
            _kill_group(item)
    for item in active:
        with item.lock:
            item.process.wait()
        if item.watcher is not None:
            item.watcher.join()


def _watch(item: _Process, completed: Queue[_Process], order: Lock) -> None:
    item.watcher = Thread(target=_notify_finished, args=(item, completed, order), daemon=True)
    item.watcher.start()


def _settle(finished: _Slice, active: list[_Slice], label: str = "分片") -> None:
    """收一片分片（或一份房間預備）：失敗就先停掉整批還活著的再丟錯；成功就收乾淨、移出名單。"""
    if finished.process.returncode != 0:
        _stop_all(active)
        _check_exit(finished, f"{label} {finished.slice_index}")
    _stop_all((finished,))
    active.remove(finished)


def _check_exit(item: _Active | _Slice, label: str) -> None:
    code = item.process.returncode
    if code == 0:
        return
    stderr = item.stderr_path.read_text(encoding="utf-8", errors="replace")
    message = f"{label} 離開碼 {code}：" + "\n".join(stderr.splitlines()[-8:])
    if code == PROGRAM_CHANGED_EXIT and PROGRAM_CHANGED_MARKER in stderr.splitlines():
        raise IdentityChanged(message)
    raise ComputeFailed(message)


def _keep_room_prep_logs(work: Path, targets: Sequence[Path]) -> None:
    """錯誤紀錄換名到預備檔旁邊：換掉的是那個名字本身，就算它是符號連結也不會寫到連結指的地方。
    搬不過去只明講，不蓋掉正在往外丟的錯。"""
    for target in targets:
        log = SearchStore.stderr_path_for(target)
        try:
            (work / log.name).replace(log)
        except FileNotFoundError:
            continue  # 這一份還沒開跑，沒有紀錄。
        except OSError as error:
            sys.stderr.write(f"房間預備的錯誤紀錄沒留下來：{log.name}：{error}\n")


def still_running(item: _Active | _Slice) -> bool:
    """這一支此刻還在跑嗎：不收屍地偷看（WNOWAIT）；已經結束或已被收屍都算不在跑。"""
    if item.process.returncode is not None:
        return False
    try:
        return os.waitid(os.P_PID, item.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:
        return False


def stopped_by_us(item: _Active | _Slice, running: Collection[int]) -> bool:
    """是不是我們停掉的：停之前還在跑，停完離開碼是 -SIGKILL（只看離開碼分不出外面用 SIGKILL 殺的，審查 #1646）。"""
    return id(item) in running and item.process.returncode == -signal.SIGKILL


@dataclass
class _SliceRun:
    """一次分片的活名單，加上 #1646 的「放棄超過上限的組」：``wake`` 回哪幾組（場景鍵）就停掉那幾組。"""

    wake: Callable[[float], Collection[str]] | None
    active: list[_Slice] = field(default_factory=list)
    owner: dict[int, str] = field(default_factory=dict)
    abandoned: set[str] = field(default_factory=set)

    def add(self, item: _Slice, key: str) -> None:
        self.active.append(item)
        self.owner[id(item)] = key

    def woke(self) -> None:
        if self.wake is None:
            return
        fresh = set(self.wake(_clock())) - self.abandoned
        if not fresh:
            return
        self.abandoned.update(fresh)
        doomed = [item for item in self.active if self.owner[id(item)] in fresh]
        running = {id(item) for item in doomed if still_running(item)}
        _stop_all(doomed)
        for item in doomed:
            self.active.remove(item)
        # 停之前還在跑、停完離開碼是 -SIGKILL 的才是我們停的；其他非零的是在我們動手前自己結束（或被外面殺掉）的，
        # 照舊丟錯，不能跟著整組當成超時放棄（審查 #1646 高 2）。
        for item in doomed:
            if not stopped_by_us(item, running) and item.process.returncode != 0:
                _check_exit(item, f"分片 {item.slice_index}")

    def settle(self, finished: _Slice) -> None:
        """醒一次再收這一片；那一組已經放棄就只略過（停掉時已收乾淨、移出名單）。"""
        self.woke()
        if self.owner[id(finished)] not in self.abandoned:
            _settle(finished, self.active)

    def drain(self, completed: Queue[_Slice]) -> None:
        """開下一片之前先收完已排隊的完成通知；已經失敗就丟錯、不再開新的一片。"""
        while True:
            try:
                finished = completed.get_nowait()
            except Empty:
                self.woke()
                return
            self.settle(finished)


class CardTally:
    """幾個呼叫端分頭送片上同一張卡時，合起來真的開著幾片（#2235）；上限仍由規定表說。

    開一片之前先數還活著的，加上這一片照規定表核，超過就不開。記的是另一個數：這一片開起來之後再數一次，
    比先前都多才記一行；開檔那段時間別片剛好算完，就不算同時。沒開片就沒有紀錄。算好的片（合分那一段）不上卡，不算在內。
    """

    def __init__(self, stage: FemStage) -> None:
        self.stage: FemStage = stage
        self.most = 0
        self._lock = Lock()
        self._slices: list[_Slice] = []

    @contextmanager
    def opening(self) -> Iterator[Callable[[_Slice], None]]:
        """開一片：進來時核過才放行，開好把那一片交回來登記。一次只准一片在開，數到的才不會是舊的。
        沒交回來（沒開成、忘了登記）或中途出錯就沒有紀錄；多交一片當場報錯，它沒核過上限。"""
        with self._lock:
            self._slices = [item for item in self._slices if still_running(item)]
            checked_compute(self.stage, ActualCompute("gpu", len(self._slices) + 1, 1))
            earlier = tuple(self._slices)

            def add(item: _Slice) -> None:
                if len(self._slices) > len(earlier):
                    raise RuntimeError("開一片一次只核一片，不能多登記")
                self._slices.append(item)

            yield add
            if len(self._slices) == len(earlier):
                return
            alive = 1 + sum(still_running(item) for item in earlier)  # 這一片開起來了，先前的還活著才是真的同時
            if alive > self.most:
                self.most = alive
                checked_fem_compute(self.stage, device="gpu", processes=alive, threads_per_process=1, chosen_cpu=False)


def _own_place(path: Path) -> Path:
    """絕對路徑，但檔名那一格不跟連結走：換名寫入時換掉的是這個名字本身，不會寫到連結指的那個檔。
    上層資料夾照舊解析（搜尋資料夾可以是使用者放的連結）。"""
    return path.parent.resolve() / path.name


def _open_log(path: Path) -> BinaryIO:
    """開子行程的錯誤紀錄：先開、看過開到的是哪一份，才清空它。從頭到尾不刪檔名，所以什麼時候換進來的檔都還在。

    開檔時不清空，由系統當場擋下符號連結與唯讀檔；開好之後看的、清的都是手上這一份。
    開到的跟別的檔名共用內容（硬連結）、不是一般檔案，或檔名剛被換掉，一個位元組都不動，照實報錯。"""
    try:
        # O_NONBLOCK：同名的是管道也不會卡在這裡等人來讀；對一般檔案沒有作用。
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o666)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ComputeFailed(f"錯誤紀錄「{path.name}」是連結，可能蓋掉別的檔，不寫") from error
        raise
    try:
        found = os.fstat(descriptor)
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1:
            raise ComputeFailed(f"錯誤紀錄「{path.name}」跟別的檔共用同一份內容，或不是一般檔案，不寫")
        # 只剩一個名字，也可能是原本共用、這邊的名字剛被換走（或換走又連回來）：剩下那個名字是別席的，清了就清掉它的結果。
        current = path.lstat()
        if not os.path.samestat(found, current) or current.st_nlink != 1:
            raise ComputeFailed(f"錯誤紀錄「{path.name}」剛被換成別的檔或連到別處，不寫")
        os.ftruncate(descriptor, 0)
        return os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)
        raise


_OPEN_FLAGS = {"r": os.O_RDONLY, "r+": os.O_RDWR, "w": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
               "a": os.O_WRONLY | os.O_CREAT | os.O_APPEND, "x": os.O_WRONLY | os.O_CREAT | os.O_EXCL}


class OwnFile(Path):
    """打開時由系統當場拒絕符號連結的檔名（``OSError``，``ELOOP``）：先看是不是連結再開，中間被換掉就擋不住。

    ``read_text``、``write_text``、``open`` 照舊用。只管檔名那一格，上層資料夾照舊可以是連結；從它推出來的別的路徑是普通路徑。"""

    if not TYPE_CHECKING:  # 呼叫的樣子跟 Path 完全一樣，型別不重抄一遍
        def with_segments(self, *pathsegments):
            return Path(*pathsegments)

        def open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
            kind = mode.replace("b", "").replace("t", "")
            if kind not in _OPEN_FLAGS:
                raise ValueError(f"認不得的開檔模式：{mode}")
            descriptor = os.open(self, _OPEN_FLAGS[kind] | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)
            try:
                return os.fdopen(descriptor, mode, buffering, encoding, errors, newline)
            except BaseException:
                os.close(descriptor)
                raise


def _snapshot_existing(path: Path) -> tuple[Path | None, bytes | None]:
    """換名前保留既有正式方案檔的同目錄硬連結（失敗時改留原位元組），讓換名後查到停止時能原狀還原。"""
    backup = path.parent / f".{path.name}.{uuid4().hex}.bak"
    try:
        os.link(path, backup)
        return backup, None
    except FileNotFoundError:
        return None, None
    except OSError:
        try:
            return None, path.read_bytes()
        except FileNotFoundError:
            return None, None


def _restore_scheme(path: Path, backup: Path | None, previous_bytes: bytes | None) -> None:
    """換名後若才看到停止記號，還原既有正式檔（原 inode）或刪掉剛換上的新檔。"""
    if backup is not None:
        _PATH_REPLACE(backup, path)
        return
    if previous_bytes is not None:
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".restore", dir=path.parent)
        restore_temp = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(previous_bytes)
            _PATH_REPLACE(restore_temp, path)
        finally:
            restore_temp.unlink(missing_ok=True)
        return
    path.unlink(missing_ok=True)


class _StagedSchemePath(Path):
    """讓 Path.write_text 掛鉤看到目標方案路徑，實際開啟並寫入同目錄暫存檔而不截斷原檔。"""

    temporary: Path | None = None

    @overload
    def open(
        self,
        mode: Literal[
            "r+", "+r", "rt+", "r+t", "+rt", "tr+", "t+r", "+tr",
            "w+", "+w", "wt+", "w+t", "+wt", "tw+", "t+w", "+tw",
            "a+", "+a", "at+", "a+t", "+at", "ta+", "t+a", "+ta",
            "x+", "+x", "xt+", "x+t", "+xt", "tx+", "t+x", "+tx",
            "w", "wt", "tw", "a", "at", "ta", "x", "xt", "tx",
            "r", "rt", "tr", "U", "rU", "Ur", "rtU", "rUt", "Urt", "trU", "tUr", "Utr",
        ] = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> io.TextIOWrapper: ...

    @overload
    def open(
        self,
        mode: Literal[
            "rb+", "r+b", "+rb", "br+", "b+r", "+br",
            "wb+", "w+b", "+wb", "bw+", "b+w", "+bw",
            "ab+", "a+b", "+ab", "ba+", "b+a", "+ba",
            "xb+", "x+b", "+xb", "bx+", "b+x", "+bx",
            "rb", "br", "rbU", "rUb", "Urb", "brU", "bUr", "Ubr",
            "wb", "bw", "ab", "ba", "xb", "bx",
        ],
        buffering: Literal[0],
        encoding: None = None,
        errors: None = None,
        newline: None = None,
    ) -> io.FileIO: ...

    @overload
    def open(
        self,
        mode: Literal[
            "rb+", "r+b", "+rb", "br+", "b+r", "+br",
            "wb+", "w+b", "+wb", "bw+", "b+w", "+bw",
            "ab+", "a+b", "+ab", "ba+", "b+a", "+ba",
            "xb+", "x+b", "+xb", "bx+", "b+x", "+bx",
        ],
        buffering: Literal[-1, 1] = -1,
        encoding: None = None,
        errors: None = None,
        newline: None = None,
    ) -> io.BufferedRandom: ...

    @overload
    def open(
        self,
        mode: Literal["wb", "bw", "ab", "ba", "xb", "bx"],
        buffering: Literal[-1, 1] = -1,
        encoding: None = None,
        errors: None = None,
        newline: None = None,
    ) -> io.BufferedWriter: ...

    @overload
    def open(
        self,
        mode: Literal["rb", "br", "rbU", "rUb", "Urb", "brU", "bUr", "Ubr"],
        buffering: Literal[-1, 1] = -1,
        encoding: None = None,
        errors: None = None,
        newline: None = None,
    ) -> io.BufferedReader: ...

    @overload
    def open(
        self,
        mode: Literal[
            "rb+", "r+b", "+rb", "br+", "b+r", "+br",
            "wb+", "w+b", "+wb", "bw+", "b+w", "+bw",
            "ab+", "a+b", "+ab", "ba+", "b+a", "+ba",
            "xb+", "x+b", "+xb", "bx+", "b+x", "+bx",
            "rb", "br", "rbU", "rUb", "Urb", "brU", "bUr", "Ubr",
            "wb", "bw", "ab", "ba", "xb", "bx",
        ],
        buffering: int = -1,
        encoding: None = None,
        errors: None = None,
        newline: None = None,
    ) -> BinaryIO: ...

    @overload
    def open(
        self,
        mode: str,
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]: ...

    def open(
        self,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{self.name}.", suffix=".tmp", dir=self.parent)
        self.temporary = Path(temp_name)
        try:
            stream = os.fdopen(descriptor, mode, buffering=buffering, encoding=encoding, errors=errors, newline=newline)
        except BaseException:
            os.close(descriptor)
            raise
        if not isinstance(stream, io.TextIOWrapper):
            stream.close()
            raise ValueError(f"暫存方案檔只支援文字模式：{mode}")
        return stream


class SubprocessCompute:
    """兩波計算介面；取樣、帳本與排名都由呼叫端負責。

    交回的 seconds 僅是第二波結果檔 timings.total_s，共用分片時間不算入候選秒數。
    """

    def __init__(self, *, capabilities_path: Path, engine_commit: str, search_id: str, fem_root: Path,
                 runner: Sequence[str] = (sys.executable, "-m", "aosr.reporting.scheme_cli", "run"),
                 slice_runner: Sequence[str] = (sys.executable, "-m", "aosr.reporting.scheme_cli", "fem-slice"),
                 poll_s: float = 0.5, lock_fd: int | None = None, fem: FemCompute | None = None,
                 fem_stage: FemStage = "placement_search_fem",
                 should_stop: Callable[[], bool] | None = None,
                 room_prep_root: Path | None = None, physics_identity: str | None = None,
                 room_prep_runner: Sequence[str] = (sys.executable, "-m", "aosr.reporting.scheme_cli", "room-prep")) -> None:
        if room_prep_root is not None and physics_identity is None:
            raise ValueError("共用房間預備要給搜尋快照的物理身分")
        if not math.isfinite(poll_s) or poll_s <= 0:
            raise ValueError("poll_s 必須有限且為正數")
        # 低頻有限元素裝置（#1639）：不給是舊排版（分片數＝同時工作數、子行程單緒處理器），只留給考卷與手動命令列。
        # 給了就照它排：顯卡每組場景一片、同時只開一支；處理器每組切 cpu_cores 片、同時最多 cpu_cores 支、每支單緒。
        self.fem = fem
        self.fem_stage: FemStage = fem_stage
        self.capabilities_path = capabilities_path
        self.engine_commit = engine_commit
        self.search_id = search_id
        self.fem_root = fem_root
        self.runner = tuple(runner)
        self.slice_runner = tuple(slice_runner)
        self.poll_s = poll_s
        self.lock_fd = lock_fd
        self.should_stop = should_stop
        # 同一次搜尋共用的房間預備放這裡（#1974）；不給就每個候選各算各的。
        self.room_prep_root = room_prep_root
        self.physics_identity = physics_identity
        self.room_prep_runner = tuple(room_prep_runner)
        # 幾個執行緒共用這一份、分頭送片時才給（#2235）；不給就是一個呼叫端自己開、自己報。
        self.card_tally: CardTally | None = None

    def _child_fem(self) -> FemCompute | None:
        """每支子行程拿到的裝置設定：顯卡照原樣；處理器每支一核（同時開幾支由父行程排）。"""
        if self.fem is None or self.fem.device == "gpu":
            return self.fem
        return FemCompute("cpu", 1)

    def _slice_count(self, frequencies: int, max_workers: int) -> int:
        """一組場景切幾片：顯卡整條軸一片（一支行程算完，不讓好幾支搶一張卡）；處理器照核心數。"""
        if self.fem is None:
            return min(max_workers, frequencies)
        return 1 if self.fem.device == "gpu" else min(self.fem.cpu_cores, frequencies)

    def _slice_workers(self, max_workers: int) -> int:
        """分片同時最多開幾支：顯卡照規定表那一段准幾支上卡（沒寫是一支）；處理器照核心數。"""
        if self.fem is None:
            return max_workers
        return min(max_workers, self._card_processes()) if self.fem.device == "gpu" else self.fem.cpu_cores

    def _card_processes(self) -> int:
        """顯卡這一段同時准幾支上卡（規定表 gpu_processes，#1672）。"""
        return stage_gpu_processes(self.fem_stage)

    def _child_env(self) -> dict[str, str]:
        env = child_process_env(threads=_WORKER_THREADS, fem=self._child_fem(),
                                jax_cache_dir=inherited_jax_cache_dir())
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = visible
        return env

    def _spawn(self, command: Sequence[str], stderr_path: Path) -> subprocess.Popen[bytes]:
        env = self._child_env()
        if self.fem is not None and self.fem.device == "gpu":
            env["AOSR_FEM_LOCK_WAIT_PATH"] = str(_own_place(stderr_path.with_suffix(".gpu-wait")))
        _raise_if_stopped(self.should_stop)
        with _open_log(stderr_path) as stderr:
            _raise_if_stopped(self.should_stop)
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stderr,
                                       env=env, start_new_session=True,
                                       pass_fds=() if self.lock_fd is None else (self.lock_fd,),
                                       cwd=Path(__file__).resolve().parents[3])
        try:
            _raise_if_stopped(self.should_stop)
        except BaseException:
            _kill_new_process(process)
            raise
        return process

    def _write_scheme(self, path: Path, job: CandidateJob) -> None:
        payload = job.scheme.model_dump_json() + "\n"
        _raise_if_stopped(self.should_stop)
        staged = _StagedSchemePath(path)
        backup: Path | None = None
        try:
            staged.write_text(payload, encoding="utf-8")
            _raise_if_stopped(self.should_stop)
            temporary = staged.temporary
            if temporary is None:
                raise RuntimeError(f"寫入方案暫存檔未建立：{path}")
            backup, previous_bytes = _snapshot_existing(path)
            _raise_if_stopped(self.should_stop)
            temporary.replace(path)
            if self.should_stop is not None and self.should_stop():
                _restore_scheme(path, backup, previous_bytes)
                raise UserStopped()
        finally:
            if staged.temporary is not None:
                staged.temporary.unlink(missing_ok=True)
            if backup is not None:
                backup.unlink(missing_ok=True)

    def _start(self, job: CandidateJob, parts: Sequence[Path] = (), room_prep: Path | None = None) -> _Active:
        _raise_if_stopped(self.should_stop)
        # 子行程的工作目錄是 repo 根，相對路徑在那裡會指到別處，一律先轉成絕對路徑。
        result_path = _own_place(job.result_path)
        scheme_path = SearchStore.scheme_path_for(result_path)
        stderr_path = SearchStore.stderr_path_for(result_path)
        self._write_scheme(scheme_path, job)
        command = [*self.runner, str(scheme_path), "--out", str(result_path),
                   "--engine-commit", self.engine_commit, "--search-id", self.search_id,
                   "--capabilities", str(self.capabilities_path.resolve())]
        if job.trial_number is not None:
            command.extend(("--trial-number", str(job.trial_number)))
        if job.shift_name is not None:
            command.extend(("--placement-shift", job.shift_name))
        if parts:
            command.extend(("--fem-parts", *(str(path) for path in parts)))
        if room_prep is not None:
            command.extend(("--room-prep", str(room_prep)))
        _raise_if_stopped(self.should_stop)
        process = self._spawn(command, stderr_path)
        return _Active(job, process, stderr_path)

    def _slices(self, jobs: Sequence[CandidateJob], max_workers: int) -> tuple[Path, ...]:
        """保留單組分片介面；混合場景須用按候選對齊的介面，不能誤拿別組分片。"""
        if any(job.scheme.scene.model_dump_json() != jobs[0].scheme.scene.model_dump_json() for job in jobs):
            raise ValueError("_slices 只收同一場景")
        return self._parts_by_job(jobs, max_workers)[0]

    def _slice_commands(self, jobs: Sequence[CandidateJob], max_workers: int
                        ) -> tuple[tuple[Path, ...], tuple[tuple[str, ...], ...]]:
        """為一組場景寫方案並規劃命令；版面、軸預設與分片公式沿用單組行為。"""
        schemes = tuple(SearchStore.scheme_path_for(_own_place(job.result_path)) for job in jobs)
        for job, path in zip(jobs, schemes, strict=True):
            _raise_if_stopped(self.should_stop)
            self._write_scheme(path, job)
        _raise_if_stopped(self.should_stop)
        axis = jobs[0].scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH
        count = self._slice_count(len(low_frequency_axis_frequencies(axis)[0]), max_workers)
        self.fem_root.mkdir(parents=True, exist_ok=True)
        batch = self.fem_root.resolve() / uuid4().hex
        batch.mkdir()
        parts = tuple(batch / f"slice-{index}{JSON_SUFFIX}" for index in range(count))
        commands = tuple((*self.slice_runner, *(str(path) for path in schemes),
                          "--slice", str(index), "--slices", str(count), "--out", str(part),
                          "--capabilities", str(self.capabilities_path.resolve()),
                          "--engine-commit", self.engine_commit, *self._gpu_slots_arguments())
                         for index, part in enumerate(parts))
        return parts, commands

    def _gpu_slots_arguments(self) -> tuple[str, ...]:
        """顯卡准好幾支同時上卡時，告訴分片子行程有幾個位子（它照這個挑自己的顯卡鎖，#1672）；一個位子不寫，命令跟以前一樣。"""
        if self.fem is None or self.fem.device != "gpu" or self._card_processes() == 1:
            return ()
        return ("--gpu-slots", str(self._card_processes()))

    def _plan_parts(self, jobs: Sequence[CandidateJob], max_workers: int,
                    observe: Callable[[Sequence[CandidateJob], int, _Slice | None], None] | None,
                    *, should_stop: Callable[[], bool] | None = None,
                    ) -> tuple[tuple[tuple[Path, ...], ...], dict[str, tuple[Path, ...]],
                               list[tuple[int, Path, tuple[str, ...], list[CandidateJob]]]]:
        """沿用場景位元組分組與指令順序；觀測者另收到每組的完整題號與片數。

        與候選對齊的路徑用規劃時那一次序列化的鍵查，不在分片跑完後重新序列化場景。
        """
        stop_check = self.should_stop if should_stop is None else should_stop
        keys = tuple(job.scheme.scene.model_dump_json() for job in jobs)
        groups: dict[str, list[CandidateJob]] = {}
        for key, job in zip(keys, jobs, strict=True):
            groups.setdefault(key, []).append(job)
        parts_by_key: dict[str, tuple[Path, ...]] = {}
        commands: list[tuple[int, Path, tuple[str, ...], list[CandidateJob]]] = []
        for key, group in groups.items():
            _raise_if_stopped(stop_check)
            parts, group_commands = self._slice_commands(group, max_workers)
            parts_by_key[key] = parts
            if observe is not None:
                observe(group, len(parts), None)
            commands.extend((index, part, command, group) for index, (part, command)
                            in enumerate(zip(parts, group_commands, strict=True)))
        return tuple(parts_by_key[key] for key in keys), parts_by_key, commands

    def _parts_by_job(self, jobs: Sequence[CandidateJob], max_workers: int, *,
                      observe: Callable[[Sequence[CandidateJob], int, _Slice | None], None] | None = None,
                      should_stop: Callable[[], bool] | None = None,
                      ) -> tuple[tuple[Path, ...], ...]:
        """按場景序列化位元組分組，所有分片成功、整群收乾淨後回傳與候選對齊的路徑。

        場景鍵比有限元素鍵細：散射、反射階數、軸未給與明寫預設均會分組，只會多算。
        搜尋層不重建有限元素鍵；若將來場景鍵變粗，分片子行程原有的核鍵拒收仍會報錯。
        組照首次出現、組內照分片序共用一條佇列，同時活著的分片不超過 max_workers。
        """
        by_job = self._parts_or_abandoned(jobs, max_workers, observe=observe, should_stop=should_stop)
        parts = tuple(item for item in by_job if item is not None)
        if len(parts) != len(by_job):
            raise RuntimeError("沒有上限的分片不應該有被放棄的組")
        return parts

    def _launch_slice(self, index: int, part: Path, command: Sequence[str], group: Sequence[CandidateJob],
                      key: str, group_slices: int, run: _SliceRun, completed: Queue[_Slice], order: Lock,
                      observe: Callable[[Sequence[CandidateJob], int, _Slice | None], None] | None,
                      stop_check: Callable[[], bool] | None) -> None:
        stderr_path = SearchStore.stderr_path_for(part)
        started = _clock() if observe is not None else None
        with nullcontext() if self.card_tally is None else self.card_tally.opening() as opened:
            _raise_if_stopped(stop_check)
            process = self._spawn(command, stderr_path)
            try:
                _raise_if_stopped(stop_check)
            except BaseException:
                _kill_new_process(process)
                raise
            item = _Slice(index, process, stderr_path)
            run.add(item, key)  # 先進收場名單，後面登記或寫紀錄出錯也收得掉
            if opened is not None:
                opened(item)
        item.started = started
        if observe is not None and self.fem is not None and self.fem.device == "gpu":
            item.lock_wait_path = stderr_path.with_suffix(".gpu-wait")
        if observe is not None:
            observe(group, group_slices, item)
        _watch(item, completed, order)

    def _parts_or_abandoned(self, jobs: Sequence[CandidateJob], max_workers: int, *,
                            observe: Callable[[Sequence[CandidateJob], int, _Slice | None], None] | None = None,
                            wake: Callable[[float], Collection[str]] | None = None,
                            should_stop: Callable[[], bool] | None = None,
                            ) -> tuple[tuple[Path, ...] | None, ...]:
        """同 :meth:`_parts_by_job`；另收 ``wake``：每次醒來問它哪幾組（場景鍵）超過上限，那幾組的分片當場停掉、
        還沒開的不開，那幾組的候選回 ``None``（#1646 單題超時跳過），其他組照算。被停掉的分片離開碼非零，不當成失敗。
        """
        stop_check = self.should_stop if should_stop is None else should_stop
        _raise_if_stopped(stop_check)
        by_job, parts_by_key, commands = self._plan_parts(jobs, max_workers, observe, should_stop=stop_check)
        keys = tuple(job.scheme.scene.model_dump_json() for job in jobs)
        limit = self._slice_workers(max_workers)
        if self.fem is not None and self.card_tally is None:
            # 開分片的是這一層，排版由這一層報（#1639）：同時活著的分片數 × 每支緒數。幾個呼叫端分頭送時改由 card_tally 照實數。
            checked_fem_compute(self.fem_stage, device=self.fem.device, processes=min(limit, len(commands)),
                                threads_per_process=1, chosen_cpu=self.fem.device == "cpu")
        pending = iter(commands)
        run = _SliceRun(wake)
        completed: Queue[_Slice] = Queue() if observe is None else _SliceStampedQueue()
        order = Lock()
        exhausted = False
        try:
            while run.active or not exhausted:
                while len(run.active) < limit and not exhausted:
                    _raise_if_stopped(stop_check)
                    run.drain(completed)
                    task = next(pending, None)
                    if task is None:
                        exhausted = True
                        continue
                    index, part, command, group = task
                    key = group[0].scheme.scene.model_dump_json()
                    if key in run.abandoned:
                        continue
                    self._launch_slice(index, part, command, group, key, len(parts_by_key[key]),
                                       run, completed, order, observe, stop_check)
                if not run.active:
                    break
                _raise_if_stopped(stop_check)
                try:
                    finished = completed.get(timeout=self.poll_s)
                except Empty:
                    _raise_if_stopped(stop_check)
                    run.woke()
                    continue
                _raise_if_stopped(stop_check)
                run.settle(finished)
            _raise_if_stopped(stop_check)
            return tuple(None if key in run.abandoned else parts for key, parts in zip(keys, by_job, strict=True))
        finally:
            _stop_all(run.active)

    def _room_preps_by_job(self, jobs: Sequence[CandidateJob], max_workers: int) -> tuple[Path | None, ...]:
        """每個候選要讀哪一份房間預備（#1974）：同一間房、同一組材料與家具規格是同一個檔，這次搜尋裡只算一次。

        已經有的檔直接用，內容由候選子行程核（壞檔照實報錯，不在這裡重算取代）；沒有的各開一支子行程算。
        呼叫端要先拿著搜尋資料夾的排他鎖（正式命令列已經持鎖）；沒拿鎖就同時呼叫，同一份會各算一次，但不會留下半份檔。
        """
        root, identity = self.room_prep_root, self.physics_identity
        if root is None or identity is None:
            return tuple(None for _ in jobs)
        reject_linked_room_prep(root)
        paths = tuple(root.resolve() / room_prep_name(job.scheme, identity) for job in jobs)
        missing: dict[Path, CandidateJob] = {}
        for path, job in zip(paths, jobs, strict=True):
            if not path.exists():
                missing.setdefault(path, job)
        if missing:
            self._solve_room_preps(root.resolve(), missing, identity, max_workers)
        return paths

    def _solve_room_preps(self, root: Path, missing: dict[Path, CandidateJob], identity: str, max_workers: int) -> None:
        """子行程（連同錯誤紀錄）只寫進這一輪自己新建的工作資料夾，成功收乾淨後才換成正式檔名；停止或失敗時整個工作資料夾清掉，
        不留半份。錯誤紀錄要等 _settle 讀完才搬去正式位置，成功、失敗、停止都搬。"""
        _raise_if_stopped(self.should_stop)
        work = root / f"work-{uuid4().hex}"
        work.mkdir(parents=True)
        targets = tuple(missing)
        active: list[_Slice] = []
        completed: Queue[_Slice] = Queue()
        order = Lock()
        started = 0
        try:
            while active or started < len(targets):
                while len(active) < max_workers and started < len(targets):
                    item = self._start_room_prep(started, targets[started], missing[targets[started]], work, identity)
                    started += 1
                    active.append(item)
                    _watch(item, completed, order)
                _raise_if_stopped(self.should_stop)
                try:
                    finished = completed.get(timeout=self.poll_s)
                except Empty:
                    continue
                _raise_if_stopped(self.should_stop)
                _settle(finished, active, "房間預備")
                target = targets[finished.slice_index]
                (work / target.name).replace(target)
        finally:
            _stop_all(active)
            _keep_room_prep_logs(work, targets)
            shutil.rmtree(work, ignore_errors=True)

    def _start_room_prep(self, index: int, target: Path, job: CandidateJob, work: Path, identity: str) -> _Slice:
        scheme_path = work / f"scheme-{index}{JSON_SUFFIX}"
        self._write_scheme(scheme_path, job)
        # 正式位置可能先被放了符號連結，直接開檔會寫到連結指的地方；工作資料夾是這一輪新建的，裡面不會有。
        stderr_path = SearchStore.stderr_path_for(work / target.name)
        process = self._spawn((*self.room_prep_runner, str(scheme_path), "--out", str(work / target.name),
                               "--capabilities", str(self.capabilities_path.resolve()),
                               "--engine-commit", self.engine_commit, "--physics-identity", identity), stderr_path)
        return _Slice(index, process, stderr_path)

    def _result(self, item: _Active) -> ComputedCandidate:
        job = item.job
        _check_exit(item, f"試算 {job.trial_number}")
        try:
            result = SchemeResult.model_validate_json(job.result_path.read_bytes())
            origin = ResultOrigin.model_validate({
                "kind": "search_placement_shift" if job.shift_name is not None else
                        "search_baseline" if job.trial_number is None else "search_candidate",
                "search_id": self.search_id, "trial_number": job.trial_number, "shift_name": job.shift_name})
            if result.origin != origin or result.scheme.scheme_id != job.scheme.scheme_id:
                raise ValueError("結果出處或方案代號跟工作不同")
        except (OSError, ValueError) as error:
            raise ComputeFailed(f"試算 {job.trial_number} 結果讀回失敗：{error}") from error
        identity = SearchIdentity(result.physics_identity, result.program_fingerprint, result.purpose_settings)
        return ComputedCandidate(job, result.candidate, result.timings.total_s, identity)

    def __call__(self, jobs: Sequence[CandidateJob], max_workers: int) -> Generator[ComputedCandidate, None, None]:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers 必須為正整數")
        if not jobs:
            return
        limit = min(max_workers, len(jobs))
        # 核的是交給子行程的那份環境：_spawn 每次用同一支 _child_env 現算，建構後不會變。
        for line in checked_reflections("search", env=self._child_env(), processes=limit, max_workers=max_workers):
            sys.stderr.write(f"{line}\n")
        parts_by_job = self._parts_by_job(jobs, max_workers)
        pending = iter(zip(jobs, parts_by_job, self._room_preps_by_job(jobs, max_workers), strict=True))
        active: list[_Active] = []
        completed: Queue[_Active] = Queue()
        order = Lock()
        exhausted = False
        try:
            while active or not exhausted:
                while len(active) < limit and not exhausted:
                    task = next(pending, None)
                    if task is None:
                        exhausted = True
                    else:
                        job, parts, room_prep = task
                        item = self._start(job, parts, room_prep)
                        active.append(item)
                        _watch(item, completed, order)
                if not active:
                    break
                try:
                    finished = completed.get(timeout=self.poll_s)
                except Empty:
                    continue
                result = self._result(finished)
                _stop_all((finished,))
                active.remove(finished)
                yield result
        finally:
            _stop_all(active)
