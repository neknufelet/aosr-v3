"""#2208 K2：逐卡工作鎖。全部在暫存夾裡用真的 ``flock`` 與真的子行程；卡是編的名字，**兩張卡的題都是模擬**，不碰這台真的卡。"""
from __future__ import annotations

import fcntl
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.physics import fem_sweep
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._full_gpu_fake import SingleFactor

CARD, OTHER = "GPU-simulated-a", "GPU-simulated-b"
REPO = Path(__file__).resolve().parents[2]
WAIT_S = 30.0


@pytest.fixture(autouse=True)
def _no_registered_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
        monkeypatch.setattr(fem_sweep._GpuFactory, name, None)


def _free(path: Path) -> bool:
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


@contextmanager
def _busy(path: Path) -> Iterator[None]:
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _until(ready: Callable[[], bool], what: str) -> None:
    limit = time.monotonic() + WAIT_S
    while not ready():
        assert time.monotonic() < limit, f"等不到：{what}"
        time.sleep(0.01)


@contextmanager
def _child(body: str, *arguments: object) -> Iterator[subprocess.Popen[str]]:
    """跑一段程式，印出第一行（準備好了）才交回；離開時一定收掉。"""
    env = forward_cpu_pins(child_process_env(threads=1))
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(REPO)))
    process = subprocess.Popen([sys.executable, "-c", textwrap.dedent(body), *map(str, arguments)], env=env, cwd=REPO,
                               text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


def _line(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    line: str = process.stdout.readline()
    return line.strip()


HOLD_ALL = """
    import subprocess, sys
    from pathlib import Path
    from aosr.reporting.gpu_lease import whole_card
    with whole_card(sys.argv[1], directory=Path(sys.argv[2]), wait_s=5):
        kept = subprocess.Popen(["sleep", "60"])
        print(kept.pid, flush=True)
        sys.stdin.readline()
        kept.kill()
"""


def _work(directory: Path, card: str = CARD) -> list[Path]:
    from aosr.reporting import gpu_lease

    return [gpu_lease.work_lock(card, slot, directory=directory) for slot in range(gpu_lease.card_slots())]


def test_whole_card_takes_every_work_lock_of_that_card(tmp_path: Path) -> None:
    """抓：只鎖第 0 個槽、或鎖到分配用的保留鎖；槽數照規定表是三個（找房型那一段）。"""
    from aosr.reporting import gpu_lease

    paths = _work(tmp_path)
    assert len(paths) == len(set(paths)) == 3
    with gpu_lease.whole_card(CARD, directory=tmp_path, wait_s=0):
        assert gpu_lease.holding_whole_card() and [_free(path) for path in paths] == [False] * 3
        assert sorted(tmp_path.iterdir()) == sorted(paths)  # 保留鎖一個都沒碰
        assert all(_free(path) for path in _work(tmp_path, OTHER))  # 模擬的另一張卡不受影響
    assert not gpu_lease.holding_whole_card() and all(_free(path) for path in paths)


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_one_busy_slot_blocks_and_nothing_is_kept(tmp_path: Path, slot: int) -> None:
    """抓：槽 1／2 有找房型在算，搜尋照樣進去；或拿不齊時前面拿到的沒退。"""
    from aosr.reporting.gpu_lease import CardBusy, whole_card

    paths = _work(tmp_path)
    with _busy(paths[slot]):
        with pytest.raises(CardBusy, match="3 個槽"), whole_card(CARD, directory=tmp_path, wait_s=0):
            pytest.fail("有人在用還進得去")
        assert [_free(path) for path in paths] == [index != slot for index in range(3)]
    with whole_card(CARD, directory=tmp_path, wait_s=0):
        pass


def test_locks_are_taken_from_the_lowest_slot_up_and_released_in_reverse(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """兩支都要整張卡時照同一個順序拿，才不會各拿一半互等。"""
    from aosr.reporting import gpu_lease

    order: list[str] = []

    class Recorded(ExitStack):
        def enter_context[T](self, cm: AbstractContextManager[T]) -> T:
            entered = super().enter_context(cm)
            name = Path(getattr(entered, "name")).name
            order.append(f"拿{name}")
            self.callback(order.append, f"放{name}")
            return entered

    monkeypatch.setattr(gpu_lease, "ExitStack", Recorded)
    with gpu_lease.whole_card(CARD, directory=tmp_path, wait_s=0):
        pass
    names = [path.name for path in _work(tmp_path)]
    assert order == [f"拿{name}" for name in names] + [f"放{name}" for name in reversed(names)]


def test_waiting_holds_nothing_and_enters_when_the_last_slot_frees(tmp_path: Path) -> None:
    """抓：佔著第 0 槽等第 2 槽，正式重算整段時間都插不進來。"""
    from aosr.reporting.gpu_lease import whole_card

    paths = _work(tmp_path)
    entered = threading.Event()

    def search() -> None:
        with whole_card(CARD, directory=tmp_path, wait_s=WAIT_S):
            entered.set()

    waiting = threading.Thread(target=search, daemon=True)
    with _busy(paths[2]):
        waiting.start()
        for _ in range(20):
            time.sleep(0.02)
            with paths[0].open("a", encoding="utf-8") as other:
                fcntl.flock(other.fileno(), fcntl.LOCK_EX)  # 會等：搜尋要是一直佔著就卡死在這裡
        assert not entered.is_set()
    waiting.join(timeout=WAIT_S)
    assert entered.is_set() and all(_free(path) for path in paths)


def test_stop_and_deadline_end_the_wait_with_nothing_held(tmp_path: Path) -> None:
    from aosr.reporting.gpu_lease import CardBusy, LeaseStopped, whole_card

    paths, asked = _work(tmp_path), []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 2

    with _busy(paths[1]):
        with pytest.raises(LeaseStopped), whole_card(CARD, directory=tmp_path, should_stop=stop, wait_s=WAIT_S):
            pytest.fail("停了還進得去")
        with pytest.raises(CardBusy), whole_card(CARD, directory=tmp_path, wait_s=0.15):
            pytest.fail("到期還進得去")
        assert len(asked) == 3 and _free(paths[0]) and _free(paths[2])


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError, SystemExit])
def test_any_way_out_releases_every_slot(tmp_path: Path, error: type[BaseException]) -> None:
    from aosr.reporting import gpu_lease

    with pytest.raises(error), gpu_lease.whole_card(CARD, directory=tmp_path):
        raise error()
    assert all(_free(path) for path in _work(tmp_path)) and not gpu_lease.holding_whole_card()


def test_other_process_excludes_same_card_only_and_death_releases(tmp_path: Path) -> None:
    """同一張卡跨行程互斥、另一張（模擬）不受影響；持有的行程被直接砍掉（還留著一支活的孫行程）鎖就放開。"""
    from aosr.reporting.gpu_lease import CardBusy, whole_card

    with _child(HOLD_ALL, CARD, tmp_path) as holder:
        orphan = int(_line(holder))
        try:
            with pytest.raises(CardBusy), whole_card(CARD, directory=tmp_path, wait_s=0):
                pytest.fail("別的行程拿著還進得去")
            with whole_card(OTHER, directory=tmp_path, wait_s=0):
                pass
            holder.send_signal(signal.SIGKILL)
            holder.wait(timeout=WAIT_S)
            os.kill(orphan, 0)  # 孫行程還活著：鎖要是被它繼承走，下面就拿不到
            with whole_card(CARD, directory=tmp_path, wait_s=0):
                pass
        finally:
            os.kill(orphan, signal.SIGKILL)


def test_two_searches_on_two_simulated_cards_run_together(tmp_path: Path) -> None:
    with _child(HOLD_ALL, CARD, tmp_path) as first, _child(HOLD_ALL, OTHER, tmp_path) as second:
        orphans = [int(_line(first)), int(_line(second))]
        assert first.poll() is second.poll() is None
        assert not any(_free(path) for path in (*_work(tmp_path), *_work(tmp_path, OTHER)))
        for orphan in orphans:
            os.kill(orphan, signal.SIGKILL)


ROOM_SLICE = """
    import fcntl, sys
    from pathlib import Path
    from aosr.reporting.fem_devices import gpu_lock_path
    path = gpu_lock_path(slots=3, card=sys.argv[1], directory=Path(sys.argv[2]))
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(path.name, flush=True)
        sys.stdin.readline()
"""


def test_three_room_slices_share_the_card_and_hold_off_the_search(tmp_path: Path) -> None:
    """找房型三片同時上同一張卡（各佔一個工作鎖）照舊；任何一片還在，材料搜尋就進不去。"""
    from aosr.reporting.gpu_lease import CardBusy, whole_card

    with _child(ROOM_SLICE, CARD, tmp_path) as one, _child(ROOM_SLICE, CARD, tmp_path) as two, \
            _child(ROOM_SLICE, CARD, tmp_path) as three:
        slices = [one, two, three]
        assert {_line(item) for item in slices} == {path.name for path in _work(tmp_path)}
        for item in slices:
            with pytest.raises(CardBusy), whole_card(CARD, directory=tmp_path, wait_s=0):
                pytest.fail("找房型還在算就進去了")
            item.communicate("\n", timeout=WAIT_S)
        with whole_card(CARD, directory=tmp_path, wait_s=0):
            pass


FORMAL_RUN = """
    import sys, time
    from pathlib import Path
    import numpy as np
    from scipy.sparse import csr_matrix
    from aosr.physics import fem_sweep
    from aosr.reporting.fem_devices import gpu_lock_path
    from tests.engine._full_gpu_fake import SingleFactor
    lock = gpu_lock_path(card=sys.argv[1], directory=Path(sys.argv[2]))
    fem_sweep.use_gpu_factory(SingleFactor, max_relative_residual=1e-9, refinement_target=2.0 ** -40, lock_path=lock)
    print("ready", flush=True)
    sweep = fem_sweep.GpuSweep(max_relative_residual=1e-9, refinement_target=2.0 ** -40)
    sweep.solve(csr_matrix(np.diag([2 + 1j, 3 - 1j])), [np.ones(2, dtype=np.complex128)], 40.0)
    sweep.close()
    print("solved", flush=True)
"""


def _system() -> tuple[csr_matrix[np.complex128], list[np.ndarray]]:
    return csr_matrix(np.diag(np.array([2 + 1j, 3 - 1j]))), [np.ones(2, dtype=np.complex128)]


def test_formal_run_slips_in_between_evaluations_while_the_search_keeps_its_factor(tmp_path: Path) -> None:
    """搜尋一輪接一輪、分解器一直留著，正式重算（內鎖、真的 ``GpuSweep`` 那條路）要在幾輪之內插進來；搜尋的分解器不必重建。"""
    from aosr.reporting.gpu_lease import whole_card

    made: list[SingleFactor] = []

    def factory(a: csr_matrix[np.complex64], b: np.ndarray) -> SingleFactor:
        made.append(SingleFactor(a, b))
        return made[-1]

    sweep = fem_sweep.GpuSweep(max_relative_residual=1e-9, refinement_target=2.0 ** -40, factor_factory=factory)
    system, loads = _system()
    rounds = 0
    with whole_card(CARD, directory=tmp_path):
        formal_stack = ExitStack()
        formal = formal_stack.enter_context(_child(FORMAL_RUN, CARD, tmp_path))
        assert _line(formal) == "ready"
        time.sleep(0.3)  # 讓它真的排到鎖上
        assert formal.poll() is None
        sweep.solve(system, loads, 40.0)
    with formal_stack:
        for rounds in range(1, 41):
            with whole_card(CARD, directory=tmp_path, wait_s=WAIT_S):
                sweep.solve(system, loads, 40.0 + rounds)
                time.sleep(0.02)
            if formal.poll() is not None:
                break
        assert _line(formal) == "solved" and rounds < 40, f"正式重算排了 {rounds} 輪還插不進來"
    sweep.close()
    assert len(made) == 1 and made[0].plans == 1 and made[0].factorizations == rounds + 1


def test_card_stays_free_for_a_moment_between_evaluations(tmp_path: Path) -> None:
    """抓：放掉馬上又拿，排在內鎖上的人醒來時鎖又不見了，能不能插進來全憑運氣。"""
    from aosr.reporting.gpu_lease import YIELD_S, whole_card

    for _ in range(3):
        with whole_card(CARD, directory=tmp_path):
            pass
        released = time.monotonic()
        with whole_card(CARD, directory=tmp_path):
            gap = time.monotonic() - released
        assert gap >= 0.8 * YIELD_S, gap


def test_outer_and_inner_locks_never_stack_in_one_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：同一個行程兩種鎖都拿，等到的是自己，永遠不會醒。"""
    from aosr.reporting import fem_devices
    from aosr.reporting.gpu_lease import whole_card

    monkeypatch.setattr(runtime, "fem_compute", lambda **_: runtime.FemCompute("gpu", 6))
    monkeypatch.setattr(fem_devices, "gpu_lock_path", lambda slots: tmp_path / "inner.lock")
    with whole_card(CARD, directory=tmp_path):
        with pytest.raises(RuntimeError, match="獨立的行程"):
            fem_devices.prepare_fem_device()
        with pytest.raises(RuntimeError, match="已經拿著整張卡"), whole_card(OTHER, directory=tmp_path):
            pytest.fail("套了兩層")
    fem_devices.prepare_fem_device()
    with pytest.raises(RuntimeError, match="獨立的行程"), whole_card(CARD, directory=tmp_path):
        pytest.fail("登記了內鎖還拿整張卡")


# ---- 哪一張實體卡 ----

def _answers(monkeypatch: pytest.MonkeyPatch, *, cuda: Callable[[dict[str, str] | None], tuple[int, str, str]],
             listed: str = "") -> None:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[-1] == "-L":
            return subprocess.CompletedProcess(command, 0, listed, "")
        env = kwargs["env"]
        assert env is None or isinstance(env, dict)
        return subprocess.CompletedProcess(command, *cuda(env))

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", run)


def test_card_is_known_by_what_cuda_really_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """模擬兩張卡：預設卡問 CUDA、不拿「第 0 號」當答案；指定編號照 ``nvidia-smi -L``。"""
    from aosr.reporting.gpu_lease import CardUnknown, physical_card, visible_card

    def cuda(env: dict[str, str] | None) -> tuple[int, str, str]:
        mask = (env or {}).get("CUDA_VISIBLE_DEVICES")
        if mask == "":
            return 1, "", "cuInit 回 100\n"
        return 0, (mask or OTHER) + "\n", ""  # 沒遮罩時這台 CUDA 把 1 號排第一

    _answers(monkeypatch, cuda=cuda, listed=f"GPU 0: X (UUID: {CARD})\nGPU 1: Y (UUID: {OTHER})\n")
    assert physical_card() == visible_card(env={}) == OTHER
    assert (physical_card(0), physical_card(1)) == (CARD, OTHER)
    assert visible_card(env={"CUDA_VISIBLE_DEVICES": CARD}) == CARD
    with pytest.raises(CardUnknown, match="cuInit 回 100"):
        visible_card(env={"CUDA_VISIBLE_DEVICES": ""})
    with pytest.raises(CardUnknown, match="沒有 2 號"):
        physical_card(2)


@pytest.mark.parametrize("listed", ["", "GPU 0: X (UUID: a)\nGPU 1: Y (UUID: a)\n", "GPU 0: X (UUID: a)\nGPU 0: Y (UUID: b)\n",
                                    "GPU ERROR\n"])
def test_unreadable_card_list_is_unknown(monkeypatch: pytest.MonkeyPatch, listed: str) -> None:
    """兩張卡回同一個 UUID 會鎖到同一把，一樣當數不出來。"""
    from aosr.reporting.gpu_lease import CardUnknown, listed_cards, physical_card

    _answers(monkeypatch, cuda=lambda env: (0, CARD, ""), listed=listed)
    assert listed_cards() is None
    with pytest.raises(CardUnknown, match="數不出"):
        physical_card(0)


def test_unknown_card_only_fails_when_something_is_really_solved(monkeypatch: pytest.MonkeyPatch) -> None:
    """低頻分片已經算好的入口不必有卡；真的要解才照實說顯卡不能用，不改用處理器、也不拿錯的鎖。"""
    from aosr.reporting.fem_devices import prepare_fem_device

    _answers(monkeypatch, cuda=lambda env: (1, "", "cuInit 回 100\n"))
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: runtime.FemCompute("gpu", 6))
    prepare_fem_device()
    system, loads = _system()
    sweep = fem_sweep.open_sweep(system)
    try:
        with pytest.raises(fem_sweep.FemDeviceUnavailable, match="顯卡不能用.*cuInit 回 100"):
            sweep.solve(system, loads, 40.0)
    finally:
        sweep.close()


@pytest.mark.parametrize("card", ["", "../x", "GPU 0", "a/b"])
def test_card_names_cannot_leave_the_lock_folder(tmp_path: Path, card: str) -> None:
    from aosr.reporting.gpu_lease import work_lock

    with pytest.raises(ValueError, match="看不懂"):
        work_lock(card, 0, directory=tmp_path)
