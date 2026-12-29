"""顯卡是哪一張、誰在用：實體卡識別與逐卡工作鎖的唯一一份（#2208）。

鎖檔以「使用者＋實體卡（遮罩、重排之前的 UUID）＋槽位」為鍵，固定放 ``/tmp``（不跟 TMPDIR 走，網頁、搜尋、命令列才對得上
同一個檔）。兩種拿法，同一組檔：

- **內鎖**：第四步正式重算、算這間房、找房型的分片登記一個槽的鎖（:func:`aosr.reporting.fem_devices.prepare_fem_device`），
  由 :class:`aosr.physics.fem_sweep.GpuSweep` 第一次分解時拿、關掉時放。
- **外鎖**：材料搜尋在自己的行程裡，每次完整求值用 :func:`whole_card` 一次拿那張卡**全部**工作鎖，求值完就放；
  分解器可以留著，中間讓別人插進來。

一個行程只准用一種：外鎖裡面又去拿內鎖會等到自己，所以兩邊互相擋。鎖是 ``flock``，行程死掉系統自動放。
這一支不載入 JAX、不碰 CUDA（問卡在另一個短命的子行程裡），網頁也能用。
"""
from __future__ import annotations

import fcntl
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Final, TextIO

from aosr.config.compute_devices import load_compute_devices

LOCK_DIRECTORY: Final = Path("/tmp")
# ``nvidia-smi -L`` 一張卡一行：``GPU 0: NVIDIA … (UUID: …)``；編號最多九位數，更長的不是卡號。
_CARD_LINE: Final = re.compile(r"GPU ([0-9]{1,9}): \S.*\(UUID: (\S+)\)\s*")
# 同一張卡切成幾份（MIG）時底下縮排的細項：``  MIG 1g.5gb     Device  0: (UUID: MIG-…)``。
_MIG_LINE: Final = re.compile(r"\s+MIG\s+\S+\s+Device\s+[0-9]+:\s+\(UUID: MIG-\S+\)\s*")
_CARD_NAME: Final = re.compile(r"[0-9A-Za-z-]+")  # 要拿來當檔名的卡識別
# 問 nvidia-smi 或 CUDA 最多等幾秒；逾時當問不到（不猜）。
CARD_QUERY_TIMEOUT_S: Final = 10
# 等整張卡時多久再試一次、看一次要不要停。
POLL_S: Final = 0.1
# 放掉整張卡之後至少隔這麼久才再拿：排在內鎖上的人被叫醒要一點時間，馬上再拿會每次都搶贏它。
YIELD_S: Final = 0.05
# 問 CUDA「我看得見的第一張是哪一張實體卡」：遮罩、排序、預設卡都由 CUDA 自己解釋，不另外猜一套規則；不建計算環境、不佔顯存。
_ASK_CUDA: Final = """
import ctypes, sys
def must(code, what):
    if code:
        sys.exit(f"{what} 回 {code}")
cuda = ctypes.CDLL("libcuda.so.1")
device, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
must(cuda.cuInit(0), "cuInit")
must(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
must(cuda.cuDeviceGetUuid_v2(raw, device), "cuDeviceGetUuid")
text = bytes(raw).hex()
print("GPU-" + "-".join((text[:8], text[8:12], text[12:16], text[16:20], text[20:])))
"""


class CardUnknown(RuntimeError):
    """說不出會用到哪一張實體卡（沒有卡、全藏起來、驅動問不到）；不猜一張來鎖。"""


class CardBusy(RuntimeError):
    """等到期限還拿不齊整張卡；一個鎖都沒留著。"""


class LeaseStopped(RuntimeError):
    """等顯卡時有人按了停止；一個鎖都沒留著。"""


def listed_cards() -> dict[int, str] | None:
    """``nvidia-smi -L`` 現在列出的卡，編號 → UUID（中間可以缺號）；沒裝、離開碼非零、逾時、輸出解不開、一張都沒列、
    有一行認不得、編號或 UUID 重複都回 None（數不出來，不猜）。每叫一次就問一次。縮排的行只認 MIG 細項。"""
    command = shutil.which("nvidia-smi")
    if command is None:
        return None
    try:
        done = subprocess.run([command, "-L"], capture_output=True, text=True, encoding="utf-8",
                              timeout=CARD_QUERY_TIMEOUT_S, check=False)
    except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    found = [_CARD_LINE.fullmatch(line) for line in done.stdout.splitlines()
             if line.strip() and _MIG_LINE.fullmatch(line) is None]
    cards = {int(line.group(1)): line.group(2) for line in found if line is not None}
    whole = len(cards) == len(found) == len(set(cards.values()))
    return dict(sorted(cards.items())) if cards and whole else None


def visible_card(*, env: Mapping[str, str] | None = None) -> str:
    """照 ``env``（不給就是這個行程自己的環境）開的計算行程會用到哪一張實體卡，回它的 UUID；說不出來丟 :class:`CardUnknown`。"""
    try:
        done = subprocess.run([sys.executable, "-I", "-S", "-c", _ASK_CUDA], capture_output=True, text=True,
                              timeout=CARD_QUERY_TIMEOUT_S, check=False, env=None if env is None else dict(env))
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CardUnknown(f"問不到會用哪一張顯卡（{type(error).__name__}）") from error
    card = done.stdout.strip()
    if done.returncode != 0 or _CARD_NAME.fullmatch(card) is None:
        reason = (done.stderr.strip().splitlines() or [f"離開碼 {done.returncode}"])[-1]
        raise CardUnknown(f"問不到會用哪一張顯卡（{reason[:200]}）")
    return card


def physical_card(index: int | None = None) -> str:
    """要用的那張實體卡的 UUID：``index`` 是 ``nvidia-smi -L`` 的編號；不給就是這個行程本來會用的那一張。"""
    if index is None:
        return visible_card()
    cards = listed_cards()
    if cards is None:
        raise CardUnknown("數不出這台有幾張顯卡（nvidia-smi 問不到或看不懂），不能指定用第幾張")
    if index not in cards:
        raise CardUnknown(f"這台沒有 {index} 號顯卡，只有 {'、'.join(map(str, cards))} 號")
    return cards[index]


def _base(card: str) -> str:
    if _CARD_NAME.fullmatch(card) is None:
        raise ValueError(f"顯卡識別看不懂：{card!r}")
    return f"aosr-fem-gpu-{os.getuid()}-{card}"


def work_lock(card: str, slot: int, *, directory: Path = LOCK_DIRECTORY) -> Path:
    """那張卡第 ``slot`` 個槽的工作鎖：真的在算的時候才拿著。"""
    return directory / (f"{_base(card)}-{slot}.lock" if slot else f"{_base(card)}.lock")


def reserve_slot(card: str, slots: int, *, directory: Path = LOCK_DIRECTORY) -> tuple[TextIO, int] | None:
    """挑那張卡第一個沒人佔的槽，回（保留鎖的檔、槽號），檔開著就一直佔著；全滿回 None。只是分配用，不代表正在算。"""
    for slot in range(slots):
        handle = (directory / f"{_base(card)}.slot{slot}").open("a", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        return handle, slot
    return None


def card_slots() -> int:
    """一張卡總共有幾個槽：規定表各段准同時上卡支數的最大值（找房型那一段最多）。"""
    return max(spec.card_processes for spec in load_compute_devices().stage if spec.device == "gpu")


class _Outer:
    """這個行程的外鎖：同一時間只准一份，記上次放掉的時刻。"""

    held = threading.Lock()
    released_at = float("-inf")


def holding_whole_card() -> bool:
    """這個行程現在拿著外鎖嗎；拿著的時候不准再登記內鎖。"""
    return _Outer.held.locked()


def _take_all(paths: Sequence[Path]) -> ExitStack:
    """照槽號由小到大一次拿齊；有一個拿不到（或中途被打斷）就把已經拿到的全放掉再丟出去。"""
    with ExitStack() as taken:
        for path in paths:
            handle = taken.enter_context(path.open("a", encoding="utf-8"))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return taken.pop_all()


def _wait_for_all(paths: Sequence[Path], should_stop: Callable[[], bool] | None, wait_s: float | None) -> ExitStack:
    """拿不齊就空手等，不佔著前面的槽等後面的。"""
    deadline = None if wait_s is None else time.monotonic() + wait_s
    told = False
    while True:
        if should_stop is not None and should_stop():
            raise LeaseStopped("等顯卡時收到停止")
        try:
            return _take_all(paths)
        except BlockingIOError:
            if deadline is not None and time.monotonic() >= deadline:
                raise CardBusy(f"顯卡有別的工作在用，等了 {wait_s:g} 秒還拿不齊 {len(paths)} 個槽") from None
        if not told:
            sys.stderr.write("等顯卡：別的低頻計算正在用，等整張卡空出來\n")
            told = True
        time.sleep(POLL_S)


@contextmanager
def whole_card(card: str, *, directory: Path = LOCK_DIRECTORY, should_stop: Callable[[], bool] | None = None,
               wait_s: float | None = None) -> Iterator[None]:
    """外鎖：拿齊那張卡全部工作鎖才進去，離開（成功、失敗、被打斷）一定全放。

    一次完整求值拿一次；離開之前要先等顯卡上的非同步工作做完。``should_stop`` 在等的時候每次重試前問一次，要停就丟
    :class:`LeaseStopped`；``wait_s`` 不給就一直等，給了到期丟 :class:`CardBusy`（0＝只試一次）。
    """
    from aosr.physics.fem_sweep import gpu_residual_limit

    if gpu_residual_limit() is not None:
        raise RuntimeError("這個行程已經登記了一般低頻計算的顯卡鎖，不能再拿整張卡（會等到自己）；材料搜尋要開獨立的行程")
    if not _Outer.held.acquire(blocking=False):
        raise RuntimeError("這個行程已經拿著整張卡，不能再拿一次（會等到自己）")
    try:
        time.sleep(max(0.0, min(YIELD_S, _Outer.released_at + YIELD_S - time.monotonic())))
        paths = [work_lock(card, slot, directory=directory) for slot in range(card_slots())]
        with _wait_for_all(paths, should_stop, wait_s):
            try:
                yield
            finally:
                _Outer.released_at = time.monotonic()
    finally:
        _Outer.held.release()
