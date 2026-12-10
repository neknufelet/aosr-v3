"""搜尋子行程考卷的整題截止時間；逾時或例外都收掉這題開出的行程群。"""
from collections.abc import Iterator
from contextlib import contextmanager
import os
import signal
import subprocess
import time
from types import FrameType


@contextmanager
def child_deadline(children: list[subprocess.Popen[bytes]], timeout_s: float) -> Iterator[None]:
    """只用在主執行緒的考卷；不改產品計算等待政策。"""
    if timeout_s <= 0:
        raise ValueError("整題截止時間必須沿用有效的正數測試設定")
    previous = signal.getsignal(signal.SIGALRM)
    assert previous is not None
    started = time.monotonic()
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if old_timer[0] > 0:
        timeout_s = min(timeout_s, old_timer[0])
    def expired(number: int, frame: FrameType | None) -> None:
        raise TimeoutError("搜尋子行程考卷超過整題截止時間")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            for child in children:
                if child.returncode is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for child in children:
                child.wait(timeout=timeout_s)
        finally:
            signal.signal(signal.SIGALRM, previous)
            if old_timer[0] > 0:
                remaining = old_timer[0] - (time.monotonic() - started)
                if remaining > 0:
                    signal.setitimer(signal.ITIMER_REAL, remaining, old_timer[1])
                else:
                    signal.raise_signal(signal.SIGALRM)
