"""在使用 gmsh 的外層入口保留 Python 訊號處置，不更動模態與物理閉包。

gmsh 首次初始化會在 C 層把 SIGTERM、SIGHUP、SIGPIPE 重設回預設，且 Python 包裝的
``initialize()`` 每次都把 SIGINT 設成 SIG_DFL 卻沒在 ``finalize()`` 還原（未宣告
``global prev_interrupt_handler``）。本模組留在幾何閉包外，由 CLI／工作入口在主執行緒
以 :func:`keep_signal_handlers` 暫時包住 ``gmsh.initialize`` 與 ``gmsh.finalize``，
在每次切網格初始化與收尾完成當下就按 Python 記住的處置重裝回作業系統，避免同行程後續
長計算或 ``_calculate`` 等步驟失去訊號處置。
"""
from __future__ import annotations

import functools
import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Final, ParamSpec

import gmsh

_P = ParamSpec("_P")
_SignalHandler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None

PRESERVED_SIGNALS: Final[tuple[signal.Signals, ...]] = (
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGHUP,
    signal.SIGPIPE,
)

_ACTIVE_DEPTH = 0


def _snapshot_handlers() -> dict[signal.Signals, _SignalHandler]:
    return {signum: signal.getsignal(signum) for signum in PRESERVED_SIGNALS}


def _restore_handlers(saved: dict[signal.Signals, _SignalHandler]) -> None:
    for signum, handler in saved.items():
        if handler is not None:
            signal.signal(signum, handler)


def _wrapped_initialize(orig: Callable[_P, None]) -> Callable[_P, None]:
    @functools.wraps(orig)
    def _call(*args: _P.args, **kwargs: _P.kwargs) -> None:
        saved = _snapshot_handlers()
        try:
            orig(*args, **kwargs)
        finally:
            _restore_handlers(saved)

    return _call


def _wrapped_finalize(orig: Callable[[], None]) -> Callable[[], None]:
    @functools.wraps(orig)
    def _call() -> None:
        saved = _snapshot_handlers()
        try:
            orig()
        finally:
            _restore_handlers(saved)

    return _call


@contextmanager
def keep_signal_handlers() -> Iterator[None]:
    """在主執行緒保留 Python 訊號處置，涵蓋區塊內每次 gmsh 初始化、收尾與離開區塊時。"""
    global _ACTIVE_DEPTH
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    saved = _snapshot_handlers()
    patched = _ACTIVE_DEPTH == 0
    orig_initialize = gmsh.initialize
    orig_finalize = gmsh.finalize
    if patched:
        gmsh.initialize = _wrapped_initialize(orig_initialize)
        gmsh.finalize = _wrapped_finalize(orig_finalize)
    _ACTIVE_DEPTH += 1
    try:
        yield
    finally:
        _ACTIVE_DEPTH -= 1
        if patched:
            gmsh.initialize = orig_initialize
            gmsh.finalize = orig_finalize
        _restore_handlers(saved)
