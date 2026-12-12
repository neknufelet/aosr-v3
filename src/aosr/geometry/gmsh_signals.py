"""在既有外層入口保留 Python 訊號處置。

gmsh 首次初始化會在 C 層把 SIGTERM、SIGHUP、SIGPIPE 重設回預設，且 Python 包裝的
``initialize()`` 每次都把 SIGINT 設成 SIG_DFL 卻沒在 ``finalize()`` 還原（未宣告
``global prev_interrupt_handler``）。CLI／工作入口在主執行緒
以 :func:`keep_signal_handlers` 暫時包住 ``gmsh.initialize`` 與 ``gmsh.finalize``，
在每次切網格初始化與收尾完成當下就按 Python 記住的處置重裝回作業系統，避免同行程後續
長計算或 ``_calculate`` 等步驟失去訊號處置。
"""
from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import ParamSpec

import gmsh

from aosr.geometry.shoebox_mesh import PRESERVED_SIGNALS as PRESERVED_SIGNALS
from aosr.geometry.shoebox_mesh import preserve_gmsh_signal_handlers

_P = ParamSpec("_P")

_ACTIVE_DEPTH = 0


def _wrapped_initialize(orig: Callable[_P, None]) -> Callable[_P, None]:
    @functools.wraps(orig)
    def _call(*args: _P.args, **kwargs: _P.kwargs) -> None:
        with preserve_gmsh_signal_handlers():
            orig(*args, **kwargs)

    return _call


def _wrapped_finalize(orig: Callable[[], None]) -> Callable[[], None]:
    @functools.wraps(orig)
    def _call() -> None:
        with preserve_gmsh_signal_handlers():
            orig()

    return _call


@contextmanager
def keep_signal_handlers() -> Iterator[None]:
    """在主執行緒保留 Python 訊號處置，涵蓋區塊內每次 gmsh 初始化、收尾與離開區塊時。"""
    global _ACTIVE_DEPTH
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    patched = _ACTIVE_DEPTH == 0
    orig_initialize = gmsh.initialize
    orig_finalize = gmsh.finalize
    if patched:
        gmsh.initialize = _wrapped_initialize(orig_initialize)
        gmsh.finalize = _wrapped_finalize(orig_finalize)
    _ACTIVE_DEPTH += 1
    try:
        with preserve_gmsh_signal_handlers():
            yield
    finally:
        _ACTIVE_DEPTH -= 1
        if patched:
            gmsh.initialize = orig_initialize
            gmsh.finalize = orig_finalize
