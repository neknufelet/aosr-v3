"""一份工作現在准做什麼：統一判權、動作清單，與舊工作另算 04（#2208 K3）。

網頁、命令列、自動接續、直接叫工人都走同一套：先唯讀判權 → 拿鎖 → 再判一次 → 才動手（:func:`acting`）。判權與鎖的正本在
:mod:`aosr.gradient.folder_files`（還沒切淨舊替身的入口直接用那一支），這裡原名轉出，另外加上「這個狀態准哪幾個動作」。

- 舊流程的工作一律唯讀：不准接續、停止、跑終點、清、採用，也不補修尾行；只准看、出報告、另算 04。另算寫在新位置，
  原資料夾一個位元都不變。
- 混版與認不出的什麼都不准，也不猜。
- 直解的工作照狀態給動作；清自己沒跑起來的殘件另外要有持有證明（記著它的那一份同伴，或自己手上的鎖）。

這一支不開行程：另算要開的那一筆計算由呼叫端給（``launch``）。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal

from aosr.gradient.folder_files import (
    LEGACY_TEXT as LEGACY_TEXT, MissingParts as MissingParts, ReadOnlyFolder as ReadOnlyFolder, RecomputeReceipt as RecomputeReceipt,
    RecomputeSource as RecomputeSource, Standing as Standing, admits as admits, holding as holding, job_standing as job_standing,
    read_receipt as read_receipt, recompute, refuse_write_into as refuse_write_into, require_direct as require_direct,
    require_direct_job as require_direct_job, require_writable_version as require_writable_version,
)
from aosr.gradient.legacy_documents import read_history

Action = Literal["stop", "resume", "endpoint", "adopt", "clean", "recompute"]
ACTION_TEXTS: Final[Mapping[Action, str]] = {
    "stop": "停止", "resume": "接著跑", "endpoint": "跑終點", "adopt": "放進 04 結果", "clean": "清掉沒跑起來的那一份",
    "recompute": "另外算 04"}
# 直解工作的狀態 → 准做的動作；沒列到的狀態（查不到、認不出）什麼都不給。
_DIRECT_ACTIONS: Final[Mapping[str, tuple[Action, ...]]] = {
    "checking": ("stop",), "searching": ("stop",), "stopping": ("stop",), "endpoint_running": ("stop",), "endpoint_stopping": ("stop",),
    "stopped": ("resume",), "interrupted": ("resume",), "failed": ("resume",),
    "searched": ("endpoint",), "endpoint_stopped": ("endpoint",), "endpoint_interrupted": ("endpoint",), "endpoint_failed": ("endpoint",),
    "done": ("adopt",), "not_started": ("clean",)}


class NotNow(ValueError):
    """這一份能動，但現在這個狀態（或沒有持有證明）做不了這個動作。"""


def available_actions(directory: Path, state: str, *, owned: bool = False) -> tuple[Action, ...]:
    """這一份現在准做哪幾件；只讀。``owned``：呼叫端手上有它的持有證明（只有清殘件要看）。"""
    standing = job_standing(directory)
    if standing == "legacy":
        return ("recompute",) if read_history(directory).recomputable else ()
    if not admits(standing):
        return ()
    return tuple(action for action in _DIRECT_ACTIONS.get(state, ()) if action != "clean" or owned)


def authorize(directory: Path, action: Action, state: str, *, owned: bool = False) -> None:
    """准做才往下走。舊的、混的、認不出的丟 :class:`ReadOnlyFolder`；能動但時候不對丟 :class:`NotNow`。只讀。"""
    if action != "recompute":
        require_direct_job(directory)
    if action not in available_actions(directory, state, owned=owned):
        raise NotNow(f"現在不能{ACTION_TEXTS[action]}")


@contextmanager
def acting(directory: Path, action: Action, state: Callable[[], str], *, owned: bool = False) -> Iterator[None]:
    """做一件會寫檔的事：鎖前判權、鎖住工作資料夾本身、拿到之後連狀態一起重驗。被拒、搶不到、中途失敗都不留下任何檔。"""
    if action == "recompute":
        raise ValueError("另算 04 不動原工作，走 recompute_stage_four")
    authorize(directory, action, state(), owned=owned)
    with holding(directory, require_direct_job):
        authorize(directory, action, state(), owned=owned)
        yield


def recompute_stage_four(directory: Path, store: Path, launch: Callable[[RecomputeSource, Path], tuple[str, str]]) -> RecomputeReceipt:
    """舊工作另算 04：先核整份紀錄讀得懂、前後不矛盾，再到 ``store`` 底下以來源識別去重、上鎖、開計算、記收據。"""
    history = read_history(directory)
    if history.standing == "legacy":
        if history.missing:
            raise MissingParts(history.missing)
        if history.problems:
            raise MissingParts(tuple(f"讀得懂的紀錄（{problem}）" for problem in history.problems))
    return recompute(directory, store, launch)
