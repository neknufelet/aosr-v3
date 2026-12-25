"""考卷用的假「開服務、查忙不忙」那一層：不碰跑考卷那台機器的 systemd（使用者服務管理）。"""
from __future__ import annotations

import shutil
import tempfile
import threading
import weakref
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from aosr.gui.gradient_jobs import LaunchFailed


class FakeLauncher:
    """記下每一次開、查、停；``active`` 是考卷說「還在」的服務名；開跑鎖是一把執行緒鎖（共用這個假的就共用這把）。"""

    def __init__(self) -> None:
        self.launched: list[tuple[str, list[str], dict[str, str], Path]] = []
        self.stopped: list[str] = []
        self.active: set[str] = set()
        self.fail: str | None = None
        self.start_lock = threading.Lock()
        self._permits = Path(tempfile.mkdtemp(prefix="aosr-permits-"))
        weakref.finalize(self, shutil.rmtree, self._permits, ignore_errors=True)

    def starting(self) -> AbstractContextManager[object]:
        return self.start_lock

    def permits(self) -> Path:
        return self._permits

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        if self.fail is not None:
            raise LaunchFailed(self.fail)
        self.launched.append((unit, list(argv), env, cwd))
        self.active.add(unit)

    def is_active(self, unit: str) -> bool:
        return unit in self.active

    def active_units(self) -> set[str]:
        return set(self.active)

    def stop(self, unit: str) -> None:
        self.stopped.append(unit)
