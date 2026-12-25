"""網頁開重計算工作共用的獨立服務啟動層（``systemd-run --user`` 與整台開跑鎖）。

把開、查、停使用者層服務（``systemd`` 單元）與跨工作資料夾的檔案鎖從 ``gradient_jobs`` 拆出來，
給第三階段梯度搜尋（``gradient_jobs``）、建替身（``surrogate_builds``）與第一、二階段擺位搜尋（``search_jobs``）共用；
考卷測試換成實作 :class:`Launcher` 協定的假服務層或本機行程即可，不碰這個模組底下的實際系統呼叫。
"""
from __future__ import annotations

import fcntl
import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Final, Protocol

UNIT_PREFIX: Final = "aosr-gradient-"
# 網頁開的第一、二階段搜尋（#700）的服務名開頭：整台一次一件，查忙時兩邊的服務都算。
SEARCH_UNIT_PREFIX: Final = "aosr-search-"
MEMORY_MAX: Final = "32G"
RUNNING_UNIT_STATES: Final = ("active", "activating", "deactivating", "reloading")
GONE_UNIT_STATES: Final = ("inactive", "failed", "unknown")
START_LOCK: Final = "aosr-gradient-start.lock"
PERMITS: Final = "aosr-gradient-permits"
# systemd 替每個使用者開的執行期資料夾（``XDG_RUNTIME_DIR`` 指的就是 /run/user/<使用者編號>）：跟 ``systemctl --user`` 同一個範圍。
USER_RUNTIME_ROOT: Final = Path("/run/user")


class LaunchFailed(RuntimeError):
    """開不了服務；訊息是開服務那一層的原文。"""


class Launcher(Protocol):
    """開、查、停一個步驟的服務；網頁用 systemd，考卷換成本機行程或假的。"""

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None: ...

    def is_active(self, unit: str) -> bool: ...

    def active_units(self) -> set[str]: ...

    def stop(self, unit: str) -> None: ...

    def starting(self) -> AbstractContextManager[object]:
        """查忙到開好服務整段要拿的鎖；凡是看得到同一批服務的網頁行程（不管開哪一個資料夾）都要搶同一把。"""
        ...

    def permits(self) -> Path:
        """放准跑記號的資料夾（#2095）：看得到同一批服務的網頁行程都要看到同一個，拿著 :meth:`starting` 才能動。"""
        ...


Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(command), capture_output=True, text=True, timeout=30, check=False)


class SystemdLauncher:
    """每一步一個使用者層服務：記憶體上限、OOM 不連坐、``KillMode=mixed``（停止只送給最外層，由它轉一次）。

    服務名每一步都不同（工作代號＋第幾步），``--collect`` 讓結束（含失敗）的服務自己卸掉，不會擋住下一步用名字。
    服務不繼承網頁的環境：環境變數逐格 ``--setenv`` 帶過去、工作目錄指定成 repo 根。
    """

    def __init__(self, *, memory_max: str = MEMORY_MAX, run: Runner = _run, lock_dir: Path | None = None) -> None:
        self.memory_max = memory_max
        self.run = run
        self.lock_dir = USER_RUNTIME_ROOT / str(os.getuid()) if lock_dir is None else lock_dir

    @contextmanager
    def starting(self) -> Iterator[None]:
        """檔案鎖放在這個使用者的執行期資料夾：整台這個使用者的每一個網頁行程都搶同一把，
        兩個不同資料夾的網頁同時查到「整台沒在跑」也不會各開一跑。資料夾不在（沒有使用者層的 systemd）就開不了。"""
        try:
            handle = (self.lock_dir / START_LOCK).open("a")
        except OSError as error:
            raise LaunchFailed(f"開跑鎖開不了（{self.lock_dir / START_LOCK}）：{error}") from error
        with handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def permits(self) -> Path:
        """跟開跑鎖放一起：不分工作資料夾；重開機時跟使用者層的服務一起清空，舊的記號不會一直擋著。"""
        return self.lock_dir / PERMITS

    def command(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> list[str]:
        return ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
                "-p", f"MemoryMax={self.memory_max}", "-p", "OOMPolicy=continue", "-p", "KillMode=mixed",
                f"--working-directory={cwd}", *(f"--setenv={name}={value}" for name, value in sorted(env.items())),
                "--", *argv]

    def _call(self, command: Sequence[str], what: str) -> subprocess.CompletedProcess[str]:
        try:
            return self.run(command)
        except subprocess.TimeoutExpired as error:
            raise LaunchFailed(f"{what}逾時，沒有回應") from error

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        done = self._call(self.command(unit, argv, env=env, cwd=cwd), "啟動服務")
        if done.returncode != 0:
            raise LaunchFailed(f"systemd-run 開不了服務 {unit}（離開碼 {done.returncode}）：{done.stderr.strip()}")

    def is_active(self, unit: str) -> bool:
        """查不到（使用者服務匯流排連不上之類）就丟錯，不准當成「不在」——當成不在會放行第二跑。"""
        done = self._call(["systemctl", "--user", "is-active", unit], "查詢服務狀態")
        state = done.stdout.strip()
        if state in RUNNING_UNIT_STATES:
            return True
        if state in GONE_UNIT_STATES:
            return False
        raise LaunchFailed(f"查不到服務 {unit} 的狀態（離開碼 {done.returncode}）：{done.stderr.strip() or state}")

    def active_units(self) -> set[str]:
        """整台機器（這個使用者）還在的重計算服務（第三階段、建替身、網頁開的第一二階段搜尋），不管是哪一個網頁資料夾開的。"""
        done = self._call(["systemctl", "--user", "list-units", "--plain", "--no-legend",
                           "--state=" + ",".join(RUNNING_UNIT_STATES), f"{UNIT_PREFIX}*", f"{SEARCH_UNIT_PREFIX}*"],
                          "查詢服務清單")
        if done.returncode != 0:
            raise LaunchFailed(f"查不到現在有哪些服務（離開碼 {done.returncode}）：{done.stderr.strip()}")
        return {line.split()[0].removesuffix(".service") for line in done.stdout.splitlines() if line.strip()}

    def stop(self, unit: str) -> None:
        done = self._call(["systemctl", "--user", "stop", "--no-block", unit], "停止服務")
        if done.returncode != 0:
            raise LaunchFailed(f"停不了服務 {unit}（離開碼 {done.returncode}）：{done.stderr.strip()}")
