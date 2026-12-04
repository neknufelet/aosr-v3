"""雲端一步跑到快撞 job 上限時，先把那一步的子程序收掉，讓 job 自己正常結束、log 與收據留得下來。

為什麼要有這一層：job 撞到 ``timeout-minutes`` 被平台取消時，那一步還在跑的行程跟著被砍，
而 12-04 晚上兩次（shard-g、shard-h）連整份 log 都沒存下來（下載回 BlobNotFound），
#1667 印的堆疊、跑到哪一題，全都跟著不見。這裡在上限前 ``STOP_BEFORE_CAP_S`` 秒先送中斷給整棵子行程樹、
等 ``STOP_GRACE_S`` 秒再強制收掉，後面「上傳收據片段」那幾步（約 5 秒）就有時間跑完。

**不放寬、不另立上限。** job 的上限照 workflow 寫的那一格（這裡從 workflow 檔讀，不另寫一個數字）；
這一層只是在同一個上限前一分鐘收手。代價：考卷本來會在最後那一分鐘裡剛好跑完的一跑，會被當成沒跑完——
12-04 九片最慢的一片整片 21.5 分，離這一分鐘很遠。

**量不到就不動。** 只在 GitHub Actions 上（``GITHUB_ACTIONS=true``）生效；job 什麼時候開工，用祖先行程裡
``Runner.Worker``（平台每個 job 起一支）的啟動時刻量；workflow 檔、job 名、上限任何一格讀不到，
就照原本那樣跑（印一行說為什麼沒有收手時刻），不猜。

另外每 ``RESOURCE_EVERY_S`` 秒印一行機器的記憶體與最吃記憶體的幾支行程（命令列含考卷的暫存資料夾名，
看得出是哪一題的子行程）：一步卡住時多半先看到記憶體一路掉。只印，不判。
"""
from __future__ import annotations

import ctypes
import os
import signal
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

# 在 job 上限前幾秒開始收手：送中斷之後還要等 STOP_GRACE_S，再留給後面上傳收據那幾步（12-04 量到約 5 秒）。
STOP_BEFORE_CAP_S = 60
# 送中斷之後等幾秒再強制收掉還沒結束的行程。
STOP_GRACE_S = 15
# 每隔幾秒印一行記憶體與最吃記憶體的行程。
RESOURCE_EVERY_S = 60
# 那一行列幾支最吃記憶體的行程、命令列留幾個字。
RESOURCE_TOP = 4
RESOURCE_ARGS_CHARS = 160
# Linux prctl 的「接住子孫裡的孤兒」選項號碼（核心標頭 prctl.h 裡的 PR_SET_CHILD_SUBREAPER）。
PR_SET_CHILD_SUBREAPER = 36
# 收手之後，轉發輸出的緒最多再等幾秒（還有行程佔著管線就不等了，這一步照樣記成沒跑完）。
DRAIN_AFTER_STOP_S = 5
# 平台每個 job 起的那支行程（/proc/<pid>/comm 的名字）。
RUNNER_WORKER = "Runner.Worker"


def _stat_fields(proc_root: Path, pid: int) -> list[str] | None:
    """``/proc/<pid>/stat`` 去掉名字那一格之後的欄位（名字可能有空白與括號，從最後一個右括號切）。"""
    try:
        raw = (proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return raw[raw.rfind(")") + 2:].split()


def _comm(proc_root: Path, pid: int) -> str | None:
    try:
        return (proc_root / str(pid) / "comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def job_started_at(proc_root: Path = Path("/proc"), pid: int | None = None) -> float | None:
    """往祖先找 ``Runner.Worker``，回它的啟動時刻（Unix 秒）；找不到回 None。"""
    try:
        boot = next(float(line.split()[1]) for line in (proc_root / "stat").read_text().splitlines()
                    if line.startswith("btime "))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    ticks = os.sysconf("SC_CLK_TCK")
    current = os.getpid() if pid is None else pid
    seen: set[int] = set()
    while current > 1 and current not in seen:
        seen.add(current)
        fields = _stat_fields(proc_root, current)
        if fields is None or len(fields) < 20:
            return None
        if _comm(proc_root, current) == RUNNER_WORKER:
            return boot + int(fields[19]) / ticks
        current = int(fields[1])
    return None


def job_timeout_minutes(workspace: Path, workflow_ref: str, job: str) -> int | None:
    """從 workflow 檔讀這個 job 的 ``timeout-minutes``；任何一格讀不到回 None。"""
    path = workflow_ref.partition("@")[0]
    marker = "/.github/workflows/"
    if marker not in path:
        return None
    try:
        document = yaml.safe_load((workspace / (".github/workflows/" + path.split(marker, 1)[1])).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    jobs = document.get("jobs") if isinstance(document, dict) else None
    entry = jobs.get(job) if isinstance(jobs, dict) else None
    minutes = entry.get("timeout-minutes") if isinstance(entry, dict) else None
    return minutes if type(minutes) is int and minutes > 0 else None


def stop_at(environ: Mapping[str, str], proc_root: Path = Path("/proc")) -> tuple[float | None, str]:
    """這一步該在什麼時刻收手（Unix 秒），以及怎麼算的（或為什麼沒有）。"""
    if environ.get("GITHUB_ACTIONS") != "true":
        return None, "不在 GitHub Actions 上"
    job, ref, workspace = environ.get("GITHUB_JOB"), environ.get("GITHUB_WORKFLOW_REF"), environ.get("GITHUB_WORKSPACE")
    if not job or not ref or not workspace:
        return None, "缺 GITHUB_JOB／GITHUB_WORKFLOW_REF／GITHUB_WORKSPACE"
    minutes = job_timeout_minutes(Path(workspace), ref, job)
    if minutes is None:
        return None, f"workflow 檔讀不到 job {job} 的 timeout-minutes"
    started = job_started_at(proc_root)
    if started is None:
        return None, f"祖先行程裡找不到 {RUNNER_WORKER}，量不到 job 開工時刻"
    return started + minutes * 60 - STOP_BEFORE_CAP_S, f"job {job} 上限 {minutes} 分鐘，開工 {time.strftime('%H:%M:%S', time.gmtime(started))} UTC"


def descendants(root: int, proc_root: Path = Path("/proc")) -> dict[int, str]:
    """``root`` 底下整棵子行程樹（不含 root 自己）：pid 對它的啟動時脈（stat 第 22 格），用來認出 pid 有沒有被別的行程重用。"""
    children: dict[int, list[int]] = {}
    started: dict[int, str] = {}
    for entry in proc_root.iterdir():
        if entry.name.isdigit():
            fields = _stat_fields(proc_root, int(entry.name))
            if fields is not None and len(fields) > 19:
                children.setdefault(int(fields[1]), []).append(int(entry.name))
                started[int(entry.name)] = fields[19]
    found: dict[int, str] = {}
    queue = [root]
    while queue:
        for child in sorted(children.get(queue.pop(0), [])):
            found[child] = started[child]
            queue.append(child)
    return found


def become_subreaper() -> bool:
    """讓這支行程接住子孫裡的孤兒（Linux 的 PR_SET_CHILD_SUBREAPER）：子程序先死、孫行程還卡著時，孫行程掛回這裡，
    收手時從這支行程往下找得到它。做不到回 False（收手時改用送中斷那一刻記下的名單補）。"""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return int(libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)) == 0
    except (OSError, AttributeError):
        return False


def resource_line(proc_root: Path = Path("/proc")) -> str:
    """一行：可用記憶體、置換區用量、最吃記憶體的幾支行程（RSS 與命令列開頭）。讀不到的格子寫「?」。"""
    meminfo: dict[str, int] = {}
    try:
        for line in (proc_root / "meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            meminfo[key] = int(value.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    available = meminfo.get("MemAvailable")
    swap = meminfo["SwapTotal"] - meminfo["SwapFree"] if {"SwapTotal", "SwapFree"} <= meminfo.keys() else None
    rows: list[tuple[int, int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            rss = next(int(line.split()[1]) for line in (entry / "status").read_text().splitlines()
                       if line.startswith("VmRSS:"))
            argv = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, StopIteration, ValueError, IndexError):
            continue
        rows.append((rss, int(entry.name), argv[:RESOURCE_ARGS_CHARS]))
    top = "；".join(f"{pid} {rss // 1024} MB {argv}" for rss, pid, argv in sorted(rows, reverse=True)[:RESOURCE_TOP])
    return (f"資源 {time.strftime('%H:%M:%S', time.gmtime())} UTC：可用記憶體 {_mb(available)} MB、"
            f"置換區已用 {_mb(swap)} MB；最大：{top}")


def _mb(kb: int | None) -> str:
    return "?" if kb is None else str(kb // 1024)


def _signal_all(pids: Mapping[int, str], number: int, proc_root: Path) -> None:
    """只送給啟動時脈還對得上的那幾支（pid 被重用就跳過）；送不到（已經結束、沒權限）照樣送下一支。"""
    for pid, started in pids.items():
        fields = _stat_fields(proc_root, pid)
        if fields is None or len(fields) <= 19 or fields[19] != started:
            continue
        try:
            os.kill(pid, number)
        except OSError:
            pass


@dataclass
class Watch:
    """跟著一支子程序跑的看守緒：定時印資源那一行；到了收手時刻就送中斷給子程序整棵行程樹，等一下再強制收掉。
    ``adopter`` 是當上孤兒收容者的抄寫員自己（沒當上就是 None）：子程序先死留下的孫行程掛在它底下，也一起收。
    只在當上收容者時才往抄寫員底下找——抄寫員在同一支行程裡被別人呼叫時（例如考卷），不碰呼叫者自己的其他子行程。"""

    child: int
    deadline: float | None
    say: Callable[[str], None]
    proc_root: Path = Path("/proc")
    clock: Callable[[], float] = time.time
    every: float = RESOURCE_EVERY_S
    grace: float = STOP_GRACE_S
    adopter: int | None = None
    stopped: bool = False

    def __post_init__(self) -> None:
        self._stopped_at: float | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stopped_for(self, seconds: float) -> bool:
        """收手到現在超過 ``seconds`` 秒了沒（沒收手就是 False）。"""
        return self._stopped_at is not None and time.monotonic() - self._stopped_at > seconds

    def finish(self) -> None:
        self._done.set()
        self._thread.join()

    def _run(self) -> None:
        next_line = self.clock() + self.every
        while not self._done.is_set():
            now = self.clock()
            if self.deadline is not None and now >= self.deadline:
                self._stop()
                return
            if now >= next_line:
                self._say(resource_line(self.proc_root))
                next_line = now + self.every
            wake = min(next_line, self.deadline) if self.deadline is not None else next_line
            self._done.wait(max(0.0, min(wake - now, 1.0)))

    def _say(self, text: str) -> None:
        """說話失敗（log 那一頭關了）不准拖垮看守緒：收手比說話要緊。"""
        try:
            self.say(text)
        except (OSError, ValueError):  # 管線斷了（OSError）或檔已關（ValueError）：吞掉之後照樣收手
            pass

    def _tree(self) -> dict[int, str]:
        """子程序自己、它底下整棵，加上（當上收容者時）掛回抄寫員底下的孤兒；pid 對啟動時脈。"""
        tree: dict[int, str] = {}
        fields = _stat_fields(self.proc_root, self.child)
        if fields is not None and len(fields) > 19:
            tree[self.child] = fields[19]
        tree.update(descendants(self.child, self.proc_root))
        if self.adopter is not None:
            tree.update(descendants(self.adopter, self.proc_root))
        return tree

    def _stop(self) -> None:
        # 先送、後說：說話卡住或失敗都不耽誤收手。
        first = self._tree()
        _signal_all(first, signal.SIGINT, self.proc_root)
        self.stopped = True
        self._stopped_at = time.monotonic()
        if not self._done.wait(self.grace):
            # 再找一次，加上送中斷那一刻的名單（沒當上收容者時，子程序先死留下的孤兒只在這份名單裡），啟動時脈對得上的才送。
            _signal_all({**first, **self._tree()}, signal.SIGKILL, self.proc_root)
        self._say(f"快到 job 上限：已送中斷給這一步整棵子行程樹（{len(first)} 支），{self.grace:g} 秒後還在的已強制收掉，"
                  "讓 log 與收據留得下來（這一步記成沒跑完）")
        self._say(resource_line(self.proc_root))
