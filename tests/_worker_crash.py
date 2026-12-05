"""考卷工人（xdist 的子程序）整個死掉時，記下它被哪個訊號砍掉、死後當下的記憶體、系統紀錄裡的死因。

雲端 11-29 到 12-04 有 7 次「[gw0] node down: Not properly terminated」：每次是不同考卷、都沒有堆疊。
瀏覽器自己當掉的話考卷會收到 Playwright 的錯誤，不會整個工人消失；Python 崩潰的話 pytest 的
faulthandler 會印堆疊。兩樣都沒有，最像的是工人被系統直接砍掉（記憶體不夠被殺），但那一跑留不下證據。
這裡只讀不寫：/proc 的記憶體數字、系統紀錄（雲端機器的 sudo 不用密碼；本機讀不到就照講讀不到）。
不改任何一題的結果，也不改離開碼：呼叫的鉤子（tests/conftest.py）把這裡任何失敗都收成一行「診斷本身失敗」。
記憶體是工人死後才量的，死掉那一個佔的已經放掉；真的證據是系統紀錄裡「Killed process … anon-rss」那一行，
所以也印這一刻的時間，好跟 dmesg -T 的時間對（dmesg 從開機算起，前面的行可能是更早、不相干的那一次）。
"""
from __future__ import annotations

import signal
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

KILL_WORDS = ("out of memory", "killed process", "oom-kill", "oom_reaper", "segfault", "general protection", "traps:")
KERNEL_LOG_COMMANDS = (("sudo", "-n", "dmesg", "-T"), ("dmesg", "-T"), ("journalctl", "-k", "--no-pager", "-n", "2000"))
KERNEL_LOG_TIMEOUT = 10
SHOWN_KILL_LINES = 10
SHOWN_PROCESS_GROUPS = 6


def kill_lines(kernel_log: str) -> list[str]:
    """系統紀錄裡講砍行程、記憶體不夠或崩潰的那幾行（不分大小寫）。"""
    return [line for line in kernel_log.splitlines() if any(word in line.lower() for word in KILL_WORDS)]


def kernel_log() -> tuple[str, str]:
    """回（讀到的那一支命令, 內容）；每一支都讀不到回兩個空字串。"""
    for command in KERNEL_LOG_COMMANDS:
        try:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                  timeout=KERNEL_LOG_TIMEOUT, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and done.stdout:
            return " ".join(command), done.stdout
    return "", ""


def _meminfo(proc: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in (proc / "meminfo").read_text(encoding="utf-8").splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[name] = int(parts[0])
    return values


def _resident_by_name(proc: Path) -> dict[str, tuple[int, int]]:
    """每一種行程名字：幾個、共佔多少 KB 實體記憶體。讀的時候行程剛好結束就跳過。"""
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for status in proc.glob("[0-9]*/status"):
        try:
            text = status.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        rss = fields.get("VmRSS", "").split()
        if not rss or not rss[0].isdigit():
            continue
        group = groups[fields.get("Name", "?").strip()]
        group[0] += 1
        group[1] += int(rss[0])
    return {name: (count, kb) for name, (count, kb) in groups.items()}


def memory_lines(proc: Path = Path("/proc")) -> list[str]:
    """整台機器還剩多少記憶體，以及佔最多的幾種行程。/proc 讀不到就照講。"""
    try:
        info = _meminfo(proc)
    except OSError:
        return ["記憶體讀不到（沒有 /proc/meminfo）"]
    gb = 1024 * 1024
    lines = [f"記憶體：共 {info.get('MemTotal', 0) / gb:.1f} GB，還可用 {info.get('MemAvailable', 0) / gb:.1f} GB，"
             f"置換區還剩 {info.get('SwapFree', 0) / gb:.1f} GB"]
    groups = sorted(_resident_by_name(proc).items(), key=lambda item: item[1][1], reverse=True)
    lines += [f"  {name}：{count} 個，共 {kb / gb:.2f} GB" for name, (count, kb) in groups[:SHOWN_PROCESS_GROUPS]]
    return lines


def exit_line(returncode: int | None) -> str:
    """工人行程怎麼結束的：負數是被訊號砍掉（9 是被強制砍掉、記憶體不夠被系統殺也是它；11 是程式自己崩潰）。"""
    if returncode is None:
        return "工人的離開碼拿不到（行程還沒收回，或不是本機子程序）"
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = "不認得的訊號"
        return f"工人被訊號 {-returncode}（{name}）砍掉"
    return f"工人自己結束，離開碼 {returncode}"


def crash_note(worker: str, returncode: int | None = None) -> list[str]:
    """工人死掉那一刻要印的幾行。"""
    lines = [f"工人 {worker} 整個死掉（{datetime.now().astimezone():%a %b %d %H:%M:%S %Y %Z}）：死後當下的記憶體與系統紀錄",
             exit_line(returncode)]
    lines += memory_lines()
    source, text = kernel_log()
    if not source:
        lines.append("系統紀錄讀不到（三支命令都沒權限、不在、逾時或讀到空的），判不出是不是被系統砍掉")
        return lines
    found = kill_lines(text)
    if not found:
        lines.append(f"系統紀錄（{source}）裡沒有砍行程、記憶體不夠或崩潰的紀錄")
        return lines
    lines.append(f"系統紀錄（{source}）裡跟砍行程、崩潰有關的最後 {min(len(found), SHOWN_KILL_LINES)} 行：")
    lines += [f"  {line}" for line in found[-SHOWN_KILL_LINES:]]
    return lines
