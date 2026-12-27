"""網頁開的第三階段搜尋，在獨立服務裡真正跑的那一層（#1093）。

``python -m aosr.gui.gradient_exec <離開碼檔> <輸出檔> -- <命令列…>``：把命令列開成子行程（輸出與錯誤都寫進輸出檔）、
等它結束、把離開碼寫成一個小檔（先寫暫存檔再換名）。網頁只看這個小檔與服務還在不在，不記任何行程狀態在記憶體裡，
所以網頁重開也接得回來。

停止：服務照 ``KillMode=mixed`` 只把 SIGTERM 送給這一層；這一層轉一次給子行程（搜尋命令列會把它轉成中斷、
收好工作行程、回「已停止」），自己不先走，等子行程收完才照實寫離開碼。不對整組送：命令列收到兩次 SIGTERM
會在收尾一半時再被打斷。子行程被訊號殺掉時離開碼記成負的訊號號碼（照 ``subprocess`` 的慣例）；
若已轉送停止、子行程卻以 Python 未處理的 KeyboardInterrupt 離開，記成停止碼。

``--then``（#2114「做完自動接著做」才有）：``… <離開碼檔> <輸出檔> --then <另一支…> -- <命令列…>``，命令列結束、離開碼寫好之後，
在同一個服務裡再叫另一支，由它決定下一步開不開。收過訊號、或命令列回「已停止」就不叫。它的離開碼與輸出另寫
``<n>.carry.exit.json``、``<n>.carry.log``，這一步自己的兩份不動。

``--permit <准跑記號>``（#2095，排在最前面）：網頁送出服務之前先放好的一個空檔，放在整台共用的執行期資料夾，不在工作資料夾。
服務一起來先拿走它，拿到才跑命令；網頁開服務沒開成（逾時多半只是晚到）就換網頁拿走，拿到就是撤銷，之後才起來的服務找不到
記號就自己退出，什麼檔都不寫。刪檔只有一方會成功，中間沒有空檔。建替身的服務沒帶這一格，照舊。

拿准跑記號、開輸出檔之前先判權（#2208）：這一步所屬的工作是舊流程的（或認不出），就原樣退出，記號、輸出檔、離開碼都不碰。
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.gradient import folder_files

# 命令列回「已停止」的離開碼（同 ``aosr.gradient.cli.EXIT_STOPPED``；那一支載入搜尋本體，這一層不載）。
EXIT_STOPPED = 3
FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_LOG = logging.getLogger(__name__)


class StepExit(BaseModel):
    """一步的結束紀錄：子行程的離開碼（開不起來是 None，原因在 ``error``）、收到過哪些訊號、結束時間（epoch 秒）。
    ``unanswered``：開服務逾時、當下查到不在，服務可能晚一點才起來（#2097）；沒有這一格的是明確沒開起來。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    exit_code: int | None
    error: str | None = None
    signals: tuple[int, ...] = ()
    finished_at: float
    unanswered: bool = Field(default=False, exclude_if=lambda value: not value)


class LostExit(StepExit):
    """離開碼檔在、內容卻拿不到（讀不懂，或沒有權限讀）：這一步跑過，怎麼結束的不知道。只在記憶體裡，不寫回檔案。"""


def write_exit(path: Path, record: StepExit) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(record.model_dump_json())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def launch_timed_out(error: BaseException) -> bool:
    """開服務是不是逾時沒回應（正式那一層會再包一層 ``LaunchFailed``）；其餘的錯是明確被拒。"""
    return isinstance(error, subprocess.TimeoutExpired) or isinstance(error.__cause__, subprocess.TimeoutExpired)


def classify_launch_error(
    error: BaseException,
    *,
    is_active: Callable[[], bool],
    has_exit: Callable[[], bool],
) -> Literal["running", "failed", "unknown"]:
    """啟動指令遇錯時判服務實際狀態：非逾時直接算 failed；逾時先查離開碼與服務，確定沒起來才算 failed。

    查離開碼檔或服務狀態失敗時仍繼續查（#1746 L2）。任一查詢確認服務有啟動就算 running。
    若沒有查到啟動證據、又有查詢失敗，回 unknown，讓呼叫端顯示白話錯誤並保留離開碼檔。
    """
    if not launch_timed_out(error):
        return "failed"
    uncertain = False
    # 再查一次離開碼，涵蓋服務在查狀態期間剛結束的情況。
    for label, probe in (("離開碼紀錄", has_exit), ("服務狀態", is_active), ("離開碼紀錄", has_exit)):
        try:
            if probe():
                return "running"
        except Exception:
            _LOG.warning("開跑逾時後查詢%s失敗", label, exc_info=True)
            uncertain = True
    return "unknown" if uncertain else "failed"


def take(permit: Path) -> bool:
    """拿走准跑記號，只有一方拿得到：服務拿到才跑，網頁拿到就是撤銷（那個服務之後不管什麼時候起來都不會跑）。
    回假＝別人先拿走了；拿不掉照丟 ``OSError``，服務就不跑，網頁當成還不確定。"""
    try:
        permit.unlink()
    except FileNotFoundError:
        return False
    return True


POLL_S = 0.5


def run_step(record: Path, log: Path, command: list[str], *, received: list[int] | None = None) -> int:
    """處置只把訊號記下來；轉給子行程由主迴圈做、只做一次（處置裡送會在重入時送兩次）。

    ``received`` 給了就記進那一份（連著跑好幾步的那一層用同一份，步與步之間收到的訊號也看得到，#700）；
    開跑前那一份已經有訊號時，子行程一起來就轉一次。
    """
    if received is None:
        received = []

    def remember(signum: int, frame: FrameType | None) -> None:
        received.append(signum)

    for number in FORWARDED:
        signal.signal(number, remember)
    with log.open("ab") as stream:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as error:
            write_exit(record, StepExit(exit_code=None, error=f"{type(error).__name__}：{error}", finished_at=time.time()))
            return 1
        forwarded = False
        code: int | None = None
        while True:
            if received and not forwarded:
                process.send_signal(received[0])
                forwarded = True
            try:
                code = process.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                continue
    assert code is not None
    if forwarded and code == -signal.SIGINT:
        code = EXIT_STOPPED
    write_exit(record, StepExit(exit_code=code, signals=tuple(received), finished_at=time.time()))
    return 0


def run_then(record: Path, log: Path, command: list[str], then: list[str]) -> int:
    """先跑這一步，沒被停掉才叫另一支；兩支收到的訊號記在同一份，步與步之間收到的停止也算數。"""
    received: list[int] = []
    code = run_step(record, log, command, received=received)
    ended = StepExit.model_validate_json(record.read_text(encoding="utf-8"))
    if received or ended.exit_code == EXIT_STOPPED:
        return code
    index = record.name.removesuffix(".exit.json")
    run_step(record.with_name(f"{index}.carry.exit.json"), log.with_name(f"{index}.carry.log"), then, received=received)
    return code


def _refusal(record: Path, *, permitted: bool) -> str | None:
    """這一步所屬的工作不准動就回原因。帶准跑記號的一定是材料搜尋的工作；沒帶的（建計算資料）只有真的認出別的紀錄才擋。"""
    standing = folder_files.job_standing(record.resolve().parent.parent)
    allowed = folder_files.admits(standing) or (standing == "missing" and not permitted)
    return None if allowed else str(folder_files.ReadOnlyFolder(standing))


def main(argv: list[str]) -> int:
    then: list[str] = []
    permit: Path | None = None
    if argv[2:3] == ["--permit"] and len(argv) > 3:
        permit, argv = Path(argv[3]), [*argv[:2], *argv[4:]]
    if argv[2:3] == ["--then"] and "--" in argv:
        cut = argv.index("--")
        then, argv = argv[3:cut], [*argv[:2], *argv[cut:]]
    if len(argv) < 4 or argv[2] != "--":
        sys.stderr.write("用法：python -m aosr.gui.gradient_exec <離開碼檔> <輸出檔> [--permit <准跑記號>] [--then <另一支…>] -- <命令列…>\n")
        return 2
    record, log, command = Path(argv[0]), Path(argv[1]), argv[3:]
    if (refused := _refusal(record, permitted=permit is not None)) is not None:
        sys.stderr.write(f"這一步不跑：{refused}\n")
        return 1
    if permit is not None and not take(permit):
        sys.stderr.write(f"這一步已經撤銷，服務晚到，不跑：{record}\n")
        return EXIT_STOPPED
    return run_then(record, log, command, then) if then else run_step(record, log, command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
