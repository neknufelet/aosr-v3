"""把 CI 裡一步的真實結果記成一片收據（片段），然後**原封不動**回那一步的離開碼。

跑法（雲端 `verify` 那個 job 的每一步都包一層）：

    uv run python -m governance.status.record_step --name <這一步的代號> \\
        --out-dir governance/receipts/steps -- uv run python -m governance.checks.<x> --scan-root .

**它不是裁判，是抄寫員。** 子程序回幾就回幾：0 就 0、1 就 1、2 就 2；被訊號殺掉就照 shell
的慣例回 128 加訊號號碼——沒有任何一條路會把非零翻成零。唯一的例外是雲端快到 job 上限、這一層先把子程序收掉
（``governance/status/job_deadline.py``）：那一步沒跑完，回 2、不寫片段。理由在決策紙
`docs/decisions/cloud-run-authority-and-receipts.md`：收據要寫得出「每支檢查的離開碼
與報告行」，而 GitHub 只記每一步是綠是紅，0／1／2 那三種結局（乾淨／違規／工具自壞）在
GitHub 的紀錄裡分不開。這一層只補那個細節；紅綠的權威仍是 GitHub 記的那一步結論，
`build_receipt` 會拿兩邊交叉比對，片段說 0 而 GitHub 說紅（或反過來）都會被寫進收據。

**子程序的輸出原樣轉出去，而且邊跑邊轉。** 它 stdout 印什麼、stderr 印什麼，這裡一個位元組都不改地寫回
同一條線上，CI 的 log 看起來跟沒包一樣。邊跑邊轉、不等它結束才一次倒出來：一步卡住被 job 的上限砍掉時，
先前收著的輸出原本會跟著行程一起消失（#1663 那一跑 shard-a 的考卷卡了 27 分鐘，log 上一個字都沒有，
連卡在哪一題都不知道）；現在印過的都已經在 log 上，包括 pytest 在一題跑太久時印的各執行緒堆疊
（pyproject.toml 的 faulthandler_timeout）。片段裡另存去掉終端機控制碼之後的最後幾行，
還有那一行 `scan_root=… files=… hits=…` 的判決收據（在**整段** stdout 裡從後往前找，
找不到才記 null，不編一行——只看最後幾行的話，輸出長一點那一格就變成 null，
而 null 的意思是「這一步本來就不印那一行」，兩件事會混在一起）。
這裡刻意不用 print：規矩卡 style-guard 只准輸出層 print，而這一段不是這支程式自己要說的話，
是子程序說的話——原樣轉發，不是紀錄。

**這一層自己被砍時，片段也要留得下來（#935）。** 平台取消或 job 撞上 `timeout-minutes` 時，會對這一步送訊號
（先 SIGINT、再 SIGTERM）。沒有人接的話這一層當場死掉：子程序變孤兒、片段一片都沒有，收據裡少一格，
log 上只剩一行「The operation was canceled.」。所以這一層把那兩個訊號接下來——先收掉子程序整棵行程樹、
等輸出轉完、把片段寫出來，再照 128 加訊號號碼離開。片段上寫的是「這一步被訊號砍掉」，不是「跑完」：
被砍掉的那一步不准留下一片看起來綠的收據。

**片段寫在版控樹裡一個被忽略的目錄。** `governance/receipts/` 在 `.gitignore` 裡（pytest 的
junit 收據早就住那裡），不會被任何檢查列舉到，也不會被推進主線；雲端那一跑跑完把整個目錄
上傳成 artifact，`status.yml` 的 receipt job 再把它跟 GitHub 記的結論合成一份收據推到 `status` 分支。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType
from typing import IO, BinaryIO, Callable

from governance.exit_codes import TOOL_BROKEN, ToolBroken, note
from governance.status.job_deadline import DRAIN_AFTER_STOP_S, Watch, _signal_all, _stat_fields, descendants, stop_at

# 判決收據那一行的形狀（governance/exit_codes.py 的 report() 印的）。
REPORT_RE = re.compile(r"^scan_root=.* files=\d+ hits=\d+$")
# 終端機控制碼（顏色、游標）。片段裡存的是去掉它們之後的字，log 上原樣轉出去的不動。
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# 被訊號殺掉時回的離開碼：shell 的慣例是 128 加訊號號碼。
SIGNAL_EXIT_BASE = 128
# 邊跑邊轉時一次最多讀多少位元組（只影響轉發的顆粒，不影響內容）。
PUMP_CHUNK = 65536
# 平台砍掉這一步時送來的訊號：取消與逾時都是先 SIGINT、再 SIGTERM。
TERMINATION_SIGNALS = (signal.SIGINT, signal.SIGTERM)
# 被砍之後等幾秒讓子程序自己收，再強制收掉整棵子行程樹（平台下一個訊號之前要寫得完片段）。
INTERRUPT_GRACE_S = 3.0
# 收子行程樹時讀的行程表。
PROC_ROOT = Path("/proc")
# 訊號處理器的形狀（signal.signal 收的型別；這裡不寫 Any，標註位置不准出現）。
Handler = Callable[[int, FrameType | None], object]
FRAGMENT_SCHEMA = 2


@dataclass(frozen=True)
class Fragment:
    """一步的真實結果。欄位全是這一跑量到的，沒有一格是推測。"""

    schema: int
    name: str
    run_id: str | None
    run_attempt: str | None
    job: str | None
    output: dict[str, object] | None
    argv: tuple[str, ...]
    started: str  # UTC ISO 8601
    seconds: float
    exit_code: int  # 回給 CI 的那個數（被訊號殺掉時是 128 加訊號號碼）
    signal: int | None  # 被哪個訊號殺掉；正常結束是 None
    report: str | None  # `scan_root=… files=… hits=…` 那一行；子程序沒印就是 None
    stdout_tail: tuple[str, ...]
    stderr_tail: tuple[str, ...]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """命令列參數。`--` 後面整段是要跑的子程序，一個字都不解讀。"""
    parser = argparse.ArgumentParser(
        description="跑一步、把它的真實結果記成一片收據、原封不動回它的離開碼",
    )
    parser.add_argument("--name", required=True, help="這一步的代號（片段檔名，一步一個）")
    parser.add_argument("--output", help="子程序結束後記下這個檔的雜湊與大小")
    parser.add_argument("--out-dir", required=True, help="片段寫到哪個目錄")
    parser.add_argument(
        "--tail-lines",
        type=int,
        default=30,
        help="片段裡各存 stdout／stderr 的最後幾行（去掉終端機控制碼）",
    )
    parser.add_argument("child", nargs=argparse.REMAINDER, help="-- 後面：要跑的子程序")
    args = parser.parse_args(argv)
    # argparse 的 REMAINDER 會把那個 `--` 一起留下來，這裡把它剝掉（子程序的第一個字才是命令）。
    if args.child and args.child[0] == "--":
        args.child = args.child[1:]
    if not args.child:
        parser.error("-- 後面要接一個子程序")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        parser.error(f"--name 只准 ASCII 字母、數字、_ . -：{args.name!r}")
    return args


def clean_lines(raw: bytes) -> tuple[str, ...]:
    """去掉終端機控制碼之後的每一行。解不開的位元組用替代字，不炸。"""
    text = ANSI_RE.sub("", raw.decode("utf-8", "replace"))
    return tuple(ln.rstrip() for ln in text.splitlines())


def clean_tail(raw: bytes, rows: int) -> tuple[str, ...]:
    """去掉終端機控制碼之後的最後幾行。"""
    lines = clean_lines(raw)
    return lines[-rows:] if rows > 0 else ()


def find_report(stdout_lines: Sequence[str]) -> str | None:
    """找判決收據那一行（最後一個符合形狀的）。沒有就 None。

    餵進來的是**整段** stdout，不是最後幾行：判決那一行印在哪裡由被包的那支程式決定，
    後面接幾行輸出也由它決定。原本只看最後 200 行，那個數字是猜的——輸出比它長一點，
    收據上那一格就變成 null，而 null 的意思是「這一步本來就不印那一行」，兩件事混在一起。
    從後往前找，第一個符合形狀的就是它。
    """
    for line in reversed(stdout_lines):
        if REPORT_RE.match(line):
            return line
    return None


def exit_code_of(returncode: int) -> tuple[int, int | None]:
    """子程序的 returncode 翻成（回給 CI 的離開碼, 訊號號碼）。負數就是被訊號殺掉。"""
    if returncode < 0:
        return SIGNAL_EXIT_BASE - returncode, -returncode
    return returncode, None


def tree_of(pid: int) -> dict[int, str]:
    """子程序自己與它底下整棵；pid 對啟動時脈。跟 job_deadline 的 Watch 同一份算法，這裡不另寫一份。"""
    tree: dict[int, str] = {}
    fields = _stat_fields(PROC_ROOT, pid)
    if fields is not None and len(fields) > 19:
        tree[pid] = fields[19]
    tree.update(descendants(pid, PROC_ROOT))
    return tree


class Termination:
    """這一層被平台砍掉的紀錄與處置。

    訊號一來就收掉子程序整棵行程樹（先送同一個訊號，等一下還在就強制收掉），第二次訊號直接強制收。
    取消以第一個訊號為準。直接子程序退出後，收尾仍可能在等後代關閉管線，這時也要記下取消。
    """

    def __init__(self) -> None:
        self.signal: int | None = None
        self.at: float | None = None
        self.child: int | None = None
        self._kill_timer: threading.Timer | None = None

    def watch(self, pid: int) -> None:
        """子程序開好了：從現在起訊號一來就連它一起收。"""
        self.child = pid

    def release(self) -> None:
        """直接子程序已經結束，之後的訊號不再向它送出。"""
        self.child = None

    def waited_for(self, seconds: float) -> bool:
        return self.at is not None and time.monotonic() - self.at > seconds

    def handle(self, number: int, _frame: FrameType | None) -> None:
        if self.signal is not None:
            if self.child is not None:
                _signal_all(tree_of(self.child), signal.SIGKILL, PROC_ROOT)
            return
        self.signal = number
        self.at = time.monotonic()
        if self.child is None:
            return
        first = tree_of(self.child)
        _signal_all(first, number, PROC_ROOT)
        self._kill_timer = threading.Timer(
            INTERRUPT_GRACE_S, _signal_all, args=({**first, **tree_of(self.child)}, signal.SIGKILL, PROC_ROOT),
        )
        self._kill_timer.daemon = True
        self._kill_timer.start()

    @contextmanager
    def installed(self) -> Iterator[None]:
        """把兩個訊號接下來，離開時還回去。不在主緒（沒有訊號可接）就照原本那樣跑。"""
        previous: dict[int, Handler | int | None] = {}
        for number in TERMINATION_SIGNALS:
            try:
                previous[number] = signal.signal(number, self.handle)
            except ValueError:
                continue
        try:
            yield
        finally:
            # 直接子程序和管線都可能先結束，已記下的後代仍要等強殺送完。
            if self._kill_timer is not None:
                self._kill_timer.join()
            for signum, handler in previous.items():
                signal.signal(signum, signal.SIG_DFL if handler is None else handler)


def pump(source: IO[bytes], sink: BinaryIO, kept: list[bytes], broken: list[OSError]) -> None:
    """讀到一段就原樣寫到 ``sink``、馬上沖出去，同時留一份；讀到檔尾（子程序關掉那一條）才回。

    寫不出去（例如 log 那一頭先關了）就記進 ``broken``、不再轉，但照樣讀完：不讀的話子程序寫滿管線會卡住，
    這一層等不到它結束。轉不完整的那一步由呼叫端判成「記不下來」（離開碼 2），不寫一片看起來完整的片段。
    """
    while chunk := os.read(source.fileno(), PUMP_CHUNK):
        kept.append(chunk)
        if broken:
            continue
        try:
            sink.write(chunk)
            sink.flush()
        except OSError as exc:
            broken.append(exc)


def drain(thread: threading.Thread, watch: Watch | None, interruption: Termination | None = None) -> None:
    """等轉發輸出的緒讀完。收手之後還有行程佔著管線（強制收掉也收不到的）就最多再等一下，不讓這一步卡到 job 上限。
    被訊號砍掉時也一樣：片段要留得下來，不等一條沒有人讀的管線。"""
    while thread.is_alive():
        thread.join(1.0)
        if watch is not None and watch.stopped_for(DRAIN_AFTER_STOP_S + watch.grace):
            return
        if interruption is not None and interruption.waited_for(INTERRUPT_GRACE_S + DRAIN_AFTER_STOP_S):
            return


def build_fragment(name: str, child: Sequence[str], output: str | None, started: str, seconds: float,
                   returncode: int, stdout: bytes, stderr: bytes, tail_lines: int,
                   interruption: Termination | None) -> Fragment:
    """把量到的東西組成一片。被訊號砍掉的那一步，離開碼與訊號欄記的是砍掉這一層的那個訊號，
    不是子程序自己結束的那個數——那一步沒跑完，不准留下一片看起來綠的收據。"""
    exit_code, signal_number = exit_code_of(returncode)
    if interruption is not None and interruption.signal is not None:
        exit_code, signal_number = SIGNAL_EXIT_BASE + interruption.signal, interruption.signal
    return Fragment(
        schema=FRAGMENT_SCHEMA,
        name=name,
        run_id=os.environ.get("GITHUB_RUN_ID"),
        run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
        job=os.environ.get("GITHUB_JOB"),
        output=output_evidence(output),
        argv=tuple(child),
        started=started,
        seconds=seconds,
        exit_code=exit_code,
        signal=signal_number,
        report=find_report(clean_lines(stdout)),
        stdout_tail=clean_tail(stdout, tail_lines),
        stderr_tail=clean_tail(stderr, tail_lines),
    )


def run_child(child: Sequence[str], name: str, tail_lines: int, output: str | None = None,
              environ: Mapping[str, str] | None = None, interruption: Termination | None = None) -> Fragment:
    """跑子程序、把輸出原樣轉出去、量出片段。子程序叫不動就 ToolBroken。"""
    environ = os.environ if environ is None else environ
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.monotonic()
    on_actions = environ.get("GITHUB_ACTIONS") == "true"
    try:
        proc = subprocess.Popen([*child], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise ToolBroken(f"這一步的子程序叫不動：{child[0]}（{exc}）") from exc
    assert proc.stdout is not None and proc.stderr is not None
    # 原樣轉發：這是子程序說的話，不是這支程式的紀錄（見檔頭）。兩條各一個緒，讀到就轉、同時留一份量片段。
    # 一條轉不出去不牽連另一條（各記各的），任一條壞了整步就記不下來。緒設成背景緒：這一層被中斷時
    # 孫行程可能還佔著管線，不讓讀管線的緒拖住這一層結束。
    kept: dict[str, list[bytes]] = {"stdout": [], "stderr": []}
    broken: dict[str, list[OSError]] = {"stdout": [], "stderr": []}
    pumps = [threading.Thread(target=pump, args=(proc.stdout, sys.stdout.buffer, kept["stdout"], broken["stdout"]), daemon=True),
             threading.Thread(target=pump, args=(proc.stderr, sys.stderr.buffer, kept["stderr"], broken["stderr"]), daemon=True)]
    for thread in pumps:
        thread.start()
    # 雲端上另起一支看守緒：定時印記憶體那一行，快到 job 上限時先收掉這一步（見 job_deadline）。
    watch = None
    if on_actions:
        deadline, why = stop_at(environ)
        note(f"這一步的收手時刻：{'沒有' if deadline is None else time.strftime('%H:%M:%S', time.gmtime(deadline)) + ' UTC'}（{why}）")
        watch = Watch(proc.pid, deadline, note)
        watch.start()
    if interruption is not None:
        interruption.watch(proc.pid)
    try:
        returncode = proc.wait()
        if interruption is not None:
            interruption.release()
        for thread in pumps:
            drain(thread, watch, interruption)
    except BaseException:
        # 這一層自己被中斷（例如 Ctrl-C）：子程序跟著收掉，不留一支沒人等的行程。
        proc.kill()
        raise
    finally:
        if watch is not None:
            watch.finish()
        proc.stdout.close()
        proc.stderr.close()
    cancelled = interruption is not None and interruption.signal is not None
    # 被砍掉的那一步不走下面兩道「不算數」：片段上已經寫明是被訊號砍掉的，這一格的用處正是留證據。
    if not cancelled:
        if watch is not None and watch.stopped:
            raise ToolBroken(f"快到 job 上限，這一步被先收掉了（子程序離開碼 {returncode}），沒跑完，片段不算數")
        if broken["stdout"] or broken["stderr"]:
            errors = "；".join(f"{stream}：{errs[0]}" for stream, errs in broken.items() if errs)
            raise ToolBroken(f"子程序的輸出沒有完整轉到 log（{errors}），子程序離開碼 {returncode}，這一步的片段不算數")
    seconds = round(time.monotonic() - clock, 3)
    # 轉發的緒可能還在收尾：先複製一份再接起來，不跟它搶同一個 list。
    stdout, stderr = b"".join(tuple(kept["stdout"])), b"".join(tuple(kept["stderr"]))
    return build_fragment(name, child, output, started, seconds, returncode, stdout, stderr, tail_lines, interruption)


def output_evidence(path: str | None) -> dict[str, object] | None:
    """只量子程序結束後的檔；缺檔照實記，讀不開則記錄不算數。"""
    if path is None:
        return None
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return {"path": path, "sha256": None, "bytes": None}
    except (OSError, ValueError) as exc:
        raise ToolBroken(f"output {path!r}: 讀不開，實際 {exc}") from exc
    return {"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _save_fragment(target: Path, fragment: Fragment) -> None:
    target.write_text(json.dumps(asdict(fragment), ensure_ascii=False, indent=1), encoding="utf-8")


def write_fragment(out_dir: Path, fragment: Fragment) -> Path:
    """一步一片，同名第二片就是 workflow 寫錯了，不覆蓋、回 2。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{fragment.name}.json"
    if target.exists():
        raise ToolBroken(
            f"片段 {target} 已經存在——同一跑裡兩步用了同一個 --name {fragment.name!r}，"
            "分不出哪一片是哪一步，這一跑的收據不算數"
        )
    _save_fragment(target, fragment)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """入口。回子程序的離開碼；只有「記不下來」這一種情況回 2。"""
    args = parse_args(argv)
    guard = Termination()
    try:
        # 訊號接著一直守到片段寫完：被砍的這一步，片段寫出來才算留得下來（#935）。
        with guard.installed():
            fragment = run_child(args.child, args.name, args.tail_lines, args.output, interruption=guard)
            target = write_fragment(Path(args.out_dir), fragment)
            # 證據蒐集與寫檔都可能收到第一個取消訊號。只修正這一跑剛寫的片段，保留已蒐集的證據。
            if guard.signal is not None and fragment.signal != guard.signal:
                fragment = replace(fragment, exit_code=SIGNAL_EXIT_BASE + guard.signal, signal=guard.signal)
                _save_fragment(target, fragment)
    except ToolBroken as exc:
        note(f"這一步的收據記不下來，離開碼 2（工具自壞）：{exc}")
        return TOOL_BROKEN
    if guard.signal is not None and fragment.signal == guard.signal:
        note(f"這一步被訊號 {fragment.signal} 砍掉：片段 {target.name} 照實記成離開碼 {fragment.exit_code}")
    else:
        note(f"片段 {target.name}：離開碼 {fragment.exit_code}，{fragment.seconds} 秒")
    return fragment.exit_code


if __name__ == "__main__":
    sys.exit(main())
