"""牆面材料梯度搜尋的雙精度子行程（#561 辛一、#2208 直接求解）：``python -m aosr.gradient.worker <資料夾> start|resume|endpoint``。

由 ``aosr.gradient.cli`` 起：環境是 ``child_process_env(threads=1)`` 再寫平台（處理器，或顯卡優先）＋雙精度，``start_new_session``，
資料夾鎖的描述子經 ``pass_fds`` 繼承（父行程不解鎖、子行程活著鎖就在）。JAX 生效的跟這一場的裝置不同就失敗、不算；
直接求解自己用幾緒照規定表（:func:`aosr.gradient.cli.search_threads`）。

``start`` 收到的是還沒定名的資料夾，裡面只有 ``start-request.json``（與材料快照）：先做六項前檢，檢到第幾項、哪幾區沒過寫在上一層的
``start-check.json``；沒過就把證據寫成上一層的 ``start-refused.json`` 離開，不寫專案檔。過了才寫 ``project.json`` 與 ``preflight.json``、
把資料夾換成正式名，同一個固定模型接著搜。``resume`` 核過輸入與前檢證據、從快取拿回（或重建）同一份模型接著搜。

狀態檔只由這裡寫：資料夾定名之後寫 running（帶自己的行程編號），收尾寫 finished／stopped／failed／interrupted；進度數字
（兩本帳記的累計求值次數、做完幾輪、最後一列的值）在寫的那一刻從帳本讀。
跑的途中每算完一次另寫 ``search-progress.json``（``search_progress``，#2137），收尾就拿掉。

起它的父行程建子行程時擋著 SIGINT、SIGTERM、SIGHUP（遮罩會繼承），所以入口裝好轉換就把這三個放開；
擋著那段收到的訊號放開時才送到，照樣轉成中斷。
訊號處理可能落在會吞例外的 gc 回呼，所以另設閂，在下一次停止檢查重拋中斷。

離開碼：0 跑完（也寫 ``result.json``）、1 失敗（錯誤原文寫標準錯誤；資料夾定名之後也記進狀態檔）、3 停止記號或中斷（SIGTERM、SIGHUP
在 ``__main__`` 轉成 KeyboardInterrupt）。停止記號在每兩次求值之間、等顯卡的時候查；帳本停在最後一列寫完整的地方。

``endpoint`` 模式做終點（:func:`aosr.gradient.direct_finish.run_direct_endpoint`），不寫狀態檔（終點不是搜尋狀態機的一段）、不看停止記號；
自己不上顯卡，``--device gpu`` 的那一張卡交給另起的正式 04 行程：0 寫完 ``endpoint.json``、1 失敗（錯誤原文寫標準錯誤）、3 中斷。
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Event
from types import FrameType
from typing import Final, Literal

from aosr import runtime
from aosr.gradient import folder_files, gpu_cards
from aosr.gradient.cli import existing_folder, search_threads
from aosr.gradient.descent import SearchStopped, StopCheck, Unestimable
from aosr.gradient.direct_cache import CACHE_PARTS, ManagedRoot
from aosr.gradient.direct_checks import CHECK_NAMES, StartRefused
from aosr.gradient.direct_finish import run_direct_endpoint
from aosr.gradient.direct_start import Compute, Prepared, cpu_compute, gpu_compute, prepared, reopened, resume_search, run_search
from aosr.gradient.folder_files import (
    LEDGER_FILE, PREFLIGHT_FILE, PROJECT_FILE, REQUEST_FILE, START_CHECK_FILE, START_REFUSED_FILE, STATUS_FILE, GradientStatus,
    StartCheckFailure, StartCheckProgress, State,
)
from aosr.gradient.formal_04 import FormalStore
from aosr.gradient.gpu import Device
from aosr.gradient.material_gradient_ledger import read_ledger
from aosr.gradient.result_documents import StartRequest, now_text, read_direct_project, write_json_atomic
from aosr.gradient.search_progress import SearchReporter
from aosr.gradient.search_steps import ledger_progress, stop_requested
from aosr.gradient.template_ledger import template_ledger_progress
from aosr.gradient.ties import TieBroken

Mode = Literal["start", "resume", "endpoint"]
MODES: Final[tuple[Mode, ...]] = ("start", "resume", "endpoint")
EXIT_DONE: Final = 0
EXIT_FAILED: Final = 1
EXIT_STOPPED: Final = 3
# 第 2 項是深度、第 3 項是材料範圍；其餘幾項跟哪一區無關。
_FAILURE_KINDS: Final[dict[int, Literal["too_deep", "material"]]] = {2: "too_deep", 3: "material"}
_INTERRUPTED: Final = Event()


def _status(folder: Path, state: State, started_at: str, message: str | None = None, *, unestimable_reason: str | None = None) -> None:
    """寫狀態檔；進度從兩本帳讀（沒有帳本或讀不開時是零、None——帳本壞了由計算本身報錯）。

    ``stop_reason`` 照舊是庚二迴圈收尾的停止原因；換樣板那段的進度是另兩欄（停止原因在 ``result.json``）。"""
    try:
        _, rows = read_ledger(folder / LEDGER_FILE)
    except (OSError, ValueError, TieBroken):
        rows = ()
    evaluations, rounds, value, reason = ledger_progress(rows)
    try:
        template_evaluations, template_rounds, _ = template_ledger_progress(folder)
    except (OSError, ValueError, TieBroken):
        template_evaluations, template_rounds = 0, 0
    write_json_atomic(folder / STATUS_FILE, GradientStatus(
        state=state, started_at=started_at, updated_at=now_text(), evaluations=evaluations, rounds_done=rounds,
        last_value=value, stop_reason=unestimable_reason or reason, template_evaluations=template_evaluations,
        template_rounds_done=template_rounds, pid=os.getpid(), message=message))


def _read_only(folder: Path, shared: Path | None) -> str | None:
    """這個資料夾不准動的原因（它自己或所屬的工作是舊流程、混版、認不出，或另外要寫的共用位置 ``shared`` 落在那種地方）；
    准動是 None。直接叫工人的也要在寫任何狀態之前過這一關（#2208）。"""
    try:
        folder_files.require_direct_in_place(folder)
        if shared is not None:
            folder_files.refuse_write_into(shared)
    except folder_files.ReadOnlyFolder as error:
        return str(error)
    return None


def _not_fresh(folder: Path) -> str | None:
    """開始只收還沒有任何紀錄的資料夾；已經有紀錄的（不論新舊）回原因，是 None 才往下。

    清前一次的進度、寫前檢紀錄都在它的上一層，所以上一層也要看（資料夾是連結時，那一層不是連過去的那一層）（#2208 R4-1）。"""
    if (standing := folder_files.folder_standing(folder)) == "direct":
        return existing_folder(folder)
    if standing != "missing":
        return str(folder_files.ReadOnlyFolder(standing))
    try:
        for place in (folder, folder.parent):
            folder_files.refuse_write_into(place)
    except folder_files.ReadOnlyFolder as error:
        return str(error)
    return None


class _Stopping:
    """停止檢查：先看收到的訊號，資料夾定名之後也看停止記號。等顯卡時也叫這一支，所以不經過進度紀錄。"""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder

    def __call__(self) -> bool:
        if _INTERRUPTED.is_set():
            raise KeyboardInterrupt
        return self.folder is not None and stop_requested(self.folder)()


def _compute(device: Device, stopping: StopCheck) -> Compute:
    """這一場用什麼算；JAX 生效的平台跟它不同就不算。"""
    expected = ("cuda,cpu" if device == "gpu" else "cpu", True)
    if runtime.jax_settings() != expected:
        raise RuntimeError(f"梯度子行程的 JAX 要是 {expected!r}，生效的是 {runtime.jax_settings()!r}")
    return gpu_compute(search_threads(), should_stop=stopping) if device == "gpu" else cpu_compute(search_threads())


def _search(folder: Path, stopping: StopCheck, search: Callable[[StopCheck], object]) -> int:
    """在定了名的資料夾裡跑一段，寫狀態檔與結果檔（結果檔由搜尋跑完時寫），回離開碼。

    初始 running 寫入也在中斷處理範圍內，寫完就中斷仍須記 interrupted。"""
    started = now_text()
    reporter: SearchReporter | None = None
    try:
        _status(folder, "running", started)
        reporter = SearchReporter(folder, started, stopping)
        search(reporter)
        _status(folder, "finished", started)
    except Unestimable as error:
        message = f"{error}；這是決定性的，接續會得到同一個結果；要換輸入或設定"
        _status(folder, "stopped", started, message, unestimable_reason=str(error))
        sys.stderr.write(f"梯度搜尋停止：{message}\n")
        return EXIT_STOPPED
    except SearchStopped:
        _status(folder, "stopped", started, "停止記號：在兩次求值之間停下，帳本停在最後一列寫完整的地方")
        sys.stderr.write("梯度搜尋已停止（停止記號）；接續用 resume\n")
        return EXIT_STOPPED
    except KeyboardInterrupt:
        _status(folder, "interrupted", started, "中斷（終止訊號）")
        sys.stderr.write("梯度搜尋被中斷；接續用 resume\n")
        return EXIT_STOPPED
    except Exception as error:
        message = f"梯度搜尋失敗：{type(error).__name__}：{error}"
        sys.stderr.write(message + "\n")
        _status(folder, "failed", started, message)
        return EXIT_FAILED
    finally:
        if reporter is not None:
            reporter.close()
    return EXIT_DONE


def _named(staging: Path, ready: Prepared) -> Path:
    """前檢過了：寫好專案檔與證據、把資料夾換成正式名。同名的已經在就拒收，不碰它。"""
    folder = staging.parent / ready.project.gradient_id
    if folder.exists():
        raise ValueError(existing_folder(folder))
    write_json_atomic(staging / PREFLIGHT_FILE, ready.check)
    write_json_atomic(staging / PROJECT_FILE, ready.project)
    try:
        staging.rename(folder)
    except OSError as error:
        if folder.exists():
            raise ValueError(existing_folder(folder)) from error
        raise
    return folder


def _begin(staging: Path) -> int:
    """照開跑請求做六項前檢，過了就定名、接著從頭搜；前檢的進度與沒過的證據寫在上一層。"""
    root, stopping, reached = staging.parent, _Stopping(), 1
    for name in (START_CHECK_FILE, START_REFUSED_FILE):  # 上一次開跑留下的，不能被當成這一次的
        (root / name).unlink(missing_ok=True)

    def checking(place: int, *failures: StartCheckFailure) -> None:
        nonlocal reached
        reached = place
        write_json_atomic(root / START_CHECK_FILE, StartCheckProgress(done=place, total=len(CHECK_NAMES), failures=failures))

    try:
        request = StartRequest.model_validate_json((staging / REQUEST_FILE).read_bytes())
        if request.model_cache is not None:
            folder_files.refuse_write_into(Path(request.model_cache, *CACHE_PARTS))
        with prepared(request, _compute(request.device, stopping), root=root, on_step=checking) as ready:
            folder = _named(staging, ready)
            stopping.folder = folder
            return _search(folder, stopping, lambda should_stop: run_search(folder, ready.project, ready.engine, should_stop=should_stop))
    except StartRefused as error:
        checking(reached, StartCheckFailure(kind=_FAILURE_KINDS.get(error.number, "other"), surfaces=error.surfaces))
        write_json_atomic(root / START_REFUSED_FILE, error.check)
        sys.stderr.write(f"梯度搜尋失敗：{error}\n")
        return EXIT_FAILED
    except (KeyboardInterrupt, SearchStopped):
        sys.stderr.write("開跑前的檢查被中斷，沒有留下搜尋資料夾\n")
        return EXIT_STOPPED
    except Exception as error:
        sys.stderr.write(f"梯度搜尋失敗：{type(error).__name__}：{error}\n")
        return EXIT_FAILED


def _continue(folder: Path, cache: ManagedRoot | None) -> int:
    """核過輸入與前檢證據，把模型開回來接著搜。"""
    stopping = _Stopping(folder)

    def search(should_stop: StopCheck) -> object:
        project = read_direct_project(folder)
        with reopened(folder, project, _compute(project.device, stopping), cache=cache) as engine:
            return resume_search(folder, project, engine, should_stop=should_stop)

    return _search(folder, stopping, search)


def run_worker(folder: Path, mode: Literal["start", "resume"], *, cache: ManagedRoot | None = None) -> int:
    """跑一次（開始或接續），回離開碼。``cache`` 只給接續用：開始的那一份寫在開跑請求裡。"""
    shared = None if cache is None else cache.path.joinpath(*CACHE_PARTS)
    refused = _not_fresh(folder) if mode == "start" else _read_only(folder, shared)
    if refused is not None:
        sys.stderr.write(f"梯度搜尋失敗：{refused}\n")
        return EXIT_FAILED
    return _begin(folder) if mode == "start" else _continue(folder, cache)


def run_endpoint_worker(folder: Path, *, device: Device = "cpu", gpu_index: int | None = None, store: Path | None = None) -> int:
    """終點一次：寫兩份方案、兩份 04 報告與 ``endpoint.json``，回離開碼；不寫狀態檔。``store`` 是幾份工作共用的 04 夾。"""
    if (refused := _read_only(folder, store)) is not None:
        sys.stderr.write(f"終點失敗：{refused}\n")
        return EXIT_FAILED
    try:
        if runtime.jax_settings() != ("cpu", True):
            raise RuntimeError(f"終點子行程要中央處理器＋雙精度，生效的是 {runtime.jax_settings()!r}")
        run_direct_endpoint(folder, device=device, gpu_index=gpu_index, store=None if store is None else FormalStore(store))
    except KeyboardInterrupt:
        sys.stderr.write("終點被中斷；endpoint.json 沒寫\n")
        return EXIT_STOPPED
    except Exception as error:
        sys.stderr.write(f"終點失敗：{type(error).__name__}：{error}\n")
        return EXIT_FAILED
    return EXIT_DONE


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.gradient.worker")
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--model-cache", type=Path, default=None)
    parser.add_argument("--clean-model-cache", action="store_true")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--gpu-index", type=gpu_cards.parse_index, default=None)
    parser.add_argument("--formal-store", type=Path, default=None)
    return parser


def worth_keeping(record: logging.LogRecord) -> bool:
    """顯卡分解器每換一頻的矩陣就提醒一句（要自己重新分解、核解有沒有收斂，兩件都做了）；一場幾萬行會把這一步的紀錄洗掉，
    所以它的提醒不印，錯誤照印。別的程式的一句都不動。"""
    return record.levelno >= logging.ERROR or "nvmath" not in Path(record.pathname).parts


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    logging.getLogger().addFilter(worth_keeping)  # 分解器沒給自己的記錄器，直接寫在最上層那一個
    folder = args.folder.resolve()
    if args.mode == "endpoint":
        return run_endpoint_worker(folder, device=args.device, gpu_index=args.gpu_index, store=args.formal_store)
    return run_worker(folder, args.mode, cache=None if args.model_cache is None else ManagedRoot(args.model_cache, args.clean_model_cache))


def _interrupt(signum: int, frame: FrameType | None) -> None:
    _INTERRUPTED.set()
    raise KeyboardInterrupt


if __name__ == "__main__":
    for termination in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(termination, _interrupt)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
    raise SystemExit(main(sys.argv[1:]))
