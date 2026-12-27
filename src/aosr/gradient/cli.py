"""牆面材料梯度搜尋命令列（#2208 直接求解）：``python -m aosr.gradient.cli start|resume|stop|endpoint|report``。

- ``start --scheme <方案檔> --purpose <用途> --root <資料夾根> --input-version <輸入版本> [--settings …] [--capabilities …]
  [--engine-commit …] [--max-steps N]``：先切網格、組固定模型、試解頭中尾三個頻點，都過才建 ``<root>/<32 位十六進位>/``
  （名字由輸入算，同一組輸入同一個資料夾），寫 ``project.json`` v2，在雙精度子行程把搜尋跑完。拒收不建資料夾。
- ``resume <資料夾>``：拿鎖、重算現在的物理身分跟 ``project.json`` 比（不同就拒收），逐格核輸入，清掉留下的 ``stop`` 記號，
  子行程照帳本接著跑（固定模型在那裡重建、核過摘要）。
- ``stop <資料夾>``：建 ``stop`` 記號，不拿鎖，回 0；子行程在下一次求值之前停。
- ``endpoint <資料夾>``：搜尋跑完之後拿鎖、起子行程做終點（:mod:`aosr.gradient.direct_finish`）：選定規格與原牆各送一次正式 04。
- ``report --folder <資料夾>``：只讀，印選了什麼、分數、兩份 04 報告在哪。

舊替身流程留下的資料夾只准看：每一個入口都在動任何檔之前拒絕，拿到鎖之後再判一次（:mod:`aosr.gradient.folder_files`）。

離開碼跟擺位搜尋命令列同一套：0 完成、1 失敗（錯誤原文寫標準錯誤）、2 參數錯、3 中斷或停止記號。
資料夾鎖：資料夾本身的描述子 ``flock``，子行程經 ``pass_fds`` 繼承；父行程只關自己那一份、不解鎖。
``start`` 在暫存名的資料夾裡先拿鎖、寫好 ``project.json`` 再換成正式名，所以看得到的資料夾一出現就有鎖：
另一個 ``start`` 撞到同名資料夾時，鎖被拿著就報「還有計算在跑」，沒被拿著就報「已存在、用 resume」，兩種都回 1。
父行程收到 SIGTERM、SIGHUP（只在 ``__main__`` 轉成中斷）就對子行程群送 SIGTERM，等它寫完 interrupted 再回 3。
建子行程那一刻把 SIGINT、SIGTERM、SIGHUP 暫時擋住（``pthread_sigmask``），建好、``process`` 拿到手才放開：
中斷不會落在「子行程已經起了、父行程還不知道它」的那一段，所以不留孤兒；子行程繼承了擋住的遮罩，入口裝好轉換之後自己放開。
``TERMINATE_GRACE_S`` 是送 SIGTERM 之後等子行程自己結束的寬限秒數，過了才 SIGKILL；它是收行程的耐心，不是精度門檻。

資料夾根由 ``--root`` 給，不放進網頁讀的 ``searches/``：網頁會把 32 位十六進位資料夾當擺位搜尋去讀，這裡沒有那邊的檔。

這一版只在處理器上算（規定表准第三階段退回處理器，核數照規定表）；顯卡、使用者材料庫、逐區可調範圍與綁定還沒接，沒有那幾格參數。
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator, Set
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Final

from aosr import runtime
from aosr.config.compute_devices import ActualCompute, allowed_cpu_cores, checked_compute, stage_cpu_cores
from aosr.config.paths import config_path
from aosr.gradient import folder_files, result_documents
from aosr.gradient.result_documents import DirectProject

EXIT_FAILED: Final = 1
EXIT_STOPPED: Final = 3
SEARCHES_DIR: Final = "searches"
TERMINATE_GRACE_S: Final = 60.0
_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
FORWARDED_SIGNALS: Final[Set[signal.Signals]] = frozenset((signal.SIGINT, signal.SIGTERM, signal.SIGHUP))


class FolderBusy(Exception):
    """拿不到資料夾鎖（還有計算在跑），或資料夾打不開；什麼都沒動。"""


def _max_steps(text: str) -> int:
    """命令列往下走步數上限（#1073）：只收正整數。"""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--max-steps 必須是正整數") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("--max-steps 必須是正整數")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.gradient.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="開始牆面材料梯度搜尋")
    start.add_argument("--scheme", type=Path, required=True, help="方案檔（座位組要一主位加六周圍點）")
    start.add_argument("--purpose", required=True, help="用途（評分設定）")
    start.add_argument("--root", type=Path, required=True, help="資料夾根（不要放在網頁讀的 searches/ 底下）")
    start.add_argument("--input-version", required=True, help="這一次輸入是哪一版（網頁預覽時算的那一個；手動跑給自己認得的字）")
    start.add_argument("--settings", type=Path, default=config_path("material_gradient.toml"))
    start.add_argument("--settings-fingerprint", default=None, metavar="SHA256",
                       help="--settings 該是哪一版（網頁按下開始那一刻的指紋）；讀到的不同就不跑")
    start.add_argument("--capabilities", type=Path, default=config_path("capabilities.toml"))
    start.add_argument("--engine-commit", default=None)
    start.add_argument("--max-steps", type=_max_steps, default=None, metavar="N",
                       help="往下走最多幾步（正整數）；不給照 --settings 那份的 [descent] max_steps；指定的值存進搜尋資料夾，接續與終點照用")
    resume = commands.add_parser("resume", help="接續")
    resume.add_argument("folder", type=Path)
    stop = commands.add_parser("stop", help="建立停止記號")
    stop.add_argument("folder", type=Path)
    endpoint = commands.add_parser("endpoint", help="終點：選定規格與原牆各算一次正式 04")
    endpoint.add_argument("folder", type=Path)
    for command in (start, resume, endpoint):
        command.add_argument("--compute-check", action="store_true",
                             help="開跑前照規定表 compute_devices.toml 比對實際用什麼跑，不合就停下報錯（網頁開的每一跑都帶）")
    report = commands.add_parser("report", help="只讀報告")
    report.add_argument("--folder", type=Path, required=True)
    return parser


@contextmanager
def _locked(folder: Path) -> Iterator[int]:
    """對資料夾描述子拿非阻塞的獨佔鎖；結束只關父邊描述子，不解鎖（子行程繼承的那一份還拿著）。"""
    try:
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise FolderBusy(f"打不開資料夾 {folder}，沒有動任何檔：{error}") from error
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FolderBusy(f"資料夾 {folder} 還有計算在跑（鎖被拿著），等它結束再試") from error
        except OSError as error:
            raise FolderBusy(f"拿不到資料夾 {folder} 的鎖，沒有動任何檔：{error}") from error
        yield descriptor
    finally:
        os.close(descriptor)


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """對子行程群送 SIGTERM（它會轉成中斷、寫 interrupted），等不到就 SIGKILL。"""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=TERMINATE_GRACE_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def search_threads() -> int:
    """直接求解一支行程用幾緒：規定表給第三階段退回處理器的核數，機器准用得少就照機器的。"""
    return min(allowed_cpu_cores(), stage_cpu_cores("gradient_search"))


def _report_compute(stage: str, label: str, threads: int) -> None:
    """``--compute-check``：讀任何檔之前先拿實際用的跟規定表比，不合就停下（老闆 12-04）。這一版一律人選了處理器。"""
    actual = ActualCompute(device="cpu", processes=1, threads_per_process=threads, chosen_cpu=True)
    sys.stderr.write(f"{label} {checked_compute(stage, actual)}\n")


def _spawn_and_wait(folder: Path, mode: str, lock_fd: int) -> int:
    """起雙精度子行程（新的行程群、繼承鎖），等它結束、把離開碼傳出來。"""
    env = runtime.child_process_env(threads=1, jax_cache_dir=runtime.inherited_jax_cache_dir())
    runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    process: subprocess.Popen[bytes] | None = None
    try:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, FORWARDED_SIGNALS)
        try:
            process = subprocess.Popen([sys.executable, "-m", "aosr.gradient.worker", str(folder), mode], env=env,
                                       start_new_session=True, pass_fds=(lock_fd,), cwd=_REPO_ROOT,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        code = process.wait()
    except KeyboardInterrupt:
        if process is not None:
            _terminate(process)
        return EXIT_STOPPED
    if code < 0:
        sys.stderr.write(f"梯度子行程被訊號 {-code} 結束（例如記憶體上限）；狀態檔停在它最後寫的那一份\n")
        return EXIT_FAILED
    return code


def _start(args: argparse.Namespace) -> int:
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.direct_start import new_project
    from aosr.gradient.start_config import refuse_changed_settings

    if args.compute_check:
        _report_compute("gradient_search", "第三階段搜材料", search_threads())
    root = args.root.resolve()
    if root.name == SEARCHES_DIR:
        raise ValueError(f"--root 不要放在 {SEARCHES_DIR}/：網頁會把裡面的資料夾當擺位搜尋讀")
    refuse_changed_settings(load_material_gradient_settings(args.settings), args.settings_fingerprint)
    scheme = args.scheme.resolve()
    project = new_project(scheme, scheme.read_bytes(), settings_path=args.settings.resolve(), capabilities_path=args.capabilities.resolve(),
                          purpose=args.purpose, input_version=args.input_version, engine_commit=args.engine_commit,
                          max_steps=args.max_steps, cpu_threads=search_threads())
    root.mkdir(parents=True, exist_ok=True)
    return _create_and_run(root, project)


def _create_and_run(root: Path, project: DirectProject) -> int:
    """暫存名資料夾裡先拿鎖、寫 ``project.json``，再換成正式名、起子行程。同名資料夾已在就拒收（不碰它）。"""
    folder = root / project.gradient_id
    if folder.exists():
        return _existing(folder)
    staging = Path(tempfile.mkdtemp(prefix=f".{project.gradient_id}-", dir=root))
    with _locked(staging) as descriptor:
        try:
            result_documents.write_json_atomic(staging / folder_files.PROJECT_FILE, project)
            staging.rename(folder)
        except BaseException:
            (staging / folder_files.PROJECT_FILE).unlink(missing_ok=True)
            staging.rmdir()
            if folder.exists():
                return _existing(folder)
            raise
        return _spawn_and_wait(folder, "start", descriptor)


def _existing(folder: Path) -> int:
    with _locked(folder):
        pass
    sys.stderr.write(f"資料夾 {folder} 已存在：同一組輸入已經開始過，要接續用 resume\n")
    return EXIT_FAILED


def _stop_marker_state(marker: Path) -> tuple[int, int, bytes] | None:
    """記下停止記號當下的 inode、mtime 與內容；用來分辨開頭留著的舊記號與核輸入期間新按的停止（3a 替-23）。"""
    try:
        info = marker.stat()
        return info.st_ino, info.st_mtime_ns, marker.read_bytes()
    except FileNotFoundError:
        return None


@contextmanager
def _stop_marker_lock(folder: Path) -> Iterator[None]:
    """只序列化停止記號的寫入與清理，輸入檢查或工作行程不持有這把鎖。"""
    with (folder / ".stop-lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def _write_stop_marker(marker: Path) -> None:
    """停止記號整份換上去：同資料夾暫存檔寫完再換名（#1922）。接續第一次讀記號不拿鎖，換名讓它只會讀到完整的舊檔或新檔；
    新記號是另一個 inode，核輸入期間按的停止一定跟開頭那份快照不同，不會被當成舊記號清掉。"""
    temporary = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(uuid.uuid4().hex + "\n", encoding="utf-8")
        temporary.replace(marker)
    finally:
        temporary.unlink(missing_ok=True)


def _resume(args: argparse.Namespace) -> int:
    folder = args.folder.resolve()
    project = result_documents.read_direct_project(folder)
    if args.compute_check:
        _report_compute("gradient_search", "第三階段搜材料", search_threads())
    with _locked(folder) as descriptor:
        folder_files.require_direct(folder)
        marker = folder / folder_files.STOP_FILE
        # 第一次只讀、不拿停止記號鎖：拿鎖要建 .stop-lock，核對拒收的接續就在資料夾多留一個檔（#1922）。
        # 停止記號是整份換上去的（_write_stop_marker），不拿鎖也讀不到寫一半的記號。
        before_stop = _stop_marker_state(marker)
        if (current := _physics_now(project)) != project.physics_identity:
            sys.stderr.write(f"物理身分跟開始時不同（現在 {current}，開始時 {project.physics_identity}），不接續\n")
            return EXIT_FAILED
        _check_inputs(project)
        with _stop_marker_lock(folder):
            after_stop = _stop_marker_state(marker)
            if after_stop is not None and after_stop != before_stop:
                sys.stderr.write("接續核對輸入期間收到停止記號，已停止\n")
                return EXIT_STOPPED
            marker.unlink(missing_ok=True)
        return _spawn_and_wait(folder, "resume", descriptor)


def _physics_now(project: DirectProject) -> str:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.reporting.physics_identity import physics_identity

    return physics_identity(capabilities=load_capabilities(project.capabilities_path),
                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def _check_inputs(project: DirectProject) -> None:
    from aosr.gradient.direct_start import check_inputs

    check_inputs(project)


def _stop(args: argparse.Namespace) -> int:
    folder = args.folder.resolve()
    result_documents.read_direct_project(folder)
    with _stop_marker_lock(folder):
        folder_files.require_direct(folder)
        _write_stop_marker(folder / folder_files.STOP_FILE)
    sys.stdout.write(f"已建停止記號 {folder / folder_files.STOP_FILE}；子行程在下一次求值之前停\n")
    return 0


def _endpoint(args: argparse.Namespace) -> int:
    """拿資料夾鎖、起終點子行程（同一條 ``_spawn_and_wait``）；結果檔核對在子行程裡做。"""
    folder = args.folder.resolve()
    result_documents.read_direct_project(folder)
    if args.compute_check:
        _report_compute("endpoint", "算終點", min(allowed_cpu_cores(), stage_cpu_cores("endpoint")))
    with _locked(folder) as descriptor:
        folder_files.require_direct(folder)
        return _spawn_and_wait(folder, "endpoint", descriptor)


def _report(args: argparse.Namespace) -> int:
    from aosr.gradient.direct_report import report_text

    sys.stdout.write(report_text(args.folder.resolve()))
    return 0


_COMMANDS: Final[dict[str, tuple[str, Callable[[argparse.Namespace], int]]]] = {
    "start": ("開始", _start), "resume": ("接續", _resume), "stop": ("停止", _stop), "endpoint": ("終點", _endpoint), "report": ("報告", _report)}


def main(argv: list[str] | None = None) -> int:
    """參數錯由 argparse 以離開碼 2 結束；其餘錯誤原文寫標準錯誤、回 1；中斷回 3。"""
    args = _parser().parse_args(argv)
    runtime.configure_calculation_jax()
    label, command = _COMMANDS[args.command]
    try:
        return command(args)
    except FolderBusy as error:
        sys.stderr.write(f"{error}\n")
        return EXIT_FAILED
    except KeyboardInterrupt:
        sys.stderr.write(f"{label}被中斷\n")
        return EXIT_STOPPED
    except Exception as error:
        sys.stderr.write(f"梯度搜尋{label}失敗：{type(error).__name__}：{error}\n")
        return EXIT_FAILED


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    for termination in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(termination, _interrupt)
    raise SystemExit(main())
