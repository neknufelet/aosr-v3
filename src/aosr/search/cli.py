"""搜尋命令列：開始、接續、停止；正常結果只在搜尋資料夾的狀態檔與離開碼。

出錯時把錯誤原文寫到標準錯誤（主對話判斷：出錯就報錯看原文，搜尋資料夾還沒建好時也看得到）。
達到停止條件、因預算停止、使用者停止回 0；失敗回 1；參數錯誤回 2；中斷回 3；因單題時間上限暫停回 4。
"""

from __future__ import annotations

from aosr import runtime

import argparse
import json
import fcntl
import os
import signal
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import date
from importlib.metadata import version
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, TypeAlias, cast

import optuna

from aosr.config.capabilities import load_capabilities
from aosr.config import compute_devices
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.evaluation import purpose_settings
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.scheme import load_scheme
from aosr.search.report import build_report, render_text
from aosr.search.refine_run import refine_search, refinement_status
from aosr.search.run import Compute, SearchStatus, _write_status, resume_search, start_search
from aosr.search.settings import SearchSettings
from aosr.search.select import select_refined
from aosr.search.store import SearchIdentity, SearchStore, fill_settings_document
from aosr.reporting.fem_devices import FemStage, fem_cores
from aosr.search.worker import SubprocessCompute
from aosr.search.feedback import feedback_search
from aosr.search.outer import auto_search
from aosr.search.modal_attach import (
    DEFAULT_RUNNER, STOPPED_NOTE, AttachmentRecorded, attach_modal, record_attachment_error, write_stderr,
)
from aosr.search.outer_status import OUTER_MESSAGES, snapshot_of
from aosr.search.crossover_sensitivity import attach_crossover, record_crossover_error
from aosr.search.crossover_record import STOPPED_NOTE as CROSSOVER_STOPPED_NOTE
from aosr.search.placement_stability_attach import (
    ComputeFactory as StabilityComputeFactory, attach_stability, record_stability_error,
)
from aosr.search.placement_stability_record import STOPPED_NOTE as STABILITY_STOPPED_NOTE

if TYPE_CHECKING:
    from aosr.search.stage_one_worker import StageOneComputeFunction

StageOneComputeFactory: TypeAlias = Callable[[SearchStore, Path, str], "StageOneComputeFunction"]
ComputeFactory: TypeAlias = Callable[[SearchStore, Path, str], Compute]


class _SearchBusy(Exception):
    """拿不到資料夾鎖（尚有父或子行程持鎖，或資料夾打不開、拿鎖本身出錯），拒絕入口且保留所有狀態。"""


def _stderr(text: str) -> None:
    write_stderr(text)


def _stop_notice(store: SearchStore) -> None:
    try:
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    except (OSError, ValueError):
        return
    if status.outer.conclusion is not None and status.outer.snapshot == snapshot_of(status):
        _stderr(f"這個搜尋已有外圈結論（{OUTER_MESSAGES[status.outer.conclusion]}）；停止記號照樣建立，"
                "下一次 auto 會照停止記號判成使用者停止。只是要停正在補的低頻診斷、交接敏感度或擺位穩定性，"
                "請改對 auto 行程送 SIGTERM（終止訊號）\n")


@contextmanager
def _search_lock(store: SearchStore) -> Iterator[int]:
    """鎖搜尋資料夾本身；只關父邊描述子，不主動解鎖，繼承的子行程仍持有同一把鎖。

    拿鎖的任何錯都照「拿不到」收：沒拿到鎖就不准寫狀態（複查：權限不足被當成搜尋失敗寫進狀態，搜尋接不回來）。
    """
    try:
        descriptor = store.open_folder_lock()
    except OSError as error:
        raise _SearchBusy(f"拿不到搜尋資料夾的鎖，沒有動任何檔：{error}") from error
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise _SearchBusy("這個搜尋資料夾還有計算在跑（可能是上一次被強制結束後留下的子行程），等它結束再試") from error
        except OSError as error:
            raise _SearchBusy(f"拿不到搜尋資料夾的鎖，沒有動任何檔：{error}") from error
        yield descriptor
    finally:
        os.close(descriptor)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.search.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="開始搜尋")
    start.add_argument("--project", type=Path, required=True)
    start.add_argument("--settings", type=Path, required=True)
    start.add_argument("--root", type=Path, required=True)
    start.add_argument("--id-file", type=Path, help="建好資料夾後把搜尋代號寫進這個檔（網頁開的搜尋用）")
    resume = commands.add_parser("resume", help="接續進行中的搜尋")
    resume.add_argument("search", type=Path)
    refine = commands.add_parser("refine", help="接續細算與重排已停的搜尋")
    refine.add_argument("search", type=Path)
    refine.add_argument("--modal-cache-dir", type=Path, help="第一階段入選後檢查與網頁共用的低頻模態快取資料夾")
    auto = commands.add_parser("auto", help="自動接續搜尋、細算與回饋，寫外圈結論")
    auto.add_argument("search", type=Path)
    auto.add_argument("--modal-cache-dir", type=Path, required=True, help="網頁與搜尋共用的低頻模態快取資料夾")
    for command in (start, resume, refine, auto):
        command.add_argument("--engine-commit", required=True)
        command.add_argument("--capabilities", type=Path, default=config_path("capabilities.toml"))
    stop = commands.add_parser("stop", help="建立停止記號")
    stop.add_argument("search", type=Path)
    stop.add_argument("--refine", action="store_true", help="只停止細算")
    report = commands.add_parser("report", help="只讀搜尋報告")
    report.add_argument("--search", type=Path, required=True)
    report.add_argument("--contracts", type=Path, default=default_precision_contracts_path(), help="精度契約登記簿")
    select = commands.add_parser("select", help="把選中的細算結果放進結果清單")
    select.add_argument("search", type=Path)
    choice = select.add_mutually_exclusive_group(required=True)
    choice.add_argument("--trial", type=int)
    choice.add_argument("--baseline", action="store_true")
    select.add_argument("--data-dir", type=Path, required=True)
    feedback = commands.add_parser("feedback", help="只記事件與輪次，排入細算第一名附近的搜尋點")
    feedback.add_argument("search", type=Path)
    return parser


def _identity(purpose: str, capabilities: Path) -> SearchIdentity:
    """每批重新讀能力表、指向性與用途設定，身分不同就中斷。"""
    runtime.configure_calculation_jax()
    fingerprint = calculation_fingerprint(capabilities_path=capabilities)
    table = load_capabilities(capabilities)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    physics = physics_identity(capabilities=table, directivity=directivity)
    settings = purpose_settings(config_path("quality_targets.toml"), purpose)
    return SearchIdentity(physics, fingerprint, settings)


def _create(args: argparse.Namespace) -> SearchStore:
    id_file = getattr(args, "id_file", None)  # 考卷直接叫 _create 時給的參數沒有這一格
    if id_file is not None:
        _refuse_id_file_on_inputs(id_file, args.project, args.settings)
    project = load_scheme(args.project)
    settings = SearchSettings.model_validate(fill_settings_document(project, json.loads(args.settings.read_bytes())))
    identity = _identity(project.purpose, args.capabilities)
    versions = {"python": sys.version, "optuna": version("optuna"), "numpy": version("numpy")}
    store = SearchStore.create(args.root, project=project, settings=settings,
                               identity=identity, versions=versions)
    if id_file is not None:
        _write_id_file(id_file, store.search_id)
    return store


def _refuse_id_file_on_inputs(id_file: Path, *inputs: Path) -> None:
    """代號檔不准就是方案檔或設定檔本身：建完資料夾會把整份輸入換成一行代號（Astra 補審第十批 #1129 r1-3）。
    建資料夾之前就拒，輸入一個位元都不動。同一個檔換個寫法（``./``、符號連結、硬連結）也算同一個。"""
    target = id_file.resolve()
    for given in inputs:
        same = target == given.resolve() or (id_file.exists() and given.exists() and id_file.samefile(given))
        if same:
            raise ValueError(f"--id-file（建好資料夾後寫搜尋代號的代號檔）指到輸入檔 {given} 本身，會把它蓋成一行代號；請換一個檔名")


def _write_id_file(path: Path, search_id: str) -> None:
    """新資料夾的代號寫成一個小檔（先寫暫存檔再換名）：網頁開的搜尋靠它認得自己開的是哪一個資料夾（#700）。
    暫存檔用不會撞名的名字，旁邊剛好有同名檔也不蓋掉它（Astra 補審第十批 #1129 r2-N1）。"""
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            # mkstemp 只給 0600；照舊跟著 umask（跟原本 write_text 開新檔一樣的權限），同機的網頁與命令列都讀得到。
            mask = os.umask(0)
            os.umask(mask)
            os.fchmod(stream.fileno(), 0o666 & ~mask)
            stream.write(search_id + "\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fem(stage: FemStage) -> runtime.FemCompute | None:
    """低頻有限元素裝置：網頁開搜尋時寫在環境裡（#1639），照它排分片；處理器核心數照規定表這一段。手動命令列沒寫就走舊排版。"""
    compute = runtime.fem_compute()
    if not compute.explicit:
        return None
    if compute.device == "gpu":
        cores = compute_devices.load_compute_devices().spec(stage).downgrade_cpu_cores
        return runtime.FemCompute("gpu", compute.cpu_cores if cores is None else cores)
    return runtime.FemCompute("cpu", fem_cores(stage))


def _compute(store: SearchStore, capabilities: Path, commit: str, *, lock_fd: int | None = None,
             fem_root: Path | None = None) -> Compute:
    return SubprocessCompute(capabilities_path=capabilities, engine_commit=commit,
                             search_id=store.search_id, fem_root=fem_root if fem_root is not None else store.fem_path, lock_fd=lock_fd,
                             fem=_fem("placement_search_fem"),
                             room_prep_root=store.room_prep_path, physics_identity=store.identity.physics_identity)


def _command_failure_prefix(command: str) -> str:
    """命令列錯誤出口的動作名稱（#1811）：auto 是自動外圈、refine 細算、feedback 回饋、report 報告，
    其餘（start／resume）是搜尋——跟 :func:`_failed` 既有的「搜尋失敗：」一致。"""
    return {"report": "報告", "auto": "自動外圈", "refine": "細算", "feedback": "回饋"}.get(command, "搜尋")


def _failed(store: SearchStore | None, error: Exception) -> int:
    """錯誤原文寫到標準錯誤；運行前的錯誤也留狀態；拒接已停搜尋時保留原來停止原因。"""
    _stderr(f"搜尋失敗：{error}\n")
    if store is None:
        return 1
    try:
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    except (OSError, ValueError):
        return 1
    if status.state == "running":
        _write_status(store, status.model_copy(update={"state": "failed", "message": f"搜尋失敗：{error}"}))
    return 1


def main(argv: list[str] | None = None, *, compute_factory: ComputeFactory | StageOneComputeFactory | None = None,
         modal_runner: tuple[str, ...] = DEFAULT_RUNNER,
         stability_compute_factory: StabilityComputeFactory | None = None) -> int:
    """日期只在命令列取今天；注入工廠只替換計算，搜尋與保存仍走產品入口。"""
    runtime.configure_calculation_jax()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = _parser().parse_args(argv)
    if args.command == "select":
        return _select_command(args)
    registry_path = config_path("quality_targets.toml")
    store: SearchStore | None = None
    with ExitStack() as held:
        # 這一段只接「打開資料夾、報告、停止記號、拿鎖」的錯；拿到鎖之後各命令照改動前自己的錯誤出口，
        # 錯誤出口本身再出錯時照舊往外丟，不在這裡再接一次（複查：重複寫失敗、蓋掉原本的錯誤追蹤）。
        try:
            store = _create(args) if args.command == "start" else SearchStore.open(args.search)
            if args.command == "refine":
                if store.settings.stage is not None and args.modal_cache_dir is None:
                    raise ValueError("第一階段細算要給 --modal-cache-dir（入選後檢查用的低頻模態快取資料夾，跟網頁共用）")
                if store.settings.stage is None and args.modal_cache_dir is not None:
                    raise ValueError("第二階段細算不收 --modal-cache-dir")
            if store.settings.stage is not None:
                _reject_stage_one(store, args.command)
            if args.command == "report":
                if store.settings.stage is not None:
                    from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text

                    sys.stdout.write(render_stage_one_text(build_stage_one_report(store)))
                    return 0
                report = build_report(store, quality_targets_path=registry_path, run_date=date.today(),
                                      precision_contracts_path=args.contracts)
                sys.stdout.write(render_text(report))
                return 0
            if args.command == "stop":
                (store.refine_stop_path if args.refine else store.stop_path).touch()
                _stop_notice(store)
                return 0
            try:
                store.settings.require_execution()
            except ValueError as error:
                # 舊快照被拒時不改狀態檔（f5a350576 的原意）；訊息照其他錯誤出口補動作名稱與「失敗：」（#1811）。
                _stderr(f"{_command_failure_prefix(args.command)}失敗：{error}\n")
                return 1
            lock_fd = held.enter_context(_search_lock(store))
        except _SearchBusy as error:
            _stderr(f"{error}\n")
            return 1
        except Exception as error:
            if args.command in ("report", "auto", "refine", "feedback"):
                _stderr(f"{_command_failure_prefix(args.command)}失敗：{error}\n")
                return 1
            return _failed(store, error)
        if store.settings.stage is not None:
            return _stage_one_command(args, store, cast(StageOneComputeFactory | None, compute_factory),
                                      registry_path, lock_fd=lock_fd, modal_runner=modal_runner)
        factory = cast(ComputeFactory | None, compute_factory) or (lambda opened, capabilities, commit:
                                      _compute(opened, capabilities, commit, lock_fd=lock_fd))
        return _mutating_command(args, store, factory, registry_path, lock_fd=lock_fd, modal_runner=modal_runner,
                                 stability_compute_factory=stability_compute_factory)


def _reject_stage_one(store: SearchStore, command: str) -> None:
    if store.settings.stage is not None and command == "refine" and store.settings.stage_one_refine is None:
        raise ValueError("這個第一階段搜尋沒有設定細算（stage_one_refine），不能細算")
    names = {"feedback": "回饋", "select": "入選"}
    if store.settings.stage is not None and command in names:
        raise ValueError(f"這是第一階段搜尋資料夾，{names[command]}還沒接上第一階段")


def _stage_one_compute(args: argparse.Namespace, store: SearchStore, factory: StageOneComputeFactory | None, *,
                       lock_fd: int, search_cap_s: float | None,
                       should_stop: Callable[[], bool] | None = None) -> StageOneComputeFunction:
    """搜尋與細算明確分開成本上限；注入工廠的既有簽名不變。"""
    from aosr.search.stage_one_worker import StageOneCompute
    return (factory(store, args.capabilities, args.engine_commit) if factory is not None else
        StageOneCompute(capabilities_path=args.capabilities, engine_commit=args.engine_commit,
            search_id=store.search_id, fem_root=store.fem_path, identity=store.identity,
            lock_fd=lock_fd, search_cap_s=search_cap_s, fem=_fem("room_search_fem"), should_stop=should_stop))


def _stage_one_command(args: argparse.Namespace, store: SearchStore, factory: StageOneComputeFactory | None,
                       registry_path: Path, *, lock_fd: int, modal_runner: tuple[str, ...]) -> int:
    from aosr.search.stage_one_run import start_stage_one_search, resume_stage_one_search

    if args.command == "refine":
        return _stage_one_refine_command(args, store, factory, registry_path, lock_fd=lock_fd, modal_runner=modal_runner)
    if args.command == "auto":
        return _stage_one_auto_command(args, store, factory, registry_path, lock_fd=lock_fd, modal_runner=modal_runner)
    if args.command == "resume":
        # 舊制或沒標明三項的資料夾不接：在這裡擋下就不走 _failed，不把它的狀態從進行中改寫成失敗（#1989 審查）。
        from aosr.search.stage_one_trial import reject_single_score

        try:
            reject_single_score(store)
        except ValueError as error:
            _stderr(f"{_command_failure_prefix(args.command)}失敗：{error}\n")
            return 1

    try:
        compute = _stage_one_compute(args, store, factory, lock_fd=lock_fd,
            search_cap_s=store.settings.stage_one_search_cap_s, should_stop=store.stop_path.exists)
        entry = start_stage_one_search if args.command == "start" else resume_stage_one_search
        status = entry(store, compute=compute, probe=lambda: _identity(store.project.purpose, args.capabilities),
            registry_path=registry_path, run_date=date.today(), engine_version=store.identity.program_fingerprint)
        return 4 if status.state == "paused_time_limit" else 3 if status.state == "interrupted" else 1 if status.state == "failed" else 0
    except Exception as error:
        return _failed(store, error)


def _stage_one_refine_command(args: argparse.Namespace, store: SearchStore, factory: StageOneComputeFactory | None,
                              registry_path: Path, *, lock_fd: int, modal_runner: tuple[str, ...]) -> int:
    """細算拒跑只報錯；不能經搜尋失敗出口改動狀態。"""
    from aosr.search.stage_one_refine import refine_stage_one_search

    try:
        compute = _stage_one_compute(args, store, factory, lock_fd=lock_fd, search_cap_s=None,
            should_stop=store.refine_stop_path.exists)
        status = refine_stage_one_search(store, compute=compute,
            probe=lambda: _identity(store.project.purpose, args.capabilities), registry_path=registry_path,
            run_date=date.today(), engine_version=store.identity.program_fingerprint)
    except Exception as error:
        _stderr(f"細算失敗：{error}\n")
        return 1
    if status.state != "done":
        return 3 if status.state == "interrupted" else 1
    try:
        from aosr.search.stage_one_post_check import run_stage_one_post_check

        checked = run_stage_one_post_check(store, cache_dir=args.modal_cache_dir, lock_fd=lock_fd, runner=modal_runner)
        if checked.state in ("failed", "stopped"):
            _stderr(f"入選後檢查{'失敗' if checked.state == 'failed' else '已停止'}，細算結果不受影響：{checked.message}\n")
    except (Exception, KeyboardInterrupt) as error:
        _stderr(f"入選後檢查{'已停止' if isinstance(error, KeyboardInterrupt) else '失敗'}：{error}；細算結果不受影響\n")
    return 0


def _stage_one_auto_command(args: argparse.Namespace, store: SearchStore, factory: StageOneComputeFactory | None,
                            registry_path: Path, *, lock_fd: int, modal_runner: tuple[str, ...]) -> int:
    """第一階段外圈拒收只報錯；入選後檢查不改結論或離開碼。"""
    from aosr.search.stage_one_outer import auto_stage_one_search
    from aosr.search.stage_one_trial import reject_single_score

    try:
        reject_single_score(store)
        compute = _stage_one_compute(args, store, factory, lock_fd=lock_fd,
            search_cap_s=store.settings.stage_one_search_cap_s, should_stop=store.stop_path.exists)
        refine_compute = compute if factory is not None else _stage_one_compute(args, store, None,
            lock_fd=lock_fd, search_cap_s=None,
            should_stop=lambda: store.stop_path.exists() or store.refine_stop_path.exists())
        status = auto_stage_one_search(store, compute=compute, refine_compute=refine_compute,
            probe=lambda: _identity(store.project.purpose, args.capabilities), registry_path=registry_path,
            run_date=date.today(), engine_version=store.identity.program_fingerprint)
    except Exception as error:
        # 狀態檔裡的結論可能是上一次判的，不拿來當這次不跑的原因。
        _stderr(f"自動外圈失敗：{error}\n入選後檢查這次不跑：自動外圈沒有正常收尾\n")
        return 1
    conclusion = status.outer.conclusion
    if conclusion == "search_paused_time_limit":
        _stderr(f"入選後檢查這次不跑：{OUTER_MESSAGES[conclusion]}\n")
        return 4
    code = 3 if conclusion in ("search_interrupted", "refine_interrupted") else 1 if conclusion in ("search_failed", "refine_failed") else 0
    if conclusion != "complete":
        _stderr(f"入選後檢查這次不跑：{OUTER_MESSAGES[conclusion] if conclusion is not None else '未判定'}\n")
        return code
    try:
        from aosr.search.stage_one_post_check import run_stage_one_post_check

        checked = run_stage_one_post_check(store, cache_dir=args.modal_cache_dir, lock_fd=lock_fd, runner=modal_runner)
        if checked.state in ("failed", "stopped"):
            _stderr(f"入選後檢查{'失敗' if checked.state == 'failed' else '已停止'}，細算結果不受影響：{checked.message}\n")
    except (Exception, KeyboardInterrupt) as error:
        _stderr(f"入選後檢查{'已停止' if isinstance(error, KeyboardInterrupt) else '失敗'}：{error}；細算結果不受影響\n")
    return code


def _mutating_command(args: argparse.Namespace, store: SearchStore,
                      factory: ComputeFactory, registry_path: Path, *, lock_fd: int,
                      modal_runner: tuple[str, ...], stability_compute_factory: StabilityComputeFactory | None = None) -> int:
    """在同一次持鎖範圍內完成計算及錯誤狀態寫入，外圈不重新拿鎖。"""
    if args.command == "auto":
        return _auto_command(args, factory, registry_path, lock_fd=lock_fd, modal_runner=modal_runner,
                             stability_compute_factory=stability_compute_factory)
    if args.command == "refine":
        return _refine_command(args, factory, registry_path)
    if args.command == "feedback":
        return _feedback_command(args.search)
    try:
        if args.command == "start":
            _write_status(store, SearchStatus(timed_from_start=True))
        compute = factory(store, args.capabilities, args.engine_commit)
        purpose = store.project.purpose
        entry = start_search if args.command == "start" else resume_search
        status = entry(store, compute=compute, probe=lambda: _identity(purpose, args.capabilities),
                       registry_path=registry_path, run_date=date.today(),
                       engine_version=store.identity.program_fingerprint)
        return 3 if status.state == "interrupted" else 1 if status.state == "failed" else 0
    except Exception as error:
        return _failed(store, error)


def _auto_command(args: argparse.Namespace, factory: ComputeFactory, registry_path: Path, *,
                  lock_fd: int, modal_runner: tuple[str, ...],
                  stability_compute_factory: StabilityComputeFactory | None = None) -> int:
    """外圈拒絕只報錯；完整性錯誤不改搜尋或細算、不冒充一般結論。"""
    try:
        store = SearchStore.open(args.search)
        status = auto_search(store, compute=factory(store, args.capabilities, args.engine_commit),
                             probe=lambda: _identity(store.project.purpose, args.capabilities),
                             registry_path=registry_path, run_date=date.today(),
                             engine_version=store.identity.program_fingerprint)
    except Exception as error:
        _stderr(f"自動外圈失敗：{error}\n")
        write_stderr("")
        return 1
    conclusion = status.outer.conclusion
    code = 3 if conclusion in ("search_interrupted", "refine_interrupted") else 1 if conclusion in ("search_failed", "refine_failed") else 0
    try:
        try:
            _finish_attachments(args, store, status, registry_path, lock_fd=lock_fd, modal_runner=modal_runner,
                                compute_factory=stability_compute_factory)
        except Exception as error:
            failure = RuntimeError(f"前段附件收尾失敗：{type(error).__name__}：{error}")
            stopped = _crossover_error(store, status, failure, notice=False)
            _stability_error(store, status, KeyboardInterrupt() if stopped else failure, notice=False)
            _stderr(f"搜尋附件收尾失敗，搜尋結果不受影響：{error}\n")
        write_stderr("")
        return code
    except KeyboardInterrupt as error:
        _ignore_attachment_signals()
        _crossover_error(store, status, error, notice=False)
        _stability_error(store, status, error, notice=False)
        _stderr("搜尋附件收尾被停止，搜尋結果不受影響\n")
        write_stderr("")
        return code


def _ignore_attachment_signals() -> None:
    """中斷已傳到命令列後才忽略後續訊號；低頻子行程的強停仍由附件先完成。

    只在命令列入口接管了終止訊號的行程裡才忽略：考卷在同一行程直接呼叫 main 時，
    改掉的訊號處理會留給之後的考卷與它們開的子行程（子行程會繼承「忽略」）。
    """
    if signal.getsignal(signal.SIGTERM) is not _interrupt:
        return
    for termination in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(termination, signal.SIG_IGN)


def _crossover_error(store: SearchStore, status: SearchStatus, error: BaseException, *, notice: bool = True) -> bool:
    stopped = isinstance(error, KeyboardInterrupt)
    if stopped:
        _ignore_attachment_signals()
    try:
        record_crossover_error(store, status, error)
    except (Exception, KeyboardInterrupt) as recording_error:
        if isinstance(recording_error, KeyboardInterrupt):
            stopped = True
            _ignore_attachment_signals()
            try:
                record_crossover_error(store, status, KeyboardInterrupt())
            except (Exception, KeyboardInterrupt) as retry_error:
                _stderr(f"交接敏感度停止摘要未能保存：{type(retry_error).__name__}：{retry_error}\n")
        _stderr(f"交接敏感度摘要未能保存：{type(recording_error).__name__}：{recording_error}\n")
    if notice:
        _stderr(CROSSOVER_STOPPED_NOTE + "\n" if stopped
                else f"交接敏感度計算失敗，搜尋結果不受影響：{type(error).__name__}：{error}\n")
    return stopped


def _modal_error(store: SearchStore, status: SearchStatus, cache_dir: Path, error: BaseException) -> bool:
    stopped = isinstance(error, KeyboardInterrupt)
    if stopped:
        _ignore_attachment_signals()
    try:
        record_attachment_error(store, status, cache_dir, error, stopped=stopped)
    except (Exception, KeyboardInterrupt) as recording_error:
        if isinstance(recording_error, KeyboardInterrupt):
            stopped = True
            _ignore_attachment_signals()
            try:
                record_attachment_error(store, status, cache_dir, KeyboardInterrupt(), stopped=True)
            except (Exception, KeyboardInterrupt) as retry_error:
                _stderr(f"低頻診斷停止摘要未能保存：{type(retry_error).__name__}：{retry_error}\n")
        _stderr(f"低頻診斷摘要未能保存：{type(recording_error).__name__}：{recording_error}\n")
    _stderr(STOPPED_NOTE + "\n" if stopped else f"低頻診斷失敗，搜尋結果不受影響：{error}\n")
    return stopped


def _finish_attachments(args: argparse.Namespace, store: SearchStore, status: SearchStatus, registry_path: Path, *,
                        lock_fd: int, modal_runner: tuple[str, ...],
                        compute_factory: StabilityComputeFactory | None = None) -> None:
    """低頻、交接、擺位依序收尾；前段停過只記後段停止，不開新計算。"""
    stopped = False
    try:
        attach_modal(store, status=status, cache_dir=args.modal_cache_dir, lock_fd=lock_fd, runner=modal_runner)
    except AttachmentRecorded as recorded:
        stopped = recorded.stopped
        if stopped:
            _ignore_attachment_signals()
        _stderr(STOPPED_NOTE + "\n" if stopped else f"低頻診斷失敗，搜尋結果不受影響：{recorded}\n")
    except (Exception, KeyboardInterrupt) as error:
        stopped = _modal_error(store, status, args.modal_cache_dir, error)
    if stopped:
        _crossover_error(store, status, KeyboardInterrupt(), notice=False)
    else:
        try:
            if args.capabilities == config_path("capabilities.toml"):
                attach_crossover(store, status=status, quality_targets_path=registry_path)
            else:
                attach_crossover(store, status=status, quality_targets_path=registry_path,
                                 capabilities_path=args.capabilities)
        except (Exception, KeyboardInterrupt) as error:
            stopped = _crossover_error(store, status, error)
    if stopped:
        _stability_error(store, status, KeyboardInterrupt(), notice=False)
        return
    try:
        factory = compute_factory or (lambda fem_root: _compute(store, args.capabilities, args.engine_commit,
                                                               lock_fd=lock_fd, fem_root=fem_root))
        attach_stability(store, status=status, quality_targets_path=registry_path, run_date=date.today(),
            probe=lambda: _identity(store.project.purpose, args.capabilities), compute_factory=factory,
            capabilities_path=args.capabilities)
    except (Exception, KeyboardInterrupt) as error:
        _stability_error(store, status, error)


def _stability_error(store: SearchStore, status: SearchStatus, error: BaseException, *,
                     notice: bool = True) -> None:
    stopped = isinstance(error, KeyboardInterrupt)
    if stopped:
        _ignore_attachment_signals()
    recording_note = ""
    try:
        record_stability_error(store, status, error)
    except (Exception, KeyboardInterrupt) as recording_error:
        if isinstance(recording_error, KeyboardInterrupt):
            _ignore_attachment_signals()
        recording_note = f"；擺位穩定性摘要未能保存：{recording_error}"
    if notice or recording_note:
        note = STABILITY_STOPPED_NOTE if stopped else f"擺位穩定性計算失敗，搜尋結果不受影響：{type(error).__name__}：{error}"
        _stderr((note + recording_note).replace("\r", " ").replace("\n", "；") + "\n")


def _select_command(args: argparse.Namespace) -> int:
    """選入拒絕只回原文，不走會改動搜尋或細算狀態的出口。"""
    try:
        store = SearchStore.open(args.search)
        _reject_stage_one(store, "select")
        outcome = select_refined(store, None if args.baseline else args.trial, args.data_dir)
        action = "已放進結果清單" if outcome.is_new else "已在結果清單"
        sys.stdout.write(f"{action}：代號 {outcome.run_id}\n")
        return 0
    except Exception as error:
        _stderr(f"{error}\n")
        return 1


def _feedback_command(path: Path) -> int:
    """獨立拒絕出口：前提失敗只寫標準錯誤，不能改搜尋或細算狀態。"""
    try:
        feedback_search(SearchStore.open(path))
        return 0
    except Exception as error:
        _stderr(f"回饋失敗：{error}\n")
        return 1


def _refine_command(args: argparse.Namespace, factory: ComputeFactory, registry_path: Path) -> int:
    """獨立錯誤出口；細算拒跑不能被搜尋的失敗出口改動搜尋狀態。"""
    store: SearchStore | None = None
    accepted: SearchStatus | None = None
    try:
        store = SearchStore.open(args.search)
        accepted = refinement_status(store)
        compute = factory(store, args.capabilities, args.engine_commit)
        status = refine_search(store, compute=compute, probe=lambda: _identity(store.project.purpose, args.capabilities),
                               registry_path=registry_path, run_date=date.today(),
                               engine_version=store.identity.program_fingerprint)
        return 3 if status.refine.state == "interrupted" else 1 if status.refine.state == "failed" else 0
    except Exception as error:
        _stderr(f"細算失敗：{error}\n")
        if store is not None and accepted is not None:
            current = SearchStatus.model_validate_json(store.status_path.read_bytes())
            if current.refine.state in ("not_started", "running"):
                failed = current.refine.model_copy(update={"state": "failed", "message": f"細算失敗：{error}"})
                _write_status(store, current.model_copy(update={"refine": failed}))
        return 1


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _interrupt_on_termination() -> None:
    """命令列行程將終止訊號轉為中斷，讓計算的 finally 清掉整群。"""
    for termination in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(termination, _interrupt)


if __name__ == "__main__":
    _interrupt_on_termination()
    raise SystemExit(main())
