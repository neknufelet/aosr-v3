"""牆面材料梯度搜尋命令列（#561 辛一、辛三、庚三）：``python -m aosr.gradient.cli start|resume|stop|endpoint|report``。

- ``start --scheme <方案檔> --surrogate <替身 npz> --presets <六個 id，逗號分隔，不貼的面寫 none> --purpose <用途>
  --root <資料夾根> [--settings <material_gradient.toml>] [--capabilities <能力表>] [--engine-commit <提交>]``：
  先核輸入（preset 在家族裡、用途認得、方案匯出完整模型拿網格雜湊、物理身分與喇叭座位座標、替身過准用閘門而且
  對得上這幾格、替身座位與喇叭的名字對得上方案、這一場的家族都在替身訓練過的範圍裡——#1082 段 2-3c，
  ``surrogate_coverage.check_covers``；開跑核，接續與終點由 ``run.check_inputs`` 重核，舊結果搭舊目標的相容路徑不重核），都過才建 ``<root>/<32 位十六進位>/``（名字由輸入算，同一組輸入同一個資料夾），
  寫 ``project.json``，在雙精度子行程把整條鏈跑完。拒收不建資料夾。
- ``resume <資料夾>``：拿鎖、重算現在的物理身分跟 ``project.json`` 比（不同就拒收），再逐格核輸入（方案檔雜湊、
  方案座標、替身過閘門、manifest 與收據摘要、設定指紋、梯度目標設定指紋——#561 壬一加大峰代理之前開始的資料夾沒有這一格，
  一律拒收；子行程重建目標前會再核一次），清掉留下的 ``stop`` 記號，
  子行程照帳本接著跑（標頭對不上拒收；前段沒寫完重跑前段）；庚二帳本已收尾、還沒有 ``templates.jsonl`` 的資料夾
  （庚三之前跑完的）接續就開換樣板段，跑完把 ``result.json`` 覆寫成 v3。介面跟庚三之前一樣。
- ``stop <資料夾>``：建 ``stop`` 記號，不拿鎖，回 0；子行程在下一次求值之前停。
- ``endpoint <資料夾>``：搜尋跑完之後拿鎖、起雙精度子行程做終點（``endpoint_run``）：同一道輸入閘門、完整模型重算
  ``result.json`` 那一點、方案原本六面的完整模型基準、匯出完整方案檔 ``scheme-endpoint.json``、寫 ``endpoint.json``；
  不動 ``status.json``。沒有 ``result.json`` 就失敗。
- ``report --folder <資料夾>``：只讀，印人看的文字；有對得上帳本的 ``endpoint.json`` 就印終點一節，對不上印過期，
  沒有就最後一行說終點還沒做。

``--presets`` 寫 ``none`` 的面是「不貼、保留方案原本的牆」（老闆 10-28：不貼算一個選項、用現在的六面當起點）：
搜尋、終點、匯出都用方案場景那一面原本的材料，不是剛性。
``--mount``（#990，安裝方式，每次搜尋一個值，預設 ``rigid``）：``on_wall`` 是「貼在原牆上」——貼樣板的面新增層背後接
方案場景那一面原本的牆（不是剛背），換樣板沿用；記進 ``project.json``，非剛背時資料夾名也不同。只有 ``start`` 會開新搜尋，
``resume``／``endpoint`` 照 ``project.json`` 記的安裝方式。

離開碼跟擺位搜尋命令列同一套：0 完成、1 失敗（含替身准用閘門拒用，錯誤原文寫標準錯誤）、2 參數錯、3 中斷或停止記號。
資料夾鎖：資料夾本身的描述子 ``flock``，子行程經 ``pass_fds`` 繼承；父行程只關自己那一份、不解鎖。
``start`` 在暫存名的資料夾裡先拿鎖、寫好 ``project.json`` 再換成正式名，所以看得到的資料夾一出現就有鎖：
另一個 ``start`` 撞到同名資料夾時，鎖被拿著就報「還有計算在跑」，沒被拿著就報「已存在、用 resume」，兩種都回 1。
父行程收到 SIGTERM、SIGHUP（只在 ``__main__`` 轉成中斷）就對子行程群送 SIGTERM，等它寫完 interrupted 再回 3。
建子行程那一刻把 SIGINT、SIGTERM、SIGHUP 暫時擋住（``pthread_sigmask``），建好、``process`` 拿到手才放開：
中斷不會落在「子行程已經起了、父行程還不知道它」的那一段，所以不留孤兒（審查 B2）；子行程繼承了擋住的遮罩，
子行程入口裝好轉換之後自己放開。``TERMINATE_GRACE_S`` 是送 SIGTERM 之後等子行程寫完 interrupted、自己結束的寬限
秒數，過了才 SIGKILL；它是收行程的耐心，不是精度門檻。

``--gpu-index N``（#2080，``start`` 限 ``--device gpu``、``resume`` 限顯卡搜尋）：父行程與搜尋工人行程都只看得見第 N 張卡
（編號跟 ``nvidia-smi -L`` 一樣，:func:`aosr.runtime.select_gpu`），兩張卡可以各跑一份。卡號不進搜尋身分（資料夾名、
``project.json``），所以接續要再給一次；不給就跟以前一樣看得見每一張卡。

資料夾根由 ``--root`` 給，不放進網頁讀的 ``searches/``：網頁會把 32 位十六進位資料夾當擺位搜尋去讀，
這裡沒有那邊的檔，會報讀取錯誤。

記憶體與執行緒（下面是派工單轉述的示範房實量，這一支沒有重量）：示範房替身（秩 1632、188 點軸）一次值＋梯度約
13 秒（BLAS 單緒）；一支行程載一份替身算值＋梯度，尖峰 RSS 約 9～16 GB。程式不包記憶體上限，呼叫端自己包
``systemd-run --scope -p MemoryMax=… -p OOMPolicy=continue``；子行程一律 ``threads=1``（OpenMP、MKL、OpenBLAS 單緒）。
``start`` 另外在父行程匯出一次完整模型拿網格雜湊（示範房要幾十秒），匯出完就放掉。
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Final

from aosr import runtime
from aosr.physics.fem_full_batch import checked_workers, checked_device_workers
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.config.material_gradient import MOUNT_RIGID, MOUNTS, fixed_target_id
from aosr.materials.search_library import (
    SNAPSHOT_FILE, MaterialsRefused, PresetMaterial, SearchMaterials, approximate_notes, fixed_candidates,
    read_user_entries, refuse_family_clash, refuse_fixed_as_family, snapshot_bytes, user_fixed_entries, with_user_materials,
)

if TYPE_CHECKING:
    from aosr.gradient.gpu import Device
    from aosr.gradient.run import GradientProject, SchemePoints
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.depth_fit import ZoneRange
    from aosr.config.material_gradient import MaterialGradientSettings
    from aosr.physics.fem_reduced import FullOperators, ReducedModel
    from aosr.physics.fem_reduced_check import SurrogateSpotCheck
    from aosr.reporting.scheme import Scheme
    from aosr.physics.fem_reduced_boundary import FrequencyBoundaryImpedances
    from aosr.gradient.fixed_candidates import FixedCandidateCheck
    from aosr.gradient.surrogate_fixed_checks import FixedCheckRow
    from aosr.materials.library import LibraryEntry
    from aosr.materials.construction_models import SurfaceMaterial
    from aosr.config.capabilities import CapabilityTable
    from aosr.config.directivity_defaults import DirectivityDefaults
    from aosr.config.material_gradient import Mount

EXIT_FAILED: Final = 1
EXIT_STOPPED: Final = 3
KEEP_WALL: Final = "none"
SEARCHES_DIR: Final = "searches"
TERMINATE_GRACE_S: Final = 60.0
_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
FORWARDED_SIGNALS: Final[Set[signal.Signals]] = frozenset((signal.SIGINT, signal.SIGTERM, signal.SIGHUP))


class FolderBusy(Exception):
    """拿不到資料夾鎖（還有計算在跑），或資料夾打不開；什麼都沒動。"""


def _presets(text: str) -> tuple[str | None, ...]:
    """``a,b,none,...`` → 面片 preset；至少六片，確切片數載入方案後核對，none 保留該片材料。"""
    items = tuple(item.strip() for item in text.split(","))
    walls = [wall.wall_name() for wall in Wall.all()]
    if len(items) < len(walls) or any(not item for item in items):
        raise argparse.ArgumentTypeError(
            f"--presets 要照 {','.join(walls)} 給 {len(walls)} 個非空的 preset id（不貼的面寫 {KEEP_WALL}），收到 {len(items)} 個")
    return tuple(None if item == KEEP_WALL else item for item in items)


def _workers(text: str) -> int:
    try:
        return checked_workers(int(text))
    except ValueError as error:
        raise argparse.ArgumentTypeError("--workers 必須是正整數") from error


def _frequency_batch(text: str) -> int:
    """命令列頻點批量：只收正整數。"""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("frequency_batch 必須是正整數") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("frequency_batch 必須是正整數")
    return value


def _gpu_index(text: str) -> int:
    """命令列顯卡編號（#2080）：只收 0 以上的整數，跟 ``nvidia-smi -L`` 的編號一樣。"""
    if not text.isascii() or not text.isdecimal():
        raise argparse.ArgumentTypeError("--gpu-index 必須是 0 以上的整數（nvidia-smi -L 列的編號）")
    return int(text)


GPU_INDEX_HELP: Final = ("只用第幾張顯卡（nvidia-smi -L 的編號，0 起算）；兩張卡可以各跑一份搜尋。卡號不進搜尋身分，"
                         "接續要再給一次；不給照舊看得見每一張卡")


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
    start.add_argument("--surrogate", type=Path, required=True, help="驗過的替身 npz（旁邊要有 manifest 與驗證收據）")
    start.add_argument("--presets", type=_presets, required=True, help="面片 preset id，照 boundary_patches 順序；整面照 Wall.all()，不貼寫 none")
    start.add_argument("--purpose", required=True, help="用途（評分設定）")
    start.add_argument("--root", type=Path, required=True, help="資料夾根（不要放在網頁讀的 searches/ 底下）")
    start.add_argument("--settings", type=Path, default=config_path("material_gradient.toml"))
    start.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="搜尋裝置：cpu 雙精度；gpu 單精度鏈")
    start.add_argument("--gpu-index", type=_gpu_index, default=None, metavar="N", help="限 --device gpu：" + GPU_INDEX_HELP)
    start.add_argument("--frequency-batch", type=_frequency_batch, default=None, metavar="N",
                       help="替身每批求解的頻點數（正整數）；反傳逐批重算；不給照裝置記憶體自動分")
    start.add_argument("--max-steps", type=_max_steps, default=None, metavar="N",
                       help="往下走最多幾步（正整數），例如 30、60、100；不給照 --settings 那份的 [descent] max_steps；"
                            "指定的值存進搜尋資料夾，接著跑、終點、報告照用")
    start.add_argument("--max-depth", action="append", default=[], metavar="面=公尺",
                       help="每面總深度上限（個案上限，跟家族自己的上限取較嚴；放不下的家族不換過去），可重複；整面或面片，例如 x0=0.08、x0@u0v0=0.08")
    start.add_argument("--capabilities", type=Path, default=config_path("capabilities.toml"))
    start.add_argument("--engine-commit", default=None)
    start.add_argument("--mount", choices=MOUNTS, default=MOUNT_RIGID,
                       help="安裝方式：rigid 樣板照原樣（剛背）；on_wall 貼在原牆上（新增層背後接方案原本那面牆）")
    start.add_argument("--fixed-surface", action="append", default=[], metavar="面=材料id",
                       help="固定指定面的材料，不參與優化；可重複給不同面，材料 id 取現有材料庫，"
                            "寫 scheme-material 就是用方案檔那一面自己的材料")
    start.add_argument("--materials", type=Path, default=None, metavar="材料庫.json",
                       help="使用者材料庫（網頁資料夾的 materials.json 的複本）：可最佳化材料一筆一個家族接在設定檔的家族後面，"
                            "存一份快照進搜尋資料夾；不給就只用設定檔的家族")
    start.add_argument("--allowed", action="append", default=[], metavar="面=目標,目標",
                       help="每面（或面片）准用的換樣板目標，可重複：家族代號、fixed:<材料代號>（整塊換成固定材料）、none；"
                            "沒給的面照舊換全部家族與 none；起跑那一面的目標一定要在清單裡")
    start.add_argument("--workers", type=_workers, default=1,
                       help="准用清單有固定材料、而且 --device cpu 時，開跑前替身留出驗證的完整解工人數；預設 1；"
                            "--device gpu 時核對也在顯卡上解、一律 1 個工人")
    start.add_argument("--compute-check", action="store_true",
                       help="開跑前照規定表 compute_devices.toml 比對實際用什麼跑，不合就停下報錯（網頁開的每一跑都帶）")
    start.add_argument("--tie", action="append", default=[], metavar="片=片",
                       help="成對的兩片（面片代號），可重複，例如 y0@a=yL@a：這兩片的厚度與空腔每一步都相同、換樣板一起換；"
                            "兩片的家族、起跑樣板、上下界、深度上限、裝法、准用清單要完全相同，不同就拒收；不給就是不綁")
    start.add_argument("--range", action="append", default=[], metavar="面=家族:棉下,棉上[:空腔下,空腔上]",
                       help="這一面這一族自己的可調範圍（公尺），可重複，例如 x0@a=glass_wool_48k:0.05,0.1:0,0.08：只准收窄、"
                            "棉厚下上要是產品厚度；搜尋（起跑、換樣板、終點）在那一面用那一族時只在範圍裡調；不給照家族的範圍")
    resume = commands.add_parser("resume", help="接續")
    resume.add_argument("folder", type=Path)
    resume.add_argument("--compute-check", action="store_true",
                        help="接續前照規定表 compute_devices.toml 比對實際用什麼跑，不合就停下報錯（網頁開的每一跑都帶）")
    resume.add_argument("--gpu-index", type=_gpu_index, default=None, metavar="N", help="限顯卡搜尋：" + GPU_INDEX_HELP)
    stop = commands.add_parser("stop", help="建立停止記號")
    stop.add_argument("folder", type=Path)
    endpoint = commands.add_parser("endpoint", help="終點：完整模型重算、原牆基準、匯出方案檔")
    endpoint.add_argument("folder", type=Path)
    endpoint.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="完整解裝置；預設 cpu")
    endpoint.add_argument("--workers", type=_workers, default=1, help="完整解工人數；預設 1（單行程）")
    endpoint.add_argument("--compute-check", action="store_true",
                          help="開跑前照規定表 compute_devices.toml 比對實際用什麼跑，不合就停下報錯（網頁開的每一跑都帶）")
    report = commands.add_parser("report", help="只讀報告")
    report.add_argument("--folder", type=Path, required=True)
    stamp = commands.add_parser("stamp-surrogate", help="用原身分與完整算子替已驗過的替身補指紋")
    stamp.add_argument("--scheme", type=Path, required=True)
    stamp.add_argument("--surrogate", type=Path, required=True)
    stamp.add_argument("--capabilities", type=Path, default=config_path("capabilities.toml"))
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


@contextmanager
def keep_signal_handlers() -> Iterator[None]:
    """透過共用幾何入口保留 Python 訊號處置，涵蓋切網格與離開區塊時。

    匯出完整模型會叫網格程式庫（gmsh），它在初始化／收尾時會改掉訊號處置，Python 這邊卻還以為轉換裝著：
    之後父行程一收到 SIGTERM 就直接死、子行程變孤兒（修補一的端到端考卷量到的）。終點子行程匯出完整模型也包這一層。
    """
    from aosr.geometry.gmsh_signals import keep_signal_handlers as _keep_gmsh_signals

    with _keep_gmsh_signals():
        yield


def checked_search_compute(device: Device) -> str:
    """第三階段搜材料實際用的跟規定表比（老闆 12-04）：顯卡＝1 支行程（工人行程開跑時另核 JAX 真的接上顯卡）；
    處理器＝人在進階設定選了退回，JAX 在一支行程裡自己開多緒，報這支行程准用的核數（不超過規定表的上限）。"""
    from aosr.config.compute_devices import ActualCompute, allowed_cpu_cores, checked_compute, stage_cpu_cores

    if device == "gpu":
        return checked_compute("gradient_search", ActualCompute(device="gpu", processes=1, threads_per_process=1))
    threads = min(allowed_cpu_cores(), stage_cpu_cores("gradient_search"))
    return checked_compute("gradient_search", ActualCompute(device="cpu", processes=1, threads_per_process=threads,
                                                            chosen_cpu=True))


def _report_search_compute(args: argparse.Namespace) -> None:
    """``--compute-check``：讀任何檔之前先比對第三階段搜材料用什麼跑，不合就停下（:func:`checked_search_compute`）。

    准用清單有固定材料時，開跑前那一道核對的裝置與工人數這時也已經知道（顯卡一律 1 個工人），先比一次、不合就在讀檔與組
    完整模型之前停；真的開解時 :func:`_fixed_candidate_checks` 再比一次並印那一行。"""
    if not args.compute_check:
        return
    from aosr.gradient.fixed_surfaces import fixed_targets_of, parse_allowed_targets

    sys.stderr.write(f"第三階段搜材料 {checked_search_compute(args.device)}\n")
    if fixed_targets_of(parse_allowed_targets(args.allowed)):
        checked_fixed_compute(args.device, 1 if args.device == "gpu" else args.workers)


def checked_fixed_compute(device: Device, workers: int) -> str:
    """開跑前固定材料核對實際用的（裝置、完整解行程數，每支 1 緒）跟規定表比；處理器＝人選了退回。"""
    from aosr.config.compute_devices import ActualCompute, checked_compute

    return checked_compute("fixed_material_check", ActualCompute(device=device, processes=workers, threads_per_process=1,
                                                                 chosen_cpu=device == "cpu"))


def checked_endpoint_compute(device: Device, workers: int) -> str:
    """算終點實際用的（裝置、完整解行程數，每支 1 緒）跟規定表比；處理器＝人選了退回，要多核（網頁給規定表的核數）。"""
    from aosr.config.compute_devices import ActualCompute, checked_compute

    return checked_compute("endpoint", ActualCompute(device=device, processes=workers, threads_per_process=1,
                                                     chosen_cpu=device == "cpu"))


def _spawn_and_wait(folder: Path, mode: str, lock_fd: int, *, workers: int = 1, device: Device = "cpu",
                    gpu_index: int | None = None) -> int:
    """起雙精度子行程（單緒、新的行程群、繼承鎖），等它結束、把離開碼傳出來。

    ``gpu_index`` 給了就只讓子行程看得見那一張卡（#2080）；環境只繼承固定幾格，遮罩要在這裡明寫。"""
    env = runtime.child_process_env(threads=1, jax_cache_dir=runtime.inherited_jax_cache_dir())
    runtime.select_gpu(gpu_index, env=env)
    if mode == "endpoint":
        from aosr.config.compute_devices import checked_reflections

        # 終點的低頻可用顯卡，反射仍由這一支處理器行程計算。
        for line in checked_reflections("room_run", env=env):
            sys.stderr.write(f"算終點 {line}\n")
    runtime.configure_jax(platforms="cuda,cpu" if device == "gpu" and mode != "endpoint" else "cpu",
                          enable_x64=True, env=env)
    command = [sys.executable, "-m", "aosr.gradient.worker", str(folder), mode]
    if mode == "endpoint" and device == "gpu":
        checked_device_workers(device, workers)
        command.extend(("--device", device))
    if workers != 1:
        command.extend(("--workers", str(checked_workers(workers))))
    process: subprocess.Popen[bytes] | None = None
    try:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, FORWARDED_SIGNALS)
        try:
            process = subprocess.Popen(command, env=env,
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


def _start_surrogate_identity(surrogate: Path, operators: FullOperators) -> tuple[SchemePoints, str, str | None]:
    """實際載入替身前，先準備座標與沿用舊替身時要核對的完整模型摘要。"""
    from aosr.gradient.run import SchemePoints
    from aosr.physics.fem_reduced import operators_digest
    from aosr.physics.fem_reduced_check import points_hex

    points = SchemePoints(points_hex(operators.source_points), points_hex(operators.receiver_points))
    manifest_identity = _surrogate_identity(surrogate, operators.physics_identity)
    digest = operators_digest(operators) if manifest_identity != operators.physics_identity else None
    return points, manifest_identity, digest


def _start(args: argparse.Namespace) -> int:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gradient import boundary, run
    from aosr.gradient.fixed_surfaces import fixed_targets_of, parse_allowed_targets, parse_fixed_surfaces, parse_max_depths, parse_ranges
    from aosr.physics.fem_reduced_receipt import receipt_path
    from aosr.reporting.fem_reduced_scheme import export_operators
    from aosr.gradient.surrogate_fixed_checks import configuration_document
    from aosr.gradient.ties import parse_ties

    _report_search_compute(args)
    fixed, caps, allowed, ties, ranges = parse_fixed_surfaces(args.fixed_surface, surfaces=len(args.presets)), parse_max_depths(args.max_depth), parse_allowed_targets(args.allowed), parse_ties(args.tie), parse_ranges(args.range)
    scheme_path, surrogate, settings_path, root = args.scheme.resolve(), args.surrogate.resolve(), args.settings.resolve(), args.root.resolve()
    inputs = StartInputs.read(scheme_path, surrogate)
    scheme = _start_scheme(args.root, scheme_path, inputs.scheme_bytes)
    patch_keys = boundary.scheme_patch_keys(scheme)
    materials, settings, snapshot, materials_sha = _start_materials(args, settings_path, allowed, names=boundary.surface_ids(patch_keys), fixed=fixed)
    capabilities, directivity = load_capabilities(args.capabilities), load_directivity_defaults(config_path("directivity_defaults.toml"))
    designs, expanded = start_designs(scheme, settings, materials.presets, args.presets, mount=args.mount, fixed=fixed,
                                      caps=caps, allowed=allowed, capabilities=capabilities, directivity=directivity, ties=ties, ranges=ranges)
    objective = run.search_objective_settings(args.purpose)
    with keep_signal_handlers():
        operators = export_operators(scheme, capabilities=capabilities, directivity=directivity)
    physics, mesh = operators.physics_identity, operators.mesh_hash
    full_operators = operators if fixed_targets_of(expanded) else None
    points, manifest_identity, fingerprint = _start_surrogate_identity(surrogate, operators)
    if fingerprint is None:
        del operators
    model = run.gated_surrogate(surrogate, mesh_hash=mesh, physics_identity=physics, points=points, purpose=args.purpose,
                                current_operators_digest=fingerprint)
    run.check_surrogate_matches_scheme(model, scheme, points)
    run.check_surrogate_axis_covers_scoring(model, scheme, objective.stage_one)
    _check_start_materials(materials, model, scheme, surrogate, expanded, designs, fixed, capabilities, directivity, entries=None if args.materials is None else user_entries(args.materials))
    configuration = configuration_document(presets=args.presets, mount=args.mount, fixed_surfaces=fixed, max_depths=caps,
                                           allowed=allowed, scene_json=scheme.scene.model_dump_json(), ranges=ranges)
    checks = _fixed_candidate_checks(model, full_operators, designs, expanded, materials.presets, scheme, args.workers,
                                     surrogate, configuration=configuration, carryover=fingerprint is not None, ranges=ranges,
                                     manifest_file_sha256=inputs.manifest_file_sha256, ties=ties, device=args.device, compute_check=args.compute_check)
    del full_operators
    spot = None
    if fingerprint is not None:
        spot = _carryover_spot_check(model, operators, designs, scheme, ranges, surrogate=surrogate)
        del operators
    del model
    inputs.require_unchanged(scheme_path, surrogate)
    template_fingerprint, program_fingerprint = settings.full_fingerprint, run.search_program_fingerprint(args.capabilities)
    identity = run.gradient_id(scheme_sha256=inputs.scheme_sha256, surrogate_manifest_sha256=inputs.manifest_sha256, presets=args.presets, purpose=args.purpose,
                               settings_fingerprint=settings.fingerprint, physics_identity=physics,
                               template_settings_fingerprint=template_fingerprint, program_fingerprint=program_fingerprint,
                               objective_settings_fingerprint=objective.fingerprint, mount=args.mount, fixed_surfaces=fixed,
                               max_depths=caps, patch_keys=patch_keys, frequency_batch=args.frequency_batch, device=args.device, materials_sha256=materials_sha,
                               allowed_targets=allowed, ties=ties, ranges=ranges)
    project = run.GradientProject(
        format_version=run.PROJECT_VERSION, gradient_id=identity, scheme_path=str(scheme_path),
        scheme_sha256=inputs.scheme_sha256, surrogate_manifest_sha256=inputs.manifest_sha256,
        surrogate_path=str(surrogate), receipt_path=str(receipt_path(surrogate)),
        receipt_sha256=inputs.receipt_sha256, presets=args.presets, purpose=args.purpose,
        settings_path=str(settings_path), settings_fingerprint=settings.fingerprint, template_settings_fingerprint=template_fingerprint,
        capabilities_path=str(args.capabilities.resolve()), physics_identity=physics, mesh_hash=mesh,
        source_points=points.sources, receiver_points=points.receivers, engine_commit=args.engine_commit, started_at=run.now_text(),
        objective_settings_fingerprint=objective.fingerprint, program_fingerprint=program_fingerprint, mount=args.mount, fixed_surfaces=fixed, max_depths=caps,
        frequency_batch=args.frequency_batch, max_steps=args.max_steps, device=args.device,
        surrogate_physics_identity=manifest_identity if fingerprint is not None else None,
        operators_digest=fingerprint, surrogate_spot_check=spot, materials_sha256=materials_sha,
        materials_path=None if snapshot is None else str(root / identity / SNAPSHOT_FILE),
        allowed_targets=allowed, fixed_candidate_checks=checks, ties=ties, ranges=ranges)
    root.mkdir(parents=True, exist_ok=True)
    if args.gpu_index is not None:
        return _create_and_run(root, project, snapshot, gpu_index=args.gpu_index)
    return _create_and_run(root, project) if snapshot is None else _create_and_run(root, project, snapshot)


def start_designs(scheme: Scheme, settings: MaterialGradientSettings, table: tuple[PresetMaterial, ...],
                  presets: Sequence[str | None], *, mount: Mount, fixed: dict[str, str], caps: dict[str, float],
                  allowed: dict[str, tuple[str, ...]], capabilities: CapabilityTable,
                  directivity: DirectivityDefaults, ties: Sequence[tuple[str, str]] = (),
                  ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
                  ) -> tuple[tuple[SurfaceDesign, ...], dict[str, tuple[str, ...]]]:
    """開跑那一組起跑配置：原牆照 ``run.scene_wall_materials``、起跑設計照 ``run.designs_for``、准用清單對起跑配置核過
    （:func:`_checked_allowed`）並展開到面片。開跑與建替身（#1082 段 2-8，裝進格子前先核固定材料）共用這一支，
    兩邊核的是同一組配置。綁定表（#1206，``ties``）也在這裡對起跑配置核，成對兩片不一樣就點名拒收。
    每一區的可調範圍（#1199，``ranges``）：起跑設計照它收窄，再跟准用清單一起對這一場的家族核（``fixed_surfaces.check_ranges``）；
    建替身也給（範圍只收窄、家族代號不變，替身照舊涵蓋；准用清單有固定材料時照投影後的起點核，逐塊審主線第三步 agy 高 新-01）。"""
    # 起跑配置的原料住不載入 JAX 的那一檔（網頁行程核綁定也叫這一支，#1206 第 2 支；``run`` 接出去的是同一份）。
    from aosr.gradient import start_config as run
    from aosr.gradient.boundary import named_materials
    from aosr.gradient.fixed_surfaces import check_mount_targets, expanded_ranges
    from aosr.gradient.ties import check_ties_against_start
    from aosr.reporting.stage_three_plan import checked_corner_ties

    kept = run.scene_wall_materials(scheme, capabilities=capabilities, directivity=directivity)
    designs = run.designs_for(presets, settings, kept=kept, mount=mount, fixed_surfaces=fixed, max_depths=caps, table=table,
                              ranges=ranges)
    expanded = _checked_allowed(allowed, designs, settings, fixed, caps, table, ranges)
    check_mount_targets(tuple((d.surface_id, d.preset_id) for d in designs), expanded, named_materials(kept),
                        mount=mount, fixed_surfaces=fixed)
    check_ties_against_start(ties, designs, expanded, expanded_ranges(ranges, [design.surface_id for design in designs]),
                             settings=settings)
    checked_corner_ties(scheme.scene.plan, scheme.scene.room_m, ties)  # 斜牆分區只准左右對稱成對（#2026 第二棒）
    return designs, expanded


def _check_start_materials(materials: SearchMaterials, model: ReducedModel, scheme: Scheme, surrogate: Path,
                           allowed: dict[str, tuple[str, ...]], designs: tuple[SurfaceDesign, ...],
                           fixed: dict[str, str], capabilities: CapabilityTable, directivity: DirectivityDefaults, *,
                           entries: Sequence[LibraryEntry] | None = None) -> None:
    """接進來的使用者家族在這一場的頻點與空氣下逐一建得起、算得出（:func:`aosr.gradient.run.check_user_families`；
    物理拒算重建替身也救不了，先講），空腔不調的那幾筆照實印一行；再核這一場的家族都在替身訓練過的範圍裡
    （:func:`aosr.gradient.surrogate_coverage.check_covers`，#1082 段 2-3c；准用清單 ``allowed`` 的固定材料候選一起核；
    只有產品設定檔家族、沒有候選時舊替身照舊放行）。家族只核這一場走得到的（固定面 ``fixed`` 以外每一片照展開過的
    ``allowed``，沒清單的片＝全部家族，#1082 段 2-7；網頁預覽與開跑同一支 ``reachable_families``）。
    最後核這一次方案的原牆、固定在方案材料的片存的、走得到不貼的搜尋片存的貼面構造（3a 替-03），跟替身訓練時的同一份
    （``check_original_walls``，#1100）。"""
    from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces
    from aosr.gradient.material_checks import check_reachable_materials, checkable_entries
    from aosr.gradient.surrogate_coverage import check_search_coverage, reachable_families

    names = [design.surface_id for design in designs]
    frozen = expanded_fixed_surfaces(fixed, names) if fixed else {}
    search = [name for name in names if name not in frozen]
    reachable = reachable_families(materials.settings, search, allowed, frozen.values())
    if checkable_entries(materials, entries):
        for note in check_reachable_materials(materials, tuple(float(value) for value in model.frequencies_hz),
                                              reachable=reachable, density_kg_m3=scheme.scene.density_kg_m3,
                                              sound_speed_m_s=scheme.scene.sound_speed_m_s, entries=entries):
            sys.stderr.write(f"注意：{note}\n")
    check_search_coverage(surrogate, scheme, materials, allowed, frozen, search, reachable,
                          capabilities=capabilities, directivity=directivity)


@dataclass(frozen=True)
class StartInputs:
    """開跑開頭讀到的方案檔位元組與替身格子的三個摘要（manifest 整份檔、manifest 自己記的那一格、驗證收據檔）。

    方案檔與替身格子各只認開頭這一刻的那一份（Astra 補審第十一批 #1103 r2-N1、第九批 #1146 r1-2）：專案記的摘要、沿用
    核對紀錄比的摘要都用這一份；寫 project.json 之前 :meth:`require_unchanged` 再量一次，途中被換過（同路徑改指別份方案、
    ``--replace`` 裝了別份替身）就不開。
    """

    scheme_bytes: bytes
    scheme_sha256: str
    manifest_file_sha256: str
    manifest_sha256: str
    receipt_sha256: str

    @classmethod
    def read(cls, scheme_path: Path, surrogate: Path) -> StartInputs:
        """格子缺檔或讀不懂時先記空字串，交給後面的准用閘門照它自己的話拒收；閘門過了而開頭沒讀到，寫專案前那一道會擋。"""
        content = scheme_path.read_bytes()
        try:
            slot = _slot_digests(surrogate)
        except (OSError, ValueError):
            slot = {"manifest_file_sha256": "", "manifest_sha256": "", "receipt_sha256": ""}
        return cls(scheme_bytes=content, scheme_sha256=hashlib.sha256(content).hexdigest(), **slot)

    def require_unchanged(self, scheme_path: Path, surrogate: Path) -> None:
        """方案檔或替身格子跟開頭讀到的不同就拋 ValueError：算出來的核對、物理身分是舊的那一份，專案卻會記新的那一份。"""
        if hashlib.sha256(scheme_path.read_bytes()).hexdigest() != self.scheme_sha256:
            raise ValueError(f"方案檔 {scheme_path} 在開跑途中被改過（SHA-256 跟開頭讀的不同），這次不開；照現在的方案再開一次")
        if _slot_digests(surrogate) != {"manifest_file_sha256": self.manifest_file_sha256,
                                        "manifest_sha256": self.manifest_sha256, "receipt_sha256": self.receipt_sha256}:
            raise ValueError(f"替身格子 {surrogate.parent} 在開跑途中換過（manifest 或驗證收據跟開頭讀的不同），這次不開；"
                             "照現在的替身再開一次")


def _slot_digests(surrogate: Path) -> dict[str, str]:
    from aosr.gradient import run
    from aosr.physics.fem_reduced_receipt import receipt_path
    from aosr.physics.fem_reduced_store import manifest_path

    manifest = manifest_path(surrogate).read_bytes()  # 讀一次，兩個摘要都從這一份算（途中換過不會拿到一新一舊）
    return {"manifest_file_sha256": hashlib.sha256(manifest).hexdigest(), "manifest_sha256": run.manifest_sha256_of(manifest),
            "receipt_sha256": run.file_sha256(receipt_path(surrogate))}


def _start_scheme(root: Path, scheme_path: Path, content: bytes | None = None) -> Scheme:
    """開跑前兩條：資料夾根不在網頁讀的 searches/ 底下；方案場景要有低頻軸（終點量大峰要它）。
    ``content`` 是開頭讀好的方案檔位元組（照它解析，不再讀一次檔）；沒給才讀檔。"""
    from aosr.reporting.scheme import load_scheme, scheme_from_document

    if SEARCHES_DIR in root.resolve().parts:
        raise ValueError(f"--root 不能在 {SEARCHES_DIR}/ 底下：網頁會把裡面的資料夾當擺位搜尋讀、報讀取錯誤")
    scheme = load_scheme(scheme_path) if content is None else scheme_from_document(json.loads(content.decode("utf-8")))
    if scheme.scene.low_frequency_axis is None:
        raise ValueError("方案場景沒有 low_frequency_axis（低頻軸）：搜尋跑完之後終點量大峰要它，開始前就拒收")
    return scheme


def _checked_allowed(allowed: dict[str, tuple[str, ...]], designs: tuple[SurfaceDesign, ...],
                     settings: MaterialGradientSettings, fixed: dict[str, str],
                     caps: dict[str, float], table: tuple[PresetMaterial, ...],
                     ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> dict[str, tuple[str, ...]]:
    """准用清單對起跑配置核一次（:func:`~aosr.gradient.fixed_surfaces.check_allowed_against_start`），回展開到面片的清單。
    起跑配置任何一面直接寫固定材料都拒收（起點要是家族樣板或 none）。實測阻抗表照收（#1082 段 2-3d：六類評分照產品入口
    表內／表外分流）。"""
    from aosr.config.material_gradient import is_fixed_target
    from aosr.gradient.fixed_surfaces import check_allowed_against_start, check_depth_targets, check_ranges, expanded_allowed_targets

    surfaces = tuple((design.surface_id, design.preset_id) for design in designs)
    if any(is_fixed_target(preset) for _, preset in surfaces):
        raise ValueError("--presets 不能直接寫固定材料（fixed:…）：起點要是家族樣板或 none，固定材料從 --allowed 進來")
    check_allowed_against_start(allowed, surfaces, settings, fixed_surfaces=fixed, max_depths=caps)
    if ranges:
        check_ranges(ranges, surfaces, settings, allowed=allowed)
    expanded = expanded_allowed_targets(allowed, [name for name, _ in surfaces])
    check_depth_targets(surfaces, settings, fixed_surfaces=fixed, max_depths=caps, allowed=allowed,
                        fixed_materials=_listed_fixed_materials(expanded, table), ranges=ranges)
    return expanded


def _listed_fixed_materials(allowed: dict[str, tuple[str, ...]], table: tuple[PresetMaterial, ...]) -> dict[str, SurfaceMaterial]:
    """准用清單列到的固定材料（``fixed:<代號>`` → 材料）；清單外的不讀。查法跟換樣板建設計那一把同一份
    （:func:`~aosr.gradient.material_gradient.fixed_candidate_design`：構造清單裡代號就是 ``fixed:<代號>`` 的那一筆，
    ``_start_materials`` 已把清單點名的固定材料接進來）；查不到的留給後面那一步照講拒收。"""
    from pydantic import TypeAdapter

    from aosr.config.material_gradient import is_fixed_target
    from aosr.materials.construction_models import SurfaceMaterial

    listed = {target for targets in allowed.values() for target in targets if is_fixed_target(target)}
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    return {preset.id: adapter.validate_python(preset.material) for preset in table if preset.id in listed}


def _fixed_candidate_checks(model: ReducedModel, operators: FullOperators | None, designs: tuple[SurfaceDesign, ...],
                            allowed: dict[str, tuple[str, ...]], table: tuple[PresetMaterial, ...], scheme: Scheme,
                            workers: int, surrogate: Path, *, configuration: Mapping[str, object],
                            carryover: bool, ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
                            manifest_file_sha256: str | None = None, ties: Sequence[tuple[str, str]] = (),
                            device: Device = "cpu", compute_check: bool = False,
                            ) -> tuple[FixedCandidateCheck, ...]:
    """准用清單有固定材料：表外補值照實印、每一個各做一組替身留出驗證（全部核完、有沒過的就拒收）；沒有就什麼都不做。
    替身旁訓練說明記過的固定材料算「訓練過」（拒收的句子說訓練過但在哪個頻率不夠準，不說沒學過）。

    #1142（老闆 2026-11-13 拍 A）：替身旁建替身時的核對紀錄身分逐欄都跟這一次相同（:func:`_reusable`），就沿用紀錄的
    數字、不再完整解，輸出講一句「沿用建替身時核過的數字」；任何一欄不同、舊格式紀錄、或替身是接續（carry-over，
    ``carryover``）沿用的，照舊重核，輸出講為什麼沒沿用。兩句都用「注意：」開頭，網頁那一跑的「注意」一節看得到。

    ``ranges``（``--range``，#1199）：核對配置裡沒換成固定材料的片，起點照可調範圍投影（同下降起點）；建替身那一份不帶範圍，
    起點被投影時核對配置的阻抗跟紀錄對不上，就照舊重核。

    ``device``：完整解那一側跟搜尋同一個裝置（老闆 12-04 規定表：這一道核對規定用顯卡）；顯卡一律 1 個工人，開解之前先試解一題，
    用不了就停下報錯、不退回處理器。``compute_check`` 為真時照規定表比對實際用什麼跑（:func:`checked_fixed_compute`）。"""
    from aosr.gradient.fixed_candidates import check_fixed_candidates, reused_check, table_range_notes
    from aosr.gradient.fixed_surfaces import fixed_targets_of, ranged_starts
    from aosr.gradient.surrogate_coverage import read_coverage
    from aosr.gradient.surrogate_files import TRAINING_FILE

    targets, ranged = fixed_targets_of(allowed), ranged_starts(designs, ranges)
    if not targets:
        return ()
    assert operators is not None
    axis = tuple(float(value) for value in model.frequencies_hz)
    for note in table_range_notes(targets, table, axis):
        sys.stderr.write(f"注意：{note}\n")
    configurations = None
    if carryover:
        sys.stderr.write("注意：替身是接續（carry-over）沿用的，不沿用建替身時核過的固定材料數字，開跑前照舊重核\n")
    else:
        found, configurations = _reusable(model, operators, designs, allowed, table, scheme, surrogate, configuration, ranged,
                                          manifest_file_sha256=manifest_file_sha256, ties=ties)
        if not isinstance(found, str):
            checks = tuple(reused_check(row) for row in found)
            for check in checks:
                sys.stderr.write(f"注意：固定材料 {check.target}{_unit_words(check, allowed)} 沿用建替身時核過的數字（替身、完整模型、材料、起跑配置與"
                                 f"核對配置的阻抗、頻率軸、兩把尺、算核對的程式都跟那次相同，這次不再完整解）：逐頻最大差 {check.frequency_db:g} dB、帶能量最大差 "
                                 f"{check.band_db:g} dB（建替身時完整解 {check.full_solves} 次）\n")
            return checks
        sys.stderr.write(f"注意：不沿用建替身時核過的固定材料數字（{found}），開跑前照舊重核\n")
    coverage = read_coverage(surrogate.parent / TRAINING_FILE, model=surrogate)
    trained = frozenset(item.target for item in coverage.fixed) if coverage is not None else frozenset()
    if device == "gpu":
        from aosr.gradient.surrogate_build import resolved_device

        resolved_device("gpu", 1, 0)  # 套件、卡、試解一題：用不了就在完整解之前停下，不退回處理器
        workers = 1
    if compute_check:
        sys.stderr.write(f"開跑前固定材料核對 {checked_fixed_compute(device, workers)}\n")
    checks = check_fixed_candidates(model, operators, designs, allowed, table, density_kg_m3=scheme.scene.density_kg_m3,
                                    sound_speed_m_s=scheme.scene.sound_speed_m_s, workers=workers, trained=trained,
                                    configurations=configurations, ranged=ranged, ties=ties, device=device)
    for check in checks:
        sys.stderr.write(f"固定材料 {check.target}{_unit_words(check, allowed)} 替身留出驗證通過：逐頻最大差 {check.frequency_db:g} dB、帶能量最大差 "
                         f"{check.band_db:g} dB（完整解 {check.full_solves} 次、{check.seconds:.1f} 秒）\n")
    return checks


def _unit_words(check: FixedCandidateCheck, allowed: Mapping[str, Sequence[str]]) -> str:
    """准用好幾片時、單獨換的那一組在輸出多一句是哪幾片（#1103 r1-1）；一起換那一組不加字（輸出照舊）。"""
    from aosr.gradient.surrogate_fixed_checks import unit_words

    joint = tuple(name for name, targets in sorted(allowed.items()) if check.target in targets)
    return "" if check.surfaces == joint else unit_words(check.surfaces)


def _reusable(model: ReducedModel, operators: FullOperators, designs: tuple[SurfaceDesign, ...],
              allowed: dict[str, tuple[str, ...]],
              table: tuple[PresetMaterial, ...], scheme: Scheme, surrogate: Path, configuration: Mapping[str, object],
              ranged: Set[str] = frozenset(), *, manifest_file_sha256: str | None = None,
              ties: Sequence[tuple[str, str]] = (),
              ) -> tuple[tuple[FixedCheckRow, ...] | str, dict[str, FrequencyBoundaryImpedances]]:
    """這一次的身分跟建替身時的核對紀錄逐欄比（:func:`aosr.gradient.surrogate_fixed_checks.reused_rows`）：回沿用得了的
    紀錄列或沒沿用的原因，以及這一次算的核對配置（沒沿用就直接拿去重核，不算第二次；``ranged`` 那幾面起點照範圍投影）。"""
    from aosr.gradient.fixed_candidates import candidate_configurations, candidate_material_digest, holdout_ruler_values
    from aosr.gradient.check_identity import check_code_identity
    from aosr.physics.fem_reduced import operators_digest
    from aosr.gradient.surrogate_coverage import fixed_targets
    from aosr.gradient.surrogate_fixed_checks import (
        FIXED_CHECKS_FILE, CandidateIdentity, check_keys, impedances_sha256, manifest_digest, read_record, reused_rows,
    )
    from aosr.physics.fem_reduced_store import manifest_path

    axis = tuple(float(value) for value in model.frequencies_hz)
    configurations = candidate_configurations(designs, allowed, table, axis, density_kg_m3=scheme.scene.density_kg_m3,
                                              sound_speed_m_s=scheme.scene.sound_speed_m_s, ranged=ranged, ties=ties)
    contents = {item.target: item.coverage().material_sha256 for item in fixed_targets(allowed, table)}
    candidates = tuple(CandidateIdentity(target=target, material_sha256=contents[target],
                                         material_digest=candidate_material_digest(target, table),
                                         surfaces=unit, impedances_sha256=impedances_sha256(configurations[key]))
                       for key, target, unit in check_keys(allowed, ties))
    found = reused_rows(read_record(surrogate.parent / FIXED_CHECKS_FILE),
                        # 開跑開頭讀到的那一份（給了就用它，不在這裡再讀一次檔；途中換格子由開跑寫專案前那一道擋）。
                        manifest_sha256=(manifest_file_sha256 if manifest_file_sha256 is not None
                                         else manifest_digest(manifest_path(surrogate))),
                        configuration=configuration, frequencies_hz=axis, rulers=holdout_ruler_values(),
                        operators_digest=operators_digest(operators), code_identity=check_code_identity(),
                        candidates=candidates)
    return found, configurations


def _start_materials(args: argparse.Namespace, settings_path: Path,
                     allowed: dict[str, tuple[str, ...]], *, names: Sequence[str] | None = None,
                     fixed: Mapping[str, str] | None = None) -> tuple[SearchMaterials, MaterialGradientSettings,
                                                                    bytes | None, str | None]:
    """這一場的材料、生效設定（步數上限已套）、材料快照內文與整份 SHA-256。

    ``--materials`` 給了：讀使用者材料庫（檔案不在、讀不進來都照講原因拒收）、代號跟搜尋家族同名拒收、起跑配置不准填固定材料、
    可最佳化材料接成家族；
    沒給、或材料庫裡沒有可最佳化材料：設定檔與產品構造預設原樣、沒有快照（資料夾名與 ``project.json`` 逐位照舊）。"""
    from aosr.config.material_gradient import load_material_gradient_settings, with_max_steps
    from aosr.gradient.fixed_surfaces import fixed_targets_of, listed_material_ids
    from aosr.gradient.run import presets_table

    base = load_material_gradient_settings(settings_path)
    entries: tuple[LibraryEntry, ...] = ()
    if args.materials is None:
        materials = SearchMaterials(base, presets_table(), ())
    else:
        entries = user_entries(args.materials)
        refuse_family_clash(base, entries)  # 跟網頁同一支、同一句（#1506-r）
        refuse_fixed_as_family(args.presets, entries)
        required = None if names is None else listed_material_ids(names, allowed, fixed or {}, args.presets)
        materials = with_user_materials(base, presets_table(), entries, required=required)
    settings = materials.settings if args.max_steps is None else with_max_steps(materials.settings, args.max_steps)
    targets = fixed_targets_of(allowed)
    user_fixed = user_fixed_entries([fixed_target_id(target) for target in targets], entries)
    for note in approximate_notes(user_fixed):
        sys.stderr.write(f"注意：{note}\n")
    if targets:
        materials = materials._replace(presets=(*materials.presets, *fixed_candidates(targets, materials.presets, user_fixed)))
    if not materials.entries and not user_fixed:
        return materials, settings, None, None
    content = snapshot_bytes(materials.entries, user_fixed)
    return materials, settings, content, hashlib.sha256(content).hexdigest()


def user_entries(materials: Path) -> tuple[LibraryEntry, ...]:
    """``--materials`` 指的使用者材料庫（開跑與建替身共用）：檔案不在、讀不進來都照講原因拒收，不當成空的。"""
    path = materials.resolve()
    if not path.is_file():
        raise MaterialsRefused(f"--materials 指的使用者材料庫 {path} 不存在，搜尋不開（沒有使用者材料就不帶這個旗標）")
    return read_user_entries(path)


def surrogate_build_materials(args: argparse.Namespace, settings_path: Path, names: Sequence[str],
                              allowed: Mapping[str, Sequence[str]]) -> tuple[SearchMaterials, tuple[LibraryEntry, ...]]:
    """建替身沿用搜尋的材料准用範圍；固定材料候選另外用原材料庫核對。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.fixed_surfaces import listed_material_ids, parse_fixed_surfaces
    from aosr.gradient.start_config import presets_table

    entries = () if args.materials is None else user_entries(args.materials)
    settings = load_material_gradient_settings(settings_path)
    refuse_family_clash(settings, entries)
    required = listed_material_ids(names, allowed, parse_fixed_surfaces(args.fixed_surface, surfaces=names), args.presets or ())
    return with_user_materials(settings, presets_table(), entries, required=required), entries


def _surrogate_identity(surrogate: Path, current: str) -> str:
    """只預讀分支；manifest 的可信度仍由完整准用閘門核對。"""
    from aosr.physics.fem_reduced_store import manifest_path

    try:
        document = json.loads(manifest_path(surrogate).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return current  # 預讀失敗仍走原閘門，由它保留既有拒收錯誤與原因。
    return str(document.get("physics_identity", current)) if isinstance(document, dict) else current


def _carryover_spot_check(model: ReducedModel, operators: FullOperators, designs: tuple[SurfaceDesign, ...],
                           scheme: Scheme, ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None, *,
                           surrogate: Path | None = None) -> SurrogateSpotCheck:
    """用下降真正的起跑材料做抽查（``ranges`` 有範圍的面起點照範圍投影，#1199），尺由登記簿讀；不套終點離散規格與匯出空腔裁切。

    分數尺之後（#1603）逐頻 dB 差只報不判，准用的替身逐頻差可以比登記簿那把大：抽查的值取登記簿那把與驗證收據記的逐頻
    最大差（``surrogate`` 給了才讀它的收據）較大的那一個——抽查抓的是完整解與替身的組式漂移，不該比建的時候驗過的還嚴。"""
    from dataclasses import replace

    from aosr.gradient.fixed_surfaces import ranged_starts
    from aosr.gradient.run import holdout_rulers
    from aosr.physics.fem_reduced import even_indices
    from aosr.physics.fem_reduced_check import spot_check_reduced
    from aosr.physics.fem_reduced_receipt import receipt_frequency_db

    axis = tuple(model.frequencies_hz[index] for index in even_indices(8, len(model.frequencies_hz)))
    impedances = _starting_impedances(designs, axis, scheme, ranged_starts(designs, ranges))
    registered = holdout_rulers().frequency
    validated = 0.0 if surrogate is None else receipt_frequency_db(surrogate)
    ruler = replace(registered, value=max(registered.value, validated))
    spot = spot_check_reduced(model, operators, impedances, axis, ruler_name=ruler.name, frequency_db=ruler.value)
    if not spot.passed:
        raise ValueError(f"替身沿用抽查不通過：最大差 {spot.max_db} dB（尺 {ruler.name}={ruler.value} dB），要重建")
    sys.stderr.write(f"替身身分換過、完整模型逐位相同、抽查 {len(axis)} 點最大差 {spot.max_db:g} dB"
                     f"（尺 {ruler.name}={ruler.value:g} dB），沿用\n")
    return spot


def _starting_impedances(designs: tuple[SurfaceDesign, ...], frequencies_hz: tuple[float, ...],
                         scheme: Scheme, ranged: Set[str] = frozenset()) -> FrequencyBoundaryImpedances:
    """保留原牆、固定材料與樣板全用搜尋同一條材料鏈；θ 先投影到盒界與總深度內（``ranged`` 那幾面先照可調範圍投影，
    :func:`~aosr.gradient.fixed_candidates.design_impedances`）。"""
    from aosr.gradient.fixed_candidates import design_impedances

    return design_impedances(designs, frequencies_hz, density_kg_m3=scheme.scene.density_kg_m3,
                             sound_speed_m_s=scheme.scene.sound_speed_m_s, ranged=ranged)


def _create_and_run(root: Path, project: GradientProject, snapshot: bytes | None = None, *,
                    gpu_index: int | None = None) -> int:
    """暫存名資料夾裡先拿鎖、寫 ``project.json``（有材料快照先寫 ``materials.json``），再換成正式名、起子行程。
    同名資料夾已在就拒收（不碰它）。"""
    from aosr.gradient import run

    folder = root / project.gradient_id
    if folder.exists():
        return _existing(folder)
    staging = Path(tempfile.mkdtemp(prefix=f".{project.gradient_id}-", dir=root))
    with _locked(staging) as descriptor:
        try:
            if snapshot is not None:
                (staging / SNAPSHOT_FILE).write_bytes(snapshot)
            run.write_json_atomic(staging / run.PROJECT_FILE, project)
            staging.rename(folder)
        except BaseException:
            (staging / run.PROJECT_FILE).unlink(missing_ok=True)
            (staging / SNAPSHOT_FILE).unlink(missing_ok=True)
            staging.rmdir()
            if folder.exists():
                return _existing(folder)
            raise
        if gpu_index is not None:
            return _spawn_and_wait(folder, "start", descriptor, device=project.device, gpu_index=gpu_index)
        return _spawn_and_wait(folder, "start", descriptor, device=project.device)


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
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gradient import run
    from aosr.reporting.physics_identity import physics_identity

    folder = args.folder.resolve()
    project = run.read_project(folder)
    if args.gpu_index is not None and project.device != "gpu":
        raise ValueError(f"--gpu-index 只有顯卡搜尋能用，這一份是用 {project.device} 跑的")
    if args.compute_check:
        sys.stderr.write(f"第三階段搜材料 {checked_search_compute(project.device)}\n")
    with _locked(folder) as descriptor:
        marker = folder / run.STOP_FILE
        # 第一次只讀、不拿停止記號鎖：拿鎖要建 .stop-lock，核對拒收的接續就在資料夾多留一個檔（#1922）。
        # 停止記號是整份換上去的（_write_stop_marker），不拿鎖也讀不到寫一半的記號。
        before_stop = _stop_marker_state(marker)
        current = physics_identity(capabilities=load_capabilities(project.capabilities_path),
                                   directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
        if current != project.physics_identity:
            sys.stderr.write(f"物理身分跟開始時不同（現在 {current}，開始時 {project.physics_identity}），"
                             "替身是舊程式建的，不接續\n")
            return EXIT_FAILED
        run.check_inputs(project)
        if project.template_settings_fingerprint is None or project.program_fingerprint is None:
            raise ValueError("這份是舊版算的，當時沒完整記錄換樣板設定與評分程式，要從頭重跑")
        with _stop_marker_lock(folder):
            after_stop = _stop_marker_state(marker)
            if after_stop is not None and after_stop != before_stop:
                sys.stderr.write("接續核對輸入期間收到停止記號，已停止\n")
                return EXIT_STOPPED
            marker.unlink(missing_ok=True)
        return _spawn_and_wait(folder, "resume", descriptor, device=project.device, gpu_index=args.gpu_index)


def _stop(args: argparse.Namespace) -> int:
    from aosr.gradient import run

    folder = args.folder.resolve()
    run.read_project(folder)
    with _stop_marker_lock(folder):
        _write_stop_marker(folder / run.STOP_FILE)
    sys.stdout.write(f"已建停止記號 {folder / run.STOP_FILE}；子行程在下一次求值之前停\n")
    return 0


def _endpoint(args: argparse.Namespace) -> int:
    """拿資料夾鎖、起終點子行程（同一條 ``_spawn_and_wait``）；輸入閘門與結果檔核對在子行程裡做。"""
    from aosr.gradient import run

    checked_device_workers(args.device, args.workers)
    folder = args.folder.resolve()
    run.read_project(folder)
    if args.compute_check:
        if args.device == "gpu":
            from aosr.gradient.surrogate_build import resolved_device

            resolved_device("gpu", 1, 0)  # 套件、卡、試解一題：用不了就在開子行程之前停下，不退回處理器
        sys.stderr.write(f"算終點 {checked_endpoint_compute(args.device, args.workers)}\n")
    with _locked(folder) as descriptor:
        if args.device == "gpu":
            return _spawn_and_wait(folder, "endpoint", descriptor, workers=args.workers, device=args.device)
        if args.workers == 1:
            return _spawn_and_wait(folder, "endpoint", descriptor)
        return _spawn_and_wait(folder, "endpoint", descriptor, workers=args.workers)


def _report(args: argparse.Namespace) -> int:
    from aosr.gradient.run import project_presets, read_project
    from aosr.gradient.report import render_report

    project = read_project(args.folder.resolve())
    project_presets(project)  # 材料快照被改過就拒收（SHA-256 對不上丟 ValueError），不印半份報告
    if (batch := project.frequency_batch) is not None:
        sys.stdout.write(f"替身頻點分批：每批 {batch} 點（反傳逐批重算）\n")
    sys.stdout.write(_max_steps_line(project))
    sys.stdout.write(render_report(args.folder.resolve()))
    return 0


def _max_steps_line(project: GradientProject) -> str:
    """報告開頭那一行往下走步數上限（#1073）：開跑時指定的照記的印；沒指定的照設定檔，讀不到或指紋不同照實說。"""
    from aosr.gradient.run import project_settings

    if project.max_steps is not None:
        return f"往下走步數上限：{project.max_steps} 步（開跑時指定）\n"
    try:
        settings = project_settings(project)
    except (OSError, ValueError) as error:
        return f"往下走步數上限：設定讀不到（{type(error).__name__}）\n"
    if settings.fingerprint != project.settings_fingerprint:
        return "往下走步數上限：設定指紋不同，無法確認這一跑的上限\n"
    return f"往下走步數上限：{settings.descent.max_steps} 步（設定檔）\n"


def _stamp_surrogate(args: argparse.Namespace) -> int:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gradient.run import holdout_rulers
    from aosr.physics.fem_reduced_store import save_operators_stamp
    from aosr.reporting.fem_reduced_scheme import export_operators
    from aosr.reporting.scheme import load_scheme

    with keep_signal_handlers():
        operators = export_operators(
            load_scheme(args.scheme), capabilities=load_capabilities(args.capabilities),
            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    target = save_operators_stamp(args.surrogate, operators, rulers=holdout_rulers())
    sys.stdout.write(f"替身完整模型指紋：{target}\n")
    return 0


_COMMANDS: Final[dict[str, tuple[str, Callable[[argparse.Namespace], int]]]] = {
    "start": ("開始", _start), "resume": ("接續", _resume), "stop": ("停止", _stop), "endpoint": ("終點", _endpoint),
    "report": ("報告", _report), "stamp-surrogate": ("補指紋", _stamp_surrogate)}


def _select_card(args: argparse.Namespace) -> None:
    """``--gpu-index``（#2080）：卡在不在先核，再把這個行程自己遮成只看得見那一張——開跑前的試解與固定材料核對在這個行程裡
    上顯卡，要在任何顯卡動作之前寫好。``start`` 限 ``--device gpu``（``resume`` 的裝置讀了資料夾才知道，在那裡核）。
    沒給就什麼都不做、也不數卡。"""
    from aosr.gradient import gpu_cards

    index = getattr(args, "gpu_index", None)
    if index is None:
        return
    if args.command == "start" and args.device != "gpu":
        raise ValueError(f"--gpu-index 只有 --device gpu 能用，這一跑是 --device {args.device}")
    problem = gpu_cards.card_problem(index, gpu_cards.card_count())
    if problem is not None:
        raise ValueError(problem)
    runtime.select_gpu(index)
    sys.stderr.write(f"只用第 {index} 號顯卡（{runtime.CUDA_DEVICES_VAR}={index}，照插槽順序）\n")


def main(argv: list[str] | None = None) -> int:
    """參數錯由 argparse 以離開碼 2 結束；其餘錯誤原文寫標準錯誤、回 1；中斷回 3。"""
    args = _parser().parse_args(argv)
    runtime.configure_calculation_jax()
    label, command = _COMMANDS[args.command]
    try:
        _select_card(args)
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
