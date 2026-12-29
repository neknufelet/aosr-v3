"""牆面材料梯度搜尋命令列（#2208 直接求解）：``python -m aosr.gradient.cli start|resume|stop|endpoint|report``。

- ``start --scheme <方案檔> --purpose <用途> --root <資料夾根> --input-version <輸入版本> --presets <每一片怎麼開始> …``：
  這裡只核參數與材料庫，把全部輸入寫成 ``start-request.json``，起**一個**計算行程；那個行程做完六項前檢才寫 ``project.json`` v2、
  把資料夾換成正式名 ``<root>/<32 位十六進位>/``（名字由輸入算，同一組輸入同一個資料夾），拿同一個固定模型接著把搜尋跑完。
  檢到第幾項、哪幾區沒過寫在 ``<root>/start-check.json``；沒過就不留資料夾，證據在 ``<root>/start-refused.json``。
- ``resume <資料夾>``：拿鎖、重算現在的物理身分跟 ``project.json`` 比（不同就拒收），逐格核輸入，清掉留下的 ``stop`` 記號，
  子行程照帳本接著跑（固定模型在那裡從快取拿或重建、核過摘要與前檢證據）；用什麼裝置照開跑時的那一個。
- ``stop <資料夾>``：建 ``stop`` 記號，不拿鎖，回 0；子行程在下一次求值之前停。前檢那一段還沒有資料夾，停行程就是停。
- ``endpoint <資料夾>``：搜尋跑完之後拿鎖、起子行程做終點（:mod:`aosr.gradient.direct_finish`）：選定規格與原牆各送一次正式 04。
  ``--formal-store`` 給幾份工作共用同一個夾，同一份原牆只算一次。
- ``report --folder <資料夾>``：只讀，印選了什麼、分數、兩份 04 報告在哪。

舊替身流程留下的資料夾只准看：每一個入口都在動任何檔之前拒絕，拿到鎖之後再判一次（:mod:`aosr.gradient.folder_files`）。

離開碼跟擺位搜尋命令列同一套：0 完成、1 失敗（錯誤原文寫標準錯誤）、2 參數錯、3 中斷或停止記號。
資料夾鎖：資料夾本身的描述子 ``flock``，子行程經 ``pass_fds`` 繼承；父行程只關自己那一份、不解鎖。
``start`` 在暫存名（點開頭）的資料夾裡先拿鎖，計算行程寫好 ``project.json`` 才換成正式名，所以看得到的資料夾一出現就有鎖：
另一個 ``start`` 撞到同名資料夾時，鎖被拿著就報「還有計算在跑」，沒被拿著就報「已存在、用 resume」，兩種都回 1。
父行程收到 SIGTERM、SIGHUP（只在 ``__main__`` 轉成中斷）就對子行程群送 SIGTERM，等它寫完 interrupted 再回 3。
建子行程那一刻把 SIGINT、SIGTERM、SIGHUP 暫時擋住（``pthread_sigmask``），建好、``process`` 拿到手才放開：
中斷不會落在「子行程已經起了、父行程還不知道它」的那一段，所以不留孤兒；子行程繼承了擋住的遮罩，入口裝好轉換之後自己放開。
``TERMINATE_GRACE_S`` 是送 SIGTERM 之後等子行程自己結束的寬限秒數，過了才 SIGKILL；它是收行程的耐心，不是精度門檻。

資料夾根由 ``--root`` 給，不放進網頁讀的 ``searches/``：網頁會把 32 位十六進位資料夾當擺位搜尋去讀，這裡沒有那邊的檔。

``--device gpu`` 才用顯卡：聲壓在顯卡上解、處理器雙精度修正，``--gpu-index`` 指定只用哪一張。顯卡壞了、忙著或看不到就停，不改用處理器；
處理器要人明選。這個行程自己不載入 JAX 的運算，也不碰顯卡，卡只有計算行程看得到。
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator, Sequence, Set
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Final, NamedTuple

from aosr import runtime
from aosr.config.compute_devices import ActualCompute, Device, allowed_cpu_cores, checked_compute, stage_cpu_cores
from aosr.config.material_gradient import MOUNT_RIGID, MOUNTS, fixed_target_id
from aosr.config.paths import config_path
from aosr.gradient import folder_files, gpu_cards, result_documents
from aosr.gradient.result_documents import DirectProject, StartRequest

EXIT_FAILED: Final = 1
EXIT_STOPPED: Final = 3
SEARCHES_DIR: Final = "searches"
KEEP_WALL: Final = "none"
# 前檢還沒過的資料夾：點開頭，網頁與別的讀者都不當成一場搜尋。
STAGING_PREFIX: Final = ".start-"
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


def _presets(text: str) -> tuple[str | None, ...]:
    """``a,b,none,...``：每一片從哪個構造開始，``none`` 從原本的牆開始；片數讀了方案才核。"""
    items = tuple(item.strip() for item in text.split(","))
    if any(not item for item in items):
        raise argparse.ArgumentTypeError(f"--presets 每一片都要寫一個構造代號（從原本的牆開始寫 {KEEP_WALL}），收到空的一格")
    return tuple(None if item == KEEP_WALL else item for item in items)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.gradient.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="開始牆面材料梯度搜尋")
    start.add_argument("--scheme", type=Path, required=True, help="方案檔（座位組要一主位加六周圍點）")
    start.add_argument("--purpose", required=True, help="用途（評分設定）")
    start.add_argument("--root", type=Path, required=True, help="資料夾根（不要放在網頁讀的 searches/ 底下）")
    start.add_argument("--input-version", required=True, help="這一次輸入是哪一版（網頁預覽時算的那一個；手動跑給自己認得的字）")
    start.add_argument("--presets", type=_presets, required=True, metavar="構造,構造,…",
                       help=f"每一片從哪個構造開始，照方案面片的順序；從原本的牆開始寫 {KEEP_WALL}")
    start.add_argument("--mount", choices=MOUNTS, default=MOUNT_RIGID,
                       help="安裝方式：rigid 樣板照原樣（剛背）；on_wall 貼在原牆上（新增層背後接方案原本那面牆）")
    start.add_argument("--fixed-surface", action="append", default=[], metavar="面=材料id",
                       help="不參與搜尋的面用什麼材料，可重複；寫 scheme-material 就是用方案檔那一面自己的材料")
    start.add_argument("--max-depth", action="append", default=[], metavar="面=公尺",
                       help="每面總深度上限（跟家族自己的上限取較嚴；放不下的家族不換過去），可重複；整面或面片，例如 x0=0.08、x0@a=0.08")
    start.add_argument("--allowed", action="append", default=[], metavar="面=目標,目標",
                       help="每面（或面片）准換過去的，可重複：家族代號、fixed:<材料代號>（整塊換成固定材料）、none；沒給的面全部家族與 none 都准")
    start.add_argument("--range", action="append", default=[], metavar="面=家族:棉下,棉上[:空腔下,空腔上]",
                       help="這一面這一族自己的可調範圍（公尺），可重複，例如 x0@a=glass_wool_48k:0.05,0.1:0,0.08：只准收窄、棉厚下上要是產品厚度")
    start.add_argument("--tie", action="append", default=[], metavar="片=片",
                       help="成對的兩片（面片代號），可重複，例如 y0@a=yL@a：這兩片的厚度與空腔每一步都相同、換材料種類一起換")
    start.add_argument("--materials", type=Path, default=None, metavar="材料庫.json",
                       help="使用者材料庫（網頁資料夾的 materials.json 的複本）；存一份快照進搜尋資料夾，不給就只用設定檔的家族")
    start.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="用什麼算：cpu 處理器雙精度；gpu 顯卡解、處理器雙精度修正")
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
    endpoint.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="正式 04 的低頻用什麼算")
    endpoint.add_argument("--formal-store", type=Path, default=None, metavar="資料夾",
                          help="算好的正式 04 放哪裡給別的工作共用（同一份原牆只算一次）；不給就放在搜尋資料夾裡")
    for command in (start, resume):
        command.add_argument("--model-cache", type=Path, default=None, metavar="資料夾",
                             help="固定模型的快取根（底下自己開 cache/）；不給就每次重切網格")
        command.add_argument("--clean-model-cache", action="store_true", help="那個快取根歸這個程式管，放不下時可以清掉沒人在用的舊模型")
    for command in (start, resume, endpoint):
        command.add_argument("--gpu-index", type=gpu_cards.parse_index, default=None, metavar="N", help="限顯卡：" + gpu_cards.INDEX_HELP)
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


def _report_compute(stage: str, label: str, device: Device) -> None:
    """``--compute-check``：開算之前先拿實際用的跟規定表比，不合就停下（老闆 12-04）。用處理器一律是人選的。"""
    if device == "gpu":
        actual = ActualCompute(device="gpu", processes=1, threads_per_process=1)
    else:
        threads = min(allowed_cpu_cores(), stage_cpu_cores(stage))
        actual = ActualCompute(device="cpu", processes=1, threads_per_process=threads, chosen_cpu=True)
    sys.stderr.write(f"{label} {checked_compute(stage, actual)}\n")


class Card(NamedTuple):
    """計算行程用什麼算、只准看見第幾張卡（None 是照機器原本的順序）。"""

    device: Device
    number: int | None


def _checked_card(device: Device, index: int | None) -> Card:
    """指定了卡就先核用不用得了；這個行程自己不碰顯卡。"""
    if index is not None:
        if device != "gpu":
            raise ValueError(f"--gpu-index 只有用顯卡算才給，這一跑是 --device {device}")
        if (problem := gpu_cards.card_problem(index, gpu_cards.card_numbers())) is not None:
            raise ValueError(problem)
    return Card(device, index)


def _spawn_and_wait(folder: Path, mode: str, lock_fd: int, *, card: Card, extra: Sequence[str] = ()) -> int:
    """起雙精度子行程（新的行程群、繼承鎖），等它結束、把離開碼傳出來。

    搜尋用顯卡時子行程看得見那一張卡，而且不預先佔滿記憶體（顯卡上還有分解器跟處理器參考行程要並存）；終點行程自己不上顯卡，
    正式 04 是它另起的行程（卡號用參數交過去）。"""
    env = runtime.child_process_env(threads=1, jax_cache_dir=runtime.inherited_jax_cache_dir())
    if card.device == "gpu" and mode != "endpoint":
        runtime.select_gpu(card.number, env=env)
        runtime.configure_gpu_probe(env)
    else:
        runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    process: subprocess.Popen[bytes] | None = None
    try:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, FORWARDED_SIGNALS)
        try:
            process = subprocess.Popen([sys.executable, "-m", "aosr.gradient.worker", str(folder), mode, *extra], env=env,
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


def _cache_arguments(args: argparse.Namespace) -> tuple[str | None, bool]:
    if args.model_cache is None:
        if args.clean_model_cache:
            raise ValueError("--clean-model-cache 要跟 --model-cache 一起給")
        return None, False
    root = args.model_cache.resolve()
    if not root.is_dir():
        raise ValueError(f"--model-cache 指的資料夾 {root} 不存在")
    folder_files.refuse_write_into(root / "cache")  # 快取只寫這一層底下，根的其他東西不歸它
    return str(root), args.clean_model_cache


def _materials(args: argparse.Namespace, scheme: Path, *, allowed: dict[str, tuple[str, ...]], fixed: dict[str, str]) -> bytes | None:
    """``--materials`` 那份使用者材料庫裡這一場用得到的，寫成快照的內文；沒有使用者材料是 None。
    檔不在、讀不進來、代號跟設定檔的家族撞名、拿固定材料當起跑構造都拒收。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.direct_plan import scheme_surfaces
    from aosr.gradient.fixed_surfaces import fixed_targets_of, listed_material_ids
    from aosr.gradient.start_config import presets_table
    from aosr.materials.search_library import (
        MaterialsRefused, approximate_notes, read_user_entries, refuse_family_clash, refuse_fixed_as_family, snapshot_bytes,
        user_fixed_entries, with_user_materials,
    )

    if args.materials is None:
        return None
    path = args.materials.resolve()
    if not path.is_file():
        raise MaterialsRefused(f"--materials 指的使用者材料庫 {path} 不存在，搜尋不開（沒有使用者材料就不帶這個旗標）")
    entries, base = read_user_entries(path), load_material_gradient_settings(args.settings)
    refuse_family_clash(base, entries)
    refuse_fixed_as_family(args.presets, entries)
    required = listed_material_ids(scheme_surfaces(scheme), allowed, fixed, args.presets)
    found = with_user_materials(base, presets_table(), entries, required=required)
    user_fixed = user_fixed_entries([fixed_target_id(target) for target in fixed_targets_of(allowed)], entries)
    for note in approximate_notes(user_fixed):
        sys.stderr.write(f"注意：{note}\n")
    return snapshot_bytes(found.entries, user_fixed) if found.entries or user_fixed else None


def _start(args: argparse.Namespace) -> int:
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.fixed_surfaces import parse_allowed_targets, parse_fixed_surfaces, parse_max_depths, parse_ranges
    from aosr.gradient.start_config import refuse_changed_settings
    from aosr.gradient.ties import parse_ties
    from aosr.materials.search_library import SNAPSHOT_FILE

    card = _checked_card(args.device, args.gpu_index)
    if args.compute_check:
        _report_compute("gradient_search", "第三階段搜材料", card.device)
    root, scheme = args.root.resolve(), args.scheme.resolve()
    if root.name == SEARCHES_DIR:
        raise ValueError(f"--root 不要放在 {SEARCHES_DIR}/：網頁會把裡面的資料夾當擺位搜尋讀")
    folder_files.refuse_write_into(root)  # 舊工作、舊搜尋裡面不開新的：在讀設定、建任何資料夾之前（#2208 R4-1）
    settings = load_material_gradient_settings(args.settings)
    refuse_changed_settings(settings, args.settings_fingerprint)
    fixed, allowed = parse_fixed_surfaces(args.fixed_surface, surfaces=len(args.presets)), parse_allowed_targets(args.allowed)
    snapshot, (cache, may_clean) = _materials(args, scheme, allowed=allowed, fixed=fixed), _cache_arguments(args)
    capabilities = args.capabilities.resolve()
    physics = _physics_now(capabilities)

    def request(folder: Path) -> StartRequest:
        return StartRequest(
            input_version=args.input_version, scheme_path=str(scheme), purpose=args.purpose, settings_path=str(args.settings.resolve()),
            settings_fingerprint=settings.full_fingerprint, capabilities_path=str(capabilities), physics_identity=physics,
            engine_commit=args.engine_commit, presets=args.presets, mount=args.mount, fixed_surfaces=fixed,
            max_depths=parse_max_depths(args.max_depth), device=card.device, max_steps=args.max_steps,
            materials_path=None if snapshot is None else str(folder / SNAPSHOT_FILE),
            materials_sha256=None if snapshot is None else hashlib.sha256(snapshot).hexdigest(),
            allowed_targets=allowed, ties=parse_ties(args.tie), ranges=parse_ranges(args.range), model_cache=cache, may_clean_cache=may_clean)

    request(root)  # 格式不對的在建任何資料夾之前就拒收
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=root))
    try:
        with _locked(staging) as descriptor:
            if snapshot is not None:
                (staging / SNAPSHOT_FILE).write_bytes(snapshot)
            result_documents.write_json_atomic(staging / folder_files.REQUEST_FILE, request(staging))
            return _spawn_and_wait(staging, "start", descriptor, card=card)
    finally:
        # 前檢過了的資料夾已經換成正式名、這裡是空的；還在就是沒開成，留著沒有用。
        shutil.rmtree(staging, ignore_errors=True)


def existing_folder(folder: Path) -> str:
    """同一組輸入的資料夾已經在了：還有計算在跑就講在跑，不然講可以接續。不碰那個資料夾。"""
    try:
        with _locked(folder):
            return f"資料夾 {folder} 已存在：同一組輸入已經開始過，要接續用 resume"
    except FolderBusy as error:
        return str(error)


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
    folder_files.require_direct_in_place(folder)
    project = result_documents.read_direct_project(folder)
    card, (cache, may_clean) = _checked_card(project.device, args.gpu_index), _cache_arguments(args)
    if args.compute_check:
        _report_compute("gradient_search", "第三階段搜材料", card.device)
    with _locked(folder) as descriptor:
        folder_files.require_direct_in_place(folder)
        marker = folder / folder_files.STOP_FILE
        # 第一次只讀、不拿停止記號鎖：拿鎖要建 .stop-lock，核對拒收的接續就在資料夾多留一個檔（#1922）。
        # 停止記號是整份換上去的（_write_stop_marker），不拿鎖也讀不到寫一半的記號。
        before_stop = _stop_marker_state(marker)
        if (current := _physics_now(Path(project.capabilities_path))) != project.physics_identity:
            sys.stderr.write(f"物理身分跟開始時不同（現在 {current}，開始時 {project.physics_identity}），不接續\n")
            return EXIT_FAILED
        _check_inputs(project)
        with _stop_marker_lock(folder):
            after_stop = _stop_marker_state(marker)
            if after_stop is not None and after_stop != before_stop:
                sys.stderr.write("接續核對輸入期間收到停止記號，已停止\n")
                return EXIT_STOPPED
            marker.unlink(missing_ok=True)
        extra = () if cache is None else ("--model-cache", cache, *(("--clean-model-cache",) if may_clean else ()))
        return _spawn_and_wait(folder, "resume", descriptor, card=card, extra=extra)


def _physics_now(capabilities_path: Path) -> str:
    """現在的正式 04 會有的物理身分。這把連 JAX 的平台與精度都算在內，所以只在這個父行程量：它跟 04 同一組（處理器＋雙精度）。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.reporting.physics_identity import physics_identity

    return physics_identity(capabilities=load_capabilities(capabilities_path),
                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def _check_inputs(project: DirectProject) -> None:
    from aosr.gradient.direct_start import check_inputs

    check_inputs(project)


def _stop(args: argparse.Namespace) -> int:
    folder = args.folder.resolve()
    folder_files.require_direct_in_place(folder)
    result_documents.read_direct_project(folder)
    with _stop_marker_lock(folder):
        folder_files.require_direct_in_place(folder)
        _write_stop_marker(folder / folder_files.STOP_FILE)
    sys.stdout.write(f"已建停止記號 {folder / folder_files.STOP_FILE}；子行程在下一次求值之前停\n")
    return 0


def _endpoint(args: argparse.Namespace) -> int:
    """拿資料夾鎖、起終點子行程（同一條 ``_spawn_and_wait``）；結果檔核對在子行程裡做。"""
    folder = args.folder.resolve()
    folder_files.require_direct_in_place(folder)
    result_documents.read_direct_project(folder)
    card = _checked_card(args.device, args.gpu_index)
    if args.compute_check:
        _report_compute("endpoint", "算終點", card.device)
    extra = ["--device", card.device]
    if card.number is not None:
        extra += ["--gpu-index", str(card.number)]
    if args.formal_store is not None:
        folder_files.refuse_write_into(args.formal_store)
        extra += ["--formal-store", str(args.formal_store.resolve())]
    with _locked(folder) as descriptor:
        folder_files.require_direct_in_place(folder)
        return _spawn_and_wait(folder, "endpoint", descriptor, card=card, extra=extra)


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
