"""新家最底下那一層：跟機器講話的唯一一個地方。

規矩卡 ``layers-import-downward-only`` 的第二條把「碰機器設定」這件事收在這個模組裡：
JAX 的設定物件、``os.environ`` 的讀寫、``os.putenv``／``os.unsetenv``，以及
``JAX_``／``XLA_`` 開頭的環境變數名，別的模組寫出來就紅。

**為什麼要有這個模組。** v2 事故 ``import-time-global-flip-poisons-suite``：某一支模組
在**載入的時候**翻了一次 JAX 的全域設定，從此整套測試跑在另一組精度上，而紅綠上只看得到
「昨天會過今天不過」——沒有人指得出是哪一行改的。把那件事收進一個模組、一支函式，
改設定這件事就變成「誰叫了 :func:`configure_jax`」，看得見也追得到。

**這支函式不 import jax。** 平台與精度這兩件事 JAX 自己就吃環境變數，而且環境變數要在
JAX 第一次載入**之前**寫好才算數——先 ``import jax`` 再改設定，本身就是那筆事故的形狀。
所以這一層只寫環境變數，不碰函式庫；jax 進不進得了依賴清單是另一張票的事。

**預設不碰真的環境。** ``env`` 這一格交什麼就寫到哪裡，沒交才是行程自己的環境。
測試一律交一個普通的 dict 進來——測試不准改真環境（規矩卡 ``tests-isolated-from-real-env``）。
"""
from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

# JAX 讀這兩格決定「跑在哪個裝置上」與「浮點數要不要六十四位元」。
# 名字寫在這裡是這個模組的特權：別的模組寫出同樣的字串就紅。
PLATFORMS_VAR = "JAX_PLATFORMS"
ENABLE_X64_VAR = "JAX_ENABLE_X64"
COMPILATION_CACHE_DIR_VAR = "JAX_COMPILATION_CACHE_DIR"
PERSISTENT_CACHE_MIN_COMPILE_TIME_VAR = "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"
PERSISTENT_CACHE_MIN_ENTRY_SIZE_VAR = "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"
XLA_FLAGS_VAR = "XLA_FLAGS"
# 開機查顯卡的子行程不准先佔走大半顯卡記憶體（JAX 預設一接上顯卡就先拿七成五）：同時有顯卡搜尋在跑時，
# 一佔就可能失敗，查的結果反而說「接不上」。
XLA_PREALLOCATE_VAR = "XLA_PYTHON_CLIENT_PREALLOCATE"
# CUDA 讀這一格決定看得到哪幾張卡；空字串或 -1 等於把卡全藏起來（nvidia-smi 不吃這一格，照樣列得出卡）。
CUDA_DEVICES_VAR = "CUDA_VISIBLE_DEVICES"
# CUDA 預設把最快的卡排第一，跟 nvidia-smi 的編號（照插槽順序）不一定相同；指定第幾張卡時改成照插槽順序（#2080）。
CUDA_ORDER_VAR = "CUDA_DEVICE_ORDER"
CUDA_PCI_ORDER = "PCI_BUS_ID"

# 環境變數只吃字串，布林要寫成這兩個字。
TRUE_TEXT = "true"
FALSE_TEXT = "false"
DEFAULT_PARDISO_THREADS = 1
_CHILD_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "VIRTUAL_ENV", "TMPDIR")
# OpenXLA（jaxlib 0.10.1 的 xla::DefaultThreadPoolSize）讀 PJRT_NPROC 決定 CPU 執行緒池大小；
# 舊文件常寫的 XLA_FLAGS --xla_cpu_multi_thread_eigen=false 與 intra_op_parallelism_threads 在此版不縮執行緒池。
PJRT_NPROC_VAR = "PJRT_NPROC"
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", PJRT_NPROC_VAR)
# 低頻有限元素用哪個裝置算（#1639）：父行程（網頁、搜尋）決定，經 child_process_env 交給子行程，子行程只在這裡讀。
FEM_DEVICE_VAR = "AOSR_FEM_DEVICE"
FEM_CPU_CORES_VAR = "AOSR_FEM_CPU_CORES"
FemDevice = Literal["cpu", "gpu"]


@dataclass(frozen=True)
class FemCompute:
    """低頻有限元素的裝置與這個行程可用的處理器核心數（顯卡時核心數只給父行程排版用）。

    ``explicit`` 是不是父行程明寫的：沒寫的是直接叫函式庫或命令列（考卷、手動），走舊的單緒處理器路線。
    """

    device: FemDevice
    cpu_cores: int
    explicit: bool = True

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "gpu"):
            raise ValueError(f"有限元素裝置只收 cpu 或 gpu，收到 {self.device!r}")
        if isinstance(self.cpu_cores, bool) or not isinstance(self.cpu_cores, int) or self.cpu_cores < 1:
            raise ValueError(f"有限元素處理器核心數必須是正整數，收到 {self.cpu_cores!r}")


def fem_compute(*, env: Mapping[str, str] | None = None) -> FemCompute:
    """這個行程的低頻有限元素裝置：兩格都沒寫＝舊的單緒處理器路線；只寫一格或寫錯字就停，不猜。"""
    source = os.environ if env is None else env
    device, cores = source.get(FEM_DEVICE_VAR), source.get(FEM_CPU_CORES_VAR)
    if device is None and cores is None:
        return FemCompute("cpu", DEFAULT_PARDISO_THREADS, explicit=False)
    if device is None or cores is None:
        raise ValueError(f"{FEM_DEVICE_VAR} 與 {FEM_CPU_CORES_VAR} 要一起給")
    if device not in ("cpu", "gpu") or not cores.isdigit():
        raise ValueError(f"有限元素裝置設定看不懂：{FEM_DEVICE_VAR}={device!r}、{FEM_CPU_CORES_VAR}={cores!r}")
    return FemCompute(cast(FemDevice, device), int(cores))


def default_jax_cache_dir(*, env: Mapping[str, str] | None = None) -> Path:
    """網頁啟動的計算共用一個使用者快取目錄。"""
    source = os.environ if env is None else env
    xdg = source.get("XDG_CACHE_HOME")
    home = source.get("HOME")
    base = Path(xdg) if xdg else (Path(home) if home else Path.home()) / ".cache"
    return base.absolute() / "aosr" / "jax-compile"


def inherited_jax_cache_dir() -> Path | None:
    """中間行程只轉交上游明確開的編譯快取；手動開的命令列預設沒有。"""
    directory = os.environ.get(COMPILATION_CACHE_DIR_VAR)
    return Path(directory) if directory else None


def thread_count(*, env: Mapping[str, str] | None = None) -> int | None:
    """讀四個執行緒設定（OpenMP、MKL、OpenBLAS、OpenXLA）；全沒寫回 None，只寫一部分或互相不合就報錯。"""
    source = os.environ if env is None else env
    values = tuple(source.get(name) for name in _THREAD_ENV)
    if all(value is None for value in values):
        return None
    counts = tuple(int(value) if value and value.isascii() and value.isdecimal() else 0 for value in values)
    count = counts[0]
    if count < 1 or any(value != count for value in counts):
        settings = "、".join(f"{name}={value!r}" for name, value in zip(_THREAD_ENV, values, strict=True))
        raise ValueError(f"緒數設定要是相同的正整數：{settings}")
    return count


def child_process_env(*, threads: int | None = None, env: Mapping[str, str] | None = None,
                      fem: FemCompute | None = None, jax_cache_dir: Path | None = None) -> dict[str, str]:
    """計算子行程只繼承執行所需環境，並固定使用伺服器的套件來源。

    ``threads`` 不給時維持既有環境；正整數時另設 OpenMP、MKL、OpenBLAS 與
    OpenXLA CPU 執行緒池（``PJRT_NPROC``）的執行緒數。搜尋的工作行程用 1；小於 1 拒收。
    ``fem`` 給了就寫低頻有限元素的裝置與核心數兩格（#1639）；不給就不寫，子行程走舊的單緒處理器路線。
    ``jax_cache_dir`` 給了才開磁碟編譯快取，包括短小的編譯項目。
    ``env`` 供測試注入繼承來源；JAX 的裝置與精度由子行程正式入口設定。
    """
    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError("子行程執行緒數必須是正整數")
    package_file = sys.modules["aosr"].__file__
    if package_file is None:
        raise RuntimeError("計算套件沒有來源檔")
    source = os.environ if env is None else env
    child = {name: source[name] for name in _CHILD_ENV if name in source}
    child["PYTHONPATH"] = str(Path(package_file).resolve().parent.parent)
    if threads is not None:
        for name in _THREAD_ENV:
            child[name] = str(threads)
    if fem is not None:
        child[FEM_DEVICE_VAR] = fem.device
        child[FEM_CPU_CORES_VAR] = str(fem.cpu_cores)
    if jax_cache_dir is not None:
        child[COMPILATION_CACHE_DIR_VAR] = str(jax_cache_dir)
        child[PERSISTENT_CACHE_MIN_COMPILE_TIME_VAR] = "0"
        child[PERSISTENT_CACHE_MIN_ENTRY_SIZE_VAR] = "-1"
    return child


def preload_mkl(prefix: str | Path | None = None) -> Path:
    """從目前直譯器的 ``lib`` 目錄把 MKL 載入行程的全域符號表。

    pydiso 的編譯產物可能留著另一台機器的舊 RUNPATH；先從 ``sys.prefix/lib`` 載入
    ``libmkl_rt.so.3``，讓後續 import 不依賴外部環境變數。路徑缺席就直接失敗，刻意
    不搜尋其他目錄，也不退回另一套解法。

    :param prefix: 測試可注入的直譯器前綴；不交時使用目前行程的 ``sys.prefix``。
    :returns: 已載入的 MKL 動態函式庫路徑。
    :raises FileNotFoundError: 指定前綴下沒有必要的 MKL 動態函式庫。
    """
    chosen_prefix = Path(sys.prefix) if prefix is None else Path(prefix)
    library = chosen_prefix / "lib" / "libmkl_rt.so.3"
    if not library.is_file():
        raise FileNotFoundError(f"required MKL runtime library not found: {library}")
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    return library


def set_pardiso_threads(num_threads: int = DEFAULT_PARDISO_THREADS) -> None:
    """設定 PARDISO 的函式庫全域執行緒數；預設為可重現的單緒。

    呼叫端必須先用 :func:`preload_mkl` 載入 MKL。這個設定是函式庫全域狀態，
    因而只准由最底層 runtime 模組碰；物理層只能呼叫這個邊界函式。

    :param num_threads: 正整數執行緒數。
    :raises ValueError: 執行緒數不是正整數。
    """
    if num_threads < 1:
        raise ValueError(f"PARDISO 執行緒數必須是正整數，收到 {num_threads}")
    from pydiso.mkl_solver import set_mkl_pardiso_threads

    set_mkl_pardiso_threads(num_threads)


def configure_jax(
    *,
    platforms: str,
    enable_x64: bool,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """把 JAX 的平台與精度寫進環境，回傳這一次真的寫了哪幾格。

    :param platforms: 要 JAX 用哪個平台（``"cpu"``、``"cpu,cuda"`` 這種逗號清單）。
        空字串不准：那等於「隨便你挑」，而「隨便挑」正是同一份程式在兩台機器上算出
        兩個答案的來源。
    :param enable_x64: 要不要六十四位元浮點數。
    :param env: 要寫進哪一個環境。不交就是這個行程自己的環境
        （``os.environ``——碰它是這個模組的特權）。測試請交一個普通的 dict 進來。
    :returns: 這一次寫下去的那幾格（名字對值），照寫進去的樣子回。
    :raises ValueError: ``platforms`` 是空的或只有空白。

    這支函式**只寫環境變數、不 import jax**：那兩格要在 JAX 第一次載入之前寫好才算數，
    載入之後再改就是 v2 事故 ``import-time-global-flip-poisons-suite`` 的形狀。
    """
    chosen = platforms.strip()
    if not chosen:
        raise ValueError(
            "platforms 不准是空的——沒有指定平台就是讓函式庫當場挑一個，"
            "同一份程式在兩台機器上會算出兩個答案，而且從結果上看不出來"
        )
    target = os.environ if env is None else env
    written = {
        PLATFORMS_VAR: chosen,
        ENABLE_X64_VAR: TRUE_TEXT if enable_x64 else FALSE_TEXT,
    }
    for name, value in written.items():
        target[name] = value
    return written


def configure_calculation_jax(*, env: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """正式入口固定中央處理器與雙精度；已載入時只准沿用相同生效設定。"""
    if env is None and "jax" in sys.modules:
        effective = jax_settings()
        expected = ("cpu", True)
        if effective != expected:
            raise RuntimeError(
                f"JAX 已載入，生效的是 {effective!r}，要的是 {expected!r}；"
                "這是 v2 事故 import-time-global-flip-poisons-suite 的形狀"
            )
    return configure_jax(platforms="cpu", enable_x64=True, env=env)


def configure_gpu_probe(env: MutableMapping[str, str]) -> dict[str, str]:
    """開機查顯卡的子行程環境（#1591，老闆 12-03 沒用顯卡要提醒）：跟顯卡搜尋工人同一組平台與精度，
    再加「不預先佔顯卡記憶體」；只寫交進來的那一份，不碰這個行程自己的環境。"""
    written = configure_jax(platforms="cuda,cpu", enable_x64=True, env=env)
    env[XLA_PREALLOCATE_VAR] = FALSE_TEXT
    return {**written, XLA_PREALLOCATE_VAR: FALSE_TEXT}


def select_gpu(index: int | None, *, env: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """只讓行程看得見第 ``index`` 張顯卡（編號跟 ``nvidia-smi -L`` 一樣），回這一次寫了哪幾格（#2080）。

    看得見的那一張在行程裡就是第一張，JAX、顯卡分解器與自動分批讀的都是它。``index`` 是 None 就一格都不寫、回空的：
    跟沒有這一支之前一樣（看得見每一張卡）。``env`` 不交就寫這個行程自己的環境，要在載入 CUDA 之前寫才算數。
    """
    if index is None:
        return {}
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"顯卡編號要是 0 以上的整數，收到 {index!r}")
    target = os.environ if env is None else env
    written = {CUDA_ORDER_VAR: CUDA_PCI_ORDER, CUDA_DEVICES_VAR: str(index)}
    target.update(written)
    return written


def cuda_devices_hidden(*, env: Mapping[str, str] | None = None) -> bool:
    """這個行程是不是把顯卡全藏起來了（``CUDA_VISIBLE_DEVICES`` 是空字串或 -1）；沒設這一格就是看得到。"""
    source = os.environ if env is None else env
    value = source.get(CUDA_DEVICES_VAR)
    return value is not None and value.strip() in {"", "-1"}


class _JaxConfig(Protocol):
    jax_platforms: str | None
    jax_enable_x64: bool


def jax_settings(*, env: Mapping[str, str] | None = None) -> tuple[str | None, bool]:
    """量當下設定；已載入就讀 JAX 設定，冷行程讀環境，絕不為身分載入 JAX。

    未指定的平台以 None 保留自動選擇的身分；精度的冷預設與 JAX 一樣為關閉。
    已載入時不信後改的環境；env 只供冷行程測試注入。
    """
    loaded = sys.modules.get("jax")
    if loaded is not None:
        config = cast(_JaxConfig, loaded.config)
        return config.jax_platforms or None, config.jax_enable_x64
    source = os.environ if env is None else env
    flag = source.get(ENABLE_X64_VAR, FALSE_TEXT).lower()
    if flag not in {"y", "yes", "t", "true", "on", "1", "n", "no", "f", "false", "off", "0"}:
        raise ValueError(f"無效的 JAX 雙精度設定：{flag!r}")
    return source.get(PLATFORMS_VAR) or None, flag in {"y", "yes", "t", "true", "on", "1"}


@contextmanager
def double_precision() -> Iterator[None]:
    """這一段 JAX 計算用雙精度，離開就回到行程原本的設定；只影響叫它的那一條執行緒（JAX 的上下文設定是逐執行緒的）。

    給「同一支程式在單精度行程裡也要算雙精度真值」的地方用（密軸早期路的陣列版，老闆 12-04 高頻改整批算）：
    不改全域、不在載入時翻，所以不是 v2 事故 ``import-time-global-flip-poisons-suite`` 的形狀。
    呼叫時 JAX 一定已經被呼叫端載入，這裡才 import，不會為了它提早載入 JAX。
    """
    import jax

    with jax.enable_x64(True):
        yield
