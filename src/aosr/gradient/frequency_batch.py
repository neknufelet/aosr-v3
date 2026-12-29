"""替身逐頻求解沒指定每批幾點時，照裝置記憶體上限與替身大小自動分批。

替身細了以後一次解全部頻點會同時放出「頻點數 × 階數²」個複數：188 頻點、階數 3674 的單精度鏈
光一份系統矩陣就要 18.9 GiB，顯卡一開跑就爆（2026-11-29 hsin_hsu_v3_zones）。分批只是把同樣的
逐頻小系統排成幾批算（``reduced_pressures`` 的 ``frequency_batch``，反傳逐批重算），數學一樣。

只用靜態的量決定批量：裝置記憶體**上限**（不是此刻剩多少）、階數、面片數、頻點數、複數寬度。
同一台機器、同一份替身每次算出同一個數，接續與終點跟開跑走同一條路；放得下一次全部時回 None，
跟沒有這支之前逐位一樣。顯卡上另有每批上限（#1503：公式沒算六類評分那一塊），頻點多於上限就照上限分；
這一條上線前開跑、上線後接續的顯卡搜尋，可能從一次全部換成分批（數學一樣，單精度末位可能不同）。
使用者自己填了批量就照填的，不改。

直解不解那些稠密小系統（分解在外部稀疏求解器裡），一批要放的是六類評分陣列與這一批的聲壓、偏導：走
:func:`direct_score_batch`，記憶體上限與顯卡每批上限照用同一份，不看階數與面片數（#2208 B3）。
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol

import jax

from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_jax import is_plain_integer

# 2026-11-29 florian-coder（RTX 3060，JAX 預設記憶體池上限 9.37e9 位元組）用當天那份替身（階數 3674、25 面片、
# 188 頻點、單精度、求值＋梯度）實測每批 4／8／16 點的峰值 3.35e9／3.79e9／5.02e9，32 點要一塊 6.54 GiB 配不到。
# 以下都以「一份階數²單精度複數矩陣」（那份替身約 1.08e8 位元組）為單位，從那幾個數讀出來：
# 每多一個頻點，最大那一塊暫存多約兩份（系統矩陣與反傳重算的 LU）。
MATRICES_PER_FREQUENCY: Final = 2
# 不跟頻點數走的那一塊：裝置上的邊界算子（每面片半份到一份）加上剛性、質量與固定暫存。
MATRICES_PER_PATCH: Final = 1
FIXED_MATRICES: Final = 10
# 裝置記憶體上限只拿這個比例給替身求解，其餘留給六類評分、材料鏈、編譯器暫存與記憶體碎片
# （32 點那次總量看似放得下，卻配不到一整塊）。那張卡算出每批 12 點，峰值落在實測 8～16 點之間。
GPU_MEMORY_SHARE: Final = 0.7
# 處理器那邊上限是整台機器的實體記憶體，網頁、建替身與別的行程也在用，只拿小一份。處理器每一點的暫存比顯卡大：
# 同一份替身的開跑精度參考（雙精度、只求值）照 0.3 份分成每批 16 點，整個服務實測衝到 2.81e10 位元組（上限 32G）。
# 處理器上一批幾點幾乎不影響快慢（求解本來就一點一點排），所以只拿 0.15 份：大替身直接一點一批，小替身照舊一次全部。
CPU_MEMORY_SHARE: Final = 0.15
# 顯卡每批最多幾點（#1503）。上面的公式只算替身求解，沒算同一次編譯裡的六類評分：非長方形房間的晚期衰減特徵值
# 那一塊跟批量無關、自己就很大。2026-12-02 florian-coder（RTX 3060）e4 切角房替身（階數 2260、9 面片加 2 斜牆、
# 188 頻點、單精度、求值＋梯度）實測每批 1／4／12／24 點峰值 7.04e9／7.04e9／7.86e9／7.98e9、耗時 39.7／39.8／40.5／
# 58.5 秒；常數聲壓的六類評分單獨就 7.24e9、其中晚期衰減特徵值 4.85e9。公式算出 69 點，一開跑就配不到 9.34 GiB。
# 批大不更快、每批增量又小，所以顯卡上一批最多這麼多點；11-29 那份長方體替身公式原本就算出 12，不變。
# #2024（2026-12-20 florian-coder RTX 3060）：晚期衰減最大根、晚期能量穩態解與逐階轉移改逐頻解（反傳重算）後，
# 六類評分那一塊不再跟「頻點數 × 晚期格數²」走。32 面片加 2 斜牆的切角分區房替身（階數 3973、載入期合併成 17 面片
# 加 1 斜牆、188 頻點、單精度、求值＋梯度）：只合併、評分還沒逐頻時，編譯器不設上限估的暫存是 1.14e10、跟批量無關，
# 一開跑就配不到；逐頻後每批 1／11 點估 1.70e9／3.05e9（每多一點約 1.35e8，約 1.1 份階數²單精度複數矩陣），
# 實跑每批 11 點峰值 4.41e9（記憶體池上限 9.37e9）。上面的公式照合併後 18 份算出 11 點、每點仍算 2 份，偏保守、不改；
# 上限 12 也不改（批大不更快，既有搜尋的批量不變）。
GPU_MAX_FREQUENCY_BATCH: Final = 12


def _unescaped(field: str) -> str:
    """mountinfo 欄位裡的八進位跳脫（空白寫成 ``\\040`` 之類）換回原字。"""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field)


def _mount_root(mountinfo: Path, root: Path) -> str | None:
    """cgroup 第二版掛在 ``root`` 的那一筆的掛載根（mountinfo 第四欄，例如容器只掛子樹時是 ``/上一層``）；讀不到或沒有那一筆回 None。

    Linux 的路徑可以是任意位元組，別的掛載點名字不是 UTF-8 時不能整份讀不進來（#1468 第三步 3c 10 Fable 審查低 2）：
    照 ``surrogateescape`` 讀，那幾個位元組變成代用字元、只留在那一行，cgroup2 那一行照常比；``Path`` 在 Linux 也是這樣
    把檔名位元組變成字串，``root`` 本身有這種位元組時兩邊仍是同一個寫法。"""
    try:
        lines = mountinfo.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return None
    for line in lines:
        fields, _, tail = line.partition(" - ")
        parts = fields.split()
        if len(parts) >= 5 and tail.split()[:1] == ["cgroup2"] and _unescaped(parts[4]) == str(root):
            return _unescaped(parts[3])
    return None


def cgroup_memory_limit(*, proc: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """這個行程所在 cgroup（第二版）一路往上最嚴的 ``memory.max``；沒有上限或讀不到回 None。

    網頁開的搜尋服務帶 ``MemoryMax``（gradient_jobs）：機器記憶體再大，超過那一格行程就被殺，所以處理器那邊的上限要取兩者較小。
    ``proc`` 記的路徑是從 cgroup 階層的根算起；容器只掛子樹時，掛載點 ``root`` 對應的是 mountinfo（跟 ``proc`` 同一個資料夾）
    記的掛載根，要先扣掉它再接到 ``root`` 後面（#1468 第三步 3c 10）。讀不到 mountinfo、或掛載根不是行程路徑的開頭，照原路徑接。
    """
    try:
        lines = proc.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    relative = next((line.split(":", 2)[2] for line in lines if line.startswith("0::")), None)
    if relative is None:
        return None
    mounted = (_mount_root(proc.with_name("mountinfo"), root) or "/").rstrip("/")
    if mounted and (relative == mounted or relative.startswith(mounted + "/")):
        relative = relative[len(mounted):]
    limits = []
    folder = root / relative.lstrip("/")
    while True:
        try:
            text = (folder / "memory.max").read_text(encoding="utf-8").strip()
        except OSError:
            text = "max"
        if text.isdigit():
            limits.append(int(text))
        if folder == root or root not in folder.parents:
            break
        folder = folder.parent
    return min(limits) if limits else None


def device_memory_budget() -> int:
    """目前預設裝置給替身求解的位元組：顯卡是 JAX 回報的 ``bytes_limit`` 乘一份；
    處理器是實體記憶體總量與所在服務記憶體上限（:func:`cgroup_memory_limit`）較小那個乘一份。"""
    device = jax.devices()[0]
    if device.platform == "cpu":
        physical = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        service = cgroup_memory_limit()
        return int(CPU_MEMORY_SHARE * (physical if service is None else min(physical, service)))
    stats = device.memory_stats()
    if not stats or "bytes_limit" not in stats:
        raise RuntimeError(f"讀不到 {device.platform} 裝置的記憶體上限，無法決定替身每批算幾個頻點；請手動填每批頻點數")
    return int(GPU_MEMORY_SHARE * int(stats["bytes_limit"]))


def automatic_frequency_batch(*, rank: int, patches: int, frequencies: int, complex_bytes: int,
                              budget_bytes: int, max_batch: int | None = None) -> int | None:
    """放得下一次全部回 None；否則回每批頻點數（至少 1）。純算數，方便考卷直接餵數字。

    ``max_batch`` 給了時每批不超過它（顯卡，:data:`GPU_MAX_FREQUENCY_BATCH`）：公式說放得下一次全部也照它分。
    """
    if min(rank, patches, frequencies, complex_bytes, budget_bytes) <= 0:
        raise ValueError("階數、面片數、頻點數、複數寬度與記憶體都必須是正數")
    if max_batch is not None and max_batch <= 0:
        raise ValueError("每批上限必須是正數")
    matrix = rank * rank * complex_bytes
    budget = budget_bytes - (MATRICES_PER_PATCH * patches + FIXED_MATRICES) * matrix
    batch = max(1, int(budget // (MATRICES_PER_FREQUENCY * matrix)))
    if max_batch is not None:
        batch = min(batch, max_batch)
    return None if batch >= frequencies else batch


def device_frequency_cap() -> int | None:
    """目前預設裝置每批頻點數的上限：顯卡是 :data:`GPU_MAX_FREQUENCY_BATCH`，處理器沒有上限。"""
    return None if jax.devices()[0].platform == "cpu" else GPU_MAX_FREQUENCY_BATCH


def frequency_batch_for(requested: int | None, model: ReducedModel, *, single_precision: bool,
                        patches: int | None = None) -> int | None:
    """使用者填了就照填；沒填照目前裝置的記憶體上限與這一份替身自動算。

    ``patches`` 是裝置上實際常駐的邊界算子份數：顯卡搜尋載入時把同材質固定面片與斜牆合併過（#2024，
    :mod:`aosr.gradient.patch_merge`），要照合併後的份數估，不然會照替身原本的片數高估常駐、把批量壓得過小；
    沒給照替身原本的面片數加斜牆數。合併只會變少，所以要在 1 到原本份數之間；要是整數
    （:func:`~aosr.physics.fem_reduced_jax.is_plain_integer`：布林、小數、字串、時間差拒收，審查第 1、2 輪），手填批量時也先核，
    核過轉成 Python 整數再算。
    """
    if patches is not None:
        if not is_plain_integer(patches):
            raise TypeError(f"合併後的邊界算子份數必須是整數（不收布林、小數或時間差），收到 {patches!r}")
        # 轉成 Python 整數再代公式：np.int32 在 階數²×份數 那一步會溢位（審查第 2 輪）。
        patches = int(patches)
    if requested is not None:
        return requested
    # 非長方形房間的斜牆（固定圖層）跟面片一樣是常駐的 r×r，也一樣每頻多一份複數 r×r，照面片數一起算。
    stored = model.matrices.boundary.shape[0] + len(model.fixed_layers)
    if patches is not None and not 1 <= patches <= stored:
        raise ValueError(f"合併後的邊界算子份數要在 1 到替身原本的 {stored} 份之間，收到 {patches}")
    return automatic_frequency_batch(rank=model.matrices.stiffness.shape[0], patches=stored if patches is None else patches,
                                     frequencies=len(model.frequencies_hz), complex_bytes=8 if single_precision else 16,
                                     budget_bytes=device_memory_budget(), max_batch=device_frequency_cap())


# ---- 直解：照六類評分陣列分批 ----

class SizedArray(Protocol):
    """知道自己佔多少位元組的陣列（numpy 或裝置陣列）。"""

    @property
    def nbytes(self) -> int: ...


# 評分前一律升複數雙精度，一格 16 位元組。
_COMPLEX_DOUBLE_BYTES: Final = 16


def direct_score_batch(score_arrays: Iterable[SizedArray], *, frequencies: int, sources: int, receivers: int, coefficients: int,
                       budget_bytes: int, max_batch: int | None) -> int | None:
    """直解每批幾個頻點：評分陣列是常駐的，每多一頻多一份聲壓與它的偏導、聲壓對每個係數的導數與縮約用的那一份。

    放得下一次全部回 None，至少一批一點。``budget_bytes``、``max_batch`` 由呼叫端拿 :func:`device_memory_budget`、
    :func:`device_frequency_cap`；純算數，不讀裝置。"""
    if min(frequencies, sources, receivers, coefficients, budget_bytes) <= 0 or (max_batch is not None and max_batch <= 0):
        raise ValueError("頻點、喇叭、座位、係數的數目，記憶體與每批上限都必須是正數")
    each = _COMPLEX_DOUBLE_BYTES * sources * receivers * (2 + 2 * coefficients)
    batch = max(1, (budget_bytes - sum(int(array.nbytes) for array in score_arrays)) // each)
    if max_batch is not None:
        batch = min(batch, max_batch)
    return None if batch >= frequencies else batch
