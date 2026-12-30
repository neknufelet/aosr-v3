"""直解每批算幾個頻點：照裝置記憶體上限與六類評分陣列的大小自動分批（#2208 B3）。

只用靜態的量決定批量：裝置記憶體**上限**（不是此刻剩多少）、評分陣列位元組、頻點數、喇叭、座位與係數的數目。
同一台機器、同一份方案每次算出同一個數，接續與終點跟開跑走同一條路；放得下一次全部時回 None。
顯卡上另有每批上限（#1503），頻點多於上限就照上限分。分解在外部稀疏求解器裡，一批要放的是評分陣列與這一批的聲壓、偏導。
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol

import jax


# 裝置記憶體上限只拿這個比例給一批頻點，其餘留給材料鏈、編譯器暫存與記憶體碎片（32 點那次總量看似放得下，卻配不到一整塊）。
GPU_MEMORY_SHARE: Final = 0.7
# 處理器那邊上限是整台機器的實體記憶體，網頁與別的行程也在用，只拿小一份；處理器上一批幾點幾乎不影響快慢。
CPU_MEMORY_SHARE: Final = 0.15
# 顯卡每批最多幾點（#1503）：批大不更快、每批增量又小。2026-12-02 florian-coder（RTX 3060）188 頻點、單精度、求值＋梯度
# 實測每批 1／4／12／24 點耗時 39.7／39.8／40.5／58.5 秒（那時還是替身求解；上限沿用不改，既有搜尋的批量不變）。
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
    """目前預設裝置給一批頻點的位元組：顯卡是 JAX 回報的 ``bytes_limit`` 乘一份；
    處理器是實體記憶體總量與所在服務記憶體上限（:func:`cgroup_memory_limit`）較小那個乘一份。"""
    device = jax.devices()[0]
    if device.platform == "cpu":
        physical = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        service = cgroup_memory_limit()
        return int(CPU_MEMORY_SHARE * (physical if service is None else min(physical, service)))
    stats = device.memory_stats()
    if not stats or "bytes_limit" not in stats:
        raise RuntimeError(f"讀不到 {device.platform} 裝置的記憶體上限，無法決定每批算幾個頻點；請手動填每批頻點數")
    return int(GPU_MEMORY_SHARE * int(stats["bytes_limit"]))


def device_frequency_cap() -> int | None:
    """目前預設裝置每批頻點數的上限：顯卡是 :data:`GPU_MAX_FREQUENCY_BATCH`，處理器沒有上限。"""
    return None if jax.devices()[0].platform == "cpu" else GPU_MAX_FREQUENCY_BATCH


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
