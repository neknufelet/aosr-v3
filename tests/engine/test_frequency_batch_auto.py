"""替身逐頻求解自動分批：沒填批量時照裝置記憶體上限算，放得下維持一次全部（2026-11-29 顯卡一開跑就爆）。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import numpy as np
import pytest

from aosr.gradient import frequency_batch
from aosr.gradient.frequency_batch import automatic_frequency_batch, frequency_batch_for
from aosr.physics.fem_reduced import ReducedModel

GIB = 1 << 30
# 2026-11-29 florian-coder 實測：RTX 3060 的 JAX 預設記憶體池上限、當天那份替身（階數 3674、25 面片、188 頻點）。
RTX_3060_LIMIT = 9_367_830_528


def _batch(rank: int, *, memory: int, single: bool = True, patches: int = 25, frequencies: int = 188) -> int | None:
    return automatic_frequency_batch(rank=rank, patches=patches, frequencies=frequencies,
                                     complex_bytes=8 if single else 16, budget_bytes=int(frequency_batch.GPU_MEMORY_SHARE * memory))


def test_the_surrogate_that_blew_the_card_is_split() -> None:
    """當天那份：一次全部要 188×3674²×8 位元組（18.91 GiB）的系統矩陣，必須分批，而且每批放得進記憶體池。"""
    batch = _batch(3674, memory=RTX_3060_LIMIT)
    assert batch is not None and 1 <= batch < 188
    matrix = 3674 * 3674 * 8
    assert batch * matrix * frequency_batch.MATRICES_PER_FREQUENCY <= RTX_3060_LIMIT
    # 實測每批 8 點峰值 3.79e9、16 點 5.02e9、32 點配不到；自動選的要落在量過、跑得動的那一段。
    assert 8 <= batch <= 16


def test_small_surrogate_keeps_one_batch() -> None:
    """放得下就回 None：跟沒有自動分批之前走同一條（vmap 一次全部），既有小替身的數字不動。"""
    assert _batch(48, memory=RTX_3060_LIMIT) is None
    assert _batch(300, memory=64 * GIB, single=False) is None


def test_less_memory_or_wider_numbers_never_bigger_batches() -> None:
    sizes = [_batch(3674, memory=memory) or 188 for memory in (8 * GIB, 12 * GIB, 24 * GIB, 48 * GIB)]
    assert sizes == sorted(sizes)
    assert (_batch(2649, memory=46 * GIB, single=False) or 188) <= (_batch(2649, memory=46 * GIB) or 188)


def test_never_below_one() -> None:
    """記憶體再小也至少一頻一批（真放不下由裝置報錯、頁面說記憶體不夠），不回 0 讓求解入口拒收。"""
    assert _batch(20_000, memory=GIB) == 1


@pytest.mark.parametrize("field", ("rank", "patches", "frequencies", "complex_bytes", "budget_bytes"))
def test_rejects_non_positive_inputs(field: str) -> None:
    arguments = dict(rank=10, patches=2, frequencies=5, complex_bytes=8, budget_bytes=GIB)
    arguments[field] = 0
    with pytest.raises(ValueError, match="正數"):
        automatic_frequency_batch(**arguments)


def _model(rank: int, patches: int, frequencies: int) -> ReducedModel:
    matrices = SimpleNamespace(stiffness=np.zeros((rank, rank)), boundary=np.zeros((patches, 1, 1)))
    return cast(ReducedModel, SimpleNamespace(matrices=matrices, frequencies_hz=np.zeros(frequencies), fixed_layers=()))


def test_requested_batch_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_device() -> int:
        raise AssertionError("使用者填了批量就不該去量裝置")
    monkeypatch.setattr(frequency_batch, "device_memory_budget", no_device)
    assert frequency_batch_for(7, _model(3674, 25, 188), single_precision=True) == 7


def test_unset_batch_uses_device_limit_and_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frequency_batch, "device_memory_budget", lambda: int(frequency_batch.GPU_MEMORY_SHARE * RTX_3060_LIMIT))
    model = _model(3674, 25, 188)
    assert frequency_batch_for(None, model, single_precision=True) == _batch(3674, memory=RTX_3060_LIMIT)
    assert frequency_batch_for(None, model, single_precision=False) == _batch(3674, memory=RTX_3060_LIMIT, single=False)


def test_cpu_budget_is_a_share_of_physical_memory() -> None:
    """處理器那邊讀實體記憶體總量乘一份（靜態，接續與開跑同一個數）。"""
    budget = frequency_batch.device_memory_budget()
    assert 0 < budget < int(frequency_batch.CPU_MEMORY_SHARE * 2**50)


# 假 cgroup 樹的兩層名字（上一層、搜尋服務那一層），組成相對路徑才用；不寫成像檔名的字面路徑。
PARENT, SERVICE = "parentgroup", "gradientjob"
NESTED = "/".join((PARENT, SERVICE))


def _cgroup(tmp_path: Path, limits: dict[str, str]) -> tuple[Path, Path]:
    root = tmp_path / "cgroup"
    for relative, text in limits.items():
        (root / relative).mkdir(parents=True, exist_ok=True)
        (root / relative / "memory.max").write_text(text + "\n", encoding="utf-8")
    proc = tmp_path / "proc-cgroup"
    proc.write_text(f"0::/{NESTED}\n", encoding="utf-8")
    return proc, root


def test_service_memory_limit_is_the_strictest_ancestor(tmp_path: Path) -> None:
    """網頁開的搜尋服務帶 MemoryMax：機器記憶體再大，處理器那邊也不能照整台機器算（審查第 1 點）。"""
    proc, root = _cgroup(tmp_path, {PARENT: "68719476736", NESTED: "34359738368"})
    assert frequency_batch.cgroup_memory_limit(proc=proc, root=root) == 34359738368
    proc, root = _cgroup(tmp_path / "unlimited", {PARENT: "max", NESTED: "max"})
    assert frequency_batch.cgroup_memory_limit(proc=proc, root=root) is None
    assert frequency_batch.cgroup_memory_limit(proc=tmp_path / "missing", root=root) is None


def test_service_limit_is_found_when_only_a_cgroup_subtree_is_mounted(tmp_path: Path) -> None:
    """抓 #1468 第三步 3c 10：容器只掛 cgroup 子樹（cgroup2 的掛載根是 /上一層），行程記的路徑 /上一層/服務 在掛載點底下
    其實是 服務；直接把行程路徑接在掛載點後面會多一層、讀不到服務的上限，自動分批就照整台機器算。掛載根從 mountinfo 讀
    （跟 cgroup 那個檔同一個資料夾，正式是 /proc/self/）；這裡全是假檔，不讀這台機器的。"""
    root = tmp_path / "cgroup"
    (root / SERVICE).mkdir(parents=True)
    (root / SERVICE / "memory.max").write_text("34359738368\n", encoding="utf-8")
    proc = tmp_path / "proc" / "cgroup"
    proc.parent.mkdir()
    proc.write_text(f"0::/{NESTED}\n", encoding="utf-8")
    (proc.parent / "mountinfo").write_text(
        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        f"30 22 0:26 /{PARENT} {root} rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw\n", encoding="utf-8")
    assert frequency_batch.cgroup_memory_limit(proc=proc, root=root) == 34359738368


def test_mountinfo_with_bytes_that_are_not_utf8_still_finds_the_service_limit(tmp_path: Path) -> None:
    """抓 #1468 第三步 3c 10 的修補只認 UTF-8（Fable 審查低 2）：Linux 的路徑可以是任意位元組，別的掛載點名字裡有不是 UTF-8 的
    位元組時，修前整份 mountinfo 讀不進來、丟 UnicodeDecodeError 一路冒到自動分批。那一行跟 cgroup 無關：cgroup2 那一行照樣要讀到、
    扣掉掛載根找到服務的上限，不是退回「讀不到 mountinfo」（那樣容器只掛子樹時又讀不到上限）。全是假檔，不讀這台機器的。"""
    root = tmp_path / "cgroup"
    (root / SERVICE).mkdir(parents=True)
    (root / SERVICE / "memory.max").write_text("34359738368\n", encoding="utf-8")
    proc = tmp_path / "proc" / "cgroup"
    proc.parent.mkdir()
    proc.write_text(f"0::/{NESTED}\n", encoding="utf-8")
    (proc.parent / "mountinfo").write_bytes(
        b"22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        b"25 22 8:2 / /mnt/\xff\xfe rw,relatime shared:2 - ext4 /dev/sda2 rw\n"
        + f"30 22 0:26 /{PARENT} {root} rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw\n".encode())
    assert frequency_batch.cgroup_memory_limit(proc=proc, root=root) == 34359738368


def test_a_huge_host_inside_a_32g_service_still_splits() -> None:
    """1 TiB 的機器裡、32 GiB 上限的服務：雙精度那份替身不能一次全部（光系統矩陣就 37.8 GiB）。"""
    budget = int(frequency_batch.CPU_MEMORY_SHARE * min(1 << 40, 32 * GIB))
    assert automatic_frequency_batch(rank=3674, patches=25, frequencies=188, complex_bytes=16, budget_bytes=budget) == 1


class _FakeCard:
    """顯卡的替身：只回答平台名與 JAX 記憶體池上限（雲端沒有顯卡）。"""

    platform = "gpu"

    def memory_stats(self) -> dict[str, int]:
        return {"bytes_limit": RTX_3060_LIMIT}


class _FakeProcessor:
    """處理器的替身：有顯卡的機器上跑考卷，預設裝置也不會讓這一題換答案。"""

    platform = "cpu"


def test_cut_corner_surrogate_on_the_card_gets_a_batch_that_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1503：e4 切角房替身（階數 2260、9 面片加 2 斜牆、188 頻點）在 RTX 3060 上沒填批量。
    公式只算替身求解、沒算六類評分（晚期衰減特徵值單獨就 4.85e9），算出 69 點，一開跑就配不到 9.34 GiB。
    2026-12-02 實測每批 1／4／12／24 點都跑得動（峰值 7.04e9～7.98e9），24 點比 12 點慢 18 秒；自動選的要落在 12 點以內。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    model = cast(ReducedModel, SimpleNamespace(matrices=SimpleNamespace(stiffness=np.zeros((2260, 2260)),
                                                                        boundary=np.zeros((9, 1, 1))),
                                               frequencies_hz=np.zeros(188), fixed_layers=("back_left", "back_right")))
    assert frequency_batch_for(None, model, single_precision=True) == frequency_batch.GPU_MAX_FREQUENCY_BATCH == 12
    # 11-29 那份長方體替身原本就算出 12，上限不改它。
    assert frequency_batch_for(None, _model(3674, 25, 188), single_precision=True) == _batch(3674, memory=RTX_3060_LIMIT) == 12
    # 小替身在顯卡上也不一次全部：評分那一塊不跟批量走，公式說放得下並不保證放得下。
    assert frequency_batch_for(None, _model(48, 7, 188), single_precision=True) == frequency_batch.GPU_MAX_FREQUENCY_BATCH
    # 頻點本來就不多時照舊一次全部。
    assert frequency_batch_for(None, _model(48, 7, 12), single_precision=True) is None


def test_processor_batches_are_not_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """處理器那邊照舊：上限只給顯卡（處理器一批幾點不影響快慢、預算另算）。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeProcessor()])
    monkeypatch.setattr(frequency_batch, "device_memory_budget", lambda: 64 * GIB)
    assert frequency_batch.device_frequency_cap() is None
    assert frequency_batch_for(None, _model(48, 7, 188), single_precision=False) is None
