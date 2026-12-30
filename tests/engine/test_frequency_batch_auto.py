"""替身逐頻求解自動分批：沒填批量時照裝置記憶體上限算，放得下維持一次全部（2026-11-29 顯卡一開跑就爆）。"""
from __future__ import annotations

from pathlib import Path


from aosr.gradient import frequency_batch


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
