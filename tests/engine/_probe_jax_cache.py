"""冷子行程 JAX 編譯快取目錄：同一次 pytest 共用、不跨跑、不碰家目錄（#2036）。

照 pytest-xdist 的共同暫存根慣例（同 ``tests/engine/_scheme_cache.py``）：
- ``worker_id == "master"``：落在 ``tmp_path_factory.getbasetemp() / "probe-jax-cache"``。
- xdist 平行工人：落在 ``tmp_path_factory.getbasetemp().parent / "probe-jax-cache"``。

每一次 pytest 都開新的暫存根（帶 ``--basetemp`` 時也會先清空），所以不會跨跑殘留，
也不會寫進真實家目錄快取或 repo 追蹤目錄內；不動 ``tests/engine/conftest.py``
的 ``isolated_jax_cache``，確保介面考卷（``test_gui_repairs.py``）對預設快取目錄的斷言原樣成立。

慢速考卷（``slow_*.py``）的子行程環境是好幾支考卷共用的小工具組的，手上只有工作資料夾，拿不到上面那兩格
（#2151）：慢考卷在檔頭匯入 :func:`slow_jax_cache` 就整支打開，共用小工具問 :func:`opened_jax_cache_dir`；
沒匯入的（快考卷、顯卡考卷）問到 ``None``，照舊不開快取。
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

CACHE_DIR_NAME = "probe-jax-cache"
_opened: Path | None = None


def probe_jax_cache_dir(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Path:
    """回傳並建立這一次 pytest 的冷子行程共用 JAX 編譯快取目錄。"""
    base = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    cache_dir = base / CACHE_DIR_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def opened_jax_cache_dir() -> Path | None:
    """現在這支考卷檔打開的共用快取目錄；沒打開回 ``None``。執行緒池裡問也一樣（不是逐執行緒的變數）。"""
    return _opened


@pytest.fixture(autouse=True, scope="module")
def slow_jax_cache(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Iterator[Path]:
    """匯入它的那支考卷檔整支打開同輪共用快取，跑完就關；自動夾具比同一支檔裡開子行程的夾具早。"""
    cache_dir = probe_jax_cache_dir(tmp_path_factory, worker_id)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[__name__], "_opened", cache_dir)
        yield cache_dir
