"""冷子行程 JAX 編譯快取目錄：同一次 pytest 共用、不跨跑、不碰家目錄（#2036）。

照 pytest-xdist 的共同暫存根慣例（同 ``tests/engine/_scheme_cache.py``）：
- ``worker_id == "master"``：落在 ``tmp_path_factory.getbasetemp() / "probe-jax-cache"``。
- xdist 平行工人：落在 ``tmp_path_factory.getbasetemp().parent / "probe-jax-cache"``。

每一次 pytest 都開新的暫存根（帶 ``--basetemp`` 時也會先清空），所以不會跨跑殘留，
也不會寫進真實家目錄快取或 repo 追蹤目錄內；不動 ``tests/engine/conftest.py``
的 ``isolated_jax_cache``，確保介面考卷（``test_gui_repairs.py``）對預設快取目錄的斷言原樣成立。
"""
from __future__ import annotations

from pathlib import Path

import pytest

CACHE_DIR_NAME = "probe-jax-cache"


def probe_jax_cache_dir(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Path:
    """回傳並建立這一次 pytest 的冷子行程共用 JAX 編譯快取目錄。"""
    base = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    cache_dir = base / CACHE_DIR_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir
