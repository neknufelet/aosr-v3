"""吃好幾 GB 記憶體的探針一次只准跑一支：同一次 pytest 的平行工人之間排隊。

雲端一台 4 核、16 GB，pytest 開 4 個平行工人（pytest-xdist）。下面這幾支探針（冷行程雙精度實量）單獨跑，
每支最高各吃 2.3～7.6 GB（2026-12-05 在同規格的 4 核 15 GB 機器一支一支量；``_endpoint_six_numeric_probe`` 取自雲端每分鐘那一行，5.4 GB；``_six_category_endpoint_probe`` 7.3 GB）。兩支落到同一台、同時跑，整台記憶體見底，
平台直接把那台機器關掉，整片連 log 都沒有（#1680 那一跑 shard-e：兩支探針 5.0 GB＋3.1 GB 還在長，
可用記憶體一分鐘從 5.7 GB 掉到 2.5 GB，接著「runner has received a shutdown signal」；同一跑 shard-i 無聲被砍）。

用法：開這幾支探針的那一行包在 ``with heavy_probe_slot():`` 裡，探針的名字直接寫在裡面那一行、只包開子行程那一行——
拿著這把鎖時不准再去等別的鎖（共用結果那把 ``_scheme_cache.shared_json`` 的鎖在外層），不然會互等；同一支行程裡巢狀再拿
會直接報錯（不然自己等自己）。``test_heavy_probes_take_turns.py`` 掃全部考卷：登記的探針名字（模組名或檔名）出現在
排隊區塊外面就紅。
"""
from __future__ import annotations

import fcntl
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# 單跑最高超過 2 GB 的探針（模組點記法）。其餘探針沒有一支一支量完：雲端每分鐘那一行（三跑、27 片）看到的都在 2 GB 以下，
# 抽量的幾支也是；量到新的大探針就加進來。
HEAVY_PROBES = frozenset({
    "tests.engine._endpoint_six_numeric_probe",
    "tests.engine._fixed_scattering_probe",
    "tests.engine._fixed_scattering_replacement_probe",
    "tests.engine._gpu_memory_2024_probe",  # #2024：2026-12-20 本機單跑最高 4.3 GB
    "tests.engine._six_category_chain_probe",
    "tests.engine._six_category_endpoint_probe",
    "tests.engine._six_category_external_probe",
    "tests.engine._six_category_gpu_probe",
    "tests.engine._six_category_gpu_review_probe",
    "tests.engine._six_category_jax_probe",
    "tests.engine._six_category_measured_probe",
    "tests.engine._six_category_plan_probe",
})

# pytest-xdist 給同一次 pytest 每個工人的同一個識別碼；沒有就是沒開平行，不必排隊。
RUN_ID_VAR = "PYTEST_XDIST_TESTRUNUID"

# 這支行程是否正拿著位子。考卷只在主緒開探針；哪天要從別的緒開，這裡要改成每緒各記。
_held = False


def slot_path(run_id: str) -> Path:
    """同一次 pytest 的工人共用的那把鎖檔（放系統暫存目錄，不碰 repo）。"""
    return Path(tempfile.gettempdir()) / f"aosr-heavy-probe-{run_id}.lock"


@contextmanager
def heavy_probe_slot() -> Iterator[None]:
    """拿到這一次 pytest 唯一的那個位子才往下走；離開時放掉（行程死掉時作業系統也會放）。"""
    global _held
    if _held:
        raise RuntimeError("heavy_probe_slot 不准巢狀：同一支行程已經拿著位子，再等就是自己等自己")
    run_id = os.environ.get(RUN_ID_VAR)
    _held = True
    try:
        if not run_id:
            yield
            return
        with slot_path(run_id).open("w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield
    finally:
        _held = False
