"""舊替身流程的兩組對照題，從產品考卷搬過來（#2208）：題目與斷言原文不動，跑在舊程式樹上。

一組是沒寫可調範圍時跟改動前主線逐位元組相同（原在 ``test_zone_range``，分區頁與計畫那幾份仍在那裡考產品現在的）；
一組是舊終點 ``--workers`` 的命令列（原在 ``test_parallel_full_solves``，直解的終點沒有這一格）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.engine._zone_range_control import control_hashes
from tests.engine.test_parallel_full_solves import _probe
from tests.engine.test_zone_range import MAIN


def test_zone_range_absent_keeps_plan_designs_ledger_and_preview_byte_for_byte(tmp_path: Path) -> None:
    """抓沒寫範圍時計畫、開跑參數、起跑設計、帳本標頭、資料夾名、project.json 或網頁預覽多了東西。"""
    assert control_hashes(tmp_path) == MAIN


@pytest.mark.parametrize("case", ["cli", "cli_forwarding"])
def test_worker_contracts(case: str, tmp_path: Path) -> None:
    _probe(case, tmp_path)
