"""#1813：空使用者材料庫（資料目錄沒有 materials.json）建漸進搜尋計畫不准讀頻點。

考卷原樣從 test_gui_gradient_jobs.py 搬過來（該檔已到 1000 行上限）；小工具與常數沿用該檔的共用寫法直接 import。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.gradient.boundary import scheme_patch_keys, surface_ids
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._gradient_gui_cases import SEARCH, _design, _jobs, _scheme


def test_empty_user_library_never_reads_the_frequency_axis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1813：資料目錄沒有 materials.json（空使用者材料庫）時，建漸進搜尋計畫不准讀頻點；其餘計畫建立照走產品程式。

    考卷把頻點讀取函式換成「一讀就報錯」的觀察守衛；輸入是合法的兩區方案與搜尋設計。"""
    from aosr.gui import gradient_jobs
    from aosr.gui.material_editor import user_library_path

    data_dir = _direct_data(tmp_path)
    assert not user_library_path(data_dir).exists(), "夾具必須是沒有使用者材料庫的資料目錄"

    def guard(*args: object, **kwargs: object) -> tuple[object, ...]:
        raise AssertionError("empty material library read frequency axis")

    monkeypatch.setattr(gradient_jobs, "low_frequency_axis_frequencies", guard)
    warnings: list[str] = []
    plan, _materials, entries = _jobs(data_dir, FakeLauncher()).plan(
        _scheme(), _design(SEARCH), GradientRequest(), material_warnings=warnings)
    assert entries == () and warnings == []
    assert plan.surfaces == surface_ids(scheme_patch_keys(_scheme()))
