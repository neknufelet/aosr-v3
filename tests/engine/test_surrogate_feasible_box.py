"""替身抽樣只抽「厚度、空腔、總深度上限」都放得下的配置（Astra 補審第十一批 #1113 r1-7）。

修前厚度盒界直接取家族最厚規格：合法材料的總深度上限落在最薄與最厚之間時，角點、中點、隨機點會抽到放不下的厚度，
整份替身建不成（網頁建模會載入材料庫每一筆可最佳化材料，一筆就擋住整份）。材料是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import pytest

from aosr.gradient.surrogate_coverage import coverage_for
from aosr.materials import library
from tests.engine.test_material_gradient_library import _optimizable
from tests.engine.test_surrogate_training import _user_sets

PANEL = "panel_capped"


def _capped(*, cavity: bool) -> library.LibraryEntry:
    """r1：棉 0.05～0.10、沒有空腔、上限 0.08；r2：棉 0.05～0.11、空腔 0.015～0.04、初始總深 0.07、上限 0.09。"""
    if not cavity:
        return _optimizable(id=PANEL, label="上限卡在中間的板（自填）", cavity=None, max_total_depth_m=0.08,
                            porous_thickness={"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1],
                                              "initial_m": 0.05})
    return _optimizable(id=PANEL, label="上限卡在中間的板（自填）", max_total_depth_m=0.09,
                        porous_thickness={"adjustable": True, "range_m": [0.05, 0.11], "choices_m": [0.05, 0.07, 0.09, 0.11],
                                          "initial_m": 0.05},
                        cavity={"adjustable": True, "range_m": [0.015, 0.04], "initial_m": 0.02})


@pytest.mark.parametrize("cavity", (False, True))
def test_a_cap_between_the_thinnest_and_thickest_still_builds(cavity: bool) -> None:
    """抓角點、中點或隨機點抽到放不下的厚度：整份訓練材料要建得出來，每一片都放得進總深度上限。"""
    sets, _ = _user_sets(_capped(cavity=cavity))
    cap = 0.09 if cavity else 0.08
    for item in sets.training_sets() + sets.holdout_sets():
        for face in item.faces:
            if face.kind == "mounted" and face.family == PANEL:
                assert face.thickness_m is not None
                assert face.thickness_m + (face.cavity_m or 0.0) <= cap
        sets.materials(item)


@pytest.mark.parametrize("cavity", (False, True))
def test_coverage_records_the_thickness_that_fits(cavity: bool) -> None:
    """抓涵蓋說明照設定記最厚規格：記的要是實際抽得到的（放得進上限的最厚那一格）。"""
    _, materials = _user_sets(_capped(cavity=cavity))
    coverage = coverage_for(materials)
    assert coverage is not None
    [row] = [family for family in coverage.families if family.id == PANEL]
    assert row.thickness_m == ((0.05, 0.075) if not cavity else (0.05, 0.07))
