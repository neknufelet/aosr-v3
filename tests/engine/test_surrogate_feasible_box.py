"""替身抽樣只抽「厚度、空腔、總深度上限」都放得下的配置（Astra 補審第十一批 #1113 r1-7）。

修前厚度盒界直接取家族最厚規格：合法材料的總深度上限落在最薄與最厚之間時，角點、中點、隨機點會抽到放不下的厚度，
整份替身建不成（網頁建模會載入材料庫每一筆可最佳化材料，一筆就擋住整份）。材料是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import pytest

from aosr.config.construction_environment import construction_environment
from aosr.config.material_gradient import MOUNT_ON_WALL, MaterialGradientSettings
from aosr.geometry.shoebox import Wall
from aosr.gradient import run
from aosr.gradient.material_gradient import depth_limits, design_bounds, project_to_limits
from aosr.gradient.surrogate_coverage import coverage_for
from aosr.gradient.surrogate_training import TrainingSets
from aosr.materials import library
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import with_user_materials
from tests.engine.test_material_gradient_library import _optimizable
from tests.engine.test_surrogate_training import SAMPLING, SEARCH, _user_sets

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
def test_training_and_coverage_reach_as_thick_as_the_search(cavity: bool) -> None:
    """抓替身訓練範圍跟搜尋走得到的範圍對不上（逐塊審主線第三步高 3b-01）：兩邊的上端都要等於搜尋走得到的最厚，
    下端照舊是最薄那一格。#2162（Florian 2026-12-25）起搜尋停在放得下的最厚規格：上限 8 cm 落在 7.5 與 10 cm 之間，
    連續下降停在 7.5 cm（以前走到買不到的 8 cm）；有空腔那組上限 9 cm、空腔下界 1.5 cm，停在 7 cm（以前 7.5 cm）。"""
    sets, materials = _user_sets(_capped(cavity=cavity))
    design = run.designs_for([sets.settings.family_by_id(PANEL).template_preset] * len(sets.keys), sets.settings,
                             kept=sets.originals, mount=MOUNT_ON_WALL, table=sets.presets)[0]
    lower, upper = design_bounds((design,))
    farthest = upper.copy()
    if cavity:
        farthest[1] = lower[1]
    reach = float(project_to_limits(farthest, lower, upper, depth_limits((design,)))[0])
    assert reach == (0.07 if cavity else 0.075)
    assert sets.boxes[PANEL].thickness == (0.05, reach)
    coverage = coverage_for(materials)
    assert coverage is not None
    [row] = [family for family in coverage.families if family.id == PANEL]
    assert row.thickness_m == (0.05, reach)


def test_built_in_24k_family_capped_at_15_cm_trains_and_covers_as_thick_as_the_search() -> None:
    """3a 替-05 銷帳（Astra 原數字）：內建 24K 家族的總深度上限改 0.15 m，搜尋、訓練盒界與涵蓋說明三邊的上端要一樣，
    下端照舊是最薄那一格。#2162 起 0.15 m 本身是合法規格（100＋50 兩層），三邊都到 0.15 m。"""
    raw = SEARCH.model_dump(mode="json")
    next(family for family in raw["family"] if family["id"] == "glass_wool_24k")["max_total_depth_m"] = 0.15
    settings = MaterialGradientSettings.model_validate(raw)
    kept: dict[Wall | tuple[Wall, str], SurfaceMaterial | MountedOnWall] = dict.fromkeys(
        Wall.all(), ConstantImpedance(impedance_pa_s_m=4000.0))
    template = settings.family_by_id("glass_wool_24k").template_preset
    design = run.designs_for((template,) + (None,) * 5, settings, kept=kept)[0]
    lower, upper = design_bounds((design,))
    reach = float(project_to_limits(upper, lower, upper, depth_limits((design,)))[0])
    assert reach == pytest.approx(0.15)
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    sets = TrainingSets(kept, settings, SAMPLING, air=air, ranges=ranges, frequencies_hz=(125.0,))
    assert sets.boxes["glass_wool_24k"].thickness == pytest.approx((0.05, reach))
    coverage = coverage_for(with_user_materials(settings, run.presets_table(), ()))
    assert coverage is not None
    [row] = [family for family in coverage.families if family.id == "glass_wool_24k"]
    assert row.thickness_m == pytest.approx((0.05, reach))
