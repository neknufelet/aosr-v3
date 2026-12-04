"""切角房裡左右對稱配對要看裁過之後的真面積（逐塊審主線第五步 Astra 5-04）。

天花後左角切掉一角（``test_zone_result_corner_baseline._planned``），框 a 整塊被切角裁掉（真面積 0）、鏡像位置的框 b 完整。
兩個框位置對得上，修前照框配成一對、開跑綁成一樣；a 根本不在房間殼上，不准綁。對照：沒切角的同一間照舊配成一對。
房間是左右對稱考卷那間自編房（``_zone_symmetry_room``）。
"""
from __future__ import annotations

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, plan_search
from aosr.gui.zone_areas import zone_areas
from aosr.gui.zone_design import DesignSettings
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import searching, symmetry_document
from tests.engine.test_zone_result_corner_baseline import _planned

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
CUTS = {"ceiling": [("a", (4.7, 5.0), (0.0, 0.3)), ("b", (4.7, 5.0), (3.7, 4.0))]}
DESIGN = DesignSettings.model_validate(searching({"ceiling": ["a", "b"]}))


def test_a_zone_the_corner_cut_removed_is_not_tied_to_its_mirror() -> None:
    scheme = _planned("sym-sample", None, base=Scheme.model_validate(symmetry_document(CUTS)))
    areas = zone_areas(scheme)
    assert areas.get(("ceiling", "a"), 0.0) == 0.0 and areas[("ceiling", "b")] > 0.0
    assert plan_search(scheme, DESIGN, GradientRequest(), SETTINGS).ties == ()


def test_without_the_cut_the_same_boxes_still_pair() -> None:
    scheme = Scheme.model_validate(symmetry_document(CUTS))
    assert plan_search(scheme, DESIGN, GradientRequest(), SETTINGS).ties == (("ceiling@a", "ceiling@b"),)
