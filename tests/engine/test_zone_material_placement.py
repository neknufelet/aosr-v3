"""逐塊審主線第二步「材料庫與設計器」高 3（Astra）：設計器存的構造有自己的貼法（牆與天花／地板／整片天花／門窗），
03 指定材料時不准貼到它不適用的那一面——修前只看材料種類，牆貼的棉也能貼到地板，算的時候當成貼在地板上的一層。
內建材料的位置是照名字猜的（只管清單列在哪裡），不在這一關擋。"""
from __future__ import annotations

import pytest

from aosr.gui.zone_modes import Origin, ZoneMaterialError, zone_material
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall
from aosr.materials.library import ConstructionEntry

BASE = ConstantImpedance(impedance_pa_s_m=500.0)


def _entry(placement: str) -> ConstructionEntry:
    return ConstructionEntry.model_validate({
        "id": "pad", "label": "牆貼", "kind": "construction", "provenance": "model", "source": "S",
        "placement": placement, "backing": "zone_wall", "product": False,
        "layers": [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.05,
                    "flow_resistivity_pa_s_m2": 16000.0}]})


def test_a_wall_construction_is_refused_on_the_floor() -> None:
    with pytest.raises(ZoneMaterialError, match="地板"):
        zone_material(BASE, Origin(BASE, "current"), _entry("wall"), "floor")


@pytest.mark.parametrize(("placement", "face"), [("wall", "x0"), ("wall", "ceiling"), ("floor", "floor")])
def test_a_construction_still_goes_on_the_faces_it_was_made_for(placement: str, face: str) -> None:
    assert isinstance(zone_material(BASE, Origin(BASE, "current"), _entry(placement), face).material, MountedOnWall)


def test_a_floor_construction_is_refused_on_a_wall() -> None:
    with pytest.raises(ZoneMaterialError, match="地板用的"):
        zone_material(BASE, Origin(BASE, "current"), _entry("floor"), "x0")


def test_a_whole_ceiling_construction_names_its_kind_once() -> None:
    with pytest.raises(ZoneMaterialError) as refused:
        zone_material(BASE, Origin(BASE, "current"), _entry("ceiling_build"), "x0")
    assert "整片天花構造，" in str(refused.value) and "構造構造" not in str(refused.value)
