"""逐塊審主線第二步「材料庫與設計器」高 3（Astra）：設計器存的構造有自己的貼法（牆與天花／地板／整片天花／門窗），
03 指定材料時不准貼到它不適用的那一面——修前只看材料種類，牆貼的棉也能貼到地板，算的時候當成貼在地板上的一層。
內建材料的位置是照名字猜的（只管清單列在哪裡），不在這一關擋。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_modes import Origin, ZoneMaterialError, zone_material
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall
from aosr.materials.library import ConstructionEntry, dump_user_library
from tests.engine._surface_zone_cases import zone_document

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


def test_a_batch_reapplying_an_old_off_face_construction_to_its_own_zone_goes_through(tmp_path: Path) -> None:
    """Fable 留下的第一包 L2：舊方案的地板已經貼了一筆「牆」用的設計器構造（擋法加上之前存的）。同一筆再一批套到幾區
    （例如照「其他牆面」重套），修前地板那一塊也被當成新選的擋下，整批一區都不改。那一區本來就是這一筆、沒換，不擋；
    沒選過的地板照樣擋。走真的整批路由（``/api/zone-material/batch``）。"""
    entry = _entry("wall")
    user_library_path(tmp_path).write_text(dump_user_library((entry,)), encoding="utf-8")
    document = zone_document()
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    floor = zones["floor"][0]
    under = ConstantImpedance.model_validate(floor["material"])
    floor["material"] = MountedOnWall(layers=entry.layers, wall=under).model_dump(mode="json")
    kept = {"wall": "floor", "zone": "whole_wall", "choice": "fixed", "material_id": entry.id, "picked_entry": entry.id}
    fresh = {"wall": "x0", "zone": "whole_wall", "choice": "fixed", "material_id": entry.id, "picked_entry": None}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost") as client:
        again = client.post("/api/zone-material/batch", json={"scheme": document, "changes": [kept, fresh]})
        # 對照組：地板還是原本的阻抗、沒貼過這一筆，一樣送 picked_entry null（網頁對貼在原牆上的構造本來就送 null）。
        newly = client.post("/api/zone-material/batch",
                            json={"scheme": zone_document(), "changes": [{**kept, "picked_entry": None}, fresh]})
    assert again.status_code == 200, again.text
    assert len(again.json()["changes"]) == 2
    assert newly.status_code == 400 and "地板" in newly.json()["error"]
