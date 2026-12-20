"""空房預設的原牆不是「看不出原牆」（#2025 第 3 項）。

01 開新房間六面是「一般硬牆面」（型錄表面，材料庫裡一筆直接取代牆面的實測表）；03 把這一區改回不貼、交給最佳化、
貼一層上去時，修前伺服器把它跟「03 從材料庫選上去取代牆面的那一筆」混為一談，回「看不出原牆」，畫面每次套用都跳那一句。
型錄表面只會從 01 當初始材質進來；03 選上去的那一筆設計設定記著選料代號（``replaced_entry``，#1109），在判原牆之前就回「看不出」，
這兩題對照照舊。使用者自己的實測表（真的量過、不是型錄表面）沒有紀錄時也照舊看不出。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.input_setup import NEW_ROOM_SURFACE
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.materials.library import catalog_entries, fixed_surface
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import NEW, room109_document

Doc = dict[str, object]
CATALOG = [entry.id for entry in catalog_entries()]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _surface(entry_id: str) -> Doc:
    entry, = [item for item in catalog_entries() if item.id == entry_id]
    surface = fixed_surface(entry)
    assert surface is not None
    return cast(Doc, surface.model_dump(mode="json"))


def _room(entry_id: str) -> Doc:
    """前牆畫一個框、其餘補滿，三區都是 01 給的那一筆型錄表面（開新房間那樣）。"""
    document = room109_document()
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])[NEW])
    for wall in zones:
        zones[wall] = [{"area": "whole_wall", "material": _surface(entry_id)}]
    zones["x0"] = cast(list[Doc], cut_wall(document, "x0", [CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])["zones"])
    return document


def _batch(client: TestClient, document: Doc, *changes: Doc) -> list[Doc]:
    response = client.post("/api/zone-material/batch", json={"scheme": document, "changes": list(changes)})
    assert response.status_code == 200, response.json()
    return cast(list[Doc], response.json()["changes"])


@pytest.mark.parametrize("entry_id", CATALOG)
def test_a_catalog_surface_from_the_first_step_is_the_original_wall(client: TestClient, entry_id: str) -> None:
    """不貼、交給最佳化（同一條「放回原牆」）：材料照舊、說「放回原牆」，不說看不出（修前每一筆型錄表面都回 unknown）。"""
    document = _room(entry_id)
    changes = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "original"},
                     {"wall": "x0", "zone": "auto1", "choice": "original"})
    for change in changes:
        assert (change["origin"], change["note"], change["material"]) == ("current", "這一區放回原牆", _surface(entry_id)), change


def test_pasting_on_the_new_room_wall_does_not_warn(client: TestClient) -> None:
    """一般硬牆面上貼一層（背後接原牆）：只講貼上去了，不接「看不出原牆，就把它當原牆」那半句。"""
    facing = construction("zone_wall")
    assert client.put(f"/api/materials/{facing['id']}", json=facing).status_code == 200
    change, = _batch(client, _room(NEW_ROOM_SURFACE), {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": facing["id"]})
    assert change["origin"] == "current" and "看不出" not in str(change["note"]), change
    assert change["material"] == {"kind": "mounted_on_wall", "layers": facing["layers"], "wall": _surface(NEW_ROOM_SURFACE)}


def test_a_catalog_surface_picked_on_the_zone_page_still_hides_the_wall(client: TestClient) -> None:
    """對照（照舊）：03 從材料庫選上去取代牆面的那一筆（設計設定記著代號）不是原牆，改回不貼照講看不出、材料不動。"""
    document = _room(NEW_ROOM_SURFACE)
    concrete = _surface("concrete_smooth")
    next(zone for zone in cast(dict[str, list[Doc]], cast(Doc, document["scene"])[NEW])["x0"] if zone.get("id") == "z1")["material"] = concrete
    change, = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "original", "replaced_entry": "concrete_smooth"})
    assert change["origin"] == "unknown" and "看不出" in str(change["note"]) and change["material"] == concrete, change


def test_a_measured_table_of_your_own_still_hides_the_wall(client: TestClient, tmp_path: Path) -> None:
    """對照（照舊）：使用者自己的實測表（底構造是真的 50 mm 棉，不是型錄表面）沒有選料紀錄時照講看不出。"""
    table = {"kind": "measured_impedance", "source_and_conditions": "阻抗管內徑 40 mm、垂直入射、樣品 50 mm（考卷自編）",
             "points": [{"frequency_hz": f, "real_pa_s_m": r} for f, r in ((100.0, 900.0), (200.0, 700.0), (400.0, 500.0))],
             "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [
                 {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]}}
    entry = {"kind": "fixed", "id": "own_measured", "label": "自己量的吸音板（考卷自編）", "provenance": "measured",
             "source": "考卷自編", "material": table}
    assert client.put("/api/materials/own_measured", json=entry).status_code == 200
    document = _room(NEW_ROOM_SURFACE)
    picked, = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": "own_measured"})
    zone = next(zone for zone in cast(dict[str, list[Doc]], cast(Doc, document["scene"])[NEW])["x0"] if zone.get("id") == "z1")
    zone["material"] = picked["material"]
    # 不帶選料紀錄（舊檔、紀錄掉了）：照材料認，這一筆不是型錄表面。
    change, = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "original"})
    assert change["origin"] == "unknown" and "看不出" in str(change["note"]), change


def _catalog_shaped_table(label: str) -> Doc:
    """使用者自建的實測表（``provenance=measured``），底構造剛好跟型錄表面同一個樣子：1 mm 空氣＋剛背（考卷自編數字）。"""
    table = {"kind": "measured_impedance", "source_and_conditions": "考卷自編：125、250 Hz 兩點，表外補值",
             "points": [{"frequency_hz": 125.0, "real_pa_s_m": 1430.0}, {"frequency_hz": 250.0, "real_pa_s_m": 1230.0}],
             "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [{"kind": "air", "thickness_m": 0.001}]}}
    return {"kind": "fixed", "id": "own_catalog_shaped", "label": label, "provenance": "measured", "source": "考卷自編", "material": table}


def test_your_own_table_shaped_like_a_catalog_surface_still_hides_the_wall(client: TestClient) -> None:
    """R1 擋項 1：自建實測表的底構造也是「1 mm 空氣＋剛背」時，沒有選料紀錄（舊檔）照樣看不出原牆、材料不動
    （修前只看底構造的樣子就當成型錄表面、回「放回原牆」，網頁把使用者貼的那一張表改記成用初始材質）。"""
    entry = _catalog_shaped_table("自己量的硬面（考卷自編）")
    assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
    document = _room(NEW_ROOM_SURFACE)
    picked, = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": entry["id"]})
    zone = next(zone for zone in cast(dict[str, list[Doc]], cast(Doc, document["scene"])[NEW])["x0"] if zone.get("id") == "z1")
    zone["material"] = picked["material"]
    change, = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "original"})
    assert change["origin"] == "unknown" and "看不出" in str(change["note"]), change
    assert change["material"] == picked["material"], change


def test_a_library_copy_of_a_catalog_surface_hides_the_wall(client: TestClient) -> None:
    """R1 擋項 1 的取捨（照實釘住）：材料庫裡有一筆使用者自建、數值跟內建「平滑混凝土」一模一樣的表時，方案上那一塊只有材料值、
    分不出是 01 的內建那一筆還是 03 貼的這一筆，照保護的一邊說看不出原牆、材料不動；材料庫沒有這種複本時照第一題放回原牆。"""
    copy = {"kind": "fixed", "id": "own_concrete_copy", "label": "抄來的平滑混凝土（考卷自編）", "provenance": "measured",
            "source": "考卷自編", "material": _surface("concrete_smooth")}
    assert client.put("/api/materials/own_concrete_copy", json=copy).status_code == 200
    change, = _batch(client, _room("concrete_smooth"), {"wall": "x0", "zone": "z1", "choice": "original"})
    assert change["origin"] == "unknown" and change["material"] == _surface("concrete_smooth"), change
    other = next(item for item in CATALOG if item != "concrete_smooth")
    others, = _batch(client, _room(other), {"wall": "x0", "zone": "z1", "choice": "original"})
    assert others["origin"] == "current", (other, others)
