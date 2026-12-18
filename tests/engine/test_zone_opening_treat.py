"""03 貼什麼替門窗選可拆做法的入口（``/api/zone-opening/treat``，#2010）：掛窗簾、做活動板再改回原樣，沒指原方案也找得回原本的玻璃，
種類照舊是窗；鎖著時做不了的照舊拒收；限制判決的門窗記號列得出可拆做法的候選。房間全是考卷自編（``_opening_cases``）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_limits import zone_limits
from tests.engine._opening_cases import CURTAIN, DOOR, GLASS, GYPSUM, PANEL, WINDOW, Doc, design, front_zones, room, surface
from tests.engine.test_opening_phase3_lock import TARGETS

Treatment = dict[str, str]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _treat(client: TestClient, document: Doc, treatment: Treatment, opening: Doc | None = None) -> tuple[int, Doc]:
    body: Doc = {"scheme": document, "wall": "x0", "zone": "a", "treatment": treatment}
    if opening is not None:
        body["opening"] = opening
    response = client.post("/api/zone-opening/treat", json=body)
    return response.status_code, cast(Doc, response.json())


def _placed(document: Doc, reply: Doc) -> Doc:
    """照網頁的做法把回覆換進方案那一區（材料與散射），回換好的方案。"""
    zone = front_zones(document)["a"]
    zone["material"] = reply["material"]
    if "scattering" in reply:
        zone["scattering"] = reply["scattering"]
    else:
        zone.pop("scattering", None)
    return document


@pytest.mark.parametrize("treatment", [{"kind": "heavy_curtain"}, {"kind": "sliding_panel", "panel_entry": PANEL}])
def test_a_window_comes_back_as_the_same_glass_after_a_removable_treatment(client: TestClient, treatment: Treatment) -> None:
    document = room(surface(WINDOW))
    status, first = _treat(client, document, treatment)
    assert status == 200, first
    record = cast(Doc, first["opening"])
    assert record["kind"] == "window" and record["original"] == surface(WINDOW), record
    assert first["material"] != surface(WINDOW)
    status, back = _treat(client, _placed(document, first), {"kind": "original"}, record)
    assert status == 200, back
    assert back["material"] == surface(WINDOW)
    assert cast(Doc, back["opening"])["kind"] == "window"


def test_a_door_takes_a_door_face_board_and_a_window_does_not(client: TestClient) -> None:
    status, door = _treat(client, room(), {"kind": "door_face_absorber", "panel_entry": PANEL})
    assert status == 200 and cast(Doc, door["opening"])["kind"] == "door", door
    assert cast(Doc, door["material"])["wall"] == surface(DOOR)
    status, window = _treat(client, room(surface(WINDOW)), {"kind": "door_face_absorber", "panel_entry": PANEL})
    assert status == 400 and "只給門" in cast(str, window["error"]), window


def test_a_plain_wall_has_no_opening_treatment(client: TestClient) -> None:
    status, body = _treat(client, room(surface(GYPSUM)), {"kind": "heavy_curtain"})
    assert status == 400 and "不是門窗" in cast(str, body["error"]), body


def test_the_curtain_record_keeps_the_zone_green_and_the_marks_list_the_panels(client: TestClient) -> None:
    document = room(surface(GLASS))
    status, reply = _treat(client, document, {"kind": "heavy_curtain"})
    assert status == 200, reply
    curtained = _placed(document, reply)
    assert cast(Doc, curtained["scene"])
    result = zone_limits(curtained, design({"mode": "fixed", "opening": reply["opening"]}), depth_targets=lambda: TARGETS)
    zones = cast(dict[str, dict[str, list[Doc]]], result["zones"])
    assert [line for line in zones.get("x0", {}).get("a", []) if line["level"] == "red"] == []
    mark = cast(dict[str, dict[str, Doc]], result["openings"])["x0"]["a"]
    assert mark["kind"] == "window" and mark["unlocked"] is False
    assert PANEL in cast(list[str], mark["removable"]) and CURTAIN not in cast(list[str], mark["removable"])
    assert set(cast(list[str], mark["searchable"])) <= set(cast(list[str], mark["removable"]))
