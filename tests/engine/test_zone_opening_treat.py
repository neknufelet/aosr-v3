"""03 貼什麼替門窗選可拆做法的入口（``/api/zone-opening/treat``，#2010）：掛窗簾、做活動板再改回原樣，沒指原方案也找得回原本的玻璃，
種類照舊是窗；鎖著時做不了的照舊拒收；限制判決的門窗記號列得出可拆做法的候選。房間全是考卷自編（``_opening_cases``）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.opening_contract import OpeningZone
from aosr.gui.opening_treatments import treat_openings
from aosr.materials.library import builtin_entries
from aosr.reporting.scheme import Scheme
from aosr.gui.zone_limits import zone_limits
from tests.engine._opening_cases import CURTAIN, DOOR, GLASS, GYPSUM, OTHER_PANEL, PANEL, WINDOW, Doc, design, front_zones, room, surface
from tests.engine._zone_symmetry_room import NAME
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


# ---- 第 1 輪審查（PR #2016）F6：門只收三種做法；讀檔前擋連結 ----

def test_a_new_door_refuses_the_sliding_panel_but_an_old_door_panel_still_comes_off(client: TestClient) -> None:
    """抓第 1 輪 F6：這一條入口給門的只有原樣、厚簾、門面貼板三種；沒有紀錄的木門送軌道活動板要拒收、白話講門有哪幾種。
    已存的舊方案裡門上已經說好的活動板（``opening_contract`` 的相容約定）照舊讀得回：換回原樣找得回原本的門，也還能換另一片活動板。"""
    status, refused = _treat(client, room(), {"kind": "sliding_panel", "panel_entry": PANEL})
    assert status == 400, refused
    words = cast(str, refused["error"])
    assert "門面貼吸音棉或聚酯纖維板" in words and "軌道活動吸音板" in words and "/" not in words, words
    old_record = OpeningZone.model_validate({"treatment": {"kind": "sliding_panel", "panel_entry": PANEL}, "original": surface(DOOR), "kind": "door"})
    assert old_record.treatment is not None
    panelled, made = treat_openings(Scheme.model_validate(room()), {"x0": {"a": old_record.treatment}}, builtin_entries(),
                                    records={"x0": {"a": old_record}})
    document = cast(Doc, panelled.model_dump(mode="json"))
    record = cast(Doc, made["x0"]["a"].model_dump(mode="json"))
    status, swapped = _treat(client, document, {"kind": "sliding_panel", "panel_entry": OTHER_PANEL}, record)
    assert status == 200, swapped
    status, back = _treat(client, document, {"kind": "original"}, record)
    assert status == 200 and back["material"] == surface(DOOR), back
    assert cast(Doc, back["opening"])["kind"] == "door"


def test_the_treat_entry_refuses_linked_files_in_plain_words(client: TestClient, tmp_path: Path) -> None:
    """抓第 1 輪 F6：指了原方案時，讀原方案檔之前先核資料夾裡沒有往外連；使用者材料庫是連結也不讀。回 400 白話、不露本機路徑與
    Errno；原方案不在照舊 404（控制組）。"""
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / f"{NAME}.json").write_text(Scheme.model_validate(room()).model_dump_json(), encoding="utf-8")
    body: Doc = {"scheme": room(), "original_scheme_id": NAME, "wall": "x0", "zone": "a", "treatment": {"kind": "original"}}
    (tmp_path / "schemes").mkdir(exist_ok=True)
    missing = client.post("/api/zone-opening/treat", json=body)
    assert missing.status_code == 404, missing.text
    (tmp_path / "schemes" / f"{NAME}.json").symlink_to(outside / f"{NAME}.json")
    replies = [client.post("/api/zone-opening/treat", json=body)]
    (tmp_path / "schemes" / f"{NAME}.json").unlink()
    (tmp_path / "schemes").rmdir()
    (tmp_path / "schemes").symlink_to(outside, target_is_directory=True)
    replies.append(client.post("/api/zone-opening/treat", json=body))
    (tmp_path / "schemes").unlink()
    (outside / USER_LIBRARY_NAME).write_text('{"entries": []}', encoding="utf-8")
    (tmp_path / USER_LIBRARY_NAME).symlink_to(outside / USER_LIBRARY_NAME)
    replies.append(client.post("/api/zone-opening/treat", json={**body, "original_scheme_id": None}))
    for reply in replies:
        assert reply.status_code == 400, reply.text
        text = cast(str, reply.json()["error"])
        assert "連結" in text and str(tmp_path) not in reply.text and "Errno" not in reply.text, text


# ---- 第 2 輪審查（PR #2016）F6(b)：門上的活動板紀錄要跟這一區現在的材料對得上 ----

def test_a_bare_door_with_a_made_up_panel_record_is_still_refused(client: TestClient) -> None:
    """抓第 2 輪 F6(b)：還是裸木門的那一區，請求自己帶一份「已經說好用活動板」的紀錄，修前照收、回 200 套上活動板。
    紀錄要跟這一區現在的材料對得上（真的已經掛著那一片活動板）才算舊方案；對不上照新門拒收、白話講門有哪幾種。"""
    made_up: Doc = {"kind": "door", "original": surface(DOOR), "treatment": {"kind": "sliding_panel", "panel_entry": PANEL}}
    for treatment in ({"kind": "sliding_panel", "panel_entry": PANEL}, {"kind": "sliding_panel", "panel_entry": OTHER_PANEL}):
        status, refused = _treat(client, room(), treatment, made_up)
        assert status == 400, refused
        words = cast(str, refused["error"])
        assert "門面貼吸音棉或聚酯纖維板" in words and "軌道活動吸音板" in words and "/" not in words, words
    # 門上掛著厚簾、紀錄卻說是活動板：也對不上，照樣拒收。（門面貼同一片板算出的材料跟活動板逐字相同，看材料分不出來，不考。）
    status, curtained = _treat(client, room(), {"kind": "heavy_curtain"})
    assert status == 200, curtained
    status, refused = _treat(client, _placed(room(), curtained), {"kind": "sliding_panel", "panel_entry": OTHER_PANEL}, made_up)
    assert status == 400, refused
