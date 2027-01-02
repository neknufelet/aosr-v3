"""立面圖畫框的伺服器那一半（#1091）：補滿、材料跟著誰、邊的浮點誤差、只核被切的那一面、拒收的原因。

一律用 109 號房的長寬高考：牆寬 4.41988… 不在 5 公分格上，整數房間會把貼牆邊的問題藏起來。
"""
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_edit import MIN_SIDE_M, ROOM_ERROR, SHAPE_ERROR, CutBox, WallName, ZoneCutError, cut_wall, zone_cut_defaults
from aosr.geometry.report_surfaces import RectangleZone, rectangle_zone_at
from aosr.scoring.scheme import Scheme
from tests.engine._furniture_cases import reference_document
from tests.engine._surface_zone_cases import NEW, OLD, ROOM_109, room109_document, room109_quarters

LY, LZ = ROOM_109["Ly"], ROOM_109["Lz"]


def _zones(document: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    return cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])


def _cut(document: dict[str, object], wall: WallName, boxes: list[dict[str, object]]) -> dict[str, object]:
    return cut_wall(document, wall, [CutBox.model_validate(box) for box in boxes])


def _applied(document: dict[str, object], wall: str, result: dict[str, object]) -> dict[str, object]:
    changed = deepcopy(document)
    _zones(changed)[wall] = cast(list[dict[str, object]], result["zones"])
    return changed


def _by_id(result: dict[str, object]) -> dict[str, dict[str, object]]:
    return {str(zone["id"]): zone for zone in cast(list[dict[str, object]], result["zones"])}


def _impedance(zone: dict[str, object]) -> float:
    return cast(float, cast(dict[str, object], zone["material"])["impedance_pa_s_m"])


def test_one_box_on_a_whole_wall_fills_the_rest_with_the_old_material() -> None:
    document = room109_document()
    material = deepcopy(_zones(document)["x0"][0]["material"])
    result = _cut(document, "x0", [{"id": "z1", "u_m": [0.0, 1.0], "v_m": [0.0, 1.2]}])
    zones = _by_id(result)
    assert list(zones) == ["z1", "auto1", "auto2"] and result["filled_ids"] == ["auto1", "auto2"]
    assert zones["auto1"]["u_m"] == [1.0, LY] and zones["auto1"]["v_m"] == [0.0, LZ]
    assert zones["auto2"]["u_m"] == [0.0, 1.0] and zones["auto2"]["v_m"] == [1.2, LZ]
    assert all(zone["material"] == material and zone["area"] == "rectangle" for zone in zones.values())
    assert result["inherited"] == {"z1": "whole_wall", "auto1": "whole_wall", "auto2": "whole_wall"}
    Scheme.model_validate(_applied(document, "x0", result))


def test_edges_a_hair_apart_are_pulled_together_instead_of_leaving_a_sliver() -> None:
    """網頁打 0.4 加寬 0.8 得 1.2000000000000002，貼著另一框的 1.2；貼牆的框多出 1e-9 也算貼牆。"""
    document = room109_document()
    lx = ROOM_109["Lx"]
    result = _cut(document, "y0", [{"id": "a", "u_m": [0.4, 0.4 + 0.8], "v_m": [0.0, 1.0]},
                                   {"id": "b", "u_m": [1.2, 2.0], "v_m": [0.0, 1.0]},
                                   {"id": "c", "u_m": [5.0, lx + 1e-9], "v_m": [2.0, LZ - 1e-9]}])
    edges = {key: (cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])) for key, zone in _by_id(result).items()}
    assert edges["a"][0][1] == edges["b"][0][0]
    assert edges["c"][0][1] == lx and edges["c"][1][1] == LZ
    Scheme.model_validate(_applied(document, "y0", result))


def test_a_side_that_is_min_side_up_to_float_error_is_not_too_small() -> None:
    """0.7 − 0.5 在浮點是 0.19999999999999996：畫的框與補出來的縫都不能因此被說成不到最小邊。"""
    assert 0.7 - 0.5 < MIN_SIDE_M
    document = room109_document()
    for boxes in ([{"id": "a", "u_m": [0.5, 0.7], "v_m": [0.0, LZ]}],
                  [{"id": "a", "u_m": [0.0, 0.5], "v_m": [0.0, LZ]}, {"id": "b", "u_m": [0.7, 2.0], "v_m": [0.0, LZ]}]):
        Scheme.model_validate(_applied(document, "x0", _cut(document, "x0", cast(list[dict[str, object]], boxes))))


def test_materials_follow_the_same_id_else_the_old_zone_under_the_centre() -> None:
    document = room109_document()
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 400.0))
    old = {str(zone["id"]): zone for zone in _zones(document)["x0"]}
    # u0v0 搬到 u1v1 那一角也還是它自己的材料；新框 z1 的中心落在 u0v1；補出來的每一格看自己的中心。
    result = _cut(document, "x0", [{"id": "u0v0", "u_m": [3.0, 4.0], "v_m": [2.0, LZ]},
                                   {"id": "z1", "u_m": [0.0, 1.0], "v_m": [2.0, LZ]}])
    zones = _by_id(result)
    inherited = cast(dict[str, str], result["inherited"])
    assert _impedance(zones["u0v0"]) == 100.0 and inherited["u0v0"] == "u0v0"
    assert _impedance(zones["z1"]) == 200.0 and inherited["z1"] == "u0v1"
    for zone_id in cast(list[str], result["filled_ids"]):
        zone = zones[zone_id]
        u, v = sum(cast(list[float], zone["u_m"])) / 2, sum(cast(list[float], zone["v_m"])) / 2
        # 中心落在交界上照物理查點那一條歸右上那一區（#1104 r1-3）。
        under = rectangle_zone_at("x0", (0.0, u, v), [RectangleZone.model_validate(entry) for entry in old.values()]).id
        assert inherited[zone_id] == under and zone["material"] == old[under]["material"]
    Scheme.model_validate(_applied(document, "x0", result))


def test_a_wall_can_be_recut_while_another_wall_no_longer_fits_the_room() -> None:
    """房間改矮以後 x 起點牆與 x 終點牆的 2×2 都超出牆面：先切哪一面都要切得動（只核被切的那一面），
    清掉一面也做得到（中心點的材料照舊找得到）；兩面都修好整份方案才過。"""
    document = room109_document()
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 400.0))
    room109_quarters(document, "xL", (500.0, 600.0, 700.0, 800.0))
    cast(dict[str, float], cast(dict[str, object], document["scene"])["room_m"])["Lz"] = 2.5
    with pytest.raises(ValidationError):
        Scheme.model_validate(document)
    cleared = _cut(document, "xL", [])
    # 牆中心落在左右兩排的交界上：照物理查點那一條歸右邊那一排（#1104 r1-3；修前照方案順序取 u0v0）。
    assert cleared["zones"] == [{"area": "whole_wall", "material": _zones(document)["xL"][2]["material"]}]
    assert cleared["inherited"] == {"whole_wall": "u1v0"}
    document = _applied(document, "xL", cleared)
    recut = _cut(document, "x0", [{"id": "z1", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}])
    assert all(cast(list[float], zone["v_m"])[1] <= 2.5 for zone in cast(list[dict[str, object]], recut["zones"]))
    Scheme.model_validate(_applied(document, "x0", recut))


def test_clearing_a_wall_whose_zones_miss_the_centre_takes_the_nearest_zone() -> None:
    """房間改高到 8 公尺：牆中心（z＝4）沒有任何舊分區蓋到，拉回舊分區外框（上緣、左右交界）再照物理查點那一條認：
    上排右邊那一區 u1v1（#1104 r1-3；修前取最近的、一樣近取方案順序第一個 u0v1，換個順序就換材料）。"""
    document = room109_document()
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 400.0))
    cast(dict[str, float], cast(dict[str, object], document["scene"])["room_m"])["Lz"] = 8.0
    cleared = _cut(document, "x0", [])
    assert cleared["inherited"] == {"whole_wall": "u1v1"}
    assert cleared["zones"] == [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 400.0}}]


def _room_without_height() -> dict[str, object]:
    document = room109_document()
    cast(dict[str, object], cast(dict[str, object], document["scene"])["room_m"])["Lz"] = None
    return document


def _six_numbers() -> dict[str, object]:
    return reference_document() | {"scene": cast(dict[str, object], reference_document()["scene"])}


REFUSED = {
    "auto id": ([{"id": "auto1", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}], "auto 接數字"),
    "overlap": ([{"id": "a", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}, {"id": "b", "u_m": [0.5, 1.5], "v_m": [0.5, 1.5]}], "矩形重疊"),
    "outside": ([{"id": "a", "u_m": [0.0, LY + 0.5], "v_m": [0.0, 1.0]}], "超出牆面範圍"),
    "duplicate": ([{"id": "a", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}, {"id": "a", "u_m": [2.0, 3.0], "v_m": [0.0, 1.0]}], "代號重複"),
    "too small": ([{"id": "a", "u_m": [0.0, 0.15], "v_m": [0.0, 1.0]}], "最小邊"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_refused_cuts_say_why(case: str) -> None:
    boxes, words = REFUSED[case]
    with pytest.raises(ZoneCutError, match=words):
        _cut(room109_document(), "x0", cast(list[dict[str, object]], boxes))


def test_a_thin_strip_left_by_the_fill_is_refused_with_its_place() -> None:
    with pytest.raises(ZoneCutError, match="窄條") as caught:
        _cut(room109_document(), "x0", [{"id": "a", "u_m": [0.1, 1.0], "v_m": [0.0, LZ]}])
    assert [(box.u_m, box.v_m) for box in caught.value.thin] == [((0.0, 0.1), (0.0, LZ))]


@pytest.mark.parametrize("document,message", [(_room_without_height(), ROOM_ERROR), (_six_numbers(), SHAPE_ERROR)],
                         ids=["room half filled", "six numbers not converted"])
def test_refused_documents_say_why(document: dict[str, object], message: str) -> None:
    assert OLD in cast(dict[str, object], _six_numbers()["scene"])
    with pytest.raises(ZoneCutError) as caught:
        _cut(document, "x0", [{"id": "a", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}])
    assert str(caught.value) == message


def test_route_cuts_refuses_and_publishes_its_numbers(tmp_path: Path) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        assert client.get("/api/input-defaults").json()["zone_cut"] == zone_cut_defaults()
        document = room109_document()
        body = {"scheme": document, "wall": "xL", "boxes": [{"id": "z1", "u_m": [3.4, LY], "v_m": [0.0, 1.2]}]}
        response = client.post("/api/zone-cut", json=body)
        assert response.status_code == 200, response.text
        assert response.json() == _cut(document, "xL", [{"id": "z1", "u_m": [3.4, LY], "v_m": [0.0, 1.2]}])
        thin = client.post("/api/zone-cut", json=body | {"boxes": [{"id": "a", "u_m": [0.1, 1.0], "v_m": [0.0, LZ]}]})
        assert thin.status_code == 400 and "窄條" in thin.json()["error"], thin.text
        assert thin.json()["thin"] == [{"u_m": [0.0, 0.1], "v_m": [0.0, LZ]}]
        assert [row["text"] for row in thin.json()["problems"]] == [thin.json()["error"]]
        for bad in ({"scheme": document, "boxes": []}, {**body, "wall": "door"},
                    {**body, "boxes": [{"id": "a.b", "u_m": [0.0, 1.0], "v_m": [0.0, 1.0]}]}):
            refused = client.post("/api/zone-cut", json=bad)
            assert refused.status_code == 400 and "格式不完整" in refused.json()["error"], refused.text
        assert client.post("/api/zone-cut", content=b"not json", headers={"Content-Type": "application/json"}).status_code == 400


def test_old_zones_whose_place_cannot_be_read_are_skipped_when_finding_materials() -> None:
    """舊分區的座標讀不出來（壞檔）就不拿來找材料：新框中心落在那一區時，改取讀得出來、離中心最近的那一區。"""
    document = room109_document()
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 400.0))
    _zones(document)["x0"][3]["u_m"] = ["a", 1.0]
    _zones(document)["x0"][2]["id"] = 7
    result = _cut(document, "x0", [{"id": "u1v1", "u_m": [3.0, 4.0], "v_m": [2.0, LZ]}])
    inherited = cast(dict[str, str], result["inherited"])
    assert inherited["u1v1"] == "u0v1" and _impedance(_by_id(result)["u1v1"]) == 200.0


_MIRROR_BODY = {"wall": "x0", "boxes": [{"id": "z1", "u_m": [0.5, 1.5], "v_m": [0.0, 1.2]}],
                "mirror": {"before": None, "after": {"id": "z1", "u_m": [0.5, 1.5], "v_m": [0.0, 1.2]}}}


@pytest.mark.parametrize("scheme", [{}, {"scene": None}], ids=["no scene", "scene null"])
def test_mirrored_cut_of_a_draft_without_a_scene_says_why_like_a_plain_cut(tmp_path: Path, scheme: dict[str, object]) -> None:
    """抓鏡像那一條路沒驗草稿就讀舊框（補審 #1272 第 7 條）：方案缺 ``scene`` 或是 null，一般切法回 400「先把房間填好」，
    帶鏡像修前回 500。帶不帶鏡像都要回同一個 400。"""
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        plain = client.post("/api/zone-cut", json={**_MIRROR_BODY, "scheme": scheme, "mirror": None})
        mirrored = client.post("/api/zone-cut", json={**_MIRROR_BODY, "scheme": scheme})
    assert (plain.status_code, plain.json()) == (400, {"error": ROOM_ERROR, "problems": [{"text": ROOM_ERROR}], "thin": []})
    assert (mirrored.status_code, mirrored.json()) == (plain.status_code, plain.json())


@pytest.mark.parametrize("scheme", [{}, {"scene": None}], ids=["no scene", "scene null"])
def test_mirror_preview_of_a_draft_without_a_scene_is_a_plain_refusal(tmp_path: Path, scheme: dict[str, object]) -> None:
    """抓拖曳預覽端點沒驗草稿（補審 #1275 第 7 條）：同一份缺 ``scene`` 的草稿，修前回 500；要回 400 與可讀的原因。"""
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        checked = client.post("/api/zone-mirror-check", json={**_MIRROR_BODY, "scheme": scheme})
    assert (checked.status_code, checked.json()) == (400, {"error": ROOM_ERROR})


def test_moving_a_box_left_alone_by_a_sliver_at_the_cut_retries_its_mirror(tmp_path: Path) -> None:
    """抓搬動落單框只看「超出牆面、跨軸」（補審 #1275 第 1 條）：前牆寬 4 公尺、軸在 2.45（考卷自編的假房間橫移 0.45），
    z1 畫在 1.0～2.0，鏡像 2.9～3.9 離牆邊只剩 0.1、切牆時才發現補滿會剩窄條，所以落單。把 z1 搬到 1.1～2.1，鏡像
    2.8～3.8 放得下：修前回覆沒有訊息、牆上仍只有 z1（要再按「補畫另一邊」才有 z2），要跟著配成一對。"""
    from tests.engine._zone_symmetry_room import symmetry_document

    document = symmetry_document({"x0": [("z1", (1.0, 2.0), (0.3, 2.4))]}, across_shift_m=0.45)
    before = {"id": "z1", "u_m": [1.0, 2.0], "v_m": [0.3, 2.4]}
    after = {"id": "z1", "u_m": [1.1, 2.1], "v_m": [0.3, 2.4]}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        alone = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "boxes": [before],
                                                   "mirror": {"before": before, "after": before, "complete": True}}).json()
        moved = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "boxes": [after],
                                                   "mirror": {"before": before, "after": after}}).json()
    assert "窄條" in alone["message"], alone
    assert moved.get("paired") == "x0@z2", moved
    zones = {zone["id"]: (zone["u_m"], zone["v_m"]) for zone in moved["walls"]["x0"]["zones"]}
    assert zones["z1"] == ([1.1, 2.1], [0.3, 2.4]) and zones["z2"] == (pytest.approx([2.8, 3.8]), [0.3, 2.4])


def _low_front_wall(height: float) -> dict[str, object]:
    """考卷自編的對稱假房間，房間調矮成 ``height``：前牆 x0（寬 4、軸在 2.0）只有 z1（0.6～1.4 × 0.3～2.4，離軸有距離），上方補滿剩一條
    比最小邊窄的窄條（方案格式收得下；網頁調矮房間時就會這樣留著）。"""
    from aosr.geometry.zone_fill import Box, fill_wall
    from tests.engine._zone_symmetry_room import WALL_IMPEDANCE, symmetry_document

    document = symmetry_document()
    room = cast(dict[str, float], cast(dict[str, object], document["scene"])["room_m"])
    room["Lz"] = height
    filled = fill_wall("x0", room["Ly"], height, [Box(id="z1", u_m=(0.6, 1.4), v_m=(0.3, 2.4))], min_side_m=0.0)
    assert not filled.problems, filled.problems
    material = {"kind": "constant_impedance", "impedance_pa_s_m": WALL_IMPEDANCE}
    _zones(document)["x0"] = [{"area": "rectangle", "id": zone.id, "u_m": list(zone.u_m), "v_m": list(zone.v_m),
                               "material": dict(material)} for zone in filled.zones]
    return document


def test_moving_a_lone_box_off_a_wall_that_already_has_a_sliver_is_not_a_server_error(tmp_path: Path) -> None:
    """抓試切漏例外（#1468 分區線審查 M1）：對稱開著，前牆高 2.45、z1 在 v 0.3～2.4，上方已有 0.05 的窄條（z1 落單）。
    把 z1 拖到 v 0.3～2.0：主線照搬；修前判「搬動前鏡像放不放得下」用舊位置重切這一面，切牆錯誤漏出來，切牆與拖著的預覽
    都回 400／「這一面切不成」、框拖不出來。舊位置切不成照「原本就被拒」算：搬得動，鏡像放得下就跟著配成一對。"""
    document = _low_front_wall(2.45)
    before = {"id": "z1", "u_m": [0.6, 1.4], "v_m": [0.3, 2.4]}
    after = {"id": "z1", "u_m": [0.6, 1.4], "v_m": [0.3, 2.0]}
    body = {"scheme": document, "wall": "x0", "boxes": [after], "mirror": {"before": before, "after": after}}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        preview = client.post("/api/zone-mirror-check", json=body)
        moved = client.post("/api/zone-cut", json=body)
    assert moved.status_code == 200, moved.text
    assert preview.status_code == 200 and not preview.json().get("source_refused"), preview.text
    assert preview.json().get("paired") == moved.json().get("paired") == "x0@z2", (preview.text, moved.text)
    zones = {zone["id"]: (zone["u_m"], zone["v_m"]) for zone in moved.json()["walls"]["x0"]["zones"]}
    assert zones["z1"] == ([0.6, 1.4], [0.3, 2.0]) and zones["z2"] == (pytest.approx([2.6, 3.4]), [0.3, 2.0]), zones


def test_moving_a_lone_box_whose_mirror_would_cover_another_box_grows_no_mirror(tmp_path: Path) -> None:
    """守住原題範圍（#1468 分區線審查 M1，#1275 第 1 條原文只講「切牆時才發現的窄縫」）：前牆另畫了一塊刻意不對稱的 keep
    （2.05～2.55），z1（0.8～1.6）照鏡子翻過去會壓到它，所以落單。把 z1 搬到 0.5～1.1，鏡像 2.9～3.5 放得下：主線只搬
    z1、不長鏡像；修前「壓到別的框」也算當初放不下，搬一下就替它長出 z2。牆上照舊只有 z1 與 keep 兩塊畫的框。"""
    from aosr.geometry.zone_fill import is_fill_id
    from tests.engine._zone_symmetry_room import symmetry_document

    keep = {"id": "keep", "u_m": [2.05, 2.55], "v_m": [0.3, 2.4]}
    document = symmetry_document({"x0": [("z1", (0.8, 1.6), (0.3, 2.4)), ("keep", (2.05, 2.55), (0.3, 2.4))]})
    before = {"id": "z1", "u_m": [0.8, 1.6], "v_m": [0.3, 2.4]}
    after = {"id": "z1", "u_m": [0.5, 1.1], "v_m": [0.3, 2.4]}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        moved = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "boxes": [after, keep],
                                                   "mirror": {"before": before, "after": after}})
    assert moved.status_code == 200, moved.text
    reply = moved.json()
    drawn = {zone["id"]: zone["u_m"] for zone in reply["walls"]["x0"]["zones"] if not is_fill_id(str(zone["id"]))}
    assert reply.get("paired") is None and drawn == {"z1": [0.5, 1.1], "keep": [2.05, 2.55]}, reply
