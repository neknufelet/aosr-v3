"""左右對稱配對的強健（#1468）：兩種合法輸入照實回「配不了、為什麼」，不讓整份 ``/api/zone-limits`` 回 500。

問題 1（#1213-3）：舊格式方案（``scene.impedance_pa_s_per_m_by_wall``，沒有 ``surface_zones_by_wall``）少寫一面牆時，
``_zones`` 讀 ``modes[wall]`` 丟 ``KeyError``；配對要在叫 ``_zones`` 之前先點名缺哪幾面，``_zones`` 自己也不丟例外。
問題 2（#1213-2）：合法的長區代號（超過 ``CutBox.id`` 的 64 字）拿去建切牆的框時丟 ``ValidationError``；試切那一步要攔下來、
講一句代號收不了的原因，其他結果照舊。
「切成左右一樣」（#2174）：左右牆照引擎的真牆段算兩面都能貼的地方與剩餘；切不下去照講原因，一面都不動。

房間仍是 ``_zone_symmetry_room`` 那間自編房（5.0 × 4.0 × 2.7 m）。
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_symmetry import Symmetry, pair_zones
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import HEIGHT, LENGTH, NAME, SIDE, Box, Doc, searching, symmetry_document
from tests.engine._zone_tally_room import BARE, _put


def _check(first: str, second: str) -> str | None:
    """假的設定檢查：位置對上的那一對一律照過（回 None）。"""
    return None


def _old_format_missing_yL() -> Doc:
    """舊格式方案：只有五面牆的固定阻抗（缺 ``yL``），``Scheme`` 收得下、``_zones`` 卻會讀不到 ``modes["yL"]``。"""
    document = symmetry_document({})
    scene = cast(Doc, document["scene"])
    assert "surface_zones_by_wall" in scene
    del scene["surface_zones_by_wall"]
    scene["impedance_pa_s_per_m_by_wall"] = {wall: 71500.0 for wall in ("floor", "ceiling", "x0", "xL", "y0")}
    return document


def test_a_legacy_scheme_missing_one_wall_pairs_nothing_instead_of_key_error() -> None:
    """問題 1（#1213-3）：舊格式少一面牆時，配對先點名缺哪幾面（``reason`` 裡有 ``yL``）、``searched`` 空、``alone`` 為 0；
    對稱開與關兩種設計設定都不丟 ``KeyError``。"""
    document = _old_format_missing_yL()
    scheme = Scheme.model_validate(document)  # 草稿收得下才往下比；收不下就停在這一行
    words = wall_words(scheme)
    on = pair_zones(scheme, DesignSettings.model_validate(searching({})), _check)
    assert on.enabled is True and on.reason is not None and words["yL"] in on.reason and "yL" not in on.reason
    assert on.searched == () and on.alone == 0 and on.pairs == () and on.missed == ()
    off = pair_zones(scheme, DesignSettings.model_validate(searching({}, left_right_symmetry="off")), _check)
    assert off.enabled is False and off.reason is not None and words["yL"] in off.reason and "yL" not in off.reason
    assert off.searched == () and off.alone == 0


def test_the_limits_route_answers_200_for_a_legacy_scheme_missing_one_wall(tmp_path: Path) -> None:
    """問題 1（#1213-3）網頁那條路：同一份舊格式草稿送 ``/api/zone-limits``，回 200、不對稱的 ``reason`` 裡有 ``yL``。"""
    document = _old_format_missing_yL()
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/zone-limits", json={"scheme": document, "design": searching({})})
    assert response.status_code == 200, response.text
    found = response.json()["symmetry"]
    words = wall_words(Scheme.model_validate(document))
    assert found["available"] is True and found["enabled"] is True
    assert words["yL"] in found["reason"] and "yL" not in found["reason"] and found["searched"] == []


_LONG_ID = "a" * 65


def test_a_zone_id_the_cut_tool_rejects_is_said_plainly_instead_of_validation_error() -> None:
    """問題 2（#1213-2）：``x0`` 兩區高度相同、接近鏡像，第二區代號 65 個 ``a``。試切建議建 ``CutBox`` 收不了這個代號，
    不丟 ``ValidationError``，那一對列進 ``missed``、講得出「代號」那一句；不影響整份結果算得出來。"""
    cuts: dict[str, list[tuple[str, tuple[float, float], tuple[float, float]]]] = {
        "x0": [("a", (0.4, 1.5), (0.3, 2.2)), (_LONG_ID, (2.5, 3.4), (0.3, 2.2))],
    }
    scheme = Scheme.model_validate(symmetry_document(cuts))
    design = DesignSettings.model_validate(searching({"x0": ["a", _LONG_ID]}))
    found = pair_zones(scheme, design, _check)
    assert found.enabled is True and found.pairs == () and found.alone == 2
    missed = [(item.first, item.second, item.kind) for item in found.missed]
    assert missed == [("x0@a", f"x0@{_LONG_ID}", "position")]
    detail = found.missed[0].detail
    assert "代號" in detail
    assert "房間方案輸入" in detail
    assert found.missed[0].cuts == ()


def test_the_limits_route_answers_200_for_a_long_zone_id(tmp_path: Path) -> None:
    """問題 2（#1213-2）網頁那條路：長代號草稿送 ``/api/zone-limits`` 回 200，``missed`` 講得出「代號」。"""
    cuts = {"x0": [("a", (0.4, 1.5), (0.3, 2.2)), (_LONG_ID, (2.5, 3.4), (0.3, 2.2))]}
    document = symmetry_document(cuts)
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/zone-limits", json={"scheme": document, "design": searching({"x0": ["a", _LONG_ID]})})
    assert response.status_code == 200, response.text
    found = response.json()["symmetry"]
    assert found["available"] is True and found["pairs"] == []
    assert [item["kind"] for item in found["missed"]] == ["position"]
    assert "代號" in found["missed"][0]["detail"]
    assert "房間方案輸入" in found["missed"][0]["detail"]


# ---- 切成左右一樣（#2174） ----
GLASS = "glass_double_gap30"
LEFT_WINDOW: list[Box] = [("window", (1.0, 2.0), (1.0, 2.0))]
RIGHT_WINDOW: list[Box] = [("window", (3.0, 4.0), (1.0, 2.0))]
SIDES = ("y0", "yL")
Rect = tuple[float, float, float, float]


def _zones(document: Doc, wall: str) -> list[Doc]:
    return cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])[wall]


def _side_room(left: list[Box], right: list[Box], glass: Iterable[tuple[str, str]] = (), *,
               across_shift_m: float = 0.0, seat_shift_m: float = 0.0) -> tuple[Doc, Doc]:
    """左右牆照給的框切，``glass`` 那幾區是窗；其餘每一區都最佳化材料。"""
    document = symmetry_document({wall: boxes for wall, boxes in zip(SIDES, (left, right), strict=True) if boxes},
                                 across_shift_m=across_shift_m, seat_shift_m=seat_shift_m)
    windows = set(glass)
    for wall, key in windows:
        _put(document, wall, key, GLASS)
    keys = {wall: [cast(str, zone.get("id", "whole_wall")) for zone in _zones(document, wall)] for wall in SIDES}
    return document, searching({wall: [key for key in found if (wall, key) not in windows] for wall, found in keys.items()})


BOTH_WINDOWS = (("y0", "window"), ("yL", "window"))


def _ask(tmp_path: Path, document: Doc, design: Doc) -> Doc:
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    before = json.dumps([document, design])
    response = client.post("/api/zone-symmetric-cut", json={"scheme": document, "design": design})
    assert response.status_code == 200, response.text
    assert json.dumps([document, design]) == before
    return cast(Doc, response.json())


def _of(found: Doc, wall: str, role: str) -> dict[str, Rect]:
    zones = cast(dict[str, dict[str, list[Doc]]], found["faces"])[wall]["zones"]
    return {cast(str, zone["id"]): cast(Rect, (*cast(list[float], zone["u_m"]), *cast(list[float], zone["v_m"]))) for zone in zones if zone["role"] == role}


def _area(rects: Iterable[Rect]) -> float:
    return sum((u1 - u0) * (v1 - v0) for u0, u1, v0, v1 in rects)


def _after(document: Doc, design: Doc, found: Doc) -> tuple[Doc, Doc]:
    """照網頁套上去：分區換成回覆那一份，做法照 ``inherited`` 搬，剩餘與不存在的那一截改成不貼。"""
    changed, settings = deepcopy(document), deepcopy(design)
    zones = cast(dict[str, dict[str, Doc]], settings["zones"])
    for wall, cut in cast(dict[str, Doc], found["walls"]).items():
        cast(dict[str, object], cast(Doc, changed["scene"])["surface_zones_by_wall"])[wall] = cut["zones"]
        old = zones.get(wall, {})
        zones[wall] = {key: old[source] for key, source in cast(dict[str, str], cut["inherited"]).items() if source in old}
        for role in ("rest", "outside"):
            zones[wall].update({key: {"mode": "keep_original"} for key in _of(found, wall, role)})
    return changed, settings


def _refused(found: Doc) -> str:
    assert "walls" not in found and "faces" not in found
    return cast(str, found["reason"])


def test_symmetric_cut_pairs_what_both_walls_share_and_leaves_the_rest_bare(tmp_path: Path) -> None:
    """左窗在 1～2 公尺、右窗在 3～4 公尺：兩面都能貼的切成同位置的對；窗的鏡像那一塊是剩餘。套上去之後每一對都真的配得成。"""
    document, design = _side_room(LEFT_WINDOW, RIGHT_WINDOW, BOTH_WINDOWS)
    found = _ask(tmp_path, document, design)
    assert found["reason"] == "" and found["pairs"] == 5 and found["rest"] == {"y0": 1, "yL": 1} and found["differ"] == 0
    assert list(_of(found, "y0", "rest").values()) == [(3.0, 4.0, 1.0, 2.0)]
    assert list(_of(found, "yL", "rest").values()) == [(1.0, 2.0, 1.0, 2.0)]
    assert sorted(_of(found, "y0", "pair").values()) == sorted(_of(found, "yL", "pair").values())
    for wall in SIDES:
        assert _of(found, wall, "outside") == {}
        assert _area(_of(found, wall, "pair").values()) == pytest.approx(LENGTH * HEIGHT - 2.0)
        kept, = [zone for zone in cast(list[Doc], cast(dict[str, Doc], found["walls"])[wall]["zones"]) if zone["id"] == "window"]
        assert kept == next(zone for zone in _zones(document, wall) if zone["id"] == "window")
    changed, settings = _after(document, design, found)
    paired = pair_zones(Scheme.model_validate(changed), DesignSettings.model_validate(settings), _check)
    assert len(paired.pairs) == 5 and paired.missed == ()
    # 存檔一格都沒多：每一區還是那幾個鍵，做法只有本來就有的「不貼」。
    assert {key for wall in SIDES for zone in _zones(changed, wall) for key in zone} == {"area", "id", "u_m", "v_m", "material"}
    assert set(changed) == set(document) and set(cast(Doc, changed["scene"])) == set(cast(Doc, document["scene"])) and set(settings) == set(design)
    # 再按一次：已經一樣，不重切；剩餘那塊手動改回最佳化材料也照留。
    cast(dict[str, dict[str, Doc]], settings["zones"])["y0"][next(iter(_of(found, "y0", "rest")))] = {"mode": "search"}
    assert "已經切得一樣" in _refused(_ask(tmp_path, changed, settings))


def test_symmetric_cut_keeps_assigned_material_locks_and_other_settings(tmp_path: Path) -> None:
    """指定材料住在自動補的那一區、鎖著的窗交給程式挑：兩塊都原樣留著，對面照樣讓出剩餘；使用者自己切開的界線也留著。"""
    document, design = _side_room([("window", (1.0, 2.0), (0.0, HEIGHT))], [("a", (3.0, LENGTH), (0.0, HEIGHT))], [("y0", "window")])
    pasted, = [zone for zone in _zones(document, "y0") if zone["id"] == "auto1"]
    pasted["material"] = {"kind": "mounted_on_wall", "wall": pasted["material"], "layers": BARE["layers"]}
    zones = cast(dict[str, dict[str, Doc]], design["zones"])
    zones["y0"]["auto1"] = {"mode": "fixed", "max_depth_m": 0.2}
    zones["y0"]["window"] = {"mode": "search", "allowed": ["none"], "opening": {"treatment": {"kind": "original"}, "kind": "window"}}
    zones["yL"]["a"] = {"mode": "search", "max_depth_m": 0.1}
    held = {(0.0, 1.0): "auto1", (1.0, 2.0): "window"}
    found = _ask(tmp_path, document, design)
    changed, settings = _after(document, design, found)
    for (u0, u1), source in held.items():
        before, = [zone for zone in _zones(document, "y0") if zone["id"] == source]
        after, = [zone for zone in _zones(changed, "y0") if zone["u_m"] == [u0, u1]]
        assert {**after, "id": source} == before
        assert cast(dict[str, dict[str, Doc]], settings["zones"])["y0"][cast(str, after["id"])] == zones["y0"][source]
    assert sorted(_of(found, "y0", "pair").values()) == [(2.0, 3.0, 0.0, HEIGHT), (3.0, LENGTH, 0.0, HEIGHT)]
    assert _of(found, "y0", "rest") == {} and _area(_of(found, "yL", "rest").values()) == pytest.approx(2.0 * HEIGHT)
    right = {tuple(cast(list[float], zone["u_m"])): cast(str, zone["id"]) for zone in _zones(changed, "yL")}
    assert cast(dict[str, dict[str, Doc]], settings["zones"])["yL"][right[(3.0, LENGTH)]] == zones["yL"]["a"]


def _planned(document: Doc, front: str = "x0", **parts: dict[str, float]) -> Doc:
    none, wall = {"along_end_m": 0.0, "along_side_m": 0.0}, {"front_inset_m": 0.0, "back_inset_m": 0.0}
    plan: Doc = {"front_wall": front, "left": wall, "right": wall, "front_left": none, "front_right": none, "back_left": none, "back_right": none, **parts}
    corners = {name: {"material": _zones(document, "floor")[0]["material"]} for name in parts if name.startswith(("front", "back"))}
    changed = deepcopy(document)
    cast(Doc, changed["scene"])["plan"] = plan | ({"corner_materials": corners} if corners else {})
    return changed


def test_symmetric_cut_uses_the_walls_the_engine_builds(tmp_path: Path) -> None:
    """短切角引擎當沒切：跟方正的房間切得一樣，不扣那 0.3 公尺。真的切了一邊：那一截對面是剩餘，兩面剩下的還是同位置。"""
    document, design = _side_room(LEFT_WINDOW, RIGHT_WINDOW, BOTH_WINDOWS)
    plain = _ask(tmp_path, document, design)
    short = _ask(tmp_path, _planned(document, front_left={"along_end_m": 0.3, "along_side_m": 0.3}), design)
    assert short == plain
    cut = _planned(document, front_left={"along_end_m": 0.6, "along_side_m": 0.6})
    found = _ask(tmp_path, cut, design)
    assert found["reason"] == "" and _of(found, "yL", "outside") == {}
    assert _area(_of(found, "y0", "outside").values()) == pytest.approx(0.6 * HEIGHT)
    assert _area(_of(found, "yL", "rest").values()) == pytest.approx(0.6 * HEIGHT + 1.0)
    assert cast(dict[str, Doc], found["faces"])["y0"]["span"] == pytest.approx([0.6, LENGTH])
    changed, settings = _after(cut, design, found)
    paired = pair_zones(Scheme.model_validate(changed), DesignSettings.model_validate(settings), _check)
    assert len(paired.pairs) == found["pairs"] and paired.missed == ()
    both = {"along_end_m": 0.6, "along_side_m": 0.6}
    same, searched = _side_room([], [])
    assert "已經切得一樣" in _refused(_ask(tmp_path, _planned(same, front_left=both, front_right=both), searched))
    # 前牆換到另一面：左右牆與切掉的那一頭跟著換。
    turned = _ask(tmp_path, _planned(symmetry_document(turned=True), "yL", front_left=both), searching({}))
    faces = cast(dict[str, Doc], turned["faces"])
    assert faces["x0"]["name"] == "左牆" and faces["x0"]["span"] == pytest.approx([0.0, LENGTH - 0.6]) and faces["xL"]["span"] == [0.0, LENGTH]
    assert "形狀不對稱" in _refused(_ask(tmp_path, _planned(document, left={"front_inset_m": 0.4, "back_inset_m": 0.0}), design))


def test_symmetric_cut_answers_whichever_wall_the_plan_calls_front(tmp_path: Path) -> None:
    """平面的前牆跟聽的方向可以差 90 度或 180 度：沒切角時跟方正的房間切得一樣；切了角，扣在真的少一截的那一面。"""
    document, design = _side_room(LEFT_WINDOW, RIGHT_WINDOW, BOTH_WINDOWS)
    plain = _ask(tmp_path, document, design)
    assert plain["pairs"] == 5
    for front in ("x0", "xL", "y0", "yL"):
        assert _ask(tmp_path, _planned(document, front), design) == plain, front
    # 平面前牆是 y0：它的左前角在房間的 (5, 0)，沿前牆切掉 0.6 公尺，y0 剩 0～4.4；yL 沒少。
    found = _ask(tmp_path, _planned(document, "y0", front_left={"along_end_m": 0.6, "along_side_m": 0.7}), design)
    faces = cast(dict[str, Doc], found["faces"])
    assert faces["y0"]["span"] == pytest.approx([0.0, 4.4]) and faces["yL"]["span"] == [0.0, LENGTH]
    assert [pytest.approx(rect) for rect in _of(found, "y0", "outside").values()] == [(4.4, LENGTH, 0.0, HEIGHT)]
    assert _of(found, "yL", "outside") == {} and _area(_of(found, "yL", "rest").values()) == pytest.approx(0.6 * HEIGHT + 1.0)


def test_symmetric_cut_never_calls_two_different_real_walls_the_same(tmp_path: Path) -> None:
    """兩面都是整面一塊、框一樣，只有左牆推斜：配對說形狀不對稱，這裡也不准說「已經切得一樣」。兩面推得一樣才算一樣。"""
    pushed = {"front_inset_m": 0.4, "back_inset_m": 0.0}
    for boxes in ([], SIDE):
        document, design = _side_room(boxes, boxes)
        slanted = _planned(document, left=pushed)
        missed = pair_zones(Scheme.model_validate(slanted), DesignSettings.model_validate(design), _check).missed
        assert any("形狀不對稱" in item.reason or "面積不一樣" in item.reason for item in missed)
        reason = _refused(_ask(tmp_path, slanted, design))
        assert "形狀不對稱" in reason and "已經切得一樣" not in reason
        both = _planned(document, left=pushed, right=pushed)
        paired = pair_zones(Scheme.model_validate(both), DesignSettings.model_validate(design), _check)
        assert paired.pairs and paired.missed == ()
        assert "已經切得一樣" in _refused(_ask(tmp_path, both, design))


def test_symmetric_cut_says_why_it_cannot(tmp_path: Path) -> None:
    """切不下去的每一種都講原因，不給切法：剩一條太窄、整面都是門窗、鏡子不在正中、主位偏了、已經一樣、草稿沒填好。"""
    near: list[Box] = [("window", (1.1, 2.1), (1.0, 2.0))]
    thin = _refused(_ask(tmp_path, *_side_room(LEFT_WINDOW, near, BOTH_WINDOWS)))
    assert "左牆" in thin and "0.10 公尺" in thin and "最小邊 0.2 公尺" in thin and "y0" not in thin
    edge: list[Box] = [("window", (0.0, 1.0), (0.0, HEIGHT))]
    wide: list[Box] = [("window", (1.1, LENGTH), (0.0, HEIGHT))]
    assert "都能貼" in _refused(_ask(tmp_path, *_side_room(edge, wide, BOTH_WINDOWS)))
    full: list[Box] = [("window", (0.0, LENGTH), (0.0, HEIGHT))]
    assert "同一個位置" in _refused(_ask(tmp_path, *_side_room(full, [], [("y0", "window")])))
    assert "不在房間正中" in _refused(_ask(tmp_path, *_side_room(LEFT_WINDOW, RIGHT_WINDOW, BOTH_WINDOWS, across_shift_m=0.3)))
    assert "定不出對稱軸" in _refused(_ask(tmp_path, *_side_room(LEFT_WINDOW, RIGHT_WINDOW, BOTH_WINDOWS, seat_shift_m=0.3)))
    for pair in ([], LEFT_WINDOW):
        assert "已經切得一樣" in _refused(_ask(tmp_path, *_side_room(pair, pair, BOTH_WINDOWS if pair else ())))
    document, design = _side_room([], [])
    del document["speakers"]
    assert "喇叭" in _refused(_ask(tmp_path, document, design))
    # 半公分內算同一個位置（跟配對同一把尺）：不多切出一條半公分的窄條。
    close: list[Box] = [("window", (1.005, 2.0), (1.0, 2.0))]
    assert "已經切得一樣" in _refused(_ask(tmp_path, *_side_room(LEFT_WINDOW, close, BOTH_WINDOWS)))
