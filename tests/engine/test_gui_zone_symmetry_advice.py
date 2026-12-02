"""左右對稱「切牆建議」只承諾做得到的（#1213-4、#1213-5、#1213-6）：切法只驗幾何不驗設定、試切改到沒叫人改的座標、
落單區收到切牆工具辦不到的補畫建議，這三種現在會給出照做卻配不成一對的建議。三題各抓一種：修前紅、修後綠。

房間照 ``_zone_symmetry_room`` 的假房間（5.0 × 4.0 × 2.7 m）。「照建議切完再重配」的步驟照 ``test_gui_zone_symmetry``
的 ``_do_the_cut``：從句子印出來的數字取框、沒印的那一軸沿用原值、吸邊、切牆、設定照 ``inherited`` 跟著走、再配一次。
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import cast

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, plan_search, plan_symmetry
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_edit import CUT_ID_MAX_CHARS, CutBox, WallName, cut_wall, snap_edges
from aosr.gui.zone_symmetry import PAIR_WITHIN_M, Symmetry, Unchecked, pair_zones
from aosr.physics.zone_fill import FILL_PREFIX
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import HEIGHT, LENGTH, NAME, Box, Doc, searching, symmetry_document

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))


class _Check:
    """假的設定檢查：一律放行（真檢查只留給題目一那一題，走 ``plan_symmetry``）。"""

    def __call__(self, first: str, second: str) -> None:
        return None


def _span(value: object) -> tuple[float, float]:
    low, high = cast(list[float], value)
    return (low, high)


def _wall_zones(document: Doc, wall: str) -> list[dict[str, object]]:
    return cast(dict[str, list[dict[str, object]]], cast(Doc, document["scene"])["surface_zones_by_wall"])[wall]


def _box_of(document: Doc, surface: str) -> tuple[str, tuple[float, float], tuple[float, float]]:
    """一片現在在哪：（牆, u, v）；整面一區就是整面。"""
    wall, _, key = surface.partition("@")
    for zone in _wall_zones(document, wall):
        if key and zone.get("id") == key:
            return wall, _span(zone["u_m"]), _span(zone["v_m"])
    room = cast(dict[str, float], cast(Doc, document["scene"])["room_m"])
    width, height = (room["Lx"], room["Ly"]) if wall in ("floor", "ceiling") else (room["Ly"] if wall[0] == "x" else room["Lx"], room["Lz"])
    return wall, (0.0, width), (0.0, height)


def _typed_box(found: Symmetry, document: Doc, moved: str, words: str) -> tuple[str, tuple[float, float], tuple[float, float]]:
    """照那一句切法，人會打成哪個框：只拿句子印出來的數字（「離左牆 a～b 公尺」「離前牆…」「離地…」），句子沒寫到的
    那一軸沿用要搬的那一區現在的位置。「離○牆」從座標終點那一面起算時反算回座標。"""
    axis = found.axis
    assert axis is not None
    wall, u, v = _box_of(document, moved)
    scheme = Scheme.model_validate(document)
    names = wall_words(scheme)
    room = scheme.scene.room_m
    across_length, along_length = (room.Ly, room.Lx) if axis.along == "x" else (room.Lx, room.Ly)
    spans = {"u": u, "v": v}
    flat, end = wall in ("floor", "ceiling"), wall in axis.end_walls
    printed = re.findall(r"離(\S+?) ([0-9.]+)～([0-9.]+) 公尺", words.split("，就和")[0])
    assert printed, words
    for name, low_text, high_text in printed:
        low, high = float(low_text), float(high_text)
        if name == "地":
            spans["v"] = (low, high)
            continue
        across = name == names[axis.left]
        assert across or name == names[axis.front], words
        from_wall, length = (axis.left, across_length) if across else (axis.front, along_length)
        span = (low, high) if from_wall.endswith("0") else (length - high, length - low)
        along_x = axis.along == "x"
        spans[("v" if across == along_x else "u") if flat else "u"] = span
    return wall, spans["u"], spans["v"]


def _do_the_cut(found: Symmetry, document: Doc, design: Doc, moved: str, stays: str, words: str) -> None:
    """照那一句切法、照網頁真的做的那樣做一遍，再配一次：``moved`` 要配成一對，另一片就在 ``stays`` 原本的位置。"""
    wall, u, v = _typed_box(found, document, moved, words)
    key = moved.partition("@")[2]
    others = [CutBox(id=cast(str, zone["id"]), u_m=_span(zone["u_m"]), v_m=_span(zone["v_m"])) for zone in _wall_zones(document, wall)
              if zone["area"] == "rectangle" and not cast(str, zone["id"]).startswith("auto") and zone["id"] != key]
    size = _box_of(document, wall)
    sent = snap_edges(CutBox(id=key or "new", u_m=u, v_m=v), others, size[1][1], size[2][1])
    cut = cut_wall(document, cast(WallName, wall), [*others, sent])
    after = deepcopy(document)
    cast(dict[str, object], cast(Doc, after["scene"])["surface_zones_by_wall"])[wall] = cut["zones"]
    old = cast(dict[str, dict[str, object]], design["zones"])[wall]
    moved_design = deepcopy(design)
    cast(dict[str, object], moved_design["zones"])[wall] = {
        name: deepcopy(old[source]) for name, source in cast(dict[str, str], cut["inherited"]).items() if source in old}
    again = pair_zones(Scheme.model_validate(after), DesignSettings.model_validate(moved_design), _Check())
    mine = f"{wall}@{sent.id}"
    partners = [({pair.first, pair.second} - {mine}).pop() for pair in again.pairs if mine in (pair.first, pair.second)]
    told = (document["scene"], design, words, sent, again.pairs, [item.summary for item in again.missed])
    assert len(partners) == 1, told
    was, now = _box_of(document, stays), _box_of(after, partners[0])
    assert was[0] == now[0] and all(abs(new - old_edge) <= PAIR_WITHIN_M + 1e-9 for new, old_edge in zip(
        (*now[1], *now[2]), (*was[1], *was[2]), strict=True)), told


# ---- 問題 1（#1213-4）：切法只驗幾何，就承諾「照做會配成一對」----

def test_a_cut_is_not_offered_when_the_two_settings_still_refuse_the_pair() -> None:
    """抓「給切法之前不問設定」：前牆兩區位置只差一點，但 ``a`` 最深設 0.2、``b`` 沒設，引擎開跑前檢查會拒收。
    頁面不准建議先切到同一個位置又不講兩區設定不同；``cuts`` 要是空的、``detail`` 要講得出「最深」。"""
    document = symmetry_document({"x0": [("b", (0.4, 1.5), (0.3, 2.4)), ("a", (2.5, 3.4), (0.3, 2.4))]})
    design = searching({"x0": ["b", "a"]})
    cast(dict[str, dict[str, dict[str, object]]], design["zones"])["x0"]["a"]["max_depth_m"] = 0.2
    scheme = Scheme.model_validate(document)
    settings = DesignSettings.model_validate(design)
    found = plan_symmetry(scheme, settings, plan_search(scheme, settings, GradientRequest(), SETTINGS), SETTINGS)
    item = [item for item in found.missed if item.kind == "position"][0]
    assert found.pairs == (), found.pairs
    assert item.cuts == (), item
    assert "最深" in item.detail, item.detail
    assert "設成一樣" in item.summary + item.detail, (item.summary, item.detail)


def test_same_settings_still_offer_a_cut_that_really_pairs() -> None:
    """控制組：兩區設定一樣時照舊給切法，而且照建議切完重配真的配成一對。"""
    document = symmetry_document({"x0": [("b", (0.4, 1.5), (0.3, 2.4)), ("a", (2.5, 3.4), (0.3, 2.4))]})
    design = searching({"x0": ["b", "a"]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = [item for item in found.missed if item.kind == "position"][0]
    assert item.cuts, item
    words = "把 {second} 切到離左牆 2.50～3.60 公尺，就和 {first} 配成一對"
    assert words in item.cuts, item.cuts
    _do_the_cut(found, document, design, "x0@a", "x0@b", words)


# ---- 問題 2（#1213-5）：試切改到了建議沒叫人改的座標----

def test_every_cut_keeps_the_unprinted_coordinate_and_still_pairs() -> None:
    """抓「試切拿鏡像整個框、改到沒印的座標」：左右牆 ``a`` 下緣 0.300、``b`` 下緣 0.307（差 7 公釐，在容差內所以不印）、
    上緣同 2.2；右牆另有一個下緣 0.500 的框會把 0.307 吸過去。列出來的每一句切法都要照「只改印出來的數字、沒印的照原值」
    去切，切完重配都真的配成一對；修前會給出配不成的切法。"""
    document = symmetry_document({"y0": [("a", (1.0, 3.0), (0.300, 2.2))], "yL": [("b", (1.0, 2.8), (0.307, 2.2)),
                                                                           ("c", (3.2, 3.8), (0.500, 0.800))]})
    design = searching({"y0": ["a"], "yL": ["b"]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = [item for item in found.missed if item.kind == "position"][0]
    assert item.second is not None
    for words in item.cuts:
        moved, stays = (item.second, item.first) if words.startswith("把 {second}") else (item.first, item.second)
        _do_the_cut(found, document, design, moved, stays, words)


# ---- 問題 3（#1213-6）：落單區收到切牆工具辦不到的補畫建議----

def test_a_lone_zone_is_not_told_to_draw_a_zone_the_wall_tool_cannot_cut() -> None:
    """抓「補畫建議不試切」：軸偏 20 公分（y=2.2），前牆只有一塊 0.50–1.50，鏡像位置 2.90–3.90 離牆邊只剩 10 公分、
    會被吸到 4.00（改為搜尋區後仍配不成）。落單那一區的說明不准叫人到 2.90–3.90 補畫，講得出做不到的原因。"""
    document = symmetry_document({"x0": [("e", (0.5, 1.5), (0.3, 2.4))]}, across_shift_m=0.2)
    design = searching({"x0": ["e"]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = [item for item in found.missed if item.kind == "no_zone"][0]
    # 不再承諾「在那裡切出一區…兩區就配成一對」；照實講做不到的原因（被吸邊那類）。
    assert item.summary == "鏡像位置畫不出一樣大的區，各自調", item.summary
    assert "兩區就配成一對" not in item.detail, item.detail
    assert "切不到" in item.detail or "吸" in item.detail, item.detail


def test_a_lone_zone_with_a_drawable_mirror_is_still_told_to_draw() -> None:
    """控制組：軸在正中、鏡像位置畫得出來時照舊給補畫建議。"""
    document = symmetry_document({"x0": [("e", (0.5, 1.5), (0.3, 2.4))]})
    design = searching({"x0": ["e"]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = [item for item in found.missed if item.kind == "no_zone"][0]
    assert "2.50～3.50" in item.detail, item.detail
    assert "切出一區" in item.summary, item.summary


def test_lone_max_length_id_can_suggest_drawing_a_mirror() -> None:
    """原區代號已經用滿長度，這一面也有試切的預設代號，仍可在鏡像位置補畫。"""
    key = "z" * CUT_ID_MAX_CHARS
    document = symmetry_document({"x0": [(key, (0.5, 1.5), (0.3, 2.4)), ("mirror_try", (0.0, 0.5), (0.0, HEIGHT))]})
    design = searching({"x0": [key]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = found.missed[0]
    assert (item.first, item.kind) == (f"x0@{key}", "no_zone"), item
    assert "在那裡切出一區" in item.detail, item.detail


def test_lone_auto_filled_zone_can_suggest_drawing_a_mirror() -> None:
    """左側牆只搜尋自動補滿的區，右側整面牆能畫出同樣的框。"""
    document = symmetry_document({"y0": [("drawn", (1.0, LENGTH), (0.0, HEIGHT))]})
    key = next(cast(str, zone["id"]) for zone in _wall_zones(document, "y0") if cast(str, zone["id"]).startswith(FILL_PREFIX))
    design = searching({"y0": [key]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = found.missed[0]
    assert (item.first, item.kind) == (f"y0@{key}", "no_zone"), item
    assert "在那裡切出一區" in item.detail, item.detail


def test_cuts_do_not_round_the_unprinted_axis_before_snapping() -> None:
    """右牆的下緣保留 0.3149 時會被吸到 0.51，先取到小數第二位卻不會。逐句照做後仍應配成一對。"""
    document = symmetry_document({"y0": [("a", (1.0, 3.0), (0.305, 2.2))],
                                  "yL": [("b", (1.0, 2.8), (0.3149, 2.2)), ("c", (3.2, 3.8), (0.51, 0.8))]})
    design = searching({"y0": ["a"], "yL": ["b"]})
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), _Check())
    item = next(item for item in found.missed if item.kind == "position")
    assert item.second is not None and item.cuts, item
    for words in item.cuts:
        moved, stays = (item.second, item.first) if words.startswith("把 {second}") else (item.first, item.second)
        _do_the_cut(found, document, design, moved, stays, words)


def test_unchecked_near_pair_does_not_claim_that_a_cut_cannot_pair() -> None:
    """位置只差一點，設定暫時核不了時，不列切法，細節保留配對結果的未知。"""
    document = symmetry_document({"x0": [("b", (0.4, 1.5), (0.3, 2.4)), ("a", (2.5, 3.4), (0.3, 2.4))]})
    design = searching({"x0": ["b", "a"]})
    unchecked = Unchecked("這份設定現在開不了搜尋", "這份設定現在開不了搜尋：缺少起跑配置。")
    found = pair_zones(Scheme.model_validate(document), DesignSettings.model_validate(design), lambda _first, _second: unchecked)
    item = next(item for item in found.missed if item.kind == "position")
    assert item.cuts == (), item
    assert all(mark not in item.detail for mark in ("。，", "，。", "。。")), item.detail
    assert "配不成" not in item.detail, item.detail
