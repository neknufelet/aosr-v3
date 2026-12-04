"""縮小一個框，框外沒碰到的地方不准默默換材料或做法（逐塊審主線第五步 Astra 高 H1）。

4 × 3 m 的牆左上畫一個寬 2 m、底邊 2 m、頂邊貼天花的框；底下自動區阻抗 12000、右上自動區 15000。框底邊改到 2.1 m：
右側 u 2～4、v 2～2.1 那 0.2 m² 在新舊兩個框外面，修前從 15000 變成 12000（補滿時離新邊不到最小邊的舊分界不切，
再照中心認整塊）。只差做法（最佳化、最深 0.17 m）時一樣默默掉。修後這一刀拒收，點名那一塊、標出位置；
舊分界兩邊一樣的照切。數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.gui.zone_edit import CutBox, ZoneCutError, cut_wall

Doc = dict[str, object]


def _material(value: float) -> Doc:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def _room() -> Doc:
    return {"scene": {"room_m": {"Lx": 6, "Ly": 4, "Lz": 3},
                      "surface_zones_by_wall": {"x0": [{"area": "whole_wall", "material": _material(12000.0)}]}}}


def _zones(document: Doc) -> list[Doc]:
    return cast(dict[str, dict[str, list[Doc]]], document["scene"])["surface_zones_by_wall"]["x0"]


def _cut(document: Doc, bottom: float, settings: dict[str, dict[str, object]] | None = None) -> list[Doc]:
    box = CutBox(id="z1", u_m=(0.0, 2.0), v_m=(bottom, 3.0))
    return cast(list[Doc], cut_wall(document, "x0", [box], {"x0": settings} if settings else None)["zones"])


def _upper_right(zones: list[Doc]) -> Doc:
    def inside(zone: Doc) -> bool:
        (u0, u1), (v0, v1) = cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])
        return u0 < 3.0 < u1 and v0 < 2.05 < v1
    return next(zone for zone in zones if inside(zone))


def _first_cut() -> tuple[Doc, str]:
    document = _room()
    _zones(document)[:] = _cut(document, 2.0)
    zone = _upper_right(_zones(document))
    return document, str(zone["id"])


def test_moving_a_box_edge_does_not_change_the_material_outside_both_boxes() -> None:
    document, upper = _first_cut()
    _upper_right(_zones(document))["material"] = _material(15000.0)
    with pytest.raises(ZoneCutError, match="框外 u 2.000–4.000、v 2.000–2.100") as caught:
        _cut(document, 2.1)
    assert upper in str(caught.value)
    (marked,) = caught.value.outside
    assert caught.value.thin == (), "框外會被換掉的那一塊不是窄條：鏡像那一邊不准把它當成放不下（第五步複審 M6）"
    assert marked.u_m == pytest.approx((2.0, 4.0)) and marked.v_m == pytest.approx((2.0, 2.1))


def test_a_lost_search_setting_outside_the_box_is_refused_too() -> None:
    document, upper = _first_cut()
    with pytest.raises(ZoneCutError, match="框外"):
        _cut(document, 2.1, {upper: {"mode": "search", "max_depth_m": 0.17}})


def test_the_same_material_on_both_sides_of_the_old_boundary_still_cuts() -> None:
    """控制組：舊分界兩邊材料與做法都一樣，框外沒有東西被換掉，照切。"""
    document, _ = _first_cut()
    zones = _cut(document, 2.1)
    assert _upper_right(zones)["material"] == _material(12000.0)
