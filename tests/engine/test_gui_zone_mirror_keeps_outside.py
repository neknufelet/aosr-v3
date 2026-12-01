"""鏡像切牆不准動到對面框外的東西（Astra 補審 #1272 第 1、3 條，12-01）。房間是左右對稱考卷那一間假房間，數字都是考卷自己編的。

第 1 條：對面重切時整面重補框外的區，新補的一塊跨過兩種舊材料只認中心那一種，框外另一半默默換了材料。
第 3 條：重切只帶材料，對面沒動的區散射係數不見了。兩條都拿框外固定的點比切前切後。"""
from __future__ import annotations

from typing import cast

from aosr.gui.zone_edit import CutBox, MirrorChange, ZoneCut, cut_mirrored
from tests.engine._zone_symmetry_room import symmetry_document

Doc = dict[str, object]
SCATTER = {"value": 0.7, "source": "考卷自己編的"}


def _room(materials: dict[str, float], scattering: str | None = None) -> Doc:
    """右牆 yL 先畫一框 k（u 3～4、v 1.5～2.7），框外補滿 auto1（下方整條）、auto2（左上）、auto3（右上）。"""
    document = symmetry_document({"yL": [("k", (3.0, 4.0), (1.5, 2.7))]})
    for zone in _zones(document, "yL"):
        if zone["id"] in materials:
            zone["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": materials[str(zone["id"])]}
        if zone["id"] == scattering:
            zone["scattering"] = SCATTER
    return document


def _zones(document: Doc, wall: str) -> list[Doc]:
    return cast(dict[str, dict[str, list[Doc]]], document["scene"])["surface_zones_by_wall"][wall]


def _at(zones: list[Doc], u: float, v: float) -> Doc:
    def inside(zone: Doc) -> bool:
        (u0, u1), (v0, v1) = cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])
        return u0 < u < u1 and v0 < v < v1
    (zone,) = [zone for zone in zones if inside(zone)]
    return {key: zone.get(key) for key in ("material", "scattering")}


def _draw_on_the_left(document: Doc, box: CutBox) -> Doc:
    change = MirrorChange(before=None, after=box)
    return cut_mirrored(ZoneCut(scheme=document, wall="y0", boxes=[box], mirror=change), change)


# 框外固定的幾個點（u、v 公尺）：左上、中上、右下、k 框裡。
PROBES = ((0.25, 2.6), (2.0, 2.6), (4.5, 0.5), (3.5, 2.0))


def test_a_mirrored_box_does_not_change_the_material_outside_it_on_the_other_wall() -> None:
    document = _room({"auto1": 20000.0, "auto2": 30000.0})
    before = {probe: _at(_zones(document, "yL"), *probe) for probe in PROBES}
    reply = _draw_on_the_left(document, CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8)))
    walls = cast(dict[str, dict[str, list[Doc]]], reply["walls"])
    after = walls.get("yL", {}).get("zones", _zones(document, "yL"))
    assert {probe: _at(after, *probe) for probe in PROBES} == before, "對面框外的材料被重切換掉了"
    if "yL" not in walls:
        assert "框外" in cast(str, reply["message"]) and "y0" in walls


def test_a_mirrored_box_on_a_plain_other_wall_still_follows() -> None:
    """對照組：對面框外只有一種材料，照樣跟著畫（不能為了第 1 條把鏡像整個關掉）。"""
    document = _room({})
    reply = _draw_on_the_left(document, CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8)))
    assert reply.get("paired") == "yL@z1", reply


def test_recutting_the_other_wall_keeps_the_scattering_of_zones_it_did_not_touch() -> None:
    document = _room({}, scattering="k")
    reply = _draw_on_the_left(document, CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8)))
    assert reply.get("paired") == "yL@z1", reply
    zones = cast(dict[str, dict[str, list[Doc]]], reply["walls"])["yL"]["zones"]
    (kept,) = [zone for zone in zones if zone["id"] == "k"]
    (old,) = [zone for zone in _zones(document, "yL") if zone["id"] == "k"]
    assert kept == old, "對面沒動的那一區內容變了（散射係數不見）"
