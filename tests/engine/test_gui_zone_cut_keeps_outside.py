"""切一面牆不准動到畫的框以外的東西（Astra 再審 #1473 r1-1、r1-2、r2-N1，12-02）。房間是左右對稱考卷那一間假房間，
數字都是考卷自己編的。

切牆會把框外整面重補：新補的一塊跨過切之前兩區時，只認中心那一區，另一半默默換成它的材料、散射係數，或網頁記在
那一區的做法與深度上限。#1272-1 只替「鏡像重切對面」加了檢查，三條漏網的路都還在：
- r1-1：同一面牆上鏡像被拒，退回的單切照樣改框外阻抗（30000→20000）。
- r2-N1：雙牆鏡像只查對面，畫框那一面自己框外的散射係數 0.7→0.1（變成沒寫）。
- r1-2：對面框外材料一樣、只有一區記了「最佳化、最深 0.08 m」，鏡像照跟、那一區的做法跟上限掉了一半。
現在補滿時沿著切之前那幾區的邊切開，邊兩側材料、散射或做法不同就分成兩塊，各自沿用原來那一區。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser

from aosr.gui.zone_edit import CutBox, MirrorChange, ZoneCut, ZoneCutError, cut_mirrored, cut_wall
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_browser import browser as browser

Doc = dict[str, object]
SCATTER = {"value": 0.7, "source": "考卷自己編的"}
CAPPED = {"mode": "search", "max_depth_m": 0.08}


def _zones(document: Doc, wall: str) -> list[Doc]:
    return cast(dict[str, dict[str, list[Doc]]], document["scene"])["surface_zones_by_wall"][wall]


def _set(document: Doc, wall: str, key: str, *, impedance: float | None = None, scattering: bool = False) -> None:
    (zone,) = [zone for zone in _zones(document, wall) if zone.get("id") == key]
    if impedance is not None:
        zone["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": impedance}
    if scattering:
        zone["scattering"] = SCATTER


def _zone_at(zones: list[Doc], u: float, v: float) -> Doc:
    def inside(zone: Doc) -> bool:
        (u0, u1), (v0, v1) = cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])
        return u0 < u < u1 and v0 < v < v1
    (zone,) = [zone for zone in zones if inside(zone)]
    return zone


def _surface(zones: list[Doc], u: float, v: float) -> Doc:
    zone = _zone_at(zones, u, v)
    return {key: zone.get(key) for key in ("material", "scattering")}


def _after(reply: Doc, document: Doc, wall: str) -> list[Doc]:
    walls = cast(dict[str, dict[str, list[Doc]]], reply.get("walls", {}))
    return walls[wall]["zones"] if wall in walls else _zones(document, wall)


def test_a_plain_cut_keeps_the_material_and_scattering_outside_the_box() -> None:
    """根：左牆 y0 先有框 k，框外 auto1（下方整條）20000、auto2（左上）30000 帶散射 0.7。再畫一框跨過兩區的分界：
    修前框左邊補成一整條，只認中心那一區，左上角換成 20000、散射不見。"""
    document = symmetry_document({"y0": [("k", (3.0, 4.0), (1.5, 2.7))]})
    _set(document, "y0", "auto1", impedance=20000.0)
    _set(document, "y0", "auto2", impedance=30000.0, scattering=True)
    probes = ((0.25, 0.5), (0.25, 2.6), (2.0, 2.6), (4.5, 2.0), (3.5, 2.0))
    before = {probe: _surface(_zones(document, "y0"), *probe) for probe in probes}
    cut = cut_wall(document, "y0", [CutBox(id="k", u_m=(3.0, 4.0), v_m=(1.5, 2.7)), CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8))])
    zones = cast(list[Doc], cut["zones"])
    assert {probe: _surface(zones, *probe) for probe in probes} == before


def test_a_refused_mirror_on_the_same_wall_keeps_the_material_outside_the_box() -> None:
    """r1-1：前牆 x0 右邊留框 a，框外 auto1（下方整條）20000、auto2（左邊）30000。左邊再畫一框，鏡像會壓到 a 被拒，
    退回只切左邊那一下：修前框左邊補成一整條，下面那一小段換成 30000。"""
    document = symmetry_document({"x0": [("a", (2.5, 3.6), (0.3, 2.4))]})
    _set(document, "x0", "auto1", impedance=20000.0)
    _set(document, "x0", "auto2", impedance=30000.0)
    probes = ((0.3, 0.15), (0.3, 2.6), (3.8, 0.15), (3.8, 1.0))
    before = {probe: _surface(_zones(document, "x0"), *probe) for probe in probes}
    box = CutBox(id="z1", u_m=(0.6, 1.8), v_m=(0.0, 1.8))
    change = MirrorChange(before=None, after=box)
    reply = cut_mirrored(ZoneCut(scheme=document, wall="x0", boxes=[CutBox(id="a", u_m=(2.5, 3.6), v_m=(0.3, 2.4)), box],
                                 mirror=change), change)
    assert "paired" not in reply or not reply["paired"], reply
    after = _after(reply, document, "x0")
    assert {probe: _surface(after, *probe) for probe in probes} == before


def test_a_mirrored_box_keeps_the_scattering_outside_it_on_its_own_wall() -> None:
    """r2-N1：左牆 y0 留框 k，左上 auto2 帶散射 0.7；右牆整面一區。左牆再畫一框，鏡像到右牆照跟：修前只查右牆，
    左牆自己重補時左上角的散射不見了。"""
    document = symmetry_document({"y0": [("k", (3.0, 4.0), (1.5, 2.7))]})
    _set(document, "y0", "auto2", scattering=True)
    probes = ((0.25, 0.5), (0.25, 2.6), (2.0, 2.6), (3.5, 2.0))
    before = {probe: _surface(_zones(document, "y0"), *probe) for probe in probes}
    box = CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8))
    change = MirrorChange(before=None, after=box)
    reply = cut_mirrored(ZoneCut(scheme=document, wall="y0", boxes=[CutBox(id="k", u_m=(3.0, 4.0), v_m=(1.5, 2.7)), box],
                                 mirror=change), change)
    after = _after(reply, document, "y0")
    assert {probe: _surface(after, *probe) for probe in probes} == before


def test_a_mirrored_box_keeps_the_mode_and_depth_cap_of_the_zones_outside_it() -> None:
    """r1-2：右牆 yL 留框 k，框外三區材料一樣，只有左上 auto2 記了「最佳化、最深 0.08 m」。左牆畫一框鏡像到右牆：
    修前右牆重補，左上角跟下方併成一塊、只認中心那一區，那一角的做法跟上限掉了。網頁切牆時把每一面記的做法一起送來，
    重補照它分塊；回來的 inherited 對到的那一區，做法要跟切之前同一點一樣。"""
    document = symmetry_document({"yL": [("k", (3.0, 4.0), (1.5, 2.7))]})
    settings: dict[str, dict[str, object]] = {"yL": {"auto2": CAPPED}}
    probes = ((0.25, 2.6), (2.0, 2.6), (0.25, 0.5), (4.5, 2.0))
    old = {probe: settings["yL"].get(str(_zone_at(_zones(document, "yL"), *probe)["id"])) for probe in probes}
    box = CutBox(id="z1", u_m=(0.5, 1.3), v_m=(0.0, 1.8))
    change = MirrorChange(before=None, after=box)
    reply = cut_mirrored(ZoneCut(scheme=document, wall="y0", boxes=[box], mirror=change, zone_settings=settings), change)
    walls = cast(dict[str, dict[str, object]], reply["walls"])
    assert reply.get("paired") == "yL@z1", reply
    cut = walls["yL"]
    inherited = cast(dict[str, str], cut["inherited"])
    zones = cast(list[Doc], cut["zones"])
    # 網頁 remapZoneDesign 的同一套：新代號照 inherited 拿舊代號那一份設定。
    new = {probe: settings["yL"].get(inherited[str(_zone_at(zones, *probe)["id"])]) for probe in probes}
    assert new == old


def test_the_page_keeps_the_mode_and_cap_of_a_corner_outside_a_new_box(tmp_path: Path, browser: Browser) -> None:
    """r1-2 在網頁上：前牆 yL 上方中間留框 k（左右置中），框外下方 auto1、左上 auto2、右上 auto3 材料一樣，只有左上
    auto2 記了「最佳化、最深 0.08 m」。左下畫一框、鏡像到右下：修前左邊重補把左上角跟下方併成一塊、認下方那一區，
    左上角的做法跟上限掉了；現在切牆把每一區記的做法一起送，左上角那一塊照舊。"""
    from copy import deepcopy

    from aosr.gui.zone_design import DesignSettings, write_design
    from aosr.reporting.scheme import Scheme
    from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
    from tests.engine.test_gui_browser import _open, _serve
    from tests.engine.test_gui_zone_elevation_browser import _drag, _open_scheme, _write, _zones as _page_zones
    from tests.engine.test_gui_zone_symmetry_browser import _settled
    from tests.engine._input_page_steps import autosave
    from tests.engine._input_step import in_step

    width, height = 5.2, 3.15
    doc = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])
    for face in walls:
        walls[face] = [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0}}]
    walls["yL"] = cast(list[Doc], cut_wall(doc, "yL", [CutBox(id="k", u_m=(2.2, 3.0), v_m=(2.2, height))])["zones"])
    corner = (0.25, 3.0)
    assert _zone_at(walls["yL"], *corner)["id"] == "auto2"
    _write(tmp_path, doc)
    (tmp_path / "designs").mkdir(exist_ok=True)
    write_design(tmp_path, DesignSettings.model_validate({
        "scheme_id": doc["scheme_id"], "schema_version": "aosr.zone_design.v1", "zones": {"yL": {"auto2": CAPPED}}}),
        Scheme.model_validate(doc))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, str(doc["scheme_id"]))
        in_step(page, "#elevation-wall-yL").click()
        _settled(page)
        kept = page.evaluate("structuredClone(zoneDesign.zones.yL.auto2)")
        assert {key: kept[key] for key in CAPPED} == CAPPED, kept
        with page.expect_request("**/api/zone-cut") as sent:
            _drag(page, width, height, (0.55, 0.02), (1.35, 1.8))
        _settled(page)
        assert cast(dict[str, dict[str, Doc]], sent.value.post_data_json)["zone_settings"]["yL"]["auto2"] == kept
        zones = _page_zones(page, "yL")
        assert {str(zone.get("id")) for zone in zones} >= {"z1", "z2"}, "鏡像沒跟著畫"
        key = str(_zone_at(zones, *corner)["id"])
        # 切完表單有改動，自動存檔每秒一次會把做法存進檔案，最佳化材料沒寫清單的照伺服器的意思補成明確清單（#1176）再換上：
        # 那一下有沒有趕在下面這一行之前，看機器快慢（雲端紅過，多出 allowed）。這裡先叫同一支馬上存完，再比補好清單的那一份。
        autosave(page)
        everything = page.evaluate("serverDefaultAllowed()")
        assert everything, "材料庫沒讀全，列不出預設清單"
        assert page.evaluate("key => zoneDesign.zones.yL[key]", key) == {**kept, "allowed": everything}
        assert not watched.page_errors


def test_a_box_near_an_old_boundary_between_two_fill_zones_still_cuts() -> None:
    """Fable 審 #1468 包 5–7 第 1 條（12-02）：兩個自動區的界線（v 1.5）離新框下緣差一點點就貼齊：照切，那一絲照中心認。
    離 10 公分時那一條 v 1.5–1.6（整排 4 m 長）切不出來、照中心認就是把框外 30000 默默換成 20000——逐塊審主線第五步
    Astra 高 H1 把它判成錯：改成拒收、點名那一條（見 test_zone_cut_refuses_outside_change）。"""
    room = symmetry_document({"y0": [("k", (3.0, 4.0), (1.5, 2.7))]})
    _set(room, "y0", "auto1", impedance=20000.0)
    _set(room, "y0", "auto2", impedance=30000.0)
    drawn = CutBox(id="m", u_m=(4.0, 5.0), v_m=(0.0, 0.5))
    _zones(room, "y0")[:] = cast(list[Doc], cut_wall(room, "y0", [drawn])["zones"])   # 刪掉 k、另畫 m：兩個自動區上下相鄰
    with pytest.raises(ZoneCutError, match="v 1.500–1.600"):
        cut_wall(room, "y0", [drawn, CutBox(id="z", u_m=(0.5, 1.3), v_m=(1.6, 2.2))])
    for bottom in (1.5 + 1e-9,):
        cut = cut_wall(room, "y0", [drawn, CutBox(id="z", u_m=(0.5, 1.3), v_m=(bottom, 2.2))])
        zones = cast(list[Doc], cut["zones"])
        assert {str(zone.get("id")) for zone in zones} >= {"m", "z"}, bottom
        assert _surface(zones, 2.0, 0.5)["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": 20000.0}, bottom
        assert _surface(zones, 2.0, 2.5)["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": 30000.0}, bottom
