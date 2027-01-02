"""Astra 補審第十一批 #1104 r1-1：自動補滿的那幾塊照「代號 auto 開頭」認，手畫的區代號剛好也是 auto 開頭（例如舊檔或
匯入的 ``autoFelt``）就被當成自動補的：在別處編輯一個框時它被丟掉、重補，自訂材料不見（Astra 重現 810 → 310）。
修：自動補的代號就是補滿產生的那個樣子（``auto`` 接數字，``zone_fill.is_fill_id``），網頁與伺服器同一條；手畫的框只擋
撞那個樣子的代號。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect

from aosr.geometry.zone_fill import is_fill_id
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from tests.engine._surface_zone_cases import NEW, room109_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine._input_step import in_step
from tests.engine.test_gui_zone_elevation_browser import LY, LZ, _cut_by, _drag, _open_scheme, _write, _zones

FELT = {"kind": "constant_impedance", "impedance_pa_s_m": 810.0}


def _with_felt() -> dict[str, object]:
    """x0 畫一個框 felt、存成 810 的材料，再把它改名成 autoFelt（舊檔或匯入的手畫區）。"""
    document = room109_document()
    zones = cast(list[dict[str, object]],
                 cut_wall(document, "x0", [CutBox(id="felt", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])["zones"])
    for zone in zones:
        if zone["id"] == "felt":
            zone["id"], zone["material"] = "autoFelt", FELT
    cast(dict[str, dict[str, object]], document["scene"])[NEW]["x0"] = zones
    return document


def test_only_the_fill_pattern_counts_as_automatically_filled() -> None:
    assert is_fill_id("auto1") and is_fill_id("auto12")
    assert not is_fill_id("autoFelt") and not is_fill_id("auto") and not is_fill_id("auto1a") and not is_fill_id("z1")


def test_editing_another_box_keeps_a_drawn_zone_whose_name_starts_with_auto() -> None:
    """抓在別處加一個框時，手畫的 autoFelt 被當自動補的丟掉重補、810 不見：它照舊在、材料照舊。"""
    document = _with_felt()
    result = cut_wall(document, "x0", [CutBox(id="autoFelt", u_m=(0.0, 1.0), v_m=(0.0, 1.2)),
                                       CutBox(id="trim", u_m=(2.0, 2.5), v_m=(0.0, 0.5))])
    zones = {str(zone["id"]): zone for zone in cast(list[dict[str, object]], result["zones"])}
    assert zones["autoFelt"]["material"] == FELT and zones["autoFelt"]["u_m"] == [0.0, 1.0]
    assert "autoFelt" not in cast(list[str], result["filled_ids"])


def test_the_elevation_page_treats_a_drawn_auto_named_zone_as_drawn(tmp_path: Path, browser: Browser) -> None:
    """抓網頁立面圖把 autoFelt 當自動補的（編輯別的框時不送它、畫成自動補的樣子）：照手畫的框送、照手畫的畫。"""
    _write(tmp_path, _with_felt())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        expect(in_step(page, "#elevation [data-zone-id=autoFelt]")).to_have_class(re.compile(r"\bzone-drawn\b"))
        _drag(page, LY, LZ, (LY / 2, 1.6), (LY / 2 + 0.5, 2.1))
        zones = {str(zone["id"]): zone for zone in _zones(page, "x0")}
        assert zones["autoFelt"]["material"] == FELT and zones["autoFelt"]["u_m"] == [0.0, 1.0], zones


def test_clearing_a_wall_keeps_the_zone_physics_reads_at_the_wall_centre_whatever_the_order() -> None:
    """#1104 r1-3：四區交點正好在牆中心時刪光框回整面，修前照方案順序取第一個碰到的（換個順序整面阻抗就變），也跟物理
    查點（落在交界歸右上那一區）不同。照物理那一條取，順序怎麼排都一樣。"""
    from aosr.geometry.report_surfaces import RectangleZone, rectangle_zone_at
    from tests.engine._surface_zone_cases import ROOM_109, room109_quarters

    document = room109_document()
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 325.0))
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    width, height = ROOM_109["Ly"], ROOM_109["Lz"]
    centre = rectangle_zone_at("x0", (0.0, width / 2, height / 2), [RectangleZone.model_validate(zone) for zone in zones["x0"]])
    found = []
    for order in (list(zones["x0"]), list(reversed(zones["x0"]))):
        zones["x0"] = order
        whole = cast(list[dict[str, object]], cut_wall(document, "x0", [])["zones"])
        assert len(whole) == 1
        found.append(whole[0]["material"])
    assert found == [centre.material.model_dump(mode="json")] * 2, (found, centre.id)


@pytest.mark.parametrize("wall", ["x0", "xL"])
def test_typing_only_the_height_does_not_resnap_the_untouched_sides(tmp_path: Path, browser: Browser, wall: str) -> None:
    """#1104 r1-2：選了框只改高，修前四邊都重新吸附，沒動的右邊被吸到上方別框的左邊（差 0.125，不到最小邊），寬 1 變 0.875。
    只吸這一次改到的邊：寬照舊 1，下緣照舊，高變成填的數字（1.2 改 1.3，離別框的邊還遠，不吸）。xL 是鏡像的那一面
    （畫面左右跟 u 反過來），一樣只動高。"""
    document = room109_document()
    zones = cast(list[dict[str, object]], cut_wall(document, cast(WallName, wall), [
        CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2)), CutBox(id="z2", u_m=(0.875, 1.875), v_m=(1.6, 2.6))])["zones"])
    cast(dict[str, dict[str, object]], document["scene"])[NEW][wall] = zones
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, f"#elevation-wall-{wall}").click()
        in_step(page, "#elevation [data-zone-id=z1] rect").click()
        in_step(page, "#elevation-height").fill("1.3")
        _cut_by(page, "press:Enter")
        z1 = next(zone for zone in _zones(page, wall) if zone["id"] == "z1")
        assert z1["u_m"] == [0.0, 1.0] and z1["v_m"] == [0.0, 1.3], z1
