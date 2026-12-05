"""01 只設空間（老闆 12-01「照你建議搬到02 第一階段就先放空間就好」）：右欄只有房間、初始材質（一面一列＋門窗）與家具；
喇叭、座位、座標輸入、進階、改造前都不在 01（喇叭和座位在 02 設）；圖上的喇叭、椅子淡淡畫、按不到，不畫聆聽區的框；
3D 點一面，初始材質那一列框起來；換一面只換那一面。舊方案的做法指著已經不在的原方案，照開照存。方案是考卷自編的那一間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._input_page_steps import set_room, show_view
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _stored, _write

Doc = dict[str, object]
FACES = ["前牆", "後牆", "左牆", "右牆", "地板", "天花"]


def _walls(root: Path) -> dict[str, list[object]]:
    """存好的方案每一面的材料清單（六面整面固定阻抗時方案檔折成六個數字，這裡攤回一面一區）。"""
    scene = cast(Doc, _stored(root, "schemes")["scene"])
    if "surface_zones_by_wall" in scene:
        return {wall: [zone["material"] for zone in zones] for wall, zones in cast(dict[str, list[Doc]], scene["surface_zones_by_wall"]).items()}
    plain = cast(dict[str, float], scene["impedance_pa_s_per_m_by_wall"])
    return {wall: [{"kind": "constant_impedance", "impedance_pa_s_m": value}] for wall, value in plain.items()}


def test_01_keeps_only_the_room_its_materials_and_furniture(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        side = page.locator("#input-setup")
        for gone in ("喇叭位置", "主位位置", "座標輸入", "進階", "改造前", "牆 4 面"):
            expect(side).not_to_contain_text(gone, use_inner_text=True)
        expect(page.locator("#setup-carriers")).to_be_hidden()
        rows = in_step(page, "#initial-materials .initial-row")
        names = [text.split(" ▸")[0] for text in rows.all_inner_texts()]
        assert names == list(FACES), names  # 門窗 12-05 起自己一頁
        expect(in_step(page, "#fact-furniture")).to_be_visible()
        expect(page.locator(".zoom-views")).to_be_hidden()
        show_view(page, "plan-xy")
        marks = page.locator("#plan-xy g[data-keys]")
        expect(marks.first).to_be_attached()
        assert all(mark.get_attribute("pointer-events") == "none" for mark in marks.all())
        expect(page.locator('#plan-xy rect[stroke="#167997"]')).to_have_count(0)  # 聆聽區那一框
        _assert_quiet(watched)


def test_a_face_clicked_in_3d_frames_its_row(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "room-3d")
        page.evaluate("() => { window.pickedFace = null; addEventListener('room3d-face', (event) => { window.pickedFace = event.detail; }); }")
        canvas = page.locator("#room-3d")
        box = canvas.bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] * 0.6)
        page.wait_for_function("window.pickedFace !== null")
        face = cast(str, page.evaluate("window.pickedFace"))
        expect(page.locator(f'#initial-materials .initial-row[data-group="{face}"]')).to_have_attribute("data-picked", "true")
        expect(page.locator("#initial-materials .initial-row[data-picked]")).to_have_count(1)
        # 拖著轉不算點：框住的那一列不變。
        page.mouse.move(box["x"] + 40, box["y"] + 40)
        page.mouse.down()
        page.mouse.move(box["x"] + 120, box["y"] + 90)
        page.mouse.up()
        expect(page.locator(f'#initial-materials .initial-row[data-group="{face}"]')).to_have_attribute("data-picked", "true")
        _assert_quiet(watched)


def test_one_wall_row_changes_only_that_wall_and_a_missing_original_never_blocks(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    (tmp_path / "designs").mkdir()
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps({"scheme_id": ROOM, "original_scheme_id": "room-gone"}), encoding="utf-8")
    before = _walls(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        left = in_step(page, "#initial-materials .initial-row").filter(has_text="左牆")
        wall = cast(str, left.get_attribute("data-group"))
        left.click()
        page.locator("#initial-materials .initial-pick button[aria-pressed=false]").first.click()
        page.wait_for_function("!inputBusy")
        set_room(page, "Lz", "3.1")
        page.wait_for_function("!pendingRoomResize()")
        _save(page)
        after = _walls(tmp_path)
        assert after[wall] != before[wall]
        for other in set(before) - {wall}:
            assert after[other] == before[other], other
        assert _stored(tmp_path, "designs")["original_scheme_id"] == "room-gone"
        assert "沒有方案" not in page.locator("#messages").inner_text()
        _assert_quiet(watched)


def test_a_lower_room_keeps_the_point_above_the_seat_inside_and_still_saves(tmp_path: Path, browser: Browser) -> None:
    """Astra 審 01 只放空間第 2 條：主位耳高 2.0 m、主位上方那一點 2.1 m，房高 3.2 m 改成 2.05 m。主位放得下不動，上方那一點
    跟著主位平移也留在 2.1 m、跑出天花板；01 看不到座位格子，修前存檔被擋、也沒地方改。改了要收回房間裡（貼天花板也算），照存。"""
    document = _room(ROOM)
    points = cast(list[Doc], cast(Doc, document["receiver_set"])["points"])
    points[0]["position_m"] = [3.0, 3.0, 2.0]
    points[1] |= {"position_m": [3.0, 3.0, 2.1], "direction_relative_to_primary": "up"}
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        set_room(page, "Lz", "2.05")
        page.wait_for_function("!pendingRoomResize()")
        _save(page)
        stored = cast(list[Doc], cast(Doc, _stored(tmp_path, "schemes")["receiver_set"])["points"])
        heights = {cast(str, point["receiver_id"]): cast(list[float], point["position_m"])[2] for point in stored}
        assert heights["main"] == 2.0 and 2.0 < heights["side"] <= 2.05, heights
        _assert_quiet(watched)
