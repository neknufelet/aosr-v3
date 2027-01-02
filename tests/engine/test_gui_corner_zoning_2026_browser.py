"""#2026 第三棒：03 頁斜牆真瀏覽器考卷（點斜牆、切區、整面一塊、做法、對稱配對、散射、存檔重開），01 改切角與房高、斜牆那一列
換原牆、不再切出斜牆的那一角，加 04 施工清單與施工總表斜牆那幾列。

示範房在 ``_corner_zoning_2026_room``（前牆兩角各切 0.9 公尺、左右牆散射 0.35／0.55，考卷自編，不是客戶資料）。
畫面上 B 是右前斜牆、F 是左前斜牆；F 照左右鏡射畫（畫面左邊是左牆那一端）。四種視窗大小都考：主控台與頁面零錯誤、
沒有橫向捲軸、文字不互相壓到、看得到的字沒有程式代號；材料面板只有中段一條捲軸（#2025 第 5 項同一把尺）。

04 那一題的結果是同一份貼棉方案只注入低頻能量走完整條管線（``test_stage_two_plan_room._run``，同一次 pytest 算一次）；
讀回要雙精度，走正式網頁行程（``real_server``）。結果頁自己送的那一次開算原牆在這裡攔下回 409（不真的開算）。
設 ``AOSR_SHOTS_DIR`` 就把每一種大小、每一個狀態截一張圖放那裡（驗收時親眼看用）；沒設不截。
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr import runtime
from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.scoring.scheme import Scheme
from tests.engine._construction_gui_server import real_server
from tests.engine._corner_zoning_2026_room import (TREATED, WHOLE, ZONED, corner_design, document, treated_document, write_demo,
                                                   write_preview, zoned_document)
from tests.engine._input_page_steps import set_room, wait_autosaved, wait_settled
from tests.engine._input_step import in_step, show_setup_tab
from tests.engine._zone_material_steps import open_more, pick_fixed_row
from tests.engine._zone_view import flat_context
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_browser import _serve
from tests.engine.test_gui_zone_cut_link_browser import _cut_done
from tests.engine.test_gui_zone_03_polish_2025_browser import _PANEL_ROOM, ALSO_SHOT, SIZES, _shot
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _settled
from tests.engine.test_stage_two_plan_room import _run

Doc = dict[str, object]
ODD = "demo-corner-odd"
VPR = "vpr_steel1mm_melamine100_fraunhofer_fit"
WOOL = "glass_wool_48k_50mm"
RUN_ID = "c" * 32
FACE_TABS = ["A 前牆", "B 右前斜牆", "C 右牆", "D 後牆", "E 左牆", "F 左前斜牆", "G 地板", "H 天花"]
# 03 頁 SVG 裡兩段字的外框互相壓到超過 1 px（字、牆名、尺寸、區號都算）。
_OVERLAP = """() => { const boxes = [...document.querySelectorAll('#zone-page svg text')].filter(n => n.textContent.trim())
    .map(n => ({t: n.textContent.trim(), r: n.getBoundingClientRect()})).filter(b => b.r.width > 0);
  const hits = [];
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) { const a = boxes[i].r, c = boxes[j].r;
    if (Math.min(a.right, c.right) - Math.max(a.left, c.left) > 1 && Math.min(a.bottom, c.bottom) - Math.max(a.top, c.top) > 1)
      hits.push([boxes[i].t, boxes[j].t]); }
  return hits; }"""
# 看得到的字裡不能有的程式代號（角名、自動補滿的區代號、整面一區的鍵、外框牆名）。
_CODES = """() => { const text = document.getElementById('zone-page').innerText;
  return ['front_', 'back_', 'auto1', 'whole_wall', '@', 'x0', 'xL', 'y0', 'yL', 'corner'].filter(code => text.includes(code)); }"""
_WIDE = """() => [document.documentElement, document.getElementById('zone-page'),
    ...document.querySelectorAll('#zone-page .zv-mapwrap, #zone-page .zv-side')]
  .filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.id || node.className)"""
_LABELS = "() => [...document.querySelectorAll('#zone-face-map text')].map(n => n.textContent.trim()).filter(Boolean)"
_TABS = "() => [...document.querySelectorAll('#zone-mini-plan button[data-face]')].map(n => n.textContent.trim())"
_CORNER_ZONES = "() => JSON.stringify(scheme.scene.plan.corner_zones ?? null)"
# 這一面每一區在畫面上的左緣（px）與寬：看切出來那一條畫在斜牆哪一邊。
_RECTS = """() => Object.fromEntries([...document.querySelectorAll('#zone-face-map .zv-zone')].map(group => {
    const r = group.querySelector('rect.zv-fill').getBoundingClientRect(); return [group.dataset.zone, [r.left, r.width]]; }))"""


@contextmanager
def _corner_page(tmp_path: Path, browser: Browser, width: int = 1280, height: int = 800, name: str = WHOLE,
                 extra: tuple[Doc, ...] = (), zones_page: bool = True) -> Iterator[Page]:
    """示範房（加 ``extra`` 那幾份）寫進暫存資料夾、這一種大小打開 ``name`` 的 03 貼什麼（``zones_page`` 是假就停在 01）；
    收尾時瀏覽器沒有錯誤。"""
    write_demo(tmp_path)
    for doc in extra:
        (tmp_path / "schemes" / f"{doc['scheme_id']}.json").write_text(Scheme.model_validate(doc).model_dump_json(), encoding="utf-8")
    context = flat_context(browser, width, height)
    errors: list[str] = []
    try:
        with _serve(tmp_path) as base:
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            page.goto(base)
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            _open_scheme(page, name)
            if zones_page:
                in_step(page, "#zone-page-open").click()
                _settled(page)
            yield page
            page.close()
    finally:
        context.close()
    assert errors == [], errors


def _tidy(page: Page, where: str) -> None:
    """文字不互相壓到、沒有程式代號、沒有橫向捲軸。"""
    size = page.viewport_size
    assert page.evaluate(_OVERLAP) == [], f"{size} {where} 有字壓到別的字"
    assert page.evaluate(_CODES) == [], f"{size} {where} 看得到程式代號"
    assert page.evaluate(_WIDE) == [], f"{size} {where} 有橫向捲軸"


def _face(page: Page, corner: str) -> None:
    page.locator(f"#zone-tab-{corner}").click()
    _settled(page)


def _drag(page: Page, corner: str, start: tuple[float, float], end: tuple[float, float]) -> int:
    """在這一面斜牆的切區編輯器從 ``start`` 拖到 ``end``（畫面座標換成公尺：左下角是 0、往右往上量），再按「先切下來」（#2112）。"""
    _face(page, corner)
    page.locator("#zone-tab-cut").click()
    _settled(page)
    page.evaluate("document.activeElement?.blur()")
    page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
    frame = page.locator("#elevation-frame").bounding_box()
    assert frame is not None
    width, height = cast(list[float], page.evaluate(f"window.elevationGeometry.wallSize('{corner}')"))

    def pixel(point: tuple[float, float]) -> tuple[float, float]:
        return frame["x"] + point[0] / width * frame["width"], frame["y"] + (1 - point[1] / height) * frame["height"]

    page.mouse.move(*pixel(start))
    page.mouse.down()
    page.mouse.move(*pixel(end), steps=6)
    page.mouse.up()
    expect(page.locator("#cut-title")).to_have_text("這一塊用哪種材料？")
    with page.expect_response("**/api/corner-zone-cut") as response:
        page.locator("#cut-land").click()
    _cut_done(page)
    _settled(page)
    return response.value.status


def _zones(page: Page) -> dict[str, list[tuple[str, list[float], list[float]]]]:
    raw = cast(dict[str, list[dict[str, object]]] | None, json.loads(page.evaluate(_CORNER_ZONES)))
    return {corner: [(cast(str, z["id"]), [round(n, 4) for n in cast(list[float], z["u_m"])],
                      [round(n, 4) for n in cast(list[float], z["v_m"])]) for z in cells] for corner, cells in (raw or {}).items()}


def _expected(doc: Doc) -> dict[str, list[tuple[str, list[float], list[float]]]]:
    plan = cast(dict[str, dict[str, list[dict[str, object]]]], cast(dict[str, object], doc["scene"])["plan"])
    return {corner: [(cast(str, z["id"]), [round(n, 4) for n in cast(list[float], z["u_m"])],
                      [round(n, 4) for n in cast(list[float], z["v_m"])]) for z in cells]
            for corner, cells in plan["corner_zones"].items()}


def _open_zone(page: Page, corner: str, zone: str) -> None:
    """點這一面斜牆上那一區（點左上角那一小塊，區號徽章蓋著正中間）。"""
    _face(page, corner)
    page.locator(f"#zone-face-map .zv-zone[data-wall={corner}][data-zone={zone}]").click(position={"x": 6, "y": 6})
    expect(page.locator("#zone-panel")).to_be_visible()
    _settled(page)


# ---- 斜牆點得到、名字白話、版面不擠 ----

@pytest.mark.parametrize(("width", "height"), SIZES)
def test_corner_faces_open_with_a_letter_and_a_plain_name(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """兩面斜牆跟六面一樣有字母與白話名（B 右前斜牆、F 左前斜牆），點得進去、不是唯讀：切區與選整面都按得到；
    兩旁標著接哪兩面牆（F 照鏡射畫，左邊是左牆）。整頁與每一面都不擠、不露代號。"""
    with _corner_page(tmp_path, browser, width, height) as page:
        assert page.evaluate(_TABS) == FACE_TABS
        assert [page.locator(f"#zone-tab-{key}").inner_text().strip() for key in ("all", "flat", "cut")] == ["全部", "展開圖", "切區"]
        _tidy(page, "總覽")
        _shot(page, "03-corner-overview")
        for corner, labels in (("front_right", ["B-1", "B右前斜牆", "1.27 m", "2.8", "◂ A 前牆", "C 右牆 ▸"]),
                               ("front_left", ["F-1", "F左前斜牆", "1.27 m", "2.8", "◂ E 左牆", "A 前牆 ▸"])):
            _face(page, corner)
            assert page.evaluate(_LABELS) == labels
            expect(page.locator("#zone-tab-cut")).to_be_enabled()
            expect(page.locator(f"#zone-whole-{corner}")).to_be_enabled()
            _tidy(page, corner)
            _shot(page, f"03-corner-face-{corner}")


# ---- 切區：橫切兩邊一起畫、整面一塊、直切的方向、寬度不一樣 ----

def test_a_low_cut_on_B_is_drawn_on_F_too_and_one_piece_puts_B_back(tmp_path: Path, browser: Browser) -> None:
    """B 從地面拉一條橫框到 1.2 公尺：B、F 都切成上下兩區（座標同示範房那一份），一句話講兩面各切幾區；
    再按 B 的「整面一塊」：B 回到一區蓋滿整面、留一句可以復原（同直牆的清掉這一面：只清這一面，F 不動）。"""
    with _corner_page(tmp_path, browser) as page:
        width = 1.2728
        assert _drag(page, "front_right", (0.01, 0.01), (width - 0.01, 1.2)) == 200
        expect(page.locator("#cut-title")).to_have_text("切好 2 塊：B-1、F-1")
        assert _zones(page) == _expected(zoned_document())
        _tidy(page, "切完")
        _shot(page, "03-corner-cut-horizontal", ALSO_SHOT)
        with page.expect_response("**/api/corner-zone-cut"):
            page.locator("#cut-whole").click()
        _cut_done(page)
        _settled(page)
        assert _zones(page) == {"front_right": [("auto1", [0.0, width], [0.0, 2.8])],
                                "front_left": _expected(zoned_document())["front_left"]}
        expect(page.locator("#cut-undo")).to_be_enabled()  # 留一顆「復原」
        _tidy(page, "整面一塊")


def test_a_strip_at_the_left_of_F_runs_toward_the_left_wall_and_lands_on_the_same_side_of_B(tmp_path: Path,
                                                                                               browser: Browser) -> None:
    """F 畫面左邊（左牆那一端）拉一條 0.4 公尺的直條：存成從前牆量起 0.87–1.27（靠左牆那一頭）；B 鏡射成同一段，
    畫在 B 的右邊（右牆那一端）。"""
    with _corner_page(tmp_path, browser, 1440, 900) as page:
        assert _drag(page, "front_left", (0.01, 0.01), (0.4, 2.79)) == 200
        strip = [("z1", [0.8728, 1.2728], [0.0, 2.8]), ("auto1", [0.0, 0.8728], [0.0, 2.8])]
        assert _zones(page) == {"front_left": strip, "front_right": strip}
        page.locator("#zone-tab-cut").click()
        _settled(page)
        left = cast(dict[str, list[float]], page.evaluate(_RECTS))
        assert left["z1"][0] < left["auto1"][0] and left["z1"][1] < left["auto1"][1]
        _shot(page, "03-corner-cut-vertical-F", ((1280, 800),))
        _face(page, "front_right")
        right = cast(dict[str, list[float]], page.evaluate(_RECTS))
        assert right["z1"][0] > right["auto1"][0]
        _tidy(page, "直切")
        _shot(page, "03-corner-cut-vertical-B", ((1280, 800),))


def test_corners_of_different_widths_cut_one_side_and_say_why_in_one_line(tmp_path: Path, browser: Browser) -> None:
    """後面兩角一個切 0.6、一個切 0.9：開著兩邊一起畫也只切畫的那一面，講一句白話（不露代號）。"""
    odd = document(ends="back", scheme_id=ODD)
    cast(dict[str, object], cast(dict[str, object], odd["scene"])["plan"])["back_left"] = {"along_end_m": 0.6, "along_side_m": 0.6}
    with _corner_page(tmp_path, browser, name=ODD, extra=(odd,)) as page:
        assert _drag(page, "back_right", (0.01, 0.01), (0.6, 2.79)) == 200
        expect(page.locator("#cut-why")).to_contain_text("左後斜牆跟這一面寬度不一樣，只切了右後斜牆")
        assert list(_zones(page)) == ["back_right"]
        _tidy(page, "寬度不一樣")


# ---- 每一區的做法、散射、對稱、存檔重開 ----

@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_corner_zone_panel_fits_and_names_the_side_wall_scattering(tmp_path: Path, browser: Browser,
                                                                       width: int, height: int) -> None:
    """斜牆那一區的材料面板：散射照那一側的側牆講數字（右邊 0.55、左邊 0.35，不是產品預設 0.1）；面板只有中段一條捲軸、
    沒有橫向捲軸，材料清單一打開就看得到（#2025 第 5 項同一把尺）。"""
    with _corner_page(tmp_path, browser, width, height, name=ZONED) as page:
        for corner, zone, words in (("front_right", "z1", "散射 0.55（跟右牆一樣）"), ("front_left", "auto1", "散射 0.35（跟左牆一樣）")):
            _open_zone(page, corner, zone)
            # 沒設過的區照直牆一樣先是「不貼」；材料清單（#2025 量的那一格）在交給搜尋才出來。
            page.locator("#zone-panel-mode-search").check()
            _settled(page)
            expect(page.locator("#zone-panel-scattering")).to_contain_text(words)
            assert "0.1" not in page.locator("#zone-panel-scattering").inner_text()
            found = cast(dict[str, object], page.evaluate(_PANEL_ROOM))
            assert found["wide"] == [], f"{width}x{height} {corner} 有橫向捲軸：{found}"
            assert found["scrolling"] == ["zv-panel-body"], f"{width}x{height} {corner} 捲軸不只面板中段一條：{found}"
            assert cast(int, found["body"]) >= 0.25 * height, f"{width}x{height} {corner} 面板中段被擠扁：{found}"
            assert cast(float, found["listTop"]) <= cast(int, found["body"]) - 60, f"{width}x{height} {corner} 清單看不到：{found}"
            _tidy(page, f"{corner} 面板")
            _shot(page, f"03-corner-panel-{corner}")
            page.locator("#zone-panel-cancel").click()
            _settled(page)


def _design_file(folder: Path, name: str) -> dict[str, dict[str, dict[str, object]]]:
    design = json.loads((folder / "designs" / f"{name}.json").read_text(encoding="utf-8"))
    return {wall: zones for wall, zones in cast(dict[str, dict[str, dict[str, object]]], design["zones"]).items() if "_" in wall}


def _set_modes(page: Page) -> None:
    """B-1 固定 VPR、B-2 交給搜尋（最深 160 mm、背後換一層）——對稱開著，F 跟著；再關掉對稱，F-1 改固定玻璃棉、F-2 不貼。"""
    _open_zone(page, "front_right", "z1")
    pick_fixed_row(page, VPR)
    _apply(page)
    _open_zone(page, "front_right", "auto1")
    page.locator("#zone-panel-mode-search").check()
    page.locator("#zone-panel-depth").fill("160")
    _settled(page)
    backing = cast(list[str], page.evaluate("[...document.querySelectorAll('#zone-panel-backing-pick option')].map(o => o.value)"))
    open_more(page)
    page.locator("#zone-panel-backing-pick").select_option(backing[1])
    _settled(page)
    _apply(page)
    expect(page.locator("#zone-result")).to_contain_text("左前斜牆、右前斜牆一起調")
    _tidy(page, "對稱配對")
    _shot(page, "03-corner-symmetry", ((1280, 800),))
    page.locator("#zone-symmetry-off").click()
    _settled(page)
    _open_zone(page, "front_left", "z1")
    pick_fixed_row(page, WOOL)
    _apply(page)
    _open_zone(page, "front_left", "auto1")
    page.locator("#zone-panel-mode-keep_original").check()
    _settled(page)
    _apply(page)


def test_each_corner_zone_takes_its_own_treatment_and_comes_back_after_a_reload(tmp_path: Path, browser: Browser) -> None:
    """每一區自己的做法：固定（VPR、玻璃棉）、不貼、交給搜尋（深度上限、背後一層）；對稱開著時 B 設什麼 F 跟著、
    兩區配成一對；關掉後 F 各設各的。存檔後設計設定與方案照設的寫，重新整理再打開一模一樣。"""
    with _corner_page(tmp_path, browser, 1440, 900, name=ZONED) as page:
        _set_modes(page)
        page.wait_for_function("!window.zonePageHasEdits()", timeout=20_000)
        saved = _design_file(tmp_path, ZONED)
        assert {corner: {zone: item["mode"] for zone, item in zones.items()} for corner, zones in saved.items()} == {
            "front_right": {"z1": "fixed", "auto1": "search"}, "front_left": {"z1": "fixed", "auto1": "keep_original"}}
        assert saved["front_right"]["auto1"]["max_depth_m"] == pytest.approx(0.16)
        assert saved["front_right"]["auto1"].get("backing_entry")
        cells = json.loads((tmp_path / "schemes" / f"{ZONED}.json").read_text(encoding="utf-8"))["scene"]["plan"]["corner_zones"]
        layers = {corner: [layer["kind"] for layer in cells[corner][0]["material"].get("layers", [])] for corner in cells}
        assert "board" in layers["front_right"] and layers["front_left"] == ["porous"], layers
        before = json.loads(page.evaluate("JSON.stringify(zoneDesign)"))
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _open_scheme(page, ZONED)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        assert json.loads(page.evaluate("JSON.stringify(zoneDesign)")) == before
        _open_zone(page, "front_right", "auto1")
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        expect(page.locator("#zone-panel-depth")).to_have_value("160")
        _shot(page, "03-corner-panel-reloaded")


def test_an_untouched_whole_corner_says_the_side_wall_scattering_and_only_a_real_choice_cuts_it(tmp_path: Path,
                                                                                                 browser: Browser) -> None:
    """沒動過的整面斜牆按「選整面」：面板講側牆的散射；不改就套用，方案一個字都不變、也不算改過；選了固定材料才變成
    一區蓋滿整面（01 的初始原牆那一格照舊空著）。"""
    with _corner_page(tmp_path, browser) as page:
        before = page.evaluate("JSON.stringify(scheme)")
        _face(page, "front_right")
        page.locator("#zone-whole-front_right").click()
        _settled(page)
        expect(page.locator("#zone-panel-scattering")).to_contain_text("散射 0.55（跟右牆一樣）")
        _apply(page)
        assert page.evaluate("JSON.stringify(scheme)") == before
        assert page.evaluate("window.zonePageHasEdits()") is False
        page.locator("#zone-whole-front_right").click()
        _settled(page)
        pick_fixed_row(page, WOOL)
        _apply(page)
        zones = _zones(page)
        assert zones["front_right"] == [("auto1", [0.0, 1.2728], [0.0, 2.8])]
        assert page.evaluate("scheme.scene.plan.corner_materials ?? null") is None
        _tidy(page, "整面貼棉")


# ---- 01 改切角、房高、斜牆那一列換原牆；不再切出斜牆的那一角 ----

def _input_settled(page: Page, ready: str = "true") -> None:
    """01 改完一格：``ready``（頁面上的一句判斷）成立了、斜牆分區縮放那一趟與房高那一趟都回來、頁面靜下來。"""
    page.wait_for_function(ready)
    page.wait_for_function("!window.pendingRoomResize?.()")
    wait_settled(page)


def _chamfer(page: Page, key: str, value: str, ready: str = "true") -> None:
    """01 平面那一列切角兩格都填 ``value``（一樣＝固定），離開那一格。"""
    for kind in ("min", "max"):
        page.locator(f"#plan-{key}-{kind}").fill(value)
    page.locator(f"#plan-{key}-max").blur()
    _input_settled(page, ready)


def _materials(page: Page, corner: str) -> list[object]:
    return cast(list[object], json.loads(page.evaluate(
        f"JSON.stringify((scheme.scene.plan.corner_zones?.{corner} ?? []).map(z => z.material))")))


def test_the_01_chamfer_height_and_corner_row_carry_the_corner_zones_along(tmp_path: Path, browser: Browser) -> None:
    """01 改切角：兩角分區照比例縮到新的斜牆寬（0.9 → 0.6，寬 0.85 m）；改房高：上下兩區照比例縮到 3 m；01 材質分頁
    換前右斜牆那一列：那一角每一區的原牆跟著換、另一角不動，初始原牆那一格（corner_materials）照舊空著。"""
    narrow, low, top = round(0.6 * 2 ** 0.5, 4), round(1.2 * 3 / 2.8, 4), 3.0
    with _corner_page(tmp_path, browser, 1440, 900, name=ZONED, zones_page=False) as page:
        show_setup_tab(page, "room")
        _chamfer(page, "front-end", "0.6")
        _chamfer(page, "front-side", "0.6", f"Math.abs(scheme.scene.plan.corner_zones.front_left[0].u_m[1] - {narrow}) < 1e-4")
        assert _zones(page) == {corner: [("z1", [0.0, narrow], [0.0, 1.2]), ("auto1", [0.0, narrow], [1.2, 2.8])]
                                for corner in ("front_right", "front_left")}
        set_room(page, "Lz", "3")
        _input_settled(page, f"Math.abs(scheme.scene.plan.corner_zones.front_right[1].v_m[1] - {top}) < 1e-4")
        assert _zones(page) == {corner: [("z1", [0.0, narrow], [0.0, low]), ("auto1", [0.0, narrow], [low, top])]
                                for corner in ("front_right", "front_left")}
        show_setup_tab(page, "materials")
        before, other = _materials(page, "front_right"), _materials(page, "front_left")
        row = in_step(page, '#initial-materials .initial-row[data-group="front_right"]')
        row.click()
        page.locator("#initial-materials .initial-pick button").filter(has_text="平滑混凝土（未上漆）").click()
        expect(row).to_contain_text("平滑混凝土（未上漆）")
        _input_settled(page)
        after = _materials(page, "front_right")
        assert len(after) == 2 and after[0] == after[1] and after[0] != before[0]
        assert _materials(page, "front_left") == other
        expect(in_step(page, '#initial-materials .initial-row[data-group="front_left"]')).to_contain_text("一般硬牆面")
        assert page.evaluate("scheme.scene.plan.corner_materials ?? null") is None
        _shot(page, "01-corner-row-zoned")


@pytest.mark.parametrize("how", ["no-chamfer", "rectangle"])
def test_a_corner_that_is_no_longer_cut_drops_its_zones_and_their_treatments(tmp_path: Path, browser: Browser,
                                                                             how: str) -> None:
    """兩角切角改成 0（講一句哪幾面的分區拿掉了），或平面改回長方形：斜牆分區與 03 設的做法一起拿掉，直牆的做法留著；
    存檔後檔案裡也沒有，重新整理再打開不吵。"""
    (tmp_path / "designs").mkdir()
    design = corner_design(scheme_id=ZONED)
    cast(dict[str, object], design["zones"])["x0"] = {"whole_wall": {"mode": "keep_original"}}
    write_design(tmp_path, DesignSettings.model_validate(design), Scheme.model_validate(zoned_document()))
    gone = "!scheme.scene.plan?.corner_zones"
    with _corner_page(tmp_path, browser, 1440, 900, name=ZONED, zones_page=False) as page:
        show_setup_tab(page, "room")
        if how == "no-chamfer":
            _chamfer(page, "front-end", "0", gone)
            expect(page.locator("#messages")).to_contain_text("右前斜牆、左前斜牆不再切出斜牆，那一面的分區拿掉了")
            _chamfer(page, "front-side", "0")
        else:
            page.locator("#room-box").click()
            _input_settled(page, gone)
        assert sorted(cast(list[str], page.evaluate("Object.keys(zoneDesign.zones)"))) == ["x0"]
        wait_autosaved(page)
        page.wait_for_function("!window.zonePageHasEdits?.()", timeout=30_000)
        stored = json.loads((tmp_path / "designs" / f"{ZONED}.json").read_text(encoding="utf-8"))
        assert sorted(stored["zones"]) == ["x0"]
        scene = json.loads((tmp_path / "schemes" / f"{ZONED}.json").read_text(encoding="utf-8"))["scene"]
        assert "corner_zones" not in (scene.get("plan") or {})
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _open_scheme(page, ZONED)
        _input_settled(page)
        assert page.evaluate(gone) is True
        expect(page.locator("#messages")).not_to_contain_text("拿掉")


# ---- 04 施工清單 ----

@cache
def _result_text() -> str:
    """貼棉那一份（兩角下面那一區）只注入低頻能量走完整條管線的結果原文（同一次 pytest 算一次）。"""
    scheme = Scheme.model_validate(treated_document(scheme_id=TREATED))
    with runtime.double_precision():
        return _run(scheme, load_capabilities(config_path("capabilities.toml"))).model_dump_json()


def test_the_build_list_has_one_row_for_the_treated_corner_zones(tmp_path: Path, browser: Browser) -> None:
    """04 結果頁：總覽講貼了 2 塊；施工那一頁一個做法一行，兩面斜牆下面那一區併在同一行（3.1 m²），小 3D 塗在兩面斜牆；
    施工總表每一面斜牆的每一區各一列，位置照沿斜牆與高度講。"""
    write_preview(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / f"{RUN_ID}.json").write_text(_result_text(), encoding="utf-8")
    context = flat_context(browser, 1280, 800)
    errors: list[str] = []
    try:
        with real_server(tmp_path) as base:
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))

            def held(route: Route) -> None:
                route.fulfill(status=409, content_type="application/json", body="{}")

            page.route(f"**/api/results/{RUN_ID}/zones/baseline", held)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
            expect(page.locator("#result-overview")).to_contain_text("貼 2 塊　3.1 m²", timeout=120_000)
            page.locator("button[role=tab][data-tab=build]").click()
            rows = page.locator("#build-list tr")
            expect(rows).to_have_count(2)
            assert rows.nth(1).inner_text().split("\t")[-2:] == ["左前斜牆、右前斜牆", "3.1 m²"]
            patches = page.locator("#result-room polygon.rs-patch[data-wall]")
            expect(patches).to_have_count(2)
            assert sorted(patches.evaluate_all("ps => ps.map(p => p.dataset.wall)")) == ["front_left", "front_right"]
            _shot(page, "04-build-list-corners", ALSO_SHOT)
            page.locator("#build-more").click()
            expect(page.locator("#zone-result")).to_be_visible()
            cells = cast(list[list[str]], page.locator("#zone-result tr").evaluate_all(
                "rows => rows.map(r => [...r.cells].map(c => c.innerText.trim().split('\\n')[0]))"))
            low, high = "沿斜牆 0.00–1.27、高度 0.00–1.20", "沿斜牆 0.00–1.27、高度 1.20–2.80"
            assert [row[:3] for row in cells if row and "斜牆" in row[0]] == [
                ["左前斜牆", "z1", low], ["左前斜牆", "auto1", high], ["右前斜牆", "z1", low], ["右前斜牆", "auto1", high]]
            page.locator("#zone-result tr").filter(has_text="左前斜牆").first.evaluate(
                "row => { row.style.scrollMarginTop = '120px'; row.scrollIntoView({block: 'start'}); }")  # 頂列蓋著上面那一段
            _shot(page, "04-zone-table-corners")
            page.locator("button[data-view=plan]").click()
            expect(page.locator("#result-view-plan")).to_be_visible()
            _shot(page, "04-build-list-corners-plan")
            page.close()
    finally:
        context.close()
    assert errors == [], errors
