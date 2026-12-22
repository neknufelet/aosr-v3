"""#2025 PR #2029 第一輪唯讀審查擋下的四項（擋項 1–4），房間與材料都是考卷自編。

1. 使用者自建的實測表，底構造剛好跟型錄表面一樣是「1 mm 空氣＋剛背」：沒有選料紀錄時按「不貼」照舊看不出原牆、做法不改
   （修前只看底構造的樣子就當成內建型錄表面，把使用者貼的那一張表改記成用初始材質；後端那一半在 test_zone_modes_default_origin_2025）。
2. 前牆兩支喇叭擺到靠牆邊（4 m 牆，中心 0.35／3.65 m）：喇叭名字不壓「地板」兩個字、兩支喇叭的名字也不互壓；箱子與聲學中心照真實位置不動。
3. 已選框：產品預設那三種玻璃棉、選 5 種、選 10 種，一打開面板照樣整筆看得到材料，只有面板中段一條捲軸、沒有東西超出面板；
   標籤多時收成一行，按「看全部」整排列出、照樣能點標籤跳到那一列、拿掉；說明字距寬一點（雲端字型比本機寬的情形）照樣達標。
4. 背後存的是看不出厚度的那兩種（型錄表面、固定阻抗）又設了最深：不再寫算不出來的「前面最多 N mm」，存的那一筆照樣選著、開跑照樣擋。"""
from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.materials.library import FixedEntry, catalog_entries, dump_user_library
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._zone_03_polish_room import NAME, ROOM, SPEAKER_Z_M, library_entries, polish_design, polish_document, write_polish_room
from tests.engine._zone_view import flat_context
from tests.engine.test_gui_browser import _serve, browser as browser
from tests.engine.test_gui_zone_03_polish_2025_browser import (_SPEAKERS, _TWO_FRAMES, _WHOLE_ENTRIES, ENTRIES_AT, SIZES, _open_panel,
                                                                 _speaker_room, entry_whole_after_scroll)
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_material_pick_browser import _TEXT_STYLES
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _settled

Doc = dict[str, object]
# 一打開面板整筆要看得到幾筆（指揮 2026-12-20 定的是 1／2／3／3）。#2099 過渡期三種窄的照同一份實測值、1920 照舊至少 3 筆，並加考捲一下就有整筆。
WANTED = {**ENTRIES_AT, 1920: 3}
# 天花那一區的預設清單（zone_modes.js 的 defaultAllowed("ceiling")，逐項同序；考卷在頁面上再核一次）。
THREE_WOOLS = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
# 多選：三種玻璃棉，再加名字長、說明也長的固定成品（都是內建材料）。
MANY = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "fabric_pet_a_gap100", "fabric_pet_b_gap100",
        "perforated_gypsum_8_18r_backed_gw30_ceiling", "perforated_0p8mm_d10_gw24k_50mm", "mpp_t1mm_d0p5_gap50",
        "mpp_t0p5mm_d0p5_gap50", "slotted_gypsum_b6_backed_gap65"]


@contextmanager
def _room(tmp_path: Path, browser: Browser, width: int = 1280, height: int = 800, *, document: Doc | None = None,
          design: Doc | None = None, extra: tuple[FixedEntry, ...] = ()) -> Iterator[Page]:
    """示範房（可換方案、做法、多幾筆自編材料）寫進暫存資料夾，這一種大小打開 03 貼什麼；收尾時瀏覽器沒有錯誤。"""
    write_polish_room(tmp_path, document=document)
    if design is not None:
        (tmp_path / "designs" / f"{NAME}.json").write_text(json.dumps(design, ensure_ascii=False), encoding="utf-8")
    if extra:
        (tmp_path / "materials.json").write_text(dump_user_library((*library_entries(), *extra)), encoding="utf-8")
    context = flat_context(browser, width, height)
    errors: list[str] = []
    try:
        with _serve(tmp_path) as base:
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            page.goto(base)
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            _open_scheme(page, NAME)
            in_step(page, "#zone-page-open").click()
            _settled(page)
            yield page
            page.close()
    finally:
        context.close()
    assert errors == [], errors


def _resize(page: Page, width: int, height: int) -> None:
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate(_TWO_FRAMES)


def _zones(document: Doc) -> dict[str, list[Doc]]:
    return cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])


def _zone(document: Doc, wall: str, key: str) -> Doc:
    return next(zone for zone in _zones(document)[wall] if zone.get("id") == key)


# ---- 擋項 1：自建實測表的底構造跟型錄表面同一個樣子 ----
_OWN_TABLE = FixedEntry.model_validate({
    "kind": "fixed", "id": "own_catalog_shaped", "label": "自己量的硬面（考卷自編）", "provenance": "measured", "source": "考卷自編",
    "material": {"kind": "measured_impedance", "source_and_conditions": "考卷自編：125、250 Hz 兩點，表外補值",
                 "points": [{"frequency_hz": 125.0, "real_pa_s_m": 1430.0}, {"frequency_hz": 250.0, "real_pa_s_m": 1230.0}],
                 "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [{"kind": "air", "thickness_m": 0.001}]}}})


def test_your_own_catalog_shaped_table_keeps_its_fixed_zones(tmp_path: Path, browser: Browser) -> None:
    """左右牆那兩塊直接貼自建實測表（舊檔：做法指定材料、沒記選料代號）；選一塊（對稱連動兩塊）按「不貼」套用：
    兩塊照舊是指定材料、材料是那一張表，說看不出原牆。修前兩塊改成「沒圈，用初始材質」，使用者貼的表被當成空房原牆。"""
    document, design = copy.deepcopy(polish_document()), copy.deepcopy(polish_design())
    material = _OWN_TABLE.surface_material().model_dump(mode="json")
    for wall in ("y0", "yL"):
        _zone(document, wall, "z1")["material"] = material
        cast(dict[str, object], design["zones"])[wall] = {"z1": {"mode": "fixed"}}
    with _room(tmp_path, browser, document=document, design=design, extra=(_OWN_TABLE,)) as page:
        _open_panel(page, "y0/z1")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", re.compile(r"\byL/z1\b"))
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        for wall in ("y0", "yL"):
            mode, now = page.evaluate("""wall => [zoneSetting(wall, 'z1').mode,
                scheme.scene.surface_zones_by_wall[wall].find(zone => zone.id === 'z1').material]""", wall)
            assert (mode, now) == ("fixed", material), (wall, mode, now)
        expect(page.locator("#zone-page-note")).to_contain_text("看不出")


def test_a_catalog_copy_with_a_longer_note_keeps_its_fixed_zones(tmp_path: Path, browser: Browser) -> None:
    """第二輪審查：左右牆那兩塊貼的是材料庫裡自建的平滑混凝土複本（39 點、1 mm 空氣＋剛背；舊檔，做法指定材料、沒記選料代號），
    之後材料庫那一筆只在量測說明補一句。選一塊按「不貼」套用：兩塊照舊是指定材料、材料連說明都照方案存的，說看不出原牆。
    修前連說明一起比、比不到，兩塊改成「沒圈，用初始材質」。"""
    stock = next(entry for entry in catalog_entries() if entry.id == "concrete_smooth")
    saved = FixedEntry.model_validate({**stock.model_dump(mode="json"), "id": "own_concrete_noted",
                                       "label": "補了出處的平滑混凝土（考卷自編）", "provenance": "measured", "source": "考卷自編"})
    material = saved.surface_material().model_dump(mode="json")
    table = saved.model_dump(mode="json")
    table["material"]["source_and_conditions"] += "（資料來源補註）"
    noted = FixedEntry.model_validate(table)
    assert len(material["points"]) == 39 and noted.surface_material().model_dump(mode="json") != material
    document, design = copy.deepcopy(polish_document()), copy.deepcopy(polish_design())
    for wall in ("y0", "yL"):
        _zone(document, wall, "z1")["material"] = material
        cast(dict[str, object], design["zones"])[wall] = {"z1": {"mode": "fixed"}}
    with _room(tmp_path, browser, document=document, design=design, extra=(noted,)) as page:
        _open_panel(page, "y0/z1")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", re.compile(r"\byL/z1\b"))
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        for wall in ("y0", "yL"):
            mode, now = page.evaluate("""wall => [zoneSetting(wall, 'z1').mode,
                scheme.scene.surface_zones_by_wall[wall].find(zone => zone.id === 'z1').material]""", wall)
            assert (mode, now) == ("fixed", material), (wall, mode, now)
        expect(page.locator("#zone-page-note")).to_contain_text("看不出")


# ---- 擋項 2：前牆喇叭名字不壓「地板」、不互壓 ----
# 前牆每一支喇叭的名字字框，跟那一面所有其他字（含另一支喇叭的名字）交集的面積（px²）；一個都不准有。
_NAME_HITS = """face => { const host = document.querySelector(`#zone-page [data-face='${face}']`), r = node => node.getBoundingClientRect();
    const names = [...host.querySelectorAll('g.mp-speaker text')], others = [...host.querySelectorAll('text')].filter(node => !names.includes(node));
    const area = (a, b) => Math.max(0, Math.min(r(a).right, r(b).right) - Math.max(r(a).left, r(b).left))
        * Math.max(0, Math.min(r(a).bottom, r(b).bottom) - Math.max(r(a).top, r(b).top));
    const hits = [];
    names.forEach((name, index) => { for (const other of [...others, ...names.slice(index + 1)]) {
        const shared = area(name, other); if (shared > 0) hits.push([name.textContent, other.textContent, Math.round(shared * 100) / 100]); } });
    return {names: names.map(node => node.textContent), floor: others.filter(node => node.textContent === '地板').length, hits}; }"""
# 喇叭中心擺在哪（公尺，沿 4 m 前牆從左量）：靠牆邊那一種是審查重現的；靠中間那一種是對照（修前就沒壓到）。
_PLACES = {"edge": (0.35, 3.65), "close": (1.86, 2.14)}
# 每一支喇叭聲學中心那一點（圓心）與箱子的位置（px）。
_CENTRES = """face => [...document.querySelectorAll(`#zone-page [data-face='${face}'] g.mp-speaker`)].map(group => {
    const dot = group.querySelector('.zv-spk-centre'), box = group.querySelector('rect.zv-spk-box'), num = (node, key) => Number(node.getAttribute(key));
    return {cx: num(dot, 'cx'), cy: num(dot, 'cy'), mid: num(box, 'x') + num(box, 'width') / 2}; })"""


@pytest.mark.parametrize("place", list(_PLACES))
def test_front_speaker_names_clear_the_floor_word(tmp_path: Path, browser: Browser, place: str) -> None:
    """展開圖與單看前牆、面板開關、四種大小：喇叭名字跟「地板」、跟另一支喇叭的名字交集都是 0；箱子照真實寬度、
    聲學中心照方案的位置與高度、箱子對著它（只挪字，不挪箱子）。修前靠牆邊那一種，展開圖 8 種狀態「右」都壓到「地板」（交集 5.7×8.0～9.8×12 px）。"""
    document = _speaker_room("bookshelf_on_stand")
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    for key, along in zip(("left", "right"), _PLACES[place], strict=True):
        speakers[key]["y"] = along
    with _room(tmp_path, browser, 1120, 760, document=document) as page:
        for tab in ("flat", "x0"):
            page.locator(f"#zone-tab-{tab}").click()
            _settled(page)
            for panel in (False, True):
                if panel:
                    _open_panel(page, "x0/z1")
                for width, height in SIZES:
                    _resize(page, width, height)
                    where = f"{place} {tab} {'面板開' if panel else '面板關'} {width}x{height}"
                    found = cast(dict[str, object], page.evaluate(_NAME_HITS, "x0"))
                    assert sorted(cast(list[str], found["names"])) == ["右", "左"] and found["floor"] == 1, f"{where}：{found}"
                    assert found["hits"] == [], f"{where} 喇叭名字壓到別的字：{found}"
                    boxes = cast(list[dict[str, object]], page.evaluate(_SPEAKERS, "x0"))
                    assert len(boxes) == 2, f"{where}：{boxes}"
                    frame = cast(dict[str, float], boxes[0]["frame"])
                    spans = [(cast(float, box["x"]), cast(float, box["width"])) for box in boxes]
                    across = sorted((left + wide / 2 - frame["x"]) / frame["width"] * 4.0 for left, wide in spans)
                    assert across == pytest.approx(sorted(_PLACES[place]), abs=0.005), f"{where} 箱子不在方案的位置：{boxes}"
                    assert [wide / frame["width"] * 4.0 for _, wide in spans] == pytest.approx([0.21, 0.21], abs=0.002), f"{where}：{boxes}"
                    dots = cast(list[dict[str, float]], page.evaluate(_CENTRES, "x0"))
                    floor = frame["y"] + frame["height"]
                    spots = sorted((dot["cx"] - frame["x"]) / frame["width"] * 4.0 for dot in dots)
                    assert spots == pytest.approx(sorted(_PLACES[place]), abs=0.005), f"{where} 聲學中心不在方案的位置：{dots}"
                    # 畫出來的座標只到小數一位（圓心 25.8、箱子中線 25.75），差 0.1 px 以內算對著。
                    assert all(dot["mid"] == pytest.approx(dot["cx"], abs=0.1) for dot in dots), f"{where} 箱子沒對著聲學中心：{dots}"
                    heights = [(floor - dot["cy"]) / frame["height"] * ROOM["Lz"] for dot in dots]
                    assert heights == pytest.approx([SPEAKER_Z_M, SPEAKER_Z_M], abs=0.02), f"{where} 聲學中心高度不對：{dots}"
                if panel:
                    page.locator("#zone-panel-cancel").click()
                    _settled(page)


# ---- 擋項 3：已選框不佔掉清單的位置、不另捲 ----
# 右欄裡會上下捲的（內容比框高、可以捲或藏起來切掉的）、面板裡超出左右緣的、整頁橫向捲的，
# 以及面板裡左右截掉或可以橫捲的格子（overflow 不是 visible、內容比框寬；收起一行截一半字、沒有捲軸的橫捲格子都算）。
_ROOMY = """() => { const side = document.querySelector('#zone-page .zv-side'), panel = document.getElementById('zone-panel').getBoundingClientRect();
    const tall = node => ['auto', 'scroll', 'hidden'].includes(getComputedStyle(node).overflowY) && node.scrollHeight > node.clientHeight + 1;
    const wide = [document.documentElement, document.getElementById('zone-page'), ...document.querySelectorAll('#zone-page .zv-mapwrap, #zone-page .zv-side')]
        .filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.id || node.className);
    const clipped = [...document.querySelectorAll('#zone-panel *')].filter(node => { const r = node.getBoundingClientRect();
        return r.width && r.height && (r.right > panel.right + 1 || r.left < panel.left - 1); }).map(node => node.id || node.className);
    const sideways = [...document.querySelectorAll('#zone-panel, #zone-panel *')]
        .filter(node => getComputedStyle(node).overflowX !== 'visible' && node.scrollWidth > node.clientWidth + 1).map(node => node.id || node.className);
    const picked = document.getElementById('zone-panel-picked');
    return {scrolling: [side, ...side.querySelectorAll('*')].filter(tall).map(node => node.id || node.className), wide, clipped, sideways,
            picked: picked ? Math.round(picked.getBoundingClientRect().height) : null}; }"""


def _small_text(page: Page) -> list[dict[str, object]]:
    rows = cast(list[dict[str, object]], page.locator("#zone-panel").evaluate(_TEXT_STYLES))
    return [row for row in rows if cast(float, row["size"]) < 13 or cast(float, row["contrast"]) < 4.5]


def _laid_out(page: Page) -> None:
    """等頁面排到最後的樣子再量：底下結果列那一行「這份切法第一次挑…」（替身，#zone-surrogate）晚一點才出現，出現後結果列變高、
    面板中段跟著變矮（1280 寬從 407 px 變 380 px）；先量會量到比使用者看到的多一筆。"""
    page.wait_for_function("document.querySelector('#zone-surrogate') !== null", timeout=15000)
    page.evaluate(_TWO_FRAMES)


def _roomy(page: Page, where: str, width: int, *, fonts: bool = True) -> dict[str, object]:
    """一打開面板：中段沒捲過、整筆看得到的筆數達標、只有面板中段會捲、沒有東西超出面板、面板裡沒有左右截掉或橫捲的格子、
    沒有整頁橫捲、面板字不小於 13 px。"""
    _laid_out(page)
    whole = cast(dict[str, object], page.evaluate(_WHOLE_ENTRIES))
    room = cast(dict[str, object], page.evaluate(_ROOMY))
    found = {**whole, **room}
    assert found["top"] == 0, f"{where} 一打開中段就捲過了：{found}"
    assert set(cast(list[str], found["scrolling"])) <= {"zv-panel-body"}, f"{where} 捲軸不只面板中段一條：{found}"
    assert found["clipped"] == [] and found["wide"] == [], f"{where} 有東西超出面板或整頁橫捲：{found}"
    assert found["sideways"] == [], f"{where} 面板裡有左右截掉或橫捲的格子：{found}"
    wanted = min(WANTED[width], cast(int, found["listed"]))
    assert cast(int, found["whole"]) >= wanted, f"{where} 一打開只看得到 {found['whole']} 筆材料（要 {wanted} 筆）：{found}"
    entry_whole_after_scroll(page, where)
    if fonts:
        assert _small_text(page) == [], f"{where} 面板裡有小於 13 px 或對比不足的字：{_small_text(page)}"
    return found


def _ceiling_design(allowed: list[str]) -> Doc:
    design = copy.deepcopy(polish_design())
    cast(dict[str, dict[str, object]], design["zones"])["ceiling"]["z1"] = {"mode": "search", "allowed": allowed}
    return design


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_default_three_wools_leave_room_for_the_list(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """天花那一區存的是產品預設那三種玻璃棉（跟 defaultAllowed("ceiling") 逐項同序）：一打開面板整筆看得到的筆數達標。
    修前已選框的標籤折成兩行、把第一筆往下推 21 px：1120 看到 0 筆、1280 看到 1 筆。"""
    with _room(tmp_path, browser, width, height, design=_ceiling_design(THREE_WOOLS)) as page:
        assert page.evaluate("defaultAllowed('ceiling')") == THREE_WOOLS
        _open_panel(page, "ceiling/z1")
        assert page.evaluate("zoneSetting('ceiling', 'z1').allowed") == THREE_WOOLS
        _roomy(page, f"預設三種棉 {width}x{height}", width)


def test_checking_the_third_wool_and_reopening_leaves_room_for_the_list(tmp_path: Path, browser: Browser) -> None:
    """照使用者的按法：示範房天花原本勾兩種棉，再勾 96K、套用，重新打開：四種大小一打開都達標（審查重現的那一條路）。"""
    with _room(tmp_path, browser, 1120, 760) as page:
        _open_panel(page, "ceiling/z1")
        page.locator("#zone-panel-pick-glass_wool_96k").click()
        _settled(page)
        _apply(page)
        assert sorted(page.evaluate("zoneSetting('ceiling', 'z1').allowed")) == sorted(THREE_WOOLS)
        for width, height in SIZES:
            _resize(page, width, height)
            _open_panel(page, "ceiling/z1")
            _roomy(page, f"勾第三種棉再打開 {width}x{height}", width)
            page.locator("#zone-panel-cancel").click()
            _settled(page)


def test_checking_the_third_flashes_the_folded_count(tmp_path: Path, browser: Browser) -> None:
    """示範房天花勾兩種棉，再勾 96K：已選框收成一行、剛勾的標籤收在裡面看不到，改由數量那一格閃一下（同標籤那一種閃法）；
    清單上那一列不閃（同 test_new_check_flashes_the_summary_tag）。"""
    with _room(tmp_path, browser, 1120, 760) as page:
        _open_panel(page, "ceiling/z1")
        # 同一個瀏覽器工作內勾選再讀動畫，慢機器也不會在閃完後才取樣。
        found = page.locator("#zone-panel-pick-glass_wool_96k").evaluate("""pick => { pick.click();
            const count = document.querySelector('#zone-panel-picked strong'), line = document.getElementById('zone-panel-picked-tags');
            return {count: count.textContent, flash: getComputedStyle(count).animationName, folded: line.hidden,
                    row: getComputedStyle(document.getElementById('zone-panel-row-glass_wool_96k')).animationName}; }""")
        assert found["count"] == "這一區已選 3 種" and found["folded"] is True, found
        assert found["flash"] != "none" and found["row"] == "none", found


@pytest.mark.parametrize("count", [5, 10])
def test_many_picks_leave_room_and_never_scroll_inside_the_summary(tmp_path: Path, browser: Browser, count: int) -> None:
    """選 5 種、10 種（名字很長的固定成品也在內）：四種大小一打開都達標，已選框不另捲。
    修前標籤那一格自己會捲（5 種時 1120 寬內容 141 px、框 128 px），10 種時四種大小只看得到 0、0、2、4 筆。"""
    with _room(tmp_path, browser, 1120, 760, design=_ceiling_design([*MANY[:count], "none"])) as page:
        for width, height in SIZES:
            _resize(page, width, height)
            _open_panel(page, "ceiling/z1")
            found = _roomy(page, f"選 {count} 種 {width}x{height}", width)
            expect(page.locator("#zone-panel-picked .mp-tag")).to_have_count(count)
            assert cast(int, found["picked"]) <= 40, f"選 {count} 種 {width}x{height} 已選框沒收成一行：{found}"
            page.locator("#zone-panel-cancel").click()
            _settled(page)


# 已選框收起來時：標籤那一格不畫（display:none），裡面的鈕一個都不在 Tab 順序裡（拿不到焦點）。
_FOLDED = """() => { const line = document.getElementById('zone-panel-picked-tags'), buttons = [...line.querySelectorAll('button')];
    const reachable = buttons.filter(button => { button.focus(); return document.activeElement === button; }).length;
    document.activeElement?.blur();
    return {shown: getComputedStyle(line).display !== 'none', buttons: buttons.length, reachable}; }"""
# 那一列正中那一點最上面是不是它自己（沒被別的東西蓋住）。
_ON_TOP = """id => { const row = document.getElementById(id), r = row.getBoundingClientRect();
    return row.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)); }"""


def test_the_folded_summary_opens_to_every_tag_that_still_jumps_and_removes(tmp_path: Path, browser: Browser) -> None:
    """選 10 種、1120 寬：已選框收成一行（數量、看全部、⋯；標籤收起來、拿不到焦點。修前 10 個標籤疊成好幾行、另捲）；
    按「看全部」每一個標籤都看得到、名字完整，
    點標籤跳到清單上那一列（那一列看得到、沒被展開的已選框蓋住），按 ✕ 拿掉；整排列出時也不另捲，只有面板中段捲；按「收起」又收成一行。"""
    names = {"fabric_pet_b_gap100": "PET（聚酯）織布 B＋100 mm 空腔", "mpp_t1mm_d0p5_gap50": "微孔板 1 mm 厚、孔 0.5 mm＋50 mm 空腔"}
    with _room(tmp_path, browser, 1120, 760, design=_ceiling_design([*MANY, "none"])) as page:
        _open_panel(page, "ceiling/z1")
        _laid_out(page)
        summary = page.locator("#zone-panel-picked")
        assert cast(int, cast(dict[str, object], page.evaluate(_ROOMY))["picked"]) <= 40, page.evaluate(_ROOMY)
        assert page.evaluate(_FOLDED) == {"shown": False, "buttons": 20, "reachable": 0}, page.evaluate(_FOLDED)
        expect(summary.locator("strong")).to_have_text("這一區已選 10 種")
        more = page.locator("#zone-panel-picked-more")
        expect(more).to_have_attribute("aria-expanded", "false")
        more.click()
        expect(more).to_have_attribute("aria-expanded", "true")
        tags = summary.locator(".mp-tag")
        expect(tags).to_have_count(10)
        for index in range(10):
            expect(tags.nth(index)).to_be_visible()
        room = cast(dict[str, object], page.evaluate(_ROOMY))
        assert set(cast(list[str], room["scrolling"])) <= {"zv-panel-body"} and room["clipped"] == [] and room["sideways"] == [], room
        assert _small_text(page) == [], _small_text(page)
        summary.locator(".mp-tag button:first-child").filter(has_text=names["fabric_pet_b_gap100"]).click()
        expect(page.locator("#zone-panel-pick-fabric_pet_b_gap100")).to_be_focused()
        page.evaluate(_TWO_FRAMES)
        # 面板裡的已選框不黏在中段頂上（zone_overview.css，#2010）；黏著的話展開 10 種約 280 px，跳到的那一列（捲到正中）會被蓋住。
        assert page.evaluate(_ON_TOP, "zone-panel-pick-fabric_pet_b_gap100"), "跳到的那一列被蓋住了（展開的已選框黏在中段頂上）"
        summary.get_by_role("button", name=f"拿掉 {names['mpp_t1mm_d0p5_gap50']}", exact=True).click()
        _settled(page)
        expect(tags).to_have_count(9)
        expect(summary.locator("strong")).to_have_text("這一區已選 9 種")
        expect(more).to_have_attribute("aria-expanded", "true")
        assert not any(text.startswith(names["mpp_t1mm_d0p5_gap50"]) for text in tags.all_text_contents()), tags.all_text_contents()
        more.click()
        expect(more).to_have_attribute("aria-expanded", "false")
        assert page.evaluate(_FOLDED) == {"shown": False, "buttons": 18, "reachable": 0}, page.evaluate(_FOLDED)
        assert cast(int, cast(dict[str, object], page.evaluate(_ROOMY))["picked"]) <= 40


# 面板裡所有的字字距寬 0.5 px（雲端字型比本機寬的情形；審查重現時只寬說明，1280 第一筆說明多折一行、第二筆底超出 4 px）。
# 全部的字都寬：指定材料那一份排得下幾筆是名字折行與構造鈕擠不擠決定的，只寬說明壓不到它。
_WIDER = "#zone-panel *{letter-spacing:0.5px !important}"
# 指定材料那一份清單：每一筆（單選鈕那一列）上下都在中段裡才算整筆。
_WHOLE_FIXED = """() => { const b = document.querySelector('#zone-panel .zv-panel-body').getBoundingClientRect();
    const rows = [...document.querySelectorAll('#zone-panel-material details.mp-group[open] > .mp-fixed-row')]
        .map(row => row.getBoundingClientRect()).filter(r => r.height);
    return {whole: rows.filter(r => r.top >= b.top - 0.5 && r.bottom <= b.bottom + 0.5).length, listed: rows.length}; }"""


@pytest.mark.parametrize(("width", "height"), SIZES[:2])
def test_both_methods_keep_their_entries_when_the_words_run_wider(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """餘裕夠不夠：面板裡的字字距寬 0.5 px 時，牆面與天花、最佳化材料與指定材料，一打開整筆看得到的筆數照樣達標
    （1120 至少 1 筆、1280 至少 2 筆）。修前 1280 最佳化材料只剩 1 筆；指定材料 A-1 第二筆底下只剩 1 px。"""
    with _room(tmp_path, browser, width, height) as page:
        page.add_style_tag(content=_WIDER)
        for zone in ("x0/z1", "ceiling/z1"):
            _open_panel(page, zone)
            # 字級另由別題核（這一題只量排不排得下；修前 A-1 那一行「前面最多 149 mm」就是 12.5 px，見擋項 4 那一題）。
            _roomy(page, f"字距寬 最佳化材料 {zone} {width}x{height}", width, fonts=False)
            page.locator("#zone-panel-mode-fixed").check()
            _settled(page)
            _laid_out(page)
            fixed = cast(dict[str, int], page.evaluate(_WHOLE_FIXED))
            assert fixed["whole"] >= min(WANTED[width], fixed["listed"]), f"字距寬 指定材料 {zone} {width}x{height}：{fixed}"
            page.locator("#zone-panel-cancel").click()
            _settled(page)


# ---- 擋項 4：看不出厚度的舊底層不寫「前面最多 N mm」 ----
_CONSTANT = FixedEntry.model_validate({"kind": "fixed", "id": "own_constant_backing", "label": "合成固定阻抗（考卷自編）",
                                       "provenance": "measured", "source": "考卷自編",
                                       "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5432.1}})


def _constant_backed() -> tuple[Doc, Doc]:
    """左後的 D-1（xL/z1）背後存的是一筆自編固定阻抗、最深 150 mm（舊網頁准選的；只有阻抗、沒有厚度）。"""
    document, design = copy.deepcopy(polish_document()), copy.deepcopy(polish_design())
    _zone(document, "xL", "z1")["material"] = _CONSTANT.surface_material().model_dump(mode="json")
    zones = cast(dict[str, dict[str, dict[str, object]]], design["zones"])
    zones["xL"]["z1"] = {**zones["xL"]["z1"], "backing_entry": _CONSTANT.id}
    return document, design


@pytest.mark.parametrize("backing", ["catalog", "constant"])
def test_a_saved_backing_of_unknown_thickness_prints_no_front_depth(tmp_path: Path, browser: Browser, backing: str) -> None:
    """背後存著平滑混凝土（型錄表面）或固定阻抗、最深 150 mm：不寫「前面最多 149 mm」「前面最多 150 mm」這種算不出來的數，
    改講背後厚度不明；改成 200 mm 也一樣。存的那一筆照樣選著，「開始挑材料」照樣擋（伺服器同一條：厚度不明不給前面上限）。"""
    document, design = _constant_backed() if backing == "constant" else (None, None)
    zone, entry = ("xL/z1", _CONSTANT.id) if backing == "constant" else ("x0/z1", "concrete_smooth")
    extra = (_CONSTANT,) if backing == "constant" else ()
    # 伺服器擋開跑的那一句（zone_limits.backing_problems）：型錄表面「不知道施工多厚」、固定阻抗「只有阻抗、沒有厚度」。
    words = "只有阻抗、沒有厚度" if backing == "constant" else "不知道施工多厚"
    with _room(tmp_path, browser, document=document, design=design, extra=extra) as page:
        expect(page.locator("#zone-page-search")).to_be_disabled()
        expect(page.locator("#zone-page-blocked")).to_contain_text(words)
        _open_panel(page, zone)
        expect(page.locator("#zone-panel-backing-pick")).to_have_value(entry)
        room = page.locator("#zone-panel-front-room")
        for depth in ("", "200"):
            if depth:
                page.locator("#zone-panel-depth").fill(depth)
                _settled(page)
            expect(room).to_have_text("背後厚度不明，算不出前面能放多深")
            assert not re.search(r"\d\s*mm", room.inner_text()), room.inner_text()
            assert _small_text(page) == [], _small_text(page)
        page.locator("#zone-panel-cancel").click()
        _settled(page)
        expect(page.locator("#zone-page-search")).to_be_disabled()
        expect(page.locator("#zone-page-blocked")).to_contain_text(words)
