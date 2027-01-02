"""03 貼什麼介面與錯誤文案修整（#2025，7 項打包）。示範房 8 面（後面兩個切角）、多區、前牆兩支喇叭、空房預設一般硬牆面，
房間與材料都是考卷自編（:mod:`tests.engine._zone_03_polish_room`，預覽伺服器用同一份）。

1. 前牆立面的喇叭照方案的箱寬、箱高與聲學中心高畫（修前一律 30 px 寬、從中心拉到地板的虛線框）；沒設喇叭照代表書架、虛線。
2. 「全部」與 A–H 每一面都在右欄上半的小俯視圖裡、不溢出；展開圖、切區、尺寸表不跟它們混排（#2099；修前 8 面混排成三排、面名折成兩行）。
3. 空房預設的一般硬牆面按「不貼」就放回原牆，不說看不出原牆（後端那一半在 test_zone_modes_default_origin_2025）。
4. 同一句原因的好幾區（跨牆也算）合成一行「A-1、A-2、D-1：…」；套用成功、只是留著不改的說明不用擋開跑的紅字顏色。
5. 四種視窗大小：右欄自己不捲、只有材料面板中段一個捲軸；中段夠高，材料清單一打開就在中段裡看得到。
6. 背後那一格講白話（先墊固定底層、選填；預設直接貼原牆），下拉不列看不出施工多厚的型錄表面與固定阻抗。
7. 「目前最佳化材料」是狀態字、不是按鈕的樣子，跟「存成我的材料組」隔開不擠。

設 ``AOSR_SHOTS_DIR`` 就把每一種大小、每一個狀態截一張圖放那裡（驗收時親眼看用）；沒設不截。"""
from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import builtin_entries, catalog_stand_in, fixed_surface
from tests.engine._zone_material_steps import open_more
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._zone_03_polish_room import BACKED, NAME, PASTED, ROOM, SPEAKER_Z_M, library_entries, polish_document, write_polish_room
from tests.engine._zone_view import flat_context
from tests.engine.test_gui_browser import _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _settled

SIZES = [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)]
TOOLS = ("zone-tab-flat", "zone-tab-cut", "zone-page-close")
FACES = ["全部", "A 前牆", "B 右牆", "C 右後斜牆", "D 後牆", "E 左後斜牆", "F 左牆", "G 地板", "H 天花"]


# 只跑一種大小的題目，截圖另外補這一種（驗收要 1280×800 與 1440×900 各一張）：截完換回原本的大小再往下考。
ALSO_SHOT = ((1440, 900),)
# 換大小之後等兩個畫面影格，版面排好了再截。
_TWO_FRAMES = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"


def _shot(page: Page, name: str, also: tuple[tuple[int, int], ...] = ()) -> None:
    """截目前大小一張（檔名後面接寬x高）；``also`` 再換成那幾種大小各截一張，最後換回來。"""
    folder = os.environ.get("AOSR_SHOTS_DIR")
    if not folder:
        return
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    size = page.viewport_size
    assert size is not None
    page.screenshot(path=str(out / f"{name}-{size['width']}x{size['height']}.png"))
    for width, height in also:
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate(_TWO_FRAMES)
        page.screenshot(path=str(out / f"{name}-{width}x{height}.png"))
    if also:
        page.set_viewport_size(size)
        page.evaluate(_TWO_FRAMES)


@contextmanager
def _zone_page(tmp_path: Path, browser: Browser, width: int = 1280, height: int = 800, *,
               document: dict[str, object] | None = None) -> Iterator[Page]:
    """示範房寫進暫存資料夾、這一種大小打開 03 貼什麼（展開圖）；收尾時瀏覽器沒有錯誤。"""
    write_polish_room(tmp_path, document=document)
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


def _open_panel(page: Page, zone: str) -> None:
    page.evaluate(f"window.openZoneOverview('{zone}')")
    expect(page.locator("#zone-panel")).to_be_visible()
    _settled(page)


# ---- 第 1 項：前牆立面的喇叭照箱體真實比例 ----
# 那一面的牆框、每一支喇叭的箱體框（新畫法 rect.zv-spk-box；修前沒有，取那一組第一個框＝修前那個 30 px 寬的框）與聲學中心。
_SPEAKERS = """face => { const host = document.querySelector(`#zone-page [data-face='${face}']`);
    const num = (node, key) => Number(node.getAttribute(key)), outline = host.querySelector('rect.zv-outline');
    const frame = {x: num(outline, 'x'), y: num(outline, 'y'), width: num(outline, 'width'), height: num(outline, 'height')};
    return [...host.querySelectorAll('g.mp-speaker')].map(group => {
        const box = group.querySelector('rect.zv-spk-box') ?? group.querySelector('rect'), centre = group.querySelector('.zv-spk-centre');
        return {frame, x: num(box, 'x'), y: num(box, 'y'), width: num(box, 'width'), height: num(box, 'height'),
                centre: centre ? num(centre, 'cy') : null, dashes: getComputedStyle(box).strokeDasharray}; }); }"""
_FLOORSTANDING = {"kind": "floorstanding", "mount": "floor", "representative": False,
                  "cabinet": {"width_m": 0.32, "depth_m": 0.4, "height_m": 1.15,
                              "acoustic_center_behind_front_m": 0.05, "acoustic_center_above_bottom_m": 0.92}}


def _speaker_room(case: str) -> dict[str, object]:
    document = copy.deepcopy(polish_document())
    if case == "floorstanding":
        document["speaker_setup"] = copy.deepcopy(_FLOORSTANDING)
        for point in cast(dict[str, dict[str, float]], document["speakers"]).values():
            point["z"] = 0.92
    elif case == "no_setup":
        document.pop("speaker_setup", None)
    return document


# 每一種：箱寬、箱高、箱底離地、聲學中心離地（公尺）、要不要畫成虛線（沒設喇叭才是照代表書架的示意）。
_SPEAKER_CASES = {"bookshelf_on_stand": (0.21, 0.355, SPEAKER_Z_M - 0.205, SPEAKER_Z_M, False),
                  "floorstanding": (0.32, 1.15, 0.0, 0.92, False),
                  "no_setup": (0.21, 0.355, SPEAKER_Z_M - 0.205, SPEAKER_Z_M, True)}


@pytest.mark.parametrize("case", list(_SPEAKER_CASES))
def test_front_wall_speakers_are_drawn_at_the_cabinet_size_and_acoustic_centre(tmp_path: Path, browser: Browser, case: str) -> None:
    """抓第 1 項：前牆立面（展開圖與單看前牆兩張）每一支喇叭的箱寬÷牆寬、箱高÷牆高照方案的箱體，箱底與聲學中心照高度擺；
    修前一律 30 px 寬的虛線框、從聲學中心拉到地板，落地喇叭、書架喇叭畫得一樣。"""
    width_m, height_m, bottom_m, centre_m, dashed = _SPEAKER_CASES[case]
    wall_m, high_m = ROOM["Ly"], ROOM["Lz"]
    with _zone_page(tmp_path, browser, document=_speaker_room(case)) as page:
        for view in ("#zone-tab-flat", "#zone-tab-x0"):
            page.locator(view).click()
            _settled(page)
            found = cast(list[dict[str, object]], page.evaluate(_SPEAKERS, "x0"))
            assert len(found) == 2, found
            across = []
            for speaker in found:
                frame = cast(dict[str, float], speaker["frame"])
                x, y, width, height = (cast(float, speaker[key]) for key in ("x", "y", "width", "height"))
                floor = frame["y"] + frame["height"]
                assert width / frame["width"] == pytest.approx(width_m / wall_m, rel=0.03), (view, speaker)
                assert height / frame["height"] == pytest.approx(height_m / high_m, rel=0.03), (view, speaker)
                assert (floor - (y + height)) / frame["height"] * high_m == pytest.approx(bottom_m, abs=0.02), (view, speaker)
                assert speaker["centre"] is not None, f"{view} 沒畫聲學中心：{speaker}"
                assert (floor - cast(float, speaker["centre"])) / frame["height"] * high_m == pytest.approx(centre_m, abs=0.02), (view, speaker)
                assert (speaker["dashes"] != "none") is dashed, (view, speaker)
                across.append((x + width / 2 - frame["x"]) / frame["width"] * wall_m)
            assert sorted(across) == pytest.approx([1.1, 2.9], abs=0.02), (view, found)
            _shot(page, f"03-speakers-{case}-{view.removeprefix('#zone-tab-')}", ALSO_SHOT)


# ---- 第 2 項：看哪一面與工具不混排（#2099 起：每一面在右欄上半的小俯視圖，工具在標頭與圖例列） ----
_FACES_AND_TOOLS = """tools => { const plan = document.getElementById('zone-mini-plan'), box = node => node.getBoundingClientRect(), edge = box(plan);
    const buttons = [document.getElementById('zone-tab-all'), ...plan.querySelectorAll('button[data-face]')], kit = tools.map(id => document.getElementById(id));
    const lines = node => { const range = document.createRange(); range.selectNodeContents(node);
        return new Set([...range.getClientRects()].filter(rect => rect.width > 1).map(rect => Math.round(rect.top))).size; };
    return {faces: buttons.map(item => item.textContent), mixed: kit.filter(item => !item || plan.contains(item)).length,
            wrapped: [...buttons, ...kit].filter(item => lines(item.querySelector('b') ?? item) > 1).map(item => item.textContent),
            out: buttons.filter(item => box(item).right > edge.right + 1 || box(item).left < edge.left - 1 || box(item).bottom > edge.bottom + 1).map(item => item.id),
            over: kit.filter(item => box(item).right > box(document.getElementById('zone-page')).right + 1 || box(item).bottom > edge.top + edge.height).map(item => item.id),
            line: parseFloat(getComputedStyle(plan).borderBottomWidth), apart: edge.bottom <= box(plan.nextElementSibling).top + 0.5}; }"""


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_faces_stay_on_the_mini_plan_and_the_tools_stay_apart(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 2 項：8 面的房間，「全部」與 A–H 每一面都在小俯視圖裡、不溢出、字不折行；展開圖、切區、尺寸表不夾在裡面；
    小俯視圖跟底下的內容有一條線分開。修前十二格一路排下去，工具夾在牆格中間，「C 右後斜牆」折成兩行。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        for state in ("flat", "panel"):
            if state == "panel":
                _open_panel(page, "x0/z1")
            found = cast(dict[str, object], page.evaluate(_FACES_AND_TOOLS, list(TOOLS)))
            assert found["faces"] == FACES and found["mixed"] == 0, found
            assert found["wrapped"] == [] and found["out"] == [] and found["over"] == [], f"{width}x{height}：{found}"
            assert cast(float, found["line"]) >= 1 and found["apart"], f"{width}x{height} 小俯視圖跟底下沒分開：{found}"
            _shot(page, f"03-tabs-{state}")


# ---- 第 3 項：空房預設的一般硬牆面就是原牆 ----
def test_the_new_room_hard_wall_comes_back_as_the_original_wall(tmp_path: Path, browser: Browser) -> None:
    """抓第 3 項：天花那一塊（背後是開新房間預設的一般硬牆面）改成「不貼」：放回原本的天花、做法跟著改；
    修前說「看不出原本的天花是什麼；照現在的材料不動」，那一區整個不改。"""
    with _zone_page(tmp_path, browser) as page:
        page.locator("#zone-map [data-wall='ceiling'][data-zone='z1'] .zv-fill").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "ceiling/z1")
        _settled(page)
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("1 區改成")
        expect(note).not_to_contain_text("看不出")
        assert page.evaluate("zoneSetting('ceiling', 'z1').mode") == "keep_original"


# ---- 第 4 項：同一句原因合成一行；擋開跑的紅字與參考說明分開 ----
def _names(page: Page, zones: tuple[tuple[str, str], ...]) -> list[str]:
    return cast(list[str], page.evaluate("zones => zones.map(([wall, key]) => zoneLabels(wall).get(key).name)", [list(zone) for zone in zones]))


def test_the_same_red_reason_on_zones_of_two_walls_is_one_line(tmp_path: Path, browser: Browser) -> None:
    """抓第 4 項：前牆兩塊、後牆一塊背後都是型錄表面又設了最深（同一句紅字）：點開「看是哪幾處」只有一行、三區一起點名；
    修前照牆分，前牆一行、後牆一行，同一句講兩遍。"""
    with _zone_page(tmp_path, browser) as page:
        names = _names(page, BACKED)
        assert names == ["A-1", "A-2", "D-1"], names
        items = page.locator("#zone-page-blocked li").all_text_contents()
        assert len(items) == 1, items
        assert items[0].startswith("A-1、A-2、D-1：") and items[0].count("型錄表面") == 1, items
        _shot(page, "03-merged-red", ALSO_SHOT)


def test_kept_zones_with_the_same_reason_are_one_neutral_line(tmp_path: Path, browser: Browser) -> None:
    """抓第 4 項：左右牆那兩塊直接貼著自編的實測表（沒有選料紀錄），一起改成「不貼」：兩區同一句「看不出原牆」合成一行、
    只講一次，這兩區照現在的材料不動；那一句是參考說明（套用照樣成功），顏色不跟擋住開跑的紅字一樣。
    修前每一區各寫一整句、整行用紅字。"""
    with _zone_page(tmp_path, browser) as page:
        names = _names(page, PASTED)
        kept = "JSON.stringify([zoneSetting('y0', 'z1'), zoneSetting('yL', 'z1'), scheme.scene.surface_zones_by_wall.y0, scheme.scene.surface_zones_by_wall.yL])"
        before = page.evaluate(kept)
        page.locator("#zone-map [data-wall='y0'][data-zone='z1'] .zv-fill").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "y0/z1 yL/z1")  # 左右對稱開著：對面那一塊跟著選
        _settled(page)
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("看不出原牆是什麼；照現在的材料不動")
        text = cast(str, note.text_content())
        assert text.count("看不出原牆") == 1 and text.startswith(f"{names[0]}、{names[1]}："), text
        colours = cast(list[str], page.evaluate("""() => [getComputedStyle(document.getElementById('zone-page-note')).color,
            getComputedStyle(document.querySelector('#zone-page-blocked > p')).color]"""))
        assert colours[0] != colours[1], f"參考說明跟擋開跑的紅字同一個顏色：{colours}"
        assert page.evaluate(kept) == before, "看不出原牆的兩區應該照現在的材料、做法都不動"
        _shot(page, "03-merged-note", ALSO_SHOT)


# ---- 第 5 項：右欄不擠、只有一個捲軸 ----
_PANEL_ROOM = """() => { const side = document.querySelector('#zone-page .zv-side'), body = document.querySelector('#zone-panel .zv-panel-body');
    const list = document.getElementById('zone-panel-list'), notes = [...document.querySelectorAll('#zone-page .zv-notes')];
    const scrolls = node => ["auto", "scroll"].includes(getComputedStyle(node).overflowY) && node.scrollHeight > node.clientHeight + 1;
    const wide = [document.documentElement, document.getElementById('zone-page'), ...document.querySelectorAll('#zone-page .zv-mapwrap, #zone-page .zv-side')]
        .filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.id || node.className);
    const b = body.getBoundingClientRect(), l = list.getBoundingClientRect();
    return {scrolling: [side, ...side.querySelectorAll('*'), ...notes].filter(scrolls).map(node => node.id || node.className),
            wide, body: body.clientHeight, listTop: l.top - b.top, top: body.scrollTop, height: innerHeight}; }"""


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_material_panel_has_room_and_one_scrollbar(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 5 項：選一區（最壞那一種：背後換過、設了最深、上面有紅字；和一般那一種）：右欄自己不捲、只有面板中段一個捲軸，
    沒有橫向捲軸；中段至少有視窗高的四分之一，材料清單一打開就在中段裡看得到（不用先捲）。
    修前 1120×760 右欄跟中段各一條捲軸、中段 64 px；1280×800 中段 97 px，清單整個在看得到的範圍下面。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        for zone in ("x0/z1", "ceiling/z1"):
            _open_panel(page, zone)
            found = cast(dict[str, object], page.evaluate(_PANEL_ROOM))
            assert found["wide"] == [], f"{width}x{height} {zone} 有橫向捲軸：{found}"
            assert found["scrolling"] == ["zv-panel-body"], f"{width}x{height} {zone} 捲軸不只面板中段一條：{found}"
            assert cast(int, found["body"]) >= 0.25 * height, f"{width}x{height} {zone} 面板中段被擠扁：{found}"
            assert cast(float, found["listTop"]) <= cast(int, found["body"]) - 60, f"{width}x{height} {zone} 材料清單在中段看不到：{found}"
            _shot(page, f"03-panel-{zone.replace('/', '-')}")
            page.locator("#zone-panel-cancel").click()
            _settled(page)


# 一打開面板（不捲）中段裡整項看得到幾筆材料：清單分組裡的每一筆（勾選鈕＋名字＋說明＋現成尺寸那一列）上下都在中段裡才算。
_WHOLE_ENTRIES = """() => { const body = document.querySelector('#zone-panel .zv-panel-body'), b = body.getBoundingClientRect();
    const rows = [...document.querySelectorAll('#zone-panel-picker .mp-group > :is(.zv-candidate, .zv-available)')]
        .map(row => row.getBoundingClientRect()).filter(r => r.height);
    const panel = document.getElementById('zone-panel').getBoundingClientRect();
    const clipped = [...document.querySelectorAll('#zone-panel *')].filter(node => { const r = node.getBoundingClientRect();
        return r.width && r.height && (r.right > panel.right + 1 || r.left < panel.left - 1); }).map(node => node.id || node.className);
    return {whole: rows.filter(r => r.top >= b.top - 0.5 && r.bottom <= b.bottom + 0.5).length, listed: rows.length, clipped,
            firstTop: rows.length ? Math.round(rows[0].top - b.top) : null, body: Math.round(b.height), top: body.scrollTop}; }"""
# 指揮 2026-12-20 定的目標項數是 1／2／3／4（#2025 第 5 項）。#2099 過渡期降成 0／0／1／4，#2103 重做「改一區」面板後拉回；
# #2099 補的「捲一下就有整筆、不被頁底蓋住」照留。
ENTRIES_AT = {1120: 1, 1280: 2, 1440: 3, 1920: 4}
# 捲面板中段，讓第一筆材料進來：整筆都在中段裡、中段在頁底上面、那一筆的上中下都沒被別的東西蓋住。量完捲回最上面。
_ENTRY_AFTER_SCROLL = """() => { const body = document.querySelector('#zone-panel .zv-panel-body');
    const row = [...document.querySelectorAll('#zone-panel-picker .mp-group > :is(.zv-candidate, .zv-available)')].find(item => item.getClientRects().length);
    body.scrollTop += row.getBoundingClientRect().top - body.getBoundingClientRect().top;
    const r = row.getBoundingClientRect(), b = body.getBoundingClientRect(), foot = document.getElementById('zone-result').getBoundingClientRect();
    const seen = [r.top + 3, (r.top + r.bottom) / 2, r.bottom - 3].every(y => row.contains(document.elementFromPoint(r.left + r.width / 2, y)));
    const found = {whole: r.top >= b.top - 0.5 && r.bottom <= b.bottom + 0.5, aboveFoot: r.bottom <= foot.top + 0.5, seen, height: r.height, body: b.height};
    body.scrollTop = 0;
    return found; }"""


def entry_whole_after_scroll(page: Page, where: str) -> None:
    """捲一下，第一筆材料就整筆看得到、點得到，不被頁底或動作列蓋住（#2099 過渡期補的）。"""
    found = cast(dict[str, object], page.evaluate(_ENTRY_AFTER_SCROLL))
    assert found["whole"] and found["aboveFoot"] and found["seen"], f"{where} 捲過去還是看不到整筆材料：{found}"


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_material_panel_shows_whole_entries_without_scrolling(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 5 項真正要的：打開面板就整項看得到材料，窄的視窗捲一下就到（牆面那一區與天花那一區都要；筆數見 ENTRIES_AT）。
    修前（5670996ac）四種大小看得到的都是 0 筆，只有 1920×1080 一筆：材料排在最深、已選框、搜尋、收藏列、
    「也可以不貼」、分組標題與分類鈕下面，一筆又有約 100 px 高。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        for zone in ("x0/z1", "ceiling/z1"):
            _open_panel(page, zone)
            found = cast(dict[str, object], page.evaluate(_WHOLE_ENTRIES))
            # 壓矮不准壓到撐寬：面板裡沒有東西超出面板左右緣（例：收藏那一列不換行把清單那一欄撐寬，右邊被切掉）。
            assert found["clipped"] == [], f"{width}x{height} {zone} 有東西超出面板：{found}"
            assert found["top"] == 0, f"{width}x{height} {zone} 一打開中段就捲過了：{found}"
            listed, whole = cast(int, found["listed"]), cast(int, found["whole"])
            # 示範房已勾的是棉類，清單預設只列那一類（另一組收著），牆面那一區列 3 筆：列得比目標少就要全部看得到。
            assert listed >= 3, f"{width}x{height} {zone} 清單列的筆數太少，考不出來：{found}"
            wanted = min(ENTRIES_AT[width], listed)
            assert whole >= wanted, f"{width}x{height} {zone} 一打開只看得到 {whole} 筆材料（要 {wanted} 筆）：{found}"
            entry_whole_after_scroll(page, f"{width}x{height} {zone}")
            page.locator("#zone-panel-cancel").click()
            _settled(page)


# ---- 第 6 項：背後那一格講白話、不列看不出施工多厚的 ----
def _depth_unknown_ids() -> set[str]:
    """看不出施工多厚、伺服器開跑前會擋的背後（zone_limits.backing_depth_unknown 的型錄表面與固定阻抗兩種）。"""
    found = set()
    for entry in (*builtin_entries(), *library_entries()):
        material = fixed_surface(entry)
        if material is not None and (catalog_stand_in(material) or isinstance(material, ConstantImpedance)):
            found.add(entry.id)
    return found


# 改動前主線列的（主線 9459e7fe 量的；考卷材料庫自編）扣掉看不出施工多厚的那幾筆；順序照下拉。
_RESONANT = ["perforated_0p8mm_d10_gw24k_50mm", "mpp_t1mm_d0p5_gap50", "mpp_t0p5mm_d0p5_gap50", "slotted_gypsum_b6_backed_gap65",
             "slotted_wood_typ9_absorber40_gap98", "vpr_steel1mm_melamine100_fraunhofer_fit", "vpr_alu2mm_foam85_sample",
             "pet60_vpr_steel1p2mm_foam90_sample", "slotted18_pet45_vpr_steel2p25mm_foam70_sample"]
_CEILING_KEPT = [*_RESONANT, "perforated_gypsum_8_18r_backed_gw30_ceiling", "sample_ceiling_board_foam45_gap22cm", "ceiling_gypsum9mm_gap300",
                 "ceiling_fibrecement8mm_wool30_on_board_gap180", "ceiling_fibrecement8mm_gap180_wool30_on_slab"]
_WALL_KEPT = [*_RESONANT, "sample_door_solid_26kg", "sample_window_glass_5mm", "hall_door_hollow_core", "side_window_glass_12mm_single",
              "side_window_glass_table_upper"]
_BACKING = """() => ({label: document.querySelector('#zone-panel-backing label').textContent,
    first: document.querySelector('#zone-panel-backing-pick option[value=""]').textContent,
    values: [...document.querySelectorAll('#zone-panel-backing-pick option')].map(option => option.value),
    value: document.getElementById('zone-panel-backing-pick').value})"""


def test_the_backing_pick_reads_plainly_and_hides_surfaces_without_a_thickness(tmp_path: Path, browser: Browser) -> None:
    """抓第 6 項：背後那一格寫「先墊固定底層（選填）」、預設「不墊，直接貼原牆／原本的天花」；下拉不列型錄表面與固定阻抗
    （只有吸音數字或阻抗、不知道施工多厚，設了最深就開不了跑）；之前已經存成背後的那一筆照樣列著、選著。
    修前標題只寫「背後」、預設寫「原牆」，平滑混凝土、一般硬牆面這些型錄表面照列。"""
    unknown = _depth_unknown_ids()
    assert {"concrete_smooth", "hard_surface_average", "plasterboard_ceiling", "joist_floor_plank_fixed"} <= unknown
    with _zone_page(tmp_path, browser) as page:
        _open_panel(page, "ceiling/z1")
        found = cast(dict[str, object], page.evaluate(_BACKING))
        assert found["label"] == "先墊固定底層（選填）" and found["first"] == "不墊，直接貼原本的天花", found
        assert found["values"] == ["", *_CEILING_KEPT] and found["value"] == "", found
        assert not set(cast(list[str], found["values"])) & unknown
        _shot(page, "03-backing-ceiling", ALSO_SHOT)
        page.locator("#zone-panel-backing-pick").focus()
        page.locator("#zone-panel-cancel").click()
        _settled(page)
        _open_panel(page, "x0/z1")
        found = cast(dict[str, object], page.evaluate(_BACKING))
        assert found["label"] == "先墊固定底層（選填）" and found["first"] == "不墊，直接貼原牆", found
        assert found["values"] == ["", *_WALL_KEPT, "concrete_smooth"] and found["value"] == "concrete_smooth", found
        _shot(page, "03-backing-saved-catalog", ALSO_SHOT)


# ---- 第 7 項：「目前最佳化材料」是狀態字 ----
_NOW_TAG = """() => { const tag = document.getElementById('zone-panel-now-search'), save = document.getElementById('zone-panel-save-group');
    const style = getComputedStyle(tag), a = tag.getBoundingClientRect(), b = save.getBoundingClientRect();
    const apart = a.bottom + 8 <= b.top || b.bottom + 8 <= a.top || a.right + 8 <= b.left || b.right + 8 <= a.left;
    return {text: tag.textContent, border: [style.borderTopStyle, style.borderTopWidth], back: style.backgroundColor, apart,
            tag: [a.top, a.bottom, a.left, a.right], save: [b.top, b.bottom, b.left, b.right]}; }"""


def _transparent(colour: str) -> bool:
    return colour == "transparent" or colour.replace(" ", "").endswith(",0)")


@pytest.mark.parametrize(("width", "height"), [(1280, 800), (1440, 900)])
def test_the_current_mode_tag_is_plain_status_text_apart_from_the_save_button(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 7 項：「目前最佳化材料」沒有框線、沒有底色（不像一顆鈕），跟「存成我的材料組」上下左右至少隔 8 px；
    修前白框白底像按鈕，貼著那顆鈕、疊在它上緣。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        _open_panel(page, "ceiling/z1")
        found = cast(dict[str, object], page.evaluate(_NOW_TAG))
        assert found["text"] == "目前最佳化材料", found
        border = cast(list[str], found["border"])
        assert border[0] == "none" or border[1] == "0px", f"狀態字有框線：{found}"
        assert _transparent(cast(str, found["back"])), f"狀態字有底色：{found}"
        assert found["apart"], f"狀態字跟「存成我的材料組」擠在一起：{json.dumps(found, ensure_ascii=False)}"
        _shot(page, "03-now-tag")


# ---- #2296：右欄五層固定順序（選區與做法 → 深度 → 挑材料 → 材料詳情 → 動作列），還沒套用只在動作列上面講一次 ----
_DRAWN = {"status": "drawn", "frequencies_hz": [20, 50, 125, 250, 500, 1000, 2000, 5000, 8000],
          "absorption": [0.05, 0.1, 0.3, 0.6, 0.9, 0.95, 0.9, 0.85, 0.8], "warnings": [], "spans": []}
PANEL_SIZES = [(1280, 800), (1440, 900)]
# 五層由上而下的每一塊：在不在、是不是剛好一個、上緣有沒有比前一塊低（捲動不影響先後），以及舊的兩大盒與底部那一份選區明細。
_LAYERS = """() => { const order = ['#zone-panel > .zv-panel-head', '#zone-panel-depth', '#zone-panel-picker-search', '#zone-material-filters',
        '#zone-panel-picked', '#zone-panel-none-row', '#zone-panel-row-glass_wool_48k', '#zone-panel-more', '#zone-panel-preview', '#zone-panel > .zv-editfoot'];
    const found = order.map(key => [...document.querySelectorAll(key)]), body = document.querySelector('#zone-panel .zv-panel-body');
    const tops = found.slice(1, -1).map(nodes => nodes[0]?.getBoundingClientRect().top);
    return {counts: Object.fromEntries(order.map((key, index) => [key, found[index].length])),
            dom: found.every((nodes, index) => !index || Boolean(nodes[0] && found[index - 1][0]?.compareDocumentPosition(nodes[0]) & 4)),
            seen: tops.every((top, index) => !index || top > tops[index - 1]), lists: document.querySelectorAll('#zone-panel .mp-group').length,
            boxes: ['可以調整', '固定不動'].filter(words => [...body.querySelectorAll('summary')].some(node => node.textContent.includes(words))),
            remove: document.querySelectorAll('#zone-panel-none-row .zv-remove').length, below: body.querySelectorAll('#zone-panel-zones').length}; }"""


def _with_curves(page: Page) -> None:
    page.route("**/api/material-curve", lambda route: route.fulfill(json=_DRAWN))


@pytest.mark.parametrize(("width", "height"), PANEL_SIZES)
def test_the_panel_keeps_five_layers_from_top_to_bottom(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """選區與做法、深度、搜尋與篩選與已選、單一材料清單（第一列是也可以不貼、沒有多餘的 ×）、更多設定、材料詳情、動作列，
    由上而下一層一塊；沒有「可以調整／固定不動」兩大盒。多選時選區明細在頂部、逐一取消照樣能用，底下不再有第二份。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        _open_panel(page, "ceiling/z1")
        found = cast(dict[str, object], page.evaluate(_LAYERS))
        assert set(cast(dict[str, int], found["counts"]).values()) == {1}, found
        assert found["dom"] and found["seen"] and found["lists"] == 1, found
        assert found["boxes"] == [] and found["remove"] == 0 and found["below"] == 0, found
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-symmetry-off").click()
        page.locator("#zone-whole-x0").click()
        _settled(page)
        head = page.locator("#zone-panel > .zv-panel-head")
        expect(head.locator("#zone-panel-zones")).to_have_count(1)
        expect(page.locator("#zone-panel .zv-panel-body #zone-panel-zones")).to_have_count(0)
        if head.locator("#zone-panel-zones").get_attribute("open") is None:
            head.locator("#zone-panel-zones > summary").click()
        head.locator("#zone-panel-drop-x0-z2").click()
        expect(page.locator("#zone-panel-drop-x0-z2")).to_have_count(0)
        expect(head.locator("#zone-panel-whole")).to_have_text("改選整面（8 區）")
        assert page.evaluate("document.querySelector('.zv-side').scrollWidth <= document.querySelector('.zv-side').clientWidth")


@pytest.mark.parametrize("change", ["candidate", "depth", "backing", "mode"])
def test_unapplied_changes_are_told_once_above_the_actions_and_undone_there(tmp_path: Path, browser: Browser, change: str) -> None:
    """勾一種材料、改最深、先墊底層、換做法：中段一個字都不提還沒套用、也沒有復原；動作列上面那一行講、按「復原」回到改之前，那一行收起來。"""
    with _zone_page(tmp_path, browser) as page:
        _open_panel(page, "ceiling/z1")
        body, status = page.locator("#zone-panel .zv-panel-body"), page.locator("#zone-panel .zv-editfoot #zone-panel-status")
        expect(status).to_have_count(1)
        expect(status).to_be_hidden()
        before = page.locator("#zone-panel-list [aria-checked=true]").evaluate_all("rows => rows.map(row => row.id)")
        if change == "candidate":
            page.locator("#zone-panel-pick-glass_wool_96k").click()
        elif change == "depth":
            page.locator("#zone-panel-depth").press_sequentially("120")
        elif change == "backing":
            open_more(page)
            page.locator("#zone-panel-backing-pick").select_option(index=2)
        else:
            page.locator("#zone-panel-mode-keep_original").check()
        _settled(page)
        expect(status).to_be_visible()
        expect(status).to_contain_text({"candidate": "96K 玻璃棉", "depth": "最深", "backing": "先墊", "mode": "做法改成初始材質"}[change])
        words = body.inner_text().replace("選一組套用", "")  # 材料組下拉自己的字
        assert "套用" not in words and "復原" not in words, words
        assert page.evaluate("""() => { const a = document.getElementById('zone-panel-status').getBoundingClientRect(),
            b = document.getElementById('zone-panel-apply').getBoundingClientRect(); return a.bottom <= b.top + 1 && a.height > 0; }""")
        status.get_by_role("button", name="復原", exact=True).click()
        _settled(page)
        expect(status).to_be_hidden()
        expect(page.locator("#zone-panel-undo")).to_have_count(0)
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        expect(page.locator("#zone-panel-depth")).to_have_value("")
        expect(page.locator("#zone-panel-backing-pick")).to_have_value("")
        assert page.locator("#zone-panel-list [aria-checked=true]").evaluate_all("rows => rows.map(row => row.id)") == before
        assert not page.evaluate("window.zoneDraftPending()")


# 材料詳情那一塊：中段有沒有橫向超出，最右邊的 5000 有沒有整個在中段裡（一個刻度都沒畫就不算過）。
_DETAIL = """() => { const body = document.querySelector('#zone-panel .zv-panel-body'), edge = body.getBoundingClientRect();
    const ticks = [...document.querySelectorAll('#zone-panel-preview .zv-tick')].filter(node => ['5000', '5k'].includes(node.textContent))
        .map(node => node.getBoundingClientRect());
    const wide = [body, ...body.querySelectorAll('*')].filter(node => node.clientWidth && getComputedStyle(node).display !== 'inline'
        && node.scrollWidth > node.clientWidth + 1).map(node => node.id || node.getAttribute('class'));
    const style = getComputedStyle(body), right = edge.left + body.clientLeft + body.clientWidth - parseFloat(style.paddingRight);
    return {side: [body.scrollWidth, body.clientWidth], wide, ticks: ticks.length, cut: ticks.filter(tick => tick.right > right || tick.left < edge.left).length,
            chart: document.querySelector('#zone-panel-preview .zv-curve-chart').getBoundingClientRect().right - right,
            size: Math.min(...ticks.map(tick => tick.height))}; }"""


@pytest.mark.parametrize(("width", "height"), PANEL_SIZES)
def test_the_material_detail_fits_the_panel_in_both_methods(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """「指定」看選的那一筆、「最佳化材料」按那一列的「詳情」：剖面與吸音曲線跟著右欄寬度縮，5000 整個看得到，沒有橫向捲軸；
    捲軸佔掉 15 px 時也一樣。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        _with_curves(page)
        _open_panel(page, "ceiling/z1")
        for mode in ("fixed", "search"):
            page.locator(f"#zone-panel-mode-{mode}").check()
            _settled(page)
            if mode == "fixed":
                page.locator("#zone-panel-picker-search").fill("fabric_pet_b_gap100")
                page.locator("#zone-panel-material-fabric_pet_b_gap100").click()
                if page.locator("#zone-panel-preview").get_attribute("open") is None:
                    page.locator("#zone-panel-preview > summary").click()
                name = "PET（聚酯）織布 B"
            else:
                page.locator("#zone-panel-detail-glass_wool_24k").click()
                name = "24K 玻璃棉"
            preview = page.locator("#zone-panel-preview")
            expect(preview.locator("#zone-panel-name")).to_contain_text(name)
            expect(preview.locator(".zv-curve-chart polyline")).to_be_visible()
            for scrollbar in (0, 15):
                page.evaluate("gap => { document.querySelector('#zone-panel .zv-panel-body').style.borderRight = `${gap}px solid transparent`; }", scrollbar)
                found = cast(dict[str, object], page.evaluate(_DETAIL))
                assert cast(int, found["ticks"]) >= 1, f"{mode} 沒畫刻度，這一題等於沒考：{found}"
                assert found["wide"] == [] and found["cut"] == 0 and cast(float, found["chart"]) <= 0.5, f"{width}x{height} {mode}：{found}"
