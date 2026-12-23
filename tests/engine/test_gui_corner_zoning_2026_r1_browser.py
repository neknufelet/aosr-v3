"""#2063 R1 審查退回的七項（#2026 第三棒）：真瀏覽器那幾題（第 1、5、7 項，加驗收時找到的切角縮放晚回）。每一題在 H1（3df369a00）紅在那一項的行為上、
修補後綠；第 2、3、4、6 項與四朝向、四角在後端考卷 ``test_gui_corner_zoning_2026_r1.py``。

示範房同 ``_corner_zoning_2026_room``（前牆 4 m、深 5.6 m、高 2.8 m；房間與材料都是考卷自編，不是客戶資料）。
每一題都比「表單現在的樣子」（``collect()``）與磁碟上的方案、設計設定檔逐位元組，不只看訊息那一句；看得到的字不能有
角名代號。伺服器照例回 4xx 的那幾個（01 平面檢查 422、材料改過 409）瀏覽器主控台各記一行，只認那幾個，5xx 一個都不准。
這一支只匯入 H1 就有的名字，H1 收集得到每一題。
"""
from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import pytest
from playwright.sync_api import Browser, Page, Request, Response, Route, expect

from aosr.geometry.plan_walls import PlanFrame
from aosr.geometry.shoebox import Room
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.materials.library import builtin_entries, dump_user_library
from aosr.physics.report_plan import RoomPlan, corner_widths
from aosr.reporting.scheme import Scheme
from tests.engine._corner_zoning_2026_room import ZONED, corner_design, document, write_demo, zoned_document
from tests.engine._input_page_steps import reveal, scheme_open_button, set_room, wait_autosaved, wait_settled
from tests.engine._input_step import in_step, show_setup_tab
from tests.engine._zone_03_polish_room import library_entries
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine._zone_view import flat_context
from tests.engine.test_gui_browser import NEVER_MATCHES, _serve
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_corner_zoning_2026_browser import _chamfer, _drag, _face, _input_settled
from tests.engine.test_gui_corner_zoning_2026_r1 import four_corners
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_overview_tasks_browser import _settled

Doc = dict[str, object]
WOOL = "glass_wool_48k_50mm"
# 看得到的字裡不能有的角名代號（01 訊息列、03 整頁）。
_CODES = """() => { const text = document.body.innerText;
  return ['front_left', 'front_right', 'back_left', 'back_right', 'corner_zones'].filter(code => text.includes(code)); }"""
_FORM = "() => JSON.stringify(collect())"
# 考卷自己弄壞的那一趟（回 500、斷線）瀏覽器主控台記的那一行。
_BROKEN = ("Failed to load resource: the server responded with a status of 500", "Failed to load resource: net::ERR_FAILED")


@dataclass
class Seen:
    """一頁開著期間的錯誤、4xx 回覆與每一個存方案的請求。"""

    page: Page
    folder: Path
    name: str
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    puts: list[str] = field(default_factory=list)

    def disk(self) -> tuple[bytes, bytes | None]:
        """磁碟上這一份方案與它的設計設定（沒有設計設定是 None）。"""
        design = self.folder / "designs" / f"{self.name}.json"
        return (self.folder / "schemes" / f"{self.name}.json").read_bytes(), design.read_bytes() if design.exists() else None


@contextmanager
def _page(tmp_path: Path, browser: Browser, doc: Doc, design: Doc | None = None, *, allowed: tuple[int, ...] = (),
          wool: str | None = None, broken: int = 0) -> Iterator[Seen]:
    """示範房加 ``doc``（與它的設計設定）寫進暫存資料夾、1440×900 打開它停在 01。``wool`` 有給時開頁前材料庫多一筆叫這個名字的自編棉
    （材料庫是開頁時讀的）。收尾時沒有頁面錯誤、沒有 5xx，主控台的錯只有伺服器照例回 ``allowed`` 那幾種狀態時各記的那一行；
    ``broken`` 是考卷自己弄壞的斜牆分區縮放那幾趟（回 500 或斷線，主控台各記一行），正好那麼多行。"""
    write_demo(tmp_path)
    if wool is not None:
        _library(tmp_path, wool)
    name = cast(str, doc["scheme_id"])
    scheme = Scheme.model_validate(doc)
    (tmp_path / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    if design is not None:
        (tmp_path / "designs").mkdir(exist_ok=True)
        write_design(tmp_path, DesignSettings.model_validate(design), scheme)
    context = flat_context(browser, 1440, 900)
    try:
        with _serve(tmp_path) as base:
            page = context.new_page()
            seen = Seen(page, tmp_path, name)
            page.on("pageerror", lambda error: seen.page_errors.append(str(error)))
            page.on("console", lambda message: seen.console_errors.append(message.text) if message.type == "error" else None)

            def answered(response: Response) -> None:
                if response.status >= 400:
                    seen.failed.append(f"{response.status} {response.url.split('/api/')[-1]}")

            def asked(request: Request) -> None:
                if request.method == "PUT" and "/api/schemes/" in request.url:
                    seen.puts.append(request.url.rsplit("/", 1)[-1])

            page.on("response", answered)
            page.on("request", asked)
            # 攔截從頭開到尾（同 test_gui_browser._open）：連改失敗那一題的 times=1 用完就是最後一條 route，沒有這一條墊著，
            # 頁面收到 500 那一刻剛發出的兩個檢查可能永遠卡住（#2128 雲端逾時 30 秒）。
            page.route(NEVER_MATCHES, lambda route: route.continue_())
            page.goto(base)
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            _open_scheme(page, name)
            yield seen
            page.close()
    finally:
        context.close()
    assert seen.page_errors == [], seen.page_errors
    broke = [line for line in seen.console_errors if line.startswith(_BROKEN)]
    console = [line for line in seen.console_errors if line not in broke]
    failed = [line for line in seen.failed if line != "500 corner-zone-resize"]
    assert len(broke) == broken and len(seen.failed) - len(failed) <= broken, (seen.console_errors, seen.failed)
    assert not [line for line in failed if not any(line.startswith(f"{status} ") for status in allowed)], seen.failed
    expected = [line for line in console if line.startswith("Failed to load resource: the server responded with a status of 4")]
    assert console == expected and len(expected) == len(failed), (seen.console_errors, seen.failed)


def _modes(design: bytes | None) -> dict[str, dict[str, tuple[object, object]]]:
    """設計設定檔裡每一面每一區的做法與最深（打開方案時頁面會補上預設的候選清單、整理寫法，位元組不一定一樣；比內容）。"""
    zones = cast(dict[str, dict[str, dict[str, object]]], json.loads(design)["zones"]) if design is not None else {}
    return {wall: {zone: (item.get("mode"), item.get("max_depth_m")) for zone, item in cells.items()} for wall, cells in zones.items()}


def _leg(page: Page, key: str, value: str) -> None:
    """01 平面那一列切角只改左邊那一格、離開（固定的一列，右邊那一格跟著同步），等縮放那一趟回來、頁面靜下來。"""
    box = page.locator(f"#plan-{key}-min")
    box.fill(value)
    box.blur()
    _input_settled(page)


def _corner_keys(page: Page) -> list[str]:
    return sorted(cast(list[str], page.evaluate("Object.keys(scheme.scene.plan?.corner_zones ?? {})")))


def _design_keys(page: Page) -> list[str]:
    return sorted(cast(list[str], page.evaluate("Object.keys(zoneDesign?.zones ?? {})")))


# ---- 第 1 項：01 暫時把前牆吃到太短再改回，四角分區與 03 做法都留著 ----

def test_a_wall_made_too_short_on_the_way_keeps_every_corner_zone_and_treatment(tmp_path: Path, browser: Browser) -> None:
    """四角都切、都分區、都有 03 做法：01 把前面兩角的切角改成 1.9 m（前牆剩 0.2 m，平面不合法），再改回 0.9 m。四角分區與
    做法一角都沒少，自動存檔存下的方案與設計設定跟開頁時逐位元組一樣（修前四角全被當成取消斜牆清掉、連沒動的後面兩角）。"""
    name = "demo-r1-four"
    doc = four_corners("x0", scheme_id=name)
    zones = {**cast(dict[str, object], corner_design("front")["zones"]), **cast(dict[str, object], corner_design("back")["zones"])}
    with _page(tmp_path, browser, doc, {"scheme_id": name, "zones": zones}, allowed=(422,)) as seen:
        page = seen.page
        corners = ["back_left", "back_right", "front_left", "front_right"]
        before, disk = page.evaluate(_FORM), seen.disk()
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        show_setup_tab(page, "room")
        _chamfer(page, "front-end", "1.9")
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        assert page.evaluate(_CODES) == [], "01 看得到角名代號"
        _chamfer(page, "front-end", "0.9")
        wait_autosaved(page)
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        assert page.evaluate(_FORM) == before
        now = seen.disk()
        assert now[0] == disk[0] and _modes(now[1]) == _modes(disk[1]) and sorted(_modes(now[1])) == corners


# ---- 第 5 項：沒切過的斜牆第一次選材料遇到真的 409，方案、表單、磁碟都跟按之前一樣，不送存檔 ----

def _library(folder: Path, label: str) -> None:
    """考卷自編的使用者材料庫：示範房那幾筆，加一筆跟內建玻璃棉同構造、名字是 ``label`` 的（改名字＝材料改過，版號換了）。"""
    wool = next(entry for entry in builtin_entries() if entry.id == WOOL)
    mine = wool.model_copy(update={"id": "custom_wool", "label": label})
    (folder / "materials.json").write_text(dump_user_library((*library_entries(), mine)), encoding="utf-8")


@pytest.mark.parametrize("then", ["fixed", "search"])
def test_a_real_conflict_on_the_first_material_leaves_the_untouched_corner_as_it_was(tmp_path: Path, browser: Browser,
                                                                                     then: Literal["fixed", "search"]) -> None:
    """沒切過的右前斜牆選整面、指定那一筆自編棉，按套用之前材料檔在別處改過：材料批次回 409、畫面說一區都沒改，方案表單、
    頁面上的方案與做法、磁碟都跟按之前一樣，之後也沒有送存方案的請求（修前已經換成一整塊 auto1、自動存檔照樣存走）。
    對照：重讀過材料庫再來一次，``then`` 是 fixed 時再選那一筆、search 時改交給搜尋，都照常換成一整塊 auto1、存檔。"""
    name = f"demo-r1-conflict-{then}"
    with _page(tmp_path, browser, document(scheme_id=name), allowed=(409,), wool="考卷自編棉甲") as seen:
        page = seen.page
        in_step(page, "#zone-page-open").click()
        _settled(page)
        _face(page, "front_right")
        page.locator("#zone-whole-front_right").click()
        _settled(page)
        pick_fixed_row(page, "custom_wool")
        before, design, disk = page.evaluate(_FORM), page.evaluate("JSON.stringify(zoneDesign)"), seen.disk()
        puts = len(seen.puts)
        _library(tmp_path, "考卷自編棉乙")
        with page.expect_response("**/api/zone-material/batch") as reply:
            page.locator("#zone-panel-apply").click()
        assert reply.value.status == 409
        _settled(page)
        expect(page.locator("#zone-page")).to_contain_text("一區都沒改")
        page.wait_for_timeout(2500)  # 自動存檔每秒一下：等過兩下，確定沒有存
        assert page.evaluate(_FORM) == before and page.evaluate("JSON.stringify(zoneDesign)") == design
        assert page.evaluate("scheme.scene.plan.corner_zones ?? null") is None
        assert page.evaluate("window.zonePageHasEdits()") is False
        assert seen.puts[puts:] == [] and seen.disk() == disk
        assert page.evaluate(_CODES) == [], "03 看得到角名代號"
        if page.locator("#zone-panel").count() == 0:
            page.locator("#zone-whole-front_right").click()
            _settled(page)
        if then == "fixed":
            page.locator("#zone-panel-mode-fixed").check()
            row = page.locator("#zone-panel-material-custom_wool")
            if not row.is_visible():
                page.locator("#zone-panel-picker-search").fill("考卷自編棉乙")
            row.click()
        else:
            page.locator("#zone-panel-mode-search").check()
            _settled(page)
        page.locator("#zone-panel-apply").click()
        _settled(page)
        wait_autosaved(page)
        scene = json.loads(seen.disk()[0])["scene"]
        stored = scene["plan"]["corner_zones"]["front_right"]
        assert [(zone["id"], zone["v_m"]) for zone in stored] == [("auto1", [0.0, 2.8])]
        if then == "fixed":
            assert stored[0]["material"]["kind"] == "mounted_on_wall"
        else:  # 交給搜尋：材料照舊，就是右前斜牆那一側側牆原本那一份
            side = PlanFrame("x0", Room(**scene["room_m"])).box_wall("front_right")
            assert stored[0]["material"] == scene["surface_zones_by_wall"][side][0]["material"]
        assert _modes(seen.disk()[1]).get("front_right", {}).get("auto1", (None,))[0] == then


# ---- 第 7 項：01 把切角或房高減半、斜牆窄區縮到造殼會併掉：拒收、那一格改回去、講白話不露角名 ----

def _narrow(name: str, axis: str, size: float = 0.0004) -> Doc:
    """前面兩角各切 0.6 × 0.8 m（斜牆寬 1.0 m），每一角兩區：``axis`` 是 u 時窄的那一區寬 ``size``、v 時高 ``size``（公尺）。"""
    doc = zoned_document(scheme_id=name)
    scene = cast(dict[str, object], doc["scene"])
    plan = cast(dict[str, object], scene["plan"])
    plan["front_left"] = plan["front_right"] = {"along_end_m": 0.6, "along_side_m": 0.8}
    for cells in cast(dict[str, list[dict[str, object]]], plan["corner_zones"]).values():
        for index, cell in enumerate(cells):
            cell["u_m"] = [0.0, 1.0] if axis == "v" else [[0.0, size], [size, 1.0]][index]
            cell["v_m"] = [0.0, 2.8] if axis == "u" else [[0.0, size], [size, 2.8]][index]
    return copy.deepcopy(json.loads(Scheme.model_validate(doc).model_dump_json()))


@pytest.mark.parametrize("entry", ["left", "both"])
def test_halving_the_chamfer_is_refused_and_the_box_goes_back(tmp_path: Path, browser: Browser, entry: Literal["left", "both"]) -> None:
    """切角兩條腿先後減半（0.6 → 0.3 照縮，窄區 0.0004 → 0.00034 m；0.8 → 0.4 再縮到 0.0002 m 造殼會併掉）：第二下拒收，
    那兩格改回 0.8、方案表單與磁碟都停在第一下之後那一份，訊息列一句白話、看得到的字沒有角名代號（修前照縮、存檔 422 露出
    ``front_left``）。``entry``：left 只改左格（右格同步），both 照舊考卷先填左格、再填右格、離開右格。"""
    name = f"demo-r1-narrow-u-{entry}"
    with _page(tmp_path, browser, _narrow(name, "u"), allowed=(422,)) as seen:
        page = seen.page
        show_setup_tab(page, "room")
        _chamfer(page, "front-end", "0.3", "Math.abs(scheme.scene.plan.corner_zones.front_left[0].u_m[1] - 0.0004) > 1e-6")
        wait_autosaved(page)
        before, disk = page.evaluate(_FORM), seen.disk()
        if entry == "left":
            _leg(page, "front-side", "0.4")
        else:
            _chamfer(page, "front-side", "0.4")
        wait_settled(page)
        expect(page.locator("#messages")).to_contain_text("房間殼會把它併掉")
        assert page.evaluate(_CODES) == [], "01 看得到角名代號"
        assert [page.locator(f"#plan-front-side-{end}").input_value() for end in ("min", "max")] == ["0.8", "0.8"]
        assert page.evaluate(_FORM) == before
        page.wait_for_timeout(2500)
        now = seen.disk()
        assert now[0] == disk[0] and _modes(now[1]) == _modes(disk[1])


def test_halving_the_room_height_is_refused_and_the_height_goes_back(tmp_path: Path, browser: Browser) -> None:
    """房高 2.8 → 1.4（矮的那一區 0.0004 → 0.0002 m，造殼會併掉）：拒收，房高那兩格改回 2.8、方案表單與磁碟都跟改之前一樣，
    訊息列一句白話、看得到的字沒有角名代號（修前照縮、存檔 422 露出 ``front_left``）。"""
    name = "demo-r1-narrow-v"
    with _page(tmp_path, browser, _narrow(name, "v"), allowed=(422,)) as seen:
        page = seen.page
        show_setup_tab(page, "room")
        before, disk = page.evaluate(_FORM), seen.disk()
        set_room(page, "Lz", "1.4")
        _input_settled(page)
        expect(page.locator("#messages")).to_contain_text("房間殼會把它併掉")
        assert page.evaluate(_CODES) == [], "01 看得到角名代號"
        assert [page.locator(f"#room-{kind}-Lz").input_value() for kind in ("min", "max")] == ["2.8", "2.8"]
        assert page.evaluate(_FORM) == before
        page.wait_for_timeout(2500)
        now = seen.disk()
        assert now[0] == disk[0] and _modes(now[1]) == _modes(disk[1])


# ---- 驗收時找到的：01 改切角之後斜牆分區縮放那一趟晚回，自動存檔不能拿新平面配舊分區去存、之後也要照存 ----

def _late_resize(page: Page, ms: int = 1500) -> None:
    """斜牆分區縮放那一支晚 ``ms`` 毫秒才回：每秒那一下自動存檔一定落在縮放還在路上的那一段。"""
    def held(route: Route, request: Request) -> None:
        page.wait_for_timeout(ms)
        route.continue_()
    page.route("**/api/corner-zone-resize", held)


@pytest.mark.parametrize("step", ["accepted", "refused"])
def test_a_chamfer_change_is_saved_even_when_the_corner_resize_answers_late(tmp_path: Path, browser: Browser,
                                                                            step: Literal["accepted", "refused"]) -> None:
    """改切角之後斜牆分區縮放晚 1.5 秒才回：自動存檔不拿新的切角配舊的分區去存（伺服器一個 4xx 都沒回），縮好之後照存
    （修前那一下被圖面檢查擋成 422、記成存不進去，分區縮好也不再重試，畫面停在「還沒存」）。accepted：0.6 → 0.3 照縮，
    磁碟存的是縮好的那一份；refused：再把 0.8 → 0.4（造殼會併掉）拒收改回，自動存檔照樣收尾，磁碟內容跟拒收之前一樣。"""
    name = f"demo-r1-late-{step}"
    with _page(tmp_path, browser, _narrow(name, "u")) as seen:
        page = seen.page
        _late_resize(page)
        show_setup_tab(page, "room")
        _chamfer(page, "front-end", "0.3", "Math.abs(scheme.scene.plan.corner_zones.front_left[0].u_m[1] - 0.0004) > 1e-6")
        wait_autosaved(page)
        shown = json.loads(cast(str, page.evaluate("JSON.stringify(scheme.scene.plan)")))
        stored = json.loads(seen.disk()[0])["scene"]["plan"]
        assert stored["front_left"] == {"along_end_m": 0.3, "along_side_m": 0.8}
        assert stored["corner_zones"] == shown["corner_zones"]
        if step == "refused":
            before, disk = page.evaluate(_FORM), seen.disk()
            _leg(page, "front-side", "0.4")
            expect(page.locator("#messages")).to_contain_text("房間殼會把它併掉")
            wait_autosaved(page)
            assert page.evaluate(_FORM) == before
            now = seen.disk()
            assert now[0] == disk[0] and _modes(now[1]) == _modes(disk[1])


# ---- R2 擋項 B：03 兩邊一起畫，這一角留著原本的下框再多畫一框，對面框外原本貼的棉與做法不能被換掉 ----

def test_drawing_both_sides_keeps_the_twin_wool_outside_an_untouched_old_box(tmp_path: Path, browser: Browser) -> None:
    """R2 審查擋項 B（同審查 ``multibox.py``、``extra_ui.py``）：左前斜牆原本切成上下兩區（下面那一區蓋滿整面寬）；右前斜牆
    只在靠前牆那一小塊（u 0～0.38 m、v 0～1.2 m）一框，貼棉、固定，其餘交給搜尋。03 開著兩邊一起畫、在左前斜牆上面
    多畫一框：只切左前斜牆、講一句白話（不露代號），右前斜牆的分區、貼的棉與做法在磁碟上一個字都不變；修前左前那一個
    沒動的下框鏡過去整塊放過，右前那一小塊的棉被換成搜尋那一區、默默存走。"""
    from aosr.gui.corner_zone_edit import cut_corner
    from aosr.gui.zone_edit import CutBox
    from tests.engine._corner_zoning_2026_room import wool

    name, source, twin = "demo-r2-lopsided", "front_left", "front_right"
    doc = zoned_document(scheme_id=name)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], cast(Doc, doc["scene"])["plan"])["corner_zones"])
    cells = cast(list[dict[str, object]], cut_corner(doc, twin, [CutBox(id="z1", u_m=(0.0, 0.38), v_m=(0.0, 1.2))])["zones"])
    for cell in cells:
        if cell["id"] == "z1":
            cell["material"] = wool(doc)
    zones[twin] = cells
    mine = cast(dict[str, object], corner_design()["zones"])[source]
    design: Doc = {"scheme_id": name, "zones": {source: mine, twin: {
        cast(str, cell["id"]): {"mode": "fixed" if cell["id"] == "z1" else "search"} for cell in cells}}}
    with _page(tmp_path, browser, doc, design) as seen:
        page = seen.page
        before = seen.disk()
        in_step(page, "#zone-page-open").click()
        _settled(page)
        if not page.evaluate("window.zoneSymmetry.isOn()"):
            page.locator("#zone-symmetry-on").click()
            _settled(page)
        assert _drag(page, source, (0.49, 1.48), (0.95, 2.65)) == 200
        expect(page.locator("#elevation-note")).to_contain_text("只切了左前斜牆")
        assert page.evaluate(_CODES) == [], "03 看得到角名代號"
        wait_autosaved(page)
        now = seen.disk()
        stored = json.loads(now[0])["scene"]["plan"]["corner_zones"]
        assert stored[twin] == json.loads(before[0])["scene"]["plan"]["corner_zones"][twin]
        assert _modes(now[1])[twin] == _modes(before[1])[twin]
        assert len(stored[source]) > len(json.loads(before[0])["scene"]["plan"]["corner_zones"][source]), stored[source]


# ---- R2 擋項 A：改切角的縮放還在路上就換方案：先等它落地、存好這一份，晚到的回覆不准寫進新開的那一份 ----

_SLOW_RESIZE = """ms => { const fetched = window.fetch;
  window.fetch = async (...args) => { const reply = await fetched(...args);
    if (String(args[0]).includes('/api/corner-zone-resize')) await new Promise(done => setTimeout(done, ms));
    return reply; }; }"""


def _slow_resize(page: Page, ms: int = 1500) -> None:
    """斜牆分區縮放那一支的回覆在頁面裡晚 ``ms`` 毫秒才交出去（同審查 ``switch.py``、``twice.py`` 包 fetch 的做法：
    兩趟都在路上時各晚各的，不排隊）。"""
    page.evaluate(_SLOW_RESIZE, ms)


def _shallow(name: str) -> Doc:
    """前面兩角各切 0.6 × 0.9 m，每一角上下兩區、切線在 0.7 m（同審查 ``switch.py`` 的 A；示範的 B 是 0.9 × 0.9 m、切線 1.2 m）。"""
    doc = zoned_document(scheme_id=name)
    scene = cast(Doc, doc["scene"])
    plan = cast(Doc, scene["plan"])
    plan["front_left"] = plan["front_right"] = {"along_end_m": 0.6, "along_side_m": 0.9}
    room = Room(**cast(dict[str, float], scene["room_m"]))
    widths = corner_widths(RoomPlan.model_validate({key: value for key, value in plan.items() if key != "corner_zones"}), room)
    for corner, cells in cast(dict[str, list[dict[str, object]]], plan["corner_zones"]).items():
        cells[0]["u_m"], cells[0]["v_m"] = [0.0, widths[corner]], [0.0, 0.7]
        cells[1]["u_m"], cells[1]["v_m"] = [0.0, widths[corner]], [0.7, room.Lz]
    return copy.deepcopy(json.loads(Scheme.model_validate(doc).model_dump_json()))


def test_switching_schemes_while_a_chamfer_resize_is_on_the_way_never_writes_it_into_the_next_one(tmp_path: Path,
                                                                                                  browser: Browser) -> None:
    """R2 審查擋項 A（同審查 ``switch.py``）：A 前面兩角切 0.6 × 0.9 m、切線 0.7 m；01 把切角第一條腿改成 0.9，縮放的回覆
    晚 1.5 秒，還在路上就從選單打開 B（前面兩角 0.9 × 0.9 m、切線 1.2 m，斜牆一樣寬）。換之前先等縮放落地、把 A 縮好的
    那一份存好：不送新切角配舊分區那一份（一個 422 都沒有）、不跳「存不進去」那一問；B 開好、A 晚到的時間過了再改 B 的
    喇叭：B 的磁碟只變喇叭，切線還是 1.2 m。修前離開前那一次存檔拿半套去存、422 跳那一問，按「不存走」之後 A 晚到的
    回覆把 B 的分區寫成 0.7 m、沒標改動，改喇叭時一起存進 B。"""
    name = "demo-r2-switch-a"
    with _page(tmp_path, browser, _shallow(name)) as seen:
        page = seen.page
        other = tmp_path / "schemes" / f"{ZONED}.json"
        before = json.loads(other.read_bytes())
        show_setup_tab(page, "room")
        _slow_resize(page)
        box = page.locator("#plan-front-end-min")
        box.fill("0.9")
        box.blur()
        page.wait_for_function("window.cornerResizeInFlight()")
        scheme_open_button(page, ZONED).click()
        page.wait_for_function(f"document.getElementById('leave-edits').open || (openedId === '{ZONED}' && !inputBusy)")
        asked = cast(bool, page.evaluate("document.getElementById('leave-edits').open"))
        if asked:  # 修前：存不進去，照審查那樣按「不存走」
            page.locator("#leave-edits button[value=discard]").click()
        page.wait_for_function(f"openedId === '{ZONED}' && !inputBusy")
        wait_settled(page)
        page.wait_for_timeout(2000)  # A 那一趟晚到的回覆在這段時間落地
        speaker = reveal(page, "#speaker-left-x")
        speaker.fill("0.92")
        speaker.press("Tab")
        wait_autosaved(page)
        rejected = [line for line in seen.failed if line.startswith("422 ")]
        after = json.loads(other.read_bytes())
        assert not asked and rejected == [], (asked, rejected)
        cuts = {corner: [cell["v_m"] for cell in cells] for corner, cells in after["scene"]["plan"]["corner_zones"].items()}
        assert cuts == {corner: [[0.0, 1.2], [1.2, 2.8]] for corner in ("front_right", "front_left")}, cuts
        assert after["scene"] == before["scene"], "B 的方案除了喇叭都不能變"
        assert after["speakers"]["left"]["x"] == 0.92
        assert {key: value for key, value in after.items() if key != "speakers"} == {
            key: value for key, value in before.items() if key != "speakers"}
        mine = json.loads(seen.disk()[0])["scene"]["plan"]
        assert mine["front_left"] == mine["front_right"] == {"along_end_m": 0.9, "along_side_m": 0.9}, mine
        for cells in mine["corner_zones"].values():
            assert [cell["v_m"] for cell in cells] == [[0.0, 0.7], [0.7, 2.8]]
            assert [cell["u_m"][1] for cell in cells] == [pytest.approx(1.2727922061357855)] * 2



def test_a_late_chamfer_resize_after_leaving_without_saving_never_touches_the_next_scheme(tmp_path: Path,
                                                                                         browser: Browser) -> None:
    """R2 審查擋項 A 第 2、4 條（同審查 ``switch.py`` 原樣）：頁面裡把「縮放落地之前先等」關掉（``pendingCornerResize`` 回 null），
    重現修前那條路：離開前那一次存檔拿半套去存、422、跳「存不進去」那一問，按「不存走」打開 B 的時候，A 的縮放還在路上
    （晚 6 秒）。晚到的回覆只認送出時那一份：B 的分區與表單一個字都不寫、不算 B 的改動（改動號碼不動）、也不替 B 送圖面
    檢查；之後改 B 的喇叭，B 的磁碟只變喇叭、切線還是 1.2 m。修前那一筆照分區代號寫進 B（切線 0.7 m、沒標改動），
    改喇叭時一起存進 B。這一題只靠那一道核對，跟上一題的等待無關。"""
    name = "demo-r2-switch-guard"
    with _page(tmp_path, browser, _shallow(name), allowed=(422,)) as seen:
        page = seen.page
        other = tmp_path / "schemes" / f"{ZONED}.json"
        before = json.loads(other.read_bytes())
        plans: list[str] = []
        page.on("request", lambda request: plans.append(request.method) if request.url.endswith("/api/plan") else None)
        show_setup_tab(page, "room")
        page.evaluate("window.pendingCornerResize = () => null")
        _slow_resize(page, 6000)
        box = page.locator("#plan-front-end-min")
        box.fill("0.9")
        box.blur()
        page.wait_for_function("window.cornerResizeInFlight()")
        scheme_open_button(page, ZONED).click()
        page.wait_for_function("document.getElementById('leave-edits').open")
        page.locator("#leave-edits button[value=discard]").click()
        page.wait_for_function(f"openedId === '{ZONED}' && !inputBusy")
        assert page.evaluate("window.cornerResizeInFlight()") is True, "B 開好時 A 的縮放要還在路上，這一題才考得到"
        wait_settled(page)
        assert page.evaluate("window.cornerResizeInFlight()") is True, "B 靜下來時 A 的縮放要還在路上，這一題才考得到"
        revision, asked = page.evaluate("editRevision"), len(plans)
        page.wait_for_function("!window.cornerResizeInFlight()", timeout=15_000)
        page.wait_for_timeout(800)
        wait_settled(page)
        shown = json.loads(cast(str, page.evaluate("JSON.stringify(scheme.scene.plan.corner_zones)")))
        assert {corner: [cell["v_m"] for cell in cells] for corner, cells in shown.items()} == {
            corner: [[0.0, 1.2], [1.2, 2.8]] for corner in ("front_right", "front_left")}, shown
        assert (page.evaluate("editRevision"), len(plans), page.evaluate("formHasEdits()")) == (revision, asked, False)
        speaker = reveal(page, "#speaker-left-x")
        speaker.fill("0.92")
        speaker.press("Tab")
        wait_autosaved(page)
        after = json.loads(other.read_bytes())
        assert after["scene"] == before["scene"], "B 的方案除了喇叭都不能變"
        assert after["speakers"]["left"]["x"] == 0.92
        assert {key: value for key, value in after.items() if key != "speakers"} == {
            key: value for key, value in before.items() if key != "speakers"}


# ---- R2 擋項 C：連改兩格切角、縮放被拒或出錯：切角與分區整組退回最後對得上的那一份，之後照常存得進去 ----

def _bump_speaker(page: Page) -> float:
    """喇叭左邊那一個的 x 加 2 公分、離開那一格（存得進去的一個小改動），回新的值。"""
    box = reveal(page, "#speaker-left-x")
    value = round(float(box.input_value()) + 0.02, 5)
    box.fill(str(value))
    box.press("Tab")
    return value


@pytest.mark.parametrize("case", ["refused-after-legal", "two-legal", "500", "abort"])
def test_a_chamfer_burst_that_fails_goes_back_to_the_last_consistent_plan(tmp_path: Path, browser: Browser, case: str) -> None:
    """R2 審查擋項 C（同審查 ``twice.py``、``cases_ui.py``）：前面兩角 0.6 × 0.8 m、每角兩區。
    refused-after-legal：窄的那一區 0.0004 m，第一條腿 0.3（照縮，回覆晚 1.5 秒）、約 330 ms 後第二條腿 0.4（縮到 0.0002 m
    拒收）→ 兩格都退回 0.6、0.8，分區不動，訊息列講那一句；修前第一趟晚到的回覆被丟掉之後照樣拿 0.3 配舊分區送圖面檢查（422），
    拒收又只改回第二格，留下 0.3 × 0.8 配舊分區，之後連改喇叭每一次存檔都 422。
    two-legal：那一區 0.20 m，連改兩格都合法 → 一個 422 都沒有，存的是 0.3 × 0.4、斜牆寬 0.5 m 縮好的那一份；
    修前晚到的第一趟照送圖面檢查，多一個 422。
    500／abort：那一區 0.20 m，第一條腿改 0.3、縮放那一趟回 500 或斷線 → 在路上的趟數歸零，切角退回 0.6，講一句請他再改一次；
    修前切角留在 0.3、分區沒縮，之後每一次存檔都 422。
    每一種接著改喇叭都要存得進去（磁碟上切角與分區就是表單上那一份）。"""
    name = f"demo-r2-burst-{case}"
    broken = 1 if case in ("500", "abort") else 0
    with _page(tmp_path, browser, _narrow(name, "u", 0.0004 if case == "refused-after-legal" else 0.2), broken=broken) as seen:
        page = seen.page
        show_setup_tab(page, "room")
        before = json.loads(cast(str, page.evaluate(_FORM)))
        if case == "500":
            page.route("**/api/corner-zone-resize", lambda route: route.fulfill(status=500, body="Internal Server Error"), times=1)
        elif case == "abort":
            page.route("**/api/corner-zone-resize", lambda route: route.abort(), times=1)
        else:
            _slow_resize(page)
        first = page.locator("#plan-front-end-min")
        first.fill("0.3")
        first.blur()
        if not broken:
            page.wait_for_function("window.cornerResizeInFlight()")
            page.wait_for_timeout(330)
            second = page.locator("#plan-front-side-min")
            second.fill("0.4")
            second.blur()
        page.wait_for_function("!window.cornerResizeInFlight()")
        page.wait_for_timeout(300)
        wait_settled(page)
        assert page.evaluate("window.cornerResizeInFlight()") is False
        shown = json.loads(cast(str, page.evaluate(_FORM)))
        legs = [[page.locator(f"#plan-{key}-{end}").input_value() for end in ("min", "max")] for key in ("front-end", "front-side")]
        if case == "two-legal":
            assert shown["scene"]["plan"]["front_left"] == {"along_end_m": 0.3, "along_side_m": 0.4}, shown["scene"]["plan"]
            cells = shown["scene"]["plan"]["corner_zones"]["front_left"]
            assert [cell["u_m"] for cell in cells] == [[0.0, pytest.approx(0.1)], [pytest.approx(0.1), pytest.approx(0.5)]], cells
        else:
            assert shown == before, "切角與分區要整組退回改之前那一份"
            assert legs == [["0.6", "0.6"], ["0.8", "0.8"]], legs
            words = "房間殼會把它併掉" if case == "refused-after-legal" else "請再改一次"
            expect(page.locator("#messages")).to_contain_text(words)
        assert page.evaluate(_CODES) == [], "01 看得到角名代號"
        value = _bump_speaker(page)
        wait_autosaved(page)
        rejected = [line for line in seen.failed if line.startswith("422 ")]
        assert rejected == [], rejected
        stored = json.loads(seen.disk()[0])
        assert stored["speakers"]["left"]["x"] == value
        assert stored["scene"]["plan"] == json.loads(cast(str, page.evaluate(_FORM)))["scene"]["plan"]
