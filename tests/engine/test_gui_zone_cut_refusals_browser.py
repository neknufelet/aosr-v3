"""03 原地切區（#2112）：切不成時框留在原地，斜牆直切橫切，兩邊一起切，整面變回一塊；「切成左右一樣」先看再切（#2174）。拖框到接上貼法的流程在
``test_gui_zone_cut_flow_browser.py``，底座共用 ``_zone_cut_flow_room``。"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_cut_flow_room import (
    ASK, AREAS, BOX, START, ZONES, Shared, cutting, drag, land, numbers, opened, saved, selected, served, title,
)
from tests.engine._zone_tally_room import SEARCH, Record
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_cut_link_browser import _cut_done


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cut-refusals")


@pytest.fixture(scope="module")
def shared(folder: Path, browser: Browser) -> Iterator[Shared]:
    with served(folder, browser, ("refused", "slanted", "whole", "late"), ("pair", "sides", "made", "once", "lost", "never")) as found:
        yield found


def test_whatever_goes_wrong_the_same_box_stays_until_it_is_cut(shared: Shared, folder: Path) -> None:
    """伺服器拒收、斷線、檔案存不進去、慢慢才回：框一直在、牆面與檔案都沒動、原因寫在右欄同一處；同一個框再按一次就切成。"""
    pattern, store, why = "**/api/zone-cut", "**/api/schemes/refused", "#cut-why"
    with cutting(shared, "refused", wanted_errors="Failed to load resource") as page:
        held: list[Route] = []
        before, on_disk = page.evaluate(ZONES), saved(folder, "refused", "x0")
        page.route(pattern, lambda route: held.append(route))
        drag(page, 1.7, 0.6, 2.3, 1.8)
        box = numbers(page)

        def press(selector: str) -> Route:
            with page.expect_request(pattern):
                page.locator(selector).click()
            page.wait_for_function("document.getElementById('cut-land').disabled")
            page.keyboard.press("Escape")  # 送出去了：Esc 不作用
            page.locator(".app-steps a").first.click()
            title(page, ASK)
            return held[-1]

        def still(words: str) -> None:
            _cut_done(page)
            expect(page.locator(why)).to_contain_text(words)
            expect(page.locator("#cut-land")).to_be_enabled()
            assert numbers(page) == box and page.evaluate(ZONES) == before and saved(folder, "refused", "x0") == on_disk
            expect(page.locator(".zone-held-box")).to_be_visible()

        press("#cut-land").fulfill(status=400, json={"error": "考卷故意不收這一刀", "problems": [], "thin": []})
        still("考卷故意不收這一刀")
        press("#cut-as-search").abort()
        still("沒有切")
        broken = ["PUT"]
        page.route(store, lambda route: route.fulfill(status=500, json={"error": "考卷故意存不進去"}) if route.request.method in broken else route.fallback())
        press("#cut-as-fixed").continue_()
        still("考卷故意存不進去")
        broken.clear()
        press("#zone-tab-cut").continue_()  # 慢慢才回，最後切成了
        _cut_done(page)
        expect(page.locator("#zone-panel")).to_be_visible()
        assert selected(page) == ["x0/z3"] and "z3" in {zone.get("id") for zone in saved(folder, "refused", "x0")}
        _release(held)
        page.unroute(pattern)
        page.unroute(store)


def test_a_slanted_wall_cuts_upright_and_level(shared: Shared, folder: Path) -> None:
    """切角斜牆：直切左右各剩一條、橫切上下各剩一條，兩次的面積加起來都還是整面牆。"""
    with cutting(shared, "slanted", "front_right") as page:
        expect(page.locator("#zone-head-title")).to_have_text("正在切 B 右前斜牆")
        total, before = page.evaluate(AREAS, "front_right"), page.evaluate(ZONES)
        for turn, box in enumerate(((0.35, 0.0, 0.85, 2.8), (0.0, 1.0, 1.27, 1.8))):
            if turn:
                page.locator("#cut-undo-all").click()  # 全部取消：回到進來的樣子
                _cut_done(page)
                assert page.evaluate(ZONES) == before
            drag(page, *box)
            four = numbers(page)
            land(page, 1)
            assert page.evaluate(AREAS, "front_right") == pytest.approx(total, abs=1e-6)
            zones = saved(folder, "slanted", "front_right")
            assert len(zones) == 3
            made, = [zone for zone in zones if not cast(str, zone["id"]).startswith("auto")]
            (u0, u1), (v0, v1) = cast(tuple[list[float], list[float]], (made["u_m"], made["v_m"]))
            assert [v0, u1 - u0, v1 - v0] == pytest.approx(four[1:], abs=2e-3)
        assert u1 - u0 == pytest.approx(0.9 * 2 ** 0.5, abs=1e-3)  # 差幾公釐到牆邊的那一條邊吸過去，整條橫著切


def test_both_sides_cut_together_and_say_why_when_the_other_side_cannot(shared: Shared) -> None:
    with cutting(shared, "pair") as page:
        tick, why = page.locator("#cut-mirror"), page.locator("#cut-mirror-why")
        expect(tick).to_be_checked()
        drag(page, 0.9, 0.6, 1.2, 1.8)  # 壓在 A-1 上：另一邊壓到 A-2，兩邊一起切開
        expect(page.locator("#cut-note")).to_have_text("會把 A-1、A-2 切開。")
        expect(page.locator(".zone-held-twin")).to_be_visible()
        land(page, 2)
        page.locator("#cut-finish").click()
        boxes = [page.evaluate(BOX, zone.split("/")) for zone in selected(page)]
        assert sorted(boxes) == [pytest.approx([0.9, 1.2, 0.6, 1.8]), pytest.approx([2.8, 3.1, 0.6, 1.8])]
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-tab-cut").click()
        page.locator("#zone-mini-plan [data-face=y0]").first.click()  # 左牆：對面同一個位置是窗
        expect(page.locator(".zc-both label")).to_have_text("C 右牆也照樣切")
        drag(page, 3.0, 1.0, 3.6, 1.6)
        expect(why).to_contain_text("另一邊不會跟著切")
        assert "窗" in why.inner_text()
        right = page.evaluate("() => JSON.stringify(zoneList('yL'))")
        land(page, 1)
        assert page.evaluate("() => JSON.stringify(zoneList('yL'))") == right
        tick.uncheck()
        expect(why).to_be_hidden()
        assert page.evaluate("window.zoneSymmetry.isOn()") is False


def test_the_whole_wall_goes_back_to_one_and_the_door_stays(shared: Shared) -> None:
    with cutting(shared, "whole", "xL") as page:
        before, total = page.evaluate(ZONES), page.evaluate(AREAS, "xL")
        door = page.evaluate("() => JSON.stringify(zoneList('xL').find(zone => zone.id === 'door'))")
        page.locator("#cut-whole").click()
        _cut_done(page)
        expect(page.locator("#cut-undo")).to_be_enabled()
        wait_settled(page)
        zones = page.evaluate("() => zoneList('xL').map(zone => zone.id)")
        assert "door" in zones and "z1" not in zones and len(zones) == 4
        assert page.evaluate("() => JSON.stringify(zoneList('xL').find(zone => zone.id === 'door'))") == door
        assert page.evaluate("() => zoneFaceZones('xL').filter(item => item.opening).map(item => item.key)") == ["door"]
        assert page.evaluate(AREAS, "xL") == pytest.approx(total, abs=1e-6)
        page.locator("#cut-undo").click()
        _cut_done(page)
        title(page, START)
        assert page.evaluate(ZONES) == before


SIDES_SHOWN = """() => ['y0', 'yL'].map(wall => [...document.querySelectorAll(`#zone-mirror-map [data-face=${wall}] [data-role]`)]
    .map(node => [node.dataset.role, node.dataset.pair ?? '', getComputedStyle(node.querySelector('rect')).fill, node.textContent]))"""


def _searched_sides(folder: Path, name: str) -> Record:
    """左牆整面、右牆窗以外每一區都最佳化材料；回右牆那扇窗。"""
    right = saved(folder, name, "yL")
    zones = {"y0": {"whole_wall": SEARCH}, "yL": {cast(str, zone["id"]): SEARCH for zone in right if zone["id"] != "window"}}
    scheme = Scheme.model_validate_json((folder / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    write_design(folder, DesignSettings.model_validate({"schema_version": "aosr.zone_design.v1", "scheme_id": name, "zones": zones}), scheme)
    return next(zone for zone in right if zone["id"] == "window")


def _state(page: Page, folder: Path, name: str) -> object:
    return page.evaluate(ZONES), {path: path.read_bytes() for path in folder.rglob(f"*{name}*") if path.is_file()}


def _left_modes(page: Page) -> dict[str, str]:
    return cast(dict[str, str], page.evaluate("() => Object.fromEntries(Object.entries(zoneDesign.zones.y0).map(([key, item]) => [key, item.mode]))"))


def _confirm(page: Page) -> None:
    """按「確定」、等它做完（切、改剩餘、存檔，沒成的話放回去）：機器忙的時候這一段不只 5 秒。"""
    page.locator("#zone-mirror-apply").click()
    page.wait_for_function("() => !document.getElementById('zone-mirror-apply')?.disabled")
    wait_settled(page)


def _keys(folder: Path, name: str) -> object:
    """兩份存檔裡每一層有哪些欄位（分區、做法各合成一組），比有沒有多出欄位。"""
    scheme, design = (json.loads((folder / place / f"{name}.json").read_text(encoding="utf-8")) for place in ("schemes", "designs"))
    zones = [zone for wall in ("y0", "yL") for zone in scheme["scene"]["surface_zones_by_wall"][wall] if zone["area"] == "rectangle"]
    return set(scheme), set(scheme["scene"]), {key for zone in zones for key in zone}, set(design), {
        key for wall in design["zones"].values() for item in wall.values() for key in item}


def test_making_both_sides_the_same_shows_first_and_changes_nothing_when_left(shared: Shared, folder: Path) -> None:
    """左牆整面、右牆有一扇窗：按「切成左右一樣」先看圖，一對一對同號同色，左牆對著窗那一塊畫斜線寫不貼；取消或 Esc 一個字都不動。"""
    name, page = "sides", shared[1].page
    _searched_sides(folder, name)
    opened(shared, name)
    start = page.locator("#zone-symmetry-cut")
    assert start.count() == 1
    expect(start).to_have_text("切成左右一樣")
    before = _state(page, folder, name)
    for leave in ("cancel", "Escape"):
        start.click()
        expect(page.locator("#zone-mirror-title")).to_have_text("切成 3 對，剩餘 1 塊")
        left, right = page.evaluate(SIDES_SHOWN)
        pairs = [[item for item in side if item[0] == "pair"] for side in (left, right)]
        assert sorted(pairs[0]) == sorted(pairs[1]) and [item[1] for item in pairs[0]] == ["1", "2", "3"] and len({item[2] for item in pairs[0]}) == 1
        rest, = [item for item in left if item[0] == "rest"]
        assert "zv-hatch" in rest[2] and rest[3] == "不貼" and [item[3] for item in right if item[0] != "pair"] == ["窗"]
        assert _state(page, folder, name) == before
        if leave == "cancel":
            page.locator("#zone-mirror-cancel").click()
        else:
            page.keyboard.press(leave)
        expect(page.locator("#zone-mirror-map")).to_have_count(0)
        expect(start).to_be_focused()
        assert _state(page, folder, name) == before
    assert shared[1].page_errors == [] and shared[1].console_errors == []


def test_making_both_sides_the_same_writes_pairs_and_leaves_the_rest_bare(shared: Shared, folder: Path) -> None:
    """剩餘改不成不貼、或存不進去，都整個放回去、圖還在；再按一次才寫：兩面切在同位置、窗原樣、剩餘是不貼、三對都配成，
    存檔沒有多出欄位。之後那一塊改得回最佳化材料。"""
    name, page = "made", shared[1].page
    window, right_before = _searched_sides(folder, name), saved(folder, name, "yL")
    opened(shared, name)
    page.locator("#zone-symmetry-cut").click()
    before, broken, store, batch = page.evaluate(ZONES), ["PUT"], f"**/api/schemes/{name}", "**/api/zone-material/batch"
    page.route(batch, lambda route: route.fulfill(status=500, json={"error": "考卷故意不給改"}))
    untouched = _state(page, folder, name)
    _confirm(page)
    expect(page.locator("#zone-mirror-why")).to_contain_text("考卷故意不給改")
    assert _state(page, folder, name) == untouched  # 剩餘改不成：方案一格都還沒寫，檔案一個字都沒動
    assert saved(folder, name, "yL") == right_before and [zone["area"] for zone in saved(folder, name, "y0")] == ["whole_wall"]
    page.unroute(batch)
    page.evaluate("async () => { markStale(); await flushAutosave(); }")
    keys = _keys(folder, name)  # 網頁自己存過、還沒切的那一份（第一次存會補上既有的斜牆欄位，跟切區無關）
    page.route(store, lambda route: route.fulfill(status=500, json={"error": "考卷故意存不進去"}) if route.request.method in broken else route.fallback())
    _confirm(page)
    expect(page.locator("#zone-mirror-why")).to_contain_text("考卷故意存不進去")
    assert page.evaluate(ZONES) == before and [zone["area"] for zone in saved(folder, name, "y0")] == ["whole_wall"]
    expect(page.locator("#zone-page-unsaved")).to_have_text("改的還沒存進檔案")  # 放回去的那一份也還存不進去
    broken.clear()
    _confirm(page)
    expect(page.locator("#zone-mirror-map")).to_have_count(0)
    expect(page.locator("#zone-page-note")).to_contain_text("切成 3 對，剩餘 1 塊先不貼")
    page.unroute(store)
    left, right = saved(folder, name, "y0"), saved(folder, name, "yL")
    spots = [sorted((zone["u_m"], zone["v_m"]) for zone in wall) for wall in (left, right)]
    assert spots[0] == spots[1] and len(left) == 4 and window in right and _keys(folder, name) == keys
    bare, = [cast(str, zone["id"]) for zone in left if (zone["u_m"], zone["v_m"]) == (window["u_m"], window["v_m"])]
    assert _left_modes(page) == {cast(str, zone["id"]): "keep_original" if zone["id"] == bare else "search" for zone in left}
    assert page.evaluate("() => zoneLimits.symmetry.pairs.filter(pair => pair.first.startsWith('y')).length") == 3
    page.locator("#zone-symmetry-cut").click()  # 已經一樣了：只講一句，不出圖
    expect(page.locator("#zone-symmetry-cut-why")).to_contain_text("已經切得一樣")
    expect(page.locator("#zone-mirror-map")).to_have_count(0)
    page.locator("#zone-mini-plan [data-face=y0]").first.click()
    page.locator(f"#zone-face-map [data-wall=y0][data-zone={bare}]").click()
    page.locator("#zone-panel-mode-search").click()
    page.locator("#zone-panel-apply").click()
    wait_settled(page)
    assert _left_modes(page)[bare] == "search"
    assert shared[1].page_errors == [] and [text for text in shared[1].console_errors if "Failed to load resource" not in text] == []


Spot = tuple[float, ...]


def _spot(zone: Record) -> Spot:
    """這一塊在哪：u、v 的起訖；整面一塊是空的。"""
    return tuple(float(edge) for name in ("u_m", "v_m") for edge in cast(list[float], zone.get(name) or []))


def _sent_left(route: Route) -> dict[Spot, str]:
    """這一次送出去存的左牆：每一塊在哪、配什麼做法。"""
    body = cast(Record, route.request.post_data_json)
    zones = cast(dict[str, list[Record]], cast(Record, body["scene"])["surface_zones_by_wall"])["y0"]
    modes = cast(dict[str, dict[str, Record]], cast(Record, cast(Record, body["zone_design"])["settings"])["zones"])["y0"]
    return {_spot(zone): cast(str, modes[cast(str, zone.get("id", "whole_wall"))]["mode"]) for zone in zones}


@pytest.mark.parametrize("name", ["once", "lost", "never"])
def test_making_both_sides_the_same_never_stores_a_half_done_cut(shared: Shared, folder: Path, name: str) -> None:
    """圖面檢查慢、每秒的自動存檔先跑、之後一直 503（合批審查抓到的那一種）：送去存的只准是切完、剩餘也改好的一整份。
    第一次就存成了（once）：算切成，畫面跟檔案同一份。檔案其實寫了、回覆卻丟了（lost）：畫面放回去，明講還沒存進檔案。
    第一次就被拒（never）：畫面放回去，兩份存檔一個字都沒動。"""
    page = shared[1].page
    window = _searched_sides(folder, name)
    opened(shared, name)
    untouched = _state(page, folder, name)
    before, plans, sent = page.evaluate(ZONES), cast(list[Route], []), cast(list[dict[Spot, str]], [])

    def slow(route: Route) -> None:
        if plans:
            route.continue_()
        else:
            plans.append(route)

    def store(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        sent.append(_sent_left(route))
        if len(sent) > 1 or name == "never":
            route.fulfill(status=503, json={"error": "考卷故意存不進去"})
        elif name == "once":
            route.continue_()
        else:
            assert route.fetch().ok
            route.fulfill(status=503, json={"error": "考卷故意丟掉回覆"})

    page.locator("#zone-symmetry-cut").click()
    page.locator("#zone-mirror-apply").wait_for()
    page.route("**/api/plan", slow)
    page.route(f"**/api/schemes/{name}", store)
    try:
        with page.expect_response(lambda reply: reply.url.endswith(f"/api/schemes/{name}") and reply.request.method == "PUT"):
            page.locator("#zone-mirror-apply").click()
        assert len(plans) == 1 and len(sent[0]) == 4
        assert {spot: mode for spot, mode in sent[0].items() if mode != "search"} == {_spot(window): "keep_original"}
        page.wait_for_function("() => !autosaving")
    finally:
        _release(plans)
    page.wait_for_function("() => !document.getElementById('zone-mirror-apply')?.disabled")
    wait_settled(page)
    if name != "never":
        assert {_spot(zone) for zone in saved(folder, name, "y0")} == set(sent[0])
    if name == "once":
        expect(page.locator("#zone-page-note")).to_contain_text("切成 3 對，剩餘 1 塊先不貼")
        assert len(sent) == 1 and sorted(_left_modes(page).values()) == ["keep_original", "search", "search", "search"]
        assert json.loads(page.evaluate(ZONES))[0]["y0"] == saved(folder, name, "y0")
    else:
        expect(page.locator("#zone-mirror-why")).to_contain_text("存不進去")
        expect(page.locator("#zone-page-unsaved")).to_have_text("改的還沒存進檔案")
        assert page.evaluate(ZONES) == before and (_state(page, folder, name) == untouched) == (name == "never")
    page.unroute("**/api/plan")
    page.unroute(f"**/api/schemes/{name}")
    assert shared[1].page_errors == []


def test_a_late_line_about_preparing_data_waits_until_the_cut_is_over(shared: Shared) -> None:
    """切區前問的「開始前要不要先建計算資料」晚到：切區中頁底只寫「切完或取消後即可繼續」，離開才補上那一行。"""
    page, where, held = shared[1].page, "**/api/gradient/surrogate-reason", cast(list[Route], [])
    page.goto("about:blank")  # 前一題的頁面可能正要問：先離開，扣住的那一筆才確定是這一頁問的
    page.route(where, lambda route: held.append(route))
    try:
        with page.expect_request(where):
            opened(shared, "late")
        page.locator("#zone-tab-cut").click()
        title(page, START)
        with page.expect_response(where):
            held[0].fulfill(json={"state": "new", "line": "考卷自編：開始前要先建計算資料", "known": [], "unsure": [], "next": "建"})
        page.evaluate("() => new Promise(done => setTimeout(done))")  # 回覆收下、輪到畫的那一下過去
        expect(page.locator("#zone-surrogate")).to_have_count(0)
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-result #zone-surrogate")).to_contain_text("考卷自編：開始前要先建計算資料")
    finally:
        _release(held)
        page.unroute(where)
