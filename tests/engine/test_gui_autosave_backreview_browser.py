"""Astra 補審 #1443（01 改了就自動存，12-01）找到會丟、會蓋掉改動的那幾條，真瀏覽器考：兩個分頁開同一份互相蓋、
別的分頁開算了還把做法寫回原方案、結果抽屜「看」離開不問、舊的檢查晚到把新的蓋成有問題、沒存成之後換方案不重試、
尾碼大到加一不變時自動取名卡死。每一條都先在修之前跑紅過（見各題說明）。
房間、喇叭都是考卷自己編的 109 號房（_surface_zone_cases），不是任何真資料；伺服器與計算行程是考卷自己起的。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import (autosave, no_autosave, open_results, reveal, scheme_open_button, set_room,
                                            wait_settled)
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_modes_browser import _write_room109_design

ROOM = "room109"


def _saved_scheme(tmp_path: Path, name: str) -> dict[str, object]:
    return cast(dict[str, object], json.loads((tmp_path / "schemes" / f"{name}.json").read_text(encoding="utf-8")))


def _height(tmp_path: Path, name: str) -> float:
    scene = cast(dict[str, dict[str, float]], _saved_scheme(tmp_path, name)["scene"])
    return float(scene["room_m"]["Lz"])


def _left_x(tmp_path: Path, name: str) -> float:
    speakers = cast(dict[str, dict[str, float]], _saved_scheme(tmp_path, name)["speakers"])
    return float(speakers["left"]["x"])


def _wait_held(page: Page, held: list[Route]) -> None:
    for _ in range(200):
        if held:
            return
        page.wait_for_timeout(25)
    raise AssertionError("該攔到的請求沒有發出來")


def _commit(page: Page, selector: str, value: str) -> None:
    field = reveal(page, selector)
    field.fill(value)
    field.press("Tab")


def test_two_tabs_on_one_room_keep_both_edits(tmp_path: Path, browser: Browser) -> None:
    """第 1 條：兩個分頁開同一份，A 把房高改成 3.7 存好；B 還拿著開頁時的表單（房高舊的），改喇叭位置一存就把 3.7 蓋回去
    （修前：兩次都回 200，磁碟上的房高退回原值）。現在 B 存回原名被擋，B 的改動另存成新的一份，A 的 3.7 留著。"""
    _write_room109_design(tmp_path, {"zones": {}})
    height = _height(tmp_path, ROOM)
    with _serve(tmp_path) as base, _open(browser, base) as first, _open(browser, base) as second:
        a, b = first.page, second.page
        _open_scheme(a, ROOM)
        _open_scheme(b, ROOM)
        set_room(a, "Lz", "3.7")
        autosave(a)
        assert _height(tmp_path, ROOM) == 3.7
        moved = round(_left_x(tmp_path, ROOM) + 0.1, 3)
        _commit(b, "#speaker-left-x", str(moved))
        autosave(b)
        assert _height(tmp_path, ROOM) == 3.7, "B 拿舊表單蓋掉了 A 剛存的房高"
        expect(b.locator("#save-id")).to_have_value(f"{ROOM}-2")
        expect(b.locator("#messages")).to_contain_text(f"「{ROOM}」在別的分頁改過或刪掉了；這一頁的改動另存成「{ROOM}-2」")
        assert _left_x(tmp_path, f"{ROOM}-2") == moved
        assert _height(tmp_path, f"{ROOM}-2") == height
        assert _left_x(tmp_path, ROOM) != moved
        for watched in (first, second):
            assert watched.page_errors == []


def test_a_calculation_started_in_another_tab_freezes_the_room_there_too(tmp_path: Path, browser: Browser) -> None:
    """第 2 條：B 開著；A 那一頁開始計算（同一份，計算行程是考卷的睡覺行程）；B 還沒聽到（攔著它問計算進度那一支），
    關掉左右對稱——只改做法、方案沒變，方案那一支回「沒有變動」，修前做法那一支照寫，把 off 寫進正在算的原方案。
    現在做法那一支也擋（busy），B 的改動另存成新的一份。"""
    _write_room109_design(tmp_path, {"zones": {}})
    runner = (sys.executable, "-c", "import time; time.sleep(30)")
    with _serve(tmp_path, runner) as base, _open(browser, base) as first, _open(browser, base) as second:
        a, b = first.page, second.page
        _open_scheme(b, ROOM)
        held: list[Route] = []
        b.route("**/api/runs*", lambda route: held.append(route) if route.request.method == "GET" else route.continue_())
        _open_scheme(a, ROOM)
        with a.expect_response(lambda r: r.url.endswith("/api/runs") and r.request.method == "POST") as started:
            in_step(a, "#calculate").click()
        assert started.value.ok
        in_step(b, "#elevation-wall-x0").click()
        in_step(b, "#elevation-symmetry-off").click()
        autosave(b)
        expect(b.locator("#save-id")).to_have_value(f"{ROOM}-2")
        original = json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert "left_right_symmetry" not in original, "做法寫進了正在算的原方案"
        copied = json.loads((tmp_path / "designs" / f"{ROOM}-2.json").read_text(encoding="utf-8"))
        assert copied["left_right_symmetry"] == "off"
        for route in held:  # 先放掉扣著的再 unroute（unroute 之後扣著的就不能再動）
            route.abort()
        b.unroute("**/api/runs*")


def test_the_result_list_link_asks_before_leaving_unsaved_edits(tmp_path: Path, browser: Browser,
                                                               result: SchemeResult) -> None:
    """第 3 條：04 結果抽屜每一列的「看」是同一個分頁的連結，修前不經過「改的還沒存好」那一問，沒存的改動直接丟掉。"""
    _saved(tmp_path, result)
    run_id = "c" * 32
    _bundle(tmp_path, result, run_id)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, result.scheme.scheme_id)
        no_autosave(page)  # 改動留著沒存：考的是離開前那一問
        _commit(page, "#speaker-left-x", str(round(_left_x(tmp_path, result.scheme.scheme_id) + 0.1, 3)))
        open_results(page)
        here = page.url
        page.locator(f'#results-list tr[data-run-id="{run_id}"]').get_by_role("link", name="看").click()
        expect(page.locator("#leave-edits")).to_be_visible()
        page.get_by_role("button", name="取消").click()
        assert page.url == here
        page.locator(f'#results-list tr[data-run-id="{run_id}"]').get_by_role("link", name="看").click()
        page.get_by_role("button", name="不存走", exact=True).click()
        page.wait_for_url(f"**/results/{run_id}")


def test_a_late_failed_check_of_an_old_copy_does_not_blank_the_new_one(tmp_path: Path, browser: Browser) -> None:
    """第 5 條：自動存檔那一次的平面圖檢查（座標空著那一份）卡在路上；使用者填回去、新的那一份檢查通過；舊的 422 晚到，
    修前會拿舊快照再問一次、拿到最新序號，把「檢查通過」換成「空著沒填」、平面圖清掉。現在舊的不畫，下一秒照新的存。"""
    _write_room109_design(tmp_path, {"zones": {}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        field = reveal(page, "#speaker-left-x")
        original = field.input_value()
        with page.expect_response("**/api/plan") as invalid:
            field.fill("")
            field.press("Tab")
        assert invalid.value.status == 422
        held: list[Route] = []
        # 只扣第一支（自動存檔那一次的檢查），之後的照常放行。
        page.route("**/api/plan", lambda route: route.continue_() if held else held.append(route))
        _wait_held(page, held)
        with page.expect_response("**/api/plan") as repaired:
            field.fill(original)
            field.press("Tab")
        assert repaired.value.status == 200
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        late: list[object] = []

        def asked(request: Request) -> None:
            if request.url.endswith("/api/plan") and request.method == "POST":
                sent = cast(dict[str, object], request.post_data_json)
                speakers = cast(dict[str, dict[str, object]], sent["speakers"])
                late.append(speakers["left"]["x"])

        page.on("request", asked)
        held[0].continue_()
        page.wait_for_function("autosaving === null")
        page.unroute("**/api/plan")
        wait_settled(page)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        assert None not in late, "舊快照（座標空著）又拿去問了一次平面圖"
        autosave(page)
        assert _left_x(tmp_path, ROOM) == float(original)
        assert watched.page_errors == []


def test_switching_rooms_after_a_failed_save_tries_once_more(tmp_path: Path, browser: Browser) -> None:
    """第 6 條：第一次寫進去失敗（伺服器出錯），服務恢復後沒再改欄位、直接換到別間；修前離開前那一次因為「同一份沒再改」
    不重試，只剩「不存走」那一問。現在明確離開時再試一次，存得進去就不問、改動留著。"""
    _write_room109_design(tmp_path, {"zones": {}})
    _write(tmp_path, room109_document("room110"))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        page.route("**/api/schemes/room109", lambda route: route.fulfill(status=500, json={"error": "磁碟一時寫不進去"})
                   if route.request.method == "PUT" else route.continue_())
        moved = round(_left_x(tmp_path, ROOM) + 0.1, 3)
        _commit(page, "#speaker-left-x", str(moved))
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "stuck")
        page.unroute("**/api/schemes/room109")
        scheme_open_button(page, "room110").click()
        page.wait_for_function("openedId === 'room110'")
        expect(page.locator("#leave-edits")).to_be_hidden()
        assert _left_x(tmp_path, ROOM) == moved
        assert watched.page_errors == []


def test_a_huge_name_suffix_still_finds_the_next_free_name(tmp_path: Path, browser: Browser) -> None:
    """第 8 條：尾碼到 2^53 時一般數字加一不會變，換名字重試就一直拿到同一個、分頁卡死。把頁面那一支原封搬進背景執行緒跑，
    三秒沒回就算卡死（修前回「卡住」）。"""
    _write_room109_design(tmp_path, {"zones": {}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        found = page.evaluate("""async () => {
            const code = `const schemeNames = []; const finishedNames = new Set(); ${nextFreeName.toString()}
                onmessage = event => postMessage(nextFreeName(event.data[0], new Set(event.data[1])));`;
            const worker = new Worker(URL.createObjectURL(new Blob([code])));
            const answer = new Promise(done => { worker.onmessage = event => done(event.data); });
            worker.postMessage(["a-9007199254740990", ["a-9007199254740991", "a-9007199254740992"]]);
            const stuck = new Promise(done => setTimeout(() => done("卡住"), 3000));
            const out = await Promise.race([answer, stuck]);
            worker.terminate();
            return out;
        }""")
        assert found == "a-9007199254740993"
        assert watched.page_errors == []
