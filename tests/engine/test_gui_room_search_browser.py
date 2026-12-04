"""01 頁底搜房型（#1342 設計稿 v50 起）真網頁：按鈕跟著有沒有範圍換字、開跑送的設定、搜房型結果點一間 3D 與頻響一起換、
「用第 N 間，下一步」把那一間填回表單存好再去 02（不再帶範圍）。

細算完的那一場用考卷的假計算建（test_stage_one_shortlist 的 _finished），答案照考卷自己讀的細算結果檔。"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.search.store import SearchStore, refine_result_name
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_stage_one_shortlist import _finished

JOB = "9" * 32


def _finished_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> Path:
    """一場細算完的搜房型，掛在 ROOM 這一份方案底下（網頁的工作檔照 search_jobs.py 的格式）。"""
    store = _finished(tmp_path / "work", monkeypatch, budget=8, top_n=5)
    target = data_dir / "searches" / store.path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(store.path), str(target))
    job = data_dir / "search-jobs" / JOB
    (job / "steps").mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"schema_version": "aosr.gui.search_job.v1", "job_id": JOB, "scheme_id": ROOM,
                                              "created_at": time.time(), "stage_one": True, "steps": []}), encoding="utf-8")
    (job / "search.id").write_text(store.path.name + "\n", encoding="utf-8")
    # 開跑那一刻方案的耳高就是那一場的耳高（room_search_settings 照方案填）：方案這一份對齊那一場，像真的從這一份開跑。
    path = data_dir / "schemes" / f"{ROOM}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    points = document["receiver_set"]["points"]
    lift = store.settings.layout.ear_height_m - next(point for point in points if point["role"] == "primary")["position_m"][2]
    for point in points:
        point["position_m"][2] += lift
    path.write_text(json.dumps(document), encoding="utf-8")
    return target


def _top(folder: Path) -> list[int]:
    raw = json.loads((folder / "stage_one_refine.json").read_bytes())
    ranks = {seat["trial_number"]: seat["refine_rank"] for seat in raw["results"]}
    return sorted((seat["trial_number"] for seat in raw["selection"]["candidates"] if "top_n" in seat["roles"]),
                  key=lambda number: ranks[number])


def test_button_follows_the_range_and_sends_the_whole_room_search(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        go, budget = page.locator("#room-search"), page.locator("#room-search-budget")
        expect(go).to_have_text("確認，算這間房")
        expect(budget).to_be_hidden()
        page.locator("#room-max-Lx").fill("8.5")
        expect(go).to_have_text("確認，開始搜房型")
        expect(budget).to_have_value("150")  # 進階參數清單的預設
        expect(page.locator("#room-search-eta")).to_have_text("約 7 小時")  # 150 × 2.9 分鐘
        budget.fill("40")
        expect(page.locator("#room-search-eta")).to_have_text("約 2 小時")
        sent: list[object] = []

        def fake(route: Route) -> None:
            sent.append(json.loads(route.request.post_data or "null"))
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

        page.route("**/room-search", fake)
        go.click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent == [{"room_range": {"Lx": {"low": 7, "high": 8.5}}, "budget": 40}]
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors  # 只有考卷攔下的那一次


def test_results_strip_switches_3d_and_curve_and_adopts_the_room(tmp_path: Path, browser: Browser,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    top = _top(folder)
    rooms = [json.loads((folder / refine_result_name(number)).read_bytes())["scheme"]["scene"]["room_m"] for number in top]
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        rows = page.locator("#room-search-list button")
        expect(rows).to_have_count(len(top))
        expect(rows.nth(0)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#room-search-chart svg polyline")).to_have_count(2)  # 左右聲道各一條
        rows.nth(1).click()
        expect(rows.nth(1)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間，下一步")
        assert page.evaluate("window.room3dScheme().scene.room_m") == rooms[1]
        rows.nth(0).click()
        chosen = page.evaluate("window.room3dScheme().scene.room_m")
        with page.expect_request(lambda request: "/search-start?" in request.url) as went:
            page.locator("#to-step-02").click()
        assert "Lx" not in parse_qs(urlsplit(went.value.url).query)  # 房間定了：不再帶範圍去 02
        stored = json.loads((data / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert stored["scene"]["room_m"] == pytest.approx(chosen)
        _assert_quiet(watched)


def test_rooms_found_for_another_mode_are_not_written_back_after_the_mode_changed(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審 #1557 第 1 條：搜完再換模式（耳高換了），「用第 1 間，下一步」不准把舊模式的座位與耳高存回方案、不去 02。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    searched = SearchStore.open(folder).settings.layout.ear_height_m
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(len(_top(folder)))
        other = "listening" if searched != 1.05 else "working"
        with page.expect_response(lambda response: response.url.endswith("/api/input-edit")):
            page.locator(f"#shortcut-{other}").click()
        expect(page.locator(f"#shortcut-{other}")).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("!inputBusy")
        # 換模式那一下改完表單就放開，接著才問平面圖，回來寫「檢查通過」：伺服器慢時這一句晚到，蓋掉下面按下去那一句。
        # 先等頂條記的那一次檢查對上現在這一次改動再按（跟 test_gui_furniture_plan_edit_browser.py 轉一下那一處同一個等法）。
        # 上一行 !inputBusy 不能拿掉：要先等換模式改完表單，這一行才不會拿換之前那一次的記號就放行。
        page.wait_for_function("planShownFor.scheme === scheme && planShownFor.revision === editRevision")
        page.locator("#to-step-02").click()
        expect(page.locator("#messages")).to_contain_text("這幾間是照另一個模式搜的")
        assert "/search-start" not in page.url
        page.wait_for_function("!inputBusy")
        # 表單留在換過的模式（耳高照那個模式），沒有被那一間的座位蓋回去。
        assert page.evaluate("collect().receiver_set.points.find((point) => point.role === 'primary').position_m[2]") != searched
        _assert_quiet(watched)


def test_a_late_check_from_the_mode_change_does_not_cover_the_warning(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """換模式那一下問的平面圖檢查晚回來（伺服器慢）：不能把之後按「用第 1 間，下一步」寫的警告蓋成「檢查通過」。
    頂條照樣記那一次檢查（檢查本身照收），只是訊息列不拿舊的回話蓋掉它出發之後才寫的那一句。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    searched = SearchStore.open(folder).settings.layout.ear_height_m
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(len(_top(folder)))
        other = "listening" if searched != 1.05 else "working"
        held: list[Route] = []

        def hold_first(route: Route) -> None:
            if held:
                route.continue_()
            else:
                held.append(route)

        page.route("**/api/plan", hold_first)
        with page.expect_request("**/api/plan"):
            page.locator(f"#shortcut-{other}").click()
        # 壓著那一次是第幾號（refreshPlan 開頭取的 planSeq）：它一送出就記，之後換模式自己要是又問一次也抓得到。
        # 回來時比這一把，不是最新就整筆丟掉。
        turn = page.evaluate("planSeq")
        expect(page.locator(f"#shortcut-{other}")).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("!inputBusy")
        assert len(held) == 1
        page.locator("#to-step-02").click()
        warning = "這幾間是照另一個模式搜的"
        expect(page.locator("#messages")).to_contain_text(warning)
        shown = "planShownFor.scheme === scheme && planShownFor.revision === editRevision"
        assert not page.evaluate(shown), "頂條要還在等換模式那一次檢查，下面等的才是它晚回來那一下"
        # 中間要是又取了一次號（又問了一次檢查），壓著那一次就不是最新、回來整筆丟掉，下面幾行會沒考到就過。
        # 比號碼、不數請求：自動存檔每秒那一下存之前也問 /api/plan（autosavePlanCheck），它不取號、不動頂條，
        # 落在這段空檔裡是運氣（雲端 #1637 shard-d 數到 2），不是壓著那一次被作廢。
        assert page.evaluate("planSeq") == turn
        with page.expect_response("**/api/plan"):
            held[0].continue_()
        page.wait_for_function(shown)
        assert warning in page.locator("#messages").inner_text()
        assert page.locator("#check-state").get_attribute("data-kind") != "pending"
        assert "/search-start" not in page.url
        _assert_quiet(watched)
