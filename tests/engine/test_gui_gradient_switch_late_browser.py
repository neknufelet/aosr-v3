from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.gui.zone_design import write_design
from tests.engine._input_page_steps import no_autosave
from tests.engine._input_step import show_step
from tests.engine._gradient_page_steps import back_to_map, open_another, pick_record
from tests.engine.test_gui_browser import _open, _serve as _serve_input, browser as browser
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data, _plan_posts, _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _design
from tests.engine.test_gui_gradient_switch_browser import (
    JOBS_PATH, ONE_ZONE, SECOND, _add_scheme, _fail_reply, _flush, _hold_plan, _hold_reply, _install_and_poll,
    _refused_job, _release, _release_reply, _stopped_job, _switch,
)
from tests.engine.test_gui_input_auto_check_3_browser import _ceiling_room
from tests.engine.test_gui_input_auto_check_browser import _opened
from tests.engine.test_gui_input_clear_undo_browser import _until_held

START_PATH = f"/api/gradient/schemes/{NAME}/start"
PLAN_PATH = f"/api/gradient/schemes/{NAME}/plan"
START_ERROR = "開跑失敗，請稍後再試"


def _start_waiting(page: Page) -> list[Route]:
    """攔住開跑請求，等它送出去、而且真的攔到手才回來。「送出去」的通知比攔截的回呼早到：只等前一個，機器忙時清單還是空的（#2126）。"""
    held = _hold_reply(page, START_PATH)
    with page.expect_request(lambda request: urlsplit(request.url).path == START_PATH):
        page.locator("#start").click()
    _until_held(page, held, "開跑請求送出去了，卻沒有攔到")
    return held


def _look_at_job(page: Page, job: str) -> None:
    pick_record(page, job)


def test_a_late_start_error_stays_visible_after_selecting_a_job(browser: Browser, tmp_path: Path) -> None:
    """換看的工作屬於乙，開跑方案仍是甲，甲的開跑錯誤要顯示。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    old = _stopped_job(data_dir, launcher, SECOND)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        held = _start_waiting(page)
        _look_at_job(page, old)
        expect(page.locator("#job-title")).to_contain_text(old[:8])
        expect(page.locator("#scheme-pick")).to_have_value(NAME)
        with page.expect_response(lambda reply: urlsplit(reply.url).path == START_PATH) as event:
            held[0].fulfill(status=409, json={"error": START_ERROR})
        event.value.finished()
        back_to_map(page)
        expect(page.locator("#start-message")).to_have_text(START_ERROR)
        expect(page.locator("#start")).to_be_enabled()


def test_rebuild_of_a_deleted_scheme_explains_why_it_cannot_start(browser: Browser, tmp_path: Path) -> None:
    """#1742：不再有 #job-rebuild 鈕；讀乙的預覽時看著已刪除方案的被拒收舊工作，仍保留乙並可在載完後開跑。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _refused_job(data_dir, launcher, NAME)
    (data_dir / "schemes" / f"{NAME}.json").unlink()
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?job={job}", fake_clock=True) as watched:
        page = watched.page
        held = _hold_plan(page, SECOND)
        _switch(page, SECOND)
        pick = page.locator("#scheme-pick")
        expect(pick.locator(f'option[value="{NAME}"]')).to_have_count(0)
        expect(page.locator("#job-rebuild")).to_have_count(0)
        _flush(page)
        expect(pick).to_have_value(SECOND)
        _until_held(page, held, "乙的預覽請求沒有攔到")
        _release(page, held, SECOND)
        expect(page.locator("#start")).to_be_enabled()


def test_start_uses_the_owner_in_its_reply_before_job_lookups(browser: Browser, tmp_path: Path) -> None:
    """開跑回話說工作歸乙，清單與單筆查詢讀不到時，返回連結和書籤先照回話。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        held = _start_waiting(page)
        _flush(page)
        accepted = held[0].fetch().json()
        job_path = f"{JOBS_PATH}/{accepted['job_id']}"
        _fail_reply(page, JOBS_PATH)
        _fail_reply(page, job_path)
        with page.expect_request(lambda request: urlsplit(request.url).path == job_path):
            held[0].fulfill(json=accepted | {"scheme_id": SECOND})
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={SECOND}&step=03")
        assert parse_qs(urlsplit(page.url).query)["jobScheme"] == [SECOND]


def test_a_late_start_success_refreshes_the_list_without_selecting_its_job(browser: Browser, tmp_path: Path) -> None:
    """看乙的舊工作時甲才開跑成功，馬上重讀清單並維持正在看的工作。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    old = _stopped_job(data_dir, launcher, SECOND)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        held = _start_waiting(page)
        with page.expect_response(lambda reply: urlsplit(reply.url).path == JOBS_PATH) as event:
            _look_at_job(page, old)
        event.value.finished()
        _flush(page)
        chosen_url = page.url
        refreshes = _hold_reply(page, JOBS_PATH)
        asked: list[str] = []
        page.on("request", lambda request: asked.append(request.url) if urlsplit(request.url).path == JOBS_PATH else None)
        _release_reply(page, held, START_PATH)
        assert asked, "開跑成功後沒有馬上重讀清單"  # 先釘住這一刻已經送出，不靠下一次輪詢；攔到手才在下一行等
        _until_held(page, refreshes, "重讀清單的請求沒有攔到")
        _release_reply(page, refreshes, JOBS_PATH)
        expect(page.locator("#job-list").get_by_text(NAME, exact=True)).to_be_visible()
        assert page.url == chosen_url


def test_selecting_a_job_clears_the_previous_start_message(browser: Browser, tmp_path: Path) -> None:
    """開跑已失敗，按「看這一跑」時收起上一次開跑的提示。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    old = _stopped_job(data_dir, launcher, NAME)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        _fail_reply(page, START_PATH)
        open_another(page)
        page.locator("#start").click()
        message = page.locator("#start-message")
        expect(message).to_have_text("暫時讀不到")
        _look_at_job(page, old)
        expect(message).to_be_empty()


@pytest.mark.parametrize("looked", ["before-reply", "during-re-preview"])
def test_a_refusal_rewritten_after_its_re_preview_respects_a_job_looked_at_meanwhile(browser: Browser, tmp_path: Path,
                                                                                     looked: str) -> None:
    """開跑被拒（409）後照現在的方案重新預覽，預覽畫好再把拒收原因寫回去（預覽會清掉開跑那一行）。
    抓（#1523 合 #1518 後複查留下）：原因已經寫上去、重新預覽還沒回來時按「看這一跑」，提示照 ``selectJob`` 收起
    （同上面收起提示那一題），預覽回來卻把舊的原因寫回去。回覆到之前就換看工作的那一種照舊要顯示（同第一題）：
    那時原因還沒寫上去、使用者沒收過，重新預覽回來也要留著。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    old = _stopped_job(data_dir, launcher, NAME)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        message = page.locator("#start-message")
        open_another(page)
        held = _start_waiting(page)
        if looked == "before-reply":
            _look_at_job(page, old)
        replans = _hold_plan(page, NAME)
        with page.expect_request(lambda request: urlsplit(request.url).path == PLAN_PATH):
            held[0].fulfill(status=409, json={"error": START_ERROR})
        expect(message).to_have_text(START_ERROR)
        if looked == "during-re-preview":
            _look_at_job(page, old)
            expect(message).to_be_empty()
        _until_held(page, replans, "重新預覽的請求沒有攔到")
        _release(page, replans, NAME)
        assert message.inner_text() == ("" if looked == "during-re-preview" else START_ERROR)


def test_the_start_request_carries_the_previewed_input_version(browser: Browser, tmp_path: Path) -> None:
    """抓（#1523 合 #1518 後複查留下）：開跑網址要帶 ``?checked=<預覽回覆的輸入版本>``，伺服器才擋得住預覽之後
    別的分頁改存的搜尋區；伺服器那一題（``test_gui_gradient_start_checked``）直接打介面，沒經過頁面，別的考卷只比路徑。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        version = page.request.post(f"{base}{PLAN_PATH}", data={}).json()["input_version"]
        assert isinstance(version, str) and version
        held = _start_waiting(page)
        assert parse_qs(urlsplit(held[0].request.url).query) == {"checked": [version]}


def test_limits_focus_waits_while_the_plan_message_changes(browser: Browser, tmp_path: Path) -> None:
    """限制鈕重查收起後，平面圖先回錯誤，限制回覆抵達時仍要還焦點。"""
    _ceiling_room(tmp_path, 0.26)
    with _serve_input(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)
        show_step(page, "03")
        limits = page.locator("#check-limits")
        expect(limits).to_be_visible()
        limits.focus()
        path = "/api/zone-limits"
        held = _hold_reply(page, path)
        _fail_reply(page, "/api/plan")
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            page.evaluate("() => { refreshPlan(undefined, true); }")
        expect(page.locator("#check-plan")).to_contain_text("平面圖沒檢查成")
        expect(limits).to_have_count(0)
        expect(page.locator("body")).to_be_focused()
        _until_held(page, held, "限制檢查的請求沒有攔到")
        _release_reply(page, held, path)
        expect(limits).to_be_focused()


def test_installing_a_different_surrogate_slot_does_not_send_a_preview(browser: Browser, tmp_path: Path) -> None:
    """甲的替身裝好了，乙用另一條頻率軸的格子，乙不用重送預覽，小字維持顯示。"""
    data_dir = _data(tmp_path, surrogate=False)
    base_scheme = _axis_scheme()
    scene = base_scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})
    other = base_scheme.model_copy(update={"scheme_id": SECOND, "scene": scene})
    (data_dir / "schemes" / f"{SECOND}.json").write_text(other.model_dump_json(), encoding="utf-8")
    write_design(data_dir, _design(ONE_ZONE).model_copy(update={"scheme_id": SECOND}), other)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        _switch(page, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        posts = _plan_posts(page)
        _install_and_poll(page, data_dir, launcher)
        expect(page.locator("#prepare-hint")).to_be_visible()
        assert posts == []
