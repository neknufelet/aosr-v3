"""真瀏覽器考 03 貼什麼左欄收乾淨（#1742）：
① 沒有替身時「開始挑材料」可按、小字在、頁面沒有任何路徑字、沒有「原本的房間」與替身大表；
② 按下去按鈕下顯示「先準備中」，頂端正在算出現「挑材料中（先準備）」且連回 /gradient?scheme=<方案>；
③ 準備失敗左欄一句白話、沒有路徑、失敗細節的「輸出最後幾行」預設收起；
④ 有替身時小字不出現。

API 用 page.route 編假資料，伺服器與房間資料皆為考卷自編。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _data, _serve, _tick
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher

PATH_LIKE = re.compile(r"/tmp/|/home/|/data/|surrogates/slots|surrogate\.npz|替身放在")
PREPARE_HINT = "這份切法第一次挑，會先自己準備（要多花一些時間），之後就直接開始。"


def _mock_plan(page: Page, *, found: bool) -> None:
    def handle(route: Route) -> None:
        real = route.fetch()
        body = real.json()
        body["surrogate"] = {
            "found": found,
            "slot": "/tmp/fake-slot-should-never-appear/surrogates/slots/abc",
            "missing": [] if found else ["替身模型", "替身說明檔（manifest）", "留出驗證收據"],
            "message": None if found else "要先建替身",
        }
        route.fulfill(status=200, json=body)

    page.route(f"**/api/gradient/schemes/{NAME}/plan", handle)


def test_no_surrogate_left_column_clean_start_enabled_and_hint_shown(browser: Browser, tmp_path: Path) -> None:
    """① 沒有替身時按鈕可按、小字在、頁面沒有任何路徑字、沒有「原本的房間」與替身大表。"""
    data_dir = _data(tmp_path, surrogate=False)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _mock_plan(page, found=False)
        page.reload()
        expect(page.locator("#start")).to_be_visible()
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#prepare-hint")).to_be_visible()
        expect(page.locator("#prepare-hint")).to_have_text(PREPARE_HINT)
        for gone in ("#baseline-block", "#surrogate-block", "#surrogate-line", "#build-surrogate",
                     "#surrogate-history", "#surrogate-slot", "#job-baseline-warning", "#job-rebuild"):
            expect(page.locator(gone)).to_have_count(0)
        # 預算兩格搬進「進階」
        expect(page.locator("#run-options #max-full-solves")).to_have_count(1)
        expect(page.locator("#run-options #stop-residual")).to_have_count(1)
        body_text = page.locator("body").inner_text()
        assert "原本的房間" not in body_text
        assert not PATH_LIKE.search(body_text), body_text
        _clean(page, watched.page_errors + watched.console_errors)


def test_clicking_start_shows_preparing_progress_and_top_running_bar(browser: Browser, tmp_path: Path) -> None:
    """② 按下去顯示「先準備中」，頂端那條出現「挑材料中（先準備）」且點了回 /gradient?scheme=<方案>。"""
    data_dir = _data(tmp_path, surrogate=False)
    state: dict[str, object] = {"prepare": None, "builds": [], "busy": None}
    sent_bodies: list[dict[str, object]] = []

    def on_start(route: Route) -> None:
        sent_bodies.append(json.loads(route.request.post_data or "{}"))
        prep = {
            "scheme_id": NAME, "build_id": "1" * 32, "state": "preparing", "build_state": "building",
            "created_at": 100.0, "can_stop": True, "message": "", "job_id": None, "log_tail": [],
            "progress_text": "先準備中：完整解快照、補點、投影 12/1000",
        }
        build = {
            "build_id": "1" * 32, "scheme_id": NAME, "state": "building", "state_text": "建替身：完整解快照、補點、投影",
            "created_at": 100.0, "unit": f"aosr-gradient-surrogate-{'1' * 32}", "actions": {"stop": True},
            "request": {}, "progress": {"phase": "building", "full_solves": 12, "max_full_solves": 1000},
            "log_tail": [],
        }
        state["prepare"] = prep
        state["builds"] = [build]
        state["busy"] = build["unit"]
        route.fulfill(status=200, json={"preparing": True, "scheme_id": NAME, "prepare": prep, "build": build})

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _mock_plan(page, found=False)
        page.route(f"**/api/gradient/schemes/{NAME}/start*", on_start)
        page.route("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": state["busy"], "busy_problem": None, "prepare": state["prepare"]}))
        page.route("**/api/gradient/surrogates", lambda route: route.fulfill(
            status=200, json={"builds": state["builds"]}))
        page.route("**/api/gradient/prepare", lambda route: route.fulfill(
            status=200, json={"prepare": state["prepare"], "busy": state["busy"]}))
        page.reload()
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        assert sent_bodies and sent_bodies[-1].get("prepare") is True
        expect(page.locator("#prepare-progress")).to_be_visible()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 12/1000")
        expect(page.locator("#stop-prepare")).to_be_visible()
        _tick(page)
        top = page.locator("#top-running")
        expect(top).to_have_text(f"正在算 {NAME} · 挑材料中（先準備）　回去看 ▸")
        expect(top).to_have_attribute("href", f"/gradient?scheme={NAME}")
        _clean(page, watched.page_errors + watched.console_errors)


def test_prepare_failure_shows_plain_reason_and_collapsed_log_without_paths(browser: Browser, tmp_path: Path) -> None:
    """③ 準備失敗左欄一句白話、沒有路徑、失敗細節裡有預設收起的「輸出最後幾行」。"""
    data_dir = _data(tmp_path, surrogate=False)
    failed = {
        "scheme_id": NAME, "build_id": "2" * 32, "state": "failed", "build_state": "not_validated",
        "created_at": 100.0, "can_stop": False, "job_id": None,
        "message": "準備好了但留出驗證沒過，這份模型不能用",
        "progress_text": "",
        "log_tail": ["留出驗證第 3 組超出門檻", "詳情存於 " + "/" + "tmp/secret/should-stay-collapsed"],
    }
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _mock_plan(page, found=False)
        page.route("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": None, "busy_problem": None, "prepare": failed}))
        page.route("**/api/gradient/prepare", lambda route: route.fulfill(
            status=200, json={"prepare": failed, "busy": None}))
        page.reload()
        expect(page.locator("#start-message")).to_have_text("準備好了但留出驗證沒過，這份模型不能用")
        body_text = page.locator("body").inner_text()
        assert not PATH_LIKE.search(body_text), body_text
        assert "not_validated" not in body_text
        details = page.locator("#prepare-failure-details")
        expect(details).to_be_visible()
        expect(details).not_to_have_attribute("open", "")
        expect(details.locator("summary")).to_have_text("輸出最後幾行")
        details.locator("summary").click()
        expect(page.locator("#prepare-log")).to_contain_text("留出驗證第 3 組超出門檻")
        _clean(page, watched.page_errors + watched.console_errors)


def test_existing_surrogate_hides_prepare_hint(browser: Browser, tmp_path: Path) -> None:
    """④ 有替身時小字不出現，「開始挑材料」可按。"""
    data_dir = _data(tmp_path, surrogate=True)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _mock_plan(page, found=True)
        page.reload()
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#prepare-hint")).to_have_count(1)
        expect(page.locator("#prepare-hint")).to_be_hidden()
        assert urlsplit(page.url).path == "/gradient"
        _clean(page, watched.page_errors + watched.console_errors)
