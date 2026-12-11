"""真瀏覽器考 03 貼什麼左欄收乾淨（#1742）：
① 沒有替身時「開始挑材料」可按、小字在、頁面沒有任何路徑字、沒有「原本的房間」與替身大表；
② 按下去按鈕下顯示「先準備中」，頂列搜尋清單顯示挑材料正在準備且連回 /gradient?scheme=<方案>；
③ 準備失敗左欄一句白話、沒有路徑、失敗細節的「輸出最後幾行」預設收起；
④ 有替身時小字不出現。

API 用 page.route 編假資料，伺服器與房間資料皆為考卷自編。"""
from __future__ import annotations

import json
import re
import time

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Error, Page, Route, expect

from tests.engine.test_gui_browser import Watched, _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _data, _serve, _tick
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher

PATH_LIKE = re.compile(r"/tmp/|/home/|/data/|surrogates/slots|surrogate\.npz|替身放在")
PREPARE_HINT = "這份切法第一次挑，會先自己準備（要多花一些時間），之後就直接開始。"


PLAN = f"**/api/gradient/schemes/{NAME}/plan"


_Held = Route | tuple[Route, dict[str, object]]


class _Routes:
    """追蹤這一題的攔截，讓 _open 維持 Chromium 攔截用的路由繼續掛著。"""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.registered: list[tuple[str, Callable[[Route], None]]] = []
        self.running = 0
        self.closing = False

    def add(self, pattern: str, handler: Callable[[Route], None], *, times: int | None = None) -> None:
        def counted(route: Route) -> None:
            if self.closing:
                route.fallback()
                return
            self.running += 1
            try:
                handler(route)
            finally:
                self.running -= 1

        self.page.route(pattern, counted, times=times)
        self.registered.append((pattern, counted))

    def release_and_wait(self, held: Sequence[_Held]) -> list[Exception]:
        self.closing = True
        errors: list[Exception] = []
        released = 0
        deadline = time.monotonic() + 10.0
        # 進行中的處理器也可能在等待期間把請求加入 held。
        while released < len(held) or self.running:
            for entry in held[released:]:
                route = entry[0] if isinstance(entry, tuple) else entry
                released += 1
                try:
                    route.continue_()
                except Exception as error:
                    if not (isinstance(error, Error) and "already handled" in str(error)):
                        errors.append(error)
            if self.running:
                try:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"解除攔截前仍有 {self.running} 個處理器在執行")
                    self.page.wait_for_timeout(20)
                except Exception as error:
                    errors.append(error)
                    break
        return errors


@contextmanager
def _closing(watched: Watched, *, held: Sequence[_Held] = (),
             ignore_console: str | None = None) -> Iterator[_Routes]:
    """放行扣住的請求，等處理器完成，再解除這一題的攔截並檢查頁面。"""
    page = watched.page
    routes = _Routes(page)
    body_error: BaseException | None = None
    try:
        yield routes
    except BaseException as error:
        body_error = error
        raise
    finally:
        errors: list[BaseException] = []
        try:
            errors.extend(routes.release_and_wait(held))
        except Exception as error:
            errors.append(error)
        for pattern, handler in routes.registered:
            try:
                page.unroute(pattern, handler)
            except Exception as error:
                errors.append(error)
        console = watched.console_errors if ignore_console is None else [
            error for error in watched.console_errors if ignore_console not in error]
        try:
            _clean(page, watched.page_errors + console)
        except Exception as error:
            errors.append(error)
        if errors:
            if body_error is not None:
                errors.insert(0, body_error)
            raise BaseExceptionGroup("瀏覽器考卷收尾失敗", errors) from None


def _mock_plan(routes: _Routes, *, found: bool) -> None:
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

    routes.add(PLAN, handle)


def test_no_surrogate_left_column_clean_start_enabled_and_hint_shown(browser: Browser, tmp_path: Path) -> None:
    """① 沒有替身時按鈕可按、小字在、頁面沒有任何路徑字、沒有「原本的房間」與替身大表。"""
    data_dir = _data(tmp_path, surrogate=False)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched) as routes:
        page = watched.page
        _mock_plan(routes, found=False)
        page.reload(wait_until="networkidle")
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


def test_clicking_start_shows_preparing_progress_and_top_running_bar(browser: Browser, tmp_path: Path) -> None:
    """② 按下去顯示「先準備中」，頂列搜尋清單標出正在準備的這一筆，且「看進度」連到 /gradient?scheme=<方案>。"""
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

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched) as routes:
        page = watched.page
        _mock_plan(routes, found=False)
        routes.add(f"**/api/gradient/schemes/{NAME}/start*", on_start)
        routes.add("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": state["busy"], "busy_problem": None, "prepare": state["prepare"]}))
        routes.add("**/api/gradient/surrogates", lambda route: route.fulfill(
            status=200, json={"builds": state["builds"]}))
        routes.add("**/api/gradient/prepare", lambda route: route.fulfill(
            status=200, json={"prepare": state["prepare"], "busy": state["busy"]}))
        page.reload(wait_until="networkidle")
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        assert sent_bodies and sent_bodies[-1].get("prepare") is True
        expect(page.locator("#prepare-progress")).to_be_visible()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 12/1000")
        expect(page.locator("#stop-prepare")).to_be_visible()
        _tick(page)
        button = page.get_by_role("button", name="搜過的搜尋")
        expect(button).to_contain_text("・1 筆在跑")
        button.click()
        row = page.locator("#search-history-panel .history-row").filter(has_text=NAME)
        expect(row.locator(".history-name")).to_have_text(NAME)
        expect(row.locator(".history-status")).to_have_text("還在跑")
        expect(row.locator(".history-meta")).to_contain_text("挑材料")
        expect(row.get_by_text("正在準備挑材料需要的資料。")).to_be_visible()
        expect(row.get_by_role("link", name="看進度")).to_have_attribute("href", f"/gradient?scheme={NAME}")


def test_prepare_failure_shows_plain_reason_and_collapsed_log_without_paths(browser: Browser, tmp_path: Path) -> None:
    """③ 與修補 B：準備失敗左欄一句白話、沒有路徑、失敗細節收起；就算預覽回覆晚到也不准清掉失敗那一句。"""
    data_dir = _data(tmp_path, surrogate=False)
    failed = {
        "scheme_id": NAME, "build_id": "2" * 32, "state": "failed", "build_state": "not_validated",
        "created_at": 100.0, "can_stop": False, "job_id": None,
        "message": "準備好了但留出驗證沒過，這份模型不能用",
        "progress_text": "",
        "log_tail": ["留出驗證第 3 組超出門檻", "詳情存於 " + "/" + "tmp/secret/should-stay-collapsed"],
    }
    held_plans: list[tuple[Route, dict[str, object]]] = []

    def hold_plan(route: Route) -> None:
        real = route.fetch()
        body = real.json()
        body["surrogate"] = {
            "found": False,
            "slot": "/tmp/fake-slot-should-never-appear/surrogates/slots/abc",
            "missing": ["替身模型", "替身說明檔（manifest）", "留出驗證收據"],
            "message": "要先建替身",
        }
        held_plans.append((route, body))

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched, held=held_plans) as routes:
        page = watched.page
        routes.add(PLAN, hold_plan)
        routes.add("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": None, "busy_problem": None, "prepare": failed}))
        routes.add("**/api/gradient/prepare", lambda route: route.fulfill(
            status=200, json={"prepare": failed, "busy": None}))
        page.reload()
        # 扣住預覽回覆，先確認失敗那一句已經畫進 start-message（start-block 尚 hidden，先看 text_content）
        for _ in range(200):
            if held_plans:
                break
            page.wait_for_timeout(25)
        assert held_plans, "沒有扣到 /plan 請求"
        expect(page.locator("#start-message")).to_have_text("準備好了但留出驗證沒過，這份模型不能用")
        # 放行晚到的預覽回覆：start-block 顯示出來，失敗那一句不准被清掉
        route, body = held_plans.pop(0)
        route.fulfill(status=200, json=body)
        expect(page.locator("#start")).to_be_visible()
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
        for extra_route, extra_body in held_plans:
            extra_route.fulfill(status=200, json=extra_body)
        held_plans.clear()


def test_stale_prepare_message_survives_late_preview_reply(browser: Browser, tmp_path: Path) -> None:
    """修補 B：「準備好了，但方案在準備時改過，看過再按一次」也不會被晚到的預覽回覆清掉。"""
    data_dir = _data(tmp_path, surrogate=False)
    stale = {
        "scheme_id": NAME, "build_id": "3" * 32, "state": "stale", "build_state": "installed",
        "created_at": 100.0, "can_stop": False, "job_id": None,
        "message": "準備好了，但方案在準備時改過，看過再按一次",
        "progress_text": "", "log_tail": [],
    }
    held_plans: list[tuple[Route, dict[str, object]]] = []

    def hold_plan(route: Route) -> None:
        real = route.fetch()
        held_plans.append((route, real.json()))

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched, held=held_plans) as routes:
        page = watched.page
        routes.add(PLAN, hold_plan)
        routes.add("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": None, "busy_problem": None, "prepare": stale}))
        page.reload()
        for _ in range(200):
            if held_plans:
                break
            page.wait_for_timeout(25)
        assert held_plans
        expect(page.locator("#start-message")).to_have_text("準備好了，但方案在準備時改過，看過再按一次")
        route, body = held_plans.pop(0)
        route.fulfill(status=200, json=body)
        expect(page.locator("#start")).to_be_visible()
        expect(page.locator("#start-message")).to_have_text("準備好了，但方案在準備時改過，看過再按一次")
        for extra_route, extra_body in held_plans:
            extra_route.fulfill(status=200, json=extra_body)
        held_plans.clear()


def test_typed_budget_sent_even_when_surrogate_defaults_arrive_late(browser: Browser, tmp_path: Path) -> None:
    """審查 A7：建模預設晚到時，使用者已填的完整解預算與停止殘差按開始會照送、不會被丟掉。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, "about:blank", fake_clock=True) as watched, \
            _closing(watched, held=held) as routes:
        page = watched.page
        routes.add(f"**/api/gradient/schemes/{NAME}/surrogate/plan", lambda route: held.append(route), times=1)
        page.goto(f"{url}/gradient?scheme={NAME}")
        expect(page.locator("#start")).to_be_enabled()
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "沒有扣到 surrogate/plan"
        page.locator("#run-options summary").click()
        page.locator("#max-full-solves").fill("1500")
        page.locator("#stop-residual").fill("0.002")
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as started:
            page.locator("#start").click()
        assert started.value.ok, started.value.text()
        sent = json.loads(started.value.request.post_data or "{}")
        assert sent.get("max_full_solves") == 1500, sent
        assert sent.get("stop_residual") == 0.002, sent
        argv = launcher.launched[-1][1]
        assert argv[argv.index("--max-full-solves") + 1] == "1500"
        assert argv[argv.index("--stop-residual") + 1] == "0.002"
        held.pop(0).continue_()


def test_gate_refusal_on_same_page_immediately_shows_rebuild_note(browser: Browser, tmp_path: Path) -> None:
    """審查 A9：用可用替身開跑，留在同一頁等到工作變成替身核不過，左欄不重整就立刻顯示重建提示。"""
    from tests.engine.test_gui_gradient_browser import REFUSED
    from tests.engine.test_gui_gradient_jobs import _finish

    data_dir = _data(tmp_path, surrogate=True)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#rebuild-note")).to_be_hidden()
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as started:
            page.locator("#start").click()
        job_view = started.value.json()
        job_id = str(job_view["job_id"])
        expect(page.locator("#job-state")).to_contain_text("開跑前核對中")
        (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
        _finish(data_dir, launcher, job_view, 1)
        _tick(page)
        expect(page.locator("#job-state")).to_contain_text("替身核不過")
        expect(page.locator("#rebuild-note")).to_be_visible()
        expect(page.locator("#rebuild-note")).to_have_text("替身要重建，按開始挑材料就會先重建")
        _clean(page, watched.page_errors + watched.console_errors)


def test_external_busy_unit_shows_plain_chinese_without_service_code(browser: Browser, tmp_path: Path) -> None:
    """修補 C：別處計算忙碌時左欄用白話（別處正在建替身／別處正在挑材料／別處的計算正在跑），不出現英文服務代號與 title。"""
    data_dir = _data(tmp_path, surrogate=True)
    busy_state: dict[str, str | None] = {"busy": f"aosr-gradient-surrogate-{'a' * 32}"}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched) as routes:
        page = watched.page
        routes.add("**/api/gradient/jobs", lambda route: route.fulfill(
            status=200, json={"jobs": [], "busy": busy_state["busy"], "busy_problem": None, "prepare": None}))
        routes.add("**/api/gradient/surrogates", lambda route: route.fulfill(status=200, json={"builds": []}))
        cases = [
            (f"aosr-gradient-surrogate-{'a' * 32}", "別處正在建替身"),
            (f"aosr-gradient-{'b' * 32}-0", "別處正在挑材料"),
            ("external-unknown-worker-99", "別處的計算正在跑"),
        ]
        for raw_unit, expected_text in cases:
            busy_state["busy"] = raw_unit
            _tick(page)
            line = page.locator("#busy-line")
            expect(line).to_be_visible()
            expect(line).to_have_text(expected_text)
            assert "aosr-" not in line.inner_text()
            assert raw_unit not in line.inner_text()
            assert line.get_attribute("title") is None
            assert line.locator("[title]").count() == 0


def test_existing_surrogate_hides_prepare_hint(browser: Browser, tmp_path: Path) -> None:
    """④ 有替身時小字不出現，「開始挑材料」可按。"""
    data_dir = _data(tmp_path, surrogate=True)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched) as routes:
        page = watched.page
        _mock_plan(routes, found=True)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/plan"):
            page.reload(wait_until="networkidle")
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#prepare-hint")).to_have_count(1)
        expect(page.locator("#prepare-hint")).to_be_hidden()
        assert urlsplit(page.url).path == "/gradient"


def test_gate_refusal_auto_preview_retries_after_transient_503(browser: Browser, tmp_path: Path) -> None:
    """複查 A9／N4：閘門拒收後首次自動重新預覽遇暫時 503 時，下一次輪詢會重試並更新成要重建，不停在舊的有替身狀態。"""
    from tests.engine.test_gui_gradient_browser import REFUSED
    from tests.engine.test_gui_gradient_jobs import _finish

    data_dir = _data(tmp_path, surrogate=True)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched, \
            _closing(watched, ignore_console="status of 503") as routes:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#rebuild-note")).to_be_hidden()
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as started:
            page.locator("#start").click()
        job_view = started.value.json()
        job_id = str(job_view["job_id"])
        expect(page.locator("#job-state")).to_contain_text("開跑前核對中")

        # 第一次自動重新預覽回暫時性 503，之後恢復正常
        plan_hits = 0

        def flaky_plan(route: Route) -> None:
            nonlocal plan_hits
            plan_hits += 1
            if plan_hits == 1:
                route.fulfill(status=503, json={"error": "暫時連不到預覽服務"})
            else:
                route.continue_()

        routes.add(PLAN, flaky_plan)
        (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
        _finish(data_dir, launcher, job_view, 1)

        # 第一次輪詢：看到拒收，首次自動重新預覽吃到 503
        _tick(page)
        expect(page.locator("#job-state")).to_contain_text("替身核不過")
        expect(page.locator("#form-message")).to_contain_text("暫時連不到預覽服務")
        assert plan_hits == 1

        # 第二次輪詢：服務已恢復，會再次自動重新預覽並顯示重建提示
        _tick(page)
        expect(page.locator("#rebuild-note")).to_be_visible()
        expect(page.locator("#rebuild-note")).to_have_text("替身要重建，按開始挑材料就會先重建")
        assert plan_hits >= 2


def test_cleanup_attempts_all_steps_even_when_releasing_a_route_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1746 L6：放行失敗後，仍要放行其餘請求、解除攔截並檢查頁面。"""
    calls: list[str] = []
    page = Mock(spec=Page)
    def unroute(pattern: str, _handler: Callable[[Route], None]) -> None:
        calls.append(f"解除 {pattern}")
        if pattern == PLAN:
            raise Error("解除故意失敗")

    page.unroute.side_effect = unroute
    already_handled = Mock(spec=Route)
    already_handled.continue_.side_effect = Error("Route is already handled!")
    broken = Mock(spec=Route)
    broken.continue_.side_effect = Error("放行故意失敗")
    later = Mock(spec=Route)
    later.continue_.side_effect = lambda: calls.append("放行下一筆")
    monkeypatch.setattr(f"{__name__}._clean", lambda *_args: calls.append("檢查頁面"))

    with pytest.raises(ExceptionGroup) as caught:
        with _closing(Watched(page), held=[already_handled, broken, later]) as routes:
            routes.add(PLAN, lambda route: route.continue_())
            routes.add("**/api/gradient/jobs", lambda route: route.continue_())
            raise AssertionError("考卷故意失敗")

    assert calls == ["放行下一筆", f"解除 {PLAN}", "解除 **/api/gradient/jobs", "檢查頁面"]
    assert [str(error) for error in caught.value.exceptions] == ["考卷故意失敗", "放行故意失敗", "解除故意失敗"]


def test_cleanup_still_runs_when_an_assertion_fails_before_it(
        browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1746 L6：放行扣住的請求後，等另一條攔截的處理器回覆，再解除兩條攔截。"""
    data_dir = _data(tmp_path, surrogate=False)
    held: list[Route] = []
    held_url = "/api/gradient/jobs?cleanup=held"
    blocked_url = "/api/gradient/surrogates?cleanup=blocked"
    events: list[str] = []

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}") as watched:
        page = watched.page
        unroute = page.unroute

        def record_unroute(pattern: str, handler: Callable[[Route], None] | None = None) -> None:
            events.append("解除攔截")
            unroute(pattern, handler)

        def block_until_held_request_gets_its_response(route: Route) -> None:
            events.append("處理器開始")
            page.wait_for_function("window.cleanupHeldStatus === 200")
            route.fulfill(status=200, body="攔截回覆")
            events.append("處理器結束")

        monkeypatch.setattr(page, "unroute", record_unroute)
        with pytest.raises(AssertionError, match="考卷故意失敗"):
            with _closing(watched, held=held) as routes:
                routes.add(f"**{held_url}", held.append)
                routes.add(f"**{blocked_url}", block_until_held_request_gets_its_response)
                page.evaluate("""([held, blocked]) => {
                    fetch(held).then(response => { window.cleanupHeldStatus = response.status; });
                    window.cleanupBlockedBody = fetch(blocked).then(response => response.text());
                }""", [held_url, blocked_url])
                for _ in range(200):
                    if held and events:
                        break
                    page.wait_for_timeout(25)
                assert held and events == ["處理器開始"]
                assert False, "考卷故意失敗"

        assert events == ["處理器開始", "處理器結束", "解除攔截", "解除攔截"]
        assert page.evaluate("window.cleanupHeldStatus") == 200
        assert page.evaluate("window.cleanupBlockedBody") == "攔截回覆"
        held_count = len(held)
        assert page.evaluate("""async urls => Promise.all(urls.map(async url => {
            const response = await fetch(url);
            return response.status;
        }))""", [held_url, blocked_url]) == [200, 200]
        assert len(held) == held_count and events.count("處理器開始") == 1
