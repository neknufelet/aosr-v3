"""結果頁左欄 3D、平面與側面切換的真瀏覽器驗證。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def _assert_text_fits(page: Page, selector: str) -> None:
    # 每個字都有框、框高小於 30 px，至少量到一個字。在頁面裡一次量完：逐個量時中途那張圖重畫（例如分區結果晚到），
    # 量到一半的字被整批換掉，bounding_box 回 None（#1699 雲端 #1731 偶發紅）。「有框」照原本 bounding_box 不是 None 的判準：
    # 排版上有框（getClientRects 不是空的，display:none 才沒有），不看 visibility。
    boxes = cast(list[dict[str, float | bool]], page.locator(selector).evaluate_all("""nodes => nodes.map(node => ({
      boxed: node.getClientRects().length > 0, height: node.getBoundingClientRect().height}))"""))
    assert boxes, selector
    for box in boxes:
        assert box["boxed"], box
        assert box["height"] < 30


# 頁面裡每支 /api/… 送出幾筆、還有幾筆沒回來（開頁前裝上，包 window.fetch，只數不改）。
COUNT_FETCHES = """(() => {
  window.__sent = {}; window.__pending = {};
  const orig = window.fetch;
  window.fetch = (...args) => {
    const key = new URL(String(args[0] instanceof Request ? args[0].url : args[0]), location.href).pathname;
    window.__sent[key] = (window.__sent[key] || 0) + 1;
    window.__pending[key] = (window.__pending[key] || 0) + 1;
    return orig(...args).finally(() => { window.__pending[key] -= 1; window.__settledAt[key] = performance.now(); });
  };
  window.__settledAt = {}; window.__planDrawnAt = 0;
  document.addEventListener('plan-drawn', event => {
    if (event.target.id === 'result-view-plan') window.__planDrawnAt = performance.now();
  }, true);
})();"""


def _count_fetches(page: Page) -> None:
    page.add_init_script(COUNT_FETCHES)


def _wait_final_plan_draw(page: Page) -> None:
    """結果到了之後頁面還會去讀分區結果（/api/results/<id>/zones），回來時平面圖整張重畫一次（時間軸實測：
    點看得到 1455 ms、分區結果回覆 1602 ms、重畫 1605 ms）。等那一筆回來之後平面圖又畫了一次，才是最後那一張。"""
    # 只看請求回來不夠：回來後還要讀內容、套用、重畫。等平面圖在那一筆回來之後真的又畫了一次（plan.js 畫完發 plan-drawn）。
    page.wait_for_function("""path => (window.__sent?.[path] || 0) >= 1 && !window.__pending[path]
      && window.__planDrawnAt > (window.__settledAt[path] ?? Infinity)""", arg=f"/api/results/{RUN_ID}/zones")


def _tallest_text(page: Page) -> float:
    """平面圖上最高的那個字（框高，px）；一個字都沒有就是 0。"""
    return float(page.locator("#result-view-plan text").evaluate_all(
        "nodes => Math.max(0, ...nodes.map(node => node.getBoundingClientRect().height))"))


def test_the_drawing_has_a_3d_plan_side_switch_and_3d_is_first(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#room-views [data-view]")).to_have_text(["3D", "平面", "側面"])
            expect(page.locator('#room-views [data-view="3d"]')).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#result-room")).to_be_visible()
            expect(page.locator("#result-view-plan")).to_be_hidden()
            expect(page.locator("#result-view-side")).to_be_hidden()
            expect(page.locator("#result-room-cap")).to_be_visible()
            assert errors == []
        finally:
            page.close()


def test_plan_and_side_draw_the_room_at_normal_text_size(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#room-views [data-view="plan"]').click()
            expect(page.locator("#result-view-plan")).to_be_visible()
            expect(page.locator("#result-room")).to_be_hidden()
            expect(page.locator("#result-room-cap")).to_be_hidden()
            # 房間外框：長方形房 plan.js 畫一個沒有 class 的 rect（切角房才另畫 .plan-outline）
            expect(page.locator('#result-view-plan > rect[stroke="#334b58"]').first).to_be_visible()
            expect(page.locator("#result-view-plan g[data-keys]").first).to_be_visible()
            assert page.locator("#result-view-plan g[data-keys]").count() >= 1
            _assert_text_fits(page, "#result-view-plan text")

            page.locator('#room-views [data-view="side"]').click()
            expect(page.locator("#result-view-side")).to_be_visible()
            expect(page.locator("#result-view-side g[data-keys]").first).to_be_visible()
            assert page.locator("#result-view-side g[data-keys]").count() >= 1
            expect(page.locator("#result-view-plan")).to_be_hidden()
            page.locator('#room-views [data-view="3d"]').click()
            expect(page.locator("#result-room")).to_be_visible()
            expect(page.locator("#result-view-side")).to_be_hidden()
            assert errors == []
        finally:
            page.close()


def test_a_remembered_view_is_drawn_when_the_result_arrives(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#room-views [data-view="side"]').click()
            expect(page.locator("#result-view-side g[data-keys]").first).to_be_visible()
            children = page.locator("#result-view-side > *").count()

            page.reload(wait_until="networkidle")
            expect(page.locator('#room-views [data-view="side"]')).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#result-view-side g[data-keys]").first).to_be_visible()
            assert page.locator("#result-view-side g[data-keys]").count() >= 1
            _assert_text_fits(page, "#result-view-side text")
            assert page.locator("#result-view-side > *").count() == children

            page.evaluate("() => localStorage.setItem('aosr-result-view', 'nonsense')")
            page.reload(wait_until="networkidle")
            expect(page.locator('#room-views [data-view="3d"]')).to_have_attribute("aria-pressed", "true")
            assert errors == []
        finally:
            page.close()


def test_changing_the_right_tab_keeps_the_view(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#room-views [data-view="plan"]').click()
            page.locator('#result-tabs [data-tab="reflect"]').click()
            expect(page.locator('#room-views [data-view="plan"]')).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#result-view-plan")).to_be_visible()
            assert errors == []
        finally:
            page.close()


def test_plan_view_fits_narrow_and_phone_widths(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#room-views [data-view="plan"]').click()
            expect(page.locator("#result-view-plan g[data-keys]").first).to_be_visible()
            for width, height in ((900, 800), (360, 700)):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_function("() => document.documentElement.scrollWidth <= window.innerWidth")
                drawing = page.locator("#result-view-plan").bounding_box()
                column = page.locator("#rs-left").bounding_box()
                assert drawing is not None
                assert column is not None
                assert drawing["x"] + drawing["width"] <= column["x"] + column["width"] + 1
            assert errors == []
        finally:
            page.close()


def test_a_late_result_still_draws_the_remembered_plan(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script("localStorage.setItem('aosr-result-view', 'plan')")
        _count_fetches(page)
        page.route(f"**/api/results/{RUN_ID}", hold)
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
            for _ in range(600):
                if held:
                    break
                page.wait_for_timeout(100)
            assert len(held) == 1, held
            held.pop().continue_()
            expect(page.locator("#result-view-plan g[data-keys]").first).to_be_visible(timeout=60_000)
            assert page.locator("#result-view-plan g[data-keys]").count() >= 1
            expect(page.locator('#room-views [data-view="plan"]')).to_have_attribute("aria-pressed", "true")
            _wait_final_plan_draw(page)
            _assert_text_fits(page, "#result-view-plan text")
            assert errors == []
        finally:
            page.close()


def test_a_flat_view_is_redrawn_at_normal_text_size_after_the_window_grows(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """手機寬開平面圖、再把視窗拉成桌機寬：照新的大小重畫，字不跟著畫框一起放大。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 360, "height": 700})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#room-views [data-view="plan"]').click()
            expect(page.locator("#result-view-plan g[data-keys]").first).to_be_visible()
            page.set_viewport_size({"width": 1440, "height": 1000})
            page.wait_for_timeout(500)
            grown = _tallest_text(page)
            # 對照：直接在桌機寬打開同一張圖的字高
            page.reload(wait_until="networkidle")
            expect(page.locator("#result-view-plan g[data-keys]").first).to_be_visible()
            fresh = _tallest_text(page)
            assert 0 < grown <= fresh + 1, (grown, fresh)
            assert errors == []
        finally:
            page.close()


def test_the_big_flat_view_is_only_a_picture(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """左邊大圖的平面、側面只是看的：圖上的點不能用 Tab 停、也按不到（說明寫進的地方是藏著的）。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            for view in ("plan", "side"):
                page.locator(f'#room-views [data-view="{view}"]').click()
                drawing = page.locator(f"#result-view-{view}")
                expect(drawing.locator("g[data-keys]").first).to_be_visible()
                expect(drawing.locator("[tabindex]")).to_have_count(0)
                # plan.js 給家具、箱體的多邊形寫 pointer-events="all"（這份結果沒有家具）：照樣塞一個進去，也要按不到
                drawing.evaluate("""node => {
                    const shape = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
                    shape.setAttribute("pointer-events", "all");
                    node.querySelector("g[data-keys]").append(shape);
                }""")
                assert drawing.evaluate(
                    "node => [node, ...node.querySelectorAll('*')].every(n => getComputedStyle(n).pointerEvents === 'none')")
            assert errors == []
        finally:
            page.close()
