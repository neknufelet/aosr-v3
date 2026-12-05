"""02 右欄分頁與自訂模式（老闆 12-05：01–04 同一套版面；02 也用 01 自訂模式那一組範圍）。

右欄頂上一排方格（擺位、天雲、家具、進階），一次只露一項；「進階」就是原本的 details#more（亮著＝打開）；
房間尺寸寫在平面圖底下，不在頂列那顆鈕上。01 開了自訂模式（瀏覽器記的 custom-mode:<方案名>），02 的範圍照那一組、
模式鈕亮「自訂模式」；按工作模式就關掉它（01 回去也看得到關了），再按自訂模式又照那一組。方案是考卷自編的書架腳架方案（工作模式）。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine.test_gui_search_start_now_saves_browser import _settled

CUSTOM = {"front_distance_m": {"low": 0.3, "high": 0.9}, "spacing_m": {"low": 1.4, "high": 2.2},
          "listening_distance_m": {"low": 1.6, "high": 2.4}, "base_angle_deg": {"low": 25, "high": 70}}
CUSTOM_FIELDS = (("front", "0.3", "0.9"), ("spacing", "1.4", "2.2"), ("listen", "1.6", "2.4"), ("angle", "25", "70"))
WORKING = (("front", "0.1", "1.2"), ("spacing", "1", "2"), ("listen", "0.9", "1.5"), ("angle", "50", "70"))


def _tab(page: Page) -> str | None:
    return page.locator(".ss-panel").get_attribute("data-tab")


def _ranges(page: Page, spans: tuple[tuple[str, str, str], ...]) -> None:
    for field, low, high in spans:
        expect(page.locator(f"#{field}-low")).to_have_value(low)
        expect(page.locator(f"#{field}-high")).to_have_value(high)


def _pressed(page: Page, posture: str) -> None:
    for button in ("working", "listening", "custom"):
        expect(page.locator(f"#posture [data-posture={button}]")).to_have_attribute("aria-pressed", str(button == posture).lower())


def _stored_custom(page: Page) -> object:
    return page.evaluate(f"() => JSON.parse(localStorage.getItem('custom-mode:{NAME}') || 'null')")


def test_the_right_column_shows_one_tab_at_a_time(browser: Browser, tmp_path: Path) -> None:
    """抓右欄又一路長下去（分頁沒藏別項）、進階打開了分頁沒跟著亮、收起來沒回擺位、＋ 禁區加了看不到那幾格、尺寸還寫在頂列。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-tabs")).to_be_visible()
        assert _tab(page) == "place"
        expect(page.locator("#front-low")).to_be_visible()
        for hidden in ("#cloud-on", "#furniture-list", "#axis-offset"):
            expect(page.locator(hidden)).to_be_hidden()
        page.click("#ss-tab-cloud")
        expect(page.locator("#cloud-on")).to_be_visible()
        expect(page.locator("#front-low")).to_be_hidden()
        expect(page.locator("#ss-tab-cloud")).to_have_attribute("aria-pressed", "true")
        page.click("#ss-tab-furniture")
        expect(page.locator("#furniture-back")).to_be_visible()
        expect(page.locator("#cloud-on")).to_be_hidden()
        page.click("#ss-tab-more")
        expect(page.locator("#more")).to_have_attribute("open", "")
        expect(page.locator("#axis-offset")).to_be_visible()
        page.click("#ss-tab-place")  # 換走就收起來
        expect(page.locator("#more")).not_to_have_attribute("open", "")
        page.locator("#more").evaluate("details => { details.open = true; }")  # 別處打開進階（欄位填錯）→ 換到進階
        expect(page.locator("#ss-tab-more")).to_have_attribute("aria-pressed", "true")
        page.locator("#more").evaluate("details => { details.open = false; }")
        expect(page.locator("#ss-tab-place")).to_have_attribute("aria-pressed", "true")
        page.click("#add-keep-out")
        expect(page.locator("#keep-out .box-row")).to_have_count(1)
        expect(page.locator("#keep-out .box-row input").first).to_be_visible()
        expect(page.locator("#ss-room-size")).to_have_text("6 × 4 × 3 m")
        expect(page.locator("#source-chip")).not_to_contain_text("×")
        _clean(page, watched.page_errors + watched.console_errors)


def test_02_follows_the_custom_ranges_set_on_01(browser: Browser, tmp_path: Path) -> None:
    """抓 02 不照 01 自訂模式那一組、按工作模式沒把自訂關掉（回 01 還亮著）、再按自訂模式沒換回那一組。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _pressed(page, "working")
        _ranges(page, WORKING)
        page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": True, "ranges": CUSTOM}))
        page.reload()
        _settled(page)
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        page.click("#posture [data-posture=working]")  # 亮著的是自訂：按工作模式＝不用那一組了，範圍放回工作模式
        _pressed(page, "working")
        _ranges(page, WORKING)
        assert _stored_custom(page) == {"on": False, "ranges": CUSTOM}
        page.click("#posture [data-posture=custom]")
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        assert _stored_custom(page) == {"on": True, "ranges": CUSTOM}
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_half_filled_custom_set_is_not_used(browser: Browser, tmp_path: Path) -> None:
    """抓 01 那一組缺格（還沒填好）時 02 照半套範圍放：缺格就照現在的模式，按自訂模式講要回 01 補齊。"""
    broken = {**CUSTOM, "spacing_m": {"low": 2.2, "high": 1.4}}
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": True, "ranges": broken}))
        page.reload()
        _settled(page)
        _pressed(page, "working")
        _ranges(page, WORKING)
        page.click("#posture [data-posture=custom]")
        expect(page.locator("#range-message")).to_contain_text("回 01")
        _pressed(page, "working")
        _ranges(page, WORKING)
        _clean(page, watched.page_errors + watched.console_errors)
