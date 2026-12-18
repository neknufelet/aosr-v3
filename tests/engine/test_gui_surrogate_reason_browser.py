"""開始鍵左邊「開始前要重建計算資料」那一行與「看原因」那張卡（#2010，接 #1628 的重建原因）。

後端判法照 ``surrogate_slots.rebuild_reason``；這裡把那幾支換成固定答案（伺服器跟考卷同一個行程），只考卡怎麼排、字從哪裡來、
畫面上不露內部代號（格子代號、檔名、資料夾、英文模型名）。已知原因的字一律是後端常數原句。"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.gui.app import GuiSettings, create_app
from aosr.gradient.surrogate_scoring_change import PROGRAM_CHANGED, PURPOSE_CHANGED, SETTINGS_CHANGED
from aosr.gui import surrogate_reason
from aosr.gui.surrogate_reason import FIRST_KNOWN, GATE_UNSURE, LINES, NEXT, SETTINGS_UNSURE, reason_card
from aosr.gui.surrogate_slots import OTHER_PURPOSE_TEXT
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import open_example_scheme, open_zone_page
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_gradient_browser import _axis_scheme, _clean, _data
from tests.engine.test_gui_gradient_browser import _serve as _serve_gradient
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher

# 畫面上不准出現的：英文內部名、檔名、雜湊、路徑。
INTERNAL = re.compile(r"surrogate|manifest|npz|slot|receipt|[0-9a-f]{12,}|/|\\|aosr", re.IGNORECASE)


def _rebuild(monkeypatch: pytest.MonkeyPatch, problems: tuple[str, ...], *, missing: bool = False, elsewhere: str | None = None) -> None:
    monkeypatch.setattr(surrogate_reason, "missing_parts", lambda path: ["替身模型"] if missing else [])
    monkeypatch.setattr(surrogate_reason, "receipt_scoring_problems", lambda path, purpose: problems)
    reason = elsewhere if missing else ("這份切法的替身不能沿用：" + "；".join(problems) + "，要重建替身" if problems else None)
    monkeypatch.setattr(surrogate_reason, "rebuild_reason", lambda data_dir, scheme: reason)


def test_the_card_has_three_parts_in_the_backend_words(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    scheme = Scheme.model_validate(_axis_scheme().model_dump(mode="json"))
    _rebuild(monkeypatch, (), missing=True)
    assert reason_card(tmp_path, scheme) == {"state": "first", "line": LINES["first"], "known": [FIRST_KNOWN],
                                             "unsure": [GATE_UNSURE], "next": NEXT["first"]}
    _rebuild(monkeypatch, ())
    assert reason_card(tmp_path, scheme)["state"] == "reuse"
    _rebuild(monkeypatch, (SETTINGS_CHANGED, PROGRAM_CHANGED))
    assert reason_card(tmp_path, scheme) == {"state": "rebuild", "line": "開始前要重建計算資料", "known": [SETTINGS_CHANGED, PROGRAM_CHANGED],
                                             "unsure": [SETTINGS_UNSURE, GATE_UNSURE], "next": NEXT["rebuild"]}
    _rebuild(monkeypatch, (), missing=True, elsewhere=OTHER_PURPOSE_TEXT)
    assert reason_card(tmp_path, scheme)["known"] == [OTHER_PURPOSE_TEXT]



def test_a_draft_that_does_not_check_yet_is_not_a_failed_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """03 頁底在畫面改到一半時也會問：草稿還驗不過回 200「還不能判斷」，不回 400（瀏覽器會記成失敗的請求，
    頁面把它當錯；修前平面圖檢查紅著的那些考卷全被這一筆 400 弄紅）。不是 JSON 才是請求錯，照樣 400。"""
    _rebuild(monkeypatch, (), missing=True)

    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            broken = await client.post("/api/gradient/surrogate-reason", json={"scheme": {"scene": {}}})
            assert broken.status_code == 200 and broken.json() == {"state": None}, broken.text
            fine = await client.post("/api/gradient/surrogate-reason", json={"scheme": _axis_scheme().model_dump(mode="json")})
            assert fine.status_code == 200 and fine.json()["state"] == "first", fine.text
            junk = await client.post("/api/gradient/surrogate-reason", content=b"{", headers={"Content-Type": "application/json"})
            assert junk.status_code == 400
    asyncio.run(go())

def _card_text(page: Page, prefix: str) -> str:
    card = page.locator(f"#{prefix}-card")
    expect(card).to_be_visible()
    text = card.inner_text()
    assert not INTERNAL.search(text), text
    return text


def test_the_03_footer_line_opens_upwards_and_names_the_reasons(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1280, "height": 800})
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        line = page.locator("#zone-result #zone-surrogate")
        expect(line.locator("#zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        why = line.locator("#zone-surrogate-why")
        expect(why).to_have_text("看原因")
        go, button = page.locator("#zone-page-search").bounding_box(), why.bounding_box()
        assert go and button and button["x"] + button["width"] <= go["x"], (button, go)  # 那一行在開始鍵左邊
        why.click()
        text = _card_text(page, "zone-surrogate")
        assert [part for part in ("已知原因", "還不確定", "開始後會做什麼") if part in text] == ["已知原因", "還不確定", "開始後會做什麼"], text
        assert PURPOSE_CHANGED in text and GATE_UNSURE in text and NEXT["rebuild"] in text
        card = page.locator("#zone-surrogate-card").bounding_box()
        assert card and card["y"] + card["height"] <= button["y"], (card, button)  # 往上展開
        assert card["x"] >= 0 and card["x"] + card["width"] <= 1280
        expect(why).to_have_attribute("aria-expanded", "true")
        page.keyboard.press("Escape")
        expect(page.locator("#zone-surrogate-card")).to_be_hidden()
        assert watched.page_errors == [] and watched.console_errors == []


def test_03_footer_says_a_short_line_when_the_data_can_be_reused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    _rebuild(monkeypatch, ())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-surrogate-text")).to_have_text(LINES["reuse"])
        expect(page.locator("#zone-surrogate-why")).to_have_count(0)
        assert watched.page_errors == []


def test_the_gradient_page_gives_the_same_card_under_its_own_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    data_dir = _data(tmp_path, surrogate=False)
    with _serve_gradient(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator("#prepare-hint")).to_be_visible()
        why = page.locator("#start-reason #start-reason-line-why")
        expect(why).to_have_text("看原因")
        why.click()
        text = _card_text(page, "start-reason-line")
        assert FIRST_KNOWN in text and NEXT["first"] in text
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("surrogate", [False, True])
def test_the_03_footer_and_the_gradient_page_agree_without_any_stand_in(tmp_path: Path, browser: Browser, surrogate: bool) -> None:
    """判法不換假的（顧問覆核 #2010）：同一份存好的方案，03 頁底送畫面上的草稿、挑材料頁照存好的那一份讀，兩邊講同一種狀態；
    沒有計算資料那一份一定是「第一次建」，不准說成可以沿用。"""
    from tests.engine._input_step import in_step
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme

    data_dir = _data(tmp_path, surrogate=surrogate)
    with _serve_gradient(data_dir, FakeLauncher()) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        in_step(page, "#zone-page-open").click()
        footer = page.locator("#zone-result #zone-surrogate")
        expect(footer).to_have_attribute("data-state", re.compile(r"^(first|reuse|rebuild)$"))
        state = footer.get_attribute("data-state")
        if not surrogate:
            assert state == "first", state
        page.goto(f"{url}/gradient?scheme={NAME}")
        # 挑材料頁可以沿用時不畫那一行（照設計）：等開始前的預覽回來，照它判的比。
        page.wait_for_function("() => typeof lastPreview !== 'undefined' && lastPreview?.surrogate !== undefined")
        if page.evaluate("() => lastPreview.surrogate.found"):
            assert state == "reuse", f"挑材料頁判可以沿用，03 頁底卻說 {state}"
            expect(page.locator("#start-reason-line")).to_have_count(0)
        else:
            line = page.locator("#start-reason #start-reason-line")
            expect(line).to_have_attribute("data-state", re.compile(r"^(first|reuse|rebuild)$"))
            assert line.get_attribute("data-state") == state, "03 頁底跟挑材料頁講的不一樣"
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_03_footer_drops_the_old_line_as_soon_as_the_scheme_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    """決定是哪一份計算資料的那幾樣一變（這裡改用途），重畫當下就不再畫上一份的那一行，不等新的回覆
    （修前重畫照畫記著的那一張，新的回覆回來前開始鍵旁邊寫的是上一份的結論）。"""
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        page.route("**/api/gradient/surrogate-reason", lambda route: None)  # 新的回覆扣著不回
        still = page.evaluate("""() => { scheme.purpose = scheme.purpose === 'listening' ? 'mixing' : 'listening';
            window.renderZoneOverview(); return Boolean(document.querySelector('#zone-result #zone-surrogate')); }""")
        assert still is False, "用途改了，重畫當下還畫著上一份的那一行"
        page.wait_for_timeout(400)
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(0)
        assert watched.page_errors == []


def test_the_03_footer_line_still_comes_while_the_page_keeps_redrawing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    """頁面每 100 ms 重畫一次（連點、判決接連回來）：那幾樣變了之後照樣問得到、寫得出那一行
    （修前每次重畫都把 250 ms 的等待重新計時，重畫一直來就永遠不問，開始鍵旁邊一直空著）。"""
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        page.evaluate("""() => { scheme.purpose = scheme.purpose === 'listening' ? 'mixing' : 'listening';
            window.renderZoneOverview(); window.__redraw = setInterval(() => window.renderZoneOverview(), 100); }""")
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(0)
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(1, timeout=5000)
        page.evaluate("() => clearInterval(window.__redraw)")
        assert watched.page_errors == []
