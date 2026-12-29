"""#2208：同一題從兩種材料開始——真的在瀏覽器裡按：一次開兩份、跑過一份時選哪幾份、沒有卡號的兩份怎麼叫。

後端是真的（預覽、開始、清單都走正式路由），只有「開服務」那一層是假的；兩張卡是考卷說的。伺服器那一半在 ``test_gui_gradient_two_runs``。
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine import _direct_page_case as case
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_gradient_direct_browser import GO, _material_page, _starts

ELSEWHERE = f"aosr-gradient-{'9' * 32}-0-gpu0"  # 別處在卡 1 上開的搜尋
SOON = 20_000  # 清單 5 秒問一次


def _opened(data_dir: Path) -> set[str]:
    return {path.name for path in (data_dir / "gradient").iterdir()}


def _finish(data_dir: Path, launcher: FakeLauncher, job_id: str) -> None:
    case.write_project(data_dir, job_id)
    case.ended(data_dir, launcher, job_id)


def _afresh(page: Page) -> None:
    """另開一次：回到開始之前。"""
    page.locator("#again").click()
    page.locator("#again-yes").click()


def _cards(launcher: FakeLauncher) -> list[str]:
    return [unit.rpartition("-")[2] for unit, *_ in launcher.launched]


def test_one_press_opens_both_and_shows_them_side_by_side(browser: Browser, tmp_path: Path) -> None:
    """兩張卡都空：先講哪張卡從哪種材料開始，按一次開兩份、並排顯示。兩份都在跑時另開一次：沒有可以開的，講原因、按不下去。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher, cards=2) as seen:
        page = seen.page
        expect(page.locator("#one-run-line")).to_have_text("卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始")
        page.locator(GO).click()
        expect(page.locator("#pair-title")).to_have_text("這一次開了 2 份")
        expect(page.locator("#pair-cards h3")).to_have_text(["卡 1", "卡 2"])
        expect(page.locator("#pair-cards .pair-from")).to_have_text(["從 48K 玻璃棉 開始", "從 24K 玻璃棉 開始"])
        assert len(_starts(seen)) == 1 and _cards(launcher) == ["gpu0", "gpu1"]
        _afresh(page)
        expect(page.locator(GO)).to_have_id("foot-go", timeout=SOON)
        expect(page.locator(GO)).to_be_disabled()
        expect(page.locator("#plan-foot .finish-say small")).to_contain_text("做完才能開始")
        assert len(launcher.launched) == 2


def test_what_would_open_follows_the_cards(browser: Browser, tmp_path: Path) -> None:
    """一張卡被別的用著：只開一份、講為什麼，照樣按得下去；那張卡空出來，不用重新整理就換成兩份。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    with _material_page(browser, data_dir, launcher, cards=2) as seen:
        page, line = seen.page, seen.page.locator("#one-run-line")
        expect(line).to_have_text("只開一份：卡 2 從 48K 玻璃棉 開始（卡 1 在用）")
        expect(page.locator(GO)).to_be_enabled()
        launcher.active.discard(ELSEWHERE)
        expect(line).to_have_text("卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始", timeout=SOON)
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#pair-cards h3")).to_have_text(["卡 1", "卡 2"])
        assert _cards(launcher) == ["gpu0", "gpu1"] and seen.refused == []


def test_after_one_has_run_the_page_asks_which_to_open(browser: Browser, tmp_path: Path) -> None:
    """跑完過一份：先問，兩個選法下面各寫會開哪幾份；「不跑了」什麼都不送；「只開沒跑過的」只開另一種，跟跑完的那份並排。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher, cards=2) as seen:
        page, ask = seen.page, seen.page.locator("#repeat-ask")
        page.locator("#card").select_option("0")
        expect(page.locator("#one-run-line")).to_have_text("只開一份：卡 1 從 48K 玻璃棉 開始")
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        first, = _opened(data_dir)
        _finish(data_dir, launcher, first)
        page.goto(f"{page.url.split('?')[0]}?scheme={ROOM}&again=1")
        expect(page.locator("#one-run-line")).to_have_text("卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始")
        page.locator(GO).click()
        expect(ask.locator("p").first).to_have_text("其中一份已經跑完，再跑會得到一樣的結果。要開哪幾份？")
        expect(ask.locator("button")).to_have_text(["只開沒跑過的", "全部重跑", "不跑了"])
        expect(ask.locator(".hint")).to_have_text(["卡 1 從 24K 玻璃棉 開始", "卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始"])
        page.locator("#repeat-cancel").click()
        expect(ask).to_be_hidden()
        assert len(_starts(seen)) == 1 and len(launcher.launched) == 1
        page.locator(GO).click()
        page.locator("#repeat-new").click()
        # 兩份都在卡 1 上跑：叫「卡 1」分不出是哪一份，照開的順序叫。
        expect(page.locator("#pair-cards h3")).to_have_text(["第 1 份", "第 2 份"])
        expect(page.locator("#pair-cards .pair-from")).to_have_text(["從 48K 玻璃棉 開始", "從 24K 玻璃棉 開始"])
        expect(page.locator("#foot-stop")).to_have_text("停止第 2 份")
        body = _starts(seen)[-1]
        assert isinstance(body, dict) and body["action"] == "fresh" and body["confirmation_id"] and _cards(launcher) == ["gpu0", "gpu0"]


def test_a_computer_with_one_card_compares_them_too(browser: Browser, tmp_path: Path) -> None:
    """一張卡的電腦：做完一份、換一種材料再開，兩份並排，叫「第 1 份」「第 2 份」；沒有「卡未指定」。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        first, = _opened(data_dir)
        _finish(data_dir, launcher, first)
        page.goto(f"{page.url.split('?')[0]}?scheme={ROOM}&again=1")
        page.locator("#run-options > summary").click()
        page.locator("#family").select_option("glass_wool_24k")
        expect(page.locator("#one-run-line")).to_have_text("只開一份：從 24K 玻璃棉 開始")
        page.locator(GO).click()
        expect(page.locator("#pair-title")).to_have_text("這一次開了 2 份")
        expect(page.locator("#pair-cards h3")).to_have_text(["第 1 份", "第 2 份"])
        page.locator("#plan-runs").click()
        expect(page.locator("#job-list tr")).to_have_count(1)
        expect(page.locator("#job-list tr")).to_contain_text("第 1 份：")
        assert "卡未指定" not in page.locator("#zone-page").inner_text()
