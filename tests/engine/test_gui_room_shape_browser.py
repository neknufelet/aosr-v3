"""01 房間分頁按「自訂」留在 01（老闆 12-05：整頁跳走不對）：右欄換成上傳與圖層→材料，左邊圖框留著寫「等待匯入模型」；
讀進來以後 3D／平面／側面照常切換、圖下寫模型的長寬高；換回「長方形」照原本的格子與圖，模型留著。

模型是考卷資料夾裡的測試房（``room_shell_test_room.3dm``），上傳走真的伺服器；低頻計算的起算與輪詢用假回應
（``page.route``，同 test_gui_room_model_page_browser），不真的開有限元素。
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import open_example_scheme
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_room_model_page_browser import MODEL, _fake_runs


def _custom(page: Page) -> None:
    show_setup_tab(page, "room")
    page.locator("#room-upload").click()


def test_custom_stays_on_01_and_waits_for_the_model_then_draws_it(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "custom_shape")
        url = page.url
        _custom(page)
        expect(page.locator("#room-upload")).to_have_attribute("aria-pressed", "true")
        assert page.url == url  # 不換頁
        expect(page.locator("#rm-waiting")).to_be_visible()
        expect(page.locator("#rm-waiting")).to_contain_text("等待匯入模型")
        expect(page.locator("#plan-frame")).to_be_hidden()
        expect(page.locator("#plan-views")).to_be_visible()  # 上面那一排照樣在
        expect(page.locator("#view-opening-wall")).to_be_disabled()
        expect(page.locator("#fact-room")).to_be_hidden()
        expect(page.locator("#room-model-setup")).to_be_visible()
        expect(page.locator("#top-room-size")).to_have_text("等匯入")
        expect(page.locator("#room-search")).to_be_hidden()  # 頁底算的是長方形那一間：自訂時不給按
        expect(page.locator("#to-step-02")).to_be_hidden()

        page.set_input_files("#file", MODEL)
        page.wait_for_function("document.getElementById('model').dataset.id")
        expect(page.locator("#rm-waiting")).to_be_hidden()
        expect(page.locator("#layers select").first).to_be_visible()
        expect(page.locator("#top-room-size")).to_contain_text("自訂模型")
        page.locator("#view-room-3d").click()
        expect(page.locator("#preview svg polygon").first).to_be_visible()
        page.locator("#view-plan-xy").click()
        expect(page.locator("#rm-plan svg polygon").first).to_be_visible()
        expect(page.locator("#preview")).to_be_hidden()
        page.locator("#view-plan-xz").click()
        expect(page.locator("#rm-side svg polygon").first).to_be_visible()
        expect(page.locator("#rm-plan")).to_be_hidden()

        page.locator("#room-box").click()
        expect(page.locator("#plan-frame")).to_be_visible()
        expect(page.locator("#room-model-view")).to_be_hidden()
        expect(page.locator("#fact-room")).to_be_visible()
        expect(page.locator("#view-opening-wall")).to_be_enabled()
        expect(page.locator("#top-room-size")).not_to_contain_text("自訂")
        expect(page.locator("#room-search")).to_be_visible()
        expect(page.locator("#to-step-02")).to_be_visible()
        page.locator("#room-upload").click()  # 模型留著：再按「自訂」不必重傳
        expect(page.locator("#rm-side svg polygon").first).to_be_visible()
        expect(page.locator("#rm-waiting")).to_be_hidden()


def test_the_wall_view_switches_to_3d_and_the_low_frequency_curve_draws_on_01(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "custom_run")
        page.locator("#view-opening-wall").click()
        _custom(page)
        expect(page.locator("#view-room-3d")).to_have_attribute("aria-pressed", "true")
        page.set_input_files("#file", MODEL)
        page.wait_for_function("document.getElementById('model').dataset.id")
        expect(page.locator("#preview svg")).to_be_visible()
        _fake_runs(page, {"status": "done"})
        page.locator("#run").click()
        expect(page.locator("#room-model-view #result")).to_be_visible(timeout=10_000)
        expect(page.locator("#modes")).to_contain_text("43.0")
