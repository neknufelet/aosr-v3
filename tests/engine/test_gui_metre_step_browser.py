"""公尺的格子上下鍵一次 0.1 m、打兩位小數照收，自訂房間頁圖在左、設定在右（KKT 12-01 畫布留言）。

方案用伺服器自己的範本（/api/example）存一份；Rhino 檔用考卷資料夾裡的測試房（room_shell_test_room.3dm）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser

from tests.engine._input_page_steps import no_autosave, open_example_scheme
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser

MODEL = Path(__file__).parent / "data" / "room_shell_test_room.3dm"


def test_room_size_boxes_step_a_tenth_of_a_metre_and_keep_two_decimals(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        no_autosave(page)
        low, box = in_step(page, "#room-min-Lx"), in_step(page, "#room-max-Lx")
        assert box.get_attribute("step") == "0.1" and low.get_attribute("step") == "0.1"
        start = float(box.input_value())
        box.focus()
        page.keyboard.press("ArrowUp")
        assert float(box.input_value()) == round(start + 0.1, 6)
        page.keyboard.press("ArrowDown")
        assert float(box.input_value()) == start
        # 打兩位小數照收。
        box.fill("6.65")
        assert box.input_value() == "6.65" and not box.evaluate("node => node.validity.badInput")
        box.fill(str(start))
        # 點小箭頭（格子右邊、內距裡那兩顆）也是一次 0.1。
        frame = box.bounding_box()
        assert frame is not None
        for height, expected in ((0.3, start + 0.1), (0.75, start)):
            page.mouse.move(frame["x"] + frame["width"] - 16, frame["y"] + frame["height"] * height)
            page.mouse.down()
            page.mouse.up()
            assert float(box.input_value()) == round(expected, 6)
        # 公尺以外的格子（這裡是地板面積，平方公尺）照舊不限步距。
        assert page.locator("#room-min-area").get_attribute("step") == "any"


def test_custom_room_page_keeps_the_drawing_left_and_the_settings_right(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/room-model") as watched:
        page = watched.page
        drawing, settings = page.locator("#preview").bounding_box(), page.locator(".rm-settings").bounding_box()
        assert drawing is not None and settings is not None and drawing["x"] + drawing["width"] <= settings["x"]
        assert page.locator(".rm-settings .seg [aria-pressed=true]").inner_text() == "自訂"
        assert page.locator("#shape-box").get_attribute("href") == "/"  # 直接打網址進來：回 /
        assert page.locator("#file-name").inner_text() == "還沒選"
        page.set_input_files("#file", MODEL)
        page.wait_for_function("!document.getElementById('model').hidden")
        assert page.locator("#file-name").inner_text() == MODEL.name
        drawing = page.locator("#preview svg").bounding_box()
        assert drawing is not None and drawing["x"] + drawing["width"] <= settings["x"]


def test_custom_room_page_on_a_narrow_screen_puts_the_upload_first(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/room-model", viewport_width=700) as watched:
        page = watched.page
        drawing, settings = page.locator("#preview").bounding_box(), page.locator(".rm-settings").bounding_box()
        assert drawing is not None and settings is not None and settings["y"] + settings["height"] <= drawing["y"]
        assert "右邊" not in page.locator("#preview").evaluate("node => getComputedStyle(node, '::before').content")


def test_rectangle_goes_back_to_the_scheme_that_was_open(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/?scheme=older") as watched:
        page = watched.page
        page.goto(f"{base}/room-model", referer=f"{base}/?scheme=older")
        assert page.locator("#shape-box").get_attribute("href") == "/?scheme=older"
