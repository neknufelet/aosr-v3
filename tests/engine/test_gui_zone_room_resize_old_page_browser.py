"""改尺寸那一頁裡要開到舊流程最佳化材料頁再回來的那一題（#2208）：從 test_gui_zone_room_resize_browser.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
import json
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_browser import result as result
from tests.engine.test_gui_gradient_browser import _serve as _serve_gradient
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _open_overview, _send_to_search
from tests.engine.test_gui_zone_room_resize_browser import (
    _files,
    _returned,
    _write_newer_scheme,
)


def test_return_from_gradient_opens_saved_input(tmp_path: Path, browser: Browser) -> None:
    _, design = _files(tmp_path)
    # 範例設計把幾區交給搜尋，範例方案那幾區卻還是貼在原牆上的構造，引擎建起跑配置時拒收（不能再貼一層）。逐塊審主線第五步
    # agy 5B-05 起左右對稱開著時開跑計畫照實拒（修前默默拆掉綁定、開到搜尋頁）。這一題要的是從搜尋頁回輸入頁那條路，
    # 不核綁定：對稱關掉（範例本身的不一致轉中低風險那一串）。
    settings = json.loads(design.read_text(encoding="utf-8"))
    settings["left_right_symmetry"] = "off"
    design.write_text(json.dumps(settings), encoding="utf-8")
    with _serve_gradient(tmp_path, FakeLauncher()) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _send_to_search(page)
        expect(page.locator("#start-block")).to_be_visible()  # 這一間的開跑預覽回來了（參數那幾格收在「進階設定」裡）
        _write_newer_scheme(tmp_path, SAMPLE)
        _returned(page, step="03")
        page.screenshot(path=tmp_path / "returned-input.png")
