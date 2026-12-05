"""02 天雲四格只改了一格，存回方案時只寫那一格（逐塊審主線第一步 #3，兩輪）。

修前改一格就把畫面上四格整份寫回：另一個分頁剛存好的寬度被這一頁畫面上的舊寬度蓋回去。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data


def _cloud(path: Path) -> Record:
    furniture = cast(list[Record], json.loads(path.read_text(encoding="utf-8")).get("furniture") or [])
    found, = [item for item in furniture if item["kind"] == "ceiling_cloud"]
    return found


def _save_elsewhere(path: Path, width: float) -> None:
    """別的分頁存檔是整份換上去（伺服器寫暫存檔再換名）。"""
    document = json.loads(path.read_text(encoding="utf-8"))
    cloud, = [item for item in document["furniture"] if item["kind"] == "ceiling_cloud"]
    cloud["width_m"] = width
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    staged.replace(path)


def test_changing_only_the_thickness_keeps_the_width_another_tab_saved(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        page.wait_for_load_state("networkidle")
        shown_width = page.locator("#cloud-width").input_value()
        _save_elsewhere(path, 2.0)
        assert float(shown_width) != 2.0
        page.evaluate("() => document.getElementById('cloud-message').textContent = ''")
        on_tab(page, "#cloud-thick").fill("12")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        page.wait_for_function("window.pendingSaves() === null && document.getElementById('cloud-message').textContent === '已存'")
        stored = _cloud(path)
        assert stored["width_m"] == 2.0, stored
        assert abs(cast(float, stored["height_m"]) - 0.12) < 1e-9, stored
        assert watched.page_errors == []
