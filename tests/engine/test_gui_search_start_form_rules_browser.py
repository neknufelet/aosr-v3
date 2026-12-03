"""02 開跑頁的表單判準與畫面（主線審查第一步，包二）：同一頁自己判自己越界、顯示取位被當成輸入、錯的格子沒擋開跑、
晚到的設定蓋掉剛打的字、不對稱的喇叭被畫成對稱。

方案是考卷自編的（``flow_project`` 的書架腳架方案，6 × 4 × 3 m）；開服務那一層換成假的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data, _settings


def _edit(data_dir: Path) -> tuple[Path, Record]:
    path = data_dir / "schemes" / f"{NAME}.json"
    return path, cast(Record, json.loads(path.read_text(encoding="utf-8")))


def test_a_search_front_wall_across_the_speakers_is_judged_by_the_ranges_not_the_now_fields(browser: Browser, tmp_path: Path) -> None:
    """第 33 條：兩支喇叭靠 x0（x = 1），搜尋前牆改選垂直的 y0。「現在」那幾格改從 y0 量，間距、離喇叭都變成 0（紅框照留，
    改那幾格照樣不准存）；但候選範圍合法、伺服器也收，頁底橘鈕不准被「現在」那幾格擋住（修前講「兩支喇叭超出側牆、座位超出後牆」不給按）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.select_option("#front-wall", "y0")
        expect(page.locator("#now-spacing")).to_have_value("0")
        expect(page.locator("#now-spacing")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        page.click("#start")
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        assert cast(Record, _settings(data_dir)["layout"])["front_wall"] == "y0"
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_untouched_ear_height_is_sent_at_the_precision_the_scheme_has(browser: Browser, tmp_path: Path) -> None:
    """第 35 條：方案主位耳高 1.2345 m，格子取到公分顯示 1.23；不碰耳高、座位可搬就開跑——送去搜的耳高要是方案的 1.2345，
    不是顯示的 1.23（修前顯示取位被當成輸入，候選與採用都寫回 1.23）。"""
    data_dir = _data(tmp_path)
    path, document = _edit(data_dir)
    for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
        cast(list[float], point["position_m"])[2] = 1.2345
    path.write_text(json.dumps(document), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ear-height")).to_have_value("1.23")
        expect(page.locator("#start")).to_be_enabled()
        page.click("#start")
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert cast(Record, _settings(data_dir)["layout"])["ear_height_m"] == 1.2345
        _clean(page, watched.page_errors + watched.console_errors)
