"""打開方案時，方案與每一區的做法要是同一版（逐塊審主線第五步 5b 5-11 開啟那一半，#1468）。

打開一份要讀兩次：先讀方案、再另外讀做法。讀做法那一下扣住，這段時間別的分頁把這一份的方案與做法一起存成新的，再放行——
畫面不准拼成舊方案配新做法：要整組重讀成新的那一版（或不打開、講原因）。修前照單全收：房間是舊的、做法是新的。
兩份方案與做法都是考卷自己編的（房間尺寸、深度上限都不是任何真資料）；只攔網路，伺服器是考卷自己起的。"""
import json
import os
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route

from tests.engine._input_page_steps import open_scheme
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import zone_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_save_race_browser import A, B, DESIGN_A, _prepare
from tests.engine.test_gui_zone_elevation_browser import _write

OPENED = "name => openedId === name && !inputBusy && !document.querySelector('main').inert"


def _wait_held(page: Page, held: list[Route]) -> None:
    for _ in range(200):
        if held:
            return
        # 扣住的請求是 Python 這邊的路由回呼記下的，頁面上沒有條件可等；同步介面要靠這一小段讓回呼進來（有上限，等不到就紅）。
        page.wait_for_timeout(50)
    raise AssertionError("讀做法的那一個請求一直沒出來")


def _saved_elsewhere(tmp_path: Path) -> None:
    """別的分頁把 A 存成新的一版：房間長 5.8 公尺、房間深度上限 7 公分（方案與做法兩檔都換）。"""
    document = zone_document() | {"scheme_id": A}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 5.8, "Ly": 3.0, "Lz": 2.5}
    _write(tmp_path, document)
    (tmp_path / "designs" / f"{A}.json").write_text(json.dumps(DESIGN_A | {"room_max_depth_m": 0.07}), encoding="utf-8")


def test_a_save_landing_between_reading_the_scheme_and_its_design_is_not_shown_mixed(
        tmp_path: Path, browser: Browser) -> None:
    """開頁先開最近存的 B；從頂條選單打開 A，讀 A 做法的那一下扣住，期間 A 被別處存成新的一版，再放行。
    畫面上的房間與做法要是同一版：房間長 5.8、做法的深度上限 0.07（新的那一版）。修前房間是舊的 5.2、做法是新的。"""
    _prepare(tmp_path)
    os.utime(tmp_path / "schemes" / f"{A}.json", (1_000_000_000, 1_000_000_000))  # A 比 B 舊：開頁先開 B
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(OPENED, arg=B)
        held: list[Route] = []
        page.route(f"**/api/designs/{A}",
                   lambda route: held.append(route) if route.request.method == "GET" and not held else route.continue_())
        open_scheme(page, A)
        _wait_held(page, held)
        _saved_elsewhere(tmp_path)
        held[0].continue_()
        page.wait_for_function(OPENED, arg=A)
        assert in_step(page, "#room-Lx").input_value() == "5.8", "房間是舊的那一版，做法卻是新的"
        assert page.evaluate("zoneDesign.zones.x0.whole_wall.max_depth_m") == 0.07
        assert watched.page_errors == []
