"""老闆 12-06：02 選了第 2 組按「用第 2 組，下一步」，頁底只寫「寫不回方案：狀態 422」。

原因：搜擺位搜天雲傾角時，天雲跟著主位挪、斜了就往下降（src/aosr/search/layout.py 的 cloud_tilt_pose），
頁面寫回那一組卻只帶傾角、不帶位置——斜的天雲留在原本的高度，一端穿出天花板，伺服器拒收（422）；
拒收的原因放在 problems 裡，頁面只讀 error，於是只剩「狀態 422」。

方案是考卷自編的腳架房間（flow_project）加一片代表天雲，不是哪一間真的房間。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.search.layout import cloud_tilt_pose
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_cloud_late_browser import _read, _with_cloud
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_results_late_browser import _answer, _job, _placed, _rows
from tests.engine.test_gui_search_start_ia02_browser import _data

TILT = 10.0


def _cloud(document: Record) -> Record:
    return next(item for item in cast(list[Record], document["furniture"]) if item["kind"] == "ceiling_cloud")


def _searched(data_dir: Path, *, follow: bool) -> Record:
    """候選那一組：喇叭往房內挪，天雲斜 10 度；follow 為真時天雲照搜尋的掛法往下降、跟著挪 5 公分（搜尋真的會這樣交），
    為假時高度不變（斜了就穿出天花板，伺服器一定拒收）。"""
    placed = _placed(data_dir, 0.1)
    cloud = _cloud(_read(data_dir))
    placement = cast(Record, cloud["placement"])
    x, y, z = cast(list[float], placement["bottom_center_m"])
    if follow:
        z = cloud_tilt_pose(cast(float, cloud["depth_m"]), cast(float, cloud["height_m"]), z,
                            cast(float, placement.get("tilt_deg") or 0.0), TILT)
        x += 0.05
    placed["furniture"] = [cloud | {"placement": placement | {"bottom_center_m": [x, y, z], "tilt_deg": TILT}}]
    return placed


def _replies(placed: Record) -> dict[str, object]:
    return {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
            "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}


def test_using_a_group_brings_back_the_tilted_cloud_where_the_search_hung_it(browser: Browser, tmp_path: Path) -> None:
    """寫回那一組：天雲的傾角跟位置一起帶回（搜尋算的是那個位置），方案存得進去、進 03；修前只帶傾角，422 留在 02。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    placed = _searched(data_dir, follow=True)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, _replies(placed), {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        go.click()
        page.wait_for_url(lambda address: "step=03" in address)
        stored = cast(Record, _cloud(_read(data_dir))["placement"])
        wanted = cast(Record, cast(list[Record], placed["furniture"])[0]["placement"])
        assert stored["tilt_deg"] == TILT
        assert stored["bottom_center_m"] == wanted["bottom_center_m"]
        assert watched.page_errors == []


def test_a_refused_write_back_says_why_in_words(browser: Browser, tmp_path: Path) -> None:
    """伺服器拒收（422，原因放在 problems）：頁底寫出那一句原因，不准只剩「狀態 422」；方案不動、留在 02。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    before = _read(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, _replies(_searched(data_dir, follow=False)), {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        go.click()
        note = page.locator("#pr-note")
        expect(note).to_contain_text("寫不回方案")
        expect(note).to_contain_text("天雲")
        expect(note).not_to_contain_text("狀態 422")
        assert "/search-start" in page.url
        assert _read(data_dir) == before
        assert watched.page_errors == []
