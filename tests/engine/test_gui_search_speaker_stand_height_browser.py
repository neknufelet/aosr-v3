"""02 點過「落地」再切回「書架」（腳架），喇叭高度不准卡在落地那個值（逐塊審主線 02 A6，另一位審查者 agy 試審找到、
雲端重跑跑得出來）。

落地把兩支搬到聲學中心離地的高度（約 0.8 m）；腳架高度是人定、02 沒有高度格（有喇叭設定就藏起來），修前切回腳架
就一直停在落地那個高度去搜、去算。切回腳架時聲學中心放到主位耳高。01 有座標格，換類型照留原高度（另有考卷守）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data


def _stored(path: Path) -> Record:
    return cast(Record, json.loads(path.read_text(encoding="utf-8")))


def _heights(document: Record) -> list[float]:
    return [point["z"] for point in cast(dict[str, dict[str, float]], document["speakers"]).values()]


def test_back_to_a_stand_after_floorstanding_puts_the_acoustic_centre_at_ear_height(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        kind = page.locator("#speaker-kind")
        expect(kind.locator('[data-kind="bookshelf"]')).to_have_attribute("aria-pressed", "true")
        kind.locator('[data-kind="floorstanding"]').click()
        expect(kind.locator('[data-kind="floorstanding"]')).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("window.pendingSaves() === null")
        floor = _stored(path)
        centre = cast(dict[str, dict[str, float]], floor["speaker_setup"])["cabinet"]["acoustic_center_above_bottom_m"]
        assert _heights(floor) == [centre, centre]
        kind.locator('[data-kind="bookshelf"]').click()
        expect(kind.locator('[data-kind="bookshelf"]')).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("window.pendingSaves() === null")
        page.wait_for_load_state("networkidle")
        back = _stored(path)
        assert cast(Record, back["speaker_setup"])["mount"] == "stand"
        primary = next(point for point in cast(list[Record], cast(Record, back["receiver_set"])["points"]) if point["role"] == "primary")
        ear = cast(list[float], primary["position_m"])[2]
        assert _heights(back) == [ear, ear], (_heights(back), ear)
        _clean(page, watched.page_errors + watched.console_errors)
