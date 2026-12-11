"""02 在「現在」那幾格搬喇叭或主位，天雲水平中心跟著走（逐塊審主線 02 A5，另一位審查者 agy 試審找到、雲端重跑跑得出來）。

天雲水平中心只有一條規則：兩喇叭水平中點與主位的中間（``search.layout.cloud_center_xy``，#705 老闆 10-26 回 A），
勾天雲、搜尋每個候選都照它。修前 02 搬喇叭只動喇叭與座位，存回的天雲留在舊位置；沒搜就拿方案去算的那一跑用的是錯位的天雲。
高度不動（照方案存的）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data


def test_moving_the_speakers_carries_the_ceiling_cloud_centre(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        page.wait_for_load_state("networkidle")
        expect(page.locator("#now-front")).to_have_value("1")
        before = json.loads(path.read_text(encoding="utf-8"))
        on_tab(page, "#now-front").fill("1.4")
        with page.expect_response(lambda response: response.url.endswith("/api/cloud-centers")) as centers:
            on_tab(page, "#now-front").press("Tab")
        assert centers.value.ok
        page.wait_for_function("window.pendingSaves() === null")
        page.wait_for_load_state("networkidle")
        document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
        speakers = cast(dict[str, dict[str, float]], document["speakers"])
        primary = next(point for point in cast(list[Record], cast(Record, document["receiver_set"])["points"])
                       if point["role"] == "primary")
        px, py, _ = cast(list[float], primary["position_m"])
        mx = sum(point["x"] for point in speakers.values()) / 2
        my = sum(point["y"] for point in speakers.values()) / 2
        cloud, = [item for item in cast(list[Record], document["furniture"]) if item["kind"] == "ceiling_cloud"]
        old, = [item for item in cast(list[Record], before["furniture"]) if item["kind"] == "ceiling_cloud"]
        centre = cast(list[float], cast(Record, cloud["placement"])["bottom_center_m"])
        assert speakers != before["speakers"]  # 喇叭真的搬了
        assert abs(centre[0] - (mx + px) / 2) < 1e-6 and abs(centre[1] - (my + py) / 2) < 1e-6, (centre, mx, my, px, py)
        assert centre[2] == cast(list[float], cast(Record, old["placement"])["bottom_center_m"])[2]
        _clean(page, watched.page_errors + watched.console_errors)
