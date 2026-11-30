"""#1342 設計稿 IA02 的 02 喇叭和座位真網頁：沒搜過的方案照進階參數清單填好、頁底橘鈕按一次就檢查加開跑；
平面圖上拖白方塊就是改範圍那幾格；天雲開關、厚度與下緣離天花存回方案。

方案是這裡自編的（flow_project 的書架腳架方案，名字對齊檔名）；開服務那一層換成假的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.gui.params_view import advanced_default
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record

ROOM = {"Lx": 6.0, "Ly": 4.0, "Lz": 3.0}


def _data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    document = flow_project("stand").model_dump(mode="json") | {"scheme_id": NAME}
    assert document["scene"]["room_m"] == ROOM
    (data_dir / "schemes" / f"{NAME}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _default(key: str) -> object:
    return advanced_default(key)


def _settings(data_dir: Path) -> Record:
    job, = (data_dir / "search-jobs").iterdir()
    return cast(Record, json.loads((job / "settings.json").read_text(encoding="utf-8")))


def test_one_click_start_uses_the_registry_defaults_and_the_whole_room(browser: Browser, tmp_path: Path) -> None:
    """抓沒搜過的方案按橘鈕還要人填格子、題數或細算沒照清單、範圍不是整間房（x0 前牆：深 6、寬 4）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#source-chip")).to_contain_text("6 × 4 × 3 m")
        expect(page.locator("#budget")).to_have_value(str(_default("placement_search.budget")))
        expect(page.locator("#more")).not_to_have_attribute("open", "")
        page.click("#start")
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        settings = _settings(data_dir)
        low = _default("room_search.min_distance_m")
        layout = cast(Record, settings["layout"])
        assert layout["front_distance_m"] == {"low": low, "high": ROOM["Lx"]}
        assert layout["spacing_m"] == {"low": low, "high": ROOM["Ly"]}
        assert layout["listening_distance_m"] == {"low": low, "high": ROOM["Lx"]}
        assert settings["budget"] == _default("placement_search.budget")
        assert settings["convergence_run"] == _default("placement_search.convergence_run")
        assert settings["refine"] == {"budget": _default("placement_search.refine_budget"),
                                      "convergence_run": _default("placement_search.refine_convergence")}
        _clean(page, watched.page_errors + watched.console_errors)


def test_dragging_the_plan_writes_the_ranges(browser: Browser, tmp_path: Path) -> None:
    """抓拖了框格子沒跟著改、拖過頭超出房間或最遠小於最近、＋ 禁區畫不出來或 × 刪不掉、3D 切不過去或切不回來。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#front-high")).to_have_value("6")

        def drag(kind: str, dx: float, dy: float) -> None:
            box = page.locator(f'#ss-plan [data-drag="{kind}"]').first.bounding_box()
            assert box is not None
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + dx / 2, y + dy / 2)
            page.mouse.move(x + dx, y + dy)
            page.mouse.up()
            page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")  # 放開後重畫完再量下一個把手

        drag("front-high", -300, 0)
        high = float(page.locator("#front-high").input_value())
        assert 0.5 < high < ROOM["Lx"]
        drag("front-low", 2000, 0)  # 拖過頭：停在最遠減 5 公分
        assert abs(float(page.locator("#front-low").input_value()) - (high - 0.05)) < 1e-9
        drag("listen-high", 5000, 0)  # 主位最遠到房間後牆：離喇叭最遠 ≤ 深 6
        assert float(page.locator("#listen-high").input_value()) <= ROOM["Lx"]
        page.click("#add-keep-out")
        expect(page.locator("#ss-plan polygon.keep-out")).to_have_count(1)
        page.click('#ss-plan [data-drag="remove"]')
        expect(page.locator("#keep-out .box-row")).to_have_count(0)
        page.click("#view-3d")  # 3D 跟平面同一格：切過去平面藏起來、＋ 禁區也收起來，切回來再出現
        expect(page.locator("#room-3d")).to_be_visible()
        expect(page.locator("#ss-plan")).to_be_hidden()
        expect(page.locator("#add-keep-out")).to_be_hidden()
        page.click("#view-plan")
        expect(page.locator("#ss-plan")).to_be_visible()
        expect(page.locator("#room-3d")).to_be_hidden()
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_cloud_switch_and_sizes_save_into_the_scheme(browser: Browser, tmp_path: Path) -> None:
    """抓天雲開關沒存回方案、厚度單位（公分）換錯、下緣離天花沒換成底面高度、比厚度小的距離被收下。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def cloud() -> Record | None:
        furniture = json.loads(path.read_text(encoding="utf-8")).get("furniture") or []
        return next((item for item in furniture if item["kind"] == "ceiling_cloud"), None)

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-block")).to_be_visible()
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        page.click("#cloud-on")
        expect(page.locator("#cloud-fields")).to_be_visible()
        expect(page.locator("#ss-plan polygon.cloud")).to_have_count(1)
        assert cloud() is not None
        page.fill("#cloud-thick", "8")
        page.locator("#cloud-thick").dispatch_event("change")
        page.fill("#cloud-gap", "25")  # 前一次還在存就接著改：排隊存，不被吃掉
        page.locator("#cloud-gap").dispatch_event("change")

        def sizes() -> tuple[float, float] | None:
            item = cloud()
            return None if item is None else (cast(float, item["height_m"]),
                                              cast(list[float], cast(Record, item["placement"])["bottom_center_m"])[2])
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        for _ in range(50):
            if sizes() == (0.08, ROOM["Lz"] - 0.25):
                break
            page.wait_for_timeout(100)
        found = sizes()
        assert found is not None
        assert abs(found[0] - 0.08) < 1e-9 and abs(found[1] - (ROOM["Lz"] - 0.25)) < 1e-9, found
        expect(page.locator("#cloud-gap")).to_have_value("25")
        page.fill("#cloud-gap", "5")
        page.locator("#cloud-gap").dispatch_event("change")
        expect(page.locator("#cloud-message")).to_contain_text("下緣離天花要比厚度大")
        page.click("#cloud-on")
        expect(page.locator("#cloud-fields")).to_be_hidden()
        assert cloud() is None
        _clean(page, watched.page_errors + watched.console_errors)
