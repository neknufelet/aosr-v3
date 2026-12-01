"""老闆 12-01「喇叭和座位整組搬到 02」：02 右欄直接看得到喇叭類型與三個距離、耳高；範圍超出房間當場紅框、橘鈕不能按，
改回房間內就放行；落地／書架（書架再分腳架／桌面）在 02 按了就存回方案。方案是考卷自編的書架腳架方案（不是老闆的房間）。"""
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


def test_a_range_outside_the_room_turns_red_and_holds_the_start_button(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.fill("#front-high", "7")  # 房間深 6
        expect(page.locator("#front-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("喇叭超出房間")
        expect(page.locator("#start")).to_be_disabled()
        page.fill("#spacing-high", "4")  # 房間寬 4，再扣一個箱寬
        expect(page.locator("#spacing-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("喇叭超出房間、兩支喇叭超出側牆")
        page.fill("#front-high", "1.5")
        page.fill("#spacing-high", "1.7")
        expect(page.locator("#front-high")).not_to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("")
        page.fill("#listen-high", "5")  # 喇叭最遠 1.5 + 離喇叭 5 > 6
        expect(page.locator("#listen-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("座位超出後牆")
        page.evaluate("start()")
        assert launcher.launched == []
        page.fill("#listen-high", "2.7")
        expect(page.locator("#start")).to_be_enabled()
        page.click("#start")
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_speaker_kind_is_picked_on_02_and_saved_into_the_scheme(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def setup() -> Record:
        return cast(Record, json.loads(path.read_text(encoding="utf-8"))["speaker_setup"])

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        kind, mount = page.locator("#speaker-kind"), page.locator("#speaker-mount")
        expect(kind.get_by_role("button", name="書架")).to_have_attribute("aria-pressed", "true")
        expect(mount.get_by_role("button", name="腳架")).to_have_attribute("aria-pressed", "true")
        kind.get_by_role("button", name="落地").click()
        expect(kind.get_by_role("button", name="落地")).to_have_attribute("aria-pressed", "true")
        expect(mount).to_be_hidden()
        assert (setup()["kind"], setup()["mount"]) == ("floorstanding", "floor")
        kind.get_by_role("button", name="書架").click()
        expect(mount.get_by_role("button", name="腳架")).to_have_attribute("aria-pressed", "true")
        mount.get_by_role("button", name="桌面").click()  # 這一份前面有書桌
        expect(mount.get_by_role("button", name="桌面")).to_have_attribute("aria-pressed", "true")
        assert (setup()["kind"], setup()["mount"]) == ("bookshelf", "desk")
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        _clean(page, watched.page_errors + watched.console_errors)


def test_where_things_are_now_is_set_on_02_and_the_ranges_follow(browser: Browser, tmp_path: Path) -> None:
    """喇叭與主位現在的位置就在平面圖旁邊改（不用勾設定、不用打開座標）：改了搬方案裡的兩支喇叭與座位（周圍座位一起平移），
    範圍沒手動改過就跟著現在位置重放；手動改過的範圍不被蓋掉。拖平面圖上的喇叭也一樣。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def stored() -> Record:
        return cast(Record, json.loads(path.read_text(encoding="utf-8")))

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        for selector, value in (("#now-front", "1"), ("#now-spacing", "1.2"), ("#now-listen", "2.2"), ("#ear-height", "1.2")):
            expect(page.locator(selector)).to_have_value(value)
        page.fill("#now-front", "1.5")
        page.locator("#now-front").press("Tab")
        expect(page.locator("#front-low")).to_have_value("1")  # 現在 1.5，前後各 0.5
        expect(page.locator("#front-high")).to_have_value("2")
        scheme = stored()
        speakers = cast(dict[str, Record], scheme["speakers"])
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (1.5, 1.5)
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.4, 2.6)
        points = cast(list[Record], cast(Record, scheme["receiver_set"])["points"])
        assert [point["position_m"] for point in points] == [[3.7, 2.0, 1.2], [3.8, 2.0, 1.2]]
        page.fill("#spacing-high", "2")  # 手動改過範圍
        page.fill("#now-spacing", "1.6")
        page.locator("#now-spacing").press("Tab")
        expect(page.locator("#now-message")).to_have_text("")
        page.wait_for_function("window.searchFacts()?.now?.spacing_m > 1.5")
        speakers = cast(dict[str, Record], stored()["speakers"])
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.2, 2.8)
        expect(page.locator("#spacing-high")).to_have_value("2")
        expect(page.locator("#spacing-low")).to_have_value("0.7")
        speaker = page.locator('#ss-plan [data-drag="now-speaker"]')
        expect(speaker).to_have_count(2)
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")  # 重讀後那一次重畫完再量
        box = speaker.first.bounding_box()
        assert box is not None
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 40, y)
        page.mouse.move(x + 80, y)
        page.mouse.up()
        page.wait_for_function("window.searchFacts()?.now?.front_distance_m > 1.8")
        moved = cast(dict[str, dict[str, float]], stored()["speakers"])
        assert moved["left"]["x"] == moved["right"]["x"] > 1.8
        _clean(page, watched.page_errors + watched.console_errors)
