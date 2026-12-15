"""老闆 12-01「喇叭和座位整組搬到 02」：02 右欄直接看得到喇叭類型與三個距離、耳高；範圍超出房間當場紅框、橘鈕不能按，
改回房間內就放行；落地／書架（書架再分腳架／桌面）在 02 按了就存回方案。方案是考卷自編的書架腳架方案（不是老闆的房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data, _no_mode


def test_a_range_outside_the_room_turns_red_and_holds_the_start_button(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#front-high").fill("7")  # 房間深 6
        expect(page.locator("#front-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("喇叭超出房間")
        expect(page.locator("#start")).to_be_disabled()
        on_tab(page, "#spacing-high").fill("4")  # 房間寬 4，再扣一個箱寬
        expect(page.locator("#spacing-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("喇叭超出房間、兩支喇叭超出側牆")
        on_tab(page, "#front-high").fill("1.5")
        on_tab(page, "#spacing-high").fill("1.7")
        expect(page.locator("#front-high")).not_to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("")
        on_tab(page, "#listen-high").fill("5")  # 喇叭最遠 1.5 + 離喇叭 5 > 6
        expect(page.locator("#listen-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("座位超出後牆")
        page.evaluate("start()")
        assert launcher.launched == []
        on_tab(page, "#listen-high").fill("2.7")
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#start").click()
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
    認不出工作或聆聽模式時，範圍沒手動改過就跟著現在位置重放；手動改過的範圍不被蓋掉。拖平面圖上的喇叭也一樣。"""
    data_dir = _no_mode(_data(tmp_path))
    path = data_dir / "schemes" / f"{NAME}.json"

    def stored() -> Record:
        return cast(Record, json.loads(path.read_text(encoding="utf-8")))

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        for selector, value in (("#now-front", "1"), ("#now-spacing", "1.2"), ("#now-listen", "2.2"), ("#ear-height", "1.2")):
            expect(page.locator(selector)).to_have_value(value)
        on_tab(page, "#now-front").fill("1.5")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#front-low")).to_have_value("1")  # 現在 1.5，前後各 0.5
        expect(page.locator("#front-high")).to_have_value("2")
        scheme = stored()
        speakers = cast(dict[str, Record], scheme["speakers"])
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (1.5, 1.5)
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.4, 2.6)
        points = cast(list[Record], cast(Record, scheme["receiver_set"])["points"])
        assert [point["position_m"] for point in points] == [[3.7, 2.0, 1.2], [3.8, 2.0, 1.2]]
        on_tab(page, "#spacing-high").fill("2")  # 手動改過範圍
        on_tab(page, "#now-spacing").fill("1.6")
        on_tab(page, "#now-spacing").press("Tab")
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
        page.mouse.move(x, y + 40)
        page.mouse.move(x, y + 80)
        page.mouse.up()
        page.wait_for_function("window.searchFacts()?.now?.front_distance_m > 1.8")
        moved = cast(dict[str, dict[str, float]], stored()["speakers"])
        assert moved["left"]["x"] == moved["right"]["x"] > 1.8
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize(("kind", "which", "dx", "dy", "grows"), [
    ("front-low", 0, 0, 40, True), ("front-low", 0, 0, -40, False),
    ("front-high", 0, 0, 40, True), ("front-high", 0, 0, -40, False),
    ("spacing-low", 0, -30, 0, True), ("spacing-low", 0, 30, 0, False), ("spacing-high", 0, -40, 0, True),
    ("spacing-high", 1, 40, 0, True), ("spacing-low", 1, 30, 0, True),  # 鏡像那一支的框：往外拉一樣變寬
    ("listen-low", 0, 0, -40, False), ("listen-low", 0, 0, 40, True),
    ("listen-high", 0, 0, 40, True), ("listen-high", 0, 0, -40, False),
])
def test_every_range_handle_drags_both_ways_in_tenths(browser: Browser, tmp_path: Path, kind: str, which: int,
                                                     dx: int, dy: int, grows: bool) -> None:
    """KKT 12-01「不能拉」：每個把手往兩邊都拖得動、0.1 m 一格、把手不疊在一起（這間 x0 前牆：往下離前牆變遠；
    左喇叭的框往左拉間距變寬、往中線拉變窄；右喇叭的框往右拉一樣變寬）。範圍照現在位置前後 0.5 m（認不出模式），
    離前牆最近不貼著清單的下限，往前牆拖還有整格可走。"""
    data_dir = _no_mode(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator(f"#{kind}")).not_to_have_value("")
        before = float(page.locator(f"#{kind}").input_value())
        handles = page.locator("#ss-plan [data-drag]")
        expect(handles.first).to_be_visible()
        centres = [(round(b["x"] + b["width"] / 2), round(b["y"] + b["height"] / 2))
                   for b in (handles.nth(index).bounding_box() for index in range(handles.count())) if b is not None]
        assert len(centres) == len(set(centres)), centres  # 沒有兩個把手疊在同一點
        box = page.locator(f'#ss-plan [data-drag="{kind}"]').nth(which).bounding_box()
        assert box is not None
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + dx / 2, y + dy / 2)
        page.mouse.move(x + dx, y + dy)
        page.mouse.up()
        after = float(page.locator(f"#{kind}").input_value())
        assert (after > before) if grows else (after < before), (before, after)
        assert abs(after * 10 - round(after * 10)) < 1e-9, after
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_scheme_without_a_speaker_type_starts_with_no_typing(browser: Browser, tmp_path: Path) -> None:
    """KKT 12-01「箱寬要填」：方案沒設喇叭類型，打開 02 什麼都不填按橘鈕就開跑（照書架、腳架的代表箱體），不跳必填。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    del document["speaker_setup"]
    path.write_text(json.dumps(document), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#speaker-summary")).to_contain_text("書架喇叭・放腳架")
        expect(page.locator("#cabinet-width")).not_to_have_value("")
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        assert "要填" not in page.locator("body").inner_text()
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_posture_is_picked_on_02(browser: Browser, tmp_path: Path) -> None:
    """模式那一排搬到 02（老闆 12-01）：這份是工作模式（耳高 1.2、書桌）；按聆聽換成沙發、茶几、耳高 1.05 存回方案。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        posture = page.locator("#posture")
        expect(posture.get_by_role("button", name="工作模式")).to_have_attribute("aria-pressed", "true")
        posture.get_by_role("button", name="聆聽模式").click()
        expect(posture.get_by_role("button", name="聆聽模式")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#ear-height")).to_have_value("1.05")
        stored = cast(Record, json.loads(path.read_text(encoding="utf-8")))
        kinds = sorted(str(cast(Record, item)["kind"]) for item in cast(list[object], stored["furniture"]))
        assert kinds == ["coffee_table", "sofa"]
        primary, = [point for point in cast(list[Record], cast(Record, stored["receiver_set"])["points"])
                    if point["role"] == "primary"]
        assert cast(list[float], primary["position_m"])[2] == 1.05
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_cloud_angle_is_fixed_or_searched(browser: Browser, tmp_path: Path) -> None:
    """KKT 12-01：天雲「有／沒有」，有才出現第二排「角度固定（一格，存進方案）／程式搜角度（預設 ±15°，11-30）」。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def tilt() -> object:
        stored = cast(Record, json.loads(path.read_text(encoding="utf-8")))
        cloud, = [item for item in cast(list[Record], stored.get("furniture") or []) if item["kind"] == "ceiling_cloud"]
        return cast(Record, cloud["placement"]).get("tilt_deg", 0.0)

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-angle-row")).to_be_hidden()
        on_tab(page, "#cloud-on").click()
        expect(on_tab(page, "#cloud-angle-row")).to_be_visible()
        expect(page.locator("#tilt-search")).to_have_attribute("aria-pressed", "true")  # 新加的天雲照預設範圍搜
        expect(page.locator("#cloud-tilt-low")).to_have_value("-15")
        expect(page.locator("#cloud-tilt-high")).to_have_value("15")
        expect(page.locator("#cloud-angle-fields")).to_be_hidden()
        on_tab(page, "#tilt-fixed").click()
        expect(page.locator("#cloud-tilt-fields")).to_be_hidden()
        expect(page.locator("#cloud-tilt-low")).to_have_value("")
        expect(page.locator("#cloud-angle")).to_have_value("0")
        on_tab(page, "#cloud-angle").fill("5")
        on_tab(page, "#cloud-angle").press("Tab")
        # 等這一次真的存好（「已存」可能是上一下加天雲留下的那一句，Astra 審包三＋四低 17）；固定角度跟搜尋同一個正方向：
        # 這間前牆 x0，搜尋取 +5° 時引擎存的天雲本地轉角是 −5°（Astra 審包三＋四第 5 條），格子照講法顯示 5。
        page.wait_for_function("window.pendingSaves() === null")
        assert tilt() == -5.0
        expect(page.locator("#cloud-angle")).to_have_value("5")
        on_tab(page, "#tilt-search").click()
        expect(on_tab(page, "#cloud-tilt-fields")).to_be_visible()
        expect(page.locator("#cloud-tilt-high")).to_have_value("15")
        on_tab(page, "#cloud-off").click()
        expect(page.locator("#cloud-angle-row")).to_be_hidden()
        expect(page.locator("#cloud-tilt-fields")).to_be_hidden()
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_surrounding_points_distance_is_one_field_and_points_leaving_the_room_are_named(browser: Browser, tmp_path: Path) -> None:
    """老闆 12-01：「周圍點離主位多遠」一格；周圍點跟著主位畫在平面圖上，現在或座位搬到搜尋範圍最遠時會出房間的標紅、
    右欄一行講是哪一點。這份的周圍點在主位往 +x 0.1 m（方向寫左），房間深 6 m。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def side() -> list[float]:
        stored = cast(Record, json.loads(path.read_text(encoding="utf-8")))
        point, = [point for point in cast(list[Record], cast(Record, stored["receiver_set"])["points"]) if point["role"] == "surrounding"]
        return cast(list[float], point["position_m"])

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#around-distance")).to_have_value("0.1")
        expect(page.locator("#ss-plan circle.around")).to_have_count(1)
        on_tab(page, "#around-distance").fill("0.5")
        on_tab(page, "#around-distance").press("Tab")
        page.wait_for_function("Math.abs(window.searchFacts()?.surrounding_m?.[0]?.offset_m?.[0] - 0.5) < 1e-9")
        assert side() == [3.7, 2.0, 1.2]
        expect(page.locator("#around-message")).to_have_text("")
        on_tab(page, "#posture [data-posture=custom]").click()
        on_tab(page, "#front-high").fill("1.5")
        on_tab(page, "#listen-high").fill("4.4")  # 喇叭最遠 1.5 + 4.4 = 5.9，周圍點再往後 0.5 就出了 6 m 的後牆
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        expect(page.locator("#around-message")).to_have_text("")  # 座位離後牆至少 1 m（預設，#1414）：座位最遠到 5 m，周圍點還在房內
        on_tab(page, "#seat-rear").fill("")  # 不限
        expect(page.locator("#around-message")).to_have_text("左那一點會跑出房間")
        expect(page.locator("#ss-plan circle.around.out")).to_have_count(1)
        expect(page.locator("#start")).to_be_enabled()  # 只標出來，不擋開跑
        on_tab(page, "#listen-high").fill("2.7")
        expect(page.locator("#around-message")).to_have_text("")
        on_tab(page, "#around-distance").fill("3")  # 現在就在房間外：伺服器不收，照它講
        on_tab(page, "#around-distance").press("Tab")
        expect(page.locator("#now-message")).to_contain_text("超出房間")
        assert side() == [3.7, 2.0, 1.2]
        _clean(page, watched.page_errors + watched.console_errors)
