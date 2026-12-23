"""真瀏覽器核對 03 的立面、尺寸表與選取名稱。搜尋頁的舊位置名另以純函式考。

假房間六面（``_zone_naming_room`` 的 zone-naming-sample，數字是考卷自己編的）每一區的號碼與名字釘死：前牆（yL）5 區、
後牆 5 區（鏡像：畫面左緣是右牆）、右牆 8 區含門與窗（鏡像）、左牆整面一區、地板 4 區含地毯、天花 6 區含雲板與吊櫃。
材料庫是同一份檔的 5 筆假材料（門、窗、地毯、木地板、天花吊頂）。
另外幾個手造的直接考純函式 ``nameZones``：喇叭在左邊那塊、整面寬的長條、兩塊中間的直條、牆名定不出前後時不用喇叭與主位。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine._input_step import in_step

SAMPLE = "zone-naming-sample"
SAMPLE_NAMES: dict[str, list[tuple[str, str]]] = {
    "yL": [("z1", "A-1"), ("z2", "A-2"), ("z3", "A-3"), ("auto2", "A-4"), ("auto1", "A-5")],
    "y0": [("z1", "C-1"), ("auto3", "C-2"), ("auto4", "C-3"), ("auto2", "C-4"), ("auto1", "C-5")],
    "xL": [("window", "B-1（窗）"), ("door", "B-2（門）"), ("auto4", "B-3"), ("auto6", "B-4"), ("auto3", "B-5"),
           ("auto5", "B-6"), ("auto1", "B-7"), ("auto2", "B-8")],
    "x0": [("whole_wall", "D-1")],
    "floor": [("rug", "E-1（地毯）"), ("auto2", "E-2"), ("auto3", "E-3"), ("auto1", "E-4")],
    "ceiling": [("z1", "F-1"), ("z2", "F-2"), ("auto1", "F-3"), ("auto2", "F-4"), ("auto3", "F-5"), ("auto4", "F-6")],
}
# 表上每一列（照畫出來的順序）：區代號、「區」那一格的號碼與名字。舊做法表（#zone-table-）拆了（#1265 單元 3 之二第二趟），
# 改讀第 2 段「每一區的位置與大小」那張表（#zoned-list-，同一份 zoneLabels，也照號碼排）。
_TABLE_ROWS = """wall => [...document.querySelectorAll(`#zoned-list-${wall} tr[id^=zone-size-]`)].map(row => {
    const key = row.id.replace(`zone-size-${wall}-`, '');
    return {key, label: row.querySelector('td').textContent}; })"""
# 立面圖上每一個號碼圓：區代號 → {號碼, 圓心離畫面左緣幾 px}；另外畫面上的字（不准再出現「自動」「z1」）。
_BADGES = """() => Object.fromEntries([...document.querySelectorAll('#elevation .zone-number')].map(g => [g.dataset.zoneKey,
    {number: Number(g.dataset.number), text: g.textContent, x: g.querySelector('ellipse').getBoundingClientRect().x}]))"""


def test_every_zone_of_the_sample_room_has_one_name_on_both_the_elevation_and_the_table(
        tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        for wall, expected in SAMPLE_NAMES.items():
            in_step(page, f"#elevation-wall-{wall}").click()
            rows = cast(list[dict[str, object]], page.evaluate(_TABLE_ROWS, wall))
            assert [(row["key"], row["label"]) for row in rows] == expected, wall
            for key, name in expected:
                hover = in_step(page, f"#elevation [data-zone-id={key}] title" if key != "whole_wall" else "#elevation-frame title")
                expect(hover).to_contain_text(name)
                expect(hover).not_to_contain_text("代號")
                expect(hover).not_to_contain_text(re.compile(r"\b(?:z|auto)\d+\b"))
            # 立面圖上同一個號碼；不再畫「z1」「自動」。
            badges = cast(dict[str, dict[str, object]], page.evaluate(_BADGES))
            assert {key: badge["number"] for key, badge in badges.items()} == {key: index for index, (key, _) in enumerate(expected, 1)}, wall
            assert {key: badge["text"] for key, badge in badges.items()} == dict(expected), wall
            words = in_step(page, "#elevation-svg text").all_text_contents()
            assert not [word for word in words if "自動" in word or word.startswith(("z1", "auto"))], words
            in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / f"names-{wall}.png"))
        assert watched.page_errors == [] and watched.console_errors == []


def test_left_and_right_follow_what_the_elevation_shows_on_the_mirrored_back_wall(tmp_path: Path, browser: Browser) -> None:
    """後牆是鏡像（站在房間裡看後牆，左手邊是右牆）：「靠右牆那條」的號碼畫在左緣印著「右牆」的那一邊，不准跟畫面相反。"""
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        for wall, toward_left, toward_right in (("y0", "auto3", "auto2"), ("xL", "auto4", "auto1"), ("floor", "auto2", "auto3")):
            in_step(page, f"#elevation-wall-{wall}").click()
            badges = cast(dict[str, dict[str, float]], page.evaluate(_BADGES))
            left_word = in_step(page, "#elevation-edge-left").text_content()
            right_word = in_step(page, "#elevation-edge-right").text_content()
            assert badges[toward_left]["x"] < badges[toward_right]["x"], wall
            assert (left_word, right_word) == {"y0": ("右牆", "左牆"), "xL": ("前牆", "後牆"), "floor": ("左牆", "右牆")}[wall]
            for key in (toward_left, toward_right):
                expect(in_step(page, f"#wall-zone-name-{wall}-{key}")).to_have_text(dict(SAMPLE_NAMES[wall])[key])
        assert watched.page_errors == [] and watched.console_errors == []


def _names(page: Page, face: dict[str, object]) -> dict[str, str]:
    return cast(dict[str, str], page.evaluate(
        "face => Object.fromEntries([...nameZones(face)].map(([key, label]) => [key, `${label.numberText} ${label.name}`]))", face))


FRONT_EDGES = {"left": "左牆", "right": "右牆", "top": "天花", "bottom": "地板"}


def _face(zones: list[tuple[str, bool, list[float]]], **extra: object) -> dict[str, object]:
    return {"surface": "wall", "role": "front", "width": 4.0, "height": 3.0, "tolerance": 1e-6, "edges": FRONT_EDGES,
            "front": None, "left": None, "speakers": [], "primary": None,
            "zones": [{"key": key, "drawn": drawn, "whole": False, "box": box, "entry": None} for key, drawn, box in zones]} | extra


def test_hand_made_faces_name_speaker_blocks_strips_and_the_strip_between_two_speakers(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        speakers = [{"name": "左聲道喇叭", "at": [0.8, 1.0]}, {"name": "右聲道喇叭", "at": [3.2, 1.0]}]
        # 喇叭在左邊那塊；中間那條直條夾在兩支喇叭那兩塊中間；整面寬的長條貼著地板。號碼：畫的先（左到右），再自動補的（上到下）。
        face = _face([("auto1", False, [0.0, 4.0, 0.0, 0.3]), ("z2", True, [2.6, 4.0, 0.3, 3.0]),
                      ("z1", True, [0.0, 1.4, 0.3, 3.0]), ("auto2", False, [1.4, 2.6, 0.3, 3.0])], speakers=speakers)
        assert _names(page, face) == {"z1": "① 左聲道喇叭後面那塊", "z2": "② 右聲道喇叭後面那塊", "auto2": "③ 兩支喇叭中間那塊",
                                      "auto1": "④ 靠地板那條"}
        # 夾在中間、窄成一條（長邊／短邊 3 以上）才叫「條」；主位在中間那條上就叫主位正前方。
        narrow = _face([("z1", True, [0.0, 1.8, 0.0, 3.0]), ("z2", True, [2.2, 4.0, 0.0, 3.0]), ("auto1", False, [1.8, 2.2, 0.0, 3.0])],
                       speakers=speakers)
        assert _names(page, narrow)["auto1"] == "③ 兩支喇叭中間那條"
        assert _names(page, narrow | {"primary": [2.0, 1.0]})["auto1"] == "③ 主位正前方那條"
        # 整面寬：貼上緣靠天花、貼下緣靠地板，不貼邊、上下沒有有名字的叫中間那條。
        strips = _face([("auto3", False, [0.0, 4.0, 0.0, 1.4]), ("auto1", False, [0.0, 4.0, 1.4, 1.6]),
                        ("auto4", False, [0.0, 4.0, 1.6, 3.0])])
        assert _names(page, strips) == {"auto4": "① 靠天花那塊", "auto1": "② 中間那條", "auto3": "③ 靠地板那塊"}
        # 其他照中心落在三等分；牆名定不出前後（座標名）時不用喇叭與主位（側牆也不用：那裡不是喇叭「後面」）。
        grid = _face([("z1", True, [0.0, 1.0, 2.0, 3.0]), ("z2", True, [1.5, 2.5, 1.0, 2.0]), ("z3", True, [3.0, 4.0, 0.0, 1.0])],
                     speakers=speakers, primary=[2.0, 1.5])
        assert _names(page, grid | {"role": None}) == {"z1": "① 左上那塊", "z2": "② 正中間那塊", "z3": "③ 右下那塊"}
        assert _names(page, grid | {"role": "side"})["z2"] == "② 正中間那塊"
        assert _names(page, grid | {"role": "back"})["z2"] == "② 主位正後方那塊"
        # 地板：前＝前牆那一側、左＝左牆那一側（地板的立面圖前牆在畫面左緣、左牆在下緣）。
        floor = _face([("z1", True, [0.0, 1.0, 0.0, 1.0]), ("z2", True, [3.0, 4.0, 2.0, 3.0])], surface="floor", role=None,
                      edges={"left": "前牆", "right": "後牆", "top": "右牆", "bottom": "左牆"}, front="left", left="bottom")
        assert _names(page, floor) == {"z2": "① 後右那塊", "z1": "② 前左那塊"}
        assert _names(page, floor | {"speakers": speakers[:1], "zones": [
            {"key": "z1", "drawn": True, "whole": False, "box": [0.0, 1.0, 0.5, 1.5], "entry": None}]}) == {"z1": "① 左聲道喇叭底下那塊"}
        # 門、窗、地毯照材料庫分組與顯示名認；號碼超過 20 寫「(21)」。
        door = {"id": "sample_door_solid_26kg", "label": "實心門", "placement": {"group": "door_window"}}
        window = {"id": "sample_window_glass_5mm", "label": "玻璃窗 5 mm", "placement": {"group": "door_window"}}
        carpet = {"id": "carpet_on_concrete", "label": "地毯直接鋪混凝土", "placement": {"group": "floor"}}
        wood = {"id": "sample_floor_wood_on_joists", "label": "木地板", "placement": {"group": "surface_itself"}}
        assert [page.evaluate("entry => zoneSpecialName(entry)", entry) for entry in (door, window, carpet, wood)] == ["門", "窗", "地毯", None]
        assert page.evaluate("[20, 21].map(zoneNumberText)") == ["⑳", "(21)"]
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_drawn_box_over_the_whole_face_is_whole_and_exactly_three_to_one_is_a_strip(tmp_path: Path, browser: Browser) -> None:
    """畫的框四邊都貼到牆邊，跟整面一區同叫「整面」（不叫「靠天花那塊」）；長邊剛好是短邊 3 倍（60 × 20 公分，
    浮點算出來差一點點）兩區都叫「條」，不是一個條一個塊。"""
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert _names(page, _face([("full", True, [0.0, 4.0, 0.0, 3.0])])) == {"full": "① 整面"}
        # 整面排在喇叭、主位前面：蓋住兩支喇叭與主位的整面框照樣叫整面（跟沒切的整面一區同一個先後）。
        speakers = [{"name": "左聲道喇叭", "at": [0.8, 1.0]}, {"name": "右聲道喇叭", "at": [3.2, 1.0]}]
        assert _names(page, _face([("full", True, [0.0, 4.0, 0.0, 3.0])], speakers=speakers, primary=[2.0, 1.0])) == {"full": "① 整面"}
        exact = _names(page, _face([("a", True, [0.0, 0.6, 0.0, 0.2]), ("b", True, [1.0, 1.6, 1.0, 1.2])]))
        assert sorted(exact) == ["a", "b"] and all(name.endswith("那條") for name in exact.values()), exact
        assert watched.page_errors == [] and watched.console_errors == []


def test_search_keeps_repeated_position_names_with_the_original_circled_numbers(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    face = _face([("a", True, [0.25, 0.6, 2.1, 2.5]), ("b", True, [0.75, 1.1, 2.1, 2.5])])
    with _serve(tmp_path) as base, _open(browser, f"{base}/gradient") as watched:
        assert _names(watched.page, face) == {"a": "① 左上那塊", "b": "② 左上那塊"}


@pytest.mark.parametrize("view", ["names", "codes"])
def test_five_zones_show_distinct_names_without_codes(tmp_path: Path, browser: Browser, view: str) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_scheme(page, SAMPLE)
        in_step(page, "#elevation-wall-yL").click()
        names = page.locator('[id^="wall-zone-name-yL-"]')
        expect(names).to_have_count(5)
        if view == "names":
            assert len(set(names.all_text_contents())) == 5, names.all_text_contents()
            assert {row["label"] for row in page.evaluate(_TABLE_ROWS, "yL")} == {"A-1", "A-2", "A-3", "A-4", "A-5"}
        else:
            in_step(page, "#zone-page-open").click()
            page.locator("#zone-cut-yL").click()
            internal_code = re.compile(r"\b(?:z|auto)\d+\b")
            expect(page.locator("#cut-list")).to_contain_text("A-1")  # 03 切區中右欄列這一面每一區
            expect(page.locator("#cut-panel")).not_to_contain_text(internal_code)
            page.locator("#zone-page-close").click()  # 選框、改既有框的數字在尺寸表那一頁（#2112）
            page.locator("#elevation .zone[data-zone-id=z1]").click()
            selection = page.locator("#elevation-selected-name")
            expect(selection).to_contain_text("選取：A-1")
            expect(selection).not_to_contain_text(internal_code)
            expect(page.locator("#zoned-list-yL")).not_to_contain_text(internal_code)
            expect(page.locator("#elevation .zone[data-zone-id=z1] title")).not_to_contain_text(internal_code)
            selection.scroll_into_view_if_needed()
            page.screenshot(path=str(tmp_path / "03-five-zones.png"))
