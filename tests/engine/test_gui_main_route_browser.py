"""老闆的主要路線（12-01）：開一份已經算好的方案，回 01 從頭改尺寸、材料、門窗，再往下走。改的那一份存成新的一份
（算好的那一份不動），01 不冒 03 的分區問題、不卡存檔，03 的分區跟著房間縮進牆內，畫面一路沒有卡住回不去的地方。
方案是考卷自編的（控制組房間加兩面切區），不是老闆的房間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import LIMITS_RED_WORDS, open_zone_page, set_room
from tests.engine._input_step import in_step, show_setup_tab, show_step
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

ROOM = "computed-room"
COPY = f"{ROOM}-2"
READY = "document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert"
__all__ = ["browser", "result"]
Doc = dict[str, object]


def _zoned(result: SchemeResult) -> SchemeResult:
    """控制組房間（改名）：地板切一塊地毯區、喇叭後面那面牆切成左中右三區（中間那一區不貼牆邊，房間改小時一定要整面縮）。"""
    document = cast(Doc, json.loads(result.scheme.model_dump_json()))
    document["scheme_id"] = ROOM
    scene = cast(Doc, document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    plain = {wall: {"kind": "constant_impedance", "impedance_pa_s_m": value} for wall, value in impedance.items()}
    zones: dict[str, list[Doc]] = {wall: [{"area": "whole_wall", "material": material}] for wall, material in plain.items()}
    third = round(room["Ly"] / 3, 3)
    zones["x0"] = [{"area": "rectangle", "id": key, "u_m": [start, end], "v_m": [0.0, room["Lz"]], "material": plain["x0"]}
                   for key, start, end in (("a", 0.0, third), ("b", third, 2 * third), ("c", 2 * third, room["Ly"]))]
    zones["floor"] = [{"area": "rectangle", "id": "rug", "u_m": [1.0, 2.0], "v_m": [1.0, 2.0], "material": plain["floor"]},
                      {"area": "rectangle", "id": "rest", "u_m": [0.0, room["Lx"]], "v_m": [0.0, 1.0], "material": plain["floor"]},
                      {"area": "rectangle", "id": "rest2", "u_m": [0.0, 1.0], "v_m": [1.0, room["Ly"]], "material": plain["floor"]},
                      {"area": "rectangle", "id": "rest3", "u_m": [2.0, room["Lx"]], "v_m": [1.0, room["Ly"]], "material": plain["floor"]},
                      {"area": "rectangle", "id": "rest4", "u_m": [1.0, 2.0], "v_m": [2.0, room["Ly"]], "material": plain["floor"]}]
    scene["surface_zones_by_wall"] = zones
    # 控制組的替身算法不收切區，結果照控制組那一份、方案換成切過區的這一份（考的是畫面與存檔，不是數字）。
    return result.model_copy(update={"scheme": Scheme.model_validate(document)})


def test_back_to_01_on_a_computed_scheme_saves_a_copy_and_never_gets_stuck(tmp_path: Path, browser: Browser,
                                                                           result: SchemeResult) -> None:
    computed = _zoned(result)
    original = _saved(tmp_path, computed).read_text(encoding="utf-8")
    _bundle(tmp_path, computed, "1" * 32)
    room = computed.scheme.scene.room_m
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1600) as watched:
        page = watched.page
        page.goto(base + f"/?scheme={ROOM}")
        page.wait_for_function(READY)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        # 從頭改：房間短一截（中間那一區放不進去，整面照比例縮）、地板換一種、前牆加一個門。
        set_room(page, "Ly", str(round(room.Ly * 0.7, 2)))
        page.wait_for_function("!pendingRoomResize()")
        page.wait_for_function(READY)
        expect(page.locator("#save-id")).to_have_value(COPY)
        # 圖下那一行尺寸跟輸入格同一個數字（逐頁審查第 7 條：以前存不進去時還是舊尺寸；12-05 從頂列搬到圖下）。
        expect(page.locator("#top-room-size")).to_contain_text(f"{round(room.Ly * 0.7, 2):g}")
        floor = in_step(page, '#initial-materials .initial-row[data-group="floor"]')
        floor.click()
        page.locator("#initial-materials .initial-pick button").filter(has_text="混凝土地板").click()
        expect(floor).to_contain_text("混凝土地板")
        show_setup_tab(page, "openings")
        doors = page.locator("#initial-openings-count")
        editor = page.locator(".initial-openings")
        editor.get_by_label("加哪一種").select_option("door_wood_solid")
        editor.locator("#initial-opening-add").click()
        expect(doors).to_contain_text("門 1")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "saved")
        assert page.evaluate("document.body.dataset.step") == "01"
        said = page.locator("#messages").inner_text()
        assert "分區" not in said and "超出" not in said, said
        # 算好的那一份一個字都沒動；改的存成新的一份，整份方案驗得過。
        assert (tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8") == original
        copy = json.loads((tmp_path / "schemes" / f"{COPY}.json").read_text(encoding="utf-8"))
        Scheme.model_validate(copy)
        assert copy["scene"]["room_m"]["Ly"] == round(room.Ly * 0.7, 2)
        page.screenshot(path=tmp_path / "route-01.png")
        # 往下走到 03：分區照著新房間，沒有紅字那一行；回 01 照樣回得去。
        open_zone_page(page)
        expect(page.locator("#zone-page")).not_to_contain_text(LIMITS_RED_WORDS)
        page.screenshot(path=tmp_path / "route-03.png")
        show_step(page, "01")
        page.wait_for_function(READY)
        expect(page.locator("#save-id")).to_have_value(COPY)
        expect(page.locator("#calculate")).to_be_enabled()
        _assert_quiet(watched)
