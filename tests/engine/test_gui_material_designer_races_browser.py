"""材料設計器的幾條中低修補（#1468 第二步包乙）：舊式多層材料複製進來時的散射係數、數字打到一半的上限、板厚與
給程式調的範圍、散射出處補齊後的曲線預覽。

另開一支檔：原本建議放的 test_gui_material_designer_browser.py 另一條線在改，也快到寫法警衛的行數上限。
材料資料全是考卷自編。"""
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response, expect

from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import shared_real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _fields, _save, _saving_done, _tuning_sample

ONE_VALUE: dict[str, object] = {"value": 0.7, "source": "自編散射量測"}
BANDS: dict[str, object] = {"bands": [{"frequency_hz": 125.0, "value": 0.2}, {"frequency_hz": 1000.0, "value": 0.6}],
                            "source": "自編散射表"}


def _entries(page: Page, base: str) -> dict[str, dict[str, object]]:
    rows = cast(list[dict[str, object]], page.request.get(f"{base}/api/materials").json()["materials"])
    return {cast(dict[str, str], row["entry"])["id"]: cast(dict[str, object], row["entry"]) for row in rows if not row["builtin"]}


def _press_save_and_collect_puts(page: Page) -> list[str]:
    """按「儲存」、等這一頁說存完（或擋下），回這一下送出的 PUT。"""
    puts: list[str] = []
    page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
    page.get_by_role("button", name="儲存", exact=True).click()
    _saving_done(page)
    return puts


@pytest.mark.parametrize("scattering", [ONE_VALUE, BANDS], ids=["one_value", "bands"])
def test_a13_copying_an_old_multilayer_keeps_its_scattering(tmp_path: Path, browser: Browser,
                                                            scattering: dict[str, object]) -> None:
    """g2 A13：舊式多層材料（固定材料、多層構造）帶著自己的散射係數，按「複製去改」轉進設計器再存，
    修前只抄層序、背後與幾格共通欄位，散射係數不見（之後照產品預設值算）。單值與逐頻帶兩種都要整個帶過去，含出處。"""
    old = {"kind": "fixed", "id": "loom_scatter", "label": "織房散射板", "source": "試片簿第九頁", "provenance": "measured",
           "links": [], "notes": [], "scattering": scattering,
           "material": {"kind": "assembly", "backing": "air",
                        "layers": [{"kind": "porous", "thickness_m": 0.034, "flow_resistivity_pa_s_m2": 13217, "material_class": "fibrous"},
                                   {"kind": "air", "thickness_m": 0.023}]}}
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/loom_scatter", data=old).ok
        page.goto(f"{base}/materials/designer?copy=loom_scatter")
        expect(page.locator("#workspace")).to_be_visible()
        _save(page, "最佳化材料")
        assert _entries(page, base)["loom_scatter_copy"].get("scattering") == scattering
        assert watched.page_errors == []


def test_a19_unfinished_total_depth_cap_blocks_the_save(tmp_path: Path, browser: Browser) -> None:
    """g2 A19：可調棉原本有合計最深 150 mm，把那一格改成打到一半的「1e」（瀏覽器給空字串、badInput 為真）再按儲存。
    修前當成清空、上限默默拿掉存進去；打到一半要擋下不存。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/woven_sample", data=_tuning_sample()).ok
        before = _entries(page, base)["woven_sample"]
        page.goto(f"{base}/materials/designer?id=woven_sample")
        cap = page.locator('#depth-limits [name="max_total_depth_m"]')
        expect(cap).to_be_editable()
        cap.fill("")
        cap.press_sequentially("1e")
        assert cap.evaluate("input => input.validity.badInput") is True
        puts = _press_save_and_collect_puts(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        assert puts == []
        assert _entries(page, base)["woven_sample"] == before
        assert watched.page_errors == []


def test_a19_unfinished_optional_board_thickness_blocks_the_save(tmp_path: Path, browser: Browser) -> None:
    """g2 A19 的同類路徑：薄板的板厚選填（只算總深），打到一半的「1e」修前當成沒填、把板厚拿掉存進去；要擋下不存。"""
    board = {"kind": "board", "surface_mass_kg_m2": 8.0, "resistance_pa_s_m": 500.0, "thickness_m": 0.012}
    entry = construction(id="slab_lining", label="板面試作", layers=[board, {"kind": "air", "thickness_m": 0.05}])
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/slab_lining", data=entry).ok
        before = _entries(page, base)["slab_lining"]
        page.goto(f"{base}/materials/designer?id=slab_lining")
        expect(page.locator("#name")).to_have_value("板面試作")
        _fields(page, 0)
        thickness = page.locator("#stack article").nth(0).locator('[name="thickness_m"]')
        thickness.fill("")
        thickness.press_sequentially("1e")
        assert thickness.evaluate("input => input.validity.badInput") is True
        puts = _press_save_and_collect_puts(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        assert puts == []
        assert _entries(page, base)["slab_lining"] == before
        assert watched.page_errors == []


def _slit_wool() -> dict[str, object]:
    """自編開縫板（12 mm 板、5 mm 縫、30 mm 縫距）＋棉＋空腔；板開給程式調：板厚 9～15 mm、縫寬 3～8 mm，都沒填買得到的值。"""
    return {"kind": "optimizable", "id": "slit_wool", "label": "開縫棉試板", "provenance": "model", "source": "考卷自編",
            "front": [{"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.005, "slot_spacing_m": 0.03}],
            "front_variables": [{"layer": 0, "field": "thickness_m", "range": [0.009, 0.015], "choices": None, "initial": 0.012},
                                {"layer": 0, "field": "slot_width_m", "range": [0.003, 0.008], "choices": None, "initial": 0.005}],
            "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"},
            "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
            "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.05}, "max_total_depth_m": 0.2}


def _type_unfinished(page: Page, label: str) -> None:
    """把那一格改成打到一半的「1e」：瀏覽器給空字串、badInput 為真。"""
    box = page.get_by_label(label, exact=True)
    box.fill("")
    box.press_sequentially("1e")
    assert box.evaluate("input => input.validity.badInput") is True


def test_a19_unfinished_front_range_blocks_the_save(tmp_path: Path, browser: Browser) -> None:
    """g2 A19 同類（前層範圍）：開縫板的板厚下限、上限兩格都打成打到一半的「1e」再按儲存。修前兩格都當成清空，
    板厚變成「不調」；同一層縫寬還有調，檢查放行，默默存成少了板厚那一格變數。打到一半要擋下不存，講是哪一格。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/slit_wool", data=_slit_wool()).ok
        before = _entries(page, base)["slit_wool"]
        page.goto(f"{base}/materials/designer?id=slit_wool")
        expect(page.locator("#name")).to_have_value("開縫棉試板")
        _fields(page, 0)
        _type_unfinished(page, "板厚下限（mm）")
        _type_unfinished(page, "板厚上限（mm）")
        puts = _press_save_and_collect_puts(page)
        assert puts == []
        assert _entries(page, base)["slit_wool"] == before
        expect(page.locator("#save-message")).to_contain_text("第 1 層的「板厚下限（mm）」數字還沒打完")
        assert watched.page_errors == []


@pytest.mark.parametrize("layer", [0, 1], ids=["wool", "cavity"])
def test_a19_unfinished_wool_or_cavity_range_says_it_is_unfinished(tmp_path: Path, browser: Browser, layer: int) -> None:
    """g2 A19 同類（棉厚／空腔深度範圍）：可調棉那一層或空腔那一層的範圍上限打成「1e」再按儲存。修前當成清空，
    被「上限要填數字」那一條檢查擋下（不會默默存），但講的是沒填、不是沒打完；要跟別的打到一半的格子一樣，
    講第幾層哪一格還沒打完。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/woven_sample", data=_tuning_sample()).ok
        before = _entries(page, base)["woven_sample"]
        page.goto(f"{base}/materials/designer?id=woven_sample")
        expect(page.locator("#name")).to_have_value("試織棉樣")
        _fields(page, layer)
        _type_unfinished(page, "範圍上限（mm）")
        puts = _press_save_and_collect_puts(page)
        assert puts == []
        assert _entries(page, base)["woven_sample"] == before
        expect(page.locator("#save-message")).to_contain_text(f"第 {layer + 1} 層的「範圍上限（mm）」數字還沒打完")
        assert watched.page_errors == []


def test_a31_filling_the_scattering_source_after_a_thickness_change_redraws_the_curve(tmp_path: Path, browser: Browser) -> None:
    """g2 A31：先有曲線；填了散射係數的數字、還沒填出處，接著改空氣層厚度，等曲線回覆再補出處。
    修前預覽帶著整份草稿（含沒寫出處的散射）被擋下，補完出處也不重算，舊曲線與「還沒填齊」那一句一直留著。
    補完出處之後，曲線那一格要是畫好的（沒有留著的錯誤）。"""
    entry = construction(id="reed_scatter", label="葦面散射試板")
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/reed_scatter", data=entry).ok
        with page.expect_response("**/api/material-curve"):
            page.goto(f"{base}/materials/designer?id=reed_scatter")
        expect(page.locator("#curve-state")).to_have_text("")
        page.locator("#scatter-value").fill("0.3")
        _fields(page, 1)
        air = page.locator("#stack article").nth(1).locator('[name="thickness_m"]')

        def seventy(response: Response) -> bool:
            body = response.request.post_data_json if response.url.endswith("/api/material-curve") else None
            return isinstance(body, dict) and body["layers"][1]["thickness_m"] == 0.07

        with page.expect_response(seventy):
            air.fill("70")
        page.locator("#scatter-source").fill("葦面樣片簿第 5 頁")
        expect(page.locator("#curve-state")).to_have_text("")
        assert watched.page_errors == []
