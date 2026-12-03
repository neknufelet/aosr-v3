"""材料設計器的幾條中低修補（#1468 第二步包乙）：舊式多層材料複製進來時的散射係數、數字打到一半的上限與板厚、
散射出處補齊後的曲線預覽。

另開一支檔：原本建議放的 test_gui_material_designer_browser.py 另一條線在改，也快到寫法警衛的行數上限。
材料資料全是考卷自編。"""
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response, expect

from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import real_server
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
    with real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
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
    with real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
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
    with real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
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


def test_a31_filling_the_scattering_source_after_a_thickness_change_redraws_the_curve(tmp_path: Path, browser: Browser) -> None:
    """g2 A31：先有曲線；填了散射係數的數字、還沒填出處，接著改空氣層厚度，等曲線回覆再補出處。
    修前預覽帶著整份草稿（含沒寫出處的散射）被擋下，補完出處也不重算，舊曲線與「還沒填齊」那一句一直留著。
    補完出處之後，曲線那一格要是畫好的（沒有留著的錯誤）。"""
    entry = construction(id="reed_scatter", label="葦面散射試板")
    with real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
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
