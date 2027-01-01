"""構造白話比較列與輸入頁開構造方案在真瀏覽器顯示（結果頁的構造註記一行已併進 test_gui_result_page_visual）。"""
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Route

from aosr.gui.compare_view import scheme_differences
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import scheme_open_button
from tests.engine._gui_cache import gui_load_result_memo as gui_load_result_memo, gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import mixed_scheme
from tests.engine._furniture_cases import reference_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_compare_browser import A_ID, B_ID, pair as pair
from tests.engine.test_gui_compare_routes import _files


@pytest.mark.parametrize("width", (1440, 390))
def test_compare_keeps_plain_construction_summary(tmp_path: Path, browser: Browser,
        pair: tuple[SchemeResult, SchemeResult], width: int) -> None:
    document = mixed_scheme().model_dump(mode="json")
    document["scene"]["room_m"]["Lx"] += 1.0  # 同一張表混一般列：手機上每一列都要自己標 A／B
    rows = scheme_differences(Scheme.model_validate(reference_document()), Scheme.model_validate(document))
    # 材料列由伺服器標好（網頁不拆英文路徑）：旗標跟路徑一致，而且兩種列都有。
    assert all(row.material is row.path.startswith("scene.surface_zones_by_wall.") for row in rows)
    assert any(row.material for row in rows) and any(not row.material for row in rows)
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=width) as watched:
            def construction_rows(route: Route) -> None:
                response = route.fetch()
                data = response.json()
                data["changes"] = [row.model_dump(mode="json") for row in rows]
                route.fulfill(response=response, json=data)
            watched.page.route(f"**/api/compare/{A_ID}/{B_ID}", construction_rows)
            watched.page.reload()
            table = watched.page.locator("#changes")
            watched.page.wait_for_function("document.getElementById('changes').textContent.includes('多層構造')")
            watched.page.get_by_text("比較條件與計算紀錄", exact=True).click()  # 完整那張表收在這裡（#2263）
            watched.page.get_by_text("改動的原始參數（逐層）", exact=True).click()
            text = table.inner_text()
            assert "固定阻抗" in text and "薄板層" in text and "空氣層" in text
            assert "0.15 kg/m²" in text and "0.43 m" in text
            for code in ("assembly", "constant_impedance", "board", "rigid"):
                assert code not in text
            sides = watched.page.evaluate("""() => [...document.querySelectorAll('#changes tr')].slice(1).map((row) =>
                [row.cells[1].dataset.side, row.cells[2].dataset.side, getComputedStyle(row.cells[1], '::before').content,
                 getComputedStyle(row.cells[2], '::before').content])""")
            assert sides and all(a == "A" and b == "B" for a, b, _a_mark, _b_mark in sides)
            header = watched.page.locator("#changes tr:has(th)")
            if width < 600:
                assert header.is_hidden()
                assert all("A" in a_mark and "B" in b_mark for _a, _b, a_mark, b_mark in sides), sides
            else:
                assert header.is_visible()
                assert all(a_mark == b_mark == "none" for _a, _b, a_mark, b_mark in sides), sides
            assert watched.page_errors == []


def test_input_opens_construction_without_rewriting_layers(tmp_path: Path, browser: Browser) -> None:
    (tmp_path / "schemes").mkdir()
    scheme = mixed_scheme().model_copy(update={"scheme_id": "construction"})
    (tmp_path / "schemes" / "construction.json").write_text(scheme.model_dump_json())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_button = scheme_open_button(page, "construction")
        with page.expect_response("**/api/input-preview") as response:
            open_button.click()
        assert response.value.status == 200
        page.wait_for_function("!document.querySelector('main').inert")
        assert page.locator("#layer-floor-0-surface_mass_kg_m2").input_value() == "0.15"
        assert page.locator("#layer-floor-1-thickness_m").input_value() == "0.43"
        assert "薄板層" in page.locator("#construction-floor").inner_text()
        assert page.evaluate("collect().scene.surface_zones_by_wall.floor") == scheme.model_dump(mode="json")["scene"]["surface_zones_by_wall"]["floor"]
        assert watched.page_errors == []
