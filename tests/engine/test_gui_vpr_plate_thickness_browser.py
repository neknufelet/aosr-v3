"""材料設計器的薄板層有一格選填的板厚（Astra 補審 #1174 r1-1）：填了算進總深、存進檔；清掉就不存這一鍵。"""
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_material_designer_browser import _add, _designer, _fields, _save, _stored


def test_board_thickness_is_optional_counts_in_total_and_saves(tmp_path: Path, browser: Browser) -> None:
    with _designer(tmp_path, browser) as (page, base):
        name = "鋼板試排"
        page.get_by_label("名稱", exact=True).fill(name)
        _add(page, "board", "porous")
        rows = page.locator("#stack article")
        _fields(page, 1)
        rows.nth(1).locator('input[name="thickness_m"]').fill("60")
        # 「＋薄板」照內建那一筆鋼板的第一層放，帶著它的 1 mm 板厚（#1118 r1-1 補上的）；先清掉，考沒填的樣子。
        assert _fields(page, 0)["thickness_m"] == "1"
        rows.nth(0).locator('input[name="thickness_m"]').fill("")
        expect(rows.nth(0).get_by_label("板厚（mm）")).to_be_visible()
        expect(page.locator("#total")).to_have_text("60 mm（未計無厚度資料的層）")
        rows.nth(0).locator('input[name="thickness_m"]').fill("3")
        expect(page.locator("#total")).to_have_text("63 mm")
        expect(rows.nth(0).locator(".size")).to_have_text("3 mm")
        _save(page, "最佳化材料")
        saved, = [entry for entry in _stored(page, base).values() if entry["label"] == name]
        assert saved["layers"][0]["thickness_m"] == 0.003
        rows.nth(0).locator('input[name="thickness_m"]').fill("")
        expect(page.locator("#total")).to_have_text("60 mm（未計無厚度資料的層）")
        _save(page, "最佳化材料")
        saved, = [entry for entry in _stored(page, base).values() if entry["label"] == name]
        assert "thickness_m" not in saved["layers"][0]
