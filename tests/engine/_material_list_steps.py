"""材料庫清單（#1342 設計稿 IAM1／IAM1b）的共用步驟：一筆住在哪一頁（指定材料／最佳化材料）、在不在收起來的那一格
（示範房、草稿、現成尺寸），由頁面自己說；考卷只講要哪一筆。"""
from __future__ import annotations

from playwright.sync_api import Locator, Page, expect


def material_row(page: Page, material_id: str) -> Locator:
    """切到那一筆所在的那一頁、打開收著它的那一格，回傳那一列。"""
    row = page.locator(f'.catalog-list [data-id="{material_id}"]')
    expect(row).to_have_count(1)
    kind = row.evaluate("node => node.closest('[role=tabpanel]').id.replace('panel-', '')")
    page.locator(f"#tab-{kind}").click()
    row.evaluate("node => { const fold = node.closest('details.catalog-group'); if (fold) fold.open = true; }")
    expect(row).to_be_visible()
    return row
