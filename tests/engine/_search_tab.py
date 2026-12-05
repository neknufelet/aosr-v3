"""02 右欄分頁（search_tabs.js，老闆 12-05）：右欄一次只露一項（擺位、天雲、家具、進階）；考題要按的格子住在哪一格就先換過去。"""
from playwright.sync_api import Locator, Page

# 格子在頁上、住在某一格（data-ss-panel）而那一格現在沒亮，回那一格的名字；不在 02、還沒畫出來、本身就是「進階」那個 details#more（考它開沒開，不能替它打開）回空字串。
_TAB_JS = """sel => { let node = null; try { node = document.querySelector(sel); } catch { return ''; }
  const aside = document.querySelector('.ss-panel[data-tab]'); const panel = node?.closest('[data-ss-panel]');
  if (!aside || !panel || node.id === 'more' || aside.dataset.tab === panel.dataset.ssPanel) return '';
  return panel.dataset.ssPanel; }"""


def show_search_tab(page: Page, name: str) -> None:
    """按 02 右欄頂上那一格，像使用者先換過去；那一排還沒出現（方案還沒讀好）就直接換。"""
    tab = page.locator(f"#ss-tab-{name}")
    if tab.is_visible():
        tab.click()
    else:
        page.evaluate("name => window.showSearchTab(name)", name)


def on_tab(page: Page, selector: str) -> Locator:
    """格子住在 02 右欄哪一格就先換到那一格，再回那個格子；不在 02 或本來就看得到就不動。"""
    name = page.evaluate(_TAB_JS, selector)
    if name:
        show_search_tab(page, name)
    return page.locator(selector)
