"""方案輸入頁分兩步（#1342）：01 房間、03 貼什麼同一頁只露一步；考題要按的格子住在哪一步就先換過去。"""
from playwright.sync_api import Locator, Page, expect

_STEP_03 = ("#elevation", "#calculate", "#zone-page-open", "#stop", "#zone-to-search", "#walls", "#wall-", "#edit-wall-original",
            "#zone-numbers", "#run-", "#result-link", "#result-stale", "#next-", "#search-action", "#input-footer", "#current-stop",
            "#followed-stop", "#other-runs", "#zone-methods-row", "#calculate-action", "#zone-goto-")
_STEP_01 = ("#room-", "#plan-", "#view-", "#fact-", "#edit-speakers", "#add-furniture", "#edit-original", "#speaker", "#receivers",
            "#coordinates", "#advanced", "#furniture", "#shortcut-", "#use-", "#source-model", "#scattering", "#representative",
            "#cabinet", "#original-", "#placement-", "#input-setup", "#zoom-", "#stand-height", "#to-step-02", "#labels-")


# 格子已經在頁上就照它住在哪一段判（#scheme-section 是 01，#wall-section 與頁底 #input-footer 是 03）；還沒畫出來的照名字開頭判。
_STEP_JS = """sel => { if (!document.body.dataset.step) return 'none'; let node = null;
  try { node = document.querySelector(sel); } catch { return null; }
  return !node ? null : node.closest('#wall-section, #input-footer') ? '03' : node.closest('#scheme-section') ? '01' : 'none'; }"""
# 「這間房貼什麼」開著時整個輸入頁藏著（03 的第一層）：要按輸入頁上的格子，先按它的「切區與尺寸」回到第三層。
_UNDER_ZONE_PAGE_JS = """sel => { let node = null; try { node = document.querySelector(sel); } catch { return false; }
  return Boolean(node && node.closest('main') && document.body.classList.contains('zone-page-open')); }"""


# 01 的喇叭、座位、座標、進階、原方案搬到 02 之後（老闆 12-01），那幾格留在 01 當方案的載體、藏著（#setup-carriers）；
# 考那條資料路的考卷要按它們時先露出來（畫面上看不到它們由 test_gui_input_room_only_browser 考）。
_CARRIER = ("#edit-speakers", "#edit-original", "#speaker", "#receiver", "#coordinates", "#advanced", "#use-",
            "#source-model", "#scattering", "#representative", "#cabinet", "#original-", "#placement-", "#zoom-", "#view-zoom",
            "#stand-height", "#labels-", "#fact-speakers", "#fact-primary", "#fact-original", "#speakers", "#receivers")
REVEAL_JS = """() => { document.getElementById('setup-carriers').hidden = false; document.querySelector('.zoom-views').hidden = false; }"""


def reveal_carriers(page: Page) -> None:
    if page.evaluate("Boolean(document.getElementById('setup-carriers'))"):
        page.evaluate(REVEAL_JS)


def leave_zone_page(page: Page) -> None:
    """「這間房貼什麼」開著就按「切區與尺寸」回到輸入頁（方案選單、儲存、切區都在那裡）；沒開著就不動。
    開頁還在讀（停在 03 重新整理時，方案開好才打開這一頁）先等讀完，不然剛看完沒開、它才打開。"""
    page.wait_for_function("document.body.dataset.inputStart !== 'loading'")
    if page.evaluate("document.body.classList.contains('zone-page-open')"):
        page.locator("#zone-page-close").click()
        expect(page.locator("#zone-page")).to_be_hidden()


def in_step(page: Page, selector: str, has_text: str | None = None) -> Locator:
    """格子住在哪一步就先換到那一步（像使用者先按頂列那一格），再回那個格子；不在方案輸入頁、或本來就在那一步就不動。"""
    step = page.evaluate(_STEP_JS, selector)
    if step is None:
        step = "03" if selector.startswith(_STEP_03) else "01" if selector.startswith(_STEP_01) else "none"
    if step != "none" and page.evaluate("document.body.dataset.step ?? null") not in (None, step):
        show_step(page, step)
    elif page.evaluate(_UNDER_ZONE_PAGE_JS, selector):
        leave_zone_page(page)
    if selector.startswith(_CARRIER):
        reveal_carriers(page)
    show_setup_tab_for(page, selector)
    return page.locator(selector, has_text=has_text)


# 01 右欄分頁（setup_tabs.js，老闆 12-05）：一次只露一項，其他藏著。格子已經在頁上就照它住在哪一頁換過去；
# 還沒畫出來的（門窗那一塊、家具數字格要等方案讀好才畫）照名字開頭判。
_TAB_OF = (("#shortcut-", "mode"), ("#fact-mode", "mode"), ("#room-min-", "room"), ("#room-max-", "room"), ("#room-range", "room"),
           ("#fact-room", "room"), ("#room-upload", "room"), ("#initial-materials", "materials"), (".initial-row", "materials"),
           (".initial-pick", "materials"), (".initial-openings", "openings"), ("#initial-opening", "openings"),
           ("#initial-openings-box", "openings"), (".initial-opening", "openings"), ("#add-furniture", "furniture"),
           ("#furniture-", "furniture"), ("#fact-furniture", "furniture"), ("#readonly-furniture", "furniture"),
           ("#room-search-list", "search"))
# 格子自己就藏著（例如只給程式讀寫的 #room-Lx）換頁也看不到：不換。頁面鎖著（存檔中）也不按。
_HIDDEN_TAB_JS = """sel => { let node = null; try { node = document.querySelector(sel); } catch { return null; }
  const panel = node?.closest('[data-setup-panel]'); if (!panel) return null;
  if (!panel.hidden || document.querySelector('main')?.inert) return '';
  for (let at = node; at && at !== panel; at = at.parentElement)
    if (at.hidden || getComputedStyle(at).display === 'none') return '';
  return panel.dataset.setupPanel; }"""


def show_setup_tab(page: Page, name: str) -> None:
    """按 01 右欄頂上那一格（用途、房間、材質、門窗、家具），像使用者先換到那一頁。"""
    tab = page.locator(f'#setup-tabs [data-setup-tab="{name}"]')
    if tab.get_attribute("aria-pressed") != "true":
        tab.click()
    expect(page.locator(f'[data-setup-panel="{name}"]')).to_be_visible()


def show_setup_tab_for(page: Page, selector: str) -> None:
    """格子住在 01 右欄藏著的那一頁就先換過去；不在右欄分頁裡（或不在 01）就不動。"""
    if page.evaluate("document.body.dataset.step ?? null") != "01" or not page.evaluate("Boolean(document.getElementById('setup-tabs'))"):
        return
    name = page.evaluate(_HIDDEN_TAB_JS, selector)
    if name is None:
        name = next((tab for prefix, tab in _TAB_OF if selector.startswith(prefix)), "")
        if name and page.evaluate(f"document.querySelector('[data-setup-panel=\"{name}\"]')?.hidden === false"
                                  " || Boolean(document.querySelector('main')?.inert)"):
            name = ""
    if name:
        show_setup_tab(page, name)


def show_step(page: Page, step: str, *, zones: bool = False) -> None:
    """按頂列那一格換到方案輸入頁的 01 房間或 03 貼什麼（#1342：同一頁分兩步、只露現在那一步，input_steps.js）。

    03 的第一層是「這間房貼什麼」：``zones`` 為真就停在那裡；不然再按它的「切區與尺寸」進第三層（牆上切區），
    考題要按的切區、算一次那幾格都在那一段。"""
    page.locator(f'.app-steps a[href="{"/" if step == "01" else "/?step=" + step}"]').click()
    expect(page.locator("body")).to_have_attribute("data-step", step)
    if step != "03":
        return
    close = page.locator("#zone-page-close")
    expect(close).to_be_visible()
    if not zones:
        close.click()
        expect(page.locator("#wall-section")).to_be_visible()
