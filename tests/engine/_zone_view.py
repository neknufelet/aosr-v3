"""「這間房貼什麼」的主畫面是 3D（#1342，zone_3d.js），攤平的那張圖記在這台瀏覽器（localStorage）。
分區頁的舊考卷都是點攤平那張圖上的區，所以考卷開的頁先記成攤平（test_gui_browser._open 掛這一段）；
考 3D 的考卷自己按右欄「全部」那一格。自己開頁、開 context 的考卷也要掛（flat_context）。"""
from __future__ import annotations

from playwright.sync_api import Browser, BrowserContext

FLAT_ZONE_VIEW = "try { if (localStorage.getItem('aosr-zone-view') === null) localStorage.setItem('aosr-zone-view', 'flat'); } catch {}"


def flat_context(browser: Browser, width: int, height: int) -> BrowserContext:
    """自己開 context 的考卷用：開好就掛上 FLAT_ZONE_VIEW。"""
    context = browser.new_context(viewport={"width": width, "height": height})
    context.add_init_script(FLAT_ZONE_VIEW)
    return context
