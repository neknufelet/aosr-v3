"""最佳化材料頁考卷共用的幾步（#2110 起同一間已經有一次時，頁底是那一次的下一步，要另開才回到開始前；紀錄收在「最佳化過的紀錄」裡）。"""
from __future__ import annotations

from playwright.sync_api import Page, expect


def open_records(page: Page) -> None:
    """打開「最佳化過的紀錄」、列出全部房間：清單只在這裡看得到，預設只列這一間。"""
    if page.locator("#plan-runs").get_attribute("aria-pressed") == "false":
        page.locator("#plan-runs").click()
    if page.locator("#runs-all").get_attribute("aria-pressed") == "false":
        page.locator("#runs-all").click()


def pick_record(page: Page, job_id: str) -> None:
    """從「最佳化過的紀錄」點那一筆；別間的也找得到。"""
    open_records(page)
    page.locator(f'#job-list tr[data-job="{job_id}"] button').click()


def back_to_map(page: Page) -> None:
    """從紀錄回到圖那一邊。"""
    if page.locator("#plan-runs").get_attribute("aria-pressed") == "true":
        page.locator("#plan-runs").click()


def open_another(page: Page) -> None:
    """按右欄底下「另開一次最佳化材料…」再確認：回到開始前，還沒有開跑。"""
    back_to_map(page)
    page.locator("#again").click()
    page.locator("#again-yes").click()
    expect(page.locator("#start-block")).to_be_visible()


def open_options(page: Page) -> None:
    """展開「進階設定」：哪一間、起始材料、步數這些收在裡面。"""
    back_to_map(page)
    if page.locator("#run-options").get_attribute("open") is None:
        page.locator("#run-options > summary").click()


def open_zone(page: Page) -> None:
    """在圖上點一區：右欄才有那一區的卡（還沒點時右欄列的是這次要最佳化的那幾區）。"""
    page.locator(".zm-zone.search").first.click()
