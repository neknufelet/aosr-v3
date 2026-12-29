"""瀏覽器考卷共用：把伺服器回的牆名扣在路上、之後再放行（#2216 B1，不碰舊替身）。

本體原樣來自 ``test_gui_wall_words.py``：那一支跑在考卷專用的舊程式樹、會跟舊替身一起退，
現行考卷改從這裡拿；它自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

from playwright.sync_api import Page, Route

from tests.engine._input_page_steps import put_room_directly
from tests.engine.test_gui_input_clear_undo_browser import _release


def _late_rename(page: Page) -> list[Route]:
    """清空寬 Ly，把伺服器回的牆名扣在路上（房間不完整推不出前牆，回的是座標名）；回傳扣住的那一份。
    #1264 第四刀起畫面上填空不改房間，直接清藏著的那一格。"""
    held: list[Route] = []
    page.route("**/api/input-preview", lambda route: held.append(route))
    with page.expect_request("**/api/input-preview"):
        put_room_directly(page, "Ly", "")
    return held


def _arrive(page: Page, held: list[Route]) -> None:
    """放行扣住的那一份，等頁面收下（牆名表換成座標名）。"""
    with page.expect_response("**/api/input-preview"):
        held[0].continue_()
    _release(held[1:])  # 後面又扣到的幾份也放掉，再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
    page.unroute("**/api/input-preview")
    page.wait_for_function("() => wallNames.x0 === 'x 起點牆'")
