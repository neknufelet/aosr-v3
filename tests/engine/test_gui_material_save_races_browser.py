"""材料頁存檔途中的幾種競賽（Astra 補審 #1472 r1-4、r1-6、r2-N1，#1473 r1-5、r2-N2，12-02）。材料都是考卷自己編的。

- 存檔回覆回來前又在編輯器裡改：修前回覆一到就拿存好的那一份重開，剛打的字不見（#1472 r1-6）。
- 存檔途中從清單重開同一筆再改、清單重讀失敗：修前拿剛存的那一份蓋掉重開後打的整份草稿（#1473 r1-5）。
- 回覆 200 但內文斷掉：修前版本記成 null，下一次存不帶版本，把別的分頁後來存的整筆蓋掉（#1472 r2-N1＝#1473 r2-N2）。
- 清單上按刪除只送代號：別的分頁刪了又用同一個代號建了另一筆，修前刪到那一筆新的（#1472 r1-4）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_material_editor_browser import _hard_wall, _hold_once, _materials, _row, _saved, _user_row, _wait_held


def test_typing_while_a_save_is_out_keeps_the_new_words(tmp_path: Path, browser: Browser) -> None:
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#material-label").fill("最硬的牆")
        route.continue_()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#editor-message")).to_contain_text("儲存途中改的還沒存")
        expect(page.locator("#material-label")).to_have_value("最硬的牆")
        _saved(page)
        expect(_user_row(page, "hard_wall")).to_contain_text("最硬的牆")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "最硬的牆"


def test_a_draft_reopened_and_edited_during_a_save_is_not_replaced(tmp_path: Path, browser: Browser) -> None:
    held: list[Route] = []
    failing = [True]

    def list_fails(route: Route) -> None:
        if route.request.method == "GET" and failing:
            failing.clear()
            route.fulfill(status=500, json={"error": "考卷：清單讀不到"})
        else:
            route.fallback()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        _row(page, "fixed", "hard_wall", "open")
        expect(page.locator("#material-label")).to_have_value("硬牆")
        page.locator("#material-label").fill("重開後改的")
        page.route("**/api/materials", list_fails)
        route.continue_()
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        expect(page.locator("#editor-message")).to_contain_text("重新打開這一筆")
        expect(page.locator("#material-label")).to_have_value("重開後改的")
        # 草稿是存檔前的舊內容再改：再存要被擋，不拿舊內容蓋掉剛存的。
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("在別的分頁改過或刪掉了")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


def test_a_cut_off_save_reply_still_guards_the_next_save(tmp_path: Path, browser: Browser) -> None:
    def cut_off(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        assert route.fetch().ok                                          # 伺服器收下、寫進去了
        route.fulfill(status=200, content_type="application/json", body='{"material_id": "hard')  # 內文斷在半路

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials/hard_wall", cut_off, times=1)
        page.locator("#save").click()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        other = dict(_materials(tmp_path)["hard_wall"], label="別頁改的")
        assert page.request.put(f"{base}/api/materials/hard_wall", data=other).ok   # 另一個分頁接著改存
        page.locator("#impedance").fill("90000")
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("在別的分頁改過或刪掉了")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "別頁改的", "回覆斷掉之後的存檔不帶版本，把別頁存的蓋掉了"


def test_deleting_from_a_stale_list_does_not_delete_a_newer_material_with_the_same_id(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _saved(page)
        page.locator("#close").click()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        newer = dict(_materials(tmp_path)["hard_wall"], label="另一分頁新建的")
        # 另一個分頁：刪掉、再用同一個代號建一筆（這一頁的清單沒重讀）。
        assert page.request.post(f"{base}/api/materials/hard_wall/delete", data={}).ok
        assert page.request.put(f"{base}/api/materials/hard_wall", data=newer, headers={"If-None-Match": "*"}).ok
        page.on("dialog", lambda dialog: dialog.accept())
        _row(page, "fixed", "hard_wall", "delete")
        expect(_user_row(page, "hard_wall")).to_contain_text("另一分頁新建的")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "另一分頁新建的", "舊清單按刪除，刪到別分頁新建的那一筆"
