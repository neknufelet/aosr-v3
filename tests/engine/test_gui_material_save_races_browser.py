"""材料頁存檔途中的幾種競賽（Astra 補審 #1472 r1-4、r1-6、r2-N1，#1473 r1-5、r2-N2，12-02）。材料都是考卷自己編的。

- 存檔回覆回來前又在編輯器裡改：修前回覆一到就拿存好的那一份重開，剛打的字不見（#1472 r1-6）。
- 存檔途中從清單重開同一筆再改、清單重讀失敗：修前拿剛存的那一份蓋掉重開後打的整份草稿（#1473 r1-5）。
- 回覆 200 但內文斷掉：修前版本記成 null，下一次存不帶版本，把別的分頁後來存的整筆蓋掉（#1472 r2-N1＝#1473 r2-N2）。
- 清單上按刪除只送代號：別的分頁刪了又用同一個代號建了另一筆，修前刪到那一筆新的（#1472 r1-4）。

#1468 第二步重判（主線審查第二步「材料庫與設計器」第 2 組，Astra）：
- A11：回覆 200 但內文斷掉、存檔途中又打字，別的分頁接著存；修前從重讀的清單撿到別頁的新版本，下一次存合法蓋掉它。
- A22：存好了，重讀清單收到殘缺的 200；修前畫面卡在「儲存中…」、版本留舊的。
- A23：別的分頁改過，這裡存被擋（409）；修前不重讀清單，照提示重開拿到的還是舊內容舊版本。
- A14：新材料第一次存檔斷線（其實寫進去了），別的分頁刪掉；修前再按儲存把它建回來。
- A32：新材料存檔途中代號格還能改；修前回覆一到把新打的代號改回送出的那一個並鎖住。
- A33：刪除斷線（其實刪了）或已經被別的分頁刪掉（404）；修前不重讀清單，舊列留著。
- A34：存檔途中換到「元件」頁、打了搜尋字；修前晚到的回覆把人拉回舊頁籤、清空搜尋。

#1468 第二步包甲 Fable 審查那一輪：M1（帶多孔層的 A11、A14）、L1（新增收到 5xx）、L3～L5（新增斷線後核對清單那段時間）、
L6（刪的正是編輯器開著的那一筆）、L7（錯誤回覆內文是 null）；
協調方補：L7 同類（刪除、存檔回覆內文是 null）、L6 新草稿代號撞到被刪的那一筆不關。"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser, Dialog, Page, Route, expect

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


@pytest.mark.parametrize("other_tab", [True, False], ids=["other-tab-saved", "alone"])
def test_a11_a_cut_off_reply_does_not_adopt_another_tabs_version(tmp_path: Path, browser: Browser, other_tab: bool) -> None:
    """g2 A11：存檔途中又打字、回覆 200 但內文斷掉（沒有版本），回覆回來之前別的分頁把同一筆存成別的；下一次存不准帶著別頁的
    新版本過關把它蓋掉。alone（沒有別的分頁）是對照組：清單那一筆就是剛送出的那一份，下一次照樣存得進去（修前也綠）。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#material-label").fill("存檔途中又改的")
        assert route.fetch().ok                                          # 伺服器收下、寫進去了
        if other_tab:
            other = dict(_materials(tmp_path)["hard_wall"], label="別頁改的")
            assert page.request.put(f"{base}/api/materials/hard_wall", data=other).ok
        route.fulfill(status=200, content_type="application/json", body='{"material_id": "hard')  # 內文斷在半路
        expect(page.locator("#editor-message")).to_contain_text("儲存途中改的還沒存")
        page.locator("#save").click()
        if other_tab:
            expect(page.locator("#editor-message")).to_contain_text("在別的分頁改過或刪掉了")
        else:
            expect(page.locator("#editor-message")).to_have_class("ok")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == ("別頁改的" if other_tab else "存檔途中又改的")


def test_a22_a_truncated_list_after_a_good_save_says_saved(tmp_path: Path, browser: Browser) -> None:
    """g2 A22：存好了，重讀清單收到 200 但內文斷掉；修前拿斷掉的內文換掉清單、畫清單丟例外，畫面卡在「儲存中…」、版本留舊的，
    再按儲存被擋。修後講已儲存、清單那一行講讀不到，下一次照剛存的版本存得進去。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                   body='{"materials": [{"entry"'), times=1)
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_have_text("已儲存「很硬的牆」")
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        page.locator("#material-label").fill("再改一次的牆")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "再改一次的牆"


def test_a23_after_a_refused_save_reopening_gets_the_current_entry(tmp_path: Path, browser: Browser) -> None:
    """g2 A23：別的分頁先存了，這裡按儲存被擋（409）；照提示從清單重新打開，要拿到別頁存的內容與現在的版本，改了存得進去
    （修前不重讀清單，重開的還是舊內容、舊版本，再存又被擋）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        other = dict(_materials(tmp_path)["hard_wall"], label="別頁改的")
        assert page.request.put(f"{base}/api/materials/hard_wall", data=other).ok
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("在別的分頁改過或刪掉了")
        page.on("dialog", lambda dialog: dialog.accept())   # 「改到一半還沒存，要丟掉嗎？」
        _row(page, "fixed", "hard_wall", "open")
        expect(page.locator("#material-label")).to_have_value("別頁改的")
        page.locator("#material-label").fill("重開後改的")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "重開後改的"


def _new_hard_wall(page: Page, material_id: str = "hard_wall") -> None:
    """新增一筆固定阻抗材料，填好還沒存。"""
    page.locator("#new-fixed").click()
    page.locator("#material-id").fill(material_id)
    page.locator("#material-label").fill("硬牆")
    page.locator("#provenance").select_option("literature")
    page.locator("#source").fill("混凝土牆，文獻值")
    page.locator("#fixed-kind").select_option("constant_impedance")
    page.locator("#impedance").fill("41000")


@pytest.mark.parametrize("deleted", [True, False], ids=["deleted-elsewhere", "kept"])
def test_a14_a_dropped_first_save_is_checked_before_creating_again(tmp_path: Path, browser: Browser, deleted: bool) -> None:
    """g2 A14：新材料第一次存檔斷線，其實已經寫進去了。deleted-elsewhere：別的分頁接著刪掉它，這裡再按儲存不准默默建回來，
    要講清楚，人再按一次才建。kept：沒人刪，改了名再按儲存要改那一筆（修前照「只准新增」送，撞代號被擋）。"""

    def dropped(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        assert route.fetch().ok                                          # 伺服器收下、寫進去了
        route.abort()                                                    # 回覆沒回來

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page)
        page.route("**/api/materials/hard_wall", dropped, times=1)
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_have_text("連線中斷，還不能確認有沒有存好。")
        assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"
        if deleted:
            assert page.request.post(f"{base}/api/materials/hard_wall/delete", data={}).ok   # 另一個分頁刪掉
            page.locator("#save").click()
            expect(page.locator("#editor-message")).to_contain_text("別的分頁刪掉了")
            assert "hard_wall" not in _materials(tmp_path), "斷線後再按儲存，把別的分頁刪掉的材料建回來了"
            _saved(page)                                                 # 講清楚之後再按一次，才建
            assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"
        else:
            page.locator("#material-label").fill("改過名的硬牆")
            _saved(page)
            assert _materials(tmp_path)["hard_wall"]["label"] == "改過名的硬牆"
        assert watched.page_errors == []


def test_a32_the_id_of_a_new_entry_cannot_change_while_its_save_is_out(tmp_path: Path, browser: Browser) -> None:
    """g2 A32：新材料按了儲存、回覆還沒回來；修前代號格還能改，回覆一到又被改回送出的那一個並鎖住，人剛打的代號不見。
    送出那一刻代號就定了，存檔途中代號格要鎖著；存好後代號格是送出的那一個。"""
    held: list[Route] = []

    def handle(route: Route) -> None:
        if route.request.method == "PUT" and not held:
            held.append(route)
        else:
            route.continue_()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page, "first_id")
        page.route("**/api/materials/first_id", handle)
        page.locator("#save").click()
        route = _wait_held(page, held)
        expect(page.locator("#material-id")).to_be_disabled()
        route.continue_()
        expect(page.locator("#editor-message")).to_have_class("ok")
        expect(page.locator("#material-id")).to_have_value("first_id")
        assert watched.page_errors == []
    assert set(_materials(tmp_path)) == {"first_id"}


@pytest.mark.parametrize("how", ["dropped", "gone"])
def test_a33_a_delete_with_an_unknown_outcome_reloads_the_list(tmp_path: Path, browser: Browser, how: str) -> None:
    """g2 A33：dropped：按刪除，伺服器刪了、回覆斷線；gone：別的分頁已經刪掉，這一頁清單沒重讀，按刪除收到 404。
    兩種都要重讀清單，那一列不准留著（修前斷線直接丟例外、什麼都不講；404 只跳一句，清單照舊）。"""

    def dropped(route: Route) -> None:
        assert route.fetch().ok                                          # 伺服器刪了
        route.abort()                                                    # 回覆沒回來

    def answer(dialog: Dialog) -> None:
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _saved(page)
        page.locator("#close").click()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        if how == "dropped":
            page.route("**/api/materials/hard_wall/delete", dropped, times=1)
        else:
            assert page.request.post(f"{base}/api/materials/hard_wall/delete", data={}).ok   # 另一個分頁刪掉
        page.on("dialog", answer)
        _row(page, "fixed", "hard_wall", "delete")
        expect(page.locator('.catalog-list [data-id="hard_wall"]')).to_have_count(0)
        if how == "dropped":
            expect(page.locator("#list-state")).to_contain_text("已經不在")
        assert watched.page_errors == []
    assert "hard_wall" not in _materials(tmp_path)


def test_a34_a_late_save_reply_does_not_pull_the_list_back(tmp_path: Path, browser: Browser) -> None:
    """g2 A34：按儲存後回覆還沒回來，人換到「元件」頁、打了搜尋字；回覆回來不准把人拉回存的那一筆所在的頁籤、清空搜尋字。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#tab-elements").click()
        page.locator("#catalog-search").fill("玻璃")
        route.continue_()
        expect(page.locator("#editor-message")).to_contain_text("已儲存「很硬的牆」")
        expect(page.locator("#tab-elements")).to_have_attribute("aria-selected", "true")
        expect(page.locator("#catalog-search")).to_have_value("玻璃")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


# ---- #1468 第二步包甲，Fable 審查那一輪（M1、L1、L3～L7） ----

def _land_then_drop(route: Route) -> None:
    """存檔請求送到了、伺服器寫進去了，回覆卻沒回來（斷線）；別的請求照放。"""
    if route.request.method != "PUT":
        route.fallback()
        return
    assert route.fetch().ok                                              # 伺服器收下、寫進去了
    route.abort()                                                        # 回覆沒回來


def _drop_first_save(page: Page, material_id: str = "hard_wall") -> None:
    """按儲存，那一次其實存進去了、回覆斷線；畫面照講還不能確認。"""
    page.route(f"**/api/materials/{material_id}", _land_then_drop, times=1)
    page.locator("#save").click()
    expect(page.locator("#editor-message")).to_have_text("連線中斷，還不能確認有沒有存好。")


def _hold_put(page: Page, held: list[Route], material_id: str) -> None:
    """扣住下一個存到這一筆的請求（PUT），只扣一個；其餘照放。"""

    def handle(route: Route) -> None:
        if route.request.method == "PUT" and not held:
            held.append(route)
        else:
            route.continue_()

    page.route(f"**/api/materials/{material_id}", handle)


_POROUS = {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"}


def _new_wool(page: Page, kind: str) -> None:
    """新增一筆帶多孔層的材料（固定的多層構造、或可調的棉），填好還沒存。表單對多孔層送「流阻從哪裡來：未註明」，
    伺服器存檔時不留這一格。"""
    if kind == "assembly":
        page.locator("#new-fixed").click()
        page.locator("#fixed-kind").select_option("assembly")
        layer = page.locator("#assembly-layers > li").first
        layer.locator('[name="thickness_m"]').fill("0.05")
        layer.locator('[name="flow_resistivity_pa_s_m2"]').fill("12000")
    else:
        page.locator("#tab-optimizable").click()
        page.locator("#new-optimizable").click()
        page.locator('#porous-fields input[name="flow_resistivity_pa_s_m2"]').fill("12000")
    page.locator("#material-id").fill("wool_panel")
    page.locator("#material-label").fill("考卷棉板（自編）")
    page.locator("#provenance").select_option("model")
    page.locator("#source").fill("考卷自編")


@pytest.mark.parametrize("kind", ["assembly", "optimizable"])
def test_m1_a14_a_dropped_first_save_with_a_porous_layer_is_found_again(tmp_path: Path, browser: Browser, kind: str) -> None:
    """Fable 審 M1（A14 那一頭）：帶多孔層的新材料第一次存檔斷線、其實寫進去了；改了名再按儲存要改那一筆。
    修前拿送出的那一份跟清單那一筆逐格比，多孔層「流阻從哪裡來：未註明」伺服器不存，永遠對不上，照「只准新增」送、一直撞 409。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_wool(page, kind)
        _drop_first_save(page, "wool_panel")
        assert _materials(tmp_path)["wool_panel"]["label"] == "考卷棉板（自編）"
        page.locator("#material-label").fill("改過名的棉板（自編）")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["wool_panel"]["label"] == "改過名的棉板（自編）"


def test_m1_a11_a_cut_off_reply_on_a_porous_assembly_keeps_its_version(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 M1（A11 那一頭）：帶多孔層的多層構造存檔途中又打字、回覆 200 但內文斷掉（沒有版本），沒有別的分頁；
    清單那一筆就是剛送出的那一份，下一次要存得進去。修前多孔層那一格對不上，版本記成一定對不上的那個，下一次存被當成別頁改過。"""
    panel = {"kind": "fixed", "id": "wool_panel", "label": "考卷棉板（自編）", "provenance": "model", "source": "考卷自編",
             "material": {"kind": "assembly", "backing": "rigid", "layers": [_POROUS]}}
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/wool_panel", data=panel, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        _row(page, "fixed", "wool_panel", "open")
        page.locator("#material-label").fill("改名的棉板（自編）")
        _hold_put(page, held, "wool_panel")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#material-label").fill("存檔途中又改的棉板（自編）")
        assert route.fetch().ok                                          # 伺服器收下、寫進去了
        route.fulfill(status=200, content_type="application/json", body='{"material_id": "wool')  # 內文斷在半路
        expect(page.locator("#editor-message")).to_contain_text("儲存途中改的還沒存")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["wool_panel"]["label"] == "存檔途中又改的棉板（自編）"


def test_l1_a_first_save_answered_with_a_server_error_is_checked_before_creating_again(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L1：新材料第一次存檔，伺服器其實寫進去了、卻回 502；別的分頁接著刪掉它。再按儲存不准默默建回來，
    要先核對、講清楚（修前只有斷線才記下要核對，5xx 沒記，照「只准新增」送出把它建回來）。"""

    def failed(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        assert route.fetch().ok                                          # 伺服器收下、寫進去了
        route.fulfill(status=502, json={"error": "考卷：閘道回了錯誤"})

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page)
        page.route("**/api/materials/hard_wall", failed, times=1)
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("考卷：閘道回了錯誤")
        assert page.request.post(f"{base}/api/materials/hard_wall/delete", data={}).ok   # 另一個分頁刪掉
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("別的分頁刪掉了")
        assert "hard_wall" not in _materials(tmp_path), "5xx 之後再按儲存，把別的分頁刪掉的材料建回來了"
        assert watched.page_errors == []


def test_l3_opening_another_entry_while_the_dropped_save_is_checked_asks_first(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L3：新材料第一次存檔斷線，再按儲存、核對清單還沒回來時，人在清單上打開別筆：草稿還沒送出，要照樣先問；
    按取消就留在這一筆，核對完照樣存（修前這段時間不問、直接換掉，回來也不送、不講）。"""
    held: list[Route] = []
    asked: list[str] = []

    def keep(dialog: Dialog) -> None:
        asked.append(dialog.message)
        dialog.dismiss()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page)
        _drop_first_save(page)
        _hold_once(page, held, "list")                                   # 扣住核對用的那一次重讀清單
        page.on("dialog", keep)
        page.locator("#save").click()
        route = _wait_held(page, held)
        _row(page, "fixed", "glass_wool_48k_50mm", "open")
        expect(page.locator("#material-id")).to_have_value("hard_wall")
        assert any("改到一半還沒存" in message for message in asked), asked
        route.continue_()
        expect(page.locator("#editor-message")).to_have_class("ok")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"


def test_l4_an_unfinished_number_typed_while_the_dropped_save_is_checked_says_so(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L4：新材料第一次存檔斷線，再按儲存、核對清單還沒回來時，把阻抗改成打到一半的「1e」；核對完要講那一格還沒打完，
    不准卡在「儲存中…」（修前核對完重收表單沒包，丟例外）。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page)
        _drop_first_save(page)
        _hold_once(page, held, "list")                                   # 扣住核對用的那一次重讀清單
        page.locator("#save").click()
        route = _wait_held(page, held)
        box = page.locator("#impedance")
        box.fill("")
        box.press_sequentially("1e")
        assert box.evaluate("input => input.validity.badInput") is True
        route.continue_()
        expect(page.locator("#editor-message")).to_contain_text("數字還沒打完")
        expect(page.locator("#save")).to_be_enabled()
        assert watched.page_errors == []


def test_l5_a_changed_id_after_a_dropped_first_save_says_where_it_was_saved(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L5：新材料第一次存檔斷線（其實存成 hard_wall 了），代號格解鎖，人改成 other_wall 再存；這次存進的是 hard_wall
    那一筆，要白話講明（修前默默把代號改回去，只說「已儲存」）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _new_hard_wall(page)
        _drop_first_save(page)
        expect(page.locator("#material-id")).to_be_enabled()
        page.locator("#material-id").fill("other_wall")
        page.locator("#material-label").fill("改過名的硬牆")
        _saved(page)
        expect(page.locator("#editor-message")).to_contain_text("剛才那筆其實已經存成「hard_wall」，這次存到那一筆")
        expect(page.locator("#material-id")).to_have_value("hard_wall")
        assert watched.page_errors == []
    saved = _materials(tmp_path)
    assert set(saved) == {"hard_wall"}
    assert saved["hard_wall"]["label"] == "改過名的硬牆"


@pytest.mark.parametrize("how", ["dropped", "gone"])
def test_l6_deleting_the_entry_open_in_the_editor_closes_it(tmp_path: Path, browser: Browser, how: str) -> None:
    """Fable 審 L6：編輯器開著的正是要刪的那一筆。dropped：刪除斷線、重讀清單它已經不在；gone：別的分頁先刪了，這裡收到 404。
    兩種都要跟刪除成功一樣把編輯器關掉（修前留著，再按儲存會把它建回來或撞錯）。"""

    def dropped(route: Route) -> None:
        assert route.fetch().ok                                          # 伺服器刪了
        route.abort()                                                    # 回覆沒回來

    def answer(dialog: Dialog) -> None:
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _saved(page)
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        if how == "dropped":
            page.route("**/api/materials/hard_wall/delete", dropped, times=1)
        else:
            assert page.request.post(f"{base}/api/materials/hard_wall/delete", data={}).ok   # 另一個分頁刪掉
        page.on("dialog", answer)
        _row(page, "fixed", "hard_wall", "delete")
        expect(page.locator('.catalog-list [data-id="hard_wall"]')).to_have_count(0)
        expect(page.locator("#editor")).to_be_hidden()
        assert watched.page_errors == []
    assert "hard_wall" not in _materials(tmp_path)


def test_l7_a_list_error_whose_body_is_null_is_reported(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L7：存好之後重讀清單收到 500、內文是 JSON 的 null；修前讀 null 的 error 丟例外，畫面卡在「儲存中…」。
    要照「讀不到」講，存檔那一頭照講已儲存。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials", lambda route: route.fulfill(status=500, content_type="application/json", body="null"),
                   times=1)
        page.locator("#save").click()
        expect(page.locator("#list-state")).to_have_text("讀不到材料庫：500")
        expect(page.locator("#editor-message")).to_contain_text("已儲存「很硬的牆」")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


# ---- 協調方補的兩件：L7 同類（刪除、存檔回覆內文是 null）、L6 新草稿代號撞到被刪的那一筆 ----

def test_l7_a_delete_refusal_whose_body_is_null_says_it_was_not_deleted(tmp_path: Path, browser: Browser) -> None:
    """L7 同類（刪除那一頭）：按刪除收到 500、內文是 JSON 的 null；修前讀 null 的 error 丟例外，什麼都不講。
    要照狀態碼講刪不掉，那一列留著。"""
    said: list[str] = []

    def answer(dialog: Dialog) -> None:
        said.append(dialog.message)
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _saved(page)
        page.locator("#close").click()
        page.route("**/api/materials/hard_wall/delete",
                   lambda route: route.fulfill(status=500, content_type="application/json", body="null"), times=1)
        page.on("dialog", answer)
        _row(page, "fixed", "hard_wall", "delete")
        for _ in range(200):                                             # 等確認框之後那一個提示框，最多 10 秒
            if len(said) >= 2:
                break
            page.wait_for_timeout(50)
        assert said[1:] == ["刪不掉（狀態 500）"], said
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        assert watched.page_errors == []
    assert "hard_wall" in _materials(tmp_path)


@pytest.mark.parametrize("how", ["refused", "saved"])
def test_l7_a_save_reply_whose_body_is_null_does_not_hang(tmp_path: Path, browser: Browser, how: str) -> None:
    """L7 同類（存檔那一頭）：refused：按儲存收到 500、內文是 null；saved：伺服器寫進去了、回 200 但內文是 null。
    修前讀 null 的 conflict／version 丟例外，畫面卡在「儲存中…」。要照講沒存（帶狀態碼）或已儲存，存好的那一筆下一次照樣存得進去。"""

    def null_reply(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        if how == "saved":
            assert route.fetch().ok                                      # 伺服器收下、寫進去了
        route.fulfill(status=200 if how == "saved" else 500, content_type="application/json", body="null")

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials/hard_wall", null_reply, times=1)
        page.locator("#save").click()
        if how == "refused":
            expect(page.locator("#editor-message")).to_contain_text("沒有存")
            expect(page.locator("#editor-message")).to_contain_text("500")
            expect(page.locator("#editor-message")).to_have_class("notice")
        else:
            expect(page.locator("#editor-message")).to_contain_text("已儲存「很硬的牆」")
        page.locator("#material-label").fill("再改一次的牆")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "再改一次的牆"


@pytest.mark.parametrize("how", ["dropped", "gone"])
def test_l6_a_new_draft_whose_id_is_deleted_stays_open(tmp_path: Path, browser: Browser, how: str) -> None:
    """L6 條件：開著的是還沒存的新草稿，代號剛好跟清單上被刪的那一筆一樣（另一個分頁用同一個代號建了一筆，又刪了）。
    dropped：刪除斷線、重讀清單它已經不在；gone：先被別頁刪了、這裡收到 404。草稿不是那一筆，要照舊開著、各格不變、可再存
    （e8af572df 只比代號，把草稿關掉）。"""
    spare = {"kind": "fixed", "id": "spare_wall", "label": "備用牆（自編）", "provenance": "literature", "source": "考卷自編",
             "material": {"kind": "constant_impedance", "impedance_pa_s_m": 30000.0}}

    def dropped(route: Route) -> None:
        assert route.fetch().ok                                          # 伺服器刪了
        route.abort()                                                    # 回覆沒回來

    def answer(dialog: Dialog) -> None:
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/spare_wall", data=spare, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        # 等清單讀完再按新增：goto 只等到頁面載入，清單還在路上時按「填一張實測表」，取代號要讀的清單還沒有，編輯器開不起來。
        expect(page.locator('.catalog-list [data-id="spare_wall"]')).to_have_count(1)
        page.locator("#new-fixed").click()
        expect(page.locator("#material-id")).to_have_value("new_material")   # 新草稿自己取的代號
        page.locator("#material-label").fill("草稿牆")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("考卷自編")
        page.locator("#fixed-kind").select_option("constant_impedance")
        page.locator("#impedance").fill("52000")
        twin = dict(spare, id="new_material", label="別頁建的同代號")
        assert page.request.put(f"{base}/api/materials/new_material", data=twin, headers={"If-None-Match": "*"}).ok  # 另一個分頁
        page.on("dialog", answer)
        _row(page, "fixed", "spare_wall", "delete")                     # 刪別筆、清單重讀：同代號那一筆出現在清單上
        expect(_user_row(page, "new_material")).to_have_count(1)
        if how == "dropped":
            page.route("**/api/materials/new_material/delete", dropped, times=1)
        else:
            assert page.request.post(f"{base}/api/materials/new_material/delete", data={}).ok   # 另一個分頁刪掉
        _row(page, "fixed", "new_material", "delete")
        expect(page.locator('.catalog-list [data-id="new_material"]')).to_have_count(0)
        expect(page.locator("#editor")).to_be_visible()
        expect(page.locator("#material-id")).to_have_value("new_material")
        expect(page.locator("#material-label")).to_have_value("草稿牆")
        expect(page.locator("#impedance")).to_have_value("52000")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["new_material"]["label"] == "草稿牆"
