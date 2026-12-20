"""材料設計器新增時回覆遺失：下一次存檔先讀清單找回那一筆（recoverCreate），改名照它的版本核對。

從 test_gui_material_designer_browser.py 拆出來（那一支到了寫法警衛的行數上限）。"""
from collections.abc import Callable
from pathlib import Path

import pytest

from playwright.sync_api import Browser, Page, Request, Route, expect

from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import shared_real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _add, _fields, _save, _saving_done, _stored, _tuning_sample


def test_1257_b_first_write_landing_after_the_missing_check_is_reused(tmp_path: Path, browser: Browser) -> None:
    """#1257-b：第一次新增請求斷線，改名再按儲存時核對清單還沒有那一筆（照講、要人再按一次）；之後首筆才落地，
    人再按儲存撞到同一個代號。落地的那一筆正是這一頁送過的那一份，就改這一筆，不另取代號、不留兩筆。"""
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")
        page.route("**/api/materials/*", lambda route: route.abort(), times=1)
        with page.expect_request(lambda request: request.method == "PUT") as sent:
            page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        page.locator("#name").fill("遲來的首筆改名")
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_contain_text("材料庫裡也沒有這一筆")
        assert _stored(page, base) == {}

        # 首筆這時才落地：前端已經核過一次、沒找到。
        first = sent.value.post_data_json
        assert isinstance(first, dict)
        assert page.request.put(sent.value.url, data=first, headers={"If-None-Match": "*"}).ok
        first_id = first["id"]
        original = _stored(page, base)[first_id]
        _save(page, "最佳化材料")
        assert _stored(page, base) == {first_id: original | {"label": "遲來的首筆改名"}}
        assert watched.page_errors == []


def test_1257_c_recovered_entry_is_the_new_baseline_for_an_emptied_stack(tmp_path: Path, browser: Browser) -> None:
    """#1257-c：空白設計器加一層可調棉、第一次存好但回覆沒收到，再拿掉唯一那一層按儲存。找回首筆時比對基準要換成找回的那一份，
    零層的草稿不准被當成「沒改」把首筆原樣再送一次、顯示存好；要照講空疊層，什麼都不寫。"""
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")
        page.get_by_role("switch").click()
        page.get_by_label("買得到的厚度").fill(page.locator('[name="thickness_m"]').input_value())

        def lose_reply(route: Route) -> None:
            assert route.fetch().ok
            route.abort()

        page.route("**/api/materials/*", lose_reply, times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        before = _stored(page, base)
        saved, = before.values()
        assert saved["kind"] == "optimizable"

        page.get_by_role("button", name="拿掉").click()
        expect(page.locator("#stack article")).to_have_count(0)
        writes: list[str] = []
        page.on("request", lambda request: writes.append(request.url) if request.method == "PUT" else None)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_text("至少要加一層材料")
        assert writes == [] and _stored(page, base) == before
        assert watched.page_errors == []


def test_lost_create_response_updates_same_entry_after_rename(tmp_path: Path, browser: Browser) -> None:
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")
        def lose_reply(route: Route) -> None:
            assert route.fetch().ok
            route.abort()
        page.route("**/api/materials/*", lose_reply, times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).not_to_be_empty()
        first, = _stored(page, base)
        page.locator("#name").fill("斷線後改名")
        with page.expect_request(lambda r: r.method == "GET" and r.url.endswith("/api/materials")):
            _save(page, "最佳化材料")
        entries = _stored(page, base)
        assert list(entries) == [first] and entries[first]["label"] == "斷線後改名"


@pytest.mark.parametrize("elsewhere", ["saved", "deleted"])
def test_a_recovered_create_renamed_after_another_tab_changed_it_is_refused(tmp_path: Path, browser: Browser,
                                                                            elsewhere: str) -> None:
    """Astra 審第三批第 1 條（12-01）：新增寫進去了、回覆丟了；另一分頁接著把那一筆改存（或刪掉），這一頁改名再存。
    修前找回那一筆時沒記它的版本，改名重送不帶版本，把另一分頁的改動蓋回去（刪掉的建回來）。現在擋下、照講。"""
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")

        def lose_reply(route: Route) -> None:
            assert route.fetch().ok
            route.abort()

        page.route("**/api/materials/*", lose_reply, times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).not_to_be_empty()
        first, = _stored(page, base)
        newer = dict(_stored(page, base)[first], label="另一分頁改的")

        def change_after_the_check(route: Route) -> None:
            """這一頁核對上次存檔的那一次清單：讀到那一筆之後、改名送出之前，另一分頁才改存（或刪掉）。"""
            listed = route.fetch()
            if elsewhere == "saved":
                assert page.request.put(f"{base}/api/materials/{first}", data=newer).ok
            else:
                assert page.request.post(f"{base}/api/materials/{first}/delete", data={}).ok
            route.fulfill(response=listed)

        page.route("**/api/materials", change_after_the_check, times=1)
        page.locator("#name").fill("斷線後改名")
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_contain_text("在別的分頁改過或刪掉了")
        entries = _stored(page, base)
        if elsewhere == "saved":
            assert entries[first]["label"] == "另一分頁改的"
        else:
            assert first not in entries, "刪掉的那一筆被建回來了"


def test_a_lost_create_deleted_elsewhere_is_not_silently_created_again(tmp_path: Path, browser: Browser) -> None:
    """Astra 補審 #1472 r1-5（12-02）：新增寫進去了、回覆丟了；另一分頁在這一頁再按儲存之前就把它刪了。修前核對找不到那一筆，
    照新增送出、把別分頁剛刪的建回來。現在分不出「沒寫進去」還是「被刪了」就照講、不送；人再按一次儲存才建。"""
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")

        def lose_reply(route: Route) -> None:
            assert route.fetch().ok
            route.abort()

        page.route("**/api/materials/*", lose_reply, times=1)
        page.locator("#save").click()
        expect(page.locator("#save-message")).not_to_be_empty()
        first, = _stored(page, base)
        assert page.request.post(f"{base}/api/materials/{first}/delete", data={}).ok
        page.locator("#name").fill("斷線後改名")
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_contain_text("可能沒存進去，也可能別的分頁刪掉了")
        assert _stored(page, base) == {}, "別分頁刪掉的那一筆被默默建回來了"
        _save(page, "最佳化材料")
        assert [entry["label"] for entry in _stored(page, base).values()] == ["斷線後改名"]


def test_l1_second_dropped_create_then_the_first_landing_late_keeps_one_entry(tmp_path: Path, browser: Browser) -> None:
    """#1468 材料線審查 L1（#1257-b 的第二次掉線）：第一次新增斷線（沒寫進去）；改名再存，核對找不到、照講；再改名按儲存，
    這次新增又斷線；之後第一次那一份才落地。再按儲存時找到的是第一次那一份（跟這一頁送過、記著的那一份同一筆），
    要拿它核對、改這一筆，不准另取代號再建一筆（修前找到的跟最後送出的那份對不上就把記著的清掉，撞號另建，留兩筆）。"""
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
        page = watched.page
        _add(page, "porous")
        page.route("**/api/materials/*", lambda route: route.abort(), times=1)
        with page.expect_request(lambda request: request.method == "PUT") as sent:
            page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        page.locator("#name").fill("第二次的名字")
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_contain_text("材料庫裡也沒有這一筆")

        page.locator("#name").fill("第三次的名字")
        page.route("**/api/materials/*", lambda route: route.abort(), times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        assert _stored(page, base) == {}

        # 第一次那一份這時才落地。
        first = sent.value.post_data_json
        assert isinstance(first, dict)
        assert page.request.put(sent.value.url, data=first, headers={"If-None-Match": "*"}).ok
        first_id = first["id"]
        original = _stored(page, base)[first_id]
        _save(page, "最佳化材料")
        assert _stored(page, base) == {first_id: original | {"label": "第三次的名字"}}
        assert watched.page_errors == []


def _lose_reply(route: Route) -> None:
    """真的送到後端寫檔，只讓這一頁收不到回覆。"""
    assert route.fetch().ok
    route.abort()


def _air_thickness(page: Page, millimetres: str) -> None:
    _fields(page, 1)
    page.locator("#stack article").nth(1).locator('[name="thickness_m"]').fill(millimetres)


def _first_update_lost(page: Page, base: str) -> None:
    """打開自編構造「藺面試板」，空氣層改 70 mm 按儲存：寫進去了（檔裡換成新版本），回覆丟了。"""
    assert page.request.put(f"{base}/api/materials/rush_board", data=construction(id="rush_board", label="藺面試板")).ok
    page.goto(f"{base}/materials/designer?id=rush_board")
    expect(page.locator("#name")).to_have_value("藺面試板")
    _air_thickness(page, "70")
    page.route(f"{base}/api/materials/rush_board", _lose_reply, times=1)
    page.locator("#save").click()
    _saving_done(page)
    expect(page.locator("#save-message")).to_have_class("notice")
    assert _stored(page, base)["rush_board"]["layers"][1]["thickness_m"] == 0.07


def test_b01_a_lost_update_then_a_name_clash_does_not_lock_the_entry(tmp_path: Path, browser: Browser) -> None:
    """g2 B01（第二輪未驗）：改既有材料先遇回覆遺失（其實寫進去了），再改厚度、名稱撞到另一筆按儲存：被擋在「別的分頁改過」，
    核對檔裡那一筆正是上一次送的、照新版本重送，又被名稱撞名擋下。修前這時沒記下檔裡的新版本，把名稱改回不撞的再存，
    永遠被當成「別的分頁改過」存不了。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/taken_board", data=construction(id="taken_board", label="已被用的名字")).ok
        _first_update_lost(page, base)
        _air_thickness(page, "80")
        page.locator("#name").fill("已被用的名字")
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_contain_text("已有材料使用名稱")
        page.locator("#name").fill("藺面試板乙")
        _save(page, "最佳化材料")
        saved = _stored(page, base)["rush_board"]
        assert (saved["label"], saved["layers"][1]["thickness_m"]) == ("藺面試板乙", 0.08)
        assert watched.page_errors == []


def test_b01_a_lost_update_whose_check_failed_is_still_recognised(tmp_path: Path, browser: Browser) -> None:
    """g2 B01 建議修法第二半：回覆遺失之後再存，被擋在「別的分頁改過」，要核對的那一次清單斷線。修前被擋那一下就把
    「上一次送了、沒收到回覆」那一份忘掉，下一次存檔核對不到它，永遠當成別的分頁改過；核對還沒做完就不准忘。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _first_update_lost(page, base)
        _air_thickness(page, "80")
        page.route(f"{base}/api/materials", lambda route: route.abort(), times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        _save(page, "最佳化材料")
        assert _stored(page, base)["rush_board"]["layers"][1]["thickness_m"] == 0.08
        assert watched.page_errors == []


@pytest.mark.parametrize("second", ["dropped", "server_error"])
def test_b01_a_lost_update_then_a_second_failed_save_is_still_recognised(tmp_path: Path, browser: Browser, second: str) -> None:
    """g2 B01 補完：第一次改存寫進去了、回覆丟了；還沒恢復時再改厚度再存，第二次也失敗（斷線沒送到，或伺服器回錯誤、沒寫進去）。
    修前第二次送出時就把「第一次送了、沒收到回覆」那一份換成第二次的，第一次那一份被忘掉；恢復後再存帶著舊版本被擋在
    「別的分頁改過」，檔裡是第一次那一份、跟這一次和第二次都不一樣，核對不到，之後每次存都被擋。兩份沒確認的都要留著逐一核對。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _first_update_lost(page, base)
        _air_thickness(page, "80")
        page.route(f"{base}/api/materials/rush_board", _drop if second == "dropped" else _server_error, times=1)
        page.locator("#save").click()
        _saving_done(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        assert _stored(page, base)["rush_board"]["layers"][1]["thickness_m"] == 0.07
        _save(page, "最佳化材料")
        assert _stored(page, base)["rush_board"]["layers"][1]["thickness_m"] == 0.08
        assert watched.page_errors == []


def _drop(route: Route) -> None:
    """斷線：請求沒送到後端。"""
    route.abort()


def _server_error(route: Route) -> None:
    """伺服器回錯誤：請求沒寫進去，回 500 與一句自編的錯誤。"""
    route.fulfill(status=500, json={"error": "考卷自編的寫入失敗"})


def _kind_change_lost(page: Page, base: str, landed: bool, reply: Callable[[Route], None] | None = None) -> Request:
    """打開可調棉「試織棉樣」、關掉給程式調（換種類，只能另存複本），按儲存、確認；這一次回覆丟了。
    ``landed``：請求有沒有真的寫進去。``reply``：換掉怎麼回（例如伺服器回錯誤）。回送出的那一個請求。"""
    assert page.request.put(f"{base}/api/materials/woven_sample", data=_tuning_sample(False)).ok
    page.goto(f"{base}/materials/designer?id=woven_sample")
    expect(page.locator("#name")).to_have_value("試織棉樣")
    page.on("dialog", lambda dialog: dialog.accept())
    page.get_by_role("switch").click()
    page.route("**/api/materials/*", reply or (_lose_reply if landed else _drop), times=1)
    with page.expect_request(lambda request: request.method == "PUT") as sent:
        page.locator("#save").click()
    _saving_done(page)
    expect(page.locator("#save-message")).to_have_class("notice")
    assert ("woven_sample_copy" in _stored(page, base)) is landed
    return sent.value


def test_b02_a_lost_kind_change_copy_deleted_elsewhere_is_not_created_again(tmp_path: Path, browser: Browser) -> None:
    """g2 B02（第二輪未驗）：換種類另存的複本寫進去了、回覆丟了；另一分頁接著把複本刪掉，這一頁再按儲存。
    修前只有全新的一筆才擋「可能被別的分頁刪了」，換種類的複本照樣再建一次、把刪掉的建回來；要照講、不建。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _kind_change_lost(page, base, landed=True)
        assert page.request.post(f"{base}/api/materials/woven_sample_copy/delete", data={}).ok
        page.locator("#save").click()
        _saving_done(page)
        assert set(_stored(page, base)) == {"woven_sample"}, "別的分頁刪掉的複本被建回來了"
        expect(page.locator("#save-message")).to_contain_text("可能沒存進去，也可能別的分頁刪掉了")
        assert watched.page_errors == []


def test_b02_a_kind_change_copy_landing_late_is_updated_not_duplicated(tmp_path: Path, browser: Browser) -> None:
    """g2 B02 的另一半：換種類另存的複本第一次斷線（還沒寫進去），改名再按儲存；這一頁核對清單之後、送出之前，第一次那一份
    才落地。修前沒記著第一次那一份，撞到同一個代號就另取代號再建一筆，留兩份複本；要拿它核對、改那一筆，只留一份。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        sent = _kind_change_lost(page, base, landed=False)
        first = sent.post_data_json
        assert isinstance(first, dict) and sent.url.endswith("/api/materials/woven_sample_copy")
        page.locator("#name").fill("試織修改")

        def land_after_the_check(route: Route) -> None:
            """這一頁核對上次存檔的那一次清單：讀到清單之後、這一頁再送出之前，第一次那一份才落地。"""
            listed = route.fetch()
            assert page.request.put(sent.url, data=first, headers={"If-None-Match": "*"}).ok
            route.fulfill(response=listed)

        page.route(f"{base}/api/materials", land_after_the_check, times=1)
        page.locator("#save").click()
        _saving_done(page)
        assert [key for key in _stored(page, base) if key != "woven_sample"] == ["woven_sample_copy"], "晚到的複本之外又多建了一份"
        _save(page, "最佳化材料")
        stored = _stored(page, base)
        assert set(stored) == {"woven_sample", "woven_sample_copy"}
        assert stored["woven_sample_copy"]["label"] == "試織修改（複本）"
        assert watched.page_errors == []


@pytest.mark.parametrize("server_error", [False, True], ids=["reply_lost", "server_error"])
def test_b02_the_kind_change_copy_message_names_the_copy_and_what_came_back(tmp_path: Path, browser: Browser,
                                                                           server_error: bool) -> None:
    """g2 B02 的訊息：換種類另存複本沒存成（斷線沒送到，或伺服器回錯誤），材料庫裡沒有那份複本，再按儲存先照講、不建。
    修前那一句說「材料庫裡也沒有這一筆」，可是打開的那一筆明明在，沒有的是複本；伺服器回了錯誤也照樣說「沒收到回覆」。
    要講是另存的複本，收到錯誤就講伺服器回了錯誤。"""
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _kind_change_lost(page, base, landed=False, reply=_server_error if server_error else None)
        page.locator("#save").click()
        _saving_done(page)
        assert set(_stored(page, base)) == {"woven_sample"}
        message = page.locator("#save-message")
        expect(message).to_contain_text("另存的複本")
        expect(message).not_to_contain_text("材料庫裡也沒有這一筆")
        if server_error:
            expect(message).to_contain_text("伺服器回了錯誤")
            expect(message).not_to_contain_text("沒收到回覆")
        else:
            expect(message).to_contain_text("沒收到回覆")
        assert watched.page_errors == []
