"""材料設計器新增時回覆遺失：下一次存檔先讀清單找回那一筆（recoverCreate），改名照它的版本核對。

從 test_gui_material_designer_browser.py 拆出來（那一支到了寫法警衛的行數上限）。"""
from pathlib import Path

import pytest

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._construction_gui_server import real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _add, _save, _saving_done, _stored


def test_1257_b_first_write_landing_after_the_missing_check_is_reused(tmp_path: Path, browser: Browser) -> None:
    """#1257-b：第一次新增請求斷線，改名再按儲存時核對清單還沒有那一筆（照講、要人再按一次）；之後首筆才落地，
    人再按儲存撞到同一個代號。落地的那一筆正是這一頁送過的那一份，就改這一筆，不另取代號、不留兩筆。"""
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials/designer") as watched:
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
