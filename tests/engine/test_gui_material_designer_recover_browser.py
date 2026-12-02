"""材料設計器新增時回覆遺失：下一次存檔先讀清單找回那一筆（recoverCreate），改名照它的版本核對。

從 test_gui_material_designer_browser.py 拆出來（那一支到了寫法警衛的行數上限）。"""
from pathlib import Path

import pytest

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._construction_gui_server import real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _add, _save, _saving_done, _stored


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
