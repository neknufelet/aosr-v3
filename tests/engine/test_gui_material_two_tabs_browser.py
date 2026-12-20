"""Astra 補審 #1286 第 1 條（12-01）：兩個設計器分頁改同一筆材料。A 存了、回覆丟了；B 之後打開、改厚度存好；
A 再按儲存，修前把自己的舊草稿整筆送回去、蓋掉 B 的厚度。現在改回同一筆要帶開頁時的版本，檔裡已經不是那個樣子就擋下，
A 的草稿留著、照講；檔裡那一筆就是 A 剛送的（只是回覆丟了）就算存好。材料是考卷自編的（_construction_cases）。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import shared_real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _fields, _tuning_sample

ID = "two_tab_lining"


def _air(folder: Path) -> float:
    stored = cast(dict[str, list[dict[str, object]]], json.loads((folder / "materials.json").read_text(encoding="utf-8")))
    layers = cast(list[dict[str, float]], stored["materials"][0]["layers"])
    return layers[1]["thickness_m"]


def _set_air(page: Page, millimetres: str) -> None:
    _fields(page, 1)
    page.locator('input[name="thickness_m"]').fill(millimetres)


def _press_save(page: Page) -> None:
    page.get_by_role("button", name="儲存", exact=True).click()


def test_a_stale_tab_does_not_overwrite_the_newer_save(tmp_path: Path, browser: Browser) -> None:
    entry = construction(id=ID, label="兩分頁試板")
    with shared_real_server(tmp_path) as base:
        with _open(browser, f"{base}/materials") as first:
            a = first.page
            assert a.request.put(f"{base}/api/materials/{ID}", data=entry, headers={"If-None-Match": "*"}).ok
            a.goto(f"{base}/materials/designer?id={ID}")
            _set_air(a, "70")

            def lost(route: Route) -> None:
                route.fetch()  # 伺服器收到、寫進去了
                route.abort()  # 回覆丟在路上

            a.route(f"**/api/materials/{ID}", lost, times=1)
            _press_save(a)
            expect(a.locator("#save-message")).to_have_class("notice")
            assert _air(tmp_path) == 0.07
            with _open(browser, f"{base}/materials/designer?id={ID}") as second:
                b = second.page
                _set_air(b, "80")
                _press_save(b)
                expect(b.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
            assert _air(tmp_path) == 0.08
            _press_save(a)
            expect(a.locator("#save-message")).to_contain_text("在別的分頁改過或刪掉了")
            assert _air(tmp_path) == 0.08, "舊分頁的草稿蓋掉了新存的厚度"


def test_a_lost_reply_alone_still_counts_as_saved(tmp_path: Path, browser: Browser) -> None:
    """同一條的另一半：沒有別的分頁，只是回覆丟了；再按一次儲存，檔裡那一筆就是這一份，算存好、不報錯。"""
    entry = construction(id=ID, label="兩分頁試板")
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/{ID}", data=entry, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials/designer?id={ID}")
        _set_air(page, "70")

        def lost(route: Route) -> None:
            route.fetch()
            route.abort()

        page.route(f"**/api/materials/{ID}", lost, times=1)
        _press_save(page)
        expect(page.locator("#save-message")).to_have_class("notice")
        _press_save(page)
        expect(page.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
        assert _air(tmp_path) == 0.07


@pytest.mark.parametrize("elsewhere", ["saved", "deleted"])
def test_an_untouched_stale_tab_neither_reverts_nor_recreates(tmp_path: Path, browser: Browser, elsewhere: str) -> None:
    """Astra 補審 #1257-5、#1253-6（同一個洞）：A、B 同開一筆；B 把流阻存成 20000（或刪掉），A 什麼都沒改按儲存，
    修前整筆送回去：流阻退回原值、刪掉的被建回來。現在一樣擋下，檔裡留 B 的樣子。"""
    library = tmp_path / "materials.json"
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/woven_sample", data=_tuning_sample(False),
                                headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials/designer?id=woven_sample")
        expect(page.locator("#name")).to_have_value("試織棉樣")
        if elsewhere == "saved":
            newer = _tuning_sample(False)
            cast(dict[str, object], newer["porous"])["flow_resistivity_pa_s_m2"] = 20000
            assert page.request.put(f"{base}/api/materials/woven_sample", data=newer).ok
        else:
            assert page.request.post(f"{base}/api/materials/woven_sample/delete", data={}).ok
        after = library.read_bytes()
        _press_save(page)
        expect(page.locator("#save-message")).to_contain_text("在別的分頁改過或刪掉了")
        assert library.read_bytes() == after
