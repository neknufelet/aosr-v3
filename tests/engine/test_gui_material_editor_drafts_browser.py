"""材料編輯頁的草稿不准被吃掉、半個數字不准當成沒填（Astra 補審第十二批 #1090、#1097 的高風險條目）。

真瀏覽器：存檔途中繼續改、複製正在改的那一筆、舊分頁按刪除、實測表缺實部、上限只打了半個數字。
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Dialog, Page, Route, expect

from aosr.gui.material_editor import user_library_path
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_material_editor_browser import _hard_wall, _hold_once, _materials, _row, _saved, _user_row, _wait_held


@pytest.mark.parametrize("which", ["put", "list"])
def test_editing_on_while_a_save_is_out_keeps_the_newer_draft(tmp_path: Path, browser: Browser, which: str) -> None:
    """第十二批第 4 條（#1097）：按儲存後回覆（或存好後重讀清單）還沒回來時繼續改同一筆；回來不准把編輯器換回剛送出的
    那一份，後改的留著、標明還沒存；再按儲存照剛存好的版本核對，存得進去。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, which)
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#material-label").fill("又改了的牆")
        page.locator("#impedance").fill("90000")
        route.continue_()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#editor-message")).to_contain_text("已儲存「很硬的牆」")
        expect(page.locator("#editor-message")).to_contain_text("還沒存")
        expect(page.locator("#material-label")).to_have_value("又改了的牆")
        expect(page.locator("#impedance")).to_have_value("90000")
        _saved(page)
        expect(_user_row(page, "hard_wall")).to_contain_text("又改了的牆")
        assert watched.page_errors == []
    entry = _materials(tmp_path)["hard_wall"]
    assert (entry["label"], entry["material"]) == ("又改了的牆", {"kind": "constant_impedance", "impedance_pa_s_m": 90000.0})


@pytest.mark.parametrize("where", ["editor", "list"])
def test_copying_the_entry_being_edited_copies_the_draft(tmp_path: Path, browser: Browser, where: str) -> None:
    """第十二批第 14 條（#1090）：改到一半按「複製」（編輯器的或清單那一列的），複本要從畫面上正在改的那一份來，
    不是打開時那一份（修前複本換掉編輯器，剛改的全不見）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.locator("#impedance").fill("82000")
        if where == "editor":
            page.locator("#copy").click()
        else:
            _row(page, "fixed", "hard_wall", "copy")
        expect(page.locator("#editor-title")).to_contain_text("新材料")
        expect(page.locator("#material-id")).to_have_value("hard_wall_copy")
        expect(page.locator("#material-label")).to_have_value("很硬的牆（複本）")
        expect(page.locator("#impedance")).to_have_value("82000")
        assert watched.page_errors == []


def test_deleting_from_a_stale_tab_keeps_the_newer_entry(tmp_path: Path, browser: Browser) -> None:
    """第十二批第 12 條（#1090）：分頁甲先列出清單，分頁乙把這一筆改過存好；分頁甲再按刪除要被擋、乙存的那一份留著。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _saved(page)
        with _open(browser, f"{base}/materials") as other:
            _row(other.page, "fixed", "hard_wall", "open")
            other.page.locator("#material-label").fill("乙分頁改的牆")
            _saved(other.page)
        said: list[str] = []

        def answer(dialog: Dialog) -> None:
            said.append(dialog.message)
            dialog.accept()

        page.on("dialog", answer)
        _row(page, "fixed", "hard_wall", "delete")
        expect(page.locator("#list-state")).not_to_contain_text("已刪除")
        _until(page, lambda: len(said) == 2)
        assert "別的分頁" in said[1], said
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "乙分頁改的牆"


def _until(page: Page, done: Callable[[], bool]) -> None:
    for _ in range(200):
        if done():
            return
        page.wait_for_timeout(50)
    raise AssertionError("等不到")


@pytest.mark.parametrize("rows", ["100,,300\n400,,200", "100\t\t300\n400\t\t200",
                                  "\t200\t300\n\t400\t200", "100,\u00a0,300\n400,\u00a0,200"])
def test_a_measured_row_with_an_empty_cell_is_refused(tmp_path: Path, browser: Browser, rows: str) -> None:
    """第十二批第 10 條（#1090）：實測表一列寫成「頻率,,虛部」或從試算表貼來「頻率⇥⇥虛部」（實部那一格空著）、
    「⇥實部⇥虛部」（頻率那一格空著）、兩個逗號中間只有不換行空白；修前空格被吞掉、每一格往前挪一格存進去。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#material-id").fill("tube_gap")
        page.locator("#provenance").select_option("measured")
        page.locator("#source").fill("阻抗管")
        page.locator("#fixed-kind").select_option("measured_impedance")
        page.locator("#points").fill(rows)
        page.locator("#measured-source").fill("阻抗管、垂直入射")
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_have_class("notice")
        expect(page.locator("#editor-message")).to_contain_text("實測表第 1 列")
        assert watched.page_errors == []
    assert not user_library_path(tmp_path).exists()


def test_a_half_typed_depth_cap_is_not_saved_as_no_cap(tmp_path: Path, browser: Browser) -> None:
    """第十二批第 11 條（#1090）：硬深度上限要打 .09，只打到「.」就按儲存；瀏覽器給空字串，修前當成沒填、上限被拿掉。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#tab-optimizable").click()
        page.locator("#new-optimizable").click()
        page.locator("#material-id").fill("capped")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("型錄")
        page.locator('#porous-fields input[name="flow_resistivity_pa_s_m2"]').fill("9000")
        page.locator("#max-total-depth").press_sequentially(".")
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_have_class("notice")
        expect(page.locator("#editor-message")).to_contain_text("總深度上限")
        assert watched.page_errors == []
    assert not user_library_path(tmp_path).exists()


def test_changing_a_layer_kind_with_a_half_typed_number_still_changes_it(tmp_path: Path, browser: Browser) -> None:
    """審查（第六包）：擋半個數字的那一條不准連換層種類也擋掉（修補前換種類時頁面丟錯、下拉換了格子沒換）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        layer = page.locator("#assembly-layers > li").nth(0)
        layer.locator('input[name="thickness_m"]').fill("")
        layer.locator('input[name="thickness_m"]').press_sequentially(".")
        layer.locator('select[name="layer-kind"]').select_option("air")
        expect(layer.locator('input[name="flow_resistivity_pa_s_m2"]')).to_have_count(0)
        assert watched.page_errors == []
