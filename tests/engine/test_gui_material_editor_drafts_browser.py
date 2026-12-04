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
        page.locator("#fixed-kind").select_option("assembly")  # 「填一張實測表」開的是實測表（g2 A35）：多層構造要自己選
        layer = page.locator("#assembly-layers > li").nth(0)
        layer.locator('input[name="thickness_m"]').fill("")
        layer.locator('input[name="thickness_m"]').press_sequentially(".")
        layer.locator('select[name="layer-kind"]').select_option("air")
        expect(layer.locator('input[name="flow_resistivity_pa_s_m2"]')).to_have_count(0)
        assert watched.page_errors == []


_LAB_WALL = {"kind": "construction", "id": "lab_wall", "label": "自編牆貼", "provenance": "literature", "source": "本次自編",
             "layers": [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}],
             "backing": "zone_wall", "placement": "wall", "product": False}


@pytest.mark.parametrize("how", ["open", "copy", "new", "close", "new-construction", "construction-name", "copied"])
def test_switching_to_another_entry_asks_before_dropping_the_draft(tmp_path: Path, browser: Browser, how: str) -> None:
    """逐塊審主線第二步「材料庫與設計器」高 10（Astra）：A 改到一半還沒存，打開或複製別筆、按「新增」，修前直接換掉編輯器、
    不問；修後先問一句，按取消就留在 A、改的還在。Fable 審修補：關掉編輯器、去設計器（「新增構造」、構造的名字）也問；
    按「複製」帶著剛改的那一份複本，換成別筆前一樣要問。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        if how == "construction-name":
            assert page.request.put(f"{base}/api/materials/lab_wall", data=_LAB_WALL).ok
            page.reload()
            expect(page.locator("#list-state")).to_contain_text("我的材料 1 筆")
        _hard_wall(page)  # 顯示名改成「很硬的牆」還沒存
        label = "很硬的牆"
        if how == "copied":
            page.locator("#copy").click()
            label = "很硬的牆（複本）"
            expect(page.locator("#material-label")).to_have_value(label)
        asked: list[str] = []

        def cancel(dialog: Dialog) -> None:
            asked.append(dialog.message)
            dialog.dismiss()
        page.on("dialog", cancel)
        if how in ("open", "copied"):
            page.locator("#tab-fixed").click()
            _row(page, "fixed", "glass_single_3mm", "open")
        elif how == "copy":
            page.locator("#tab-fixed").click()
            _row(page, "fixed", "door_wood_solid", "copy")
        elif how == "construction-name":
            page.locator("#tab-fixed").click()
            _row(page, "fixed", "lab_wall", "open")
        else:
            page.locator({"new": "#new-fixed", "close": "#close", "new-construction": "#new-construction"}[how]).click()
        expect(page.locator("#material-label")).to_have_value(label)
        assert len(asked) == 1 and "還沒存" in asked[0], asked
        assert page.url == f"{base}/materials"
        assert watched.page_errors == []


def test_reloading_with_an_unsaved_draft_asks_first(tmp_path: Path, browser: Browser) -> None:
    """Fable 審修補（同一組高 10）：改到一半按重新整理或關分頁，瀏覽器先問一句；按「留下」草稿還在。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        asked: list[str] = []

        def stay(dialog: Dialog) -> None:
            asked.append(dialog.type)
            dialog.dismiss()
        page.on("dialog", stay)
        with page.expect_event("dialog", timeout=10_000):
            page.context.new_cdp_session(page).send("Page.close")  # 同重新整理、關分頁：Playwright 的 page.close 不跑離頁那一問
        assert asked == ["beforeunload"]
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        assert watched.page_errors == []


def test_copy_to_designer_with_a_kind_the_designer_cannot_show_keeps_the_draft(tmp_path: Path, browser: Browser) -> None:
    """同一組高 9（Astra）：自己的多層構造改成固定阻抗後按「複製去改」，設計器開不了固定阻抗，修前默默打開存檔裡的舊多層構造；
    修後在原頁講清楚、草稿留著。"""
    old = {"kind": "fixed", "id": "loom_panel", "label": "織房試板", "source": "試片簿", "provenance": "measured",
           "links": [], "notes": [], "material": {"kind": "assembly", "backing": "air",
           "layers": [{"kind": "porous", "thickness_m": .034, "flow_resistivity_pa_s_m2": 13217, "material_class": "fibrous"},
                      {"kind": "air", "thickness_m": .023}]}}
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/loom_panel", data=old).ok
        page.reload()
        page.locator("#tab-fixed").click()
        _row(page, "fixed", "loom_panel", "open")
        page.locator("#fixed-kind").select_option("constant_impedance")
        page.locator("#impedance").fill("41000")
        page.locator("#copy-to-designer").click()
        expect(page.locator("#editor-message")).to_contain_text("設計器")
        assert "/materials/designer" not in page.url
        expect(page.locator("#impedance")).to_have_value("41000")
        assert watched.page_errors == []


@pytest.mark.parametrize("how", ["refused", "dropped"])
def test_m2_a_failed_save_after_switching_away_offers_the_draft_back(tmp_path: Path, browser: Browser, how: str) -> None:
    """Fable 審第一包 M2：按儲存後、回覆回來前換成別筆（存的途中沒再改，所以換的時候不問）；那次存檔沒成（被擋、或斷線），
    修前剛改的只剩清單那一行字。修後問一句要不要把那次送出的內容放回編輯器；按確定放回來，再按儲存存得進去。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)  # 顯示名改成「很硬的牆」還沒存
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#new-fixed").click()
        expect(page.locator("#material-id")).to_have_value("new_material")
        asked: list[str] = []

        def accept(dialog: Dialog) -> None:
            asked.append(dialog.message)
            dialog.accept()
        page.on("dialog", accept)
        if how == "refused":
            route.fulfill(status=400, json={"error": "考卷擋下的"})
        else:
            route.abort()
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        assert len(asked) == 1 and "很硬的牆" in asked[0], asked
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"
