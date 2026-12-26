"""材料編輯頁的真瀏覽器考卷（#1082 段 2-2a）：複製內建、改可最佳化材料、多層構造加刪換排序、實測表、唯讀、刪除、壞檔。

截圖不寫在這裡（考卷不准寫真 repo 以外的地方）；給人看的截圖由施工者另外照同一套動作截。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect

from aosr.gui.material_editor import user_library_path
from aosr.materials.construction_models import AirLayer, Assembly, PorousLayer
from aosr.materials.library import builtin_entries
from tests.engine._material_list_steps import material_row
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import RAW_VALUES, _open, _serve, browser as browser

BUILTINS = len(builtin_entries())

REFUSED = re.compile(r"Failed to load resource: the server responded with a status of 400")


def _saved(page: Page) -> None:
    page.locator("#save").click()
    expect(page.locator("#editor-message")).to_have_class("ok")


def _materials(data_dir: Path) -> dict[str, dict[str, object]]:
    document = json.loads(user_library_path(data_dir).read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in document["materials"]}


def _row(page: Page, kind: str, material_id: str, button: str) -> None:
    del kind  # 哪一頁由清單自己說（material_row）
    material_row(page, material_id).locator(f".{button}").click()


def _user_row(page: Page, material_id: str) -> Locator:
    row = page.get_by_role("tabpanel").locator(f'[data-id="{material_id}"]')
    return row.filter(has=page.get_by_role("button", name="刪除", exact=True))


def test_copy_a_builtin_family_change_its_thicknesses_and_save(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        expect(page.locator("#list-state")).to_have_text(f"內建 {BUILTINS} 筆、我的材料 0 筆")
        _row(page, "optimizable", "glass_wool_48k", "copy")
        page.locator("#name").fill("我的 48K 棉")
        page.locator(".layer-select").first.click()
        page.get_by_label("範圍下限（mm）").fill("50")
        page.get_by_label("範圍上限（mm）").fill("100")
        page.get_by_label("買得到的厚度（mm）").fill("50, 75, 100")
        page.locator('[name="thickness_m"]').fill("75")
        page.get_by_role("switch").nth(1).click()
        expect(page.get_by_label("範圍下限（mm）")).to_be_hidden()
        page.locator('[name="thickness_m"]').fill("50")
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_have_class("ok")
        assert not RAW_VALUES.search(page.locator("body").inner_text())
        page.goto(f"{base}/materials#param")
        expect(_user_row(page, "glass_wool_48k_copy")).to_contain_text("我的 48K 棉")
        assert (watched.console_errors, watched.page_errors) == ([], [])
    entry = _materials(tmp_path)["glass_wool_48k_copy"]
    assert entry["porous_thickness"] == {"adjustable": True, "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.075, "range_m": [0.05, 0.1]}
    assert entry["cavity"] == {"adjustable": False, "choices_m": None, "initial_m": 0.05, "range_m": [0.05, 0.05]}
    assert _porous(entry)["thickness_m"] == 0.075
    assert (entry["preset_members"], entry["template_preset"]) == ([], None)


def _porous(entry: dict[str, object]) -> dict[str, object]:
    porous = entry["porous"]
    assert isinstance(porous, dict)
    return porous


def test_layers_are_added_retyped_reordered_and_removed_and_a_refusal_leaves_the_file_alone(
    tmp_path: Path, browser: Browser,
) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#fixed-kind").select_option("assembly")  # 「填一張實測表」開的是實測表（g2 A35）：多層構造要自己選
        page.locator("#material-id").fill("my_panel")
        page.locator("#material-label").fill("我的吸音板")
        page.locator("#provenance").select_option("model")
        page.locator("#source").fill("自己估的")
        layers = page.locator("#assembly-layers > li")
        layers.nth(0).locator('input[name="thickness_m"]').fill("0.05")
        layers.nth(0).locator('input[name="flow_resistivity_pa_s_m2"]').fill("15000")
        page.locator("#panel-assembly button.add-layer").click()
        layers.nth(1).locator('select[name="layer-kind"]').select_option("air")
        layers.nth(1).locator('input[name="thickness_m"]').fill("0.1")
        page.locator("#panel-assembly button.add-layer").click()
        layers.nth(2).locator('select[name="layer-kind"]').select_option("fabric")
        layers.nth(2).locator("button.up").click()
        layers.nth(1).locator("button.up").click()
        expect(layers.locator("strong")).to_have_text(["第 1 層", "第 2 層", "第 3 層"])
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_have_class("notice")
        expect(page.locator("#editor-message")).to_contain_text("多層構造›第 1 層›布層›面密度：必填")
        assert not user_library_path(tmp_path).exists()
        layers.nth(0).locator("button.remove").click()
        layers.nth(0).locator("button.down").click()
        layers.nth(1).locator("button.up").click()
        page.locator("#assembly-backing").select_option("air")
        _saved(page)
        assert all(REFUSED.search(text) for text in watched.console_errors) and len(watched.console_errors) == 1
        assert watched.page_errors == []
    material = _materials(tmp_path)["my_panel"]["material"]
    porous = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=15000.0, flow_resistivity_source="unspecified",
                         model="komatsu", material_class="fibrous")
    expected = Assembly(layers=(porous, AirLayer(thickness_m=0.1)), backing="air")
    assert material == expected.model_dump(mode="json")


def test_a_measured_table_without_imaginary_parts_saves_as_approximate(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#material-id").fill("tube_panel")
        page.locator("#material-label").fill("阻抗管量的板")
        page.locator("#provenance").select_option("measured")
        page.locator("#source").fill("實驗室阻抗管")
        page.locator("#fixed-kind").select_option("measured_impedance")
        expect(page.locator("#panel-assembly")).to_be_hidden()
        page.locator("#points").fill("100 950\n200, 820\n400 610")
        page.locator("#measured-source").fill("阻抗管、垂直入射、50 mm 樣品")
        _saved(page)
        _user_row(page, "tube_panel").locator("summary").click()
        expect(_user_row(page, "tube_panel")).to_contain_text("近似")
        expect(page.locator("#points")).to_have_value("100 950\n200 820\n400 610")
        assert (watched.console_errors, watched.page_errors) == ([], [])
    material = _materials(tmp_path)["tube_panel"]["material"]
    assert isinstance(material, dict)
    assert [row["imag_pa_s_m"] for row in material["points"]] == [None, None, None]
    assert material["base_assembly"] == {"kind": "assembly", "backing": "rigid", "layers": [{"kind": "air", "thickness_m": 0.1}]}


def test_builtins_open_read_only_and_user_materials_can_be_deleted(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _row(page, "fixed", "glass_wool_48k_50mm", "open")
        expect(page.locator("#editor-readonly")).to_be_visible()
        expect(page.locator("#save")).to_be_hidden()
        assert page.locator("#editor-body input:enabled, #editor-body select:enabled, #editor-body textarea:enabled").count() == 0
        assert page.locator("#editor-body button").count() == 0
        page.locator("#copy").click()
        page.locator("#material-label").fill("板 A")
        _saved(page)
        page.once("dialog", lambda dialog: dialog.accept())
        _row(page, "fixed", "glass_wool_48k_50mm_copy", "delete")
        expect(page.locator("#list-state")).to_have_text(f"內建 {BUILTINS} 筆、我的材料 0 筆；已刪除「板 A」")
        expect(page.locator("#editor")).to_be_hidden()
        assert (watched.console_errors, watched.page_errors) == ([], [])
    assert _materials(tmp_path) == {}


@pytest.mark.parametrize("width", [390, 1400])
def test_an_unreadable_user_file_is_shown_and_writes_are_disabled(tmp_path: Path, browser: Browser, width: int) -> None:
    library = user_library_path(tmp_path)
    library.write_text("{ broken", encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials", viewport_width=width) as watched:
        page = watched.page
        expect(page.locator("#file-problem")).to_contain_text("讀不進來")
        expect(page.locator("#new-optimizable")).to_be_disabled()
        _row(page, "optimizable", "glass_wool_96k", "open")
        expect(page.locator("#copy-designer")).to_be_disabled()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert (watched.console_errors, watched.page_errors) == ([], [])
    assert library.read_text(encoding="utf-8") == "{ broken"


def test_every_builtin_copied_and_saved_untouched_keeps_every_field(tmp_path: Path, browser: Browser) -> None:
    # 表單只從畫出來的格子重排材料：規格表少一格、或空白被補成預設，複本就會悄悄跟內建不一樣（2-3a 會吃到）。
    builtins = builtin_entries()
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        for entry in builtins:
            _row(page, entry.kind, entry.id, "copy")
            if entry.kind == "optimizable":
                page.locator("#save").click()
                expect(page.locator("#save-message")).to_have_class("ok")
                page.goto(f"{base}/materials")
            else:
                _saved(page)
        assert (watched.console_errors, watched.page_errors) == ([], [])
    saved = _materials(tmp_path)
    for entry in builtins:
        want = entry.model_dump(mode="json")
        got = saved[f"{entry.id}_copy"]
        changed = {"id", "label", "preset_members", "template_preset"}
        if entry.kind == "optimizable":
            assert got["preset_members"] == [] and got["template_preset"] is None
        for name in set(want) - changed:
            assert got[name] == want[name], (entry.id, name)


def test_constant_impedance_then_reopen_edit_and_save_in_place(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("數字從哪來：必填")
        page.locator("#material-id").fill("hard_wall")
        page.locator("#material-label").fill("硬牆")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("混凝土牆，文獻值")
        page.locator("#fixed-kind").select_option("constant_impedance")
        page.locator("#impedance").fill("41000")
        _saved(page)
        page.locator("#close").click()
        _row(page, "fixed", "hard_wall", "open")
        expect(page.locator("#material-id")).to_be_disabled()
        expect(page.locator("#impedance")).to_have_value("41000")
        page.locator("#impedance").fill("82000")
        page.locator("#material-label").fill("很硬的牆")
        _saved(page)
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        assert all(REFUSED.search(text) for text in watched.console_errors) and len(watched.console_errors) == 1
        assert watched.page_errors == []
    entry = _materials(tmp_path)["hard_wall"]
    assert (entry["label"], entry["material"]) == ("很硬的牆", {"kind": "constant_impedance", "impedance_pa_s_m": 82000.0})


def test_fixed_thickness_without_cavity_and_a_three_column_table(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#tab-optimizable").click()
        page.locator("#new-optimizable").click()
        page.locator("#material-id").fill("slab")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("型錄")
        page.locator('#porous-fields input[name="flow_resistivity_pa_s_m2"]').fill("9000")
        page.locator("#porous-adjustable").uncheck()
        expect(page.locator("#porous-choices")).to_be_hidden()
        page.locator("#porous-thickness").fill("0.1")
        page.locator("#cavity-present").uncheck()
        expect(page.locator("#cavity-adjustable")).to_be_hidden()
        page.locator("#save").click()
        expect(page.locator("#editor-message")).to_contain_text("可最佳化材料至少要有一格能調")
        page.locator("#cavity-present").check()
        _saved(page)
        page.locator("#tab-fixed").click()
        page.locator("#new-fixed").click()
        page.locator("#material-id").fill("tube_full")
        page.locator("#provenance").select_option("measured")
        page.locator("#source").fill("阻抗管")
        page.locator("#fixed-kind").select_option("measured_impedance")
        page.locator("#points").fill("100 950 -320\n200 820 -210")
        page.locator("#measured-source").fill("阻抗管、垂直入射")
        _saved(page)
        expect(_user_row(page, "tube_full")).to_contain_text("實測")
        assert all(REFUSED.search(text) for text in watched.console_errors) and len(watched.console_errors) == 1
        assert watched.page_errors == []
    saved = _materials(tmp_path)
    assert saved["slab"]["porous_thickness"] == {"adjustable": False, "choices_m": None, "initial_m": 0.1, "range_m": [0.1, 0.1]}
    assert _porous(saved["slab"])["thickness_m"] == 0.1
    assert saved["slab"]["cavity"] == {"adjustable": True, "choices_m": None, "initial_m": None, "range_m": [0.0, 0.2]}
    material = saved["tube_full"]["material"]
    assert isinstance(material, dict)
    assert [row["imag_pa_s_m"] for row in material["points"]] == [-320.0, -210.0]


def test_renaming_only_keeps_a_single_product_thickness_and_a_multi_line_note(tmp_path: Path, browser: Browser) -> None:
    # 不能調的厚度可以帶一個產品規格、一條註記可以有換行：表單畫不出來的這兩種，只改顯示名時要原樣存回。
    document = {"kind": "optimizable", "id": "my_wool", "label": "我的棉", "provenance": "model", "source": "型錄",
                "notes": ["第一行\n第二行"],
                "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
                "porous_thickness": {"adjustable": False, "range_m": [0.05, 0.05], "choices_m": [0.05], "initial_m": 0.05},
                "cavity": {"adjustable": True, "range_m": [0.0, 0.2], "initial_m": None}}
    with _serve(tmp_path) as base:
        context = browser.new_context()
        try:
            created = context.request.put(f"{base}/api/materials/my_wool", data=json.dumps(document, ensure_ascii=False),
                                          headers={"Content-Type": "application/json", "If-None-Match": "*"})
            assert created.ok, created.text()
        finally:
            context.close()
        before = _materials(tmp_path)["my_wool"]
        with _open(browser, f"{base}/materials") as watched:
            page = watched.page
            _row(page, "optimizable", "my_wool", "open")
            page.locator("#name").fill("我的棉改名")
            page.locator("#save").click()
            expect(page.locator("#save-message")).to_have_class("ok")
            assert (watched.console_errors, watched.page_errors) == ([], [])
    after = _materials(tmp_path)["my_wool"]
    assert after == before | {"label": "我的棉改名"}


def _hard_wall(page: Page) -> None:
    """先存一筆自己的固定阻抗材料 hard_wall，再把顯示名改成「很硬的牆」（還沒按儲存）。"""
    page.locator("#new-fixed").click()
    page.locator("#material-id").fill("hard_wall")
    page.locator("#material-label").fill("硬牆")
    page.locator("#provenance").select_option("literature")
    page.locator("#source").fill("混凝土牆，文獻值")
    page.locator("#fixed-kind").select_option("constant_impedance")
    page.locator("#impedance").fill("41000")
    _saved(page)
    page.locator("#material-label").fill("很硬的牆")


def _hold_once(page: Page, held: list[Route], which: str) -> None:
    """扣住下一個存檔（put）或存好後重讀清單（list）的請求，只扣一個；其餘照放。"""
    method = "PUT" if which == "put" else "GET"

    def handle(route: Route) -> None:
        if route.request.method == method and not held:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/materials/hard_wall" if which == "put" else "**/api/materials", handle)


def _wait_held(page: Page, held: list[Route]) -> Route:
    for _ in range(200):
        if held:
            return held[0]
        page.wait_for_timeout(50)
    raise AssertionError("沒有等到要扣住的那個請求")


@pytest.mark.parametrize("which", ["put", "list"])
def test_a_save_reply_landing_late_keeps_the_draft_opened_meanwhile(tmp_path: Path, browser: Browser, which: str) -> None:
    """#1188 第 2 條：等「儲存」回覆（或存好後重讀清單）時開了另一筆開始改，回覆回來不准把畫面換回剛存的那一筆。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, which)
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#new-fixed").click()
        page.locator("#material-label").fill("還在改的草稿")
        route.continue_()
        # 清單那一列換成新名字＝晚到的回覆整個處理完了（修前修後都有這個訊號）。
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#material-label")).to_have_value("還在改的草稿")
        expect(page.locator("#material-id")).to_have_value("new_material")
        expect(page.locator("#editor-title")).to_contain_text("新材料")
        # 開著的是還沒存的草稿：存好那一句不准寫在它的訊息格，要寫在清單那一行並講是哪一筆。
        expect(page.locator("#editor-message")).not_to_contain_text("已儲存")
        expect(page.locator("#list-state")).to_contain_text("已儲存「很硬的牆」（編輯器現在開著的是另一筆，沒有動它）")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"
    assert "new_material" not in _materials(tmp_path)


def test_1253_a_copy_to_designer_carries_the_unsaved_form(tmp_path: Path, browser: Browser) -> None:
    """#1253-a：打開自己的固定多層材料，把空氣層從 21 mm 改成 76 mm、改名、改註記，沒存就按「複製去改」：設計器裡的複本
    要是畫面上改過的那一份（不是檔裡那一份），原件一個欄位都不動。"""
    porous = {"kind": "porous", "thickness_m": .074, "flow_resistivity_pa_s_m2": 14321, "material_class": "fibrous"}
    original = {"kind": "fixed", "id": "woven_pair", "label": "雙層試片", "provenance": "model", "source": "雙層自編",
                "material": {"kind": "assembly", "backing": "rigid", "layers": [porous, {"kind": "air", "thickness_m": .021}]}}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/woven_pair", data=original).ok
        before = _materials(tmp_path)["woven_pair"]
        page.goto(f"{base}/materials")
        _row(page, "fixed", "woven_pair", "open")
        page.locator("#assembly-layers > li").last.locator('[name="thickness_m"]').fill("0.076")
        page.locator("#material-label").fill("雙層試片改稿")
        page.locator("#notes").fill("保留這次改稿的註記")
        page.locator("#copy-to-designer").click()
        expect(page.locator("#name")).to_have_value("雙層試片改稿（複本）")
        second = page.locator("#stack article").last
        second.locator("button.layer-select").click()
        expect(second.locator('[name="thickness_m"]')).to_have_value("76")
        page.get_by_text("出處與註記", exact=True).click()
        expect(page.locator("#citation-notes")).to_have_value("保留這次改稿的註記")
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_have_class("ok")
        after = _materials(tmp_path)
        assert after["woven_pair"] == before
        assert after["woven_pair_copy"]["notes"] == ["保留這次改稿的註記"]
        # 設計器替多孔層補上預設模型（既有行為），只比原本寫的那幾格。
        layers = after["woven_pair_copy"]["layers"]
        assert isinstance(layers, list) and len(layers) == 2
        wool, air = layers
        assert {key: wool[key] for key in porous} == porous and air == {"kind": "air", "thickness_m": .076}
        assert watched.page_errors == []


def test_1197_c_first_save_switches_to_edit_even_when_the_list_reload_fails(tmp_path: Path, browser: Browser) -> None:
    """#1197-c：新材料第一次存好、清單重讀失敗、存的途中沒再打字：編輯器要照樣切成「改這一筆」（代號格關掉、下一次帶版本），
    不准還當新材料送「只准新增」被擋 409。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#material-id").fill("hard_wall")
        page.locator("#material-label").fill("硬牆")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("混凝土牆，文獻值")
        page.locator("#fixed-kind").select_option("constant_impedance")
        page.locator("#impedance").fill("41000")
        page.route("**/api/materials", lambda route: route.fulfill(status=500, json={"error": "考卷：清單讀不到"}), times=1)
        _saved(page)
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        expect(page.locator("#material-id")).to_be_disabled()
        assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"

        page.locator("#material-label").fill("這次改名的硬牆")
        with page.expect_response(lambda reply: reply.url.endswith("/api/materials/hard_wall") and reply.request.method == "PUT") as saved:
            page.locator("#save").click()
        assert saved.value.ok, saved.value.status
        assert saved.value.request.header_value("If-None-Match") is None
        assert saved.value.request.header_value("If-Match")
        expect(page.locator("#editor-message")).to_have_class("ok")
        expect(page.locator("#editor-title")).to_have_text("我的材料：這次改名的硬牆")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "這次改名的硬牆"


@pytest.mark.parametrize("during", ["write", "listing"])
def test_1197_e_a_dropped_connection_says_which_save_step_failed(tmp_path: Path, browser: Browser, during: str) -> None:
    """#1197-e：存檔請求斷線（寫沒寫進去不知道）與寫好之後重讀清單斷線，訊息都不准停在「儲存中…」：
    前者講還不能確認、草稿留著；後者講已儲存、清單那一行講讀不到。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        endpoint = "/api/materials/hard_wall" if during == "write" else "/api/materials"
        page.route(f"{base}{endpoint}", lambda route: route.abort(), times=1)
        page.locator("#save").click()
        expect(page.locator("#save")).to_be_enabled()
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        if during == "write":
            expect(page.locator("#editor-message")).to_have_text("連線中斷，還不能確認有沒有存好。")
            expect(page.locator("#editor-message")).to_have_class("notice")
            assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"
        else:
            expect(page.locator("#editor-message")).to_have_text("已儲存「很硬的牆」")
            expect(page.locator("#list-state")).to_contain_text("讀不到材料庫：連線中斷")
            assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"
        assert watched.page_errors == []


def test_opening_another_entry_during_a_save_does_not_relight_the_save_button(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條：上一個存檔還在路上時打開別筆，「儲存」不准重新點亮（不然同時有兩個存檔在路上）；回來後才亮。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#new-fixed").click()
        expect(page.locator("#material-id")).to_have_value("new_material")
        expect(page.locator("#save")).to_be_visible()
        expect(page.locator("#save")).to_be_disabled()
        route.continue_()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#save")).to_be_enabled()
        assert watched.page_errors == []


def test_a_refused_save_landing_late_names_its_material_outside_the_other_draft(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條：晚到的是「沒有存」時，那一句也不准寫在後來打開的另一筆草稿上；寫在清單那一行並講是哪一筆。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#new-fixed").click()
        page.locator("#material-label").fill("還在改的草稿")
        route.fulfill(status=400, json={"error": "考卷擋下的"})
        expect(page.locator("#list-state")).to_contain_text("沒有存「很硬的牆」")
        expect(page.locator("#list-state")).to_contain_text("考卷擋下的")
        expect(page.locator("#list-state")).to_have_class("notice")
        expect(page.locator("#editor-message")).not_to_contain_text("沒有存")
        expect(page.locator("#material-label")).to_have_value("還在改的草稿")
        expect(page.locator("#save")).to_be_enabled()
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "硬牆"


def test_reopening_the_entry_being_saved_shows_what_was_saved(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條的修補帶出來的：等存檔回覆時在清單上重開「正在存的那一筆」，編輯器裡是存檔前的舊內容；
    回覆回來要換成存好的那一份（不然再按一次儲存就把舊名字寫回去）。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        _row(page, "fixed", "hard_wall", "open")
        expect(page.locator("#material-label")).to_have_value("硬牆")
        route.continue_()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        expect(page.locator("#editor-message")).to_have_text("已儲存「很硬的牆」：在「指定材料」頁「牆」")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


def test_a_failed_list_reload_after_a_good_save_leaves_the_editor_alone(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條審查擋的那條：伺服器收下存檔、接著重讀清單回 500。手上的清單還是存檔前那一份，
    不准拿它那一列重開（編輯器變回舊名字卻說已儲存，再按儲存就把舊名字寫回磁碟）。"""
    failing = [True]

    def handle(route: Route) -> None:
        if route.request.method == "GET" and failing:
            failing.clear()
            route.fulfill(status=500, json={"error": "考卷：清單讀不到"})
        else:
            route.continue_()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials", handle)
        page.locator("#save").click()
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        expect(page.locator("#editor-message")).to_have_text("已儲存「很硬的牆」")
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        _saved(page)
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


def test_a_second_save_while_one_is_out_sends_nothing(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條：存檔在路上時再叫一次儲存（頁面程式直接叫、或對停用的按鈕發合成點擊）不准再送一個存檔。"""
    puts: list[Route] = []

    def handle(route: Route) -> None:
        if route.request.method == "PUT":
            puts.append(route)
        else:
            route.continue_()

    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        page.route("**/api/materials/hard_wall", handle)
        page.locator("#save").click()
        _wait_held(page, puts)
        page.evaluate("() => { save(); }")
        page.locator("#save").dispatch_event("click")
        page.wait_for_timeout(500)
        sent = len(puts)
        for route in list(puts):
            route.continue_()
        expect(page.locator("#editor-message")).to_have_class("ok")
        assert sent == 1, f"存檔在路上時又送了 {sent - 1} 個存檔"
        assert watched.page_errors == []


def test_a_new_draft_with_the_same_id_as_the_entry_being_saved_is_kept(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條：存一筆新材料（代號 new_material）途中按「新增」，新草稿拿到同一個代號；
    它是還沒存的另一筆，回覆回來不准被當成「剛存的那一筆」換掉。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#material-label").fill("第一筆")
        page.locator("#provenance").select_option("literature")
        page.locator("#source").fill("考卷")
        page.locator("#fixed-kind").select_option("constant_impedance")
        page.locator("#impedance").fill("41000")

        def handle(route: Route) -> None:
            if route.request.method == "PUT" and not held:
                held.append(route)
            else:
                route.continue_()

        page.route("**/api/materials/new_material", handle)
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#new-fixed").click()
        expect(page.locator("#material-id")).to_have_value("new_material")
        page.locator("#material-label").fill("第二筆草稿")
        route.continue_()
        expect(_user_row(page, "new_material")).to_contain_text("第一筆")
        expect(page.locator("#material-label")).to_have_value("第二筆草稿")
        expect(page.locator("#editor-title")).to_contain_text("新材料")
        assert watched.page_errors == []
    assert _materials(tmp_path)["new_material"]["label"] == "第一筆"


def test_closing_the_editor_during_a_save_says_only_that_it_was_saved(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 2 條：存檔途中把編輯器關掉（不是換到別筆），回來不重開；清單那一行只講存好了哪一筆，
    不准說「編輯器現在開著的是另一筆」。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        page.locator("#close").click()
        route.continue_()
        expect(_user_row(page, "hard_wall")).to_contain_text("很硬的牆")
        expect(page.locator("#list-state")).to_have_text(f"內建 {BUILTINS} 筆、我的材料 1 筆；已儲存「很硬的牆」")
        expect(page.locator("#editor")).to_be_hidden()
        assert watched.page_errors == []


def test_a_tunable_vpr_in_the_library_is_listed_and_does_not_break_the_page(tmp_path: Path, browser: Browser) -> None:
    """#1200 第 1 支：材料庫有一筆可調 VPR，兩張清單照樣畫得出來、那一列寫得出種類、可收藏與刪除（這一頁還不能看內容與編輯）；
    別筆照樣打得開。"""
    from tests.engine.test_material_library_vpr import PANEL, VPR, _write_library

    _write_library(user_library_path(tmp_path), with_vpr=True)
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        expect(page.locator("#list-state")).to_have_text(f"內建 {BUILTINS} 筆、我的材料 5 筆")
        page.locator("#tab-optimizable").click()
        row = page.locator(f'#panel-optimizable [data-id="{VPR}"]')
        row.get_by_text("細節", exact=True).click()
        expect(row).to_contain_text("可調多層構造：可調 VPR（鋼板＋黏住的背襯）")
        expect(row).to_contain_text("這一頁還不能看內容與編輯")
        assert row.locator("button").evaluate_all("nodes => nodes.map(node => node.className)") == [
            "material-star", "delete danger",
        ]
        expect(row.locator(f'button[data-favorite="{VPR}"]')).to_be_enabled()
        _row(page, "fixed", PANEL, "open")
        expect(page.locator("#editor-title")).to_contain_text("薄吸音板（自編）")
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_user_fixed_assembly_reopens_and_saves_in_place(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#fixed-kind").select_option("assembly")  # 「填一張實測表」開的是實測表（g2 A35）：多層構造要自己選
        page.locator("#material-id").fill("woven_pair")
        page.locator("#material-label").fill("雙層試片")
        page.locator("#provenance").select_option("model")
        page.locator("#source").fill("雙層自編")
        layer = page.locator("#assembly-layers > li").first
        layer.locator('[name="thickness_m"]').fill("0.074")
        layer.locator('[name="flow_resistivity_pa_s_m2"]').fill("14321")
        page.locator("#panel-assembly button.add-layer").click()
        other = page.locator("#assembly-layers > li").last
        other.locator("select").first.select_option("air")
        other.locator('[name="thickness_m"]').fill("0.021")
        _saved(page)
        page.locator("#close").click()
        _row(page, "fixed", "woven_pair", "open")
        expect(page.locator("#copy-to-designer")).to_be_visible()
        expect(layer.locator('[name="thickness_m"]')).to_be_editable()
        layer.locator('[name="thickness_m"]').fill("0.076")
        _saved(page)
        assert (watched.console_errors, watched.page_errors) == ([], [])
    material = _materials(tmp_path)["woven_pair"]["material"]
    assert isinstance(material, dict) and material["layers"][0]["thickness_m"] == .076


def test_reopening_the_entry_being_saved_and_a_failed_list_reload_keeps_what_was_saved(tmp_path: Path, browser: Browser) -> None:
    """Astra 補審 #1197-1：等存檔回覆時在清單上重開正在存的那一筆（編輯器變回舊名字「硬牆」），存檔成功、清單重讀卻 500；
    修前編輯器留著舊名字、還說「已儲存『很硬的牆』」，再按儲存把舊名字寫回去。現在換成確定寫進去的那一份。"""
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _hard_wall(page)
        _hold_once(page, held, "put")
        page.locator("#save").click()
        route = _wait_held(page, held)
        _row(page, "fixed", "hard_wall", "open")
        expect(page.locator("#material-label")).to_have_value("硬牆")
        page.route("**/api/materials", lambda listing: listing.fulfill(status=500, json={"error": "考卷：清單讀不到"})
                   if listing.request.method == "GET" else listing.continue_(), times=1)
        route.continue_()
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        expect(page.locator("#material-label")).to_have_value("很硬的牆")
        _saved(page)
        assert watched.page_errors == []
    assert _materials(tmp_path)["hard_wall"]["label"] == "很硬的牆"


def test_l2_a_designer_load_that_fails_does_not_leave_the_draft_for_a_later_reload(tmp_path: Path, browser: Browser) -> None:
    """#1468 材料線審查 L2（#1253-a）：材料頁改了沒存就按「複製去改」，設計器那一次開頁讀不到零件清單（沒走到拿草稿那一步）；
    人重新整理時要照檔裡那一份開複本，不准默默套上那一份舊暫存（修前暫存鍵只在拿草稿時才清，沒走到就留著被重用）。"""
    porous = {"kind": "porous", "thickness_m": .074, "flow_resistivity_pa_s_m2": 14321, "material_class": "fibrous"}
    original = {"kind": "fixed", "id": "woven_pair", "label": "雙層試片", "provenance": "model", "source": "雙層自編",
                "material": {"kind": "assembly", "backing": "rigid", "layers": [porous, {"kind": "air", "thickness_m": .021}]}}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/woven_pair", data=original).ok
        page.goto(f"{base}/materials")
        _row(page, "fixed", "woven_pair", "open")
        page.locator("#material-label").fill("沒存的改稿")
        page.route("**/api/material-elements", lambda route: route.fulfill(status=500, json={"error": "考卷：零件清單讀不到"}),
                   times=1)
        page.locator("#copy-to-designer").click()
        expect(page.locator("#entry-status")).to_have_text("考卷：零件清單讀不到")
        page.reload()
        expect(page.locator("#name")).to_have_value("雙層試片（複本）")
        assert watched.page_errors == []


def test_l3_a_new_entry_saved_while_the_list_reload_fails_shows_both_copy_buttons(tmp_path: Path, browser: Browser) -> None:
    """#1468 材料線審查 L3：新的固定多層材料第一次存好、清單重讀失敗（編輯器不重開，走 savedNewEntry 切成「改這一筆」）：
    「複製」與「複製去改」要跟打開一筆存好的材料一樣看得到（修前還是新材料時藏起來的樣子）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        expect(page.locator("#copy")).to_be_hidden()
        expect(page.locator("#copy-to-designer")).to_be_hidden()
        page.locator("#fixed-kind").select_option("assembly")  # 「填一張實測表」開的是實測表（g2 A35）：多層構造要自己選
        page.locator("#material-id").fill("woven_pair")
        page.locator("#material-label").fill("雙層試片")
        page.locator("#provenance").select_option("model")
        page.locator("#source").fill("雙層自編")
        layer = page.locator("#assembly-layers > li").first
        layer.locator('[name="thickness_m"]').fill("0.074")
        layer.locator('[name="flow_resistivity_pa_s_m2"]').fill("14321")
        page.route("**/api/materials", lambda route: route.fulfill(status=500, json={"error": "考卷：清單讀不到"}), times=1)
        _saved(page)
        expect(page.locator("#list-state")).to_contain_text("讀不到材料庫")
        expect(page.locator("#material-id")).to_be_disabled()
        expect(page.locator("#copy")).to_be_visible()
        expect(page.locator("#copy-to-designer")).to_be_visible()
        assert watched.page_errors == []
    assert "woven_pair" in _materials(tmp_path)


def test_a35_the_measured_table_button_opens_a_measured_table(tmp_path: Path, browser: Browser) -> None:
    """g2 A35：「指定材料」頁底下那顆「填一張實測表」，開出來的要是實測阻抗表（修前開成多層構造）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.get_by_role("button", name="填一張實測表").click()
        expect(page.locator("#fixed-kind")).to_have_value("measured_impedance")
        expect(page.locator("#panel-measured_impedance")).to_be_visible()
        expect(page.locator("#panel-assembly")).to_be_hidden()
        assert watched.page_errors == []


def test_2188_model_menus_hide_miki_but_old_miki_layers_keep_it(tmp_path: Path, browser: Browser) -> None:
    """#2188：材料編輯頁三處多孔模型選單（多層構造、實測表的底構造、可調的那一層棉）都選不到 Miki；打開存有 Miki 的舊材料照樣顯示它、
    原樣存回，換成別的就不再列出。"""
    menu = ["", "komatsu", "wilson_2015", "mechel_1976"]
    porous = {"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 14321.0, "material_class": "fibrous", "model": "miki"}
    assembly = {"kind": "assembly", "backing": "rigid", "layers": [porous]}
    common = {"kind": "fixed", "provenance": "model", "source": "考卷自編"}
    olds: dict[str, tuple[str, dict[str, object]]] = {
        "old_panel": ("#assembly-layers", common | {"id": "old_panel", "label": "舊三木板", "material": assembly}),
        "old_table": ("#base-layers", common | {"id": "old_table", "label": "舊三木底", "material": {
            "kind": "measured_impedance", "source_and_conditions": "自編", "base_assembly": assembly,
            "points": [{"frequency_hz": 100.0, "real_pa_s_m": 900.0}, {"frequency_hz": 400.0, "real_pa_s_m": 600.0}]}}),
        "old_wool": ("#porous-fields", {"kind": "optimizable", "id": "old_wool", "label": "舊三木棉", "provenance": "model",
            "source": "考卷自編", "porous": porous, "porous_thickness": {
                "adjustable": True, "range_m": [.05, .1], "choices_m": [.05, .1], "initial_m": .05}}),
    }
    codes = "node => [...node.options].map(option => option.value)"
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#new-fixed").click()
        page.locator("#fixed-kind").select_option("assembly")
        fresh = page.locator("#assembly-layers").locator('select[name="model"]')
        expect(fresh).to_have_value("komatsu")
        assert fresh.evaluate(codes) == menu
        page.locator("#panel-assembly button.add-layer").click()
        assert fresh.last.evaluate(codes) == menu
        base_model = page.locator("#base-layers").locator('select[name="model"]')
        page.locator("#fixed-kind").select_option("measured_impedance")
        page.locator("#panel-measured_impedance button.add-layer").click()
        assert base_model.evaluate(codes) == menu
        for key, (_, document) in olds.items():
            reply = page.request.put(f"{base}/api/materials/{key}", data=document)
            assert reply.ok, reply.text()
        before = _materials(tmp_path)
        page.reload()
        expect(page.locator("#list-state")).to_contain_text("我的材料 3 筆")
        for key, (box, _) in olds.items():
            # 自己的可調材料平常開設計器；這一頁的表單直接叫出來，三處選單走同一支。
            page.evaluate("id => openEntry(listing.materials.find(row => row.entry.id === id), false)", key)
            model = page.locator(box).locator('select[name="model"]')
            expect(model).to_have_value("miki")
            expect(model.locator("option:checked")).to_have_text("三木纖維經驗式")
            _saved(page)
            assert _materials(tmp_path)[key] == before[key]
            model.select_option("komatsu")
            assert model.evaluate(codes) == menu
            _saved(page)
            assert '"miki"' not in json.dumps(_materials(tmp_path)[key])
        assert watched.page_errors == []
