"""#1468 N-03：材料庫檔裡已經有一筆帶構造預設對應的使用者可最佳化材料（修前網頁存得進去、或手改進去的）時，畫面上不會卡死。
材料頁列得出它、點得開；照拒收句教的兩條路都走得通：設計器打開直接儲存一次（存回前丟掉這兩格，不留要手動改檔的步驟），
或清單上「複製去改」存成新材料（複本不帶這兩格）、再刪掉舊的；修好後第三階段接得成家族。材料是考卷自編的（設計器考卷的試織棉樣，加上兩格）。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.materials.library import SCHEMA_VERSION, OptimizableEntry, load_user_library
from aosr.materials.search_library import MaterialsRefused, with_user_materials
from tests.engine._construction_gui_server import real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_material_designer_browser import _list_row, _save, _tuning_sample

NAME = "試織棉樣"
LINKS = {"preset_members": ["glass_wool_48k_50mm"], "template_preset": "glass_wool_48k_50mm"}


def _write_legacy(folder: Path) -> Path:
    library = folder / "materials.json"
    legacy = _tuning_sample() | LINKS
    library.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "materials": [legacy]}, ensure_ascii=False), encoding="utf-8")
    return library


def _mine(page: Page, base: str) -> dict[str, dict[str, object]]:
    rows = cast(list[dict[str, object]], page.request.get(f"{base}/api/materials").json()["materials"])
    entries = [cast(dict[str, object], row["entry"]) for row in rows if not row["builtin"]]
    return {cast(str, entry["label"]): entry for entry in entries}


def test_a_legacy_entry_with_preset_links_opens_and_is_fixed_by_copy_then_delete(tmp_path: Path, browser: Browser) -> None:
    library = _write_legacy(tmp_path)
    search = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    with pytest.raises(MaterialsRefused):
        with_user_materials(search, presets, load_user_library(library))
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        # ① 材料頁列得出、點得開（可最佳化材料點名字進設計器）。
        row = _list_row(page, base, "optimizable", NAME)
        expect(row).to_be_visible()
        row.locator(".open").click()
        expect(page.locator("#name")).to_have_value(NAME)
        expect(page.locator("#name")).to_be_editable()
        # ② 清單上「複製去改」存成新材料：複本不帶這兩格。
        _list_row(page, base, "optimizable", NAME).get_by_role("button", name="複製去改").click()
        expect(page.locator("#name")).to_have_value(NAME + "（複本）")
        _save(page, "最佳化材料")
        copy = _mine(page, base)[NAME + "（複本）"]
        assert (copy["kind"], copy["preset_members"], copy["template_preset"]) == ("optimizable", [], None)
        # 再刪掉舊的那一筆。
        row = _list_row(page, base, "optimizable", NAME)
        page.once("dialog", lambda dialog: dialog.accept())
        row.get_by_role("button", name="刪除", exact=True).click()
        expect(page.locator("#list-state")).to_contain_text(f"已刪除「{NAME}」")
        assert list(_mine(page, base)) == [NAME + "（複本）"]
        assert (watched.page_errors, watched.console_errors) == ([], [])
    # ③ 修好後第三階段接得成家族。
    chosen = with_user_materials(search, presets, load_user_library(library))
    assert chosen.settings.family[-1].id == copy["id"]


def test_a_legacy_entry_with_preset_links_is_fixed_by_saving_it_once_in_the_designer(tmp_path: Path, browser: Browser) -> None:
    """設計器打開舊筆、什麼都不改直接存：存檔請求成功、檔裡那一筆只少了這兩格（其他欄位照舊）、第三階段接得成家族。"""
    library = _write_legacy(tmp_path)
    search = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    with pytest.raises(MaterialsRefused):
        with_user_materials(search, presets, load_user_library(library))
    with real_server(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        _list_row(page, base, "optimizable", NAME).locator(".open").click()
        expect(page.locator("#name")).to_have_value(NAME)
        with page.expect_response(lambda r: r.request.method == "PUT") as sent:
            page.get_by_role("button", name="儲存", exact=True).click()
        assert sent.value.ok, sent.value.text()
        expect(page.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
        assert (watched.page_errors, watched.console_errors) == ([], [])
    stored, = load_user_library(library)
    assert isinstance(stored, OptimizableEntry)
    assert (stored.preset_members, stored.template_preset) == ((), None)
    assert stored == OptimizableEntry.model_validate(_tuning_sample())
    assert with_user_materials(search, presets, (stored,)).settings.family[-1].id == stored.id
