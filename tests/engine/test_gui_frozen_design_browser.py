"""真瀏覽器考算過的方案（Astra 補審 #1443 第 2 條的複查）：伺服器凍結了算過那一份的做法，網頁送回去的是整理過的寫法
（空的面拿掉、補上准用清單），跟檔裡逐字不同。打開之後什麼都沒改，存檔不准被當成改了做法而擋下。
房間是考卷共用的那一份結果（test_gui_browser 的 result），做法檔是考卷自己寫的，不是真資料。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, press_save, wait_settled
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_zone_elevation_browser import _open_scheme


def test_an_unedited_computed_scheme_saves_without_a_conflict(tmp_path: Path, browser: Browser,
                                                              result: SchemeResult) -> None:
    _saved(tmp_path, result)
    _bundle(tmp_path, result, "d" * 32)
    name = result.scheme.scheme_id
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": name, "zones": {"x0": {}}, "left_right_symmetry": "off"}
    (tmp_path / "designs").mkdir(exist_ok=True)
    stored = tmp_path / "designs" / f"{name}.json"
    stored.write_text(json.dumps(design), encoding="utf-8")
    before = stored.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, name)
        no_autosave(page)
        page.wait_for_function("name => finishedNames.has(name)", arg=name)
        press_save(page)
        wait_settled(page)
        expect(page.locator("#messages")).not_to_contain_text("沒存成")
        assert stored.read_bytes() == before
        assert watched.page_errors == []


def test_unedited_computed_rectangular_scheme_without_design_saves_without_conflict(
    tmp_path: Path, browser: Browser, result: SchemeResult,
) -> None:
    """H7 第五輪紅考卷 2（sol 第 5 條）：有已完成結果、沒有設計設定檔的長方形方案，原樣按儲存必須成功（不回 409）。"""
    assert result.scheme.scene.plan is None
    _saved(tmp_path, result)
    _bundle(tmp_path, result, "d" * 32)
    name = result.scheme.scheme_id
    design_path = tmp_path / "designs" / f"{name}.json"
    assert not design_path.exists()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, name)
        no_autosave(page)
        page.wait_for_function("name => finishedNames.has(name)", arg=name)
        press_save(page)
        wait_settled(page)
        expect(page.locator("#messages")).not_to_contain_text("沒存成")
        expect(page.locator("#messages")).not_to_contain_text("不能再改")
        assert watched.console_errors == []
        assert watched.page_errors == []
        assert not design_path.exists()
