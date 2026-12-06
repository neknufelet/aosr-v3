"""真瀏覽器考 Astra 補審 #1443 第 3 條：04 結果抽屜每一列的「看」是同一個分頁的連結，修前不經過「改的還沒存好」那一問，
沒存的改動直接丟掉。現在同一個分頁離開這一頁的連結都先問。房間是考卷共用的那一份結果（test_gui_browser 的 result），不是真資料。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, open_results, reveal
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_zone_elevation_browser import _open_scheme


def _left_x(tmp_path: Path, name: str) -> float:
    saved = json.loads((tmp_path / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    return float(cast(dict[str, dict[str, float]], saved["speakers"])["left"]["x"])


def test_the_result_list_link_asks_before_leaving_unsaved_edits(tmp_path: Path, browser: Browser,
                                                               result: SchemeResult) -> None:
    _saved(tmp_path, result)
    run_id = "c" * 32
    _bundle(tmp_path, result, run_id)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, result.scheme.scheme_id)
        no_autosave(page)  # 改動留著沒存：考的是離開前那一問
        field = reveal(page, "#speaker-left-x")
        field.fill(str(round(_left_x(tmp_path, result.scheme.scheme_id) + 0.1, 3)))
        field.press("Tab")
        open_results(page)
        here = page.url
        view = page.locator(f'#results-list tr[data-run-id="{run_id}"]').get_by_role("link", name="看")
        view.click()
        expect(page.locator("#leave-edits")).to_be_visible()
        page.get_by_role("button", name="取消").click()
        assert page.url == here
        view.click()
        page.get_by_role("button", name="不存走", exact=True).click()
        page.wait_for_url(f"**/results/{run_id}")
        assert watched.page_errors == []


def test_back_to_input_says_when_the_saved_scheme_is_no_longer_the_computed_one(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 4a 21：結果頁開著，另一個分頁把同名方案換掉了（封存後另建同名、或改過再存）。按「回 01 改方案」時
    先講現在存著的那一份已經不是算這份結果的那一版，不直接帶去新的那一份；沒換掉時伺服器回空的那一句。"""
    from tests.engine.test_gui_browser import RUN_ID, _save
    _saved(tmp_path, result)
    _save(tmp_path, result)
    name = result.scheme.scheme_id
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        expect(page.locator("#content")).to_be_visible()
        assert page.request.get(f"{base}/api/results/{RUN_ID}/scheme-note").json() == {"back_note": ""}
        document = json.loads(result.scheme.model_dump_json())
        document["scene"]["room_m"]["Lx"] += 0.5
        (tmp_path / "schemes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        here = page.url
        page.get_by_role("link", name="回 01 改方案", exact=True).click()
        expect(page.locator("#back-note")).to_be_visible()
        expect(page.locator("#back-note")).to_contain_text(name)
        assert page.url == here
        assert watched.page_errors == []
