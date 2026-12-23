"""比較頁 A、B 兩邊各自的重算鈕（審查 4a 25）：兩邊先後按，晚回的那一邊不准蓋掉另一邊的結果。

比較 API 與重算 API 都由考卷攔下來回假的回覆（兩份都要再計算完整數據的拒收頁），伺服器上不放任何結果檔。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_compare_browser import A_ID, B_ID

ENGLISH = "Expecting value: line 1 column 1 (char 0)"


def test_each_side_keeps_its_own_rerun_outcome(tmp_path: Path, browser: Browser) -> None:
    """A 的重算被拒（伺服器回英文原因：主畫面一句白話、原文收進「這次計算的技術細節」），再按 B、B 開始重算：
    A 那一句白話與它的技術細節都要還在，B 的「已開始計算完整數據」也看得到。修前兩邊共用同一格，B 一回來就把 A 的蓋掉。"""
    rejection = {"problems": ["物理計算的程式或設定不同"],
                 "rerun_urls": {"a": f"/api/results/{A_ID}/rerun", "b": f"/api/results/{B_ID}/rerun"},
                 "outdated_sides": ["a", "b"], "outdated_schemes": {"a": "甲", "b": "乙"}}
    replies = {A_ID: (400, {"error": ENGLISH}), B_ID: (200, {"run_id": "started"})}

    def rerun(route: Route) -> None:
        status, reply = replies[route.request.url.split("/")[-2]]
        route.fulfill(status=status, content_type="application/json", body=json.dumps(reply))

    with _serve(tmp_path) as base, _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
        page = watched.page
        page.route(f"**/api/compare/{A_ID}/{B_ID}", lambda route: route.fulfill(
            status=409, content_type="application/json", body=json.dumps(rejection)))
        page.route("**/api/results/*/rerun", rerun)
        page.reload(wait_until="networkidle")
        state = page.locator("#rerun-state")
        page.get_by_role("button", name="用現在的程式計算 A 這一份的完整數據").click()
        expect(state).to_contain_text("這份結果檔讀不了")
        page.get_by_role("button", name="用現在的程式計算 B 這一份的完整數據").click()
        expect(state).to_contain_text("已開始計算完整數據")
        expect(state).to_contain_text("這份結果檔讀不了")
        assert ENGLISH in (page.locator("#rerun-detail details.technical").text_content() or "")
        assert watched.page_errors == []
