"""#1703：01 平面圖連拖沙發，第一次的圖面與存檔回覆等第二次放開、重畫完才交給頁面。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page

from tests.engine._input_page_steps import autosave, pick_furniture, wait_autosaved, wait_settled
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_furniture_plan_edit_browser import BOX, SCREEN, _item, _listening_room


# 在送出時就認定第一筆，避免先回來的存檔前檢查也被扣住。兩筆都真的送到伺服器，只有回覆晚交。
HOLD_FIRST = """() => {
    const send = window.fetch.bind(window);
    const gate = new Promise(resolve => { window.releaseFirst = resolve; });
    const first = new Set(['POST /api/plan', 'PUT /api/schemes/furnished']);
    window.heldReplies = [];
    window.fetch = async (path, options) => {
        const key = options?.method + ' ' + path;
        if (!first.delete(key)) return send(path, options);
        const response = await send(path, options);
        window.heldReplies.push(key);
        await gate;
        return response;
    };
}"""


def _drag_sofa(page: Page, start: float, end: float) -> None:
    # 沿房間 x 往後牆拖，抓偏右的一點，避開主位。
    page.mouse.move(*page.evaluate(SCREEN, [start, 2.6]))
    page.mouse.down()
    page.mouse.move(*page.evaluate(SCREEN, [end, 2.6]), steps=4)
    page.mouse.up()


def _saved_forward(path: Path) -> float:
    items = json.loads(path.read_text(encoding="utf-8"))["furniture"]
    return next(float(item["placement"]["forward_m"]) for item in items if item["furniture_id"] == "sofa")


def test_second_drag_survives_late_plan_and_save(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        autosave(page)  # 先存好聆聽模式，下一筆才是第一次拖曳。
        pick_furniture(page, "sofa")
        path = tmp_path / "schemes" / "furnished.json"
        page.evaluate(HOLD_FIRST)
        try:
            _drag_sofa(page, 3.125, 3.425)
            page.wait_for_function("heldReplies.length === 2")
            assert _saved_forward(path) == pytest.approx(-0.225)  # 主位 x 3.2，面向 −x
            assert page.locator("#furniture-sofa-x").input_value() == "3.425"

            _drag_sofa(page, 3.425, 3.925)
            page.wait_for_function("planShownFor.scheme === scheme && planShownFor.revision === editRevision")
            wait_settled(page)
            second = page.locator("#furniture-sofa-x").input_value()
        finally:
            page.evaluate("releaseFirst()")

        # 自動存檔一次只送一份。確認第一筆回來後，第二筆仍有存下來。
        wait_autosaved(page)
        assert second == page.locator("#furniture-sofa-x").input_value() == "3.925"
        assert cast(dict[str, float], _item(page, "sofa")["placement"])["forward_m"] == pytest.approx(-0.725)
        assert _saved_forward(path) == pytest.approx(-0.725)
        x0, x1, _, _ = page.evaluate(BOX, "sofa")
        assert (x0 + x1) / 2 == pytest.approx(3.925)
        _assert_quiet(watched)
