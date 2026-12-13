"""#1830 驗收第 2、3 項：已算過的方案點門不另存、不標過期；候選圖上點門不改任何東西。

門向存方案旁邊的側檔（scheme-views/<名字>.json），不進方案檔，所以點門不算表單改動。
房間是考卷自編的那一間（長 7、寬 6、高 3.2；前牆 x0 上有一扇門 z1，離左 0.3、寬 0.9）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser, result as result
from tests.engine.test_gui_door_plan_swing_browser import DOOR_ON_PLAN, _click_door, _room_with_a_door
from tests.engine.test_gui_initial_openings_browser import DOOR, _material
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _write
from tests.engine.test_gui_room_search_late_browser import _job, _row
from tests.engine.test_gui_search_results_late_browser import _answer
from tests.engine.test_gui_archive import _bundle, _saved

Doc = dict[str, object]
SIDE_CAR = "scheme-views"


def _side_car(root: Path) -> Doc | None:
    path = root / SIDE_CAR / f"{ROOM}.json"
    return cast(Doc, json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None


def _door_on_plan(page: Page) -> None:
    show_setup_tab(page, "openings")
    expect(page.locator("#plan-xy g[data-plan-opening]")).to_have_count(1)


def test_a_computed_scheme_keeps_its_name_and_is_not_marked_stale_when_a_door_is_clicked(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    # 控制組結果配上帶門的方案（門那一區的材料是實測阻抗，這一題不跑物理管線，只借結果的殼）。
    room = result.model_copy(update={"scheme": Scheme.model_validate(_room_with_a_door())})
    path = _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    before = path.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_plan(page)
        assert page.evaluate("window.searchShownPlan?.() ?? null") is None
        _click_door(page)
        expect(page.locator("#plan-xy g[data-plan-opening]")).to_have_attribute("data-swing", "in_right")
        page.wait_for_function("!window.doorSwings.busy()")
        page.wait_for_timeout(3000)  # 自動存檔每秒看一次：什麼都沒改就什麼都不存
        assert page.evaluate("openedId") == ROOM
        assert page.evaluate("formHasEdits()") is False
        assert page.evaluate("runEdited") is False
        assert page.evaluate("document.getElementById('result-stale').hidden") is True
        assert sorted(item.name for item in (tmp_path / "schemes").iterdir()) == [f"{ROOM}.json"]
        assert path.read_bytes() == before
        assert _side_car(tmp_path) == {"door_swings": {"x0:z1": "in_right"}}
        page.reload()
        _opened(page, ROOM)
        _door_on_plan(page)
        expect(page.locator("#plan-xy g[data-plan-opening]")).to_have_attribute("data-swing", "in_right")
        _assert_quiet(watched)


def test_clicking_a_door_on_a_candidate_plan_changes_nothing(tmp_path: Path, browser: Browser) -> None:
    path = _write(tmp_path, _room_with_a_door())
    before = path.read_bytes()
    row = _row(9, 7.4, curves=2)
    placed = cast(Doc, row["placed"])
    placed["surface_zones_by_wall"] = {"x0": [{"area": "rectangle", "id": "z1", "u_m": [0.3, 1.2], "v_m": [0.0, 2.1],
                                               "material": _material(DOOR)}]}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": {"rooms": [row], "asked": 150, "budget": 150, "finished": 150,
                                                                "remaining_s": 0, "elapsed_s": 0, "refine": None}}
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        page.wait_for_function("window.searchShownPlan?.() !== null")
        expect(page.locator("#plan-xy g[data-plan-opening][data-door=true]")).to_have_count(1)
        assert page.evaluate(DOOR_ON_PLAN)["swing"] == "in_left"  # 候選圖照預設畫
        _click_door(page)
        page.wait_for_timeout(3000)
        assert page.evaluate(DOOR_ON_PLAN)["swing"] == "in_left"
        assert page.evaluate("initialOpenings.swing('x0', 'z1')") == "in_left"  # 原方案的門向沒動
        assert page.evaluate("openedId") == ROOM
        assert sorted(item.name for item in (tmp_path / "schemes").iterdir()) == [f"{ROOM}.json"]
        assert path.read_bytes() == before
        assert _side_car(tmp_path) is None
        _assert_quiet(watched)
