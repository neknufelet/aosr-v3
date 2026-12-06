"""01 初始材質一面一列（含切角斜牆）在算過的房間正自動另存成「-2」時換一筆（Astra 審 01 只放空間第 3 條）：
修前換的那一份在等自動存檔之前就抄好（名字還是原名），存好後表單被切回原名，之後的存檔被拒、換的那一下存不進新的那一份。
方案是控制組房間改名：換牆那一題前牆一扇門，換斜牆那一題後左角切一刀（考卷自編，不是老闆的房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import reveal
from tests.engine._input_step import in_step
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser, result as result
from tests.engine.test_gui_initial_openings_browser import COMPUTED, READY, _computed_with_a_door

Doc = dict[str, object]
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT = {"along_end_m": 1.0, "along_side_m": 1.0}


def _with_a_cut_corner(result: SchemeResult) -> SchemeResult:
    """控制組房間改名、後左角切一刀（不放門：這一題只看自動存檔，門窗跟它無關）。"""
    document = cast(Doc, json.loads(result.scheme.model_dump_json()))
    document["scheme_id"] = COMPUTED
    scene = cast(Doc, document["scene"])
    scene["plan"] = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "front_left": NO_CUT, "front_right": NO_CUT, "back_left": CUT, "back_right": NO_CUT}
    return result.model_copy(update={"scheme": Scheme.model_validate(document)})


@pytest.mark.parametrize("row,button", [("左牆", "button[aria-pressed=false]"), ("後左斜牆", "button:has-text('固定阻抗')")])
def test_a_material_picked_while_a_computed_room_autosaves_as_a_copy_stays_on_the_copy(
        tmp_path: Path, browser: Browser, result: SchemeResult, row: str, button: str) -> None:
    computed = _with_a_cut_corner(result) if row.endswith("斜牆") else _computed_with_a_door(result)
    original = _saved(tmp_path, computed).read_text(encoding="utf-8")
    _bundle(tmp_path, computed, "1" * 32)
    copy = f"{COMPUTED}-2"
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(base + f"/?scheme={COMPUTED}")
        page.wait_for_function(READY)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        target = in_step(page, "#initial-materials .initial-row").filter(has_text=row)
        group = cast(str, target.get_attribute("data-group"))
        target.click()
        choice = page.locator(f"#initial-materials .initial-pick {button}").first
        expect(choice).to_be_visible()
        held: list[Route] = []
        page.route(f"**/api/schemes/{copy}", lambda route: held.append(route)
                   if route.request.method == "PUT" and not held else route.continue_())
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "改了喇叭位置沒有自動存成新的一份"
        choice.click()
        held[0].continue_()
        page.wait_for_function(READY)
        expect(page.locator("#save-id")).to_have_value(copy)
        page.wait_for_function("name => !formHasEdits() && openedId === name", arg=copy)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{copy}.json").read_text(encoding="utf-8")))
        scene = cast(Doc, stored["scene"])
        before = cast(Doc, json.loads(original)["scene"])
        if group == "back_left":
            corners = cast(Doc, cast(Doc, scene["plan"]).get("corner_materials") or {})
            assert "back_left" in corners, scene["plan"]
        else:
            walls = cast(dict[str, object], scene["surface_zones_by_wall"])
            assert walls[group] != cast(dict[str, object], before["surface_zones_by_wall"])[group]
        assert (tmp_path / "schemes" / f"{COMPUTED}.json").read_text(encoding="utf-8") == original
        _assert_quiet(watched)
