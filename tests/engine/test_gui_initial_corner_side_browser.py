"""01 初始材質的斜牆跟哪一面側牆走，照平面的前牆（引擎 ``PlanFrame.box_wall``），不照聆聽者的左右手（Astra 補審第九批
#1135 r2-N2）。

控制組房間（喇叭朝 x0，四面牆 900／2400／1300／5200）把平面前牆設成 y0、切前左角：引擎算這面斜牆跟 xL（2400）走，
修前編輯器照聆聽者左手邊取 y0（1300），列上寫 1300、選「固定阻抗」就把 1300 寫成斜牆自己的材料。考卷自編，不是老闆的房間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.geometry.plan_walls import PlanFrame
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser, result as result
from tests.engine.test_gui_initial_openings_browser import READY

Doc = dict[str, object]
NAME = "corner-side"
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT = {"along_end_m": 1.0, "along_side_m": 1.0}


def _front_left_cut_with_front_y0(result: SchemeResult) -> Scheme:
    document = cast(Doc, json.loads(result.scheme.model_dump_json()))
    document["scheme_id"] = NAME
    scene = cast(Doc, document["scene"])
    scene["plan"] = {"front_wall": "y0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "front_left": CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}
    return Scheme.model_validate(document)


def test_the_slanted_wall_follows_the_side_wall_the_engine_uses(tmp_path: Path, browser: Browser,
                                                                 result: SchemeResult) -> None:
    """抓斜牆照聆聽者左手邊取側牆：列上寫的與按「固定阻抗」寫進去的都要是引擎那一面（xL 2400），不是 y0 1300。"""
    scheme = _front_left_cut_with_front_y0(result)
    side = PlanFrame("y0", scheme.scene.room_m).box_wall("front_left")
    walls = scheme.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None and side == "xL" and walls[side] == 2400.0 and walls["y0"] == 1300.0
    _saved(tmp_path, result.model_copy(update={"scheme": scheme}))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(base + f"/?scheme={NAME}")
        page.wait_for_function(READY)
        target = page.locator("#initial-materials .initial-row").filter(has_text="前左斜牆")
        expect(target.locator(".initial-now")).to_have_text("固定阻抗 2,400")
        target.click()
        page.locator("#initial-materials .initial-pick button:has-text('固定阻抗')").first.click()
        page.wait_for_function("() => !formHasEdits() && !inputBusy")
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")))
        plan = cast(Doc, cast(Doc, stored["scene"])["plan"])
        corners = cast(dict[str, Doc], plan.get("corner_materials") or {})
        assert corners.get("front_left") == {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 2400.0}}, plan
        _assert_quiet(watched)


def test_the_editors_corner_side_table_is_the_engines() -> None:
    """編輯器那張「前牆 → 左右側牆」表逐格等於引擎 PlanFrame.box_wall（兩邊各寫一份，這一題守它們不分家）。"""
    import re
    from aosr.config.paths import config_path
    from aosr.geometry.shoebox import Room
    source = (config_path("material_gradient.toml").parents[2] / "gui" / "static" / "initial_materials.js").read_text(encoding="utf-8")
    found = re.search(r"const CORNER_SIDE = (\{[^}]*\});", source)
    assert found is not None
    table = json.loads(re.sub(r"(\w+):", r'"\1":', found.group(1)))
    room = Room(6.0, 4.0, 3.0)
    assert table == {front: [PlanFrame(front, room).box_wall("front_left"), PlanFrame(front, room).box_wall("front_right")]
                     for front in ("x0", "xL", "y0", "yL")}
