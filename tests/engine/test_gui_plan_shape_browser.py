"""01「多角形」：六個切角格寫進方案，平面圖走現有 /api/plan 重畫。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import show_view
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write


def _check_fields(page: Page) -> None:
    for key in ("side-front", "side-back", "front-end", "front-side", "back-end", "back-side"):
        for end in ("min", "max"):
            expect(page.locator(f"#plan-{key}-{end}")).to_have_attribute("step", "0.1")
    assert page.evaluate("window.planRanges()") == {}


def test_plan_shape_saves_symmetric_back_corners_and_box_clears_plan(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        box, polygon = page.locator("#room-box"), page.locator("#room-plan")
        expect(box).to_have_attribute("aria-pressed", "true")
        expect(polygon).to_have_text("多角形")
        expect(polygon).to_be_enabled()

        polygon.click()
        expect(polygon).to_have_attribute("aria-pressed", "true")
        expect(box).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#room-upload")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#fact-room")).to_be_visible()
        expect(page.locator("#plan-shape")).to_be_visible()
        expect(page.locator("#plan-shape .plan-shape-row")).to_have_count(6)
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_attribute("points", re.compile(r"^\S+ \S+ \S+ \S+$"))
        expect(page.locator("#room-model-setup")).to_be_hidden()
        expect(page.locator("body")).not_to_have_attribute("data-custom-room", "")
        page.locator("#room-upload").click()
        expect(page.locator("body")).to_have_attribute("data-custom-room", "")
        expect(page.locator("#fact-room")).to_be_hidden()
        polygon.click()
        expect(polygon).to_have_attribute("aria-pressed", "true")
        expect(page.locator("body")).not_to_have_attribute("data-custom-room", "")
        expect(page.locator("#fact-room")).to_be_visible()
        expect(page.locator("#plan-shape")).to_be_visible()
        _check_fields(page)

        for key in ("back-end", "back-side"):
            page.locator(f"#plan-{key}-min").fill("1.0")
            page.locator(f"#plan-{key}-max").fill("1.0")
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_attribute(
            "points", re.compile(r"^\S+ \S+ \S+ \S+ \S+ \S+$"))
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        plan = cast(dict[str, object], cast(dict[str, object], stored["scene"])["plan"])
        assert plan["front_wall"] == "x0"
        assert plan["back_left"] == {"along_end_m": 1.0, "along_side_m": 1.0}
        assert plan["back_right"] == {"along_end_m": 1.0, "along_side_m": 1.0}
        page.locator("#plan-back-side-min").fill("0.5")
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1.0}}

        box.click()
        expect(box).to_have_attribute("aria-pressed", "true")
        expect(polygon).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#plan-shape")).to_be_hidden()
        assert page.evaluate("scheme.scene.plan ?? null") is None
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert "plan" not in cast(dict[str, object], stored["scene"])
        _assert_quiet(watched)
