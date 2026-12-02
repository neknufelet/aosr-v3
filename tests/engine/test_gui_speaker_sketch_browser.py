"""01 喇叭（#1342 設計稿 IA01）真網頁：類型、擺法兩排一按就換，箱子正面與側面小圖的寬、深、高與箱底離地照方案的數字。

方案是 _speaker_setup_cases 手寫的（書架放腳架、喇叭高 1.2 m）；答案照考卷自己讀的方案算。"""
from __future__ import annotations

from typing import cast

from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine import _speaker_setup_cases as speaker_cases
from tests.engine._input_step import reveal_carriers
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _write


def _cm(metres: float) -> str:
    return f"{round(metres * 1000) / 10:g}"


def test_sketch_shows_the_cabinet_and_the_kind_buttons_switch_the_speaker(tmp_path: Path, browser: Browser) -> None:
    document = speaker_cases.document("floor")
    document["scheme_id"] = ROOM
    _write(tmp_path, document)
    cabinet = cast(dict[str, float], cast(dict[str, object], document["speaker_setup"])["cabinet"])
    z = cast(float, cast(dict[str, dict[str, object]], document["speakers"])["left"]["z"])
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        reveal_carriers(page)  # 01 不露喇叭（老闆 12-01 搬到 02）；這一塊仍收在 01 帶著方案的喇叭欄，打開來核它自己
        sketch = page.locator("#speaker-sketch")
        expect(sketch).to_be_visible()
        for part, key in (("width", "width_m"), ("depth", "depth_m"), ("height", "height_m")):
            expect(sketch.locator(f'[data-dim="{part}"]')).to_have_text(_cm(cabinet[key]))
        expect(sketch.locator('[data-part="bottom"]')).to_have_text("落地")
        kind = sketch.get_by_role("group", name="喇叭類型")
        expect(kind.locator('[data-value="floorstanding"]')).to_have_attribute("aria-pressed", "true")
        expect(sketch.get_by_role("group", name="喇叭擺法")).to_have_count(0)  # 落地只有一種擺法
        kind.locator('[data-value="bookshelf"]').click()
        expect(kind.locator('[data-value="bookshelf"]')).to_have_attribute("aria-pressed", "true")
        mount = sketch.get_by_role("group", name="喇叭擺法")
        expect(mount.locator('[data-value="stand"]')).to_have_attribute("aria-pressed", "true")
        expect(mount.locator('[data-value="desk"]')).to_be_disabled()  # 沒有前方桌面
        shelf = cast(dict[str, float], page.evaluate("scheme.speaker_setup.cabinet"))
        expect(sketch.locator('[data-dim="height"]')).to_have_text(_cm(shelf["height_m"]))
        bottom = z - shelf["acoustic_center_above_bottom_m"]  # 換類型保留原高度
        expect(sketch.locator('[data-part="bottom"]')).to_have_text(f"腳架，箱底離地 {_cm(bottom)} cm")
        _assert_quiet(watched)
