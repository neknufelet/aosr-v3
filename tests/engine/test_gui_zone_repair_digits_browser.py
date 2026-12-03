"""鏡像放不下時給的修法，照畫面上寫的數字打回去要切得出兩塊（#1468 補審 #1275 第 2 條）。

房間取自 zone-naming-sample（考卷自編），兩支喇叭與聽音點整組往右挪 0.4 mm，對稱軸不落在整毫米上。在右邊拖一塊貼右牆、
離軸 0.15 的框：鏡像超出左牆，修法是「靠右牆那一邊往內收」，收多少帶到 0.1 mm。修前畫面只寫到 3 位小數（四捨五入到
毫米），照寫的寬度打進去，鏡像差零點幾毫米：不是又超出牆面就是在牆邊留一條窄條，兩邊照樣只切得出一邊。"""
from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _cut_by, _drag, _open_scheme, _write
from tests.engine.test_gui_zone_mirror_draw_browser import FRONT, H, NAME, W, _drawn, _matches_mirror
from tests.engine.test_gui_zone_mirror_refused_browser import RIGHT_END, RIGHT_START
from tests.engine.test_gui_zone_symmetry_browser import _settled

SHIFT_M = 0.0004  # 整組往右挪 0.4 mm：軸不在整毫米上
Doc = dict[str, object]


@contextmanager
def _room(tmp_path: Path, browser: Browser) -> Iterator[Page]:
    doc = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])
    for face in walls:
        walls[face] = [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0}}]
    for speaker in cast(dict[str, dict[str, float]], doc["speakers"]).values():
        speaker["x"] += SHIFT_M
    for point in cast(dict[str, list[Doc]], doc["receiver_set"])["points"]:
        cast(list[float], point["position_m"])[0] += SHIFT_M
    _write(tmp_path, doc)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        in_step(page, f"#elevation-wall-{FRONT}").click()
        _settled(page)
        yield page
        assert not watched.page_errors


def test_typing_the_shown_repair_width_cuts_both_sides(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        _drag(page, W, H, (2.6, 0.02), RIGHT_END)
        _settled(page)
        reason = in_step(page, "#elevation-note").inner_text()
        shown = re.search(r"改成：離左緣 ([0-9.]+)、寬 ([0-9.]+)", reason)
        assert shown is not None and "往內收" in reason, reason
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-width").fill(shown[2])
        _cut_by(page, "press:Enter")
        _settled(page)
        zones = _drawn(page)
        assert set(zones) == {"z1", "z2"}, (shown[0], zones)
        _matches_mirror(page, FRONT, zones["z1"], zones["z2"])


def test_typing_the_shown_repair_left_edge_cuts_both_sides(tmp_path: Path, browser: Browser) -> None:
    """同一間房，框貼右牆、離軸夠遠：修法是整塊往對稱軸挪，只改離左緣；照畫面寫的離左緣打進去，兩邊都要切得出來。"""
    with _room(tmp_path, browser) as page:
        _drag(page, W, H, RIGHT_START, RIGHT_END)
        _settled(page)
        reason = in_step(page, "#elevation-note").inner_text()
        shown = re.search(r"改成：離左緣 ([0-9.]+)、寬 ([0-9.]+)", reason)
        assert shown is not None and "整塊往對稱軸挪" in reason, reason
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-left").fill(shown[1])
        _cut_by(page, "press:Enter")
        _settled(page)
        zones = _drawn(page)
        assert set(zones) == {"z1", "z2"}, (shown[0], zones)
        _matches_mirror(page, FRONT, zones["z1"], zones["z2"])


_REPAIR_WORDS = """([a0, a1]) => {
  const {wallSize, views} = window.elevationGeometry, {wallBox, repairWords} = window.elevationCut;
  const wall = "yL", [width, height] = wallSize(wall), view = views[wall];
  const before = wallBox(view, width, height, 1, 2, 0, 1, "z1");
  return repairWords(wall, before, {...wallBox(view, width, height, a0, a1, 0, 1, "z1"), action: "考卷"});
}"""


def test_repair_fields_never_show_minus_zero_and_add_up_within_the_edge_tolerance(tmp_path: Path, browser: Browser) -> None:
    """#1468 分區線審查 L3：修法那一句寫在畫面上的左緣、寬（橫向的修法）。
    - 左緣是浮點誤差留下的 -0.000000001：修前寫「離左緣 -0.00」，要寫 0.00。
    - 左緣 1.0000009、右緣 1.5000018（考卷自編）：左緣寫 1.00、寬寫 0.50，各差 0.0000009 都在併邊容差以內，兩格都照抄時右緣
      卻差 0.0000018、超出容差；修前各自取位，要合起來也在容差以內。"""
    from aosr.gui.zone_edit import EDGE_MERGE_TOL

    with _room(tmp_path, browser) as page:
        zero = cast(str, page.evaluate(_REPAIR_WORDS, [-1e-9, 0.5]))
        added = cast(str, page.evaluate(_REPAIR_WORDS, [1.0000009, 1.5000018]))
    shown = re.search(r"改成：離左緣 (-?[0-9.]+)、寬 (-?[0-9.]+)", zero)
    assert shown is not None and shown[1] == "0.00" and shown[2] == "0.50", zero
    shown = re.search(r"改成：離左緣 (-?[0-9.]+)、寬 (-?[0-9.]+)", added)
    assert shown is not None, added
    left, width = float(shown[1]), float(shown[2])
    assert abs(left - 1.0000009) <= EDGE_MERGE_TOL and abs(width - (1.5000018 - 1.0000009)) <= EDGE_MERGE_TOL, added
    assert abs(left + width - 1.5000018) <= EDGE_MERGE_TOL, added
