"""拖框時的鏡像預覽跟放開後的結果要對得上（#1468 補審 #1275 第 4、5、8 條；搬框、拉把手那兩題是 #1468 分區線審查 L1）。

房間取自 zone-naming-sample（考卷自編），前牆 yL 寬 5.2、高 3.15，喇叭與座位對齊在軸上。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_edit import CutBox
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import reveal
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_elevation_browser import _drag, _ready_pixel
from tests.engine.test_gui_input_clear_undo_browser import _until_held
from tests.engine.test_gui_zone_mirror_draw_browser import END, FIRST, FRONT, H, SECOND, START, W, _drawn, _room
from tests.engine.test_gui_zone_mirror_refused_browser import RIGHT_END, RIGHT_START, _top
from tests.engine._input_step import in_step


def test_a_verdict_that_arrives_mid_drag_still_brings_the_mirror_preview(tmp_path: Path, browser: Browser) -> None:
    """第 5 條：上一個改動的限制判決還在路上就開始拖，拖到越界處停住；判決回來後不再動滑鼠，也要問一次預覽、畫出「放不下」。
    修前沒有最新的對稱軸就直接返回、不記落點，判決回來也不補問，要再動一下滑鼠才有。"""
    with _room(tmp_path, browser) as page:
        _top(page)
        pixel = _ready_pixel(page, W, H)
        held: list[Route] = []
        checks: list[str] = []
        page.on("request", lambda request: checks.append(request.url) if request.url.endswith("/api/zone-mirror-check") else None)
        page.route("**/api/zone-limits", lambda route: held.append(route))
        with page.expect_request("**/api/zone-limits"):
            page.evaluate("void refreshZoneLimits()")
        page.wait_for_function("!zoneLimitsFresh()")
        page.mouse.move(*pixel(RIGHT_START))
        page.mouse.down()
        page.mouse.move(*pixel(RIGHT_END), steps=6)
        assert len(held) == 1 and checks == []
        page.unroute("**/api/zone-limits")
        held[0].continue_()
        page.wait_for_function("zoneLimitsFresh()")
        expect(page.locator(".mirror-preview")).to_contain_text("放不下")
        assert len(checks) == 1
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()



def test_a_verdict_marked_stale_but_not_yet_asked_again_still_brings_the_preview(tmp_path: Path, browser: Browser) -> None:
    """第 5 條的另一個空檔：切完一塊先標「之前的判決不算」、過一下才重問（applyCut 先畫後問）。拖著停住時新的一次還沒出去，
    之後出去、回來，滑鼠沒動也要補問預覽。"""
    with _room(tmp_path, browser) as page:
        _top(page)
        pixel = _ready_pixel(page, W, H)
        page.evaluate("staleZoneLimits()")
        page.mouse.move(*pixel(RIGHT_START))
        page.mouse.down()
        page.mouse.move(*pixel(RIGHT_END), steps=6)
        assert page.locator(".mirror-preview").count() == 0
        page.evaluate("void refreshZoneLimits()")
        page.wait_for_function("zoneLimitsFresh()")
        expect(page.locator(".mirror-preview")).to_contain_text("放不下")
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()

def test_a_centred_box_over_another_box_is_refused_while_dragging(tmp_path: Path, browser: Browser) -> None:
    """第 8 條：牆上已有一塊 2.0～2.9 × 1～2 的框，在空白處畫一塊對稱軸（2.45）正中的 1.75～3.15 × 0～2.5，自己對稱、
    沒有鏡像要畫，但跟那一塊重疊。拖著時就要問一次預覽、講放開後不會切；修前置中的框整個不問，放開才報重疊。
    自己對稱不畫鏡像虛線框。"""
    block = CutBox(id="block", u_m=(2.0, 2.9), v_m=(1.0, 2.0))
    with _room(tmp_path, browser, (block,)) as page:
        _top(page)
        checks: list[str] = []
        page.on("request", lambda request: checks.append(request.url) if request.url.endswith("/api/zone-mirror-check") else None)
        notes: list[str] = []

        def during() -> None:
            expect(in_step(page, "#elevation-note")).to_contain_text("放開後不會切")
            notes.append(in_step(page, "#elevation-note").inner_text())
            assert page.locator(".mirror-preview rect").count() == 0

        _drag(page, W, H, (1.75, 0.02), (3.15, 2.5), ok=False, during=during)
        assert len(checks) >= 1 and "重疊" in notes[0], (checks, notes)
        assert set(_drawn(page)) == {"block"}


def test_a_measured_draft_on_this_wall_is_named_while_dragging(tmp_path: Path, browser: Browser) -> None:
    """第 4 條：正在畫的這一面開著實測阻抗草稿（還沒套用），放開時不切、只講先套用或取消。拖著時就要講同一件事，
    不能說「放開後，另一邊跟著出現」；修前預覽只擋對面那一面的草稿，這一面照樣問伺服器、照樣承諾會畫。"""
    with _room(tmp_path, browser) as page:
        reveal(page, f"#material-kind-{FRONT}").select_option("measured_impedance")
        expect(page.locator(f"#measured-draft-{FRONT}")).to_be_visible()
        _top(page)
        pixel = _ready_pixel(page, W, H)
        cuts: list[str] = []
        page.on("request", lambda request: cuts.append(request.url) if request.url.endswith("/api/zone-cut") else None)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        note = in_step(page, "#elevation-note")
        expect(note).to_contain_text("實測阻抗草稿")
        dragging = note.inner_text()
        assert dragging.startswith("放開後不會切") and "跟著出現" not in dragging, dragging
        assert page.locator(".mirror-preview rect").count() == 0
        page.mouse.up()
        expect(note).to_contain_text("先套用或取消，再切這一面")
        assert cuts == [] and set(_drawn(page)) == set()


def _limits_in_flight(page: Page) -> tuple[list[Route], list[str]]:
    """扣住下一次限制檢查（/api/zone-limits）、讓判決變成「在路上」，回（扣住的請求, 之後出去的鏡像預覽請求）。"""
    held: list[Route] = []
    checks: list[str] = []
    page.on("request", lambda request: checks.append(request.url) if request.url.endswith("/api/zone-mirror-check") else None)
    page.route("**/api/zone-limits", lambda route: held.append(route))
    with page.expect_request("**/api/zone-limits"):
        page.evaluate("void refreshZoneLimits()")
    page.wait_for_function("!zoneLimitsFresh()")
    _until_held(page, held, "限制檢查應該還在路上")
    return held, checks


def _verdict_arrives(page: Page, held: list[Route], checks: list[str]) -> None:
    """拖著停住、還沒問過預覽；放行扣住的那一次，判決新鮮後滑鼠不動也要補問一次，畫出「跟著出現」的鏡像框。"""
    expect(page.locator(".mirror-preview")).to_have_count(0)
    assert len(held) == 1 and checks == []
    page.unroute("**/api/zone-limits")
    held[0].continue_()
    page.wait_for_function("zoneLimitsFresh()")
    expect(page.locator(".mirror-preview")).to_contain_text("跟著出現")
    assert len(checks) == 1


def test_a_verdict_that_arrives_while_moving_a_paired_box_still_brings_the_mirror_preview(tmp_path: Path, browser: Browser) -> None:
    """L1 搬框：z1、z2 互為鏡像；限制判決在路上時按住 z1 往右搬 0.2 公尺停住。修前搬框只在 followsEdit 成立才交預覽，
    判決在路上 followsEdit 不成立，判決回來也不補問；要照畫新框那樣記下落點，判決回來看這一塊還跟著另一邊才問。"""
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        _top(page)
        pixel = _ready_pixel(page, W, H)
        held, checks = _limits_in_flight(page)
        page.mouse.move(*pixel((0.95, 0.9)))
        page.mouse.down()
        page.mouse.move(*pixel((1.15, 0.9)), steps=6)
        _verdict_arrives(page, held, checks)
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()


def test_a_verdict_that_arrives_while_resizing_a_paired_box_still_brings_the_mirror_preview(tmp_path: Path, browser: Browser) -> None:
    """L1 拉把手：選 z1，限制判決在路上時拉右上角的把手到 (1.6, 2.0) 停住；判決回來、滑鼠不動，也要補問一次預覽。"""
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        _top(page)
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        handle = page.locator(".mirror-resize")
        expect(handle).to_have_count(1)
        pixel = _ready_pixel(page, W, H)
        held, checks = _limits_in_flight(page)
        handle.hover()
        page.mouse.down()
        page.mouse.move(*pixel((1.6, 2.0)), steps=6)
        _verdict_arrives(page, held, checks)
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()
