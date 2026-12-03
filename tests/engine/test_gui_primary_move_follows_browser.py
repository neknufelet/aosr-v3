"""改主位，周圍那幾個點跟著主位平移（審查搜尋 66a84c20：主位單獨改過 x，六點留在舊位置、離主位 1.6 公尺）。

周圍點是量主位附近的，間距不變；單獨改一個周圍點只改那一點；比的是上一次收下的主位，中間打空白不算。
數字都是預設參考房的（考卷自己的範本）：主位 (3.2, 2.0, 1.2)，周圍點離主位 0.1。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import add_furniture, open_example_scheme, reveal
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser

AROUND = ("front", "back", "left", "right", "up", "down")


def _commit(page: Page, field: str, value: str) -> None:
    box = reveal(page, f"#{field}")
    box.fill(value)
    box.blur()


def _value(page: Page, field: str) -> float:
    return float(reveal(page, f"#{field}").input_value())


def _offsets(page: Page) -> dict[str, tuple[float, ...]]:
    main = tuple(_value(page, f"receiver-main-{axis}") for axis in "xyz")
    return {name: tuple(round(_value(page, f"receiver-{name}-{axis}") - main[index], 6)
                        for index, axis in enumerate("xyz")) for name in AROUND}


def test_moving_the_main_seat_carries_the_surrounding_points_along(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        check = page.locator("#check-state")
        expect(check).to_have_attribute("data-kind", "ok")
        before = _offsets(page)
        _commit(page, "receiver-main-x", "4.6")
        _commit(page, "receiver-main-y", "1.8")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _offsets(page) == before
        assert _value(page, "receiver-front-x") == 4.5 and _value(page, "receiver-back-x") == 4.7
        assert _value(page, "receiver-left-y") == 1.7 and _value(page, "receiver-right-y") == 1.9
        # 主位高度改了，上下兩點跟著走。
        _commit(page, "receiver-main-z", "1.1")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-up-z") == 1.2 and _value(page, "receiver-down-z") == 1.0
        _assert_quiet(watched)


def test_editing_one_surrounding_point_moves_only_that_point(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        check = page.locator("#check-state")
        _commit(page, "receiver-front-x", "3.0")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-main-x") == 3.2 and _value(page, "receiver-back-x") == 3.3
        _assert_quiet(watched)


def test_a_blank_main_seat_in_between_does_not_count(tmp_path: Path, browser: Browser) -> None:
    """空白那一下平面圖會回 422（同改房間尺寸那一題），這一題不查主控台。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        check = page.locator("#check-state")
        _commit(page, "receiver-main-x", "")
        expect(check).not_to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-front-x") == 3.1
        _commit(page, "receiver-main-x", "4.2")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-front-x") == 4.1 and _value(page, "receiver-back-x") == 4.3


def test_a_blank_main_seat_survives_a_form_redraw(tmp_path: Path, browser: Browser) -> None:
    """主位 x 只剩空白時勾沙發（伺服器收空白草稿、重畫表單），之後填回主位，周圍點照上一次收下的主位跟著走（審查 #1391 第 1 條）。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        check = page.locator("#check-state")
        _commit(page, "receiver-main-x", " ")
        expect(check).not_to_have_attribute("data-kind", "ok")
        add_furniture(page, "sofa")
        expect(page.locator("#furniture-sofa-fields")).to_be_visible()
        _commit(page, "receiver-main-x", "4.2")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-front-x") == 4.1 and _value(page, "receiver-back-x") == 4.3
        _commit(page, "receiver-main-x", "4.5")
        assert _value(page, "receiver-front-x") == 4.4 and _value(page, "receiver-back-x") == 4.6


def test_pushing_the_seat_against_the_wall_and_back_refreshes_the_summary(tmp_path: Path, browser: Browser) -> None:
    """主位推到 5.95（後點跟著出房間），再拉回 4.2：右欄主位那一行照挪好的座標寫，不停在「還沒填完」（審查 #1391 第 2 條）。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        check = page.locator("#check-state")
        _commit(page, "receiver-main-x", "5.95")
        expect(check).not_to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-back-x") == 6.05
        _commit(page, "receiver-main-x", "4.2")
        expect(check).to_have_attribute("data-kind", "ok")
        assert _value(page, "receiver-back-x") == 4.3
        expect(page.locator("#fact-primary-text")).not_to_have_text("還沒填完")
        expect(page.locator("#fact-primary-text")).to_contain_text("4.2")


def test_a_huge_typo_then_the_old_value_keeps_the_spacing_and_layout(tmp_path: Path, browser: Browser) -> None:
    """主位 x 誤打 1e16 再改回 3.2：六點回到原位；主位改成 4.0000000005 時周圍點對主位的位移逐位照舊（審查 #1391 第 3、4 條）。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        before = _offsets(page)
        _commit(page, "receiver-main-x", "1e16")
        _commit(page, "receiver-main-x", "3.2")
        assert _offsets(page) == before
        assert _value(page, "receiver-front-x") == 3.1 and _value(page, "receiver-back-x") == 3.3
        _commit(page, "receiver-main-x", "4.0000000005")
        exact = page.evaluate("""() => fieldSeats().receiver_set.points.map(point => [point.receiver_id, point.position_m[0]])""")
        main = dict(exact)["main"]
        assert dict(exact)["left"] == main and dict(exact)["up"] == main
