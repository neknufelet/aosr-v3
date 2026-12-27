"""分區總覽裡要跟舊流程最佳化材料頁對照的那幾題（#2208）：從 test_gui_zone_overview_browser.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._input_step import in_step
from tests.engine._zone_tally_room import CASES, folded_numbers
from tests.engine._zone_tally_room import NAME as TALLY_NAME
from tests.engine.test_gui_browser import _open, _serve
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_overview_browser import (
    _BADGES,
    _MAP_ZONES,
    _PAGE_ZONES,
    _SHOWN,
    _SIZE_ROWS,
    _answer,
    _check_class_counts,
    _check_no_total_before_the_first_answer,
    _check_replaced_openings,
    _check_symmetry_change_waits_for_the_answer,
    _check_unconfirmed,
    _listed,
    _listed_answer,
    _open_direct,
    _split_ceiling,
)


def test_the_zone_page_and_the_material_page_show_the_same_34_zones(tmp_path: Path, browser: Browser) -> None:
    """#2088：合成切角房 8 面 34 區。03 圖上、03 右欄「照牆面」、最佳化材料頁的圖，每一區的號碼與分類都跟手寫的答案一樣
    （兩個斜牆 B-1、F-1 也在）。開頁第一次限制檢查還沒回來、回 503 時不報全房幾區（R1，同一頁接著考，省一次開頁）。"""
    case = CASES["eight-faces"]()
    case.write(tmp_path)
    answer = _answer(case)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _check_no_total_before_the_first_answer(page, base, case)
        assert all("503" in text for text in watched.console_errors), watched.console_errors  # 只有上面故意弄壞的那幾次
        watched.console_errors.clear()
        expect(page.locator("#zone-result-still")).to_have_text(re.compile(r"^初始材質 \d+ 區：.+"))
        assert page.evaluate(_PAGE_ZONES) == answer
        drawn = {name: "keep" if shown == "still" else shown for name, shown in cast(dict[str, str], page.evaluate(_SHOWN)).items()}
        assert drawn == {name: kind for name, (_, kind) in answer.items()}
        rows = cast(list[list[str]], page.evaluate(_SIZE_ROWS))
        assert len(rows) == 34 and _listed(rows) == _listed_answer(answer)
        assert all(re.fullmatch(r"\d+\.\d\d × \d+\.\d\d", row[3]) for row in rows), rows
        _check_class_counts(page, answer)
        # R1：斜牆讀不出來的草稿（同一角又寫整面一種材質、又寫分區），伺服器不給分類：講無法確認與原因，不拿剩下的六面報全房；改好就回來。
        page.evaluate("""() => { const plan = scheme.scene.plan;
            plan.corner_materials = {front_right: {material: plan.corner_zones.front_right[0].material}}; refreshZoneLimits(); }""")
        wait_settled(page)
        _check_unconfirmed(page, case, "無法確認")
        expect(page.locator("#zone-result-search")).to_contain_text("斜牆的切角或分區讀不出來")
        page.evaluate("() => { delete scheme.scene.plan.corner_materials; refreshZoneLimits(); }")
        wait_settled(page)
        _check_class_counts(page, answer)
        page.goto(f"{base}/gradient?scheme={TALLY_NAME}")
        expect(page.locator(".zm-map")).to_be_visible()
        assert page.evaluate(_MAP_ZONES) == answer
        expect(page.locator(".zm-map .zm-face")).to_have_count(8)
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_zone_page_follows_the_servers_class_and_label(tmp_path: Path, browser: Browser) -> None:
    """#2088：會走到不同規則的房，03 每一區都跟手寫的答案一樣；伺服器那一份在的時候號碼與分類都照它（把它改掉一區，
    畫面兩樣一起改）。最佳化材料頁的圖也是同一份答案。看不出原牆的那一間在下一題；七間全比在 test_gui_zone_tally。"""
    cases = {name: CASES[name]().named(f"tally-{name}") for name in ("four-corners", "swapped-openings", "known-original")}
    for case in cases.values():
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for name, case in cases.items():
            _open_direct(page, base, case.name)
            wait_settled(page)
            assert page.evaluate(_PAGE_ZONES) == _answer(case), name
            page.evaluate("() => { zoneLimits.zone_tally.floor = {whole_wall: {label: 'Z-9', kind: 'fixed'}}; renderZoneOverview(); }")
            changed = cast(dict[str, list[str]], page.evaluate(_PAGE_ZONES))
            assert changed["floor/whole_wall"] == ["Z-9", "fixed"], f"{name}：伺服器那一份在的時候要照它"
        for name, case in cases.items():
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            assert page.evaluate(_MAP_ZONES) == _answer(case), f"{name}：最佳化材料頁"
            if name == "swapped-openings":
                _check_replaced_openings(page)
        assert watched.page_errors == [] and watched.console_errors == []


def test_no_total_is_reported_until_the_server_has_answered(tmp_path: Path, browser: Browser) -> None:
    """#2088 R1：開頁第一次限制檢查還在路上、或回 503 時，斜牆還列不出來、原牆也沒判過：畫面寫檢查中／無法確認，不報全房幾區，
    沒判過的不寫成初始材質，可是照樣選得到區、改得了。重問成功就回到完整答案。兩間共用一個伺服器與一頁：看不出原牆的
    （另考改左右對稱之後等判決那一下，R2）、六個數字的切角舊方案；八面 34 區那一間接在 34 區那一題前面。"""
    cases = {"unknown": CASES["unknown-original"]().named("held-unknown"), "folded": folded_numbers(chamfered=True).named("held-folded")}
    for case in cases.values():
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for name, case in cases.items():
            _check_no_total_before_the_first_answer(page, base, case)
            answer = _answer(case)
            assert page.evaluate(_PAGE_ZONES) == answer, name
            rows = cast(list[list[str]], page.evaluate(_SIZE_ROWS))
            assert len(rows) == len(answer) and _listed(rows) == _listed_answer(answer), name
            expect(page.locator("#zone-result-still")).to_have_text(re.compile(r"^初始材質 \d+ 區：.+"))
            if name == "unknown":
                _check_symmetry_change_waits_for_the_answer(page, case)
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            assert page.evaluate(_MAP_ZONES) == answer, f"{name}：最佳化材料頁"
        assert watched.page_errors == []


def test_nearly_level_ceiling_zones_keep_one_label_on_both_pages(tmp_path: Path, browser: Browser) -> None:
    """#2088 R1：左右兩塊的邊差 1 微米（剛好落在同一條邊的容差上）時，03 右欄「照牆面」、03 切區那張圖、最佳化材料頁的圖叫同一個號碼、同一類。
    容差與切法不動：差 0、差 1 微米算同一條邊（左邊先），差 2 微米右邊先。"""
    level = {"ceiling/L0": ["F-1", "keep"], "ceiling/R0": ["F-2", "keep"], "ceiling/L1": ["F-3", "search"], "ceiling/R1": ["F-4", "keep"]}
    apart = level | {"ceiling/R1": ["F-3", "keep"], "ceiling/L1": ["F-4", "search"]}
    cases = [(_split_ceiling(split).named(f"ceiling-{index}"), answer)
             for index, (split, answer) in enumerate([(1.0, level), (1.000001, level), (1.000002, apart)])]
    for case, _ in cases:
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for case, answer in cases:
            _open_direct(page, base, case.name)
            wait_settled(page)
            page.locator("#zone-list-by-wall").click()
            rows = [row for row in cast(list[list[str]], page.evaluate(_SIZE_ROWS)) if row[0].startswith("ceiling/")]
            assert [(row[0], row[1]) for row in rows] == [(name, label) for name, (label, _) in
                                                          sorted(answer.items(), key=lambda item: item[1][0])] and _listed(rows) == _listed_answer(answer), f"{case.name}：03 右欄照牆面"
            in_step(page, "#elevation-wall-ceiling").click()
            assert page.evaluate(_BADGES) == {name.split("/")[1]: int(label.split("-")[1]) for name, (label, _) in answer.items()}, (
                f"{case.name}：03 切區那張圖")
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            drawn = cast(dict[str, list[str]], page.evaluate(_MAP_ZONES))
            assert {name: zone for name, zone in drawn.items() if name.startswith("ceiling/")} == answer, f"{case.name}：最佳化材料頁"
        assert watched.page_errors == [] and watched.console_errors == []
