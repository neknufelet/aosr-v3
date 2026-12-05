"""02 姿勢與「沿用之前的設定」的四個順序（Astra 審老闆 12-01 包三＋四第 1–4 條）：帶入第一階段那一場把 02 切去搜房型、
放桌面時換姿勢存不進去、按亮著的姿勢蓋掉自己改過的書桌、上一場留白的聲學中心被代表箱體補成比箱子還高。
方案是考卷自編的書架方案（不是老闆的房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine._search_store_cases import settings_document
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record, _body
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data


def _scheme_path(data_dir: Path) -> Path:
    return data_dir / "schemes" / f"{NAME}.json"


def _stored(data_dir: Path) -> Record:
    return cast(Record, json.loads(_scheme_path(data_dir).read_text(encoding="utf-8")))


def _previous(settings: Record, *, stage_one: bool) -> Record:
    """「之前的搜尋」清單回覆（同 SearchJobs.previous 的形狀），一場、同一份方案；考卷自己給，不必真的建一場搜尋。"""
    return {"searches": [{"search_id": "s" * 32, "scheme_id": NAME, "created_at": 1_764_000_000.0, "stage_one": stage_one,
                          "settings": settings}], "skipped": []}


def _load_scheme(page: Page) -> None:
    """頁面已開（網址沒帶方案），考卷裝好攔截後才讀方案：開頁那一次請求就被攔到。"""
    page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }",
                  NAME)


def test_a_previous_room_search_is_not_turned_into_a_room_search_on_02(browser: Browser, tmp_path: Path) -> None:
    """第 1 條：同一份方案只搜過第一階段（01 搜房型）。開 02 不准自動帶入、把「搜什麼」切成搜房型；從選單點那一場也一樣，
    範圍照帶、02 還是搜擺位，並講一句搜房型沒帶。"""
    data_dir = _data(tmp_path)
    settings = _body() | {"stage": "stage_one_fem_only", "refine": None, "feedback": None}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=_previous(settings, stage_one=True)))
        _load_scheme(page)
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        two = "document.querySelector('input[name=stage][value=two]').checked"
        assert page.evaluate(two) is True
        page.locator("#previous-menu").evaluate("details => { details.open = true; }")
        on_tab(page, "#previous-list button").first.dispatch_event("click")  # 沒帶方案開頁時頂列的方案那一塊蓋在選單上
        expect(page.locator("#previous-message")).to_contain_text("搜房型（02 只搜擺位；搜房型回 01）")
        assert page.evaluate(two) is True
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_posture_with_speakers_on_the_desk_moves_them_onto_the_new_table(browser: Browser, tmp_path: Path) -> None:
    """第 2 條：書架放桌面、工作姿勢（書桌）；按「聆聽姿勢」換成茶几，兩支喇叭要跟到茶几上，整份存得進去（以前留在書桌高度被拒）。"""
    data_dir = _data(tmp_path)
    _scheme_path(data_dir).write_text(json.dumps(flow_project("desk").model_dump(mode="json") | {"scheme_id": NAME}), encoding="utf-8")
    before = cast(dict[str, Record], _stored(data_dir)["speakers"])["left"]["z"]
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator('#posture button[data-posture="working"]')).to_have_attribute("aria-pressed", "true")
        page.click('#posture button[data-posture="listening"]')
        expect(page.locator('#posture button[data-posture="listening"]')).to_have_attribute("aria-pressed", "true")
        stored = _stored(data_dir)
        kinds = {cast(str, item["kind"]) for item in cast(list[Record], stored["furniture"])}
        assert "coffee_table" in kinds and "desk" not in kinds
        speakers = cast(dict[str, Record], stored["speakers"])
        assert speakers["left"]["z"] == speakers["right"]["z"] != before
        expect(page.locator("#now-message")).to_have_text("")
        _clean(page, watched.page_errors + watched.console_errors)


def test_pressing_the_posture_that_is_already_on_keeps_the_own_desk(browser: Browser, tmp_path: Path) -> None:
    """第 3 條：工作姿勢已亮（這份的書桌自己改成 2 m 寬）；再按「工作姿勢」不准把書桌換回預設，方案一個位元都不變。"""
    data_dir = _data(tmp_path)
    before = _scheme_path(data_dir).read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        working = page.locator('#posture button[data-posture="working"]')
        expect(working).to_have_attribute("aria-pressed", "true")
        working.click()
        page.wait_for_timeout(300)
        assert page.evaluate("window.pendingSaves()") is None
        assert _scheme_path(data_dir).read_bytes() == before
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_previous_cabinet_with_a_blank_centre_is_not_filled_from_the_representative(browser: Browser, tmp_path: Path) -> None:
    """第 4 條：方案沒有喇叭設定；上一場箱高 0.10 m、聲學中心離箱底留白（＝箱高一半）。代表箱體的預設比上一場晚回來，
    不准把留白那一格補成代表箱體的值（比整個箱子還高，原本能跑的設定過不了）。"""
    data_dir = _data(tmp_path)
    document = flow_project("stand").model_dump(mode="json") | {"scheme_id": NAME}
    document.pop("speaker_setup")
    _scheme_path(data_dir).write_text(json.dumps(document), encoding="utf-8")
    settings = settings_document()
    settings.pop("purpose")
    layout = cast(Record, settings["layout"])
    layout["cabinet"] = cast(Record, layout["cabinet"]) | {"height_m": 0.10, "acoustic_center_above_bottom_m": None}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        held: list[Route] = []
        page.route("**/api/input-defaults", lambda route: held.append(route))
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=_previous(settings, stage_one=False)))
        _load_scheme(page)
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        expect(page.locator("#cabinet-height")).to_have_value("0.1")
        while not held:
            page.wait_for_timeout(50)
        held.pop().continue_()
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#cabinet-height")).to_have_value("0.1")
        expect(page.locator("#cabinet-above")).to_have_value("")
        _clean(page, watched.page_errors + watched.console_errors)
