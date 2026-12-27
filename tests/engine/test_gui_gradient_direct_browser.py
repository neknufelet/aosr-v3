"""#2208：最佳化材料頁改走直接求解之後，真的在瀏覽器裡按一遍——讀預覽、開始、過期、重跑、停止、收不下、舊紀錄。

後端是真的，只有「開服務」那一層是假的；每一題都核頁面沒有腳本錯、沒有 404，也沒有送出舊替身那幾條請求。
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest
from playwright.sync_api import Browser, Page, Request, Response, Route, expect

from tests.engine import _direct_page_case as case
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine._old_job_case import nothing_written, write_job, write_search
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve

GO = "#plan-foot .finish-go"
OLD = "1" * 32
GONE = ("/prepare", "/build", "/reach", "/original-walls", "/surrogate")


class Seen(NamedTuple):
    """這一頁送過的寫入（路徑, 內容）與每一個沒成功的回覆。"""

    page: Page
    posts: list[tuple[str, object]]
    refused: list[tuple[int, str]]


@contextmanager
def _material_page(browser: Browser, data_dir: Path, launcher: FakeLauncher, *, refused: int = 0) -> Iterator[Seen]:
    """打開這一間的最佳化材料頁；離開時核：沒有腳本錯、沒成功的回覆剛好 ``refused`` 個、沒有舊替身的請求。"""
    posts: list[tuple[str, object]] = []
    missed: list[tuple[int, str]] = []
    paths: list[str] = []

    def asked(request: Request) -> None:
        path = request.url.split("?")[0]
        paths.append(path)
        if request.method == "POST":
            posts.append((path.split("/api/")[-1], json.loads(request.post_data or "null")))

    def answered(response: Response) -> None:
        if response.status >= 400:
            missed.append((response.status, response.url))
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        page.on("request", asked)
        page.on("response", answered)
        page.goto(f"{base}/gradient?scheme={ROOM}")
        yield Seen(page, posts, missed)
        assert watched.page_errors == [] and len(missed) == refused, missed
        assert not [path for path in paths if path.endswith(GONE)]


def _starts(seen: Seen) -> list[object]:
    return [body for path, body in seen.posts if path.endswith("/start")]


def test_open_page_shows_the_plan_and_starts_exactly_that(browser: Browser, tmp_path: Path) -> None:
    """一打開就看得到從哪裡開始；按下去只送預覽代號與動作，開出來的命令列沒有舊替身那幾格，畫面換成核對中。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#one-run-line")).to_contain_text("12000")
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("開跑前核對中（切網格、試解）")
        body, = _starts(seen)
        assert isinstance(body, dict) and set(body) <= {"plan_id", "action", "parameters", "confirmation_id"} and body["action"] == "start"
        assert body["parameters"] == {"carry_on": True}
    (_, command, _, _), = launcher.launched
    assert "aosr.gradient.cli" in command and "--input-version" in command
    assert not {"--surrogate", "--presets", "--device", "--range"} & set(command)


def test_double_press_sends_one_start(browser: Browser, tmp_path: Path) -> None:
    """連按三下只開一次。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        expect(seen.page.locator(GO)).to_be_enabled()
        seen.page.locator(GO).evaluate("node => { node.click(); node.click(); node.click(); }")
        expect(seen.page.locator("#zone-page")).to_contain_text("開跑前核對中")
        assert len(_starts(seen)) == 1 and len(launcher.launched) == 1


def test_a_plan_changed_elsewhere_is_shown_again_before_anything_runs(browser: Browser, tmp_path: Path) -> None:
    """畫面開著時方案在別處改過：按下去不開跑、換上現在的預覽並講原因；再按一次才照新的那一份開。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher, refused=1) as seen:
        page = seen.page
        expect(page.locator(GO)).to_be_enabled()
        path = data_dir / "schemes" / f"{ROOM}.json"
        document = json.loads(path.read_bytes())
        document["speakers"]["left"]["x"] = 1.1
        path.write_text(json.dumps(document), encoding="utf-8")
        page.locator(GO).click()
        expect(page.locator("#start-message")).to_have_class("notice")
        expect(page.locator("#start-message")).not_to_be_empty()
        assert launcher.launched == [] and seen.refused[0][0] == 409
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("開跑前核對中")
        first, second = _starts(seen)
        assert isinstance(first, dict) and isinstance(second, dict) and first["plan_id"] != second["plan_id"]
        assert len(launcher.launched) == 1


def test_the_same_input_again_asks_first(browser: Browser, tmp_path: Path) -> None:
    """同一份輸入跑完過：另開一次先問；沒按確認不開跑，按了才帶確認碼送。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        page.wait_for_function("() => document.querySelector('#zone-page').textContent.includes('開跑前核對中')")
        job_id, = {path.name for path in (data_dir / "gradient").iterdir() if len(path.name) == 32}
        case.write_project(data_dir, job_id)
        case.ended(data_dir, launcher, job_id)
        before = len(launcher.launched)
        seen.posts.clear()
        page.goto(f"{page.url.split('?')[0]}?scheme={ROOM}&again=1")
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#repeat-ask")).to_be_visible()
        assert _starts(seen) == [] and len(launcher.launched) == before
        page.locator("#repeat-ask button").first.click()
        expect(page.locator("#repeat-ask")).to_be_hidden()
        page.wait_for_function("() => document.querySelector('#zone-page').textContent.includes('開跑前核對中')")
        body, = _starts(seen)
        assert isinstance(body, dict) and body["confirmation_id"] and len(launcher.launched) == before + 1


@pytest.mark.parametrize(("change", "said"), [("sigma", "流阻率"), ("none", "恰好一區")])
def test_a_room_it_cannot_solve_says_why_and_offers_no_start(browser: Browser, tmp_path: Path, change: str, said: str) -> None:
    """收不下的方案：右欄講是哪一樣，頁底沒有可按的開始，一個服務都沒開。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    path = data_dir / "schemes" / f"{ROOM}.json"
    document = json.loads(path.read_bytes())
    zones = document["scene"]["surface_zones_by_wall"]["x0"]
    mounted, control = next(item for item in zones if item["id"] == "a"), next(item for item in zones if item["id"] == "b")
    if change == "sigma":
        mounted["material"]["layers"][0]["flow_resistivity_pa_s_m2"] = 9000.0
    else:
        mounted["material"] = control["material"]
    path.write_text(json.dumps(document), encoding="utf-8")
    with _material_page(browser, data_dir, launcher, refused=1) as seen:
        expect(seen.page.locator("#scheme-message")).to_contain_text("這一間還不能最佳化材料")
        expect(seen.page.locator("#scheme-message")).to_contain_text(said)
        expect(seen.page.locator("#start-block")).to_be_hidden()
        assert not seen.page.locator("#start-btn:enabled").count() and launcher.launched == []


def test_running_job_can_be_stopped_from_the_page(browser: Browser, tmp_path: Path) -> None:
    """正在跑的那一次：進度那一欄有停止，按了真的送停止，狀態換成正在停。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    case.started(data_dir, launcher)
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#plan-foot .finish-stop")).to_be_visible()
        page.locator("#plan-foot .finish-stop").click()
        page.wait_for_function("() => document.querySelector('#stop-ask, dialog[open]') !== null || document.body.textContent.includes('正在停')")
        ask = page.locator("dialog[open] button")
        if ask.count():
            ask.first.click()
        expect(page.locator("#zone-page")).to_contain_text("停")
        assert [path for path, _ in seen.posts if path.endswith("/stop")]


def test_old_records_are_read_only_on_the_page(browser: Browser, tmp_path: Path) -> None:
    """舊流程做完的那一筆：只多一顆「另外算 04」，沒有停止、接著跑、放進 04；光是看不動它一個位元。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    old = write_job(data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(old, exported=(data_dir / "schemes" / f"{ROOM}.json").read_bytes())
    with nothing_written(old), _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator(GO)).to_be_enabled()  # 舊紀錄不擋新的開始
        page.locator("#plan-runs").click()
        row = page.locator(f"#old-jobs [data-job='{OLD}']")
        expect(row).to_contain_text("舊流程停下，請重新開始")
        expect(row.locator("button")).to_have_text(["另外算 04"])
        assert not page.locator(f"#job-list tr[data-job='{OLD}']").count()
        assert [path for path, _ in seen.posts if not path.endswith("/plan")] == []


def test_going_back_opens_this_room_on_the_zone_page(browser: Browser, tmp_path: Path) -> None:
    """從這一頁按「回 03」：回到同一間的分區頁，不是最近存的別間。"""
    data_dir, launcher = case.two_rooms(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#start-block")).to_be_visible()
        page.locator("#back-to-input").click()
        expect(page).to_have_url(re.compile(rf"/\?scheme={ROOM}&step=03$"))
        expect(page.locator("body")).to_have_attribute("data-input-ready", "true")
        expect(page.locator("#zone-page")).to_be_visible()
        expect(page.locator("#save-id")).to_have_value(ROOM)


@pytest.mark.parametrize("old", (False, True), ids=("direct", "old"))
def test_only_old_records_call_the_score_an_estimate(browser: Browser, tmp_path: Path, old: bool) -> None:
    """直接求解的合分就是結果頁那一把尺，不寫「快速模型估、會差一點」；舊替身留下的紀錄（舊書籤打得開）照舊寫。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    if old:
        job_id = OLD
        write_search(write_job(data_dir, OLD, ROOM, kinds=("start",), codes=(0,)))
    else:
        _, job_id = case.searched(data_dir, launcher)
    tried = {"surface": "x0@a", "target": "k", "label": "自編棉", "value": 1.5, "retuned": None, "fixed": False, "chosen": False}
    rounds = [{"round": 1, "baseline": 1.25, "accepted": False, "stop_reason": None, "tries": [tried]}]

    def with_tries(route: Route) -> None:
        answer = route.fetch()
        route.fulfill(response=answer, json={**answer.json(), "template_tries": rounds, "template_ruler": "current"})
    with _material_page(browser, data_dir, launcher) as seen:
        seen.page.route("**/api/gradient/runs/*/detail", with_tries)
        seen.page.goto(f"{seen.page.url.split('?')[0]}?job={job_id}")
        box = seen.page.locator("#job-template-tries")
        said, unsaid = ("只是用快速模型估，會差一點", "同一把尺") if old else ("跟結果頁的總分同一把尺", "快速模型")
        expect(box).to_contain_text(f"合分越小越好，{'算法跟結果頁的總分一樣，' if old else ''}{said}")
        expect(box).not_to_contain_text(unsaid)
