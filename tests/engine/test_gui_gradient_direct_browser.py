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

from aosr.gradient.cli import EXIT_STOPPED
from tests.engine import _direct_page_case as case
from tests.engine._direct_case import mounted
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine._old_job_case import nothing_written, write_job, write_search
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve

GO = "#plan-foot .finish-go"
OLD, HALF, BROKE = "1" * 32, "2" * 32, "3" * 32
GONE = ("/prepare", "/build", "/reach", "/original-walls", "/surrogate")


class Seen(NamedTuple):
    """這一頁送過的寫入（路徑, 內容）與每一個沒成功的回覆。"""

    page: Page
    posts: list[tuple[str, object]]
    refused: list[tuple[int, str]]


@contextmanager
def _material_page(browser: Browser, data_dir: Path, launcher: FakeLauncher, *, refused: int = 0, settings: Path | None = None,
                   cards: int | None = None) -> Iterator[Seen]:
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
    with _serve(data_dir, launcher, settings=settings, cards=cards) as base, _open(browser, "about:blank") as watched:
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
    """一打開就看得到從哪裡開始；按下去只送預覽代號與動作，開出來的命令列沒有舊替身那幾格，畫面換成檢查中。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#one-run-line")).to_have_text("只開一份：從 48K 玻璃棉 開始")
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        body, = _starts(seen)
        assert isinstance(body, dict) and set(body) <= {"plan_id", "action", "parameters", "confirmation_id"} and body["action"] == "start"
        assert body["parameters"] == {"carry_on": True}
    (_, command, _, _), = launcher.launched
    assert "aosr.gradient.cli" in command and "--input-version" in command
    given = dict(zip(command, command[1:], strict=False))
    assert given["--presets"].split(",").count("none") == 6 and given["--device"] == "gpu"  # 只有要搜的那一區有起點
    assert not {"--surrogate", "--max-full-solves", "--gpu-index"} & set(command)


def test_double_press_sends_one_start(browser: Browser, tmp_path: Path) -> None:
    """連按三下只開一次。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        expect(seen.page.locator(GO)).to_be_enabled()
        seen.page.locator(GO).evaluate("node => { node.click(); node.click(); node.click(); }")
        expect(seen.page.locator("#zone-page")).to_contain_text("檢查中")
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
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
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
        page.wait_for_function("() => document.querySelector('#zone-page').textContent.includes('檢查中')")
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
        page.wait_for_function("() => document.querySelector('#zone-page').textContent.includes('檢查中')")
        body, = _starts(seen)
        assert isinstance(body, dict) and body["confirmation_id"] and len(launcher.launched) == before + 1


def test_starting_afresh_after_a_failed_run_opens_a_new_one(browser: Browser, tmp_path: Path) -> None:
    """同一頁上剛開的那一次馬上就失敗：另開一次、按開始，真的再開一個，不是回到失敗的那一筆；不用重新整理。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        job_id, = (path.name for path in (data_dir / "gradient").iterdir())
        case.ended(data_dir, launcher, job_id, 1)
        expect(page.locator("#plan-foot .finish-log")).to_be_visible(timeout=20_000)
        page.locator("#again").click()
        page.locator("#again-yes").click()
        expect(page.locator(GO)).to_have_id("start")
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        first, second = _starts(seen)
        assert isinstance(first, dict) and isinstance(second, dict) and first["plan_id"] != second["plan_id"]
        assert len(launcher.launched) == 2 and page.locator("#start-message").inner_text() == ""


@pytest.mark.parametrize(("change", "said"), [
    ("mounted", "已經貼著材料"), ("thin", "前牆「a」深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料；請回 03 放寬深度上限再重新預覽")])
def test_a_room_it_cannot_solve_says_why_and_offers_no_start(browser: Browser, tmp_path: Path, change: str, said: str) -> None:
    """收不下的方案（那一區已經貼著材料、最多只准 3 公分厚）：右欄講是哪一樣，頁底沒有可按的開始，一個服務都沒開。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    path = data_dir / ("schemes" if change == "mounted" else "designs") / f"{ROOM}.json"
    document = json.loads(path.read_bytes())
    if change == "mounted":
        zones = document["scene"]["surface_zones_by_wall"]["x0"]
        next(item for item in zones if item["id"] == "a")["material"] = mounted().model_dump(mode="json")
    else:
        document["zones"]["x0"]["a"]["max_depth_m"] = 0.03
    path.write_text(json.dumps(document), encoding="utf-8")
    with _material_page(browser, data_dir, launcher, refused=1) as seen:
        expect(seen.page.locator("#scheme-message")).to_contain_text("這一間還不能最佳化材料")
        expect(seen.page.locator("#scheme-message")).to_contain_text(said)
        assert len(seen.page.locator("#scheme-message").inner_text()) < 120 and "不可用" not in seen.page.locator("#zone-page").inner_text()
        expect(seen.page.locator("#start-block")).to_be_hidden()
        assert not seen.page.locator("#start:enabled").count() and launcher.launched == []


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


def test_the_settings_are_five_and_the_rest_is_gone(browser: Browser, tmp_path: Path) -> None:
    """進階設定由上而下就那五格；材料名不切字；舊替身那幾格、背後、重複的「哪一間」、命令列參數都沒有。
    選處理器：會開哪幾份底下當場寫要算好幾天，進階設定收起來也看得到；有兩張卡才給選哪一張。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher, cards=2) as seen:
        page = seen.page
        expect(page.locator("#check-hint")).to_have_text("開始後會先檢查，沒問題才開始算。")
        expect(page.locator("#card option")).to_have_text(["自動", "卡 1", "卡 2"])
        page.locator("#run-options > summary").click()
        fields = page.locator("#run-options label")
        expect(fields).to_have_count(5)
        assert [text.split("\n")[0] for text in fields.all_inner_texts()] == [
            "做完自動接著計算完整數據、放進 04 結果", "從哪種材料開始", "最多幾步", "換樣板最多幾小時", "用哪個算"]
        expect(page.locator("#carry-on")).to_be_checked()
        assert [page.locator(name).input_value() for name in ("#max-steps", "#template-hours", "#device")] == ["60", "5", "gpu"]
        expect(page.locator("#device option")).to_have_text(["顯卡（預設）", "處理器"])
        expect(page.locator("#family option")).to_have_text(["48K 玻璃棉", "24K 玻璃棉", "96K 玻璃棉"])
        for gone in ("#mount", "#frequency-batch", "#max-full-solves", "#stop-residual", "#scheme-pick", "#plan-arguments", "#prepare-hint",
                     "#prepare-progress", "#prepare-log", "#rebuild-note", "#prepare-failure-block", "#start-reason", "script[src*=surrogate_reason]"):
            assert not page.locator(gone).count(), gone
        slow = page.locator("#slow-hint")
        expect(slow).to_have_text("")
        page.locator("#device").select_option("local")
        page.locator("#run-options > summary").click()
        expect(page.locator("#device")).to_be_hidden()
        expect(slow).to_be_visible()
        expect(slow).to_have_text("用處理器算，可能要好幾天。")
        expect(page.locator("#card-field")).to_be_hidden()
        assert page.evaluate("""() => { const at = document.querySelector('#one-run-line').getBoundingClientRect().bottom;
            return document.querySelector('#slow-hint').getBoundingClientRect().top >= at; }""")


def test_what_was_filled_in_is_what_runs(browser: Browser, tmp_path: Path) -> None:
    """填 1.5 小時、選卡 2 再開始：開出來的那一個真的用卡 2，讀的設定是 1.5 小時；填 0 當場講、不能開始。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    with _material_page(browser, data_dir, launcher, refused=1, cards=2) as seen:
        page = seen.page
        page.locator("#run-options > summary").click()
        page.locator("#template-hours").fill("0")
        expect(page.locator("#form-message")).to_have_text("換樣板最多幾小時要填大於 0 的數字")
        expect(page.locator(GO)).to_be_disabled()
        page.locator("#template-hours").fill("1.5")
        page.locator("#card").select_option("1")
        expect(page.locator(GO)).to_be_enabled()
        expect(page.locator("#form-message")).to_have_text("")
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
    (unit, command, _, _), = launcher.launched
    command = command[command.index("aosr.gradient.cli"):]
    assert unit.endswith("-gpu1") and command[command.index("--gpu-index") + 1] == "1"
    assert "max_seconds = 5400" in Path(command[command.index("--settings") + 1]).read_text(encoding="utf-8")


def _picked(page: Page, job_id: str) -> None:
    """到紀錄裡點這一筆。"""
    page.locator("#plan-runs").click()
    page.locator(f"#job-list tr[data-job='{job_id}'] button").click()
    expect(page.locator("#job-block")).to_be_visible()


def test_checking_and_running_say_only_what_is_known(browser: Browser, tmp_path: Path) -> None:
    """檢查中寫檢到第幾項；開始算之後進度讀不到就只有那一句，沒有百分比、沒有英文代號。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, job_id = case.opened(data_dir, launcher)
    case.write_check(data_dir, job_id, 1)
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#now-lines p")).to_have_text(["檢查中 1／6", "沒問題就會自動開始算。"])
        folder = case.write_project(data_dir, job_id)
        (folder / "status.json").write_text("{", encoding="utf-8")
        page.reload()
        expect(page.locator("#now-lines p")).to_have_text(["正在算，進度暫時讀不到。"])
        _picked(page, job_id)
        expect(page.locator("#job-state")).to_have_text("正在算，進度暫時讀不到。")
        shown = page.locator("#job-block").inner_text()
        assert "%" not in shown and "JSON" not in shown and "Error" not in shown and job_id[:8] not in shown


def test_a_failed_run_says_what_is_wrong_and_what_to_do(browser: Browser, tmp_path: Path) -> None:
    """同一個原因的兩區合成一句；沒有第二份冗長錯誤；頁底「看出錯紀錄」打開的是每一步的紀錄，原文在裡面，沒有離開碼與工作代號。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, job_id = case.opened(data_dir, launcher)
    case.write_check(data_dir, job_id, 6, ("too_deep", ["x0@a", "x0@b"]))
    case.write_log(data_dir, job_id, "ValueError: raw words of the program\n")
    case.ended(data_dir, launcher, job_id, 1)
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        page.locator("#plan-foot .finish-log").click()
        expect(page.locator("#job-failures p")).to_have_count(1)
        expect(page.locator("#job-failures p")).to_have_text("A-1、A-2 太厚，會碰到喇叭。回 03 改薄，再重新開始。")
        expect(page.locator("#job-log")).to_have_attribute("open", "")
        expect(page.locator("#job-steps pre")).to_have_text("ValueError: raw words of the program")
        assert page.locator("#job-failures :is(details, pre)").count() == 0
        shown = page.locator("#job-block").inner_text()
        assert "離開碼" not in shown and job_id[:8] not in shown and shown.count("太厚") == 1


def test_old_records_are_read_only_on_the_page(browser: Browser, tmp_path: Path) -> None:
    """舊流程留下的排在最下面自己一組，只寫算完了、停在一半、沒算成。點進去：頁底沒有三步、沒有放進 04，只有看報告、另算 04 與
    另開一次；光是看不動它一個位元；另算真的另存一份，還是不動舊的，算好就有報告看。資料不夠的那一筆沒有「另算 04」。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    kept = [write_job(data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0)),
            write_job(data_dir, HALF, ROOM, codes=(EXIT_STOPPED,), job={"created_at": 1_789_000_000.0}),
            write_job(data_dir, BROKE, ROOM, codes=(1,), job={"created_at": 1_788_000_000.0})]
    write_search(kept[0], exported=(data_dir / "schemes" / f"{ROOM}.json").read_bytes())
    _, now = case.searched(data_dir, launcher)
    with nothing_written(*kept), _material_page(browser, data_dir, launcher) as seen:
        page, foot = seen.page, seen.page.locator("#plan-foot")
        page.locator("#plan-runs").click()
        expect(page.locator("#job-list caption").last).to_contain_text("舊紀錄（只能看）")
        old = page.locator("#job-list table").last.locator("tr")
        assert [row.get_attribute("data-job") for row in old.all()] == [OLD, HALF, BROKE]
        for row, said in zip(old.all(), ("算完了", "停在一半", "沒算成"), strict=True):
            expect(row).to_contain_text(said)
        assert page.locator(f"#job-list tr[data-job='{now}']").count() == 1
        page.locator(f"#job-list tr[data-job='{HALF}'] button").click()
        expect(foot.locator(".finish-say b")).to_have_text("舊流程停下，請重新開始")
        expect(foot.locator(".finish-say small")).to_contain_text("舊紀錄還在，只能看。")
        assert foot.locator(".finish-link").count() == 0  # 沒有報告、資料也不夠另算
        page.locator(f"#job-list tr[data-job='{OLD}'] button").click()
        expect(foot.locator(".finish-link")).to_have_text(["另算 04"])
        expect(foot.locator(".finish-go")).to_have_text("另開一次最佳化材料")
        assert foot.locator(".finish-steps, .finish-stop, .finish-log").count() == 0
        assert [path for path, _ in seen.posts if not path.endswith("/plan")] == []
        foot.locator("#old-recompute").click()
        expect(foot.locator("#old-report")).to_have_attribute("href", re.compile("^/results/"))
        assert [path for path, _ in seen.posts if not path.endswith("/plan")] == [f"gradient/runs/{OLD}/recompute"]
        assert len(list((data_dir / "gradient-04").iterdir())) == 1


def _two_cards(page: Page) -> list[list[str]]:
    """並排的兩張卡，每張由上而下看得到的字。"""
    return [[line for line in text.split("\n") if line] for text in page.locator("#pair-cards .pair-card").all_inner_texts()]


def test_two_runs_side_by_side_are_ranked_by_04(browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一份還沒算完 04：不標較好、寫明要等。都算完：04 總分最上面、字最大，比原牆好多少與搜尋分數在下面，較好的看 04，不看搜尋分數。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    jobs, (first, second) = case.both_recalculated(data_dir, launcher, (2.0, 3.0), only=(0,))
    case.judge_by(monkeypatch, {first: 12.346, second: 11.504})
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#pair-verdict")).to_have_text("兩份都算完 04，才比哪份好。")
        assert page.locator(".pair-better").count() == 0
        assert _two_cards(page)[0][1:4] == ["04 總分", "12.35", "比原牆好 7.65"] and _two_cards(page)[1][1:4] == ["04 總分", "還沒有", "搜尋分數 3.00"]
        jobs.endpoint(second)
        case.write_endpoint(data_dir, second)
        case.ended(data_dir, launcher, second)
        page.reload()
        expect(page.locator("#pair-verdict")).to_have_text("用 04 總分比，搜尋分數只供參考。")
        left, right = _two_cards(page)
        assert left[1:5] == ["04 總分", "12.35", "比原牆好 7.65", "搜尋分數 2.00"]
        assert right[1:6] == ["04 總分", "11.50", "較好（總分較低）", "比原牆好 8.50", "搜尋分數 3.00"]
        sizes = page.locator(f".pair-card[data-job='{second}']").evaluate(
            "card => ['.pair-score b', '.pair-wall', '.pair-search'].map(name => { const style = getComputedStyle(card.querySelector(name)); return [parseFloat(style.fontSize), Number(style.fontWeight)]; })")
        assert sizes[0][0] > max(sizes[1][0], sizes[2][0]) and sizes[0][1] >= 700
        case.judge_by(monkeypatch, {first: 12.002, second: 12.001})  # 畫面上寫出來一樣，照樣講是哪一份低、差多小
        page.reload()
        expect(page.locator("#pair-verdict")).to_have_text("兩份差不到 0.01。用 04 總分比，搜尋分數只供參考。")
        expect(page.locator(f".pair-card[data-job='{second}'] .pair-better")).to_have_count(1)


@pytest.mark.parametrize(("state", "said"), [
    ("tied", "兩份的 04 總分一樣。"), ("same_spec", "兩份挑出同一套材料，結果一樣。"),
    ("not_comparable", "兩份的計算條件不同，不能比。"), ("unranked", "兩份都沒過 04 的底線，不比哪份好。")])
def test_no_run_is_called_better_without_a_winner(browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, said: str) -> None:
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, ids = case.both_recalculated(data_dir, launcher, (2.0, 3.0))
    case.judge_by(monkeypatch, dict.fromkeys(ids, 12.0), state=state)
    with _material_page(browser, data_dir, launcher) as seen:
        expect(seen.page.locator("#pair-verdict")).to_have_text(said)
        assert seen.page.locator(".pair-better").count() == 0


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
