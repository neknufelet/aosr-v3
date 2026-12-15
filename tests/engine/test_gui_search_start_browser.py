"""真瀏覽器考開始擺位搜尋頁（#700）：選方案、帶入之前一場、填表、預覽、開始、進度、停止、做完放進結果清單；
填錯照講哪一格、整台忙時不准開、第一階段與鎖座位各自換欄位。

開服務那一層換成假的（搜尋命令列不真跑，考卷自己寫代號檔、狀態檔、離開碼檔假裝它跑到哪）；輪詢用瀏覽器假時鐘快轉。
截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui import search_jobs as search_jobs_module
from aosr.gui.input_setup import default_furniture
from aosr.gui.search_jobs import SearchJobs
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme
from aosr.search.select import SelectOutcome
from aosr.search.store import SearchStore
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_gradient_browser import _clean, _serve, _shot, _tick
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_jobs import NAME, Record, _body, _done_status, _finish, _folder, _jobs

def _data(tmp_path: Path, *names: str) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    for name in (NAME, *names):
        # 檔名就是方案代號（02 改喇叭、座位、天雲時照這個名字存回去）。
        document = flow_project("stand").model_dump(mode="json") | {"scheme_id": name}
        (data_dir / "schemes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _menu(page: Page) -> None:
    """#1342 02：選方案收在頂列房型那顆鈕點開的框裡；還沒開就點開。"""
    if page.locator("#source-menu").is_hidden():
        on_tab(page, "#source-chip").click()


def _preview(page: Page) -> None:
    """#1342 02：「只檢查設定」收在「更多設定」裡（頁底橘鈕是檢查加開跑）。"""
    page.locator("#more").evaluate("details => { details.open = true; }")
    on_tab(page, "#preview").click()


def _fill(page: Page, body: Record) -> None:
    # 等「之前的搜尋」處理完（進階預設與模式範圍填好）才填：晚到的預設會蓋掉填到一半的格子，預覽就拿到一半一半的設定。
    expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
    layout = cast(Record, body["layout"])
    page.locator("#more").evaluate("details => { details.open = true; }")  # #1342 02：其他設定收在「進階」
    page.locator("#advanced").evaluate("details => { details.open = true; }")  # 12-01：停止、細算、取樣收在「進階 › 搜尋參數」
    for prefix, key in (("front", "front_distance_m"), ("spacing", "spacing_m"), ("listen", "listening_distance_m")):
        value = cast(dict[str, float], layout[key])
        on_tab(page, f"#{prefix}-low").fill(str(value["low"]))
        on_tab(page, f"#{prefix}-high").fill(str(value["high"]))
    on_tab(page, "#ear-height").fill(str(layout["ear_height_m"]))
    # 耳高一改就存回方案、重讀（重讀會作廢預覽）：等重讀完再往下填，預覽才不會被晚到的重讀收掉。
    on_tab(page, "#ear-height").press("Tab")
    page.wait_for_function(f"window.searchFacts()?.primary_m?.[2] === {layout['ear_height_m']}")
    # 工作／聆聽模式會先填主位看兩支的夾角（老闆 12-01）：考卷的設定沒寫就清空，送出去的跟考卷那一份一樣。
    angle = cast(dict[str, float] | None, layout.get("base_angle_deg"))
    on_tab(page, "#angle-low").fill(str(angle["low"]) if angle else "")
    on_tab(page, "#angle-high").fill(str(angle["high"]) if angle else "")
    # 沒搜過的方案細算預設 5 組（進階參數清單）：考卷的設定沒寫就清空，送出去的跟考卷那一份一樣。
    refine = cast(dict[str, int] | None, body.get("refine"))
    on_tab(page, "#refine-budget").fill(str(refine["budget"]) if refine else "")
    on_tab(page, "#refine-convergence").fill(str(refine["convergence_run"]) if refine else "")
    page.locator("#advanced").evaluate("details => { details.open = true; }")
    for selector, key in (("#budget", "budget"), ("#convergence", "convergence_run"), ("#startup", "n_startup_trials"),
                          ("#batch", "batch_size"), ("#workers", "max_workers"), ("#seed", "seed")):
        on_tab(page, selector).fill(str(body[key]))


def _without_none(value: object) -> object:
    """畫面上的設定 JSON 省略空值（跟不寫那一格同義）；比之前先把記下的那一份也拿掉空值。"""
    if isinstance(value, dict):
        return {key: _without_none(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_none(item) for item in value]
    return value


def _jobs_for(data_dir: Path, launcher: FakeLauncher) -> SearchJobs:
    return _jobs(data_dir, launcher)


def _shown(page: Page) -> Record:
    return cast(Record, json.loads(cast(str, page.locator("#preview-json").text_content())))


def _rich_body() -> Record:
    """表單每一種格都用到的第二階段設定（帶入來回要每一格都對）；時間上限故意取小時換不整的秒數。"""
    body = _body() | {"budget": 40, "refine": {"budget": 4, "convergence_run": 2}, "search_time_budget_s": 3607.0,
                      "feedback": {"offset": 0.25}}
    cast(Record, body["layout"]).update(
        axis_offset_m=0.1, wall_gap_m=0.05, base_angle_deg={"low": 20.0, "high": 80.0},
        listening_range_m={"low": 0.3, "high": 5.0},
        keep_out=[{"x": {"low": 5.0, "high": 6.0}, "y": {"low": 0.0, "high": 1.0}, "z": {"low": 0.0, "high": 2.0}}],
        speaker_areas=[{"x": {"low": 0.0, "high": 2.5}, "y": {"low": 0.0, "high": 4.0}, "z": {"low": 0.5, "high": 2.0}}])
    return body


def _pretend_done(data_dir: Path, launcher: FakeLauncher, jobs: SearchJobs, job_id: str, folder: Path) -> None:
    """換成一場做完的：考卷直接改工作檔裡的停止旗標、寫做完的狀態與離開碼，只為了接著考「做完」那一段。"""
    (folder / "stop").unlink()
    (folder / "refine-stop").unlink()
    job_path = data_dir / "search-jobs" / job_id / "job.json"
    document = json.loads(job_path.read_text(encoding="utf-8"))
    document["steps"][0]["stop_requested"] = False
    job_path.write_text(json.dumps(document), encoding="utf-8")
    (folder / "status.json").write_text(_done_status().model_dump_json(), encoding="utf-8")
    launcher.active.clear()
    _finish(jobs, job_id, 0, start=0, auto=0)


def _never_searched(page: Page) -> None:
    """沒搜過的方案剛讀進來：方案事實寫著書架喇叭、沒有上一場可沿用、喇叭格照方案（不給填）。"""
    expect(page.locator("#facts-list")).to_contain_text("書架喇叭")
    expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
    expect(page.locator("#previous-message")).to_have_text("")  # 老闆 12-01：沒搜過就不講「還沒搜過」那一句
    expect(page.locator("#previous-menu")).to_be_hidden()  # 一場都沒有：「沿用之前的設定」整行不出現
    expect(page.locator("#speaker-fields")).to_be_hidden()


def test_scheme_to_preview_start_progress_stop_and_result(browser: Browser, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """抓表單沒照填的送、預覽沒擋改過的表單、開了沒進清單、進度與進度頁連結沒接上、停止沒放記號、做完沒法放進結果清單。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    calls: list[int | None] = []

    def fake(store: SearchStore, trial_number: int | None, data: Path) -> SelectOutcome:
        calls.append(trial_number)
        return SelectOutcome(run_id="r" * 32, result_path=data / "results" / "x.json", is_new=True)

    monkeypatch.setattr(search_jobs_module, "select_refined", fake)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _never_searched(page)
        body = _body()
        _fill(page, body)
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text("搜尋 11 題為上限、連續 5 個沒改善就停")
        expect(page.locator("#preview-list")).to_contain_text("喇叭聲學中心高 1.2 公尺")
        _shot(page, "search-start-preview")
        on_tab(page, "#budget").fill("12")
        expect(page.locator("#preview-block")).to_be_hidden()
        _preview(page)
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        jobs = _jobs_for(data_dir, launcher)
        job_id = cast(str, cast(list[Record], jobs.listing()["jobs"])[0]["job_id"])
        settings = json.loads((data_dir / "search-jobs" / job_id / "settings.json").read_text(encoding="utf-8"))
        # 整份比：表單每一格都照填的送（間距與聆聽距離對調、漏一格都會紅）。
        # 座位離後牆至少沒填過＝預設 1 公尺（#1414）。
        wanted_body = body | {"budget": 12, "layout": cast(Record, body["layout"]) | {"seat_rear_wall_min_m": 1.0}}
        assert _without_none(settings) == _without_none(jobs.preview(NAME, wanted_body)["settings"])
        folder = _folder(jobs, job_id)
        _tick(page)
        expect(page.locator("#job-state")).to_contain_text("搜尋中")
        expect(page.locator("#job-progress")).to_have_attribute("href", f"/searches/{folder.name}")
        # #1735 第 3 條：忙的就是這一頁這一份正在搜擺位那一場時不寫紅字（頁底進度條已經講了）。
        expect(page.locator("#busy-line")).to_be_hidden()
        _shot(page, "search-start-running")
        page.locator("#run-log").evaluate("details => { details.open = true; }")  # #1342 02：舊的工作列收在「執行紀錄」
        on_tab(page, "#job-stop").click()
        expect(page.locator("#job-state")).to_contain_text("停止中")
        assert (folder / "stop").is_file() and (folder / "refine-stop").is_file()
        _pretend_done(data_dir, launcher, jobs, job_id, folder)
        _tick(page)
        expect(page.locator("#job-state")).to_contain_text("做完了")
        on_tab(page, "#job-select").click()
        expect(page.locator("#job-result a")).to_have_attribute("href", f"/results/{'r' * 32}")
        assert calls == [7]
        _shot(page, "search-start-done")
        _preview(page)
        expect(on_tab(page, "#start")).to_be_visible()
        expect(page.locator("#start-message")).to_have_text("")
        _clean(page, watched.page_errors + watched.console_errors)


def test_previous_search_of_the_same_scheme_fills_the_form(browser: Browser, tmp_path: Path) -> None:
    """抓同一份方案搜過卻沒自動帶入、帶入後的預覽跟那一場的設定不同（每一種格都有填）、時間上限來回換算走樣。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    body = _rich_body()
    job_id = cast(str, jobs.start(NAME, body)["job_id"])
    folder = _folder(jobs, job_id)
    launcher.active.clear()
    _finish(jobs, job_id, 0, start=1, auto=None)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#previous-message")).to_contain_text("同一份方案")
        expect(page.locator("#previous-message")).to_contain_text("喇叭高與箱體")
        expect(page.locator("#previous-message")).to_contain_text("耳高（照現在的座位）")  # 老闆 12-01：耳高是座位現在的高度
        # 秒換小時：3607 秒顯示成 1.0019… 小時（不是 3607，也不是分鐘）。
        assert abs(float(page.locator("#time-budget").input_value()) * 3600 - 3607) < 1e-6
        expect(page.locator("#budget")).to_have_value("40")
        expect(page.locator("#keep-out .box-row")).to_have_count(1)
        expect(page.locator("#speaker-areas .box-row")).to_have_count(1)
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text("禁區 1 塊；喇叭可用區 1 塊")
        wanted = cast(Record, _without_none(SearchStore.open(folder).settings.model_dump(mode="json")))
        cast(Record, wanted["layout"])["ear_height_m"] = flow_project("stand").receiver_set.primary.position_m[2]
        cast(Record, wanted["layout"])["seat_rear_wall_min_m"] = 1.0  # 那一場還沒有這一格：開頁照內建值（#1414）
        expect(page.locator("#previous-message")).not_to_contain_text("離後牆")
        expect(page.locator("#preview-list")).not_to_contain_text("離後牆")
        assert _shown(page) == wanted
        # 手填的小時照乘 3600 送秒數。
        page.locator("#advanced").evaluate("details => { details.open = true; }")
        on_tab(page, "#time-budget").fill("1.5")
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text("搜尋最多 1.5 小時")
        assert _shown(page)["search_time_budget_s"] == 5400
        # 重讀同一份方案不清掉剛填的表單。
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_contain_text("表單照你填的留著")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#time-budget")).to_have_value("1.5")
        _clean(page, watched.page_errors + watched.console_errors)


def test_previous_search_without_cloud_tilt_does_not_turn_it_on(browser: Browser, tmp_path: Path) -> None:
    """抓帶入一場沒搜天雲角度的設定時，表單偷偷填上預設範圍、這次就變成搜角度（#695 審查第 4 條）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    project = flow_project("stand")
    cloud = default_furniture("ceiling_cloud", json.loads(project.model_dump_json()))
    clouded = Scheme.model_validate(project.model_dump() | {"furniture": [cloud]})
    (data_dir / "schemes" / f"{NAME}.json").write_text(clouded.model_dump_json(), encoding="utf-8")
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    _folder(jobs, job_id)
    launcher.active.clear()
    _finish(jobs, job_id, 0, start=1, auto=None)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#previous-message")).to_contain_text("天雲角度：那一場沒搜，這次也不搜")
        expect(page.locator("#tilt-fixed")).to_have_attribute("aria-pressed", "true")  # 兩格空白＝角度固定
        expect(page.locator("#cloud-tilt-fields")).to_be_hidden()
        expect(page.locator("#cloud-tilt-low")).to_have_value("")
        expect(page.locator("#cloud-tilt-high")).to_have_value("")
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text("第二階段")
        expect(page.locator("#preview-list")).not_to_contain_text("天雲前後傾角")
        assert "cloud_tilt_deg" not in cast(Record, _shown(page)["layout"])
        # 自己按了程式搜才搜。
        on_tab(page, "#tilt-search").click()
        expect(on_tab(page, "#cloud-tilt-fields")).to_be_visible()
        on_tab(page, "#cloud-tilt-low").fill("-5")
        on_tab(page, "#cloud-tilt-high").fill("8")
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text("天雲前後傾角")
        assert cast(Record, _shown(page)["layout"])["cloud_tilt_deg"] == {"low": -5.0, "high": 8.0}
        # 傾角那兩格住在右欄天雲那一塊（不在表單裡）：檢查過後再改，一樣要重新檢查才開得了跑（#1425 審查第 5 條）。
        assert page.evaluate("previewedBody") is not None
        on_tab(page, "#cloud-tilt-high").fill("9")
        assert page.evaluate("previewedBody") is None
        _clean(page, watched.page_errors + watched.console_errors)


def _wait_held(page: Page, held: list[Route], count: int = 1) -> Route:
    for _ in range(200):
        if len(held) >= count:
            return held[0]
        page.wait_for_timeout(50)
    raise AssertionError(f"沒有等到 {count} 個「之前的搜尋」請求，只扣到 {len(held)} 個")


@pytest.mark.parametrize("case", ["same-scheme", "never-searched", "previous-fails"])
def test_typing_before_the_previous_search_arrives_is_not_overwritten(browser: Browser, tmp_path: Path, case: str) -> None:
    """#1188 第 3 條：按「讀這份方案」後上一場設定還沒回來，這時打得進去的字，回來後不准被蓋掉
    （同一份方案搜過＝整張表帶入；沒搜過或讀失敗＝進階四格的預設）。打不進去的做法也算對，但帶入要照常到。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    if case == "same-scheme":
        jobs = _jobs(data_dir, launcher)
        job_id = cast(str, jobs.start(NAME, _rich_body())["job_id"])
        _folder(jobs, job_id)
        launcher.active.clear()
        _finish(jobs, job_id, 0, start=1, auto=None)
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#scheme-pick")).to_have_value(NAME)
        page.route("**/api/search-jobs/previous", lambda route: held.append(route))
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        route = _wait_held(page, held)
        typed: dict[str, str] = {}
        if page.locator("#form-block").is_visible():
            page.locator("#more").evaluate("details => { details.open = true; }")  # #1342 02：其他設定收在「更多設定」
            page.locator("#advanced").evaluate("details => { details.open = true; }")
        for selector, text in (("#front-low", "1.23"), ("#budget", "77"), ("#startup", "99")):
            field = page.locator(selector)
            if field.is_visible() and field.is_enabled():
                field.fill(text)
                typed[selector] = text
        if case == "previous-fails":
            route.fulfill(status=500, json={"error": "考卷：之前的搜尋讀不到"})
        else:
            route.continue_()
        # 表單標了「之前的搜尋讀過了」＝晚到的回覆整個處理完了（12-01 起沒搜過就不講那一句，不能再等那一行字）。
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        expect(on_tab(page, "#form-block")).to_be_visible()
        for selector, text in typed.items():
            expect(page.locator(selector)).to_have_value(text)
        if not typed:
            expect(page.locator("#budget")).to_have_value("40" if case == "same-scheme" else "150")
            expect(page.locator("#startup")).not_to_have_value("")
            if case != "same-scheme":
                expect(page.locator("#startup")).to_have_value("12")
        assert watched.page_errors == []


def test_a_stale_previous_reply_does_not_show_the_form_of_a_failed_newer_read(browser: Browser, tmp_path: Path) -> None:
    """#1188 第 3 條的修補帶出來的：表單改成等上一場設定回來才亮；等的時候換讀另一份方案而且讀失敗，
    舊那一次的回覆晚到不准把表單亮出來（讀失敗時表單要收著，不然拿得到上一份的表單開在這一份上）。"""
    data_dir = _data(tmp_path, "other")
    launcher = FakeLauncher()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#scheme-pick option")).to_have_count(2)
        _menu(page)
        on_tab(page, "#scheme-pick").select_option(NAME)
        page.route("**/api/search-jobs/previous", lambda route: held.append(route))
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        route = _wait_held(page, held)
        page.route("**/api/search-jobs/schemes/other", lambda route: route.abort())
        _menu(page)
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_contain_text("連不到網頁伺服器")
        expect(page.locator("#form-block")).to_be_hidden()
        with page.expect_response("**/api/search-jobs/previous") as landed:
            route.continue_()
        landed.value.finished()
        page.wait_for_timeout(300)
        expect(page.locator("#form-block")).to_be_hidden()
        expect(page.locator("#scheme-message")).to_contain_text("連不到網頁伺服器")
        # 之後好好讀一次，表單照常亮、進階四格的預設照常到。
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute("**/api/search-jobs/schemes/other")
        page.unroute("**/api/search-jobs/previous")
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#startup")).to_have_value("12")
        assert watched.page_errors == []


def test_reading_the_first_scheme_again_while_the_second_is_loading_fills_it_afresh(browser: Browser, tmp_path: Path) -> None:
    """#1188 第 3 條的修補帶出來的：甲讀好後改讀乙，乙的上一場設定還沒回來又改讀回甲；這時表單已經被乙清過，
    不准當成「重讀同一份、表單照你填的留著」，要重新帶入甲的（這裡甲沒搜過＝進階四格的預設）。"""
    data_dir = _data(tmp_path, "other")
    launcher = FakeLauncher()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#startup")).to_have_value("12")
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#front-low").fill("0.6")
        page.route("**/api/search-jobs/previous", lambda route: held.append(route))
        _menu(page)
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        _wait_held(page, held)
        _menu(page)
        on_tab(page, "#scheme-pick").select_option(NAME)
        on_tab(page, "#load-scheme").click()
        # 兩個「之前的搜尋」請求（乙的、重讀甲的）都扣住了才放行，不賭時間。
        _wait_held(page, held, count=2)
        for route in list(held):
            route.continue_()
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#scheme-message")).to_have_text(f"已讀方案「{NAME}」")
        expect(page.locator("#startup")).to_have_value("12")
        expect(page.locator("#front-low")).to_have_value("0.1")  # 甲是工作模式：離前牆從模式的 0.1 m 起
        assert watched.page_errors == []


def test_a_previous_reply_that_is_not_json_still_shows_the_form(browser: Browser, tmp_path: Path) -> None:
    """#1188 第 3 條的修補帶出來的：表單改成等「之前的搜尋」回來才亮；回 200 但不是 JSON 時也要亮（講一句、補預設），
    不准表單永遠不出來又沒有訊息。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#scheme-pick")).to_have_value(NAME)
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(status=200, body="<html>not json</html>"))
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#previous-message")).to_contain_text("不是 JSON")
        expect(page.locator("#previous-message")).to_have_class(re.compile(r"\bnotice\b"))
        expect(page.locator("#startup")).to_have_value("12")
        assert watched.page_errors == []


def test_form_problems_name_the_field_and_busy_blocks_start(browser: Browser, tmp_path: Path) -> None:
    """抓空白必填沒擋、伺服器拒收沒照原文、整台忙時還能按開始。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    launcher.active = {"aosr-gradient-elsewhere-0"}
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        _fill(page, _body())
        on_tab(page, "#budget").fill("")
        _preview(page)
        expect(page.locator("#form-message")).to_have_text("「搜擺位最多幾題」要填")
        on_tab(page, "#budget").fill("0")
        _preview(page)
        expect(page.locator("#form-message")).to_contain_text("budget")
        on_tab(page, "#budget").fill("11")
        # 瀏覽器解析不了的字在數字格裡讀出來是空字串：不准當成「不限制」省略。
        page.locator("#wall-gap").press_sequentially("0.3e")
        _preview(page)
        expect(page.locator("#form-message")).to_have_text("「箱體離四面牆至少（公尺）」要是數字")
        on_tab(page, "#wall-gap").fill("")
        on_tab(page, "#add-keep-out").click()
        row = page.locator("#keep-out .box-row input")
        for index, value in enumerate(("5", "6", "0", "1", "0")):
            row.nth(index).fill(value)
        row.nth(5).fill("")  # ＋ 禁區先填好一塊（整個高度），這一格清掉再打壞字
        row.nth(5).press_sequentially("2e")
        _preview(page)
        expect(page.locator("#form-message")).to_have_text("第 1 塊禁區的六格都要填數字")
        on_tab(page, "#keep-out .box-row button").click()
        _preview(page)
        expect(page.locator("#busy-line")).to_contain_text("第三階段搜尋或建替身")
        expect(page.locator("#start")).to_be_disabled()
        _shot(page, "search-start-busy")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "400" not in error])


def test_seat_lock_switches_its_fields(browser: Browser, tmp_path: Path) -> None:
    """抓鎖座位還要聆聽距離。02 只搜擺位（老闆 12-01：搜房型只在 01），搜什麼那一組不給人選。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        expect(page.locator("input[name=stage][value=one]")).to_be_hidden()
        _fill(page, _body())
        on_tab(page, "#seat-locked").check()
        expect(page.locator("#free-seat")).to_be_hidden()
        _preview(page)
        expect(on_tab(page, "#preview-block")).to_be_visible()
        locked = cast(Record, _shown(page)["layout"])
        assert locked["seat_locked"] is True and "listening_distance_m" not in locked
        assert "stage" not in _shown(page)
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_plan_draws_only_what_the_check_would_take(browser: Browser, tmp_path: Path) -> None:
    """#1342 02 的平面圖（search_plan.js）：三個距離都要正數、前小後大才畫喇叭框；禁區六格齊全、每一對前小後大才畫；
    收在「進階」裡的可用區沒填完，檢查時打開「進階」。座位的範圍框（seat-range）另外畫，不算在喇叭框裡。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        _fill(page, _body())
        page.locator("#more").evaluate("details => { details.open = false; }")
        expect(page.locator("#ss-plan polygon.range:not(.seat-range)")).to_have_count(2)
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#spacing-low").fill("-2")
        on_tab(page, "#spacing-high").fill("-1")
        expect(page.locator("#ss-plan polygon.range:not(.seat-range)")).to_have_count(0)
        _fill(page, _body())
        page.locator("#more").evaluate("details => { details.open = false; }")
        on_tab(page, "#add-keep-out").click()
        expect(page.locator("#ss-plan polygon.keep-out")).to_have_count(1)  # ＋ 禁區先放一塊在房間一角，畫得出來
        page.locator("#more").evaluate("details => { details.open = true; }")
        row = on_tab(page, "#keep-out .box-row").last.locator("input")
        for index, value in enumerate(["1", "2", "1", "2"]):
            row.nth(index).fill(value)
        row.nth(4).fill("")
        expect(page.locator("#ss-plan polygon.keep-out")).to_have_count(0)
        row.nth(4).fill("0")
        row.nth(5).fill("2")
        expect(page.locator("#ss-plan polygon.keep-out")).to_have_count(1)
        on_tab(page, "#keep-out .box-row").last.get_by_role("button", name="刪掉這一塊").click()
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#add-speaker-area").click()
        page.locator("#more").evaluate("details => { details.open = false; }")
        _preview(page)
        expect(page.locator("#form-message")).to_contain_text("六格都要填數字")
        expect(page.locator("#more")).to_have_attribute("open", "")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "400" not in error])


def test_switching_scheme_voids_the_preview_and_clears_the_form(browser: Browser, tmp_path: Path) -> None:
    """抓換方案讀失敗時還能拿上一份方案預覽過的設定開在新方案上，或換到沒搜過的方案時表單留著上一份的值。"""
    data_dir = _data(tmp_path, "other")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        _fill(page, _body())
        _preview(page)
        expect(page.locator("#preview-list")).to_contain_text(f"方案：「{NAME}」")
        page.route("**/api/search-jobs/schemes/other", lambda route: route.abort())
        _menu(page)
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_contain_text("連不到網頁伺服器")
        expect(page.locator("#preview-block")).to_be_hidden()
        expect(page.locator("#form-block")).to_be_hidden()
        page.evaluate("start()")
        expect(page.locator("#start-message")).to_contain_text("先在頂列選一份方案")
        assert launcher.launched == []
        page.unroute("**/api/search-jobs/schemes/other")
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
        # 沒搜過的方案：範圍照工作模式（老闆 12-01：離前牆 0.1–1.2、間距 1–2、離喇叭 0.9–1.5），題數照清單 150，不留上一份方案填的。
        for selector, value in (("#front-low", "0.1"), ("#spacing-high", "2"), ("#listen-low", "0.9"), ("#budget", "150")):
            expect(page.locator(selector)).to_have_value(value)
        expect(page.locator("#ear-height")).to_have_value("1.2")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "ERR_FAILED" not in error])


def test_job_buttons_follow_the_actions_and_resume_launches(browser: Browser, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """抓停止／接續／放進結果清單沒照後端 actions 顯示、接續沒開服務、換看另一跑時還掛著上一跑的結果連結。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    monkeypatch.setattr(search_jobs_module, "select_refined", lambda store, trial, data: SelectOutcome(
        run_id="r" * 32, result_path=data / "results" / "x.json", is_new=True))
    done = cast(str, jobs.start(NAME, _body())["job_id"])
    _folder(jobs, done, _done_status())
    launcher.active.clear()
    _finish(jobs, done, 0, start=0, auto=0)
    cut = cast(str, jobs.start(NAME, _body())["job_id"])
    # 要驗的是同版中斷能接續，快照要帶真正的程式指紋。
    _folder(jobs, cut, program_fingerprint=calculation_fingerprint(capabilities_path=jobs.capabilities))
    launcher.active.clear()
    # 舊的單跑連結（只帶 job、不帶方案）照舊露出執行紀錄那一跑（審查 #1735 第 6 條）。
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?job={done}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("做完了")
        expect(on_tab(page, "#job-select")).to_be_visible()
        expect(page.locator("#job-resume")).to_be_hidden()
        expect(page.locator("#job-stop")).to_be_hidden()
        on_tab(page, "#job-select").click()
        expect(on_tab(page, "#job-result")).to_be_visible()
        # #1735 第 6 條：按鈕改「到這一跑 ▸」，按了換頁到那一跑（網址帶 job，執行紀錄那一段照樣打開）。
        page.locator("#job-list tr", has_text="中斷").get_by_role("button").click()
        page.wait_for_url(lambda address: f"job={done}" not in address)
        expect(page.locator("#job-result")).to_be_hidden()
        expect(on_tab(page, "#job-resume")).to_be_visible()
        expect(page.locator("#job-select")).to_be_hidden()
        expect(page.locator("#job-stop")).to_be_hidden()
        on_tab(page, "#job-resume").click()
        expect(page.locator("#job-message")).to_have_text("已接續")
        assert len(launcher.launched) == 3
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_late_params_reply_for_the_old_scheme_keeps_the_new_menu(browser: Browser, tmp_path: Path) -> None:
    """#1358 審查：讀甲時甲的 /api/params 晚回；接著讀乙，乙的「之前的搜尋」選單已經出來，甲那一份才回來——
    不准把乙的選單清空（舊回覆要在動畫面之前就放掉）。"""
    data_dir = _data(tmp_path, "other")
    launcher = FakeLauncher()
    held: list[Route] = []
    served: list[str] = []

    def listing(route: Route) -> None:
        # 甲、乙兩次讀到不同的舊搜尋代號：晚回的甲若改到畫面，選單裡會是甲那一個，不只是個數對不對。
        served.append(f"s-ghost-{'ab'[min(len(served), 1)]}")
        route.fulfill(json={"searches": [{"search_id": served[-1], "created_at": "2026-12-01T00:00:00Z",
                                          "scheme_id": "ghost", "stage_one": False, "settings": {}}], "skipped": []})

    def hold_first(route: Route) -> None:
        if held:
            route.continue_()
        else:
            held.append(route)

    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        page.route("**/api/search-jobs/previous", listing)
        page.route("**/api/params", hold_first)
        expect(page.locator("#scheme-pick option")).to_have_count(2)
        _menu(page)
        on_tab(page, "#scheme-pick").select_option(NAME)
        on_tab(page, "#load-scheme").click()
        stale = _wait_held(page, held)
        _menu(page)
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
        expect(page.locator("#previous-pick option")).to_have_count(1)
        expect(page.locator("#previous-pick option")).to_have_attribute("value", "s-ghost-b")
        assert served == ["s-ghost-a", "s-ghost-b"]
        with page.expect_response("**/api/params") as landed:
            stale.continue_()
        landed.value.finished()
        # 甲那一份收下之後放掉，畫面上沒有任何東西會變，沒有「處理完了」的訊號可等：等一段真時間（頁面時鐘是假的，
        # 這一段不受它影響），再斷言選單仍是乙的代號、訊息仍是乙那一份。
        page.wait_for_timeout(300)
        expect(page.locator("#previous-pick option")).to_have_count(1)
        expect(page.locator("#previous-pick option")).to_have_attribute("value", "s-ghost-b")
        assert served == ["s-ghost-a", "s-ghost-b"] and watched.page_errors == []
