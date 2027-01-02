"""#1735：在哪一頁都能一鍵回到正在算的那一跑（頂列「正在算 …　回去看 ▸」、02 沒方案不留空白、
02 打開正在搜擺位的那一份就是算的畫面、執行紀錄「到這一跑 ▸」、04 寫明還在算）。

搜尋與第三階段清單換成假的回覆（只考頁面這一段）；方案是考卷自編的書架腳架房間（flow_project），名字自編，
不是哪一間真的房間。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_browser import _open, _serve as _serve_runner, browser as browser
from tests.engine._gradient_browser_cases import _serve
from tests.engine._fake_launcher import FakeLauncher

NAME = "nav-running-a"  # 正在算的那一份
OTHER = "nav-running-b"  # 別份
JOB = "job-1735"
RUNNING_HREF = f"/search-start?scheme={NAME}&job={JOB}"


def _data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    for name in (NAME, OTHER):
        document = flow_project("stand").model_dump(mode="json") | {"scheme_id": name}
        (data_dir / "schemes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _job(state: str = "searching", *, scheme: str = NAME, stage_one: bool = False) -> dict[str, object]:
    return {"job_id": JOB, "scheme_id": scheme, "stage_one": stage_one, "created_at": 10.0, "state": state,
            "search_id": "s-1735", "actions": {"stop": True}, "steps": [], "state_text": "搜尋中", "summary": "",
            "outer": "", "search_url": ""}


def _listing(*jobs: dict[str, object], busy: str | None = None) -> dict[str, object]:
    return {"jobs": list(jobs), "busy": busy, "busy_problem": None}


def _answer(page: Page, base: str, replies: dict[str, object]) -> None:
    """搜尋與第三階段清單照 replies 回；沒列到的路徑（讀方案、讀排名…）照舊送給真的伺服器。"""
    def answer(route: Route) -> None:
        key = route.request.url.removeprefix(base).split("?")[0]
        if key in replies:
            route.fulfill(json=replies[key])
        else:
            route.continue_()
    page.route(f"{base}/api/search-jobs**", answer)
    page.route(f"{base}/api/gradient/jobs", answer)


def _running() -> dict[str, object]:
    return {"/api/search-jobs": _listing(_job(), busy=JOB), "/api/gradient/jobs": _listing(),
            f"/api/search-jobs/{JOB}/placements": {"trials": [], "rows": []}}


def _idle() -> dict[str, object]:
    return {"/api/search-jobs": _listing(), "/api/gradient/jobs": _listing()}


def test_every_page_shows_the_running_job_and_nothing_when_idle(browser: Browser, tmp_path: Path) -> None:
    """有一場搜擺位在算：四頁頂列都有「正在算 …　回去看 ▸」、連到那一跑、02 那格有小橘點；沒在算時四頁都沒有。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        for path in ("/", "/?step=04", "/searches", f"/search-start?scheme={OTHER}"):
            page.goto(base + path)
            top = page.locator("#top-running")
            expect(top).to_have_text(f"正在算 {NAME} · 搜擺位中　回去看 ▸")
            expect(top).to_have_attribute("href", RUNNING_HREF)
            expect(top).to_have_attribute("title", "搜尋中")
            expect(page.locator(".app-steps a").nth(1).locator(".top-running-dot")).to_have_attribute("aria-label", "正在算")
        replies.update(_idle())
        for path in ("/", "/?step=04", "/searches", f"/search-start?scheme={OTHER}"):
            page.goto(base + path)
            expect(page.locator("#top-running")).to_have_count(0)
        assert watched.page_errors == []


def test_the_top_step_02_from_the_search_log_carries_the_last_opened_scheme(browser: Browser, tmp_path: Path) -> None:
    """先開過 /?scheme=A 再去搜尋紀錄頁：點頂列 02，網址要帶上上次打開的那一份，不留一大片空白。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _idle())
        page.goto(f"{base}/?scheme={NAME}")
        page.goto(f"{base}/searches")
        expect(page.locator(".app-steps a[aria-current]")).to_have_count(0)  # 搜尋紀錄不是 04 結果
        expect(page.locator(".app-top .title.shown")).to_be_visible()
        page.locator(".app-steps a").nth(1).click()
        page.wait_for_url(f"{base}/search-start?scheme={NAME}")
        assert watched.page_errors == []


def test_02_without_a_scheme_offers_the_running_one(browser: Browser, tmp_path: Path) -> None:
    """02 沒帶方案、清單也沒有上次那一份：看得到「還沒打開方案。」與「打開正在算的 … ▸」，平面圖與執行紀錄藏起來；
    下拉寫明哪一份在算。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(f"{base}/search-start")
        expect(page.locator("#ss-empty")).to_be_visible()
        expect(page.locator("#ss-empty")).to_contain_text("還沒打開方案。")
        opening = page.locator("#ss-empty a.ss-running")
        expect(opening).to_have_text(f"打開正在算的 {NAME} ▸")
        expect(opening).to_have_attribute("href", RUNNING_HREF)
        expect(page.locator("#ss-empty button")).to_have_text("選一份方案 ▾")
        expect(page.locator("#ss-plan")).to_be_hidden()
        expect(page.locator("#run-log")).to_be_hidden()
        expect(page.locator("#scheme-pick option")).to_have_text([f"{NAME}　· 正在搜擺位", OTHER])
        assert watched.page_errors == []


def test_opening_the_scheme_that_is_running_locks_the_right_column(browser: Browser, tmp_path: Path) -> None:
    """讀進正在搜擺位的那一份：右欄出現鎖住的說明、欄位停用、頁底不寫紅字；那一跑算完就全部解開。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={NAME}")
        expect(page.locator("#now-front")).to_be_visible()
        expect(page.locator("#ss-locked")).to_contain_text("正在搜擺位：下面是這一跑用的設定，先鎖住。")
        expect(page.locator("#now-front")).to_be_disabled()
        expect(page.locator("#add-keep-out")).to_be_disabled()
        expect(page.locator("#busy-line")).to_be_hidden()
        expect(page.locator("#start")).to_be_disabled()  # 不寫紅字，但機器還被這一跑佔著：照舊不准再開一跑
        expect(page.locator("#ss-tab-cloud")).to_be_enabled()  # 右欄分頁照常能切
        replies["/api/search-jobs"] = _listing(_job("done"))
        page.clock.run_for(5100)
        page.clock.run_for(5100)
        expect(page.locator("#ss-locked")).to_have_count(0)
        expect(page.locator("#now-front")).to_be_enabled()
        expect(page.locator("#add-keep-out")).to_be_enabled()
        assert watched.page_errors == []


def test_the_run_log_button_goes_to_that_run(browser: Browser, tmp_path: Path) -> None:
    """執行紀錄的按鈕改「到這一跑 ▸」：第二階段換到 02 那一跑（網址帶 job），第一階段回 01。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("done")), "/api/gradient/jobs": _listing()}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={OTHER}")
        expect(page.locator("#job-list button")).to_have_text("到這一跑 ▸")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        page.wait_for_url(f"{base}{RUNNING_HREF}")
        expect(page.locator("#job-block")).to_be_visible()
        replies["/api/search-jobs"] = _listing(_job("done", stage_one=True))
        page.goto(f"{base}/search-start?scheme={OTHER}")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        page.wait_for_url(f"{base}/?scheme={NAME}")
        assert watched.page_errors == []


def test_the_results_drawer_says_the_scheme_is_still_running(browser: Browser, tmp_path: Path) -> None:
    """04 結果：這一份方案正在算時多一塊橘框「這份方案還在算：…」，連到那一跑；不在算就不出現；
    搜尋紀錄的入口字換了（「擺位紀錄」，收在「紀錄與復原」裡）、連結不變。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        page.goto(f"{base}/?step=04&scheme={NAME}")
        box = page.locator("#results-running")
        expect(box).to_be_visible()
        expect(box).to_contain_text("這份方案還在算：搜擺位中，算完才有結果列在這裡")
        expect(box.locator("a")).to_have_text("回去看 ▸")
        expect(box.locator("a")).to_have_attribute("href", RUNNING_HREF)
        expect(page.locator("#results-searches")).to_have_text("擺位紀錄")
        expect(page.locator("#results-searches")).to_have_attribute("href", "/searches")
        replies.update(_idle())
        page.goto(f"{base}/?step=04&scheme={NAME}")
        expect(page.locator("#results-running")).to_be_hidden()
        assert watched.page_errors == []


def test_review_fixes_on_the_02_page(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 2、4、5、9 條：鎖著時被放開的欄位會再鎖回去；同一場「接續」後頁底重追、右欄鎖上；
    「選一份方案 ▾」按了選單留著；同一跑還在算時頂列那一顆不重建、鍵盤焦點留著。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("stopped")), "/api/gradient/jobs": _listing(),
                                      f"/api/search-jobs/{JOB}/placements": {"trials": [], "rows": []}}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={NAME}")
        expect(page.locator("#now-front")).to_be_enabled()
        replies["/api/search-jobs"] = _listing(_job(), busy=JOB)  # 同一場被接續：job id 沒變
        page.clock.run_for(5100)
        page.clock.run_for(5100)
        expect(page.locator("#ss-locked")).to_be_visible()
        expect(page.locator("#now-front")).to_be_disabled()
        page.evaluate("document.getElementById('now-front').disabled = false")  # 右欄重畫把它放開
        expect(page.locator("#now-front")).to_be_disabled()
        top = page.locator("#top-running")
        top.focus()
        # 換一句狀態原文，等它真的畫上去（滑過的字換了）才看焦點：不然輪詢還沒回來就先過關（審查 #1736 第 7 條）。
        replies["/api/search-jobs"] = _listing(_job() | {"state_text": "搜尋中（第 2 輪）"}, busy=JOB)
        page.clock.run_for(5100)
        expect(top).to_have_attribute("title", "搜尋中（第 2 輪）")
        expect(top).to_be_focused()
        page.goto(f"{base}/search-start")
        expect(page.locator("#ss-empty")).to_be_visible()
        page.locator("#ss-empty p").first.click()  # 點外面：頂列自動打開的選單收起來
        expect(page.locator("#source-menu")).to_be_hidden()
        page.locator("#ss-empty button").click()
        expect(page.locator("#source-menu")).to_be_visible()
        assert watched.page_errors == []


def test_review_fixes_on_links_and_slow_lists(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 1、3、7、8 條：指名方案的連結帶 data-keep-scheme；右欄存不成時「到這一跑 ▸」留在這一頁；
    頁面自己讀到的方案先於上次打開的那一份；工作清單一直不回，02 照樣讀得進方案。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("done")), "/api/gradient/jobs": _listing()}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={OTHER}")
        page.evaluate("window.pendingSaves = () => Promise.resolve(false)")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        expect(page.locator("#go-message")).to_have_text("右欄有改動沒存成，先處理再換頁")
        expect(page.locator("#go-message")).to_be_visible()  # #job-block 藏著也看得到（審查 #1736 第 8 條）
        assert f"scheme={OTHER}" in page.url
        replies.update(_running())
        page.goto(f"{base}/?scheme={OTHER}")
        expect(page.locator("#top-running")).to_have_attribute("data-keep-scheme", "1")
        page.goto(f"{base}/searches")
        page.evaluate(f"document.body.dataset.scheme = {json.dumps(NAME)}")
        page.locator(".app-steps a").nth(1).click()
        page.wait_for_url(f"{base}/search-start?scheme={NAME}")
        page.unroute(f"{base}/api/gradient/jobs")
        page.route(f"{base}/api/gradient/jobs", lambda route: None)  # 一直不回
        page.goto(f"{base}/search-start?scheme={OTHER}")
        expect(page.locator("#now-front")).to_be_visible(timeout=3000)
        assert watched.page_errors == []


def test_go_back_from_01_with_unsaved_edits_keeps_the_running_scheme(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 1 條：01 開著別份、改了沒存，按頂列「正在算 … 回去看 ▸」、選「不存走」——網址要是正在算的那一份與那一跑，
    不准被 01 的離頁那一問換成開著的這一份（換了就帶著別份的 job 開這一份）。"""
    from tests.engine._input_page_steps import no_autosave, reveal
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(base)
        _open_scheme(page, OTHER)
        no_autosave(page)
        field = reveal(page, "#speaker-left-x")
        field.fill(str(round(float(field.input_value()) + 0.1, 3)))
        field.press("Tab")
        page.locator("#top-running").click()
        expect(page.locator("#leave-edits")).to_be_visible()
        page.get_by_role("button", name="不存走", exact=True).click()
        page.wait_for_url(f"{base}{RUNNING_HREF}")
        assert watched.page_errors == []


def _two_runs(data_dir: Path, older_state: str) -> dict[str, object]:
    """同一份方案兩場：較新的 j-new 做完了（有一組可以用），較舊的 j-old 狀態照 older_state。"""
    document = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    points = document["receiver_set"]["points"]
    placed = {"speakers": {key: {**point, "x": round(point["x"] + 0.1, 6)} for key, point in document["speakers"].items()},
              "receivers": {point["receiver_id"]: point["position_m"] for point in points},
              "primary_m": points[0]["position_m"], "furniture": [], "front_wall": "x0"}
    newer = _job("done") | {"job_id": "j-new", "created_at": 20.0, "search_id": "s-new", "actions": {}}
    older = _job(older_state) | {"job_id": "j-old", "created_at": 10.0, "search_id": "s-old"}
    rows = {"trials": [[0, 0.5]], "rows": [{"trial": 0, "total": 0.25, "ripple_db": 1.0, "seats_db": 1.0, "reflection_db": -12.0,
                                            "params": {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0}}]}
    return {"/api/search-jobs": _listing(newer, older), "/api/gradient/jobs": _listing(),
            "/api/search-jobs/j-new/placements": rows, "/api/search-jobs/j-old/placements": {"trials": [], "rows": []},
            "/api/search-jobs/j-new/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}


def test_use_does_not_write_back_the_finished_run_when_an_older_one_was_resumed(browser: Browser, tmp_path: Path) -> None:
    """審查 #1736 第 1 條：看著做完的新一場，別的分頁把舊的一場接續了（輪詢還沒換過去）——按「用第 1 組」不准照新一場寫回、
    不准進 03，講明另一場正在搜擺位。"""
    data_dir = _data(tmp_path)
    before = (data_dir / "schemes" / f"{NAME}.json").read_bytes()
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies = _two_runs(data_dir, "stopped")
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        replies["/api/search-jobs"] = _two_runs(data_dir, "searching")["/api/search-jobs"]
        go.click()
        expect(page.locator("#pr-note")).to_contain_text("另一場正在搜擺位")
        assert "step=03" not in page.url
        assert (data_dir / "schemes" / f"{NAME}.json").read_bytes() == before
        assert watched.page_errors == []


def test_links_wait_for_every_queued_save_and_say_why_they_stayed(browser: Browser, tmp_path: Path) -> None:
    """審查 #1736 第 2、3 條：02「這份方案正在挑材料：去看 ▸」走同一支跳頁（帶 data-keep-scheme、先等存檔）；
    等第一筆的時候又排進第二筆，第二筆存不成就不走，連結旁邊講一句為什麼。
    連結自己先問一次有沒有排著的（決定要不要攔下這一下），那一次不算一輪；迴圈第一輪存好、第二輪存不成（第二輪 b3）。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        gradient = {"job_id": "g-1735", "scheme_id": OTHER, "state": "searching", "state_text": "搜尋中", "created_at": 30.0}
        _answer(page, base, {"/api/search-jobs": _listing(), "/api/gradient/jobs": _listing(gradient)})
        page.goto(f"{base}/search-start?scheme={OTHER}")
        link = page.locator("#scheme-message a")
        expect(link).to_have_text("去看 ▸")
        expect(link).to_have_attribute("data-keep-scheme", "1")
        page.evaluate("""() => { let asked = 0;
          window.pendingSaves = () => { asked += 1; return asked <= 2 ? Promise.resolve(true) : asked === 3 ? Promise.resolve(false) : null; }; }""")
        page.evaluate("window.openSearchSource()")  # 這一句住在頂列方案框裡
        link.click()
        expect(page.locator("#scheme-message .go-why")).to_have_text("右欄有改動沒存成，先處理再走")
        assert f"scheme={OTHER}" in page.url and "/gradient" not in page.url
        assert watched.page_errors == []


def test_the_lock_holds_until_a_scheme_is_read_and_judged(browser: Browser, tmp_path: Path) -> None:
    """審查 #1736 第 4、5 條與第二輪 b1、b4：鎖著正在搜擺位的甲，換讀一份讀不到的——鎖照樣留著（天雲停用、「＋ 禁區」停用），
    改動不准趁沒有方案時存回甲；再換讀沒在算的乙，讀的路上照樣鎖著，讀好、頁底替乙判定之後才放下，「＋ 禁區」照乙的規矩打開。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(f"{base}/search-start?scheme={NAME}")
        expect(page.locator("#ss-locked")).to_be_visible()
        expect(page.locator("#cloud-on")).to_be_disabled()
        page.evaluate("""() => { const pick = document.getElementById('scheme-pick');
          pick.append(new Option('ghost-1736', 'ghost-1736')); pick.value = 'ghost-1736';
          document.getElementById('load-scheme').click(); }""")
        expect(page.locator("#scheme-message")).not_to_contain_text("正在讀方案")
        page.clock.run_for(5100)
        assert page.evaluate("document.body.dataset.ssRunning") == "1"
        expect(page.locator("#cloud-on")).to_be_disabled()
        expect(page.locator("#add-keep-out")).to_be_disabled()
        held: list[Route] = []
        page.route(f"{base}/api/search-jobs/schemes/{OTHER}", lambda route: held.append(route))
        with page.expect_request(lambda request: request.url.endswith(f"/api/search-jobs/schemes/{OTHER}")):
            page.evaluate(f"""() => {{ document.getElementById('scheme-pick').value = {json.dumps(OTHER)};
              document.getElementById('load-scheme').click(); }}""")
        expect(page.locator("#cloud-on")).to_be_disabled()  # 讀乙的路上：天雲照樣鎖著（第二輪 b1）
        assert page.evaluate("document.body.dataset.ssRunning") == "1"
        held[0].continue_()
        expect(page.locator("#ss-locked")).to_have_count(0)
        assert page.evaluate("document.body.dataset.ssRunning") is None
        expect(page.locator("#add-keep-out")).to_be_enabled()
        assert watched.page_errors == []


def test_the_top_bar_note_goes_with_its_link(browser: Browser, tmp_path: Path) -> None:
    """第二輪 b2：頂列「回去看 ▸」存不成時旁邊那一句，那一跑算完（那一顆收掉）就跟著收掉，不留在頂列。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={OTHER}")
        page.evaluate("window.pendingSaves = () => Promise.resolve(false)")
        page.locator("#top-running").click()
        expect(page.locator(".app-top .go-why")).to_have_text("右欄有改動沒存成，先處理再走")
        replies.update(_idle())
        page.clock.run_for(5100)
        expect(page.locator("#top-running")).to_have_count(0)
        expect(page.locator(".app-top .go-why")).to_have_count(0)
        assert watched.page_errors == []


def test_a_result_page_that_did_not_finish_still_carries_its_scheme(browser: Browser, tmp_path: Path) -> None:
    """審查 #1736 第 6 條：結果頁那一次沒寫出結果（狀態不明／失敗／停掉）時也寫明是哪一份方案，頂列 02 帶這一份，
    不退回上次打開的別份。"""
    run_id = "f" * 32
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _idle())
        page.route(f"{base}/api/results/{run_id}", lambda route: route.fulfill(status=404, json={"run_unknown": True, "error": "考卷：狀態不明"}))
        page.route(f"{base}/api/runs/{run_id}", lambda route: route.fulfill(json={"scheme_id": NAME}))
        page.goto(f"{base}/?scheme={OTHER}")  # 上次打開的是別份
        page.goto(f"{base}/results/{run_id}")
        page.wait_for_function(f"document.body.dataset.scheme === {json.dumps(NAME)}")
        page.locator(".app-steps a").nth(1).click()
        page.wait_for_url(f"{base}/search-start?scheme={NAME}")
        assert watched.page_errors == []


def _calc(run: str, scheme: str = NAME, **more: object) -> dict[str, object]:
    """一筆正在跑的「直接算一次」，欄位照 jobs.py 回的那幾格；沒有上次的紀錄時只有參考時間。"""
    return {"run_id": run * 32, "scheme_id": scheme, "status": "running", "elapsed_s": 12.4, "reference_s": 360} | more


def test_a_plain_calculation_is_on_every_other_page_and_can_be_stopped(browser: Browser, tmp_path: Path) -> None:
    """#2262：03 按了「直接算」就走開：別頁頂列寫哪一間、跑多久、上次約多久，秒數自己走、那一格不重建；停得掉、點了回那一間的 03。
    有一次輪詢沒回也不重建（#2284）。沒有上次的紀錄寫「參考」。程式自己接著算的（原牆基準、放進 04 後的整理）不列。"""
    own = {"zone_baseline_for": "c" * 32}, {"adopted_from_gradient_job": "d" * 32}
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page, stops, lost = watched.page, list[str](), list[str]()
        silent = False
        running = [_calc("b", OTHER, **own[0]), _calc("e", OTHER, **own[1]),
                   _calc("a", reference_s=40, reference_label="上一次算這份方案量到的")]
        _answer(page, base, _idle())

        def listing(route: Route) -> None:
            if silent:
                lost.append(route.request.url)
                route.abort()
            else:
                route.fulfill(json={"running": running, "recent": None})
        page.route(f"{base}/api/runs", listing)

        def stop(route: Route) -> None:
            stops.append(route.request.url.removeprefix(base))
            running.clear()
            route.fulfill(json={"status": "stopped"})
        page.route(f"{base}/api/runs/*/stop", stop)
        for path in ("/searches", f"/search-start?scheme={OTHER}", f"/gradient?scheme={OTHER}", "/materials"):
            page.goto(base + path)
            chip = page.locator("#top-calc")
            expect(chip.locator("a")).to_have_text(re.compile(rf"^單次計算中{NAME}1[2-9] 秒上次約 40 秒$"))
            expect(chip.locator("a")).to_have_attribute("href", f"/?scheme={NAME}&step=03")
            expect(page.locator("#top-running")).to_have_count(0)  # 搜尋那一格照舊只講搜尋
        button = chip.locator("button")
        button.focus()
        page.clock.run_for(9000)  # 跨過一次輪詢
        assert button.evaluate("node => node === document.activeElement")
        # 輪詢等 4 秒沒回就放棄，假時鐘連這 4 秒一起快轉：沒問到不等於沒在算，那一格照舊留著（雲端回得慢就是這樣紅的）。
        silent = True
        page.clock.run_for(9000)
        assert lost and page.evaluate("document.activeElement.matches('#top-calc button')")
        silent = False
        running[-1] = _calc("a", elapsed_s=130.0)
        page.clock.run_for(5100)
        expect(chip.locator("a")).to_contain_text("2 分 1")
        expect(chip.locator("a")).to_contain_text("參考約 6 分")
        assert button.evaluate("node => node === document.activeElement")  # 問到新的秒數也是就地換
        button.click()
        expect(chip).to_have_count(0)
        assert stops == [f"/api/runs/{'a' * 32}/stop"]
        assert watched.page_errors == []


def test_pressing_calculate_says_so_at_once_and_a_refusal_puts_the_buttons_back(browser: Browser, tmp_path: Path) -> None:
    """#2262：03 按下「直接算」還沒開算之前頁底與頂列就寫「送出中」；伺服器不收就放掉、那兩顆回來；開算了換成跑了幾秒，
    切到 01 頂列還在，按了回 03。秒數是就地換的；計時與停止全頁只有頂列那一處，頁底那一顆只寫「計算中…」、按不下去。"""
    data_dir = _data(tmp_path)
    with (_serve_runner(data_dir, (sys.executable, "-c", "import time; time.sleep(60)")) as base,
          _open(browser, f"{base}/?scheme={NAME}&step=03") as watched):
        page, held = watched.page, list[Route]()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        calc, chip = page.locator("#zone-page-calc"), page.locator("#top-calc")
        idle = calc.inner_text()
        expect(chip).to_have_count(0)
        page.route(f"{base}/api/runs", lambda route: held.append(route) if route.request.method == "POST" else route.continue_())
        for refuse in (True, False):
            calc.click()
            expect(calc).to_have_text("送出中…")
            expect(calc).to_be_disabled()
            expect(chip).to_contain_text("送出中…")
            while not held:
                page.wait_for_timeout(20)
            if refuse:
                held.pop().fulfill(status=409, json={"error": "考卷：這一次不收"})
                expect(calc).to_have_text(idle, use_inner_text=True)
                expect(calc).to_be_enabled()
                expect(chip).to_have_count(0)
                expect(page.locator("#zone-page-said")).to_contain_text("考卷：這一次不收")
            else:
                held.pop().continue_()
        expect(calc).to_have_text("計算中…")
        expect(calc).to_be_disabled()
        chip.locator("button").evaluate("node => { window.stopButton = node; }")
        expect(chip).to_contain_text(re.compile(r"單次計算中[2-9] 秒參考約 6 分"))
        assert page.evaluate("document.querySelector('#top-calc button') === window.stopButton")
        expect(page.get_by_text(re.compile(r"^\d+ 秒$")).locator("visible=true")).to_have_count(1)
        expect(page.get_by_role("button", name=re.compile("停止"))).to_have_count(1)
        page.locator(".app-steps a").first.click()
        expect(page.locator("#zone-page")).to_be_hidden()
        page.evaluate("window.samePage = true")
        chip.locator("a").click()
        expect(page.locator("#zone-page")).to_be_visible()
        assert page.evaluate("window.samePage")  # 就在這一頁換步驟，不重新載入
        chip.locator("button").click()
        expect(chip).to_have_count(0)
        assert watched.page_errors == []


def test_the_material_page_is_shown_after_03_not_as_03(browser: Browser, tmp_path: Path) -> None:
    """#2262：最佳化材料那一頁，頂列是「‹ 03 材料｜最佳化材料」，目前這一頁是後面那一格；03 那一格按了回那一間的 03。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        current = page.locator(".app-steps [aria-current=page]")
        expect(current).to_have_text("最佳化材料")
        assert current.evaluate("node => node.previousElementSibling.textContent") == "‹ 03 材料"
        expect(page.locator(".app-top .title.shown")).to_have_count(0)
        page.locator(".app-steps a").nth(2).click()
        page.wait_for_url(f"{base}/?scheme={NAME}&step=03")
        expect(page.locator("#zone-page")).to_be_visible()
        assert watched.page_errors == []
