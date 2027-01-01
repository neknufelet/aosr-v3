"""#2216：看哪一次、「回 03」回到哪一間、書籤怎麼寫，以及更新與開跑的回覆晚到時畫面不准亂跳、不准漏掉。

後端是真的，只有「開服務」那一層是假的。考卷扣住或弄壞某一條讀取，看畫面在每一刻指到哪裡。
現在換房間就是整頁換網址，沒有「同一頁換方案、舊預覽晚到」那回事了；別間的紀錄仍然可以在同一頁點開。
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._direct_gui_cases import (
    JOBS, RUNS, _direct_data, _direct_folder, _direct_jobs, _direct_press, _direct_room, _direct_stopped, _direct_visit, _flush,
    _hold, _pause, _polled, _release, _reply_from, _same_path, _until, browser as browser,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, STATUS, _design, _scheme
from tests.engine._gradient_page_steps import back_to_map, open_records, pick_record

GO, BACK = "#plan-foot .finish-go", ".app-steps .app-back"
SECOND, THIRD = "birch-gallery", "cedar-studio"
START = f"/api/gradient/schemes/{NAME}/start"


def _rooms(tmp_path: Path) -> Path:
    """三間房：平常那一間，跟另外兩間（自編的名字）。"""
    data_dir = _direct_data(tmp_path)
    for name in (SECOND, THIRD):
        _direct_room(data_dir, _scheme().model_copy(update={"scheme_id": name}),
                     _design({"x0": {"r0_c0": "search"}}).model_copy(update={"scheme_id": name}))
    return data_dir


def _stopped(data_dir: Path, launcher: FakeLauncher, name: str) -> str:
    """那一間有一次停在半路的紀錄。"""
    jobs = _direct_jobs(data_dir, launcher, 1)
    job = _direct_press(jobs, name)
    _direct_stopped(jobs, launcher, job)
    return job


def _files(data_dir: Path) -> dict[Path, bytes]:
    """方案、做法、工作紀錄的每一個檔。"""
    return {path.relative_to(data_dir): path.read_bytes()
            for folder in ("schemes", "designs", "gradient") for path in (data_dir / folder).rglob("*") if path.is_file()}


def _broken(page: Page, *paths: str) -> None:
    """這幾條讀取都讀不到。"""
    for path in paths:
        page.route(_same_path(path), lambda route: route.fulfill(status=503, json={"error": "暫時讀不到"}))


def _mended(page: Page, *paths: str) -> None:
    for path in paths:
        page.route(_same_path(path), lambda route: route.continue_())


def _back_is(page: Page, room: str) -> None:
    expect(page.locator(BACK)).to_have_attribute("href", f"/?scheme={room}&step=03")


def _query(page: Page) -> dict[str, list[str]]:
    return parse_qs(urlsplit(page.url).query)


def _opened_03(page: Page, room: str) -> None:
    """按「回 03」，真的打開的是那一間。"""
    page.locator(BACK).click()
    page.wait_for_function("name => document.body.dataset.inputReady === 'true' && openedId === name", arg=room)


def _start_held(page: Page) -> list[Route]:
    """按開始，扣住不回。"""
    held = _hold(page, START)
    page.locator(GO).click()
    _until(page, lambda: held)
    return held


# ---- 回 03 回到哪一間 ----

def test_going_back_to_03_follows_the_run_on_screen(browser: Browser, tmp_path: Path) -> None:
    """在甲這一間點開乙的舊紀錄：回 03 回到乙，重整、上一頁都一樣；從右上角換到丙才回丙，不再是那一次。看來看去不改任何檔。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    job = _stopped(data_dir, launcher, SECOND)
    before = _files(data_dir)
    with _direct_visit(browser, data_dir, launcher) as tab:
        page, title = tab.page, tab.page.locator("#job-title")
        _back_is(page, NAME)
        pick_record(page, job)
        for again in (False, True):
            if again:
                page.reload()
            expect(title).to_contain_text(f"這一次：{SECOND}")
            _back_is(page, SECOND)
            assert page.locator("#room-menu-button").inner_text().startswith(NAME)
        _opened_03(page, SECOND)
        page.go_back()
        expect(title).to_contain_text(f"這一次：{SECOND}")
        page.locator("#room-menu-button").click()
        page.locator("#room-others").click()
        page.locator(f"#room-list a[href*='{THIRD}']").click()
        _back_is(page, THIRD)
        page.reload()
        _back_is(page, THIRD)
        expect(title).to_be_empty()
        _opened_03(page, THIRD)
    assert _files(data_dir) == before


def test_a_bookmark_goes_back_to_the_room_of_the_run_itself(browser: Browser, tmp_path: Path) -> None:
    """舊書籤只記工作、或記著別間、或記對：都以那一次實際所屬的房間為準；只記工作時不替人選房間。工作已經不在了，
    就退回書籤那一間，連房間都沒有就回輸入頁，不會點不動。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    job = _stopped(data_dir, launcher, NAME)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?job={job}", missed=(404,)) as tab:
        page = tab.page
        for scheme in ("", f"scheme={SECOND}&", f"scheme={NAME}&"):
            page.goto(f"{tab.base}/gradient?{scheme}job={job}")
            expect(page.locator("#job-title")).to_contain_text(f"這一次：{NAME}")
            _back_is(page, NAME)
            expect(page.locator("#start-block")).to_be_visible(visible=scheme == f"scheme={SECOND}&")
        _opened_03(page, NAME)
        for scheme in (f"scheme={SECOND}&", ""):
            page.goto(f"{tab.base}/gradient?{scheme}job=0123456789abcdef")
            expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
            if scheme:
                _back_is(page, SECOND)
            else:
                expect(page.locator(BACK)).to_have_attribute("href", "/?step=03")


def test_the_way_back_is_right_while_the_answers_are_still_on_the_way(browser: Browser, tmp_path: Path) -> None:
    """書籤的房間記錯了，正確的那一間從最先到的地方認：清單先到照清單（清單第一筆是別間也不拿錯）、單筆先到照單筆、
    兩個都還沒到就照網址上記過的那一格。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    job = _stopped(data_dir, launcher, NAME)
    newer = _stopped(data_dir, launcher, SECOND)
    one, detail = f"{JOBS}/{job}", f"{RUNS}/{job}/detail"
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={SECOND}", missed=(503,)) as tab:
        page, wrong = tab.page, f"{tab.base}/gradient?scheme={SECOND}&job={job}"
        held = _hold(page, one)
        page.goto(wrong, wait_until="domcontentloaded")
        _until(page, lambda: held)
        _back_is(page, NAME)
        assert page.locator("#job-title").text_content() == ""
        rows = page.request.get(f"{tab.base}{JOBS}").json()["jobs"]
        assert [row["job_id"] for row in rows] == [newer, job]
        saved = page.url
        assert _query(page)["jobScheme"] == [NAME]

        waiting = _hold(page, JOBS)
        page.goto("about:blank")
        page.goto(saved, wait_until="domcontentloaded")
        _until(page, lambda: waiting)
        _back_is(page, NAME)
        assert page.url == saved

        _broken(page, JOBS)
        _mended(page, one)
        progress = _hold(page, detail)
        page.goto("about:blank")
        page.goto(wrong, wait_until="domcontentloaded")
        _until(page, lambda: progress)
        _back_is(page, NAME)
        _release(page, progress)
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{NAME}")


@pytest.mark.parametrize("saved", ["", f"&jobScheme={SECOND}"])
def test_a_wrong_bookmark_is_corrected_once_the_list_can_be_read(browser: Browser, tmp_path: Path, saved: str) -> None:
    """單筆與清單都讀不到：先照書籤那一間；清單讀得到了，單筆還是讀不到，返回與網址都改成那一次真正的房間，點得過去。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    job = _stopped(data_dir, launcher, NAME)
    _stopped(data_dir, launcher, SECOND)
    with _direct_visit(browser, data_dir, launcher, "/gradient", missed=(503,)) as tab:
        page = tab.page
        _broken(page, JOBS, f"{JOBS}/{job}")
        page.goto(f"{tab.base}/gradient?scheme={SECOND}&job={job}{saved}", wait_until="domcontentloaded")
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        _back_is(page, SECOND)
        _mended(page, JOBS)
        _polled(page)
        open_records(page)
        expect(page.locator(f"#job-list tr[data-job='{job}']")).to_be_visible()
        _back_is(page, NAME)
        assert _query(page) == {"scheme": [SECOND], "job": [job], "jobScheme": [NAME]}
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        _opened_03(page, NAME)


# ---- 開始的回覆晚到 ----

def test_a_late_start_leaves_the_screen_where_it_is_and_still_shows_up_in_the_list(browser: Browser, tmp_path: Path) -> None:
    """按了開始、回覆還沒到就去看別間的紀錄：開成了也不把畫面搶回來，網址、返回都不變；清單馬上重讀，看得到新開的那一次。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    old = _stopped(data_dir, launcher, SECOND)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}") as tab:
        page = tab.page
        _pause(page)  # 清單重讀不是剛好輪到更新
        held = _start_held(page)
        pick_record(page, old)
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{SECOND}")
        _flush(page)
        chosen = page.url
        with page.expect_response(_reply_from(JOBS)):
            _release(page, held)
        expect(page.locator("#job-list").get_by_text(NAME, exact=True)).to_be_visible()
        assert page.url == chosen and page.evaluate("selectedJob") == old
        _back_is(page, SECOND)
        assert len(launcher.launched) == 2


def test_a_start_that_failed_is_told_to_the_room_it_was_for(browser: Browser, tmp_path: Path) -> None:
    """沒開成的回覆到之前就去看別筆紀錄：回到這一間還看得到原因、照樣能再按；看過原因之後才點進別筆，那一句就收掉，
    之後的更新也不會寫回來。伺服器壞掉、能用的卡剛變了（回覆附上新的那一份）都一樣。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    old = _stopped(data_dir, launcher, SECOND)
    elsewhere = f"aosr-gradient-{'9' * 32}-0-gpu0"
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409, 500)) as tab:
        page, said = tab.page, tab.page.locator("#start-message")
        for kind, reason in (("broken", "考卷說的原因"), ("changed", "能用的卡剛變了")):
            for looked in ("before", "after"):
                launcher.active.discard(elsewhere)
                _polled(page)
                expect(page.locator(GO)).to_be_enabled()
                held = _start_held(page)
                if looked == "before":
                    pick_record(page, old)
                    expect(page.locator("#job-title")).to_contain_text(f"這一次：{SECOND}")
                with page.expect_response(_reply_from(START)):
                    if kind == "broken":
                        held[0].fulfill(status=500, json={"error": reason})
                    else:
                        launcher.active.add(elsewhere)
                        held[0].continue_()
                _flush(page)
                if looked == "after":
                    expect(said).to_contain_text(reason)
                    pick_record(page, old)
                    expect(said).to_be_empty()
                    _polled(page)
                back_to_map(page)
                expect(said).to_contain_text(reason) if looked == "before" else expect(said).to_be_empty()
                page.goto(f"{tab.base}/gradient?scheme={NAME}")
        assert len(launcher.launched) == 1


def test_a_run_just_opened_belongs_to_the_room_the_reply_names(browser: Browser, tmp_path: Path) -> None:
    """開成了、清單與單筆都還讀不到：返回與網址先照開跑回覆裡寫的那一間。"""
    data_dir, launcher = _rooms(tmp_path), FakeLauncher()
    with _direct_visit(browser, data_dir, launcher, missed=(503,)) as tab:
        page = tab.page
        held = _start_held(page)
        accepted = held[0].fetch().json()
        _broken(page, JOBS, f"{JOBS}/{accepted['job_id']}")
        held[0].fulfill(json=accepted | {"scheme_id": SECOND})
        _back_is(page, SECOND)
        assert _query(page)["jobScheme"] == [SECOND] and _query(page)["job"] == [accepted["job_id"]]
        _until(page, lambda: tab.missed)


# ---- 每 5 秒的更新 ----

def test_an_old_empty_list_does_not_clear_the_run_just_opened(browser: Browser, tmp_path: Path) -> None:
    """按開始之前就送出去的清單晚到、上面什麼都沒有：剛開的進度、停止與紀錄照舊留著，也還知道機器在忙，不會又亮起「開始」。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    with _direct_visit(browser, data_dir, launcher) as tab:
        page = tab.page
        _pause(page)
        empty = page.request.get(f"{tab.base}{JOBS}").json()
        assert empty["jobs"] == []
        held: list[Route] = []
        page.route(_same_path(JOBS), lambda route: held.append(route), times=1)
        page.evaluate("() => { window.__late = refreshJobs(); }")
        _until(page, lambda: held)
        page.locator(GO).click()
        expect(page.locator("#job-stop")).to_be_visible()
        job = str(page.evaluate("selectedJob"))
        listed = page.locator(f'#job-list tr[data-job="{job}"]')
        expect(listed).to_have_count(1)  # 開跑後重問的那一份清單已經到了，紀錄裡有這一次
        page.wait_for_function("job => machineBusy?.job_id === job", arg=job)
        _direct_folder(data_dir, job, STATUS)
        held[0].fulfill(json=empty)
        page.evaluate("() => window.__late")
        _flush(page)
        assert page.locator("#job-stop").is_visible() and page.locator("#start").count() == 0
        assert listed.count() == 1 and page.evaluate("machineBusy?.job_id") == job
        _polled(page)
        expect(page.locator("#plan-foot")).to_contain_text("正在最佳化材料")
        assert len(launcher.launched) == 1


def test_an_update_due_while_the_last_one_is_out_is_made_up(browser: Browser, tmp_path: Path) -> None:
    """上一次更新還沒回來又輪到：不能跳過，放行後要補做一次；跳過的話「開始」可能一直不亮。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    with _direct_visit(browser, data_dir, launcher) as tab:
        page = tab.page
        _pause(page)
        held: list[Route] = []
        page.route(_same_path(JOBS), lambda route: held.append(route), times=1)
        before = tab.asked.count(JOBS)
        page.evaluate("() => { poll(); }")  # 每 5 秒叫的就是這一支；頁首自己也會問同一條清單，推時鐘分不出是誰問的
        _until(page, lambda: held)
        page.evaluate("() => { poll(); }")
        _flush(page)
        assert tab.asked.count(JOBS) == before + 1
        held[0].continue_()
        _until(page, lambda: tab.asked.count(JOBS) > before + 1)
        page.wait_for_function("() => !polling")
        _flush(page)
        assert tab.asked.count(JOBS) == before + 2
