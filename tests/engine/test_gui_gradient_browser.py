"""真瀏覽器考第三階段搜尋頁（#1106，#1082 段 1-6b）：選方案、開跑選項、預覽、沒替身先建、開跑、進度、停止、接續、
失敗原文、終點、存成方案接結果頁；替身被准用閘門拒收時叫人重建；材料庫的材料替身沒訓練過時說要重建（#1082 段 2-3c）。

開服務那一層換成假的（搜尋與建替身都不真跑，考卷自己寫離開碼、帳本、狀態檔假裝它們跑到哪），一般計算的執行程式是
「什麼都不做」的 Python。輪詢用瀏覽器假時鐘快轉，不真等 5 秒。截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pytest
import uvicorn
from playwright.sync_api import Browser, Locator, Page, Route, expect

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.surrogate_files import FIXED_ROUNDS_FILE, PROGRESS_FILE, FixedCheckRound, RoundRecord, SurrogateProgress
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX
from aosr.gui.surrogate_slots import SLOTS_DIR
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import read_design, write_design
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine._gradient_page_steps import (
    back_to_map, first_refusal_held_in_its_reread, open_another, pick_record, says_what_the_result_page_says,
    yes_answered_while_another_read_is_on_its_way,
)
from tests.engine.test_gui_browser import NEVER_MATCHES, RAW_VALUES, Watched, _open, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_gradient_jobs import (
    NAME, SEARCH, FakeLauncher, Record, _design, _finish, _jobs, _place_surrogate, _scheme,
)
from tests.engine.test_material_gradient_library import _optimizable
from tests.engine.test_gui_vpr_stage3 import UNSMOOTHED_OBJECTIVE, books_of, scored_with

POLL_MS = 5000
NOTE = "注意：材料 my_wool 的空腔不調（固定 0.05 m）"
FAILURE = "梯度搜尋接續失敗：MaterialsRefused：使用者材料庫快照被改過（SHA-256 不同），拒收"
REFUSED = "梯度搜尋開始失敗：ReducedModelNotValidated：替身讀不進來或對不上，拒用：物理身分不同"


def _axis_scheme() -> Scheme:
    """建替身要低頻軸（沒有的方案網頁照實拒建）；格子代號吃低頻軸，替身也照這一份放。"""
    base = _scheme()
    return base.model_copy(update={"scene": base.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})


def _data(tmp_path: Path, *, surrogate: bool = True) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    (data_dir / "designs").mkdir()
    scheme = _axis_scheme()
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, _design(SEARCH), scheme)
    if surrogate:
        _place_surrogate(data_dir, scheme)
    return data_dir


@contextmanager
def _serve(data_dir: Path, launcher: FakeLauncher, *, settings: Path | None = None, cards: int | None = None) -> Iterator[str]:
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher,
                                 runner=(sys.executable, "-c", "pass"), gradient_settings=settings,
                                 gpu_cards=None if cards is None else lambda: cards))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("本機網頁沒有起來")
        time.sleep(0.05)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def _shot(page: Page, name: str) -> None:
    folder = os.environ.get("AOSR_SHOTS")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


def _tick(page: Page) -> None:
    page.clock.run_for(POLL_MS)


def _view(jobs: GradientJobs, job_id: str) -> Record:
    return jobs.get(job_id)


def _asked(page: Page, job_id: str, button: Locator, words: str) -> None:
    """按下去之後伺服器先不停、回要問的那一句（#2137）：核是這一跑的停止、回的是問句，視窗上寫的就是那一句。"""
    with page.expect_response(lambda reply: reply.status == 409) as got:
        button.click()
    assert urlsplit(got.value.url).path == f"/api/gradient/jobs/{job_id}/stop" and words in got.value.json()["stop_asks"]
    expect(page.locator("#stop-ask")).to_contain_text(words)


def _drop_asks(watched: Watched, job_id: str, times: int) -> None:
    """整頁沒做成的回覆只准是停止先問的那幾次，次數也要剛好；瀏覽器替每一次印的那一行才拿掉，其他錯誤留給 :func:`_clean` 紅。"""
    assert watched.failed_responses == [f"409 /api/gradient/jobs/{job_id}/stop"] * times
    for _ in range(times):
        watched.console_errors.remove("Failed to load resource: the server responded with a status of 409 (Conflict)")


@pytest.mark.parametrize("extra", ["another address", "once more", "another error that says 409", "nothing"])
def test_only_the_expected_stop_question_is_excused(extra: str) -> None:
    """抓主控台裡有「409」就整批放過：別的網址、多一次、別的錯誤剛好帶這幾個字，都要紅。"""
    line, stop = "Failed to load resource: the server responded with a status of 409 (Conflict)", "409 /api/gradient/jobs/abc/stop"
    more = {"another address": (line, "409 /api/gradient/jobs/abc/resume"), "once more": (line, stop),
            "another error that says 409": ("TypeError: 409", None), "nothing": (None, None)}[extra]
    watched = Watched(cast(Page, None), console_errors=[line, *filter(None, more[:1])], failed_responses=[stop, *filter(None, more[1:])])
    caught = False
    try:
        _drop_asks(watched, "abc", 1)
        caught = watched.console_errors != []
    except AssertionError:
        caught = True
    assert caught == (extra != "nothing")


def _clean(page: Page, errors: list[str]) -> None:
    assert errors == []
    # 換新外框（#1287）後頁面分左欄（設定）與中間（main）兩塊、連線狀態在頂列：整份 body 都要乾淨，不只 main。
    text = page.locator("body").inner_text()
    assert not RAW_VALUES.search(text), RAW_VALUES.search(text)


def test_no_surrogate_builds_one_with_the_chosen_budget_and_can_stop(browser: Browser, tmp_path: Path) -> None:
    """沒有替身時「開始挑材料」可按、小字在；在進階填預算後按開始會先準備、顯示進度 N/M 並鎖住預算；停止後解鎖回預設且不接續。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#plan-block")).to_be_visible()
        # 房間圖取代代號表（老闆 11-29）：交給搜尋的兩區畫成「程式挑」。
        expect(page.locator(".zm-zone.search")).to_have_count(2)
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#prepare-hint")).to_be_visible()
        expect(page.locator("#prepare-hint")).to_contain_text("這份切法第一次最佳化，會先自己準備資料")
        page.locator("#run-options summary").click()
        expect(page.locator("#max-full-solves")).to_have_value("1000")
        page.locator("#max-full-solves").fill("1500")
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：匯出完整模型")
        unit, argv, _, _ = launcher.launched[-1]
        assert "surrogate" in unit and argv[argv.index("--max-full-solves") + 1] == "1500"
        assert "--stop-residual" not in argv
        build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
        work = data_dir / SLOTS_DIR / "builds" / build_id / "work"
        work.mkdir(parents=True)
        (work / PROGRESS_FILE).write_text(_progress(time.time()).model_dump_json(), encoding="utf-8")
        _tick(page)
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 96/1500")
        _device_warning_follows_progress(page, url, build_id, work)
        expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
        # 準備中重開頁面（#1119、#1742）：進度與停止鈕照樣在，進階兩格換成這一份另填的值並鎖住。
        page.reload()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 96/1500")
        page.locator("#run-options summary").click()
        expect(page.locator("#max-full-solves")).to_have_value("1500")
        expect(page.locator("#max-full-solves")).to_be_disabled()
        expect(page.locator("#stop-residual")).to_be_disabled()
        _shot(page, "1119-surrogate-reopened-budget")
        page.locator("#scheme-pick").dispatch_event("change")
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 96/1500")
        expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
        _shot(page, "1-6b-1-surrogate-building")
        page.locator("#stop-prepare").click()
        expect(page.locator("#prepare-progress")).to_contain_text("停止中")
        assert launcher.stopped == [unit]
        # 準備真的停了（服務不在了）：不接續開跑，兩格放回預設、解鎖，下一次不會悄悄帶這一份另填的 1500。
        launcher.active.discard(unit)
        _tick(page)
        expect(page.locator("#start-message")).to_contain_text("已停止準備")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        expect(page.locator("#max-full-solves")).to_have_value("1000")
        expect(page.locator("#stop-residual")).to_be_enabled()
        assert len(launcher.launched) == 1
        _clean(page, watched.page_errors + watched.console_errors)


def _device_warning_follows_progress(page: Page, base: str, build_id: str, work: Path) -> None:
    """沒用顯卡就提醒（#1591）：建模 API 依進度檔回 device_warning，記顯卡就沒有。"""
    reply = page.request.get(f"{base}/api/gradient/surrogates/{build_id}").json()
    assert reply["device_warning"] and "沒用顯卡（舊紀錄沒寫原因）" in reply["device_warning"]
    on_gpu = _progress(time.time()).model_copy(update={"device": "gpu", "device_reason": "顯卡剩 9000 MiB"})
    (work / PROGRESS_FILE).write_text(on_gpu.model_dump_json(), encoding="utf-8")
    assert page.request.get(f"{base}/api/gradient/surrogates/{build_id}").json()["device_warning"] is None
    (work / PROGRESS_FILE).write_text(_progress(time.time()).model_dump_json(), encoding="utf-8")
    assert page.request.get(f"{base}/api/gradient/surrogates/{build_id}").json()["device_warning"] is not None


def _progress(now: float) -> SurrogateProgress:
    """建模第二輪做完的進度（數字同建替身考卷那一份，只有完整解上限換成這一份另填的 1500）：推估量得到速度。"""
    return SurrogateProgress.model_validate({
        "phase": "building", "started_at": now - 120.0, "phase_started_at": now - 110.0, "updated_at": now - 5.0,
        "workers": 4, "patches": 7, "dofs": 3389, "axis_points": 94, "training_sets": 41, "holdout_sets": 9,
        "max_full_solves": 1500, "stop_residual": 0.001, "full_solves": 96, "rank": 267, "snapshot_seconds": 48.0,
        "rounds": [RoundRecord(round=0, full_solves=64, rank=200, max_residual=0.5, elapsed_s=40.0),
                   RoundRecord(round=1, full_solves=96, rank=267, max_residual=0.02, elapsed_s=70.0)]})


def _preview_and_start(page: Page, launcher: FakeLauncher) -> str:
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#prepare-hint")).to_be_hidden()
    # 開跑選項收在「進階」（老闆 11-29「這麼多字要幹嘛」）；改了自己重新預覽，沒有「預覽」鈕。
    page.locator("#run-options summary").click()
    expect(page.locator("#max-steps")).to_have_value("60")
    page.locator("#max-steps").fill("45")
    expect(page.locator("#plan-arguments")).to_contain_text("--max-steps 45")
    # 房間圖：交給搜尋的兩區、保留原牆那一區；點一區，右欄寫做法、可用、最深（深度只在「這間房貼什麼」設，這一頁不另填）。
    expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 2 區")
    expect(page.locator('.zm-zone[data-zone="ceiling/r0_c1"]')).to_have_class("zm-zone keep")
    page.locator('.zm-zone[data-zone="x0/r1_c1"]').click()
    expect(page.locator('.zm-zone[data-zone="x0/r1_c1"]')).to_have_class("zm-zone search selected")
    expect(page.locator("#zone-card")).to_contain_text("最佳化材料")
    expect(page.locator("#zone-card")).to_contain_text("全部可調材料")
    expect(page.locator("#zone-card")).to_contain_text("最深沒設")
    expect(page.locator("#zone-card-edit")).to_have_attribute("href", f"/?zones={NAME}")
    # 代號改印材料庫的名字（#1119）：家族選單；代號只留在命令列參數。
    expect(page.locator('#family option[value="glass_wool_48k"]')).to_have_text("48K 玻璃棉（可調厚度與空腔）")
    expect(page.locator("#plan-arguments")).to_contain_text("glass_wool_48k_50mm_gap50")
    _shot(page, "1-6b-2-preview")
    # 改了選項、新的預覽還沒回來之前：畫面上的預覽不再是會跑的那一份，開始要停用；改回來又能按（抓「開跑重讀表單、跑的跟預覽不同」）。
    held_plans: list[Route] = []
    page.route("**/api/gradient/schemes/*/plan", lambda route: held_plans.append(route))
    page.locator("#max-steps").fill("50")
    expect(page.locator("#start")).to_be_disabled()
    _release(held_plans)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
    page.unroute("**/api/gradient/schemes/*/plan")
    page.locator("#max-steps").fill("45")
    expect(page.locator("#start")).to_be_enabled()
    page.locator("#start").click()
    expect(page.locator("#job-state")).to_contain_text("開跑前核對中")
    unit, argv, _, _ = launcher.launched[-1]
    assert argv[argv.index("--max-steps") + 1] == "45"
    assert "--max-depth" not in argv
    # 開跑之後：清單帶「整台在算」，開始鈕收起來、忙碌行是這一份自己的「正在跑」（一般顏色，不是紅字），
    # 不再同時寫「開跑了」（按不下去的鈕旁邊寫開跑了，老闆 11-29 看到兩句打架）。
    expect(page.locator("#start")).to_be_hidden()
    expect(page.locator("#busy-line")).to_contain_text("正在跑・開跑前核對中")
    expect(page.locator("#busy-line")).not_to_contain_text("整台機器")
    expect(page.locator("#busy-line")).to_have_class("status-line")
    expect(page.locator("#start-message")).to_have_text("")
    return unit.split("-")[2]


def _searching(page: Page, data_dir: Path, job_id: str) -> Path:
    """假裝搜尋開好資料夾、往下走了 10 步、印了一行注意。"""
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    header = json.dumps({"ledger_version": "v6"})
    (folder / folder_files.LEDGER_FILE).write_text(header + "\n", encoding="utf-8")
    # 搜尋本體寫世界時（+00:00）；時間取這一刻，截圖上的「狀態檔最後更新」才跟「開始」對得上。
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (folder / folder_files.STATUS_FILE).write_text(json.dumps({
        "state": "running", "started_at": now, "updated_at": now,
        "evaluations": 12, "rounds_done": 0, "last_value": 3.25, "stop_reason": None, "pid": 4242}), encoding="utf-8")
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(NOTE + "\n", encoding="utf-8")
    _tick(page)
    expect(page.locator("#job-state")).to_have_text("最佳化中")
    # 第一段整段算完才一次寫帳：帳本只有標頭時不印「0／45」裝成沒在動。沒有進度檔的（舊程式開的）只講在算。
    expect(page.locator("#job-progress")).to_contain_text("第一段（上限 45 步）：正在算，整段算完會直接跳到實際走了幾步")
    _stop_asks_first(page, folder, job_id)
    rows = [json.dumps({"step": index, "phase": "descent"}) for index in range(11)]
    (folder / folder_files.LEDGER_FILE).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    _tick(page)
    expect(page.locator("#job-progress")).to_contain_text("第一段：10／45 步")
    expect(page.locator("#job-notes")).to_contain_text(NOTE)
    _shot(page, "1-6b-3-searching")
    return folder


def _stop_asks_first(page: Page, folder: Path, job_id: str) -> None:
    """有進度檔就講算了幾次、上一次什麼時候算完；停止先問，選不要停就什麼都沒發生（#2137）。視窗開著時換到別的一輪，
    按「停止」不算數，同一個視窗換成現在的那一句再問。"""
    from tests.engine.test_gui_gradient_progress import _computing  # 那一支經別的考卷檔又讀這一支，放檔頭會繞回來

    asks, later = "第一段已經算了 1 小時 12 分，還沒算完。現在停，下次要從頭算。", "調厚度第 2 輪已經算了 1 小時 12 分"
    _computing(folder, last_finished_at=750)
    _tick(page)
    expect(page.locator("#job-progress")).to_contain_text("正在算第一段：這一段算了 23 次，已經 1 小時 12 分")
    expect(page.locator("#job-progress")).to_contain_text("上一次算完是 12 分鐘前（平常一次約 78 秒）")
    expect(page.locator("#job-progress")).to_contain_text("第一段最多 45 步；走了幾步，這一段算完才知道")
    # 老闆平常看的是沒點進紀錄的那一頁：右欄直接寫現在算到哪。
    with page.context.new_page() as plain:
        plain.route(NEVER_MATCHES, lambda route: route.continue_())  # 讓攔截一直開著（見 test_gui_browser._open）
        plain.goto(f"{page.url.split('?')[0]}?scheme={NAME}")
        expect(plain.locator("#now-block")).to_contain_text("正在算第一段：這一段算了 23 次")
        expect(plain.locator("#now-block")).to_contain_text("上一次算完是 12 分鐘前（平常一次約 78 秒）")
        expect(plain.locator("#job-block")).to_be_hidden()
        plain.goto(f"{page.url.split('/gradient')[0]}/?step=04&scheme={NAME}")  # 04 頁底那一顆停止也先問
        _asked(plain, job_id, plain.locator(".finish-stop"), asks)
        _computing(folder, phase="rounds", round_number=2)
        _asked(plain, job_id, plain.locator("#stop-yes"), later)
        plain.keyboard.press("Escape")
        expect(plain.locator("#stop-ask")).to_have_count(0)
        assert not (folder / folder_files.STOP_FILE).exists()
    _computing(folder)
    _asked(page, job_id, page.locator("#job-stop"), asks)
    _computing(folder, phase="rounds", round_number=2)
    _asked(page, job_id, page.locator("#stop-yes"), later)
    _computing(folder, phase="rounds", round_number=3)
    _asked(page, job_id, page.locator("#stop-yes"), "調厚度第 3 輪已經算了 1 小時 12 分")
    expect(page.locator("#stop-no")).to_be_focused()
    page.locator("#stop-no").click()
    expect(page.locator("#stop-ask")).to_have_count(0)
    expect(page.locator("#job-message")).to_have_text("")
    expect(page.locator("#job-state")).to_have_text("最佳化中")
    assert not (folder / folder_files.STOP_FILE).exists()


def _stop_resume_fail(page: Page, data_dir: Path, launcher: FakeLauncher, jobs: GradientJobs, job_id: str) -> None:
    _asked(page, job_id, page.locator("#job-stop"), "調厚度第 3 輪已經算了")
    page.locator("#stop-yes").click()  # 算到一半，先問過才停（#2137）
    expect(page.locator("#job-state")).to_contain_text("停止中")
    _finish(data_dir, launcher, _view(jobs, job_id), EXIT_STOPPED)
    _tick(page)
    expect(page.locator("#job-resume")).to_be_visible()
    page.locator("#job-resume").click()
    expect(page.locator("#job-state")).to_have_text("最佳化中")
    lines = [FAILURE, *(f"收尾第 {index} 行" for index in range(20))]
    (data_dir / "gradient" / job_id / "steps" / "1.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _finish(data_dir, launcher, _view(jobs, job_id), 1)
    _tick(page)
    expect(page.locator("#job-state")).to_have_text("沒算成")
    expect(page.locator("#job-failures")).to_contain_text(FAILURE)
    # 自己寫的中文短句照原樣當那一句白話；原文另收在「原始訊息」裡，進度清單不再重抄一次。
    expect(page.locator("#job-failure-summary")).to_have_text(FAILURE.replace("梯度搜尋接續", "最佳化材料接著跑"))
    expect(page.locator("#job-failures details")).not_to_have_attribute("open", "")
    _shot(page, "1-6b-4-failed-with-reason")


def _late_yes_leaves_the_full_calculation_alone(page: Page, data_dir: Path, launcher: FakeLauncher, jobs: GradientJobs, job_id: str,
                                                folder: Path) -> None:
    """視窗開著時搜尋做完、換成計算完整數據：按「停止」不准停到它，而且講得出沒有停，下一次輪詢也不清掉（#2137 審查）。"""
    from tests.engine.test_gui_gradient_progress import _computing

    _computing(folder)
    _asked(page, job_id, page.locator("#job-stop"), "第一段已經算了 1 小時 12 分")
    _finish(data_dir, launcher, _view(jobs, job_id), 0)
    jobs.endpoint(job_id)
    yes_answered_while_another_read_is_on_its_way(page, job_id)
    expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
    expect(page.locator("#job-message")).to_have_text("這一步已算完，沒有停")
    _tick(page)
    expect(page.locator("#job-message")).to_have_text("這一步已算完，沒有停")
    assert launcher.stopped == [] and _view(jobs, job_id)["state"] == "endpoint_running"
    _shot(page, "2137-late-yes")
    page.locator("#job-stop").click()  # 看過現在的樣子再按一次：完整數據照舊直接停
    expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")
    _finish(data_dir, launcher, _view(jobs, job_id), EXIT_STOPPED)
    _tick(page)


def _finish_endpoint_and_adopt(page: Page, data_dir: Path, launcher: FakeLauncher, jobs: GradientJobs, job_id: str,
                               folder: Path) -> None:
    page.locator("#job-resume").click()
    expect(page.locator("#job-state")).to_have_text("最佳化中")
    _late_yes_leaves_the_full_calculation_alone(page, data_dir, launcher, jobs, job_id, folder)
    open_another(page)
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#busy-line")).to_be_hidden()
    # 查不到整台機器忙不忙（systemctl 叫不動）：不准開、照講原因；查得到了又能開（#1119）。
    def blind() -> set[str]:
        raise LaunchFailed("systemctl 離開碼 1")
    setattr(launcher, "active_units", blind)
    _tick(page)
    expect(page.locator("#start")).to_be_disabled()
    expect(page.locator("#busy-line")).to_contain_text("查不到整台機器現在忙不忙，先不開新的一跑：systemctl 離開碼 1")
    delattr(launcher, "active_units")
    _tick(page)
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#busy-line")).to_be_hidden()
    pick_record(page, job_id)
    page.locator("#job-endpoint").click()
    expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
    # 終點在算時（#1119，109 示範看到開始鈕還亮著）：開始鈕停用、忙碌行點名是這一跑的終點。
    _tick(page)
    expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
    expect(page.locator("#busy-line")).to_contain_text("正在跑・計算完整數據中")
    _shot(page, "1119-endpoint-running-start-disabled")
    _finish(data_dir, launcher, _view(jobs, job_id), 0)
    exported = cast(Record, json.loads(_axis_scheme().model_dump_json())) | {"scheme_id": f"{NAME}-gradient-0123abcd"}
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(json.dumps(exported), encoding="utf-8")
    sha = hashlib.sha256((folder / folder_files.EXPORTED_SCHEME_FILE).read_bytes()).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")
    _tick(page)
    expect(page.locator("#job-state")).to_contain_text("完整數據算好了")
    expect(page.locator("#job-endpoint-note")).to_contain_text("改善多少以結果頁算的為準")
    page.locator("#job-adopt").click()
    link = page.locator("#result-link")
    expect(link).to_be_visible()
    record = json.loads((data_dir / "gradient" / job_id / "adopted.json").read_text(encoding="utf-8"))
    assert link.get_attribute("href") == f"/results/{record['run_id']}"
    expect(page.locator("#job-adopted")).to_contain_text(f"{NAME}-search-{job_id[:8]}")
    expect(page.locator("#job-adopt")).to_be_hidden()
    _shot(page, "1-6b-5-done-linked-to-result")
    says_what_the_result_page_says(page, job_id, str(record["run_id"]))
    _shot(page, "2166-done-loses-to-the-original-wall")


def test_search_start_progress_stop_resume_failure_endpoint_and_result_page(browser: Browser, tmp_path: Path) -> None:
    """整條：改步數與深度上限、預覽照改的值、開跑帶對參數、進度印「第一段 n／上限」與注意行、停止、接續、
    失敗原文（不只最後幾行）、再接續做完、跑終點、存成方案、連到結果頁。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        job_id = _preview_and_start(page, launcher)
        folder = _searching(page, data_dir, job_id)
        _stop_resume_fail(page, data_dir, launcher, jobs, job_id)
        _finish_endpoint_and_adopt(page, data_dir, launcher, jobs, job_id, folder)
        _drop_asks(watched, job_id, 6)  # 問一次、換了兩輪各再問一次、真的停之前又問一次；換了一步那次問一次、回沒有停一次
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("then", ["第二次停止成功", "換看別的紀錄再回來"])
def test_a_refused_stop_never_speaks_again_after_the_next_action(browser: Browser, tmp_path: Path, then: str) -> None:
    """第一次停止沒停成、還在重讀時，已經又停了一次（成功）或換看別的紀錄：第一次那一句「沒有停」晚到也不准寫回來（#2182 審查）。"""
    from tests.engine.test_gui_gradient_progress import _computing

    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    older = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, older, EXIT_STOPPED)
    job_id = str(jobs.start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    _computing(folder)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}", fake_clock=True) as watched:
        page = watched.page
        message = page.locator("#job-message")
        _asked(page, job_id, page.locator("#job-stop"), "第一段已經算了 1 小時 12 分")
        _finish(data_dir, launcher, _view(jobs, job_id), 0)
        jobs.endpoint(job_id)

        def stop_again() -> None:
            page.locator("#job-stop").click()
            expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")
            _finish(data_dir, launcher, _view(jobs, job_id), EXIT_STOPPED)
            _tick(page)
            expect(page.locator("#job-state")).to_have_text("完整數據算到一半停了，可以再算一次")

        def look_elsewhere() -> None:
            pick_record(page, str(older["job_id"]))
            expect(page.locator("#job-state")).to_contain_text("停")

        first_refusal_held_in_its_reread(page, job_id, stop_again if then == "第二次停止成功" else look_elsewhere)
        for _ in range(10):  # 放回來之後頁面可能再讀幾趟才寫那一句：看一小段時間，每一刻都不准有
            expect(message).to_have_text("")
            page.wait_for_timeout(50)
        _tick(page)
        expect(message).to_have_text("")
        if then != "第二次停止成功":
            pick_record(page, job_id)
            expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
            expect(message).to_have_text("")
        expect(page.locator("#plan-foot small")).not_to_contain_text("沒有停")
        assert bool(launcher.stopped) == (then == "第二次停止成功")
        _drop_asks(watched, job_id, 2)
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_refused_surrogate_offers_a_rebuild_that_replaces_it(browser: Browser, tmp_path: Path) -> None:
    """替身被准用閘門拒收：圖這邊與紀錄那邊的右下角都是「回去核對分區」（#2111 終審第 2 項），右欄講資料要重新準備；
    到 03 核對過再回來才是「開始最佳化材料」，按下去會帶 --replace 重建。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, view, 1)
    with _serve(data_dir, launcher) as url, \
            _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料核不過")
        expect(page.locator("#job-failures")).to_contain_text("ReducedModelNotValidated")
        expect(page.locator("#job-rebuild")).to_have_count(0)
        expect(page.locator("#rebuild-note")).to_be_visible()
        expect(page.locator("#rebuild-note")).to_have_text("資料要重新準備，按「開始最佳化材料」就會先準備")
        _shot(page, "1-6b-6-surrogate-refused-rebuild")
        go = page.locator("#plan-foot .finish-go")
        expect(go).to_have_text("回去核對分區")
        said = page.locator("#plan-foot small").inner_text()
        pick_record(page, job_id)
        expect(go).to_have_text("回去核對分區")
        assert page.locator("#plan-foot small").inner_text() == said
        back_to_map(page)
        expect(go).to_have_text("回去核對分區")
        assert len(launcher.launched) == 1
        go.click()
        page.wait_for_url(f"**/?scheme={NAME}&step=03")
        page.goto(f"{url}/gradient?scheme={NAME}")
        expect(go).to_have_text("開始最佳化材料")
        expect(page.locator("#rebuild-note")).to_be_visible()
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        _, argv, _, _ = launcher.launched[-1]
        assert "--replace" in argv
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_baseline_is_picked_on_the_page_and_saved_into_the_design(browser: Browser, tmp_path: Path) -> None:
    """#1742 第 1 條：03 頁拿掉「原本的房間」整段，改選硬牆也不再出現「還沒指」；伺服器 POST /baseline 仍保留可用。"""
    data_dir = _data(tmp_path)
    base = "zone"
    (data_dir / "schemes" / f"{base}.json").write_text(
        _axis_scheme().model_copy(update={"scheme_id": base}).model_dump_json(), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#baseline-block")).to_have_count(0)
        expect(page.locator("#job-baseline-warning")).to_have_count(0)
        page.locator("#run-options summary").click()
        page.locator("#mount").select_option("rigid")
        expect(page.locator("#plan-arguments")).to_contain_text("--mount rigid")
        assert "原本的房間" not in page.locator("body").inner_text()
        assert "改善多少會算不出來" not in page.locator("body").inner_text()
        reply = page.request.post(f"{url}/api/gradient/schemes/{NAME}/baseline", data={"original_scheme_id": base})
        assert reply.ok
        design = read_design(data_dir, NAME)
        assert design is not None and design.original_scheme_id == base
        _clean(page, watched.page_errors + watched.console_errors)


def _shown(epoch: float, zone: str) -> str:
    """瀏覽器 ``toLocaleString("zh-TW", {hour12: false})`` 的樣子：年月日不補零、時分秒補零。"""
    moment = datetime.fromtimestamp(epoch, ZoneInfo(zone))
    return f"{moment.year}/{moment.month}/{moment.day} {moment:%H:%M:%S}"


@pytest.mark.parametrize(("zone", "updated"), [("Asia/Taipei", "2026/11/11 20:01:00"),
                                               ("America/New_York", "2026/11/11 07:01:00")])
def test_every_time_on_the_page_is_shown_in_the_browser_time_zone(browser: Browser, tmp_path: Path, zone: str,
                                                                  updated: str) -> None:
    """抓世界時沒換成本機時間（截圖上「狀態檔最後更新」比「開始」少 8 小時那一種）：搜尋本體寫的帶時區字串
    ``2026-11-11T12:01:00+00:00`` 要照瀏覽器時區印；兩個時區各考一次，寫死加 8 小時也過不了。秒數（epoch）的
    「開始」「第 1 步」同樣照瀏覽器時區；沒寫時區的字串照原文印、標明沒寫時區，不替它猜。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    status = {"state": "running", "started_at": "2026-11-11T12:00:00+00:00", "updated_at": "2026-11-11T12:01:00+00:00",
              "evaluations": 12, "rounds_done": 0, "last_value": 3.25, "stop_reason": None, "pid": 4242}
    (folder / folder_files.STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    steps = cast(list[Record], view["steps"])
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}",
                                                  fake_clock=True, timezone_id=zone) as watched:
        page = watched.page
        expect(page.locator("#job-progress")).to_contain_text(f"狀態檔最後更新：{updated}")
        expect(page.locator("#job-title")).to_contain_text(f"開始 {_shown(float(str(view['created_at'])), zone)}")
        expect(page.locator("#job-steps")).to_contain_text(f"（{_shown(float(str(steps[0]['launched_at'])), zone)}）")
        expect(page.locator(f'#job-list tr[data-job="{job_id}"]')).to_contain_text(
            f"今天 {_shown(float(str(view['created_at'])), zone)[-8:-3]}")
        (folder / folder_files.STATUS_FILE).write_text(json.dumps({**status, "updated_at": "2026-11-11T12:02:00"}),
                                                       encoding="utf-8")
        _tick(page)
        expect(page.locator("#job-progress")).to_contain_text("狀態檔最後更新：2026-11-11T12:02:00（沒寫時區）")
        _clean(page, watched.page_errors + watched.console_errors)


def test_server_errors_and_a_long_wait_are_said_plainly(browser: Browser, tmp_path: Path) -> None:
    """抓伺服器回 500（不是 JSON）時頁面丟例外或什麼都不說、等開跑鎖等很久時畫面像當掉（取鎖沒有逾時）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        start = "**/api/gradient/schemes/*/start*"
        page.route(start, lambda route: route.fulfill(status=500, body="Internal Server Error", content_type="text/plain"))
        page.locator("#start").click()
        expect(page.locator("#start-message")).to_contain_text("伺服器出錯（狀態 500）")
        page.unroute(start)
        page.route(start, lambda route: held.append(route))
        page.locator("#start").click()
        page.wait_for_function("() => document.getElementById('start-message').textContent === '正在開跑…'")
        page.clock.run_for(15_000)
        expect(page.locator("#start-message")).to_contain_text("還在等伺服器回應（可能在等開跑鎖")
        _shot(page, "1-6b-7-waiting-for-lock")
        assert len(held) == 1
        held[0].fulfill(status=409, json={"error": "已經有一跑在算（abc）", "busy": "aosr-gradient-elsewhere-0"})
        expect(page.locator("#start-message")).to_contain_text("整台機器同時只跑一件：別處的最佳化材料正在算，等它做完或先停掉")
        expect(page.locator("#start-message")).not_to_contain_text("aosr-gradient")
        assert launcher.launched == []
        _clean(page, watched.page_errors + [error for error in watched.console_errors
                                            if "status of 500" not in error and "status of 409" not in error])


# ---- 替身沒用這些材料訓練過（#1082 段 2-3c）----

NOT_TRAINED = "梯度搜尋開始失敗：SurrogateNotTrainedOn：替身沒用這些材料訓練過，要重建：家族 rock_wool_60k 沒訓練過"


def test_library_families_the_surrogate_never_saw_say_rebuild_and_rebuild_with_them(browser: Browser,
                                                                                    tmp_path: Path) -> None:
    """材料庫加了沒訓練過的可最佳化材料時，左欄提示要重建、按開始挑材料會帶 --replace 與 --materials 先重建。"""
    data_dir = _data(tmp_path)
    user_library_path(data_dir).write_text(library.dump_user_library((_optimizable(),)), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#rebuild-note")).to_be_visible()
        expect(page.locator("#rebuild-note")).to_have_text("資料要重新準備，按「開始最佳化材料」就會先準備")
        expect(page.locator("#start")).to_be_enabled()
        _shot(page, "2-3c-1-not-trained-rebuild")
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        _, argv, _, _ = launcher.launched[-1]
        assert "--replace" in argv and "--materials" in argv
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_start_refused_for_untrained_materials_says_so_and_offers_a_rebuild(browser: Browser, tmp_path: Path) -> None:
    """背景開跑那一步才發現材料沒訓練過時，工作狀態照講原因，左欄提示按開始挑材料就會先重建。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(NOT_TRAINED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, view, 1)
    assert jobs.get(job_id)["state"] == "surrogate_refused"
    with _serve(data_dir, launcher) as url, \
            _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料沒用這些材料訓練過，要重建")
        expect(page.locator("#job-failures")).to_contain_text("rock_wool_60k 沒訓練過")
        expect(page.locator("#job-rebuild")).to_have_count(0)
        expect(page.locator("#rebuild-note")).to_be_visible()
        expect(page.locator("#rebuild-note")).to_have_text("資料要重新準備，按「開始最佳化材料」就會先準備")
        _shot(page, "2-3c-2-start-refused-not-trained")
        _clean(page, watched.page_errors + watched.console_errors)


# ---- 109 示範找到的顯示毛病（#1082 段 2-9）----

def _installed(data_dir: Path, launcher: FakeLauncher, unit: str) -> None:
    """假裝這一頁開的建模做完、放進格子（命令列寫 installed 結果、離開碼 0、服務不在了）。"""
    from aosr.gui import gradient_exec
    from aosr.gradient.surrogate_files import RESULT_FILE, SurrogateResult

    build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
    work = data_dir / SLOTS_DIR / "builds" / build_id / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / PROGRESS_FILE).write_text(_progress(time.time()).model_copy(update={"phase": "installing"}).model_dump_json(),
                                      encoding="utf-8")
    result = SurrogateResult(verdict="installed", message="好了", stop_reason="抽到的候選殘差都在停止值內", full_solves=96,
                             rank=267, build_seconds=70.0, validation_seconds=30.0, within_contract=True,
                             finished_at=time.time())
    (work / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    gradient_exec.write_exit(data_dir / SLOTS_DIR / "builds" / build_id / "steps" / "0.exit.json",
                             gradient_exec.StepExit(exit_code=0, error=None, finished_at=time.time()))
    launcher.active.discard(unit)


def test_installed_records_exit_before_launcher_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """安裝完成的假服務消失前，離開碼必須已落盤。"""
    from aosr.gui import gradient_exec

    launcher = FakeLauncher()
    unit = f"{BUILD_UNIT_PREFIX}example"
    launcher.active.add(unit)
    exit_path = tmp_path / SLOTS_DIR / "builds" / "example" / "steps" / "0.exit.json"
    exit_path.parent.mkdir(parents=True)
    write_exit = gradient_exec.write_exit

    def record_exit(path: Path, step: gradient_exec.StepExit) -> None:
        assert launcher.is_active(unit), "服務已消失，伺服器可能把完成誤判成中斷"
        write_exit(path, step)

    monkeypatch.setattr(gradient_exec, "write_exit", record_exit)
    _installed(tmp_path, launcher, unit)
    assert exit_path.is_file()
    assert not launcher.is_active(unit)


def _plan_posts(page: Page) -> list[str]:
    """這一頁送出的開跑預覽請求（``/schemes/<方案>/plan``，不含建替身那一支 ``/surrogate/plan``）。"""
    seen: list[str] = []
    page.on("request", lambda request: seen.append(request.url) if request.method == "POST" and
            request.url.endswith("/plan") and not request.url.endswith("/surrogate/plan") else None)
    return seen


def _settles(page: Page, seen: list[str], most: int) -> None:
    """真時間等 2 秒（預覽迴圈是請求一回來就再送、不靠計時器，假時鐘擋不住它），送出的預覽不准超過 ``most`` 次。"""
    page.wait_for_timeout(2000)
    assert len(seen) <= most, f"2 秒內送了 {len(seen)} 次預覽（迴圈）"


def test_an_installed_build_the_materials_outgrow_does_not_loop_and_keeps_the_typed_budget(browser: Browser,
                                                                                         tmp_path: Path) -> None:
    """格子裡最新一份替身已裝好但材料沒訓練過時，不會觸發無限預覽迴圈、另填的預算在重預覽時不被覆蓋；
    材料涵蓋之後建好會自動接著開跑。"""
    data_dir = _data(tmp_path)
    library_file = user_library_path(data_dir)
    library_file.write_text(library.dump_user_library((_optimizable(),)), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        seen = _plan_posts(page)
        expect(page.locator("#rebuild-note")).to_be_visible()
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        unit = launcher.launched[-1][0]
        _installed(data_dir, launcher, unit)
        seen.clear()
        _tick(page)
        expect(page.locator("#start-message")).to_contain_text("缺能用的模型")
        _settles(page, seen, 2)
        expect(page.locator("#rebuild-note")).to_be_visible()
        page.locator("#run-options summary").click()
        expect(page.locator("#max-full-solves")).to_be_enabled()
        page.locator("#max-full-solves").fill("1500")
        seen.clear()
        _tick(page)
        page.locator("#max-steps").fill("59")
        _settles(page, seen, 1)
        expect(page.locator("#max-full-solves")).to_have_value("1500")
        seen.clear()
        page.reload()
        expect(page.locator("#rebuild-note")).to_be_visible()
        _settles(page, seen, 1)
        _shot(page, "2-9-3-installed-not-covered-no-loop")
        page.locator("#run-options summary").click()
        page.locator("#max-full-solves").fill("1500")
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        second = launcher.launched[-1]
        assert second[1][second[1].index("--max-full-solves") + 1] == "1500"
        # 這一次涵蓋得到（材料庫拿掉沒訓練過的那一組）：因準備期間材料庫變了不自動開，重新預覽後不再有重建提示且開始鈕可按。
        library_file.unlink()
        _installed(data_dir, launcher, second[0])
        _tick(page)
        expect(page.locator("#start-message")).to_have_text("準備好了，但方案在準備時改過，看過再按一次")
        expect(page.locator("#rebuild-note")).to_be_hidden()
        expect(page.locator("#start")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_build_this_page_just_started_is_named_as_its_own(browser: Browser, tmp_path: Path) -> None:
    """這一頁剛按下開始先準備、還沒輪詢就改進階選項重新預覽，不會誤判成「別的資料夾或命令列開的」。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#prepare-hint")).to_be_visible()
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        page.locator("#run-options summary").click()
        page.locator("#max-steps").fill("59")
        expect(page.locator("#plan-arguments")).to_contain_text("--max-steps 59")
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        expect(page.locator("#busy-line")).to_be_hidden()
        expect(page.locator("#start-message")).not_to_contain_text("別的資料夾或命令列")
        _shot(page, "2-9-4-own-build-named")
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_preview_judges_a_fixed_library_table_like_the_zone_editor(browser: Browser, tmp_path: Path) -> None:
    """抓 109 示範那一格：固定區選了材料庫的實測表，分區編輯寫「總深 0.049 公尺，放得進……」，第三階段預覽卻寫「不加層」。
    預覽那一格要跟立面圖限制檢查（``/api/zone-limits``）逐字同一句；保留原牆的區照舊「不加層」。"""
    import httpx

    from tests.engine.test_gui_zone_limits import _design as _limits_design, _picked
    from tests.engine.test_material_gradient_allowed import _measured

    table = _measured(imaginary=False)
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    (data_dir / "designs").mkdir()
    user_library_path(data_dir).write_text(library.dump_user_library((table,)), encoding="utf-8")
    document = _picked(table)
    # 01 的原牆本身也可能是實測表，所以直接取代牆面的那一筆要記著選料（replaced_entry，03 頁選料時就會寫）才算指定；
    # 沒記的兩頁都算初始材質（#1109 r2-N4；#2088 起挑材料頁跟 03 同一份分類）。
    design = _limits_design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05, "replaced_entry": table.id},
                                          "auto1": {"mode": "search"}, "auto2": {"mode": "keep_original"}}})
    # 帶低頻軸：建替身那一支預覽才不會照實回 400（這一題不考它，主控台一個錯都不准有）。
    plain = Scheme.model_validate(document)
    scheme = plain.model_copy(update={"scene": plain.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    scheme = Scheme.model_validate(scheme.model_dump(mode="json"))
    (data_dir / "schemes" / "room109.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, design, scheme)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme=room109", fake_clock=True) as watched:
        page = watched.page
        with httpx.Client(base_url=url, trust_env=False, timeout=60) as client:
            limits = client.post("/api/zone-limits", json={"scheme": scheme.model_dump(mode="json"),
                                                           "design": design.model_dump(mode="json")}).json()
        (line,) = limits["zones"]["x0"]["z1"]
        assert line["code"] == "depth_fits" and "總深 0.05 公尺，放得進深度上限 0.05 公尺" in line["text"]
        # 房間圖：指定的那一區寫材料庫那一筆的名字（不是代號、不是阻抗數字），保留原牆那一區灰色。
        page.locator('.zm-zone[data-zone="x0/z1"]').click()
        expect(page.locator('.zm-zone[data-zone="x0/z1"]')).to_have_class("zm-zone fixed selected")
        expect(page.locator("#zone-card")).to_contain_text(table.label)
        # 判決也要在卡上（審查 #1374 第 12 條）：剖面圖畫實測表的底構造、虛線在這一塊的上限 5 公分，放得下就不標「放不下」。
        expect(page.locator("#zone-section .zs-limit-word")).to_have_text("最深 50 mm")
        expect(page.locator("#zone-section .over")).to_have_count(0)
        expect(page.locator('.zm-zone[data-zone="x0/auto2"]')).to_have_class("zm-zone keep")
        _shot(page, "2-9-2-preview-fixed-table-depth")
        _clean(page, watched.page_errors + watched.console_errors)


def test_template_tries_table_keeps_quick_and_retuned_apart_and_says_why_a_round_never_opened(
        browser: Browser, tmp_path: Path) -> None:
    """#1128（審查）：換樣板試過什麼那一塊，快篩與重調後分兩欄、沒進重調的「比現狀」標「（快篩）」（不跟重調後的混成
    同一把尺）、固定候選寫在外面、沒有候選的那一輪寫它停的理由（不說成「沒換」）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    rows = [{"ledger_version": "v3"},
            {"phase": "quick_score", "round": 0, "candidate": "x0@r0_c0->fixed:glass_wool_48k_50mm_gap50", "value": 3.7415},
            {"phase": "quick_score", "round": 0, "candidate": "x0@r0_c0->glass_wool_48k", "value": 3.1},
            {"phase": "template_decision", "round": 0, "value": 2.9358, "stop_reason": "沒有超過改善門檻",
             "decision": {"baseline_value": 2.9358, "accepted": None,
                          "outcomes": [{"candidate": "x0@r0_c0->glass_wool_48k", "value": 2.99}]}},
            {"phase": "template_decision", "round": 1, "value": 2.9358, "stop_reason": "換樣板求值到上限",
             "decision": {"baseline_value": None, "accepted": None}}]
    (folder / folder_files.TEMPLATES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}",
                                                  fake_clock=True) as watched:
        page = watched.page
        box = page.locator("#job-template-tries")
        expect(box.locator("p.tried-fixed")).to_contain_text("整塊換成「48K 玻璃棉 50 mm＋50 mm 空腔（固定，整塊選或不選）」快篩 3.7415（沒選）")
        box.locator("summary").click()
        expect(box.locator("thead th")).to_have_text(["牆／區", "換成", "快篩合分", "重調後", "比現狀", "結果"])
        fixed, family = box.locator("tbody tr").nth(0).locator("td"), box.locator("tbody tr").nth(1).locator("td")
        expect(fixed.nth(3)).to_have_text("沒進重調")
        expect(fixed.nth(4)).to_have_text("+0.8057（快篩）")
        expect(family.nth(2)).to_have_text("3.1000")
        expect(family.nth(3)).to_have_text("2.9900")
        expect(family.nth(4)).to_have_text("+0.0542")
        expect(box).to_contain_text("第 1 輪：現狀 2.9358；都沒換：沒有超過改善門檻")
        expect(box).to_contain_text("第 2 輪沒開：換樣板求值到上限")
        # 表下那一句照這一次用的低頻尺講（#2142 審查）：認不出就不提跟總分比不比得起來；換尺之前搜的才講不能比。
        # 帳本版本一樣、評分身分是左右差還沒平滑那時的（#2161 審查），也講不能比。
        hint = box.locator("p.hint")
        expect(hint).to_contain_text("合分越小越好。快篩是")
        unlike = "用的是舊的低頻分數，不能跟總分比"
        for ledger_version, template_version, project, words in (
                ("v7", "v4", scored_with(), "算法跟結果頁的總分一樣"), ("v6", "v3", scored_with(), unlike),
                ("v7", "v4", scored_with(), "算法跟結果頁的總分一樣"),
                ("v7", "v4", scored_with(objective_settings_fingerprint=UNSMOOTHED_OBJECTIVE), unlike)):
            (folder / folder_files.PROJECT_FILE).write_text(json.dumps(project), encoding="utf-8")
            main, header = books_of(f"aosr.material_gradient_ledger.{ledger_version}",
                                    f"aosr.material_gradient_templates.{template_version}")
            (folder / folder_files.LEDGER_FILE).write_text(json.dumps(main) + "\n", encoding="utf-8")
            (folder / folder_files.TEMPLATES_FILE).write_text(
                "\n".join(json.dumps(row) for row in [header, *rows[1:]]) + "\n", encoding="utf-8")
            _tick(page)
            expect(hint).to_contain_text(words)


def test_template_tries_say_when_a_name_comes_from_todays_library(browser: Browser, tmp_path: Path) -> None:
    """#1188 第 4 條：那一場開跑時的材料庫沒存、帳本裡有內建查不到的代號時，表上的名字只能照現在的材料庫——
    畫面要把伺服器那一句印在「換樣板試過什麼」裡（拿掉那一行就看不出名字可能不是當時的）；名字都對得上的那一場不印。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")

    def tried(target: str) -> None:
        rows = [{"ledger_version": "v3"},
                {"phase": "quick_score", "round": 0, "candidate": f"x0@r0_c0->{target}", "value": 3.1},
                {"phase": "template_decision", "round": 0, "value": 2.9358, "stop_reason": "沒有超過改善門檻",
                 "decision": {"baseline_value": 2.9358, "accepted": None}}]
        (folder / folder_files.TEMPLATES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    tried(_optimizable().id)
    user_library_path(data_dir).write_text(library.dump_user_library((_optimizable(label="60K 岩棉（改過名）"),)),
                                           encoding="utf-8")
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}",
                                                  fake_clock=True) as watched:
        page = watched.page
        note = page.locator("#job-template-tries p.names-note")
        expect(note).to_contain_text("這一場開跑時的材料庫沒有存下來")
        expect(note).to_contain_text("「60K 岩棉（改過名）」的名字照現在的材料庫")
        expect(note).to_have_class("notice names-note")
        tried("glass_wool_48k")
        _tick(page)
        expect(page.locator("#job-template-tries tbody td").nth(1)).to_contain_text("玻璃棉")
        expect(note).to_have_count(0)


def test_build_sends_the_options_on_the_form_and_lists_every_fixed_check(browser: Browser, tmp_path: Path) -> None:
    """改了進階開跑選項後按開始先準備，送出去的起跑配置照表單選項；固定材料核對階段顯示進度且 API 保留核對數字。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#prepare-hint")).to_be_visible()
        page.locator("#run-options summary").click()
        page.locator("#mount").select_option("rigid")
        expect(page.locator("#plan-arguments")).to_contain_text("--mount rigid")
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        unit, argv, _, _ = launcher.launched[-1]
        assert argv[argv.index("--mount") + 1] == "rigid"
        build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
        work = data_dir / SLOTS_DIR / "builds" / build_id / "work"
        work.mkdir(parents=True)
        (work / PROGRESS_FILE).write_text(_progress(time.time()).model_dump_json(), encoding="utf-8")
        row = FixedCheckRound(check=1, full_solves=96, rank=267, target="fixed:glass_wool_48k_50mm_gap50", frequency_db=0.388, band_db=0.0047,
                              worst_hz=293.441, passed=False, seconds=840.0)
        (work / FIXED_ROUNDS_FILE).write_text(row.model_dump_json() + "\n", encoding="utf-8")
        _tick(page)
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中：完整解快照、補點、投影 96/1500")
        reply = page.request.get(f"{url}/api/gradient/surrogates/{build_id}").json()
        assert reply["fixed_checks"] == [
            "固定材料核對第 1 次（完整解合計 96 次、秩 267）：「48K 玻璃棉 50 mm＋50 mm 空腔」逐頻 0.388 dB、帶能量 0.0047 dB，沒過（最差在 293.441 Hz）"]
        assert "過了就停" in reply["estimate"]["basis"]
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_poll_due_while_the_last_one_is_still_out_is_made_up_not_dropped(browser: Browser, tmp_path: Path) -> None:
    """#1128（雲端紅過兩次）：上一次輪詢還沒回來又輪到，舊的做法直接跳過；跳過的那一次若剛好是「查得到忙不忙了」，
    開始鈕要等下一輪才亮，假時鐘一次只推一格就永遠不亮。攔住一次回應、這時再推一格，放行後要補做一次輪詢。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    held: list[Route] = []
    seen: list[str] = []
    holding = threading.Event()

    def handle(route: Route) -> None:
        seen.append(route.request.url)
        if holding.is_set():
            holding.clear()
            held.append(route)
        else:
            route.continue_()

    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#plan-summary")).not_to_be_empty()
        page.wait_for_timeout(500)  # 開頁那幾支（清單、預覽、第一次輪詢）都回來了才開始攔
        # 時間停住、只靠手動推格（假時鐘平常照真時間走，等 5 秒自然又輪一次就分不出有沒有補做）。
        page.clock.pause_at(int(page.evaluate("Date.now()")) + 100)
        page.route("**/api/gradient/surrogates", handle)
        holding.set()
        _tick(page)
        deadline = time.monotonic() + 10
        while not held and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        assert held, "推一格之後沒有輪詢（被吞掉了）"
        _tick(page)  # 上一次還卡著：舊的做法在這裡直接跳過
        page.wait_for_timeout(200)
        count = len(seen)
        held.pop().continue_()
        deadline = time.monotonic() + 3
        while len(seen) == count and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        assert len(seen) == count + 1, ("被跳過的那一次沒有補做", seen)
        _clean(page, watched.page_errors + watched.console_errors)
