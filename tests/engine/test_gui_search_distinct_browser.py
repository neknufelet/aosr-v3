"""#1874：瀏覽器用真正的搜尋端點讀合成的舊資料、顯示備選與接續原因。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.geometry.shoebox import Point
from aosr.search.ledger import LedgerRow, create_for
from aosr.search.refine import RefineLedger, RefineRow
from aosr.search.refine_run import header_for
from aosr.search.store import SearchStore, candidate_name, refine_result_name
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._ranking_fixtures import _candidate, _reverberation
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve, _shot
from tests.engine.test_gui_search_jobs import NAME, _body, _done_status, _finish, _folder, _jobs


def _write_results(store: SearchStore, shifts: tuple[float, ...]) -> None:
    store.ensure_refine_dir()
    search_book = create_for(store)
    book = RefineLedger.create(store.refine_ledger_path, header_for(store))
    for number, shift in enumerate(shifts):
        speakers = {key: Point(point.x + shift, point.y, point.z) for key, point in store.project.speakers.items()}
        scheme = store.project.model_copy(update={"speakers": speakers})
        document = {"scheme": scheme.model_dump(mode="json"), "pairs": [],
                    "program_fingerprint": store.identity.program_fingerprint,
                    "candidate": _candidate(_reverberation(scheme.scheme_id)).model_dump(mode="json")}
        store.refine_result_path(number).write_text(json.dumps(document), encoding="utf-8")
        params = {"front_distance": 1.0 + shift, "spacing": 1.2, "listening_distance": 2.2 - shift}
        search_book.append(LedgerRow(batch_index=number // store.settings.batch_size, trial_number=number, params_m=params,
                                     unit_params_hex={key: (0.5).hex() for key in params}, outcome="scored",
                                     score=float(number), reason=None, violation_m=None, seconds=1.0,
                                     result_file=candidate_name(number)))
        book.append(RefineRow(round=1, trial_number=number, result_file=refine_result_name(number),
                              outcome="scored", total_cost=float(number), seconds=1.0))


def test_completed_old_search_still_opens_and_omits_nearby_alternatives(browser: Browser, tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    store = SearchStore.open(_folder(jobs, job_id, _done_status(best=0)))
    _write_results(store, (0.0, 0.07, 0.08))
    _finish(jobs, job_id, 0, start=0, auto=0)
    launcher.active.clear()
    saved = store.refine_ledger_path.read_bytes()

    with _serve(tmp_path, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}&job={job_id}") as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("完成")
        expect(page.locator("#pr-list button")).to_have_count(1)
        expect(page.get_by_text("沒有明顯不同的備選", exact=True)).to_be_visible()
        expect(page.locator("#pr-facts")).to_contain_text("合分 0.00")
        expect(page.locator("#pr-lf")).to_contain_text("這一組沒有存頻響")
        expect(page.locator("#use-first")).to_have_attribute("aria-disabled", "false")
        # 被略過的舊列仍可單獨讀回，過濾沒有動到細算帳。
        assert page.request.get(f"{url}/api/search-jobs/{job_id}/placements/1").ok
        assert store.refine_ledger_path.read_bytes() == saved
        assert watched.page_errors == []
        _shot(page, "1874-completed-old-search")


def test_unfinished_old_search_explains_why_it_must_restart(browser: Browser, tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    store = SearchStore.open(_folder(jobs, job_id))
    launcher.active.clear()
    launches, saved = len(launcher.launched), store.status_path.read_bytes()

    with _serve(tmp_path, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}&job={job_id}") as watched:
        page = watched.page
        expect(page.locator("#job-block")).to_be_visible()
        expect(page.locator("#job-resume")).to_be_hidden()
        expect(page.get_by_text("要接續請叫助理", exact=False)).to_be_hidden()
        expect(page.get_by_text("請新開搜尋、從頭重跑", exact=False)).to_be_visible()
        refused = page.request.post(f"{url}/api/search-jobs/{job_id}/resume", data={})
        assert refused.status == 409
        message = refused.json()["error"]
        assert message.startswith("接續失敗：") and "請新開搜尋、從頭重跑" in message
        assert "Traceback" not in message
        assert len(launcher.launched) == launches and store.status_path.read_bytes() == saved
        assert watched.page_errors == []
        _shot(page, "1874-unfinished-old-search")


def _finished_with_unreadable_result(tmp_path: Path, shifts: tuple[float, ...], broken: int) -> tuple[FakeLauncher, str]:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    store = SearchStore.open(_folder(jobs, job_id, _done_status(best=0)))
    _write_results(store, shifts)
    store.refine_result_path(broken).write_text("{}", encoding="utf-8")
    _finish(jobs, job_id, 0, start=0, auto=0)
    launcher.active.clear()
    return launcher, job_id


def test_unreadable_winner_requires_an_explicit_alternative_choice(browser: Browser, tmp_path: Path) -> None:
    launcher, job_id = _finished_with_unreadable_result(tmp_path, (0.0, 0.3, 0.6, 0.9, 1.2, 1.5), 0)
    with _serve(tmp_path, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}&job={job_id}") as watched:
        page = watched.page
        choices = page.locator("#pr-list button")
        expect(choices).to_have_count(5)
        expect(page.get_by_text("細算第一名（試算 0）", exact=False)).to_contain_text("讀不到")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "true")
        expect(page.locator("#pr-list [aria-pressed=true]")).to_have_count(0)
        expect(choices.first).to_contain_text("備選 1")
        choices.first.click()
        expect(go).to_contain_text("用備選 1")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#pr-facts")).to_contain_text("合分 1.00")
        assert watched.page_errors == []
        _shot(page, "1874-unreadable-winner")


def test_unreadable_result_is_reported_outside_the_alternatives(browser: Browser, tmp_path: Path) -> None:
    launcher, job_id = _finished_with_unreadable_result(tmp_path, (0.0, 0.07, 0.08), 2)
    with _serve(tmp_path, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}&job={job_id}") as watched:
        page = watched.page
        expect(page.get_by_text("沒有明顯不同的備選", exact=True)).to_be_visible()
        expect(page.locator("#pr-list button")).to_have_count(1)
        expect(page.get_by_text("細算第 3 名（試算 2）", exact=False)).to_contain_text("讀不到")
        expect(page.locator("#use-first")).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#pr-facts")).to_contain_text("合分 0.00")
        assert watched.page_errors == []
        _shot(page, "1874-unreadable-alternative")
