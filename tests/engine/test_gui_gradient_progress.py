"""搜尋跑的途中，網頁的進度照帳本現讀（#1381：狀態檔只在開跑寫過一次，「求值 0 次」掛了 45 分鐘）；一段算到一半時照進度檔
講算了幾次、上一次什麼時候算完，按停止會丟掉東西就先問（#2137）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gradient import search_progress
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, STATUS_FILE, STOP_FILE, TEMPLATES_FILE, SearchPhase
from aosr.gui import gradient_progress
from aosr.gui.gradient_completion import folder_snapshot
from aosr.gui.gradient_jobs import GradientJobs, gradient_routes
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_progress import live_progress, search_now, search_score
from aosr.gui.gradient_records import write_text_atomic
from tests.engine.test_gui_gradient_carry import Chain, _started, chain as chain
from tests.engine.test_gui_gradient_jobs import NAME, STATUS, FakeLauncher, Record, _data, _finish, _folder as _job_folder, _jobs

PROGRESS_NAME = "search-progress.json"

STARTED = {"state": "running", "started_at": "1970-01-01T00:16:40+00:00", "updated_at": "1970-01-01T00:16:40+00:00",
           "evaluations": 0, "rounds_done": 0, "last_value": None, "stop_reason": None, "template_evaluations": 0,
           "template_rounds_done": 0, "pid": 4242, "message": None}


def _write(path: Path, rows: list[object], *, mtime: float) -> None:
    path.write_text("\n".join(json.dumps(row) for row in [{"header": True}, *rows]) + "\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))


def _folder(tmp_path: Path) -> Path:
    (tmp_path / STATUS_FILE).write_text(json.dumps(STARTED), encoding="utf-8")
    os.utime(tmp_path / STATUS_FILE, (1_000.0, 1_000.0))
    descent = [{"phase": "descent", "value": 5.2 - step / 100, "decision": None} for step in range(40)]
    decision = {"phase": "round_decision", "value": 4.967, "decision": {"total_evaluations": 74, "round_evaluations": 3}}
    _write(tmp_path / LEDGER_FILE, [*descent, "壞掉的一列", decision], mtime=2_000.0)
    return tmp_path


def test_running_search_reads_counts_from_the_ledgers(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    progress = live_progress(folder, STARTED)
    assert (progress["evaluations"], progress["rounds_done"], progress["last_value"]) == (74, 1, 4.967)
    assert progress["template_evaluations"] == 0
    assert progress["updated_at"] == "1970-01-01T00:33:20+00:00"
    _write(folder / TEMPLATES_FILE, [{"phase": "template_try"},
                                     {"phase": "template_decision", "decision": {"total_evaluations": 36}}], mtime=3_000.0)
    progress = live_progress(folder, STARTED)
    assert (progress["template_evaluations"], progress["template_rounds_done"]) == (36, 1)
    assert progress["updated_at"] == "1970-01-01T00:50:00+00:00"


def test_before_the_first_ledger_line_nothing_changes(tmp_path: Path) -> None:
    (tmp_path / STATUS_FILE).write_text(json.dumps(STARTED), encoding="utf-8")
    progress = live_progress(tmp_path, STARTED)
    assert {key: progress[key] for key in ("evaluations", "rounds_done", "last_value", "updated_at")} == {
        "evaluations": 0, "rounds_done": 0, "last_value": None, "updated_at": STARTED["updated_at"]}


def test_finished_status_is_left_as_written(tmp_path: Path) -> None:
    """收尾之後狀態檔本來就對，不拿帳本改它（停止、失敗的原因與計數照狀態檔）。"""
    folder = _folder(tmp_path)
    for state in ("finished", "stopped", "failed", "interrupted"):
        status = {**STARTED, "state": state, "evaluations": 99}
        assert live_progress(folder, status) == status


def test_a_ledger_cut_back_to_its_header_drops_the_old_numbers(tmp_path: Path) -> None:
    """接續時帳本被截到只剩標頭：跟工作行程寫狀態檔一樣是零、None，不留截掉那段的分數（審查第 1 點）。"""
    status = {**STARTED, "evaluations": 74, "rounds_done": 1, "last_value": 4.967}
    _write(tmp_path / LEDGER_FILE, [], mtime=2_000.0)
    progress = live_progress(tmp_path, status)
    assert (progress["evaluations"], progress["rounds_done"], progress["last_value"]) == (0, 0, None)


def test_a_score_that_is_not_a_finite_number_is_left_blank(tmp_path: Path) -> None:
    """壞列裡的 NaN 不送進網頁（整份工作清單會變成送不出的 JSON，審查第 2 點）。"""
    path = tmp_path / LEDGER_FILE
    path.write_text('{"header": true}\n{"phase": "descent", "value": NaN, "decision": null}\n', encoding="utf-8")
    progress = live_progress(tmp_path, STARTED)
    assert progress["last_value"] is None
    assert json.dumps(progress, allow_nan=False)


def test_the_line_still_being_written_is_not_counted(tmp_path: Path) -> None:
    """最後一列沒有換行結尾是還在寫的，帳本讀取那邊也不收它（審查第 5 點）。"""
    folder = _folder(tmp_path)
    unfinished = {"phase": "round_decision", "value": 4.5, "decision": {"total_evaluations": 90}}
    with (folder / LEDGER_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(unfinished))
    progress = live_progress(folder, STARTED)
    assert (progress["evaluations"], progress["rounds_done"], progress["last_value"]) == (74, 1, 4.967)


def test_update_time_is_the_later_of_status_and_ledger(tmp_path: Path) -> None:
    """接續剛寫的狀態檔比帳本新：照狀態檔的時間，不往回跳到帳本那一刻（審查第 4 點）。"""
    folder = _folder(tmp_path)
    resumed = {**STARTED, "updated_at": "2026-11-29T07:00:00+00:00"}
    assert live_progress(folder, resumed)["updated_at"] == resumed["updated_at"]


def test_the_score_to_compare_is_the_one_after_swapping_materials(tmp_path: Path) -> None:
    """抓並排比高低時拿到換材料之前的分數（#2081）：依序是狀態檔、庚二帳本、換樣板最後一筆決定、結果檔。"""
    status = {**STARTED, "state": "finished", "last_value": 5.5}
    assert search_score(tmp_path, None) is None
    assert search_score(tmp_path, status) == 5.5
    folder = _folder(tmp_path)
    assert search_score(folder, status) == 4.967
    decided = {"phase": "round_decision", "value": 4.2, "decision": {"total_evaluations": 36}}
    trying = {"phase": "quick_score", "value": 3.9, "decision": None}  # 還在試的候選不算數
    _write(folder / TEMPLATES_FILE, [trying], mtime=3_000.0)
    assert search_score(folder, status) == 4.967
    _write(folder / TEMPLATES_FILE, [decided, trying], mtime=3_000.0)
    assert search_score(folder, status) == 4.2
    (folder / RESULT_FILE).write_text(json.dumps({"value": 4.1}), encoding="utf-8")
    assert search_score(folder, status) == 4.1
    (folder / RESULT_FILE).write_text("{寫到一半", encoding="utf-8")
    assert search_score(folder, status) == 4.2


# ---- 一段算到一半（#2137） ----

def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).isoformat(timespec="seconds")


def _computing(folder: Path, **changes: object) -> None:
    """最後一步改成 74 分鐘前開的、工作行程 73 分鐘前起來寫的狀態檔，加上一份進度：往下走算了 23 次、從 72 分鐘前算起、
    上一次 40 秒前算完花了 77 秒。``changes`` 裡時刻那幾格給數字就是幾秒前（負的是未來）。
    跟產品一樣寫好才換上去：考卷的網頁同時在讀，直接改寫會被讀到寫了一半的檔，清單就回 400。"""
    now = time.time()
    started = _iso(now - 73 * 60)
    record = folder.parents[1] / "job.json"
    job = json.loads(record.read_text(encoding="utf-8"))
    job["steps"][-1]["launched_at"] = now - 74 * 60
    write_text_atomic(record, json.dumps(job))
    write_text_atomic(folder / STATUS_FILE, json.dumps({**STATUS, "started_at": started}))
    progress = {"started_at": started, "phase": "descent", "round_number": None, "phase_started_at": 72.5 * 60,
                "redo_from": 72.5 * 60, "evaluations": 23, "last_finished_at": 40, "last_seconds": 77.0,
                "usual_seconds": 78.0, **changes}
    for key in ("phase_started_at", "redo_from", "last_finished_at"):
        if isinstance(ago := progress[key], (int, float)):
            progress[key] = _iso(now - ago)
    write_text_atomic(folder / PROGRESS_NAME, json.dumps(progress))


def _searching(tmp_path: Path) -> tuple[GradientJobs, FakeLauncher, str, Path]:
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    return jobs, launcher, str(view["job_id"]), _job_folder(data_dir, view, STATUS)


def _lines(jobs: GradientJobs, job_id: str) -> list[str] | None:
    now = cast("Record | None", jobs.get(job_id).get("search_now"))
    return None if now is None else cast(list[str], now["lines"])


def test_the_page_says_where_it_is_and_when_the_last_one_finished(tmp_path: Path) -> None:
    """抓在算的時候看不出算到哪：哪一段、這一段算了幾次、已經多久、上一次多久以前算完花了幾秒；比平常久很多就改講平常
    多久一次，只講事實、不說卡住。輪次的寫第幾輪；開算前與第一次還沒算完時不湊數字。"""
    jobs, _, job_id, folder = _searching(tmp_path)
    _computing(folder)
    where, last = cast(list[str], _lines(jobs, job_id))
    assert where == "正在算第一段：這一段算了 23 次，已經 1 小時 12 分"
    assert last.startswith("上一次算完是 4") and last.endswith(" 秒前，花了 77 秒")
    _computing(folder, phase="templates", round_number=2, evaluations=5, last_finished_at=12.5 * 60)
    assert _lines(jobs, job_id) == ["正在換材料種類第 2 輪：這一輪算了 5 次，已經 1 小時 12 分", "上一次算完是 12 分鐘前（平常一次約 78 秒）"]
    _computing(folder, phase="retune", evaluations=0, phase_started_at=0, last_finished_at=150)
    assert _lines(jobs, job_id) == ["正在算第一段收尾：這一段算了 0 次，已經不到 1 分鐘", "上一次算完是 2 分鐘前，花了 77 秒"]
    _computing(folder, phase="rounds", round_number=1, evaluations=0, last_finished_at=None, last_seconds=None, usual_seconds=None)
    assert _lines(jobs, job_id) == ["正在調厚度第 1 輪：這一輪算了 0 次，已經 1 小時 12 分", "第一次還沒算完"]
    _computing(folder, phase="prepare", redo_from=None, evaluations=0, last_finished_at=None, last_seconds=None, usual_seconds=None)
    assert _lines(jobs, job_id) == ["正在載入和核對，還沒開始算"]


@pytest.mark.parametrize("why", ["old program", "half written", "left by an earlier worker", "from before this step", "no time zone"])
def test_progress_that_cannot_be_trusted_leaves_the_page_as_before(tmp_path: Path, why: str) -> None:
    """舊資料夾沒有進度檔、寫壞、上一個行程留下的：頁面照樣讀得出其他進度，不拿它的數字，停止也照舊直接停。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    _computing(folder)
    path = folder / PROGRESS_NAME
    if why == "old program":
        path.unlink()
    elif why == "half written":
        path.write_text(path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    elif why == "left by an earlier worker":
        _computing(folder, started_at=_iso(time.time() - 9000))
    elif why == "from before this step":
        old = _iso(time.time() - 9000)
        _computing(folder, started_at=old)
        (folder / STATUS_FILE).write_text(json.dumps({**STATUS, "started_at": old}), encoding="utf-8")
    else:
        _computing(folder, last_finished_at=datetime.now().isoformat(timespec="seconds"))
    _as_before(jobs, launcher, job_id, folder)


def _as_before(jobs: GradientJobs, launcher: FakeLauncher, job_id: str, folder: Path) -> None:
    """進度不可信時的樣子：不多說一句，停止照舊直接停。"""
    view = jobs.get(job_id)
    assert "search_now" not in view and view["state"] == "searching"
    assert cast(Record, view["progress"])["evaluations"] == 7
    assert jobs.stop(job_id)["state"] == "stopping"
    assert (folder / STOP_FILE).is_file() and launcher.stopped == []


@pytest.mark.parametrize("changes", [
    pytest.param({"last_finished_at": -90}, id="last finish in the future"),
    pytest.param({"phase_started_at": -90, "redo_from": -90, "evaluations": 0}, id="stage starts in the future"),
    pytest.param({"redo_from": 3 * 3600}, id="redo point before this worker"),
    pytest.param({"phase_started_at": 3 * 3600, "redo_from": 3 * 3600}, id="stage starts before this worker"),
    pytest.param({"phase": "retune", "redo_from": 60, "evaluations": 0}, id="redo point after the stage start"),
    pytest.param({"redo_from": None}, id="no redo point"),
    pytest.param({"phase": "rounds"}, id="round number missing, thickness"),
    pytest.param({"phase": "templates"}, id="round number missing, materials"),
    pytest.param({"round_number": 2}, id="first stage with a round number"),
    pytest.param({"last_finished_at": None, "last_seconds": None, "usual_seconds": None}, id="counted but never finished one"),
    pytest.param({"usual_seconds": None}, id="half of the last one missing"),
    pytest.param({"evaluations": 0}, id="finished one but counted none"),
    pytest.param({"phase_started_at": 20}, id="last finish before the stage it counts for"),
    pytest.param({"phase": "prepare", "redo_from": None}, id="counted before starting"),
    pytest.param({"evaluations": 10**60}, id="huge count"),
    pytest.param({"phase": "rounds", "round_number": 10**60}, id="huge round number"),
    pytest.param({"last_seconds": 1e300}, id="huge last time"),
    pytest.param({"usual_seconds": 1e300}, id="huge usual time"),
    pytest.param({"phase": "templates", "round_number": 3, "phase_started_at": 10, "redo_from": 10, "evaluations": 1, "last_finished_at": 5},
                 id="last one took longer than this round has run"),
])
def test_progress_that_contradicts_itself_is_not_shown(tmp_path: Path, changes: dict[str, object]) -> None:
    """抓格式對、內容不可能的進度檔照印確定的數字（時鐘倒退、起點早於這個行程、第 None 輪、算了 23 次又說第一次還沒算完）。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    _computing(folder, **changes)
    _as_before(jobs, launcher, job_id, folder)


@pytest.mark.parametrize("offset", [0.0, 0.05, 0.5, 0.95])
def test_every_progress_a_long_search_writes_is_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: float) -> None:
    """對照組：擋不可能的耗時（複審）不准誤擋正常寫出的。真的進度記錄配假時鐘：前一段每次 77 秒、換到新的一輪每次不到
    2 秒，剛換段還零次（留著上一段最後一次）、剛算完第一次（平常仍是上一段的 77 秒）都要顯示；時刻只記到秒，四種零頭都走一遍。"""
    began = int(time.time()) - 900 + offset
    clock = [began]
    monkeypatch.setattr(search_progress, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(search_progress, "now_text", lambda: _iso(clock[0]))
    reporter = search_progress.SearchReporter(tmp_path, _iso(began), lambda: False)
    status: Record = {"state": "running", "started_at": _iso(began)}
    shown: list[Record] = []

    def look() -> None:
        with monkeypatch.context() as page:
            page.setattr(gradient_progress, "time", SimpleNamespace(time=lambda: clock[0]))
            found = search_now(tmp_path, status, began)
        assert found, (tmp_path / PROGRESS_NAME).read_text(encoding="utf-8")
        shown.append(cast(Record, json.loads((tmp_path / PROGRESS_NAME).read_text(encoding="utf-8"))))

    look()
    for phase, number, took in (("descent", None, 77.0), ("retune", None, 77.0), ("rounds", 1, 1.9), ("templates", 1, 0.04)):
        reporter.enter(cast(SearchPhase, phase), number)
        look()
        for _ in range(3):
            reporter()
            look()
            clock[0] += took
    first = [item for item in shown if item["phase"] == "rounds" and item["evaluations"] in (0, 1)]
    assert [(item["evaluations"], item["last_seconds"], item["usual_seconds"]) for item in first] == [(0, 77.0, 77.0)] * 2 + [(1, 1.9, 77.0)]


def test_a_leftover_from_the_same_second_is_not_shown(tmp_path: Path) -> None:
    """抓同一秒裡重開時拿上一個行程的數字：開始時刻只記到秒、兩個行程一樣，但檔案是這一步開起來之前寫的。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    second = int(time.time()) - 5
    _computing(folder, started_at=_iso(second), phase_started_at=5, redo_from=5, evaluations=0, last_finished_at=None,
               last_seconds=None, usual_seconds=None)
    (folder / STATUS_FILE).write_text(json.dumps({**STATUS, "started_at": _iso(second)}), encoding="utf-8")
    record = folder.parents[1] / "job.json"
    job = json.loads(record.read_text(encoding="utf-8"))
    job["steps"][-1]["launched_at"] = second + 0.6
    record.write_text(json.dumps(job), encoding="utf-8")
    assert _lines(jobs, job_id) is not None  # 這一步開起來之後寫的：採信
    os.utime(folder / PROGRESS_NAME, (second + 0.3, second + 0.3))
    _as_before(jobs, launcher, job_id, folder)


def test_stop_asks_first_and_nothing_happens_until_confirmed(tmp_path: Path) -> None:
    """抓按下去就停、丟掉一個多小時：先回要問的那一句（分鐘數照進度檔算），記號、服務、紀錄都沒動；帶確認再送才停，
    已經在停的再按不重問。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    _computing(folder)
    with TestClient(Starlette(routes=gradient_routes(jobs))) as client:
        path = f"/api/gradient/jobs/{job_id}/stop"
        record = (tmp_path / "data" / "gradient" / job_id / "job.json").read_bytes()
        asked = client.post(path)
        assert (asked.status_code, asked.json()["stop_asks"]) == (409, "第一段已經算了 1 小時 12 分，還沒算完。現在停，下次要從頭算。")
        assert not (folder / STOP_FILE).exists() and launcher.stopped == []
        assert (tmp_path / "data" / "gradient" / job_id / "job.json").read_bytes() == record
        assert client.get(f"/api/gradient/jobs/{job_id}").json()["state"] == "searching"
        stopped = client.post(path, params={"confirmed": _agreed(asked)})
        assert (stopped.status_code, stopped.json()["state"]) == (200, "stopping")
        assert (folder / STOP_FILE).is_file() and launcher.stopped == []
        assert client.post(path).status_code == 200


def _agreed(asked: httpx.Response) -> str:
    """人在視窗按「停止」時頁面帶回去的那一格；沒給這一格的是只送 1 的舊寫法。"""
    return str(asked.json().get("stop_for", "1"))


@pytest.mark.parametrize("answer", ["false", "0", "", "1", "true"])
def test_only_the_answer_to_this_question_counts_as_yes(tmp_path: Path, answer: str) -> None:
    """抓網址上有 confirmed 這幾個字就當成同意（連 false 都停）。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    _computing(folder)
    with TestClient(Starlette(routes=gradient_routes(jobs))) as client:
        asked = client.post(f"/api/gradient/jobs/{job_id}/stop", params={"confirmed": answer})
    assert asked.status_code == 409 and "第一段已經算了" in asked.json()["stop_asks"]
    assert not (folder / STOP_FILE).exists() and launcher.stopped == []


def test_a_yes_to_an_earlier_round_asks_again(tmp_path: Path) -> None:
    """抓視窗開著的時候已經算到別的地方，按「停止」照停：同一段往前走照停；換了一輪就照現在的再問一次，答了新的才停；
    換過去的那一輪才剛開始、沒東西會丟，照沒問過的規則直接停。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    path = f"/api/gradient/jobs/{job_id}/stop"
    with TestClient(Starlette(routes=gradient_routes(jobs))) as client:
        _computing(folder)
        first = _agreed(client.post(path))
        _computing(folder, phase="retune", phase_started_at=30, evaluations=0)  # 收尾跟第一段是同一個單位
        assert client.post(path).json()["stop_for"] == first
        _computing(folder, phase="templates", round_number=4)
        again = client.post(path, params={"confirmed": first})
        assert again.status_code == 409 and again.json()["stop_asks"].startswith("換材料種類第 4 輪已經算了")
        _computing(folder, phase="rounds", round_number=4)
        other = client.post(path, params={"confirmed": _agreed(again)})
        assert other.status_code == 409 and other.json()["stop_asks"].startswith("調厚度第 4 輪已經算了")
        assert not (folder / STOP_FILE).exists() and launcher.stopped == []
        _computing(folder, phase="rounds", round_number=5, phase_started_at=0, redo_from=0, evaluations=0)
        assert client.post(path, params={"confirmed": _agreed(other)}).json()["state"] == "stopping"
        assert (folder / STOP_FILE).is_file()


@pytest.mark.parametrize("now", ["full calculation", "ended", "carried on", "carried on and well into it"])
def test_a_yes_to_a_step_that_ended_never_stops_the_next_one(tmp_path: Path, now: str) -> None:
    """抓第一段問的那一句，按下去時已經換成別的一步，卻把新的那一步停掉。新的那一步會丟東西就照它的樣子再問。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    path = f"/api/gradient/jobs/{job_id}/stop"
    with TestClient(Starlette(routes=gradient_routes(jobs))) as client:
        _computing(folder)
        yes = _agreed(client.post(path))
        _finish(tmp_path / "data", launcher, jobs.get(job_id), EXIT_STOPPED if now.startswith("carried on") else 0)
        if now == "full calculation":
            jobs.endpoint(job_id)
        elif now != "ended":
            jobs.resume(job_id)
        if now == "carried on and well into it":
            _computing(folder)
        before = (folder.parents[1] / "job.json").read_bytes()
        late = client.post(path, params={"confirmed": yes})
        assert late.status_code == 409 and ("stop_asks" in late.json()) == (now == "carried on and well into it")
        assert not (folder / STOP_FILE).exists() and launcher.stopped == []
        assert (folder.parents[1] / "job.json").read_bytes() == before
        if now != "ended":  # 看過現在的樣子再按一次，照現行規則停得掉
            again = client.post(path, params={"confirmed": _agreed(late)} if "stop_asks" in late.json() else {})
            assert again.status_code == 200 and again.json()["state"] in ("stopping", "endpoint_stopping")


def test_a_late_yes_does_not_hold_the_step_about_to_open(tmp_path: Path, chain: Chain) -> None:
    """抓自動接著做、剛好在兩步之間：問的是搜尋，搜尋已經做完，不准拿那一聲「停止」擋掉正要開的完整重算。"""
    jobs, job_id = _started(_data(tmp_path), chain)
    folder = _job_folder(tmp_path / "data", {"job_id": job_id}, STATUS)
    _computing(folder)
    with TestClient(Starlette(routes=gradient_routes(jobs))) as client:
        path = f"/api/gradient/jobs/{job_id}/stop"
        yes, replies = _agreed(client.post(path)), []
        chain.ends(job_id, between=lambda: replies.append(client.post(path, params={"confirmed": yes}).status_code))
    assert replies == [409]
    assert not json.loads((folder.parents[1] / "job.json").read_text(encoding="utf-8"))["steps"][0]["stop_requested"]


def test_the_finished_check_ignores_the_progress_file(tmp_path: Path) -> None:
    """抓進度每動一次就重核一次結果檔：完成核對認的內容不含這一份只給人看的。"""
    (tmp_path / RESULT_FILE).write_text("{}", encoding="utf-8")
    before = folder_snapshot(tmp_path, endpoint=False)
    (tmp_path / PROGRESS_NAME).write_text('{"evaluations": 0}', encoding="utf-8")
    assert folder_snapshot(tmp_path, endpoint=False) == before
    (tmp_path / RESULT_FILE).write_text('{"value": 1}', encoding="utf-8")
    assert folder_snapshot(tmp_path, endpoint=False) != before


@pytest.mark.parametrize(("changes", "asks"), [
    ({"phase": "rounds", "round_number": 3}, "調厚度第 3 輪已經算了 1 小時 12 分。現在停，下次會從這一輪開頭重算；前面做完的都還在。"),
    ({"phase": "templates", "round_number": 1}, "換材料種類第 1 輪已經算了 1 小時 12 分。現在停，下次會從這一輪開頭重算；前面做完的都還在。"),
    ({"phase": "retune", "evaluations": 0, "phase_started_at": 30}, "第一段已經算了 1 小時 12 分，還沒算完。現在停，下次要從頭算。"),
    ({"phase": "prepare", "redo_from": None, "evaluations": 0, "last_finished_at": None, "last_seconds": None, "usual_seconds": None}, None),
    ({"phase": "rounds", "round_number": 2, "evaluations": 0, "phase_started_at": 0, "redo_from": 0}, None),
    ({"phase": "rounds", "round_number": 2, "evaluations": 0, "last_finished_at": None, "last_seconds": None, "usual_seconds": None}, "調厚度第 2 輪已經算了 1 小時 12 分。現在停，下次會從這一輪開頭重算；前面做完的都還在。"),
])
def test_stop_asks_only_when_something_would_be_lost(tmp_path: Path, changes: dict[str, object], asks: str | None) -> None:
    """抓沒東西會丟也多問一次（開算前的核對、一輪剛開始），或收尾重調只報自己那一小段的時間（前面的往下走也要重做）。"""
    jobs, _, job_id, folder = _searching(tmp_path)
    _computing(folder, **changes)
    if asks is None:
        assert jobs.stop(job_id)["state"] == "stopping" and (folder / STOP_FILE).is_file()
        return
    with pytest.raises(ValueError) as refused:
        jobs.stop(job_id)
    assert str(refused.value) == asks and not (folder / STOP_FILE).exists()


def test_stopping_the_full_calculation_never_asks(tmp_path: Path) -> None:
    """計算完整數據時按停止照舊直接停服務；就算資料夾裡還留著搜尋的進度檔（被強制結束留下的）也不拿它來問。"""
    jobs, launcher, job_id, folder = _searching(tmp_path)
    _finish(tmp_path / "data", launcher, jobs.get(job_id), 0)
    view = jobs.endpoint(job_id)
    _computing(folder)
    assert "search_now" not in jobs.get(job_id)
    assert jobs.stop(job_id)["state"] == "endpoint_stopping"
    assert launcher.stopped == [cast(list[Record], view["steps"])[-1]["unit"]]


def test_writing_progress_is_cheap_and_a_failed_write_leaves_no_old_numbers(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """每算完一次多花的時間量 100 次、平均要小於 50 毫秒；磁碟滿了寫不進去時計算照常、只講一次，舊的那一份也拿掉，
    免得頁面一直拿過期的數字。裡面那一支停止檢查每次剛好問一次。"""
    from aosr.gradient.search_progress import SearchReporter

    asked: list[int] = []

    def keep_going() -> bool:
        asked.append(1)
        return False

    reporter = SearchReporter(tmp_path, _iso(time.time()), keep_going)
    reporter.enter("descent")
    began = time.perf_counter()
    for _ in range(100):
        assert reporter() is False
    mean_ms = (time.perf_counter() - began) / 100 * 1000
    assert mean_ms < 50, f"每次更新進度平均 {mean_ms:.3f} 毫秒"
    assert len(asked) == 100
    assert json.loads((tmp_path / PROGRESS_NAME).read_text(encoding="utf-8"))["evaluations"] == 99

    def full(*_: object, **__: object) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full)
    assert reporter() is False and reporter() is False
    assert not (tmp_path / PROGRESS_NAME).exists()
    assert capsys.readouterr().err.count("計算照常繼續") == 1


def test_a_warning_that_cannot_be_written_never_ends_the_search(tmp_path: Path) -> None:
    """抓磁碟滿了、進度和那一句警告都寫不出去時整個搜尋跟著停：真的開一個行程、標準錯誤接到永遠寫滿的裝置，
    照樣一次一次問停止檢查、離開碼是 0（警告留在緩衝裡，行程收尾時會再寫一次，寫不出去離開碼就變 120）。"""
    source = ("import sys; from pathlib import Path; from aosr.gradient.search_progress import SearchReporter; asked = []; "
              "reporter = SearchReporter(Path(sys.argv[1]), 'x', lambda: bool(asked.append(1))); "
              "reporter.enter('descent'); [reporter() for _ in range(3)]; reporter.close(); print(len(asked))")
    with Path("/dev/full").open("w", encoding="utf-8") as full:
        done = subprocess.run([sys.executable, "-c", source, str(tmp_path / "gone")], stdout=subprocess.PIPE, stderr=full, text=True, check=False)
    assert (done.returncode, done.stdout) == (0, "3\n")
