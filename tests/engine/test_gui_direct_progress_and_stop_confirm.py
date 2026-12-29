"""搜尋算到一半的樣子，與按停止會丟掉東西時先問（直解，#2216）：進度檔不可信、自相矛盾就當沒有；問的那一句只對當時那一段算數。"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, cast

import httpx
import pytest

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.folder_files import SEARCH_PROGRESS_FILE, STATUS_FILE, STOP_FILE
from aosr.gui.gradient_progress import StopAsks
from tests.engine._direct_gui_cases import (
    JOBS, DirectChain, DirectPage, _direct_computing, _direct_data, _direct_ended, _direct_folder, _direct_open, _direct_serve, _iso,
)
from tests.engine._gradient_gui_cases import STATUS, Record

NEVER_FINISHED: Record = {"evaluations": 0, "last_finished_at": None, "last_seconds": None, "usual_seconds": None}
FIRST_STAGE = "第一段已經算了 1 小時 12 分，還沒算完。現在停，下次要從頭算。"


def _round_asks(what: str) -> str:
    return f"{what}已經算了 1 小時 12 分。現在停，下次會從這一輪開頭重算；前面做完的都還在。"


class Searching(NamedTuple):
    page: DirectPage
    job_id: str
    folder: Path

    @property
    def lines(self) -> list[str] | None:
        now = cast("Record | None", self.page.view(self.job_id).get("search_now"))
        return None if now is None else cast(list[str], now["lines"])

    @property
    def record(self) -> Path:
        return self.page.data_dir / "gradient" / self.job_id / "job.json"

    def stop(self, confirmed: str | None = None) -> httpx.Response:
        """共用頁那一種問法：問的句子與那一句的代號在 ``stop_asks``、``stop_for``。"""
        return cast(httpx.Response, self.page.client.post(
            f"{JOBS}/{self.job_id}/stop", params={} if confirmed is None else {"confirmed": confirmed}, json={}))

    def nothing_stopped(self) -> bool:
        return not (self.folder / STOP_FILE).exists() and self.page.launcher.stopped == []

    def plain(self) -> None:
        """進度不可信時的樣子：不多說一句，其他進度照讀，停止照舊直接停。"""
        view = self.page.view(self.job_id)
        assert "search_now" not in view and view["state"] == "searching"
        assert cast(Record, view["progress"])["evaluations"] == STATUS["evaluations"]
        assert self.stop().json()["state"] == "stopping"
        assert (self.folder / STOP_FILE).is_file() and self.page.launcher.stopped == []


@pytest.fixture
def searching(tmp_path: Path) -> Iterator[Searching]:
    """網頁開著，一份直解的搜尋正在跑。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        yield Searching(page, job_id, _direct_folder(page.data_dir, job_id, STATUS))


def _asked(answer: httpx.Response) -> str:
    """要人先答的那一句的代號（答「停止」時原樣帶回去）。"""
    assert answer.status_code == 409, answer.text
    return str(answer.json()["stop_for"])


def test_the_page_says_which_stage_how_many_and_when_the_last_one_finished(searching: Searching) -> None:
    """哪一段、第幾輪、算了幾次、已經多久、上一次什麼時候算完；比平常久很多只改講平常多久一次；沒有的數字不湊。"""
    _direct_computing(searching.folder)
    where, last = cast(list[str], searching.lines)
    assert where == "正在算第一段：這一段算了 23 次，已經 1 小時 12 分"
    assert last.startswith("上一次算完是 4") and last.endswith(" 秒前，花了 77 秒")
    for changes, said in (
        ({"phase": "templates", "round_number": 2, "evaluations": 5, "last_finished_at": 12.5 * 60},
         ["正在換材料種類第 2 輪：這一輪算了 5 次，已經 1 小時 12 分", "上一次算完是 12 分鐘前（平常一次約 78 秒）"]),
        ({"phase": "retune", "evaluations": 0, "phase_started_at": 0, "last_finished_at": 150},
         ["正在算第一段收尾：這一段算了 0 次，已經不到 1 分鐘", "上一次算完是 2 分鐘前，花了 77 秒"]),
        ({"phase": "rounds", "round_number": 1, **NEVER_FINISHED},
         ["正在調厚度第 1 輪：這一輪算了 0 次，已經 1 小時 12 分", "第一次還沒算完"]),
        ({"phase": "prepare", "redo_from": None, **NEVER_FINISHED}, ["正在載入和核對，還沒開始算"]),
    ):
        _direct_computing(searching.folder, **changes)
        assert searching.lines == said


@pytest.mark.parametrize("why", ["old program", "half written", "left by an earlier worker", "from before this step", "no time zone"])
def test_progress_that_cannot_be_trusted_leaves_the_page_as_before(searching: Searching, why: str) -> None:
    """沒有進度檔、寫到一半、上一個行程或上一步留下的、沒寫時區：不拿它的數字，停止照舊直接停。"""
    path, old = searching.folder / SEARCH_PROGRESS_FILE, _iso(time.time() - 9000)
    _direct_computing(searching.folder)
    if why == "old program":
        path.unlink()
    elif why == "half written":
        path.write_text(path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    elif why == "no time zone":
        _direct_computing(searching.folder, last_finished_at=datetime.now().isoformat(timespec="seconds"))
    else:
        _direct_computing(searching.folder, started_at=old)
        if why == "from before this step":
            (searching.folder / STATUS_FILE).write_text(json.dumps({**STATUS, "started_at": old}), encoding="utf-8")
    searching.plain()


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
    pytest.param({**NEVER_FINISHED, "evaluations": 23}, id="counted but never finished one"),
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
def test_progress_that_contradicts_itself_is_not_shown(searching: Searching, changes: Record) -> None:
    """格式對、內容不可能（時鐘倒退、起點早於這個行程、第 None 輪、算了 23 次又說第一次還沒算完）：不照印。"""
    _direct_computing(searching.folder, **changes)
    searching.plain()


def test_a_leftover_from_the_same_second_is_not_shown(searching: Searching) -> None:
    """同一秒裡重開：兩個行程的開始時刻只記到秒、寫的一樣；檔案是這一步開起來之前寫的就是上一個留下的。"""
    folder, second = searching.folder, int(time.time()) - 5
    _direct_computing(folder, started_at=_iso(second), phase_started_at=5, redo_from=5, **NEVER_FINISHED)
    (folder / STATUS_FILE).write_text(json.dumps({**STATUS, "started_at": _iso(second)}), encoding="utf-8")
    job = json.loads(searching.record.read_text(encoding="utf-8"))
    job["steps"][-1]["launched_at"] = second + 0.6
    searching.record.write_text(json.dumps(job), encoding="utf-8")
    assert searching.lines is not None  # 這一步開起來之後寫的：採信
    os.utime(folder / SEARCH_PROGRESS_FILE, (second + 0.3, second + 0.3))
    searching.plain()


def test_stop_asks_first_and_only_the_answer_to_that_question_stops(searching: Searching) -> None:
    """會丟掉一個多小時就先問，記號、服務、紀錄都不動；網址上隨便帶個 confirmed 不算同意；帶著剛問的那一句才停，已經在停的不重問。"""
    _direct_computing(searching.folder)
    before = searching.record.read_bytes()
    asked = searching.stop()
    assert asked.json()["stop_asks"] == FIRST_STAGE
    for answer in ("false", "0", "", "1", "true"):
        again = searching.stop(answer)
        assert (_asked(again), again.json()["stop_asks"]) == (_asked(asked), FIRST_STAGE)
    assert searching.nothing_stopped() and searching.record.read_bytes() == before
    assert searching.page.view(searching.job_id)["state"] == "searching"
    stopped = searching.stop(_asked(asked))
    assert (stopped.status_code, stopped.json()["state"]) == (200, "stopping")
    assert (searching.folder / STOP_FILE).is_file() and searching.page.launcher.stopped == []
    assert searching.stop().status_code == 200


@pytest.mark.parametrize(("changes", "asks"), [
    ({"phase": "rounds", "round_number": 3}, _round_asks("調厚度第 3 輪")),
    ({"phase": "templates", "round_number": 1}, _round_asks("換材料種類第 1 輪")),
    ({"phase": "rounds", "round_number": 2, **NEVER_FINISHED}, _round_asks("調厚度第 2 輪")),
    ({"phase": "retune", "evaluations": 0, "phase_started_at": 30}, FIRST_STAGE),  # 收尾要連前面的往下走一起重做
    ({"phase": "prepare", "redo_from": None, **NEVER_FINISHED}, None),
    ({"phase": "rounds", "round_number": 2, "evaluations": 0, "phase_started_at": 0, "redo_from": 0}, None),
])
def test_stop_asks_only_when_something_would_be_lost(searching: Searching, changes: Record, asks: str | None) -> None:
    """會丟的講清楚丟多少；沒東西會丟（開算前的核對、一輪剛開始）不多問。"""
    _direct_computing(searching.folder, **changes)
    if asks is None:
        assert searching.stop().json()["state"] == "stopping" and (searching.folder / STOP_FILE).is_file()
        return
    with pytest.raises(StopAsks) as refused:
        searching.page.jobs.stop(searching.job_id)
    assert str(refused.value) == asks == searching.stop().json()["stop_asks"] and searching.nothing_stopped()


def test_a_yes_to_an_earlier_round_asks_again(searching: Searching) -> None:
    """視窗開著時已經換了一輪：照現在的再問一次，答了新的才停；同一段往前走不必重問；換過去的那一輪沒東西會丟就直接停。"""
    folder = searching.folder
    _direct_computing(folder)
    first = _asked(searching.stop())
    _direct_computing(folder, phase="retune", phase_started_at=30, evaluations=0)  # 收尾跟第一段是同一個單位
    assert _asked(searching.stop()) == first
    _direct_computing(folder, phase="templates", round_number=4)
    again = searching.stop(first)
    assert again.status_code == 409 and again.json()["stop_asks"] == _round_asks("換材料種類第 4 輪")
    _direct_computing(folder, phase="rounds", round_number=4)
    other = searching.stop(_asked(again))
    assert other.status_code == 409 and other.json()["stop_asks"] == _round_asks("調厚度第 4 輪")
    assert searching.nothing_stopped()
    _direct_computing(folder, phase="rounds", round_number=5, phase_started_at=0, redo_from=0, evaluations=0)
    assert searching.stop(_asked(other)).json()["state"] == "stopping" and (folder / STOP_FILE).is_file()


@pytest.mark.parametrize("now", ["full calculation", "ended", "carried on", "carried on and well into it"])
def test_a_yes_to_a_step_that_ended_never_stops_the_next_one(searching: Searching, now: str) -> None:
    """問的那一步已經結束、換成別的一步：舊的同意停不到新的；新的會丟東西就照它的樣子再問，看過再按才停。"""
    page, job_id, folder = searching.page, searching.job_id, searching.folder
    _direct_computing(folder)
    yes = _asked(searching.stop())
    _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED if now.startswith("carried on") else 0)
    if now != "ended":
        assert page.act(job_id, "endpoint" if now == "full calculation" else "resume").status_code == 200
    asks_again = now == "carried on and well into it"
    if asks_again:
        _direct_computing(folder)
    before = searching.record.read_bytes()
    late = searching.stop(yes)
    assert late.status_code == 409 and ("stop_asks" in late.json()) == asks_again
    assert searching.nothing_stopped() and searching.record.read_bytes() == before
    if now != "ended":
        again = searching.stop(_asked(late) if asks_again else None)
        assert again.status_code == 200 and again.json()["state"] in ("stopping", "endpoint_stopping")


def test_stopping_the_full_calculation_never_asks(searching: Searching) -> None:
    """計算完整數據時按停止直接停服務；資料夾裡留著搜尋的進度檔也不拿來問、不拿來顯示。"""
    page, job_id = searching.page, searching.job_id
    _direct_ended(page.jobs, page.launcher, job_id)
    assert page.act(job_id, "endpoint").status_code == 200
    _direct_computing(searching.folder)
    assert searching.lines is None
    assert searching.stop().json()["state"] == "endpoint_stopping"
    assert page.launcher.stopped == [page.launcher.launched[-1][0]]


def test_a_late_yes_does_not_hold_the_step_about_to_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """自動接著做、剛好在兩步之間：問的是搜尋，搜尋已經做完，那一聲「停止」不准擋掉正要開的完整重算。"""
    chain = DirectChain(monkeypatch)
    with _direct_serve(_direct_data(tmp_path), chain) as page:
        job_id, = _direct_open(page.jobs, carry_on=True)
        now, replies = Searching(page, job_id, _direct_folder(page.data_dir, job_id, STATUS)), list[int]()
        _direct_computing(now.folder)
        yes = _asked(now.stop())
        chain.ends(job_id, between=lambda: replies.append(now.stop(yes).status_code))
        assert replies == [409] and chain.opened() == [f"{job_id}-0", f"{job_id}-1"]
        assert not json.loads(now.record.read_text(encoding="utf-8"))["steps"][0]["stop_requested"]
        assert page.view(job_id)["state"] == "endpoint_running"
