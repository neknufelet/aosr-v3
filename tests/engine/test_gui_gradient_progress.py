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

import pytest

from aosr.gradient import search_progress
from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, STATUS_FILE, TEMPLATES_FILE, SearchPhase
from aosr.gui import gradient_progress
from aosr.gui.gradient_completion import folder_snapshot
from aosr.gui.gradient_progress import live_progress, search_now, search_score
from tests.engine._gradient_gui_cases import Record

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


def test_the_finished_check_ignores_the_progress_file(tmp_path: Path) -> None:
    """抓進度每動一次就重核一次結果檔：完成核對認的內容不含這一份只給人看的。"""
    (tmp_path / RESULT_FILE).write_text("{}", encoding="utf-8")
    before = folder_snapshot(tmp_path, endpoint=False)
    (tmp_path / PROGRESS_NAME).write_text('{"evaluations": 0}', encoding="utf-8")
    assert folder_snapshot(tmp_path, endpoint=False) == before
    (tmp_path / RESULT_FILE).write_text('{"value": 1}', encoding="utf-8")
    assert folder_snapshot(tmp_path, endpoint=False) != before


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
