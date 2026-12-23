"""搜尋跑的途中，網頁的進度照帳本現讀（#1381：狀態檔只在開跑寫過一次，「求值 0 次」掛了 45 分鐘）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, STATUS_FILE, TEMPLATES_FILE
from aosr.gui.gradient_progress import live_progress, search_score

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
