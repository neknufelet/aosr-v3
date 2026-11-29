"""搜尋跑的途中，網頁的進度照帳本現讀（#1381：狀態檔只在開跑寫過一次，「求值 0 次」掛了 45 分鐘）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from aosr.gradient.folder_files import LEDGER_FILE, STATUS_FILE, TEMPLATES_FILE
from aosr.gui.gradient_progress import live_progress

STARTED = {"state": "running", "started_at": "2026-11-29T06:43:00+00:00", "updated_at": "2026-11-29T06:43:00+00:00",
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
