"""#1468（#1201 審查留下）：第三階段每一跑明細裡材料名字從哪一份材料庫取、讀失敗怎麼講。

開服務那一層是替身（不開真搜尋），帳本與材料快照都是考卷自己編的小檔；材料用 ``test_material_gradient_library`` 那兩筆自編材料。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

import aosr.gui.gradient_follow as follow_module
from aosr.gradient import folder_files
from aosr.gui.gradient_follow import FIXED_WORDS, TUNABLE_WORDS
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.materials import library
from aosr.materials.search_library import SNAPSHOT_FILE, snapshot_bytes
from tests.engine.test_gui_gradient_follow import (
    NEW_WOOL, OLD_WOOL, _follow, _renamed, _tried_job, _tried_labels)
from tests.engine.test_gui_gradient_jobs import FakeLauncher, Record, _data
from tests.engine.test_material_gradient_library import FIXED, USER, _optimizable

Labels = list[str]


def _name(label: str) -> str:
    """表上一格去掉「（可調）」「（固定，整塊選或不選）」那一段，剩材料名或裸代號。"""
    return label.removesuffix(TUNABLE_WORDS).removesuffix(FIXED_WORDS)


def _all_labels(detail: Record) -> Labels:
    return [str(item["label"]) for found in cast(list[Record], detail["template_tries"])
            for item in cast(list[Record], found["tries"])]


def test_one_detail_reads_the_template_ledger_once_so_the_note_matches_the_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1201-c：快照沒存時 ``_tries`` 讀兩次換樣板帳本（``templates.jsonl``），兩讀之間搜尋追加了下一輪，表上就多出一個
    裸代號、那一句卻沒提它（名字照現在材料庫查得到的也沒補）。一次明細只解析一次帳本，表跟那一句出自同一批列。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER,))
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    ledger = next((data_dir / "gradient" / job_id / "root").iterdir()) / folder_files.TEMPLATES_FILE
    later = [{"phase": "quick_score", "round": 1, "candidate": f"x0@r0_c0->fixed:{FIXED}", "value": 2.5},
             {"phase": "template_decision", "round": 1, "value": 2.4, "stop_reason": "沒有超過改善門檻",
              "decision": {"baseline_value": 2.4, "accepted": None}}]
    real = follow_module.template_tries
    reads: list[Path] = []

    def appended_after_first_read(folder: Path, labels: dict[str, str]) -> list[dict[str, object]]:
        found = real(folder, labels)
        if not reads:
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write("".join(json.dumps(row) + "\n" for row in later))
        reads.append(folder)
        return found

    monkeypatch.setattr(follow_module, "template_tries", appended_after_first_read)
    detail = _follow(data_dir, launcher).detail(job_id)
    note = cast(str, detail["template_names_note"])
    assert len(reads) == 1
    assert all(f"「{_name(label)}」" in note for label in _all_labels(detail)), (_all_labels(detail), note)



def test_an_unreadable_current_library_is_not_reported_as_missing_the_code(tmp_path: Path) -> None:
    """#1201-d：快照沒存、帳本有使用者材料代號，現在的材料庫又讀不進來（壞 JSON）。修前吞掉讀取錯誤只比內建，
    那一句說「代號 … 現在的材料庫也查不到」——其實是讀不進來、不是查不到。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER,))
    user_library_path(data_dir).write_text("{壞掉的 JSON", encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(job_id)
    note = cast(str, detail["template_names_note"])
    assert USER in note and "讀不進來" in note and "也查不到" not in note, note
    assert _tried_labels(detail) == [f"{USER}{TUNABLE_WORDS}"]
