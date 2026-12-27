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
from aosr.gui.gradient_follow import FIXED_WORDS, NONE_WORDS, TUNABLE_WORDS
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.materials import library
from aosr.materials.search_library import SNAPSHOT_FILE, snapshot_bytes
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_gradient_follow import (
    BUILTIN_FIXED, NEW_PANEL, NEW_WOOL, OLD_PANEL, OLD_WOOL, _done_job, _exported, _follow, _renamed, _tried_job, _tried_labels)
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _data, _jobs
from tests.engine.test_material_gradient_library import _ENTRY, FIXED, USER, _fixed, _optimizable
from tests.engine.test_gui_search_misleading import drop_adopted_original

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


def _inner_snapshot(folder: Path, entries: tuple[library.OptimizableEntry, ...], *, tampered: bool = False) -> None:
    """搜尋資料夾內層的材料快照與 ``project.json`` 記的整份 SHA-256（搜尋開跑時寫的那一對）。"""
    content = snapshot_bytes(entries)
    (folder / SNAPSHOT_FILE).write_bytes(content + (b" " if tampered else b""))
    project = {"materials_path": str(folder / SNAPSHOT_FILE), "materials_sha256": hashlib.sha256(content).hexdigest()}
    (folder / folder_files.PROJECT_FILE).write_text(json.dumps(project), encoding="utf-8")


@pytest.mark.parametrize("outer", ["swapped", "removed"])
def test_names_come_from_the_verified_snapshot_inside_the_search_folder_first(tmp_path: Path, outer: str) -> None:
    """#1201-b：搜尋資料夾內層那一份材料快照的雜湊跟 ``project.json`` 對得上，就是搜尋真的用過的那一份。工作外層副本被換成
    格式合法、同代號別的名字（或整份不見），修前明細照外層（或現在的材料庫）印名字；內層驗得過的先用。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER,))
    folder = next((data_dir / "gradient" / job_id / "root").iterdir())
    _inner_snapshot(folder, (_optimizable(),))
    if outer == "swapped":
        (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).write_text(
            library.dump_user_library((_optimizable(label="別場的岩棉"),)), encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(job_id)
    assert _tried_labels(detail) == [f"{OLD_WOOL}{TUNABLE_WORDS}"] and detail["template_names_note"] is None


def test_an_inner_snapshot_that_fails_its_hash_is_not_trusted(tmp_path: Path) -> None:
    """對照 #1201-b：內層快照跟 ``project.json`` 記的雜湊對不上（被改過）就不採信，照原本的順序（外層快照、再現在的材料庫）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER,))
    folder = next((data_dir / "gradient" / job_id / "root").iterdir())
    _inner_snapshot(folder, (_optimizable(label="改過的內層岩棉"),), tampered=True)
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(job_id)
    assert _tried_labels(detail) == [f"{NEW_WOOL}{TUNABLE_WORDS}"]
    assert NEW_WOOL in cast(str, detail["template_names_note"])


def _fixed_zone_job(tmp_path: Path, *, library_at_start: bool) -> tuple[Path, FakeLauncher, str]:
    """前牆 r0_c1（固定區）整塊換成使用者固定材料（舊名），開一跑；``library_at_start``：開跑那一刻使用者材料庫有沒有這一筆
    （有就會帶 ``--materials``、工作資料夾留一份快照）。開跑之後現在的材料庫都放同一筆。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    zone = next(item for item in document["scene"]["surface_zones_by_wall"]["x0"] if item["id"] == "r0_c1")
    zone["material"] = _fixed().surface_material().model_dump(mode="json")
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    if library_at_start:
        user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    launcher = FakeLauncher()
    job_id = str(_jobs(data_dir, launcher).start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    snapshot = data_dir / "gradient" / job_id / USER_LIBRARY_NAME
    assert snapshot.is_file() is library_at_start
    user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    return data_dir, launcher, job_id


def test_a_lost_library_snapshot_still_names_the_replaced_fixed_zone(tmp_path: Path) -> None:
    """#1201-a：開跑時帶了使用者材料庫（``--materials``），工作資料夾那份快照之後不見了。修前當成「開跑時材料庫是空的」
    只比內建，使用者固定材料換上去的那一區不點名、基準警告整句消失（放一份壞 JSON 反而會講）。應有的快照遺失要跟
    讀不進來一樣，退回現在的材料庫比。"""
    data_dir, launcher, job_id = _fixed_zone_job(tmp_path, library_at_start=True)
    (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).unlink()
    warning = _follow(data_dir, launcher).detail(job_id)["baseline_warning"]
    assert isinstance(warning, str) and f"「{OLD_PANEL}」" in warning and "r0_c1" in warning, warning


def test_a_run_started_without_user_materials_still_compares_with_builtins_only(tmp_path: Path) -> None:
    """對照 #1201-a：開跑時使用者材料庫是空的（沒帶 ``--materials``，本來就沒有快照），那一區只是一個固定阻抗、不是從材料庫
    選上去的；之後材料庫才加了同一份，不該拿現在的材料庫回頭替舊那一跑點名。"""
    data_dir, launcher, job_id = _fixed_zone_job(tmp_path / "empty", library_at_start=False)
    assert _follow(data_dir, launcher).detail(job_id)["baseline_warning"] is None


@pytest.mark.parametrize(("snapshot_text", "reason"), [(None, "沒有存下來"), ("{壞掉的 JSON", "讀不進來")])
def test_without_a_usable_snapshot_every_row_of_the_table_is_named(tmp_path: Path, snapshot_text: str | None,
                                                                   reason: str) -> None:
    """#1201-e（之一）：同 ``test_template_tries_without_a_usable_snapshot_say_the_names_are_todays`` 的混合帳本，但比整串候選名，
    含內建固定材料與最後的「不貼」：補名字時漏了開跑時那一份（只傳現在的名字），內建那一列就退回裸代號。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER, f"fixed:{FIXED}", "fixed:gone_panel", f"fixed:{BUILTIN_FIXED}", "none"))
    if snapshot_text is not None:
        (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).write_text(snapshot_text, encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(job_id)
    builtin = next(entry.label for entry in library.builtin_entries() if entry.id == BUILTIN_FIXED)
    assert _tried_labels(detail) == [f"{NEW_WOOL}{TUNABLE_WORDS}", f"{NEW_PANEL}{FIXED_WORDS}", f"gone_panel{FIXED_WORDS}",
                                     f"{builtin}{FIXED_WORDS}", NONE_WORDS]
    assert reason in cast(str, detail["template_names_note"])


def test_after_adoption_the_warning_uses_the_current_name_of_the_same_material(tmp_path: Path) -> None:
    """#1201-e（之二）：存成方案之後才把那筆固定材料改名（參數不變）。存成之後跟結果頁同一份（現在的材料庫），警告要印新名；
    用錯成開跑時的快照就印舊名。修前只考「還沒存成方案」，拿掉 ``adoption is None`` 那個判斷照綠。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    exported = _exported()
    walls = cast(dict[str, list[Record]], cast(Record, exported["scene"])["surface_zones_by_wall"])
    next(item for item in walls["x0"] if item["id"] == "r0_c1")["material"] = _fixed().surface_material().model_dump(mode="json")
    job_id = _done_job(data_dir, launcher, exported)
    (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    renamed = _ENTRY.validate_python(_fixed().model_dump(mode="json") | {"label": "今日改名吸音板"})
    user_library_path(data_dir).write_text(library.dump_user_library((renamed,)), encoding="utf-8")
    follow = _follow(data_dir, launcher)
    adopted = cast(dict[str, object], follow.adopt(job_id)["adopted"])
    assert follow.detail(job_id)["baseline_warning"] is None  # #1742：採用時自動指回開跑那一刻的房間，提醒不出現
    drop_adopted_original(data_dir, str(adopted["scheme_id"]))  # 舊資料或人手清掉：提醒要用現在材料庫的名字
    after = follow.detail(job_id)["baseline_warning"]
    assert isinstance(after, str) and "「今日改名吸音板」" in after and OLD_PANEL not in after, after
