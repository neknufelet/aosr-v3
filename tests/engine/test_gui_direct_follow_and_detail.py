"""每一跑的明細（直解，#2208、#2216）：名字照開跑當時的材料庫、分數照它那把尺、「只能參考」那一句照它那份方案，讀不到就照實講。

工作由產品自己的預覽與開跑開出來；搜尋資料夾裡的帳本標頭與列由這裡編，數字沒有一格是算出來的。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import DIRECT_RESULT_VERSION
from aosr.gui import gradient_direct, gradient_follow, gradient_jobs, reference_only, zone_construction
from aosr.gui.gradient_follow import FIXED_WORDS, NONE_WORDS, TUNABLE_WORDS, search_rulers
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.materials import library
from aosr.materials.search_library import SNAPSHOT_FILE, snapshot_bytes
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import (
    DirectRaces, _direct_answer_zone, _direct_data, _direct_ended, _direct_folder, _direct_follow, _direct_forget_original, _direct_jobs, _direct_open,
    _direct_press, _direct_recalculated, _direct_room, _direct_searched, _direct_serve, _direct_zone,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, SEARCH, STATUS, Record, _design, _scheme
from tests.engine._library_entry_cases import _ENTRY, FIXED, _fixed
from tests.engine._surface_zone_cases import NEW, room109_document
from tests.engine._wall_word_cases import _turned

WOOL = "rock_wool_60k"
BUILTIN = "glass_wool_48k_50mm_gap50"
PLAIN = {"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}
DETAIL_KEYS = {"job_id", "state", "max_steps", "descent_steps", "notes", "failures", "baseline_warning", "template_tries",
               "template_names_note", "template_ruler", "adopted"}
OTHER_PROGRAM = "calc-v1:" + "9" * 64


# ---- 材料名字：搜尋資料夾裡驗得過的 → 開跑時的 → 現在的 → 代號 ----

def _wool(label: str) -> library.OptimizableEntry:
    return cast(library.OptimizableEntry, _ENTRY.validate_python({
        "kind": "optimizable", "id": WOOL, "label": label, "provenance": "model", "source": "考卷自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}))


def _panel(label: str) -> library.FixedEntry:
    return cast(library.FixedEntry, _ENTRY.validate_python(_fixed().model_dump(mode="json") | {"label": label}))


def _library(when: str) -> tuple[library.OptimizableEntry, library.FixedEntry]:
    """同樣兩個代號，``when`` 那一份的名字。"""
    return _wool(f"岩棉（{when}）"), _panel(f"吸音板（{when}）")


def _tried(folder: Path, round_number: int, *targets: str) -> str:
    """換樣板帳本的一輪：每個目標一列快篩，最後一列決定（沒換上）。"""
    rows: list[Record] = [{"phase": "quick_score", "round": round_number, "candidate": f"x0@r0_c0->{target}", "value": 2.5} for target in targets]
    rows.append({"phase": "template_decision", "round": round_number, "value": 2.4, "stop_reason": "沒有超過改善門檻",
                 "decision": {"baseline_value": 2.4, "accepted": None}})
    return "".join(json.dumps(row) + "\n" for row in rows)


def _labels(detail: Record) -> list[str]:
    return [str(tried["label"]) for found in cast(list[Record], detail["template_tries"]) for tried in cast(list[Record], found["tries"])]


@pytest.mark.parametrize(("outer", "inner", "today", "named", "note"), [
    pytest.param("kept", None, "readable", "開跑時", (), id="the snapshot of that run"),
    pytest.param("another", "whole", "readable", "開跑時", (), id="inner snapshot before a swapped outer one"),
    pytest.param("gone", "whole", "readable", "開跑時", (), id="inner snapshot when the outer one is gone"),
    pytest.param("gone", "tampered", "readable", "現在", ("沒有存下來", "的名字照現在的材料庫"), id="inner snapshot failing its hash"),
    pytest.param("gone", None, "readable", "現在", ("沒有存下來", "的名字照現在的材料庫"), id="no snapshot"),
    pytest.param("broken", None, "readable", "現在", ("讀不進來", "的名字照現在的材料庫"), id="broken snapshot"),
    pytest.param("gone", None, "broken", None, ("沒有存下來", "現在的材料庫也讀不進來"), id="today's library cannot be read"),
    pytest.param("kept", None, "new builtin", "開跑時", (), id="a builtin added later under the same id"),
])
def test_materials_are_named_as_they_were_when_the_run_started(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outer: str, inner: str | None, today: str, named: str | None, note: tuple[str, ...]) -> None:
    """「換樣板試過什麼」每一列都有名字：先照搜尋資料夾裡雜湊對得上的那一份，再照開跑時的；都沒有才照現在的，而且明講是哪幾筆。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    user_library_path(data_dir).write_text(library.dump_user_library(_library("開跑時")), encoding="utf-8")
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    kept, started, changes = jobs.root / job_id / USER_LIBRARY_NAME, _library("開跑時"), dict[str, object]()
    if outer == "gone":
        kept.unlink()
    elif outer != "kept":
        kept.write_text("{壞掉的 JSON" if outer == "broken" else library.dump_user_library(_library("別場")), encoding="utf-8")
    if inner is not None:
        changes = {"materials_path": "materials.json", "materials_sha256": hashlib.sha256(snapshot_bytes(started[:1], started[1:])).hexdigest()}
    folder = _direct_folder(data_dir, job_id, None, **changes)
    if inner is not None:
        (folder / SNAPSHOT_FILE).write_bytes(snapshot_bytes(started[:1], started[1:]) + (b" " if inner == "tampered" else b""))
    if today == "new builtin":
        builtin = (*library.builtin_entries(), _panel("後來內建的同代號"))
        monkeypatch.setattr(library, "builtin_entries", lambda: builtin)
        monkeypatch.setattr(gradient_follow, "builtin_entries", lambda: builtin)
        user_library_path(data_dir).unlink()
    else:
        user_library_path(data_dir).write_text("{壞掉的 JSON" if today == "broken" else library.dump_user_library(_library("現在")), encoding="utf-8")
    follow, ledger = _direct_follow(jobs), folder / folder_files.TEMPLATES_FILE
    ledger.write_text("{}\n" + _tried(folder, 0, WOOL, f"fixed:{FIXED}", f"fixed:{BUILTIN}", "none"), encoding="utf-8")
    detail = follow.detail(job_id)
    own = next(entry.label for entry in library.builtin_entries() if entry.id == BUILTIN)
    wool, panel = (WOOL, FIXED) if named is None else (f"岩棉（{named}）", f"吸音板（{named}）")
    assert _labels(detail) == [f"{wool}{TUNABLE_WORDS}", f"{panel}{FIXED_WORDS}", f"{own}{FIXED_WORDS}", NONE_WORDS]
    said = str(detail["template_names_note"] or "")
    assert all(words in said for words in note) and bool(said) == bool(note)
    if named is None:
        assert f"代號 {WOOL}、{FIXED}" in said and "也查不到" not in said
    elif note:
        assert f"「{wool}」「{panel}」" in said and own not in said
    # 對照：只試過內建材料與「不貼」的那一場，名字不靠快照，不講那一句
    ledger.write_text("{}\n" + _tried(folder, 0, f"fixed:{BUILTIN}", "none"), encoding="utf-8")
    assert follow.detail(job_id)["template_names_note"] is None


def test_the_table_and_its_note_come_from_one_reading_of_the_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一次明細只讀一次換樣板帳本：讀完那一刻搜尋剛好追加下一輪，表上也不會多出那一句沒提到的裸代號；兩邊都查不到的照印代號、講出來。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    folder = _direct_folder(data_dir, job_id)
    user_library_path(data_dir).write_text(library.dump_user_library(_library("現在")), encoding="utf-8")
    ledger, real, reads = folder / folder_files.TEMPLATES_FILE, gradient_follow.template_tries, list[Path]()
    ledger.write_text("{}\n" + _tried(folder, 0, WOOL, "fixed:gone_panel"), encoding="utf-8")

    def appended_after(where: Path, labels: dict[str, str]) -> list[Record]:
        found = real(where, labels)
        reads.append(where)
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(_tried(folder, len(reads), f"fixed:{FIXED}"))
        return found

    monkeypatch.setattr(gradient_follow, "template_tries", appended_after)
    detail = _direct_follow(jobs).detail(job_id)
    note = str(detail["template_names_note"])
    assert len(reads) == 1 and _labels(detail) == [f"岩棉（現在）{TUNABLE_WORDS}", f"gone_panel{FIXED_WORDS}"]
    assert "「岩棉（現在）」" in note and "gone_panel 現在的材料庫也查不到，照印代號" in note and "吸音板" not in note


@pytest.mark.parametrize("at_start", [True, False])
def test_a_lost_library_snapshot_is_not_an_empty_library(tmp_path: Path, at_start: bool) -> None:
    """固定區整塊換成使用者材料：開跑時帶過材料庫、快照後來不見的，照現在的材料庫點名；開跑時本來就沒有使用者材料的，不回頭替它點名。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=_fixed().surface_material().model_dump(mode="json"))
    if at_start:
        user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    kept = jobs.root / job_id / USER_LIBRARY_NAME
    assert kept.is_file() is at_start
    kept.unlink(missing_ok=True)
    warning = _direct_follow(jobs).detail(job_id)["baseline_warning"]
    if at_start:
        assert f"「{_fixed().label}」" in str(warning) and "r0_c1" in str(warning)
    else:
        assert warning is None


def test_after_adoption_the_warning_uses_the_current_name_of_the_same_material(tmp_path: Path) -> None:
    """放進 04 之後跟結果頁同一份：材料改了名就講現在的名字，不講開跑時的。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    user_library_path(data_dir).write_text(library.dump_user_library((_panel("當時的名字"),)), encoding="utf-8")
    job_id = _direct_press(jobs)
    folder = _direct_recalculated(jobs, launcher, job_id)
    _direct_answer_zone(folder, "x0", "r0_c1", material=_fixed().surface_material().model_dump(mode="json"))
    user_library_path(data_dir).write_text(library.dump_user_library((_panel("今日改名吸音板"),)), encoding="utf-8")
    follow = _direct_follow(jobs)
    adopted = cast(Record, follow.adopt(job_id)["adopted"])
    assert follow.detail(job_id)["baseline_warning"] is None  # 放進 04 時自動指回開跑那一刻的房間
    _direct_forget_original(data_dir, str(adopted["scheme_id"]))
    after = str(follow.detail(job_id)["baseline_warning"])
    assert "「今日改名吸音板」" in after and "當時的名字" not in after


# ---- 進度、注意、失敗原因 ----

def test_detail_shows_steps_notes_and_the_full_failure_line(tmp_path: Path) -> None:
    """步數上限照開跑那一次、注意行撈得出來、失敗原因是真正那一行；還在跑與停下的不當成失敗。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened(max_steps=45)
        first = page.detail(job_id)
        assert first["descent_steps"] is None and first["max_steps"] == 45 and first["failures"] == []
        folder = _direct_folder(page.data_dir, job_id)
        rows = [{"step": step, "phase": "descent"} for step in range(11)]
        head = json.dumps({"ledger_version": "aosr.material_gradient_ledger.v8"})
        (folder / folder_files.LEDGER_FILE).write_text("\n".join([head, *map(json.dumps, rows), "寫到一半"]), encoding="utf-8")
        note, failure = "注意：材料 my_wool 的空腔不調（固定 0.05 m）", "梯度搜尋接續失敗：MaterialsRefused：材料庫快照被改過，拒收"
        logs = page.data_dir / "gradient" / job_id / "steps"
        (logs / "0.log").write_text(f"{note}\n開始搜尋\n", encoding="utf-8")
        running = page.detail(job_id)
        assert running["descent_steps"] == 10 and running["notes"] == [note] and running["failures"] == []
        _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED)
        stopped = page.detail(job_id)
        assert stopped["state"] == "stopped" and stopped["failures"] == []
        assert page.act(job_id, "resume").status_code == 200
        (logs / "1.log").write_text("\n".join([failure, *(f"收尾第 {index} 行" for index in range(20))]) + "\n", encoding="utf-8")
        _direct_ended(page.jobs, page.launcher, job_id, 1)
        failed = page.detail(job_id)
        assert failed["state"] == "failed" and failed["failures"] == [failure] and failed["notes"] == [note]


def test_detail_of_a_launch_failure_shows_the_service_error(tmp_path: Path) -> None:
    """服務根本沒開成、沒有任何輸出：明細照樣讀得到，服務的錯在那一步上。"""
    launcher = DirectRaces(**{"0": "refused"})
    launcher.why = "找不到服務管理"
    with _direct_serve(_direct_data(tmp_path), launcher) as page:
        with pytest.raises(LaunchFailed, match="找不到服務管理"):
            _direct_press(page.jobs)
        job_id, = page.job_ids()
        detail = page.detail(job_id)
        assert detail["state"] == "failed" and detail["failures"] == [] and detail["template_tries"] == []
        assert cast(list[Record], page.view(job_id)["steps"])[0]["error"] == "服務開不起來：找不到服務管理"


@pytest.mark.parametrize("content", ["{", "{}", {"value": float("nan")}, {}, {"value": "x"}, None],
                         ids=["broken", "unknown format", "not a number", "no score", "not a score", "gone"])
def test_a_run_whose_result_cannot_be_read_has_no_score(tmp_path: Path, content: str | Record | None) -> None:
    """結果檔壞了、沒有分數或不見了就是沒有分數，不拿進度裡那個分數頂替；另一份不受影響。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        first, second = _direct_open(page.jobs)
        for job_id, score in ((first, 1.5), (second, 2.0)):
            folder = _direct_searched(page.jobs, page.launcher, job_id, score)
            (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"state": "finished", "last_value": 6.0}), encoding="utf-8")
            result = folder / folder_files.RESULT_FILE
            if job_id == first and content is None:
                result.unlink()
            elif job_id == first:
                result.write_text(content if isinstance(content, str) else json.dumps({"format_version": DIRECT_RESULT_VERSION, **cast(Record, content)}), encoding="utf-8")
        shown = {job_id: cast(Record, item["run"])["score"] for job_id, item in page.items().items()}
        assert shown == {first: {"value": None, "final": False, "unreadable": True}, second: {"value": 2.0, "final": True, "unreadable": False}}


# ---- 這一跑用哪把尺 ----

def _books(folder: Path, main: str | None, templates: str | None, **shared: object) -> None:
    """兩本帳的標頭：跟 ``folder`` 的專案檔同一場；``shared`` 換掉兩本都有的那幾格。"""
    project = json.loads((folder / folder_files.PROJECT_FILE).read_bytes())
    for name, version, recipe in ((folder_files.LEDGER_FILE, main, "settings_fingerprint"),
                                  (folder_files.TEMPLATES_FILE, templates, "template_settings_fingerprint")):
        header = {"ledger_version": version, "program_fingerprint": project["program_fingerprint"], "settings_fingerprint": project[recipe],
                  "objective_fingerprint": "5" * 64, "score_constants": {"category_weights": [1.0, 2.0]}} | shared
        if version is not None:
            (folder / name).write_text(json.dumps(header) + "\n", encoding="utf-8")


def _change(path: Path, **changes: object) -> None:
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes) + "\n", encoding="utf-8")


def _scored_now(jobs: GradientJobs, job_id: str) -> Path:
    """這一份搜尋的專案檔記著現在開跑會記的評分身分。"""
    purpose = Scheme.model_validate_json((jobs.root / job_id / "scheme.json").read_bytes()).purpose
    present = gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint
    return _direct_folder(jobs.data_dir, job_id, purpose=purpose, objective_settings_fingerprint=present)


V8, V7, V6 = (f"aosr.material_gradient_ledger.v{version}" for version in (8, 7, 6))
T5, T4, T3 = (f"aosr.material_gradient_templates.v{version}" for version in (5, 4, 3))
NOW, BEFORE, UNKNOWN = "算 30～250 Hz，整段在 300 Hz 以下", "算 30～300 Hz，整段在 300 Hz 以下", "有一段在 300 Hz 以下"


@pytest.mark.parametrize(("main", "templates", "band", "table"), [
    (None, None, NOW, None), (V8, None, NOW, None), (V8, T5, NOW, "current"), (V7, T4, NOW, "current"), (V6, T3, BEFORE, "old"),
    (V8, T4, NOW, None), (V6, T5, BEFORE, None), ("aosr.material_gradient_ledger.v5", T5, UNKNOWN, None), ("別的", T3, UNKNOWN, None)])
def test_a_run_names_the_band_of_the_ruler_it_searched_with(
        tmp_path: Path, main: str | None, templates: str | None, band: str, table: str | None) -> None:
    """低頻算到哪裡照它自己那本帳寫；認不出是哪把尺就不寫頻段。換樣板那張表照它自己那本、要跟主帳成對。剛開跑、還沒有帳本的就是現在這把。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=BONDED_VPR)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _books(_scored_now(jobs, job_id), main, templates)
    detail = _direct_follow(jobs).detail(job_id)
    line = cast(Record, detail["reference_only"])
    assert str(line["sentence"]).startswith("前牆有 VPR") and band in str(line["why"]) and detail["template_ruler"] == table


@pytest.mark.parametrize("case", [
    "whole", "newer program", "no template book", "scored another way", "scoring not recorded", "unknown purpose", "broken purpose",
    "not an object", "no project", "both books of another search", "main of another search", "template of another search",
    "template objective", "template constants", "template recipe", "main recipe", "no program recorded"])
def test_only_a_whole_search_scored_as_now_is_called_the_present_ruler(tmp_path: Path, case: str) -> None:
    """帳本版本是現在的還不夠：專案檔記的評分身分要跟現在相同、兩本帳要跟它同一場，少一樣都不准說算法跟結果頁的總分一樣。
    控制組：整場都是別版程式算的（三份一致）、換樣板帳還沒開的照認。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    folder = _scored_now(jobs, _direct_press(jobs))
    _books(folder, V8, T5)
    assert search_rulers(folder) == ("current", "current")
    project, main, template = (folder / name for name in (folder_files.PROJECT_FILE, folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE))
    expected: tuple[str | None, str | None] = (None, "old")
    if case in ("whole", "newer program"):
        expected = ("current", "current")
        if case == "newer program":
            for path in (project, main, template):
                _change(path, program_fingerprint=OTHER_PROGRAM)
    elif case == "no template book":
        template.unlink()
        expected = ("current", None)
    elif case == "scored another way":  # 左右差還沒平滑時這個用途的評分身分（#2161 之前），帳本版本沒換
        _change(project, objective_settings_fingerprint="e00c351a0948340853fa43b3040fc0dbe722514508e9007869f6c93398368774")
    elif case in ("unknown purpose", "broken purpose"):
        _change(project, purpose="沒有這個用途" if case == "unknown purpose" else ["x"])
    elif case == "scoring not recorded":
        _change(project, objective_settings_fingerprint=None)
    elif case == "not an object":
        project.write_text("[1]", encoding="utf-8")
    elif case == "no project":
        project.unlink()
    elif case.endswith("of another search"):
        for path in (main, template) if case.startswith("both") else (main,) if case.startswith("main") else (template,):
            _change(path, program_fingerprint=OTHER_PROGRAM)
    elif case == "no program recorded":
        for path in (project, main, template):
            _change(path, program_fingerprint=None)
    elif case == "main recipe":
        _change(main, settings_fingerprint="0" * 64)
    else:
        what = {"template objective": "objective_fingerprint", "template recipe": "settings_fingerprint", "template constants": "score_constants"}[case]
        _change(template, **{what: {"category_weights": [1.0] * 6} if what == "score_constants" else "0" * 64})
    assert search_rulers(folder) == expected


# ---- 「有 VPR，只能參考」那一句 ----

@pytest.mark.parametrize(("started", "saved_later", "said"), [
    (BONDED_VPR, PLAIN, True), (PLAIN, BONDED_VPR, False)], ids=["had it", "got it later"])
def test_the_vpr_line_follows_the_scheme_the_run_started_with(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: Record, saved_later: Record, said: bool) -> None:
    """開跑時的方案有 VPR 才講，存檔後來改掉、加上都不影響；沒有 VPR 的一跑連品質登記簿都不讀。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    saved = data_dir / "schemes" / f"{NAME}.json"
    _direct_zone(saved, "x0", "r0_c1", material=started)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_zone(saved, "x0", "r0_c1", material=saved_later)
    if not said:
        monkeypatch.setattr(reference_only, "load_quality_targets", None)
    detail = _direct_follow(jobs).detail(job_id)
    assert set(detail) == DETAIL_KEYS | ({"reference_only"} if said else set()) and detail["notes"] == []
    if said:
        line = cast(Record, detail["reference_only"])
        assert line["sentence"] == "前牆有 VPR：這一跑的分數只能參考" and line["why_label"] == "為什麼" and NOW in str(line["why"])


@pytest.mark.parametrize("before", [True, False], ids=["started with it", "adopted with it"])
def test_after_adopting_the_line_follows_the_adopted_scheme(tmp_path: Path, before: bool) -> None:
    """放進 04 之後照存成的那一份：開跑時有、存成的沒有就不講；反過來就講，講的是它那一面牆。那份方案檔不見了就只少這一句，明細照回。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    if before:
        _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=BONDED_VPR)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    folder = _direct_recalculated(jobs, launcher, job_id)
    if before:
        _direct_answer_zone(folder, "x0", "r0_c1", material=PLAIN)
    else:
        _direct_answer_zone(folder, "yL", "r1_c1", material=BONDED_VPR)
    follow = _direct_follow(jobs)

    def line() -> str | None:
        found = cast(Record | None, follow.detail(job_id).get("reference_only"))
        return None if found is None else str(found["sentence"]).partition("有 VPR")[0]

    assert line() == ("前牆" if before else None)
    adopted = cast(Record, follow.adopt(job_id)["adopted"])
    assert line() == (None if before else "右牆")
    (data_dir / "schemes" / f"{adopted['scheme_id']}.json").unlink()
    detail = follow.detail(job_id)
    assert set(detail) == DETAIL_KEYS and cast(Record, detail["adopted"])["run_id"] == adopted["run_id"]


@pytest.mark.parametrize("snapshot", [None, "{"], ids=["gone", "broken"])
def test_a_run_whose_scheme_snapshot_cannot_be_read_still_answers(tmp_path: Path, snapshot: str | None) -> None:
    """開跑時的方案快照不見了或讀不懂：明細照回，只是不猜有沒有 VPR。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=BONDED_VPR)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    path, follow = jobs.root / job_id / "scheme.json", _direct_follow(jobs)
    assert "reference_only" in follow.detail(job_id)
    if snapshot is None:
        path.unlink()
    else:
        path.write_text(snapshot, encoding="utf-8")
    detail = follow.detail(job_id)
    assert set(detail) == DETAIL_KEYS and detail["job_id"] == job_id


def _unregister(path: Path) -> None:
    document = json.loads(path.read_bytes())
    document["purpose"] = "unregistered_room_kind"
    path.write_text(json.dumps(document), encoding="utf-8")


def test_an_unregistered_purpose_never_gets_a_score_and_says_why(tmp_path: Path) -> None:
    """有 VPR、用途卻沒登記：真的命令列在算任何東西之前就停（沒有搜尋資料夾、沒有分數），明細用白話講判斷不了與登記過哪些用途，不整頁壞掉。

    舊流程在預覽就拒收；直解的預覽照收、由命令列擋（已回報），這裡只考擋得住、講得清楚。"""
    data_dir = _direct_data(tmp_path)
    saved = data_dir / "schemes" / f"{NAME}.json"
    _direct_zone(saved, "x0", "r0_c1", material=BONDED_VPR)
    _unregister(saved)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        unit, argv, _env, cwd = page.launcher.launched[0]
        command = [word for word in argv if word != "--compute-check"]  # 雲端沒有顯卡；拒收走在用卡之前
        subprocess.run(command, env=forward_cpu_pins(child_process_env()) | {"CUDA_VISIBLE_DEVICES": ""}, cwd=cwd, timeout=300, check=False)
        page.launcher.active.discard(unit)
        view, detail = page.view(job_id), page.detail(job_id)
        assert view["state"] == "failed" and view["folder"] is None and cast(Record, view["score"])["value"] is None
        assert "品質登記簿沒有這個用途" in cast(list[str], detail["failures"])[0]
        line = cast(Record, detail["reference_only"])
        assert set(line) == {"sentence", "why_label", "why"} and str(line["sentence"]) == "前牆有 VPR：判斷不了這一跑的分數能不能信"
        assert "「方案用途」沒有登記" in str(line["why"]) and "登記過的用途只有" in str(line["why"]) and "unregistered_room_kind" not in str(line["why"])


# ---- 一次預覽只讀一份原方案；牆名照各自的方案 ----

def _previewed(data_dir: Path, monkeypatch: pytest.MonkeyPatch, *, swap: bool) -> tuple[Record, int]:
    """109 號房前牆切出 z1、固定，指原方案 before；``swap`` 時原方案第一次被讀完就換成別的內容。回預覽與讀了幾次。"""
    document = room109_document()
    cast(dict[str, dict[str, object]], document["scene"])[NEW]["x0"] = cut_wall(document, "x0", [CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])["zones"]
    design = DesignSettings(scheme_id="room109", original_scheme_id="before", zones={
        "x0": {"z1": ZoneDesign(mode="fixed", max_depth_m=0.1), "auto1": ZoneDesign(mode="search")}})
    current = Scheme.model_validate(document)
    _direct_room(data_dir, Scheme.model_validate(room109_document("before")))
    _direct_room(data_dir, current, design)
    _direct_zone(data_dir / "schemes" / "room109.json", "x0", "z1", material={
        "kind": "assembly", "backing": "rigid", "layers": [
            {"kind": "fabric", "surface_mass_kg_m2": 0.19, "flow_resistance_pa_s_m": 180.0}, {"kind": "air", "thickness_m": 0.063}]})
    replacement = json.loads((data_dir / "schemes" / "room109.json").read_bytes()) | {"scheme_id": "before"}
    real, reads = zone_construction.read_original, list[str]()

    def counted(where: Path, name: str, lock: AbstractContextManager[object], resolve: Callable[..., object]) -> object:
        reads.append(name)
        answer = real(where, name, lock, resolve)  # type: ignore[type-var]  # expires=2027-06-26 reason=替產品函式數次數的外殼，讀回來的東西原樣交還
        if swap:
            (data_dir / "schemes" / "before.json").write_text(json.dumps(replacement), encoding="utf-8")
        return answer

    monkeypatch.setattr(gradient_jobs, "read_original", counted)
    shown = gradient_direct.preview(_direct_jobs(data_dir, FakeLauncher()), "room109", gradient_direct.PlanParameters())
    return shown, len(reads)


def test_one_preview_answers_from_one_copy_of_the_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """讀到一半別的分頁換掉原方案，同一份預覽也不准前後矛盾：只讀一次，內容跟原方案一直沒換的那一次相同。"""
    steady, once = _previewed(tmp_path / "steady", monkeypatch, swap=False)
    swapped, again = _previewed(tmp_path / "swapped", monkeypatch, swap=True)
    assert (once, again) == (1, 1) and steady == swapped


def test_the_preview_and_each_run_use_the_wall_names_of_their_own_scheme(tmp_path: Path) -> None:
    """兩間朝向相反的房各開一份：預覽、清單、完整檢視都照各自那份方案的牆名；開跑後改存檔不影響已經開的。"""
    data_dir, zoned = _direct_data(tmp_path), _scheme()
    turned = _turned(zoned.model_dump(mode="json") | {"scheme_id": "turned"}, 2)
    _direct_room(data_dir, turned, _design(SEARCH).model_copy(update={"scheme_id": "turned"}))
    with _direct_serve(data_dir, cards=2) as page:
        jobs = {}
        for card, (name, front) in enumerate(((NAME, "x0"), ("turned", "xL"))):
            shown = page.shown(name, card=card)
            assert cast(Record, shown["wall_names"])[front] == "前牆"
            jobs[front] = str(page.start(shown).json()["job_id"])
        (data_dir / "schemes" / f"{NAME}.json").write_text(turned.model_copy(update={"scheme_id": NAME}).model_dump_json(), encoding="utf-8")
        for front, job_id in jobs.items():
            back = "xL" if front == "x0" else "x0"
            for names in (cast(Record, page.items()[job_id]["run"])["wall_names"], page.view(job_id)["wall_names"]):
                assert (cast(Record, names)[front], cast(Record, names)[back]) == ("前牆", "後牆")
