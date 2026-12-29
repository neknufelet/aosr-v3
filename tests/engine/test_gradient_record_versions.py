"""#2208 K3：六種紀錄的版本表、判權，舊檔的唯讀解析，與直解要寫的新版格式。

規則正本：先認版本、再照那一版的格式讀；舊的只給 ``legacy_documents`` 讀，絕不丟給新的請求或專案格式。資料全部自己編。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.gradient import endpoint_run, folder_files, job_actions, legacy_documents, result_documents, search_documents
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gui.gradient_plan import DirectPlan, DirectRequest
from aosr.gui.gradient_records import GradientJob
from tests.engine._old_job_case import (
    GRADIENT_ID, Record, book, compact, direct_job, nothing_written, old_endpoint, old_header, old_job, old_plan, old_row, write_job,
    write_search,
)
from tests.engine.test_gui_gradient_jobs import _data
from tests.engine._gradient_gui_cases import NAME

JOB = "1" * 32
# 規格表（路 D 正本 §6.2 K3 與派工單）：檔名 → （版本格、字首、舊的、直解的）。這裡照規格手抄，不從產品那張表取。
SPEC: dict[folder_files.DocumentKind, tuple[str, str, tuple[int, ...], tuple[int, ...]]] = {
    "project": ("format_version", "aosr.material_gradient_project", (1,), (2,)),
    "ledger": ("ledger_version", "aosr.material_gradient_ledger", (4, 5, 6, 7), (8,)),
    "templates": ("ledger_version", "aosr.material_gradient_templates", (1, 2, 3, 4), (5,)),
    "result": ("format_version", "aosr.material_gradient_result", (3, 4, 5, 6, 7, 8, 9), (10, 11)),
    "endpoint": ("format_version", "aosr.material_gradient_endpoint", (2, 3, 4, 5, 6), (7,)),
    "job": ("schema_version", "aosr.gui.gradient_job", (1,), (2,)),
}


def _content(kind: folder_files.DocumentKind, number: int) -> bytes:
    key, prefix, _, direct = SPEC[kind]
    solver = {"solver": "direct"} if kind == "project" and number in direct else {}
    return (compact({key: f"{prefix}.v{number}", **solver}) + "\n").encode("utf-8")


@pytest.mark.parametrize("kind", SPEC)
def test_every_version_is_recognised_before_anything_else(kind: folder_files.DocumentKind) -> None:
    """六份各自的舊版、直解版、表外的版本；只看版本格，內容殘缺也認得出是哪一流程。"""
    _, prefix, legacy, direct = SPEC[kind]
    for number in range(1, 14):
        wanted = "legacy" if number in legacy else "direct" if number in direct else "unknown"
        assert folder_files.document_standing(kind, _content(kind, number)) == wanted, (kind, number)
        assert folder_files.version_standing(kind, f"{prefix}.v{number}") == wanted
    for broken in (b"", b"[]", b"not json", b'{"other": 1}', b"\xff\xfe"):
        expected = "legacy" if kind == "project" and broken == b'{"other": 1}' else "unknown"
        assert folder_files.document_standing(kind, broken) == expected, broken


def test_a_project_without_a_solver_is_the_old_one_and_a_wrong_pair_is_mixed() -> None:
    """``project.json``：沒有 ``solver`` 的按舊版；舊版卻寫了 ``solver``、新版卻沒寫直解，都是混版。"""
    def standing(**fields: object) -> str:
        return folder_files.document_standing("project", compact(fields).encode("utf-8"))
    v1, v2 = "aosr.material_gradient_project.v1", "aosr.material_gradient_project.v2"
    assert standing(gradient_id="x") == standing(format_version=v1) == "legacy"
    assert standing(format_version=v2, solver="direct") == "direct"
    assert standing(format_version=v1, solver="direct") == standing(format_version=v2) == standing(format_version=v2, solver="rom") == "mixed"
    assert standing(solver="direct") == "unknown"


def test_a_folder_is_judged_by_every_record_in_it(tmp_path: Path) -> None:
    """整個資料夾一起看：混版不准動；舊的那一堆裡有壞檔仍是舊的；直解的少了專案檔就認不出。"""
    def folder(name: str, **files: bytes) -> Path:
        made = tmp_path / name
        made.mkdir()
        for kind, content in files.items():
            (made / folder_files.DOCUMENTS[cast(folder_files.DocumentKind, kind)].file).write_bytes(content)
        return made
    old, new = _content("project", 1), _content("project", 2)
    cases = {
        "empty": (folder("empty"), "missing"), "old": (folder("old", project=old, ledger=_content("ledger", 7)), "legacy"),
        "new": (folder("new", project=new, ledger=_content("ledger", 8), result=_content("result", 11)), "direct"),
        "mixed": (folder("mixed", project=new, ledger=_content("ledger", 7)), "mixed"),
        "old-broken": (folder("old-broken", project=old, result=b"{"), "legacy"),
        "new-broken": (folder("new-broken", project=new, result=b"{"), "unknown"),
        "no-project": (folder("no-project", ledger=_content("ledger", 8)), "unknown"),
        "old-no-project": (folder("old-no-project", result=_content("result", 3)), "legacy"),
        "book-just-opened": (folder("book-just-opened", project=new, ledger=b""), "direct"),
    }
    for name, (path, wanted) in cases.items():
        assert folder_files.folder_standing(path) == wanted, name
        if wanted == "direct":
            folder_files.require_direct(path)
        else:
            with pytest.raises(folder_files.ReadOnlyFolder):
                folder_files.require_direct(path)


# ---- 舊檔的唯讀解析 ----

@pytest.mark.parametrize("rule", (None, (0.05, 12)))
def test_old_books_read_with_and_without_the_early_stop_pair(tmp_path: Path, rule: tuple[float, int] | None) -> None:
    """#2176：同一版的帳本有的記那兩格、有的沒有，兩種都要讀得到，停止理由照自己記的規則核。"""
    pair = {} if rule is None else {"retune_improvement_stop": rule[0], "retune_max_steps": rule[1]}
    rows = [old_row(0, 15.0), old_row(1, 14.0, phase="retune"),
            old_row(2, 13.98, phase="retune", stop_reason=None if rule is None else "單步改善早停")]
    (tmp_path / "ledger.jsonl").write_bytes(book(old_header("aosr.material_gradient_ledger.v7", **pair), *rows, tail='{"step": 3'))
    header, read = legacy_documents.read_legacy_ledger(tmp_path, "ledger")
    assert header.rule == (rule or (None, None)) and [row.step for row in read] == [0, 1, 2]


@pytest.mark.parametrize(("pair", "stop", "message"), (
    ({"retune_improvement_stop": 0.05}, None, "只記了 retune_improvement_stop"),
    ({"retune_max_steps": 12}, None, "只記了 retune_max_steps"),
    ({"retune_improvement_stop": None, "retune_max_steps": None}, None, "明寫 null"),
    ({}, "單步改善早停", "沒有這條規則"),
    ({"retune_improvement_stop": 0.05, "retune_max_steps": 12}, None, "停止理由應是「單步改善早停」"),
    ({"retune_improvement_stop": 0.05, "retune_max_steps": 1}, "單步改善早停", "停止理由應是「步數到上限」"),
    ({"retune_improvement_stop": 0.001, "retune_max_steps": 12}, "單步改善早停", "停止理由應是「None」")))
def test_old_books_that_contradict_their_own_rule_are_refused(tmp_path: Path, pair: Record, stop: str | None, message: str) -> None:
    """缺一、明寫 null、停止理由跟規則兜不起來，都不當成可讀的舊帳。"""
    rows = [old_row(0, 14.0, phase="retune"), old_row(1, 13.98, phase="retune", stop_reason=stop)]
    (tmp_path / "ledger.jsonl").write_bytes(book(old_header("aosr.material_gradient_ledger.v7", **pair), *rows))
    with pytest.raises(ValueError, match=message):
        legacy_documents.read_legacy_ledger(tmp_path, "ledger")


def test_two_books_must_tell_the_same_story(tmp_path: Path) -> None:
    """兩本帳記的早停規則不同、或根本不是同一次，都講得出差在哪。"""
    def header(**changes: object) -> legacy_documents.LegacyLedgerHeader:
        return legacy_documents.LegacyLedgerHeader.model_validate(old_header("aosr.material_gradient_ledger.v7", **changes))
    assert legacy_documents.ledger_conflict(header(), header()) is None
    ruled = header(retune_improvement_stop=0.05, retune_max_steps=12)
    assert "停止規則不同" in str(legacy_documents.ledger_conflict(ruled, header()))
    assert "input_hash" in str(legacy_documents.ledger_conflict(header(), header(input_hash="other")))


def test_new_versions_never_reach_the_old_readers(tmp_path: Path) -> None:
    """直解的檔交給舊格式的讀者，要在解析之前就拒絕；反過來也一樣。"""
    readers = {"project": legacy_documents.read_legacy_project, "result": legacy_documents.read_legacy_result,
               "endpoint": legacy_documents.read_legacy_endpoint, "job": legacy_documents.read_legacy_job}
    numbers: dict[folder_files.DocumentKind, int] = {"project": 2, "result": 10, "endpoint": 7, "job": 2}
    for kind, number in numbers.items():
        (tmp_path / folder_files.DOCUMENTS[kind].file).write_bytes(_content(kind, number))
        with pytest.raises(folder_files.ReadOnlyFolder, match="不是舊流程的紀錄"):
            readers[kind](tmp_path)
    for name in ("project.json", "result.json", "endpoint.json", "job.json"):
        (tmp_path / name).unlink()
    (tmp_path / "project.json").write_bytes(_content("project", 1))
    with pytest.raises(folder_files.ReadOnlyFolder, match=folder_files.LEGACY_TEXT):
        search_documents.read_direct_project(tmp_path)
    with pytest.raises(folder_files.ReadOnlyFolder, match=folder_files.LEGACY_TEXT):
        endpoint_run.read_direct_endpoint(tmp_path)


def test_an_old_request_is_parsed_only_by_the_old_strict_list() -> None:
    """舊請求的每批頻點只有舊格式認得；新請求看到這一格就拒收，不默默丟掉。"""
    given = old_plan()
    read = legacy_documents.LegacyPlan.model_validate_json(compact(given))
    assert read.request.frequency_batch is None and read.request.mount == "on_wall"
    with pytest.raises(ValidationError):
        legacy_documents.LegacyPlan.model_validate_json(compact(given | {"new_field": 1}))
    with pytest.raises(ValidationError, match="frequency_batch"):
        DirectRequest.model_validate_json(compact(given["request"]))


def test_history_tells_the_cases_apart(tmp_path: Path) -> None:
    """工作建了專案未生、缺伴、替身不在但結果可讀、混版、未知版本，分得開；讀的過程一個檔都不寫。"""
    data_dir = _data(tmp_path)
    early = write_job(data_dir, "2" * 32, NAME, codes=(None,))
    lonely = write_job(data_dir, "3" * 32, NAME, job={"batch": "a" * 32})
    write_search(lonely)
    done = write_job(data_dir, "4" * 32, NAME, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(done, exported=(done / "scheme.json").read_bytes())
    mixed = write_job(data_dir, "5" * 32, NAME)
    (write_search(mixed) / "result.json").write_bytes(_content("result", 10))
    unknown = data_dir / "gradient" / ("6" * 32)
    unknown.mkdir()
    (unknown / "job.json").write_text(compact({"schema_version": "aosr.gui.gradient_job.v9"}), encoding="utf-8")
    with nothing_written(data_dir):
        found = {path: legacy_documents.read_history(path) for path in (early, lonely, done, mixed, unknown)}
    assert found[early].standing == "legacy" and found[early].not_started and not found[early].readable_result
    assert found[lonely].partner_missing and found[lonely].surrogate_missing and found[lonely].readable_result
    assert found[lonely].problems == () and found[lonely].recomputable
    assert found[done].endpoint is not None and not found[done].partner_missing and found[done].recomputable
    assert found[mixed].standing == "mixed" and found[mixed].project is None and not found[mixed].recomputable
    assert found[unknown].standing == "unknown" and found[unknown].problems == (folder_files.UNKNOWN_TEXT,)


def test_a_result_that_no_longer_matches_its_books_is_not_shown_as_readable(tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    directory = write_job(data_dir, JOB, NAME)
    folder = write_search(directory)
    with (folder / "ledger.jsonl").open("ab") as stream:
        stream.write(b"{}")
    history = legacy_documents.read_history(directory)
    assert history.standing == "legacy" and not history.readable_result and not history.recomputable
    assert any("帳本對不上" in problem for problem in history.problems)


# ---- 動作表 ----

def test_actions_follow_standing_state_and_proof(tmp_path: Path) -> None:
    """舊的只准另算、混的與認不出的全不准；直解的照狀態給，清殘件另外要持有證明。"""
    data_dir = _data(tmp_path)
    old = write_job(data_dir, JOB, NAME)
    write_search(old)
    assert job_actions.available_actions(old, "searched", owned=True) == ("recompute",)
    short = write_job(data_dir, "2" * 32, NAME, codes=(None,))
    assert job_actions.available_actions(short, "failed", owned=True) == ()
    new = tmp_path / "direct"
    new.mkdir()
    (new / "job.json").write_bytes(_content("job", 2))
    wanted = {"searching": ("stop",), "stopped": ("resume",), "searched": ("endpoint",), "done": ("adopt",), "not_started": (), "unknown": ()}
    assert {state: job_actions.available_actions(new, state) for state in wanted} == wanted
    assert job_actions.available_actions(new, "not_started", owned=True) == ("clean",)
    for action in ("stop", "resume", "endpoint", "adopt", "clean"):
        with nothing_written(data_dir), pytest.raises(folder_files.ReadOnlyFolder, match=folder_files.LEGACY_TEXT):
            job_actions.authorize(old, action, "searched", owned=True)


def test_acting_checks_the_state_again_after_taking_the_lock(tmp_path: Path) -> None:
    """兩個行程同時接續：排到鎖的時候狀態已經變成在算，就不准再接一次；鎖住時第三個搶不到。"""
    new = tmp_path / "direct"
    new.mkdir()
    (new / "job.json").write_bytes(_content("job", 2))
    states = iter(("stopped", "searching"))
    with nothing_written(new), pytest.raises(job_actions.NotNow, match="接著跑"):
        with job_actions.acting(new, "resume", lambda: next(states)):
            raise AssertionError("狀態變了還是放行")
    with job_actions.acting(new, "resume", lambda: "stopped"):
        with pytest.raises(BlockingIOError), job_actions.acting(new, "resume", lambda: "stopped"):
            raise AssertionError("兩個行程同時拿到同一份工作")


# ---- 直解要寫的新版 ----

def _direct_project(**changes: object) -> Record:
    point = ["0x0.0p+0"] * 3
    whole: Record = {
        "format_version": "aosr.material_gradient_project.v2", "solver": "direct", "gradient_id": "0" * 32, "input_version": "v-a",
        "direct_model_digest": "1" * 64, "slab_cuts": {"floor": [0.05, 0.1]}, "refinement_target": 1e-6, "residual_limit": 1e-3,
        "start_check": {"frequencies": 3, "max_residual": 1e-7, "max_refinement_steps": 2, "seconds": 1.5}, "scheme_path": "first-scheme.json",
        "scheme_sha256": "2" * 64, "presets": ["glass_wool_48k_50mm_gap50", None], "purpose": "x", "settings_path": "settings.toml",
        "settings_fingerprint": "3" * 64, "template_settings_fingerprint": "4" * 64, "objective_settings_fingerprint": "5" * 64,
        "program_fingerprint": "calc-v1:x", "capabilities_path": "capabilities.toml", "physics_identity": "physics-x", "mesh_hash": "mesh-x",
        "source_points": {"L": point}, "receiver_points": {"main": point}, "engine_commit": None, "started_at": "x"} | changes
    cuts = cast(dict[str, list[float]], whole["slab_cuts"])
    values = whole | {"slab_cuts": {name: tuple(at) for name, at in cuts.items()}}
    draft = search_documents.DirectProject.model_construct(None, **values)
    return whole | {"gradient_id": search_documents.direct_gradient_id(draft)}


def test_the_new_project_has_no_surrogate_and_names_its_model(tmp_path: Path) -> None:
    """v2 寫得出、讀得回；舊替身的格子一格都收不進來；換模型、輸入版本、切面、殘差上限就是另一個資料夾名。"""
    fields = search_documents.DirectProject.model_fields
    gone = {"surrogate_path", "surrogate_manifest_sha256", "receipt_path", "receipt_sha256", "surrogate_physics_identity",
            "operators_digest", "surrogate_spot_check", "fixed_candidate_checks"}
    added = {"solver", "direct_model_digest", "slab_cuts", "refinement_target", "residual_limit", "start_check"}
    kept = {"mesh_hash", "scheme_path", "scheme_sha256", "source_points", "receiver_points", "materials_path", "materials_sha256", "purpose",
            "settings_fingerprint", "program_fingerprint", "physics_identity"}
    assert not gone & set(fields) and added | kept <= set(fields)
    whole = _direct_project()
    (tmp_path / "project.json").write_text(compact(whole), encoding="utf-8")
    read = search_documents.read_direct_project(tmp_path)
    assert read.slab_cuts == {"floor": (0.05, 0.1)}
    for extra in sorted(gone):
        with pytest.raises(ValidationError, match=extra):
            search_documents.DirectProject.model_validate_json(compact(whole | {extra: "x"}))
    with pytest.raises(ValidationError, match="殘差超過上限"):
        search_documents.DirectProject.model_validate_json(compact(whole | {"residual_limit": 1e-9}))
    with pytest.raises(ValidationError, match="由小到大"):
        search_documents.DirectProject.model_validate_json(compact(whole | {"slab_cuts": {"floor": [0.1, 0.05]}}))
    others = [_direct_project(**change)["gradient_id"] for change in (
        {"direct_model_digest": "9" * 64}, {"input_version": "v-b"}, {"slab_cuts": {"floor": [0.05]}}, {"residual_limit": 2e-3},
        {"refinement_target": 1e-5})]
    assert len({read.gradient_id, *others}) == 6
    assert _direct_project(started_at="y", engine_commit="z", scheme_path="second-scheme.json")["gradient_id"] == read.gradient_id
    for change in ({"direct_model_digest": "9" * 64}, {"mesh_hash": "other"}):
        with pytest.raises(ValidationError, match="資料夾名"):
            search_documents.DirectProject.model_validate_json(compact(whole | change))


def test_the_new_input_hash_binds_solver_model_and_input_version() -> None:
    """帳本的輸入摘要：換求解方式、模型或輸入版本，任何一樣都是另一次搜尋。"""
    base = {"solver": "direct", "model_digest": "1" * 64, "input_version": "v-a"}
    first = ledger.direct_input_hash(**base)
    others = {ledger.direct_input_hash(**(base | change)) for change in
              ({"solver": "other"}, {"model_digest": "2" * 64}, {"input_version": "v-b"})}
    assert first == ledger.direct_input_hash(**base) and first not in others and len(others) == 3


def test_new_rows_must_record_residual_and_refinement() -> None:
    """直解的每一列都要記最大殘差與修正步數，殘差超過門檻不收；舊帳的列不准帶這兩格。"""
    row = ledger.SolvedRow
    ledger.check_solved_rows(1e-3, [row(max_residual=1e-6, refinement_steps=1)], "x")
    ledger.check_solved_rows(None, [row()], "x")
    for limit, given in ((1e-3, row()), (1e-3, row(max_residual=2e-3, refinement_steps=1)), (None, row(max_residual=1e-6, refinement_steps=1))):
        with pytest.raises(ValueError):
            ledger.check_solved_rows(limit, [given], "x")
    assert ledger.DIRECT_LEDGER_VERSION.endswith(".v8") and templates.DIRECT_TEMPLATE_LEDGER_VERSION.endswith(".v5")


def _solved_result(version: str, mount: str | None, **changes: object) -> Record:
    surface = {"surface_id": "floor", "preset_id": None, "thickness_m": None, "cavity_m": None, "material_digest": None}
    parts = {name: 1.0 for name in (*result_documents._AXES, *result_documents._CATEGORY_COMPONENTS)} | {"objective_total": 6.0}
    return {"format_version": version, "gradient_id": GRADIENT_ID, "surfaces": [surface | ({} if mount is None else {"mount": mount})],
            "variable_names": [], "theta_hex": [], "value": 6.0, "screening_total": 1.0, "components": parts, "round_stop_reason": "x",
            "stop_reason": "x", "evaluations": 1, "rounds": 1, "template_rounds": 1, "template_evaluations": 0, "ledger_sha256": "1" * 64,
            "template_ledger_sha256": "2" * 64, "max_residual": 1e-6, "max_refinement_steps": 1} | changes


def test_new_results_split_by_mount_and_carry_the_residual() -> None:
    """v10 剛背、v11 貼原牆，兩格求解品質都要有；安裝方式配錯版本、少一格、舊版多帶，都不收。"""
    rigid, mounted = search_documents.DIRECT_RESULT_VERSION, search_documents.DIRECT_MOUNTED_RESULT_VERSION
    assert (rigid[-4:], mounted[-4:]) == (".v10", ".v11")
    for version, mount in ((rigid, None), (mounted, "on_wall")):
        read = search_documents.parse_result(compact(_solved_result(version, mount)).encode("utf-8"))
        assert (read.max_residual, read.max_refinement_steps, read.mount) == (1e-6, 1, mount or "rigid")
    without = {name: value for name, value in _solved_result(rigid, None).items() if name != "max_residual"}
    for bad in (_solved_result(rigid, "on_wall"), _solved_result(mounted, None), without,
                _solved_result("aosr.material_gradient_result.v8", None)):
        with pytest.raises(ValidationError):
            search_documents.parse_result(compact(bad).encode("utf-8"))


def test_the_new_endpoint_keeps_two_formal_runs() -> None:
    """v7 只記選定規格與原牆各一份正式 04；兩份指到同一份方案或報告就不收；舊終點不會被它收下。"""
    def formal(name: str) -> Record:
        return {"scheme_file": f"{name}.json", "scheme_sha256": hashlib.sha256(name.encode()).hexdigest(),
                "report_file": f"{name}-report.json", "report_sha256": "0" * 64}
    whole = {"format_version": "aosr.material_gradient_endpoint.v7", "solver": "direct", "gradient_id": GRADIENT_ID,
             "result_ledger_sha256": "1" * 64, "result_template_ledger_sha256": "2" * 64, "result_sha256": "3" * 64,
             "chosen": formal("chosen"), "original": formal("original"), "finished_at": "x", "engine_commit": None}
    record = endpoint_run.DirectEndpointRecord
    assert record.model_validate_json(compact(whole)).chosen.scheme_file == "chosen.json"
    for bad in (whole | {"original": formal("chosen")}, old_endpoint(b"", b"")):
        with pytest.raises(ValidationError):
            record.model_validate_json(compact(bad))


def test_a_new_job_record_is_bound_to_its_request_and_dispatch() -> None:
    """v2 紀錄讀回來還是同一份；事後改方案、改步數、改同一次的代號，或塞舊請求、舊替身，都讀不回來。"""
    whole = direct_job(JOB, NAME)
    read = GradientJob.model_validate_json(compact(whole))
    assert isinstance(read.plan, DirectPlan) and "surrogate" not in json.loads(read.model_dump_json())
    assert GradientJob.model_validate_json(read.model_dump_json()) == read
    plan = whole["plan"]
    assert isinstance(plan, dict)
    for change in ({"scheme_id": "other"}, {"plan": plan | {"max_steps": 6}}, {"batch": "b" * 32}, {"input_version": "v-b"},
                   {"surrogate": "gone.npz"}, {"plan": old_plan()}, {"dispatch": None}):
        with pytest.raises(ValidationError):
            GradientJob.model_validate_json(compact(whole | change))
    old = old_job(JOB, NAME, Path("gone.npz"))
    assert GradientJob.model_validate_json(compact(old)).surrogate == "gone.npz"
    with pytest.raises(ValidationError):
        GradientJob.model_validate_json(compact(old | {"input_version": "v-a"}))
