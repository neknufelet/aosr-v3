"""六丙唯一修補輪：舊資料唯讀、接續提示、考卷逾時與同次寫讀回歸。"""
from __future__ import annotations

import hashlib
import json
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from aosr import runtime
from aosr.config.paths import config_path
from aosr.search import cli, crossover_sensitivity as crossover
from aosr.search.refine import RefineLedger
from aosr.search.refine_run import _Refiner
from aosr.search.run import Compute, SearchStatus, resume_search
from aosr.search.store import SETTINGS_FILE, SearchStore, refine_scheme_id
from tests.engine import _search_stage_one_cases as stage_one
from tests.engine._crossover_cases import evaluate, prepared
from tests.engine._search_run_cases import ENGINE, RUN_DATE, FakeCompute, Killed, make_store, run


@pytest.mark.parametrize("legacy", [
    {"refine": {"budget": 1, "convergence_run": 1}},
    {"feedback": {"offset": .1}},
    {"refine": {"budget": 1, "convergence_run": 1}, "feedback": {"offset": .1}},
])
def test_legacy_stage_one_report_remains_readable_but_resume_is_rejected(
    tmp_path: Path, legacy: dict[str, object], capsys: pytest.CaptureFixture[str],
) -> None:
    store = stage_one.make_store(tmp_path)
    path = store.path / SETTINGS_FILE
    document = json.loads(path.read_bytes())
    document["settings"].update(legacy)
    canonical = json.dumps(document["settings"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    document["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(document), encoding="utf-8")
    from aosr.search.ledger import Ledger, header_for
    header = header_for(store).model_copy(update={"settings_fingerprint": document["fingerprint"]})
    Ledger.create(store.ledger_path, header)
    store.status_path.write_text(SearchStatus(state="running").model_dump_json(), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in store.path.iterdir() if p.is_file()}
    code = cli.main(["report", "--search", str(store.path)])
    out, err = capsys.readouterr()
    assert code == 0, err
    assert out and not err
    assert {p.name: p.read_bytes() for p in store.path.iterdir() if p.is_file()} == before
    opened = SearchStore.open(store.path)
    with pytest.raises(ValueError, match="從頭重跑"):
        SearchStore.create(tmp_path / "new", project=opened.project, settings=opened.settings,
                           identity=opened.identity, versions=opened.versions)
    assert not (tmp_path / "new").exists()
    from aosr.search.stage_one_run import resume_stage_one_search
    with pytest.raises(ValueError, match="從頭重跑"):
        resume_stage_one_search(opened, compute=lambda *args: pytest.fail("不准計算"),
            probe=lambda: opened.identity, registry_path=config_path("quality_targets.toml"),
            run_date=RUN_DATE, engine_version=ENGINE)
    def forbidden(*args: object) -> Compute:
        pytest.fail("舊設定不准啟動計算")
    code = cli.main(["resume", str(opened.path), "--engine-commit", "test"], compute_factory=forbidden)
    _, err = capsys.readouterr()
    assert code != 0 and "第一階段" in err and "從頭重跑" in err
    assert all(name in err for name in legacy)


@pytest.mark.parametrize("change", ["probe", "cached_result"])
def test_old_search_identity_refusal_explains_restart(tmp_path: Path, change: str) -> None:
    store, registry = make_store(tmp_path)
    with pytest.raises(Killed):
        run(store, registry, FakeCompute(store, fail_after=1, kill=True, persist_baseline=True))
    if change == "cached_result":
        raw = json.loads(store.baseline_path.read_bytes())
        raw["program_fingerprint"] = "calc-v1:" + "b" * 64
        store.baseline_path.write_text(json.dumps(raw), encoding="utf-8")
    identity = replace(store.identity, program_fingerprint="calc-v1:" + "b" * 64) if change == "probe" else store.identity
    status = resume_search(store, compute=FakeCompute(store), probe=lambda: identity,
        registry_path=registry, run_date=RUN_DATE, engine_version=ENGINE)
    assert status.state == "interrupted"
    assert "從頭重跑" in status.message, status.message
    assert "舊資料仍可查閱" in status.message


@pytest.mark.parametrize("visible", ["1", ""])
def test_cuda_case_has_live_deadline_and_reaps_a_stuck_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: str, request: pytest.FixtureRequest,
) -> None:
    from aosr.search import worker as processes
    from tests.engine import test_search_worker_fem as cases
    from tests.engine.test_search_worker import setup_worker
    worker, jobs = setup_worker(tmp_path, {}, (0,))
    children: list[subprocess.Popen[bytes]] = []
    spawn = worker._spawn
    def stuck(command: Sequence[str], stderr: Path) -> subprocess.Popen[bytes]:
        child = spawn((sys.executable, "-c", "import signal; signal.pause()"), stderr)
        children.append(child)
        return child
    def force_deadline(*args: object) -> None:
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0, "CUDA 考題沒有整題截止時間"
        signal.raise_signal(signal.SIGALRM)
    monkeypatch.setattr(cases, "setup_worker", lambda *args: (worker, jobs))
    monkeypatch.setattr(worker, "_spawn", stuck)
    monkeypatch.setattr(processes, "_watch", force_deadline)
    with pytest.raises(TimeoutError):
        cases.test_r6c_child_preserves_cuda_visibility(tmp_path, monkeypatch, visible, request)
    assert children and all(child.poll() is not None for child in children)


def test_current_stage_one_saved_result_survives_source_scheme_name(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.reporting.scheme import Scheme
    from aosr.search.stage_one_refine_record import read_stage_one_refined_result
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch, budget=3, top_n=1)
    summary = json.loads((store.path / "stage_one_refine.json").read_bytes())
    number = int(summary["results"][0]["trial_number"])
    source = store.scheme_path_for(store.candidate_path(number))
    scheme = Scheme.model_validate_json(source.read_bytes())
    source.write_text(scheme.model_copy(update={"scheme_id": "original-room"}).model_dump_json(), encoding="utf-8")
    result = read_stage_one_refined_result(store, number)
    assert result.scheme.scheme_id == refine_scheme_id(store.search_id, number)
    assert result.origin.trial_number == number and result.origin.search_id == store.search_id


def test_current_refinement_cache_survives_verified_source_name(tmp_path: Path) -> None:
    from tests.engine._stability_attach_cases import ready, refiner
    store, registry, status = ready(tmp_path)
    judge: _Refiner = refiner(store, registry, status)
    cached = judge.read_saved(7)
    assert cached is not None and cached.candidate_id == refine_scheme_id(store.search_id, 7)


def test_gpu_search_keeps_registered_parent_core_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.reporting.fem_devices import fem_cores
    monkeypatch.setattr(runtime, "fem_compute", lambda: runtime.FemCompute("gpu", 3))
    compute = cli._fem("room_search_fem")
    assert compute is not None
    assert compute.cpu_cores == fem_cores("room_search_fem")


def test_all_missing_crossover_anchors_preserve_each_trial_reason(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    store, registry, status = prepared(tmp_path)
    header, rows = RefineLedger.read(store.refine_ledger_path)
    store.refine_ledger_path.unlink()
    book = RefineLedger.create(store.refine_ledger_path, header)
    for row in rows:
        if row.trial_number is not None:
            book.append(row)
    status = status.model_copy(update={"baseline_outcome": "direct_path_blocked"})
    monkeypatch.setattr(crossover, "reevaluate", evaluate)
    monkeypatch.setattr(crossover.Evaluator, "pin", lambda *args: None)
    result = crossover.attach_crossover(store, status=status, quality_targets_path=registry)
    assert "試算 7算不出比較身分" in result.reason_text, result.reason_text
    assert "試算 9算不出比較身分" in result.reason_text
