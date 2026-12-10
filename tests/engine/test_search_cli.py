"""搜尋命令列以注入計算驗狀態與離開碼，不跑完整物理。"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from aosr.search.run import CandidateJob, Compute, ComputedCandidate, SearchStatus
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine._search_run_cases import FakeCompute, make_store


def start_args(tmp_path: Path) -> list[str]:
    store, _ = make_store(tmp_path / "input", budget=2, batch=1)
    project, settings = tmp_path / "project", tmp_path / "settings"
    project.write_text(store.project.model_dump_json())
    settings.write_text(store.settings.model_dump_json())
    return ["start", "--project", str(project), "--settings", str(settings),
            "--root", str(tmp_path / "output"), "--engine-commit", "test"]


def opened(tmp_path: Path) -> SearchStore:
    folder, = (tmp_path / "output").iterdir()
    return SearchStore.open(folder)


def fake_factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
    return FakeCompute(store)


def test_stop_creates_marker_and_is_silent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from aosr.search.cli import main

    store, _ = make_store(tmp_path)
    code = main(["stop", str(store.path)])
    assert code == 0
    assert store.stop_path.is_file()
    assert capsys.readouterr() == ("", "")


def test_start_writes_snapshots_ledger_status_and_rejects_stopped_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from aosr.search.cli import main
    from aosr.search.ledger import read_for

    code = main(start_args(tmp_path), compute_factory=fake_factory)
    assert code == 0
    store = opened(tmp_path)
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    assert status.state == "budget_exhausted" and status.asked == store.settings.budget
    assert read_for(store).rows and store.baseline_path.is_file()
    assert store.identity.purpose_settings.purpose == store.project.purpose
    assert all(store.versions[name] for name in ("python", "optuna", "numpy"))
    assert capsys.readouterr() == ("", "")
    code = main(["resume", str(store.path), "--engine-commit", "test"], compute_factory=fake_factory)
    assert code == 1
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()) == status
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("搜尋失敗：")


def test_start_with_broken_settings_reports_error_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """搜尋資料夾還沒建好就出錯：錯誤原文寫到標準錯誤，不留半個資料夾。"""
    from aosr.search.cli import main

    args = start_args(tmp_path)
    settings = Path(args[args.index("--settings") + 1])
    settings.write_text("{", encoding="utf-8")
    code = main(args, compute_factory=fake_factory)
    assert code == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("搜尋失敗：")
    assert not (tmp_path / "output").exists() or not any((tmp_path / "output").iterdir())


def test_start_with_verification_axis_project_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """命令列開搜尋也走同一道關：專案寫了驗證軸就失敗，錯誤寫到標準錯誤，不建資料夾。"""
    import json

    from aosr.search.cli import main

    args = start_args(tmp_path)
    project = Path(args[args.index("--project") + 1])
    document = json.loads(project.read_text(encoding="utf-8"))
    document["scene"]["low_frequency_axis"] = "verification_linear_1hz"
    project.write_text(json.dumps(document), encoding="utf-8")
    code = main(args, compute_factory=fake_factory)
    assert code == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("搜尋失敗：") and "search axis" in err
    assert not (tmp_path / "output").exists() or not any((tmp_path / "output").iterdir())


@pytest.mark.parametrize("case", ["outside", "facing"])
def test_start_with_invalid_furniture_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.validation import furniture_problems
    from aosr.search.cli import main
    from tests.engine.test_scheme_furniture import _validation_document

    args = start_args(tmp_path)
    project = Scheme.model_validate(_validation_document(case))
    Path(args[args.index("--project") + 1]).write_text(project.model_dump_json())
    code = main(args, compute_factory=fake_factory)
    assert code == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("搜尋失敗：")
    for problem in furniture_problems(project):
        assert problem.message in err
    root = tmp_path / "output"
    assert not root.exists() or not any(root.iterdir())


def test_start_with_blocked_baseline_creates_search(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from aosr.search.cli import main
    from tests.engine._search_blocked_cases import blocked_store

    args = start_args(tmp_path)
    source, _ = blocked_store(tmp_path / "furnished", budget=2, batch=1)
    Path(args[args.index("--project") + 1]).write_text(source.project.model_dump_json())
    Path(args[args.index("--settings") + 1]).write_text(source.settings.model_dump_json())
    code = main(args, compute_factory=fake_factory)
    assert code == 0
    store = opened(tmp_path)
    assert store.path.is_dir()
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).baseline_outcome == "direct_path_blocked"
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("changed", [False, True])
def test_compute_errors_write_state_and_exit_code(tmp_path: Path, changed: bool) -> None:
    from aosr.search.cli import main
    from aosr.search.run import IdentityChanged

    def factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[ComputedCandidate]:
            raise IdentityChanged("child changed") if changed else RuntimeError("child failed")
            yield
        return compute

    assert main(start_args(tmp_path), compute_factory=factory) == (3 if changed else 1)
    status = SearchStatus.model_validate_json(opened(tmp_path).status_path.read_bytes())
    assert status.state == ("interrupted" if changed else "failed")
    assert ("child changed" if changed else "child failed") in status.message


@pytest.mark.parametrize("state", ["converged", "user_stopped"])
def test_normal_stop_reasons_exit_zero(tmp_path: Path, state: str) -> None:
    from aosr.search.cli import main
    from aosr.search.settings import SearchSettings

    args = start_args(tmp_path)
    settings_path = Path(args[args.index("--settings") + 1])
    settings = SearchSettings.model_validate_json(settings_path.read_bytes())
    settings_path.write_text(settings.model_copy(update={"convergence_run": 1}).model_dump_json())

    def factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        if state == "user_stopped":
            store.stop_path.touch()
        return FakeCompute(store, flat=True)

    code = main(args, compute_factory=factory)
    assert code == 0
    assert SearchStatus.model_validate_json(opened(tmp_path).status_path.read_bytes()).state == state


def test_resume_refuses_verification_axis_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """擋驗證軸的關加上之前建的資料夾：接續時同一道關擋下，標中斷寫原因，一個候選都不算。"""
    from aosr.search import run as run_module
    from aosr.search import store as store_module
    from aosr.search.run import resume_search
    from tests.engine._search_run_cases import ENGINE, RUN_DATE, Killed, run

    with monkeypatch.context() as patch:
        # 模擬還沒有這道關的舊程式：建資料夾、跑到一半被砍，留下對得上的快照、帳本與進行中狀態。
        patch.setattr(store_module, "check_search_axis", lambda project: None)
        patch.setattr(run_module, "check_search_axis", lambda project: None)
        store, registry = make_store(tmp_path, budget=6, batch=1,
                                     scene_changes={"low_frequency_axis": "verification_linear_1hz"})
        with pytest.raises(Killed):
            run(store, registry, FakeCompute(store, fail_after=1, kill=True, persist_baseline=True))
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).state == "running"
    before = store.ledger_path.read_bytes()
    compute = FakeCompute(store)
    status = resume_search(store, compute=compute, probe=lambda: store.identity,
                           registry_path=registry, run_date=RUN_DATE, engine_version=ENGINE)
    assert status.state == "interrupted" and "search axis" in status.message
    # 快照與帳本都讀回來了：原因要寫拒絕接續，不准寫成讀回失敗讓人去修檔。
    assert status.message.startswith("拒絕接續：") and "讀回失敗" not in status.message
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()) == status
    assert not compute.calls
    assert store.ledger_path.read_bytes() == before


def test_resume_running_search_finishes_missing_work(tmp_path: Path) -> None:
    from aosr.search.cli import main
    from tests.engine._search_run_cases import Killed

    def killed_factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        return FakeCompute(store, fail_after=0, kill=True, persist_baseline=True)

    with pytest.raises(Killed):
        main(start_args(tmp_path), compute_factory=killed_factory)
    store = opened(tmp_path)
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).state == "running"
    code = main(["resume", str(store.path), "--engine-commit", "test"], compute_factory=fake_factory)
    assert code == 0
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    assert status.state == "budget_exhausted" and status.asked == store.settings.budget


def test_probe_remeasures_identity_between_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from aosr.search import cli
    from tests.engine._search_run_cases import rows

    original = cli._identity

    def factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        def probe(purpose: str, capabilities_path: Path) -> SearchIdentity:
            identity = original(purpose, capabilities_path)
            return replace(identity, program_fingerprint="changed") if rows(store) else identity
        monkeypatch.setattr(cli, "_identity", probe)
        return FakeCompute(store)

    code = cli.main(start_args(tmp_path), compute_factory=factory)
    assert code == 3
    store = opened(tmp_path)
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    assert status.state == "interrupted" and status.asked == store.settings.batch_size


def test_resume_preserves_unreadable_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    from aosr.search.cli import main

    code = main(start_args(tmp_path), compute_factory=fake_factory)
    assert code == 0
    store = opened(tmp_path)
    damaged = json.loads(store.status_path.read_bytes()) | {"extra": "keep evidence"}
    store.status_path.write_text(json.dumps(damaged), encoding="utf-8")
    before = store.status_path.read_bytes()
    code = main(["resume", str(store.path), "--engine-commit", "test"], compute_factory=fake_factory)
    assert code == 1
    assert store.status_path.read_bytes() == before
    assert "狀態檔讀不回來" in capsys.readouterr().err


def test_missing_baseline_returns_failed_exit(tmp_path: Path) -> None:
    from aosr.search.cli import main

    def factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        return FakeCompute(store, missing=frozenset({None}))

    code = main(start_args(tmp_path), compute_factory=factory)
    assert code == 1
    status = SearchStatus.model_validate_json(opened(tmp_path).status_path.read_bytes())
    assert status.state == "failed" and "原方案缺類" in status.message


def test_compute_factory_failure_is_saved(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from aosr.search.cli import main

    def factory(store: SearchStore, capabilities: Path, commit: str) -> Compute:
        raise RuntimeError("factory failed before loop")

    code = main(start_args(tmp_path), compute_factory=factory)
    assert code == 1
    status = SearchStatus.model_validate_json(opened(tmp_path).status_path.read_bytes())
    assert status.state == "failed" and "factory failed before loop" in status.message
    captured = capsys.readouterr()
    assert captured.out == "" and "factory failed before loop" in captured.err


def test_default_compute_factory_forwards_context(tmp_path: Path) -> None:
    from aosr.search.cli import _compute
    from aosr.search.worker import SubprocessCompute

    store, _ = make_store(tmp_path)
    capabilities = tmp_path / "capabilities"
    worker = _compute(store, capabilities, "requested-commit")
    assert isinstance(worker, SubprocessCompute)
    assert worker.capabilities_path == capabilities
    assert worker.engine_commit == "requested-commit"
    assert worker.search_id == store.search_id
    assert worker.fem_root == store.fem_path


def test_identity_fields_match_their_sources(tmp_path: Path) -> None:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.reporting.calculation_fingerprint import calculation_fingerprint
    from aosr.reporting.evaluation import purpose_settings
    from aosr.reporting.physics_identity import physics_identity
    from aosr.search.cli import _identity

    data = Path(__file__).resolve().parents[2] / "src" / "aosr" / "config" / "data"
    source = next(data.glob("capabilities.*"))
    capabilities = tmp_path / "capabilities"
    capabilities.write_bytes(source.read_bytes())
    store, _ = make_store(tmp_path / "input")
    identity = _identity(store.project.purpose, capabilities)
    directivity_path = next(data.glob("directivity_defaults.*"))
    targets_path = next(data.glob("quality_targets.*"))
    assert identity.physics_identity == physics_identity(
        capabilities=load_capabilities(capabilities), directivity=load_directivity_defaults(config_path(directivity_path.name)))
    assert identity.program_fingerprint == calculation_fingerprint(capabilities_path=capabilities)
    assert identity.purpose_settings == purpose_settings(config_path(targets_path.name), store.project.purpose)


def test_version_fields_match_their_sources(tmp_path: Path) -> None:
    import sys
    from importlib.metadata import version
    from aosr.search.cli import main

    code = main(start_args(tmp_path), compute_factory=fake_factory)
    assert code == 0
    versions = opened(tmp_path).versions
    assert versions["python"] == sys.version
    assert versions["optuna"] == version("optuna")
    assert versions["numpy"] == version("numpy")


def test_r6c_gpu_only_stage_does_not_require_cpu_fallback(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.config import compute_devices
    from aosr.config.paths import config_path
    from aosr.search import cli
    path = tmp_path / "devices.toml"
    text = config_path("compute_devices.toml").read_text(encoding="utf-8")
    text = text.replace('key = "placement_search_fem"\nname = "找擺位：低頻"\ndevice = "gpu"\ndowngrade_cpu_cores = 6',
                        'key = "placement_search_fem"\nname = "找擺位：低頻"\ndevice = "gpu"')
    path.write_text(text, encoding="utf-8")
    load = compute_devices.load_compute_devices
    monkeypatch.setattr(compute_devices, "load_compute_devices", lambda *args: load(path))
    monkeypatch.setenv("AOSR_FEM_DEVICE", "gpu")
    monkeypatch.setenv("AOSR_FEM_CPU_CORES", "1")
    result = cli._fem("placement_search_fem")
    assert result is not None and result.device == "gpu"


def test_r6c_precision_change_changes_search_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.config.paths import config_path
    from aosr.config.precision_contracts import default_precision_contracts_path
    from aosr.search import cli
    contracts = default_precision_contracts_path().resolve()
    read = Path.read_bytes
    changed = [False]
    def bytes_for(path: Path) -> bytes:
        raw = read(path)
        return raw.replace(b'value = 9.094947017729282e-13\ndisplay = "2^-40"',
                           b'value = 4.547473508864641e-13\ndisplay = "2^-41"') if changed[0] and path.resolve() == contracts else raw
    monkeypatch.setattr(Path, "read_bytes", bytes_for)
    first = cli._identity("dedicated_two_channel_listening_room", config_path("capabilities.toml"))
    changed[0] = True
    assert cli._identity("dedicated_two_channel_listening_room", config_path("capabilities.toml")) != first
