"""舊第一階段快照只供查閱；拒絕執行時不改寫資料夾。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.search import cli, ledger
from aosr.search.run import SearchStatus
from aosr.search.stage_one_outer import auto_stage_one_search
from aosr.search.stage_one_worker import StageOneComputeFunction
from aosr.search.store import SETTINGS_FILE, SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._stage_one_refine_cases import pool
from tests.engine.test_search_stage_one_refine import ROWS, refine


def _legacy_snapshot(store: SearchStore, legacy: dict[str, object]) -> SearchStore:
    """只造舊格式快照，同步合成帳本表頭；保留所有候選資料。"""
    path = store.path / SETTINGS_FILE
    document = json.loads(path.read_bytes())
    document["settings"].update(legacy)
    canonical = json.dumps(document["settings"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    document["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(document), encoding="utf-8")
    lines = store.ledger_path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header["settings_fingerprint"] = document["fingerprint"]
    lines[0] = json.dumps(header)
    store.ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return SearchStore.open(store.path)


def _contents(store: SearchStore) -> dict[str, bytes | None]:
    """連目錄名一起核對，不能只保留原檔卻偷偷新建摘要或目錄。"""
    return {path.relative_to(store.path).as_posix(): path.read_bytes() if path.is_file() else None
            for path in store.path.rglob("*")}


@pytest.mark.parametrize("legacy", [
    pytest.param({"refine": {"budget": 1, "convergence_run": 1}}, id="refine"),
    pytest.param({"feedback": {"offset": .1}}, id="feedback"),
    pytest.param({"refine": {"budget": 1, "convergence_run": 1}, "feedback": {"offset": .1}}, id="both"),
])
def test_cli_legacy_resume_refusal_preserves_status_bytes(
    tmp_path: Path, legacy: dict[str, object], capsys: pytest.CaptureFixture[str],
) -> None:
    store = search.make_store(tmp_path)
    ledger.create_for(store)
    store.status_path.write_text(SearchStatus(state="running").model_dump_json(), encoding="utf-8")
    store = _legacy_snapshot(store, legacy)
    before = _contents(store)
    status_before = store.status_path.read_bytes()

    def forbidden(*args: object) -> StageOneComputeFunction:
        pytest.fail("舊快照拒收前不可啟動計算")

    code = cli.main(["resume", str(store.path), "--engine-commit", "test"], compute_factory=forbidden)
    error = capsys.readouterr().err
    assert code != 0
    assert "從頭重跑" in error
    assert store.status_path.read_bytes() == status_before
    assert _contents(store) == before


def test_refine_legacy_snapshot_refusal_preserves_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _legacy_snapshot(pool(tmp_path, monkeypatch, ROWS), {"feedback": {"offset": .1}})
    before = _contents(store)
    compute = search.FakeCompute(store, monkeypatch)
    message = ""
    try:
        refine(store, compute)
    except ValueError as error:
        message = str(error)
    assert _contents(store) == before
    assert "從頭重跑" in message
    assert not compute.calls


@pytest.mark.parametrize("completed_refine", [False, True], ids=["pending-refine", "completed-refine"])
def test_auto_legacy_snapshot_refusal_preserves_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed_refine: bool,
) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    if completed_refine:
        assert refine(store, search.FakeCompute(store, monkeypatch)).state == "done"
    store = _legacy_snapshot(store, {"feedback": {"offset": .1}})
    before = _contents(store)
    compute = search.FakeCompute(store, monkeypatch)
    message = ""
    try:
        auto_stage_one_search(store, compute=compute, refine_compute=compute, probe=lambda: store.identity,
            registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
            engine_version=store.identity.program_fingerprint)
    except ValueError as error:
        message = str(error)
    assert _contents(store) == before
    assert "從頭重跑" in message
    assert not compute.calls
