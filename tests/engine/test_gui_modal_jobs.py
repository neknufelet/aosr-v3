"""獨立模態工作：只查快取、按鈕補算、同房接回、停止及結果排名不變。"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.labels import RUN_EXIT_TEXT
from aosr.gui.modal_jobs import ModalJobs
from aosr.reporting.modal_diagnosis_model import ModalDiagnosis, ModalDiagnosisState
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._gui_cache import gui_startup_identity_memo
from tests.engine._modal_cases import runner, sample
from tests.engine.test_gui_browser import RUN_ID, _save
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def poll(client: TestClient, job: dict[str, object], run_id: str = RUN_ID) -> dict[str, object]:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        body = client.get(f"/api/results/{run_id}/modal", params={"job_id": job["run_id"]}).json()
        if not body.get("job") or body["job"]["status"] != "running":
            return cast(dict[str, object], body)
        time.sleep(0.02)
    pytest.fail("模態替身沒有結束")


def test_auto_cache_lookup_then_explicit_calculation(tmp_path: Path, result: SchemeResult) -> None:
    _save(tmp_path, result)
    missing = ModalDiagnosis(state=ModalDiagnosisState.NOT_COMPUTED)
    command = runner(tmp_path, missing)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, modal_runner=command)),
                    base_url="http://localhost") as client:
        before = client.get(f"/api/results/{RUN_ID}").json()
        started = client.get(f"/api/results/{RUN_ID}/modal").json()
        shown = poll(client, started["job"])
        shown_view = cast(dict[str, object], shown["view"])
        assert shown_view["state_text"] == "未計算" and shown_view["can_calculate"]
        args = json.loads((tmp_path / "modal-args.json").read_text())
        assert "--cache-only" in args and args[args.index("--cache-dir") + 1] == str(tmp_path / "modal-cache")
        started = client.post(f"/api/results/{RUN_ID}/modal", json={}).json()
        poll(client, started["job"])
        assert "--cache-only" not in json.loads((tmp_path / "modal-args.json").read_text())
        assert client.get(f"/api/results/{RUN_ID}").json() == before
        assert client.get("/api/runs").json()["running"] == []


def test_matching_placement_is_immediate_without_job(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.reporting.modal_lookup import placement_path, save_diagnosis
    _save(tmp_path, result)
    diagnosis = sample(result.scheme)[0]
    path = placement_path(result.scheme, cache_dir=tmp_path / "modal-cache")
    assert path is not None
    save_diagnosis(diagnosis, path)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=("must-not-run",))), base_url="http://localhost") as client:
        body = client.get(f"/api/results/{RUN_ID}/modal").json()
        assert body["view"]["state_text"] == "已診斷不計分" and body.get("job") is None


def test_same_room_attaches_without_freezing_name_or_hiding_results(tmp_path: Path, result: SchemeResult) -> None:
    _save(tmp_path, result)
    command = runner(tmp_path, sample(result.scheme)[0], wait=True)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        endpoint = f"/api/results/{RUN_ID}/modal"
        first = client.get(endpoint).json()
        second = client.post(endpoint, json={}).json()
        try:
            assert first["job"]["cache_only"] and not second["job"]["cache_only"]
            assert first["job"]["run_id"] != second["job"]["run_id"]
            third = client.post(endpoint, json={}).json()
            assert third["job"]["run_id"] == second["job"]["run_id"]
            assert client.get(f"/api/results/{RUN_ID}").status_code == 200
            assert client.get("/api/runs").json()["running"] == []
            # 去掉原結果後，只有模態工作存在；它不能凍結名字。
            (tmp_path / "results" / f"{RUN_ID}.json").unlink()
            value = result.scheme.model_dump(mode="json")
            value["scene"]["impedance_pa_s_per_m_by_wall"]["floor"] *= 1.1
            assert client.put(f"/api/schemes/{result.scheme.scheme_id}", json=value).status_code == 200
        finally:
            for body in (first, second):
                stopped = client.post(f"/api/modal-jobs/{body['job']['run_id']}/stop", json={"result_id": RUN_ID})
                assert stopped.status_code == 200 and stopped.json()["status"] == "stopped"


def test_auto_room_hit_publishes_shared_placement(tmp_path: Path, result: SchemeResult,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    from aosr.reporting.modal_lookup import read_placement
    from aosr.reporting.result import save_result
    _save(tmp_path, result)
    other = "d" * 32
    save_result(shared_control_result(tmp_path_factory, worker_id, "wall-2"),
                tmp_path / "results" / f"{other}.json")
    command = runner(tmp_path, sample(result.scheme)[0])
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        before = client.get(f"/api/results/{RUN_ID}").json()
        compared = client.get(f"/api/compare/{RUN_ID}/{other}")
        assert compared.status_code == 200
        started = client.get(f"/api/results/{RUN_ID}/modal").json()
        shown = poll(client, started["job"])
        assert cast(dict[str, object], shown["view"])["state_text"] == "已診斷不計分"
        assert "--cache-only" in json.loads((tmp_path / "modal-args.json").read_text())
        assert read_placement(result.scheme, cache_dir=tmp_path / "modal-cache") is not None
        assert client.get(f"/api/results/{RUN_ID}").json() == before
        assert client.get(f"/api/compare/{RUN_ID}/{other}").json() == compared.json()


def test_diagnosis_keeps_ranking_and_cost_bits_unchanged(tmp_path: Path, result: SchemeResult) -> None:
    """只守記憶體中的評估包；發布診斷後的排名由結果頁、比較頁整份 JSON 考卷守。"""
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting.compare import compare_results
    from aosr.reporting.modal_lookup import placement_path, save_diagnosis
    from aosr.scoring.contract import QualityCategory
    other = result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": "second"}),
        "candidate": result.candidate.model_copy(update={"candidate_id": "second"})})
    results = (result, other)
    targets = load_quality_targets(config_path("quality_targets.toml"))
    before = compare_results(results, quality_targets=targets, run_date=result.run_date)
    frozen = tuple(value.model_dump_json() for value in results)
    for value in results:
        path = placement_path(value.scheme, cache_dir=tmp_path)
        assert path is not None
        save_diagnosis(sample(value.scheme)[0], path)
    after = compare_results(results, quality_targets=targets, run_date=result.run_date)
    assert before.rankable and [(r.candidate_id, r.total_cost.hex()) for r in after.rankable] == [
        (r.candidate_id, r.total_cost.hex()) for r in before.rankable]
    assert after.model_dump_json() == before.model_dump_json()
    assert tuple(value.model_dump_json() for value in results) == frozen
    assert all(e.category is not QualityCategory.LOW_FREQUENCY_DECAY for value in results for e in value.candidate.evaluations)


def test_other_placement_attaches_then_gets_own_lookup(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.geometry.shoebox import Point
    from aosr.gui.modal_jobs import ModalJobs
    from aosr.config.paths import config_path
    from aosr.reporting.modal_lookup import read_placement
    original = result.scheme
    name = next(iter(original.speakers))
    point = original.speakers[name]
    moved = original.model_copy(update={"speakers": {**original.speakers, name: Point(point.x + 0.01, point.y, point.z)}})
    command = runner(tmp_path, sample(original)[0], wait=True)
    jobs = ModalJobs(tmp_path, command, "a" * 40, config_path("capabilities.toml"))
    first = cast(dict[str, object], jobs.lookup(original, result_id=RUN_ID)["job"])
    try:
        attached = cast(dict[str, object], jobs.lookup(moved, result_id="b" * 32)["job"])
        assert attached["run_id"] == first["run_id"]
        assert original.scheme_id in str(attached["display_text"]) and str(attached["scheme_id"]) not in str(attached["display_text"])
        (tmp_path / "modal-release").touch()
        deadline = time.monotonic() + 20
        while jobs.manager.get(str(first["run_id"]))["status"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        jobs.lookup(original, result_id=RUN_ID, job_id=str(first["run_id"]))
        runner(tmp_path, sample(moved)[0])
        next_job = cast(dict[str, object], jobs.lookup(moved, result_id="b" * 32, job_id=str(first["run_id"]))["job"])
        assert next_job["run_id"] != first["run_id"] and next_job["cache_only"]
        while jobs.manager.get(str(next_job["run_id"]))["status"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        jobs.lookup(moved, result_id="b" * 32, job_id=str(next_job["run_id"]))
        assert read_placement(moved, cache_dir=tmp_path / "modal-cache") is not None
    finally:
        for active in jobs.manager.processes:
            jobs.manager.stop(active)


def wait_for_args(job: dict[str, object]) -> list[str]:
    """等自己的替身寫好參數；它在等待前已經把錯誤輸出沖出。"""
    path = Path(str(job["result_path"])).with_suffix(".args.json")
    deadline = time.monotonic() + 20
    while not path.exists():
        assert time.monotonic() < deadline, "模態替身沒有啟動"
        time.sleep(0.02)
    return cast(list[str], json.loads(path.read_text()))


@pytest.mark.parametrize("termination", ["stop", "kill"])
def test_stopped_and_killed_jobs_show_cause(tmp_path: Path, result: SchemeResult, termination: str) -> None:
    _save(tmp_path, result)
    original = "Transforming over 1000 vertices to C_CONTIGUOUS.\nTransforming over 1000 elements to C_CONTIGUOUS.\n"
    command = runner(tmp_path, sample(result.scheme)[0], wait=True, stderr=original)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        job = client.post(f"/api/results/{RUN_ID}/modal", json={}).json()["job"]
        try:
            wait_for_args(job)
            if termination == "stop":
                assert client.post(f"/api/modal-jobs/{job['run_id']}/stop", json={"result_id": RUN_ID}).status_code == 200
            else:
                os.killpg(int(job["pid"]), signal.SIGKILL)
            view = cast(dict[str, object], poll(client, job)["view"])
            if termination == "stop":
                assert view["state_text"] == "未計算" and view["can_calculate"] is True
                assert "停止" in str(view["reason_text"])
            else:
                assert view["state_text"] == "失敗" and view["can_calculate"] is False
                reason = str(view["reason_text"])
                assert RUN_EXIT_TEXT.format(code=-signal.SIGKILL) in reason
                assert reason.index(RUN_EXIT_TEXT.format(code=-signal.SIGKILL)) < reason.index("錯誤輸出原文")
                assert reason.endswith(original)
        finally:
            client.post(f"/api/modal-jobs/{job['run_id']}/stop", json={"result_id": RUN_ID})


def test_stop_endpoint_refuses_a_page_that_did_not_start_the_job(tmp_path: Path, result: SchemeResult) -> None:
    """審查 4a 06 補（協調方 12-04）：停止端點本身照回覆裡 can_stop 同一條核對。別頁、舊頁、或沒說自己是哪一頁的，
    直接打停止：伺服器用白話拒收、工作照跑；開這份工作的那一頁照樣停得掉。"""
    _save(tmp_path, result)
    command = runner(tmp_path, sample(result.scheme)[0], wait=True)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        job = client.post(f"/api/results/{RUN_ID}/modal", json={}).json()["job"]
        stop = f"/api/modal-jobs/{job['run_id']}/stop"
        try:
            wait_for_args(job)
            for body in ({"result_id": "b" * 32}, {}):
                refused = client.post(stop, json=body)
                assert refused.status_code == 400, (body, refused.text)
                assert "不能停" in refused.json()["error"] and job["run_id"] not in refused.json()["error"]
                assert client.get(f"/api/modal-jobs/{job['run_id']}").json()["status"] == "running"
            stopped = client.post(stop, json={"result_id": RUN_ID})
            assert stopped.status_code == 200 and stopped.json()["status"] == "stopped"
        finally:
            client.post(stop, json={"result_id": RUN_ID})


def test_calculate_bypasses_other_results_cache_only_job(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.reporting.result import save_result
    _save(tmp_path, result)
    other = "d" * 32
    second = result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": "second"}),
        "candidate": result.candidate.model_copy(update={"candidate_id": "second"})})
    save_result(second, tmp_path / "results" / f"{other}.json")
    command = runner(tmp_path, sample(second.scheme)[0], wait=True, cache_miss=True)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        first = client.get(f"/api/results/{RUN_ID}/modal").json()["job"]
        job = client.post(f"/api/results/{other}/modal", json={}).json()["job"]
        try:
            assert first["cache_only"] and not job["cache_only"]
            assert "--cache-only" not in wait_for_args(job)
            (tmp_path / "modal-release").touch()
            assert cast(dict[str, object], poll(client, first)["view"])["state_text"] == "未計算"
            assert cast(dict[str, object], poll(client, job, other)["view"])["state_text"] == "已診斷不計分"
        finally:
            # 停止要由開那份工作的那一頁送（審查 4a 06）：first 是 RUN_ID 那一頁開的，job 是 other 那一頁開的。
            for active, opened_by in ((first, RUN_ID), (job, other)):
                client.post(f"/api/modal-jobs/{active['run_id']}/stop", json={"result_id": opened_by})


def test_running_progress_distinguishes_cache_lookup_from_calculation(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.config.paths import config_path
    from aosr.gui.modal_jobs import ModalJobs
    command = runner(tmp_path, ModalDiagnosis(state=ModalDiagnosisState.NOT_COMPUTED), wait=True)
    jobs = ModalJobs(tmp_path, command, "a" * 40, config_path("capabilities.toml"))
    try:
        checking = cast(dict[str, object], jobs.lookup(result.scheme, result_id=RUN_ID)["job"])
        calculating = cast(dict[str, object], jobs.lookup(result.scheme, result_id=RUN_ID, calculate=True)["job"])
        assert "查快取中" in str(checking["display_text"]) and "計算中" not in str(checking["display_text"])
        assert "沒有房間快取就直接回未計算" in str(checking["display_text"])
        assert "同一間房若正在別處計算，要等它算完" in str(checking["display_text"])
        assert "計算中" in str(calculating["display_text"]) and "查快取中" not in str(calculating["display_text"])
    finally:
        for active in jobs.manager.processes:
            jobs.manager.stop(active)


@pytest.mark.parametrize(("code", "note", "cause"), [
    (0, None, f"模態工作結束{RUN_EXIT_TEXT.format(code=0)}但沒有診斷文件"),
    (None, "計算行程已不在", "計算行程已不在"),
    (None, None, "模態工作未完成，沒有診斷文件"),
])
def test_failed_job_without_diagnosis_preserves_primary_cause(tmp_path: Path, result: SchemeResult,
        code: int | None, note: str | None, cause: str) -> None:
    from aosr.config.paths import config_path
    from aosr.gui.modal_jobs import ModalJobs
    jobs = ModalJobs(tmp_path, ("must-not-run",), "a" * 40, config_path("capabilities.toml"))
    stderr = tmp_path / "original.stderr"
    stderr.write_text("程式庫原文\n")
    view = cast(dict[str, object], jobs._response(result.scheme,
        {"status": "failed", "exit_code": code, "process_note": note, "stderr_path": str(stderr)})["view"])
    assert str(view["reason_text"]).startswith(cause)
    assert str(view["reason_text"]).endswith("錯誤輸出原文：\n程式庫原文\n")
    assert view["state_text"] == "失敗" and view["can_calculate"] is False


def test_cache_lookup_waiting_for_room_lock_keeps_lookup_progress(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.config.paths import config_path
    from aosr.gui.modal_jobs import ModalJobs
    from aosr.reporting.modal_diagnosis_cache import modal_cache_lock
    from aosr.reporting.modal_lookup import key_from_scheme
    ready, script = tmp_path / "cache-check-ready", tmp_path / "locked-cache-runner.py"
    script.write_text("import runpy,sys\nfrom pathlib import Path\nfrom aosr.reporting import modal_lookup\n"
        "original = modal_lookup._cache_only\n"
        "def check_cache(*args, **kwargs):\n"
        f"    Path({str(ready)!r}).touch()\n"
        "    return original(*args, **kwargs)\n"
        "modal_lookup._cache_only = check_cache\n"
        "sys.argv = ['scheme_cli', 'modal', *sys.argv[1:]]\n"
        "runpy.run_module('aosr.reporting.scheme_cli', run_name='__main__')\n")
    jobs = ModalJobs(tmp_path, (sys.executable, str(script)), "a" * 40, config_path("capabilities.toml"))
    key = key_from_scheme(result.scheme)
    assert key is not None
    try:
        with modal_cache_lock(cache_dir=jobs.cache_dir, key=key):
            job = cast(dict[str, object], jobs.lookup(result.scheme, result_id=RUN_ID)["job"])
            deadline = time.monotonic() + 20
            while not ready.exists():
                assert time.monotonic() < deadline, "只查快取替身沒有走到房間鎖"
                time.sleep(0.02)
            shown = jobs.manager.get(str(job["run_id"]))
            assert shown["status"] == "running"
            assert "查快取中" in str(shown["display_text"]) and "計算中" not in str(shown["display_text"])
            assert "同一間房若正在別處計算，要等它算完" in str(shown["display_text"])
    finally:
        for active in jobs.manager.processes:
            jobs.manager.stop(active)


def _shared_job(tmp_path: Path, result: SchemeResult, monkeypatch: pytest.MonkeyPatch
                ) -> tuple[ModalJobs, Scheme, dict[str, object]]:
    """同一間房、喇叭擺位不同的 A（RUN_ID）、B 兩頁；A 開的模態工作還在跑（列出與查得到都是它），回 B 那份方案與那份工作。"""
    from aosr.config.paths import config_path
    from aosr.geometry.shoebox import Point
    original = result.scheme
    name = next(iter(original.speakers))
    point = original.speakers[name]
    moved = original.model_copy(update={"speakers": {**original.speakers, name: Point(point.x + 0.2, point.y, point.z)}})
    jobs = ModalJobs(tmp_path, ("must-not-run",), "a" * 40, config_path("capabilities.toml"))
    running: dict[str, object] = {"run_id": "a" * 32, "status": "running", "scheme_id": jobs._room_label(original),
                                  "cache_only": False, "source_result_id": RUN_ID, "display_text": "計算中"}
    assert jobs._room_label(moved) == running["scheme_id"]
    monkeypatch.setattr(jobs.manager, "list_recent", lambda: {"running": [running]})
    monkeypatch.setattr(jobs.manager, "get", lambda run_id: running)
    monkeypatch.setattr("aosr.gui.modal_jobs.read_placement", lambda *args, **kwargs: None)
    return jobs, moved, running


def test_other_result_page_sees_the_shared_job_but_cannot_stop_it(tmp_path: Path, result: SchemeResult,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 4a 06：同一間房、喇叭擺位不同的 A、B 兩頁。A 開的模態工作還在跑時開 B：B 照樣接回去看進度，
    但那份工作不是 B 開的，回覆不准讓 B 停它；A 自己那一頁照樣可以停（A 的結果檔還在，回得去）。"""
    _save(tmp_path, result)
    jobs, moved, running = _shared_job(tmp_path, result, monkeypatch)
    seen = jobs.lookup(moved, result_id="b" * 32)
    assert cast(dict[str, object], seen["job"])["run_id"] == running["run_id"]
    assert seen.get("can_stop") is False
    assert jobs.lookup(result.scheme, result_id=RUN_ID).get("can_stop") is True


def test_any_page_may_stop_a_job_whose_own_page_is_gone(tmp_path: Path, result: SchemeResult,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 4a 06 補 B1（協調方 12-04）：開這份工作的 A 頁結果檔已經不在（回不去了）：B 頁接回時停止鈕要能按、
    停止端點也要准 B 停，不然這個行程沒有人停得掉。"""
    jobs, moved, running = _shared_job(tmp_path, result, monkeypatch)
    stopped: list[str] = []

    def stop(run_id: str) -> dict[str, object]:
        stopped.append(run_id)
        return {"status": "stopped"}

    monkeypatch.setattr(jobs.manager, "stop", stop)
    assert jobs.lookup(moved, result_id="b" * 32).get("can_stop") is True
    assert jobs.stop(str(running["run_id"]), result_id="b" * 32) == {"status": "stopped"}
    assert stopped == [running["run_id"]]


@pytest.mark.parametrize("damage", ["json", "no_scheme", "old_format"])
def test_a_job_whose_own_result_file_is_broken_can_still_be_stopped(tmp_path: Path, result: SchemeResult,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    damage: str) -> None:
    """審查 4a 06 補：開這份工作的 A 頁結果檔還在、但讀不開或被拒收（JSON 壞掉、沒有方案快照、舊格式）：
    A 頁停在結果拒收畫面、走不到模態控制；B 頁接回時停止鈕要能按、停止端點也要准 B 停，不然這個行程沒有人停得掉。"""
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    path = tmp_path / "results" / f"{RUN_ID}.json"
    if damage == "json":
        path.write_text("{", encoding="utf-8")
    elif damage == "no_scheme":
        document = json.loads(result.model_dump_json())
        document.pop("scheme")
        path.write_text(json.dumps(document), encoding="utf-8")
    else:  # 舊格式：結果端點照樣拒收（比現行格式舊），但檔案讀得開、方案快照也拿得到
        path.write_text(result.model_dump_json().replace("aosr.scheme_result.v4", "aosr.scheme_result.v0"),
                        encoding="utf-8")
    jobs, moved, running = _shared_job(tmp_path, result, monkeypatch)
    stopped: list[str] = []

    def stop(run_id: str) -> dict[str, object]:
        stopped.append(run_id)
        return {"status": "stopped"}

    monkeypatch.setattr(jobs.manager, "stop", stop)
    assert jobs.lookup(moved, result_id="b" * 32).get("can_stop") is True
    assert jobs.stop(str(running["run_id"]), result_id="b" * 32) == {"status": "stopped"}
    assert stopped == [running["run_id"]]


def test_stop_request_that_does_not_say_which_page_is_refused_in_plain_words(tmp_path: Path,
                                                                            result: SchemeResult) -> None:
    """審查 4a 06 補 B2（協調方 12-04）：停止請求的內文不是 JSON、是空的、或沒帶 result_id：伺服器用白話拒收
    （不回 JSON 解析器的技術字），工作照跑。"""
    _save(tmp_path, result)
    command = runner(tmp_path, sample(result.scheme)[0], wait=True)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                          modal_runner=command)), base_url="http://localhost") as client:
        job = client.post(f"/api/results/{RUN_ID}/modal", json={}).json()["job"]
        stop = f"/api/modal-jobs/{job['run_id']}/stop"
        try:
            wait_for_args(job)
            for content in (b"not json", b"", b'{"other": 1}', b'{"result_id": 7}'):
                refused = client.post(stop, content=content, headers={"Content-Type": "application/json"})
                assert refused.status_code == 400, (content, refused.text)
                error = refused.json()["error"]
                assert "結果頁" in error and "Expecting" not in error and "JSON" not in error, (content, error)
                assert client.get(f"/api/modal-jobs/{job['run_id']}").json()["status"] == "running"
        finally:
            client.post(stop, json={"result_id": RUN_ID})
