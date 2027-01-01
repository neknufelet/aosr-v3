"""結果清單、讀回拒收與同方案重算的端點考卷。"""
from __future__ import annotations

import asyncio
import copy
import io
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from datetime import date
from pathlib import Path
from typing import ParamSpec, TypeVar

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, ValidationError
from starlette.testclient import TestClient

from tests.engine._gui_best_cases import renamed, run_in_page
from tests.engine._gui_cache import gui_startup_identity_memo
from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.gui.app import RUN_ID, STATIC, GuiHandlers, GuiSettings, _result_paths, create_app
from aosr.gui.caveats import result_caveat
from aosr.gui.jobs import JobManager, ResultStatus
from aosr.gui.result_list import ResultList, ResultSummary, SchemeLookup
from aosr.gui.result_view import ResultView, build_result_view
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_result import derive_baseline, original_walls
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.report_surfaces import RectangleZone, WholeWallZone
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import Scheme, pair_input_document
from aosr.reporting.evaluation import LoadedResult, ResultStanding, load_result
from aosr.scoring.contract import CandidateEvaluation
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _client(tmp_path: Path, *, raise_server_exceptions: bool = True) -> TestClient:
    # 500 那一類要看伺服器自己的處理器回什麼，就得叫 TestClient 別把例外直接拋回考卷。
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)),
                      base_url="http://localhost", raise_server_exceptions=raise_server_exceptions)


def _files(tmp_path: Path, result: SchemeResult) -> str:
    run_id = "b" * 32
    (tmp_path / "schemes" / "wall-1.json").write_text(result.scheme.model_dump_json())
    save_result(result, tmp_path / "results" / f"{run_id}.json")
    (tmp_path / "runs" / f"{run_id}.json").write_text(json.dumps({
        "run_id": run_id, "scheme_id": result.scheme.scheme_id,
        "status": "done", "started_at": 0, "pid": 0, "exit_code": 0,
        "result_path": str(tmp_path / "results" / f"{run_id}.json"),
        "stderr_path": str(tmp_path / "runs" / f"{run_id}.stderr"),
    }))
    return run_id


def _with_commit(commit: str) -> Callable[..., ResultView]:
    """讀回核對會比對存檔裡的提交（考卷的是 7 個字的 control），改不得；只在建頁面資料那一步換成四十碼。"""
    def build(result: SchemeResult, *, quality_targets_path: Path) -> ResultView:
        return build_result_view(result.model_copy(update={"engine_commit": commit}),
                                 quality_targets_path=quality_targets_path)
    return build


def test_results_list_and_detail_return_json(tmp_path: Path, result: SchemeResult,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    commit = "e53bfae" + "f" * 33
    monkeypatch.setattr("aosr.gui.app.build_result_view", _with_commit(commit))
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        listed = client.get("/api/results")
        assert listed.status_code == 200
        assert {item["run_id"] for item in listed.json()["results"]} == {run_id}
        assert listed.json()["results"][0]["scheme_id"] == result.scheme.scheme_id
        detail = client.get(f"/api/results/{run_id}")
        assert detail.status_code == 200
        assert detail.json()["scheme_id"] == result.scheme.scheme_id
        # 結果頁要的白話都在回應裡：短提交、喇叭與座位顯示名、合併後的顫動、位置對選項、殘響判定、排名那一行。
        body = detail.json()
        assert body["engine_commit"] == commit and body["engine_commit_text"] == "e53bfae"
        assert body["ranking_text"].startswith("排名位置：")
        assert all(item["button_text"] for item in body["listening_area"]["pair_choices"])
        assert set(body["speaker_names"]) == {item.role for item in result.scheme.channel_group.channels}
        assert set(body["point_names"]) == {item.receiver_id for item in result.scheme.receiver_set.points}
        assert {"flutter_groups", "cost_note"} <= set(body)
        assert {item["group"] for item in body["listening_area"]["pair_choices"]} <= {
            "primary_to_surrounding", "surrounding_to_surrounding"}
        assert all(band["verdict_text"] for band in body["reverberation"]["bands"])
        assert {part.split(";", 1)[0] for part in detail.headers["server-timing"].split(", ")} == {
            "load", "view", "json"}
        durations = [re.fullmatch(r"(load|view|json);dur=(\d+(?:\.\d+)?)", part)
                     for part in detail.headers["server-timing"].split(", ")]
        assert all(match is not None for match in durations)
        assert all(float(match.group(2)) >= 0 for match in durations if match is not None)
        assert durations[0] is not None and float(durations[0].group(2)) > 0
        assert client.get(f"/results/{run_id}").status_code == 200


def test_result_data_marks_standing(tmp_path: Path, result: SchemeResult,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aosr.gui.app.calculation_fingerprint", lambda **kwargs: result.program_fingerprint)
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        same = client.get(f"/api/results/{run_id}").json()
        assert same["fingerprint_text"] == result.physics_identity.split(":", 1)[1][:12]
        assert same["standing"] == "current"
        assert same["standing_text"] == "物理與評分設定都跟現在相同"
        assert "fingerprint_relation" not in same and "fingerprint_notice" not in same
        assert "rerun_url" not in same
        different = result.model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
        save_result(different, tmp_path / "results" / f"{run_id}{'.json'}")
        changed = client.get(f"/api/results/{run_id}").json()
        assert changed["standing"] == "needs_physics"
        assert "物理計算的程式或設定改過" in changed["standing_text"]
        assert changed["rerun_url"].endswith("/rerun")


def test_updated_server_blocks_rerun_and_warns_on_all_pages(
        tmp_path: Path, result: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"current": "calc-v1:" + "0" * 64}
    monkeypatch.setattr("aosr.gui.app.calculation_fingerprint", lambda **kwargs: state["current"])
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        other_id = "c" * 32
        save_result(result.model_copy(update={"scheme": result.scheme.model_copy(
            update={"scheme_id": "wall-2"})}), tmp_path / "results" / (other_id + ".json"))
        assert "server_notice" not in client.get("/api/results").json()
        assert "server_notice" not in client.get(f"/api/results/{run_id}").json()
        assert "server_notice" not in client.get(f"/api/compare/{run_id}/{other_id}").json()
        state["current"] = "calc-v1:" + "1" * 64
        notice = "程式已更新，網頁伺服器要重開才看得了結果（請助理重開）"
        listed = client.get("/api/results").json()
        assert listed["server_notice"] == notice
        for url in (f"/api/results/{run_id}", f"/api/compare/{run_id}/{other_id}"):
            response = client.get(url)
            assert response.status_code == 409
            assert response.json()["server_notice"] == notice
            assert "rerun_url" not in response.json()
            assert "rerun_urls" not in response.json()
        blocked = client.post(f"/api/results/{run_id}/rerun", json={})
        assert blocked.status_code == 409
        assert blocked.json()["error"] == notice


def test_rejected_result_returns_only_reason_and_rerun(tmp_path: Path,
                                                       result: SchemeResult,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        monkeypatch.setattr("aosr.gui.app.load_result", lambda *args, **kwargs:
                            (_ for _ in ()).throw(ValueError("舊評估器")))
        rejected = client.get(f"/api/results/{run_id}")
        assert rejected.status_code == 409
        assert rejected.json()["reason"] == "舊評估器"
        assert "frequency_responses" not in rejected.json()
        assert rejected.json()["rerun_url"].endswith("/rerun")
        # 不是舊格式的拒收不帶種類與白話，照舊只有原因。
        assert "reason_kind" not in rejected.json() and "reason_text" not in rejected.json()


@pytest.mark.parametrize(("version", "old"), [("aosr.scheme_result.v2", True),
                                              ("aosr.scheme_result.v1", True),
                                              ("aosr.scheme_result.v99", False),
                                              ("something-else", False)])
def test_old_format_rejection_says_so_in_plain_words(tmp_path: Path, result: SchemeResult,
                                                     version: str, old: bool) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        path = tmp_path / "results" / f"{run_id}.json"
        document = json.loads(path.read_text())
        document["schema_version"] = version
        path.write_text(json.dumps(document))
        rejected = client.get(f"/api/results/{run_id}")
    assert rejected.status_code == 409
    assert rejected.json()["reason"] and rejected.json()["rerun_url"].endswith("/rerun")
    # 只有比現在舊的結果版本才叫舊格式；較新的或認不得的不多說。
    if old:
        assert rejected.json()["reason_kind"] == "old_format"
        assert rejected.json()["reason_text"] == (
            "這份是舊格式的結果（程式更新前算的），要用現在的程式計算完整數據才看得到")
    else:
        assert "reason_kind" not in rejected.json() and "reason_text" not in rejected.json()


@pytest.mark.parametrize("saved_change", ["changed", "deleted"])
def test_rerun_uses_result_scheme_even_if_saved_scheme_changes(tmp_path: Path, result: SchemeResult,
                                          monkeypatch: pytest.MonkeyPatch,
                                          saved_change: str) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        saved = tmp_path / "schemes" / "wall-1.json"
        if saved_change == "deleted":
            saved.unlink()
        else:
            document = json.loads(saved.read_text())
            document["speakers"]["left"]["x"] += 0.1
            saved.write_text(json.dumps(document))
        called: list[Path] = []
        def fake_start(self: JobManager, path: Path, run_id: str, scheme_label: str) -> dict[str, object]:
            called.append(path)
            assert json.loads(path.read_text()) == result.scheme.model_dump(mode="json")
            assert path.parent.name == run_id
            return {"run_id": run_id, "status": "running"}
        monkeypatch.setattr("aosr.gui.jobs.JobManager._start", fake_start)
        response = client.post(f"/api/results/{run_id}/rerun", json={})
        assert response.status_code == 200
        assert RUN_ID.fullmatch(response.json()["run_id"])
        assert called == [tmp_path / "runs" / response.json()["run_id"] / "scheme.json"]


def test_bad_run_id_and_result_sorting(tmp_path: Path, result: SchemeResult) -> None:
    import os

    with _client(tmp_path) as client:
        first = _files(tmp_path, result)
        second = "c" * 32
        second_path = tmp_path / "results" / f"{second}.json"
        save_result(result, second_path)
        os.utime(second_path, (1, 1))
        assert [item["run_id"] for item in client.get("/api/results").json()["results"]] == [first, second]
        bad = client.get("/api/results/xyz")
        assert bad.status_code == 400 and "rerun_url" not in bad.json()


def test_rejected_validation_error_has_only_field_paths(tmp_path: Path,
                                                       result: SchemeResult) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        path = tmp_path / "results" / f"{run_id}.json"
        document = json.loads(path.read_text())
        document["schema_version"] = "aosr.scheme_result.v1"
        path.write_text(json.dumps(document))
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 409
        reason = response.json()["reason"]
        assert "結果檔格式是舊版" in reason and "schema_version" in reason
        assert "input_value" not in reason and "http" not in reason


def test_result_error_class_is_visible(tmp_path: Path, result: SchemeResult,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path, raise_server_exceptions=False) as client:
        run_id = _files(tmp_path, result)
        monkeypatch.setattr("aosr.gui.app.build_result_view", lambda *args, **kwargs:
                            (_ for _ in ()).throw(AssertionError()))
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 500
        assert "AssertionError" in response.json()["error"]


def test_zero_importance_unavailable_result_returns_page(tmp_path: Path, result: SchemeResult,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.scoring.contract import EvaluationState, QualityCategory, ReasonCode
    from aosr.scoring.receiver_set import ReceiverRole

    points = tuple(point.model_copy(update={"importance": 0.0})
                   if point.role is ReceiverRole.SURROUNDING else point
                   for point in result.scheme.receiver_set.points)
    receivers = result.scheme.receiver_set.model_copy(update={"points": points})
    scheme = result.scheme.model_copy(update={"receiver_set": receivers})
    evaluations = tuple(item.model_copy(update={"state": EvaluationState.UNAVAILABLE,
                                         "payload": None,
                                         "reason_codes": (ReasonCode.ZERO_TOTAL_IMPORTANCE,)})
                        if item.category in (QualityCategory.LISTENING_AREA_STABILITY,
                                             QualityCategory.REFLECTIONS_AND_ECHO) else item
                        for item in result.candidate.evaluations)
    candidate = result.candidate.model_copy(update={"evaluations": evaluations})
    altered = result.model_copy(update={"scheme": scheme, "candidate": candidate})
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        monkeypatch.setattr("aosr.gui.app.load_result", lambda *args, **kwargs: LoadedResult(
            altered, ResultStanding.CURRENT, altered.candidate))
        response = client.get(f"/api/results/{run_id}")
        assert response.status_code == 200
        assert response.json()["listening_area"]["state"] == "unavailable"
        assert response.json()["reflections"][0]["state"] == "unavailable"


def test_snapshot_job_keeps_scheme_in_its_run_directory(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    manager = JobManager(tmp_path, ("unused",), "a" * 40, tmp_path / "capabilities.toml")
    seen: list[Path] = []
    def fake_start(self: JobManager, path: Path, run_id: str, scheme_label: str) -> dict[str, object]:
        seen.append(path)
        assert path.parent.name == run_id
        return {"run_id": run_id}
    monkeypatch.setattr(JobManager, "_start", fake_start)
    state = manager.start_snapshot('{"scheme_id":"original"}', "original")
    assert seen == [tmp_path / "runs" / str(state["run_id"]) / "scheme.json"]
    assert json.loads(seen[0].read_text()) == {"scheme_id": "original"}


@pytest.mark.parametrize("scheme_id", ["../../results/" + "9" * 32, "<absolute>", "../x"])
def test_rerun_snapshot_ignores_tampered_scheme_id(tmp_path: Path, result: SchemeResult,
                                                   monkeypatch: pytest.MonkeyPatch, scheme_id: str) -> None:
    """結果檔裡的方案代號被動過（../、絕對路徑）：快照照樣只寫在新計算代號自己的目錄，資料夾外一個檔都不多。"""
    seen: list[Path] = []
    def fake_start(self: JobManager, path: Path, run_id: str, scheme_label: str) -> dict[str, object]:
        seen.append(path)
        return {"run_id": run_id, "status": "running"}
    monkeypatch.setattr(JobManager, "_start", fake_start)
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        path = tmp_path / "results" / f"{run_id}.json"
        document = json.loads(path.read_text())
        # 絕對路徑那一例指到這一題暫存根旁邊（資料夾外、但仍在 pytest 的暫存區），不碰真環境。
        outside = tmp_path.parent / f"outside-{tmp_path.name}"
        document["scheme"]["scheme_id"] = str(outside) if scheme_id == "<absolute>" else scheme_id
        path.write_text(json.dumps(document))
        before = {item for item in tmp_path.parent.rglob("*") if tmp_path not in item.parents and item != tmp_path}
        response = client.post(f"/api/results/{run_id}/rerun", json={})
        after = {item for item in tmp_path.parent.rglob("*") if tmp_path not in item.parents and item != tmp_path}
    assert after == before
    assert not (tmp_path.parent / f"outside-{tmp_path.name}.json").exists()
    if response.status_code == 200:
        assert seen and seen[0].parent.parent == tmp_path / "runs" and seen[0].name == "scheme.json"


def test_rerun_route_is_wired_to_result_snapshot(tmp_path: Path) -> None:
    import inspect

    source = inspect.getsource(GuiHandlers.rerun_result)
    assert 'document["scheme"]' in source and "start_snapshot" in source
    assert "_read_scheme(" not in source
    assert tmp_path.is_dir()


def test_result_paths_use_modification_time(tmp_path: Path) -> None:
    import os

    results = tmp_path / "results"
    results.mkdir()
    newer = results / f"{'a' * 32}.json"
    older = results / f"{'f' * 32}.json"
    newer.write_text("{}")
    older.write_text("{}")
    os.utime(older, (1, 1))
    assert _result_paths(tmp_path) == [newer, older]


def test_job_status_has_public_read_method(tmp_path: Path) -> None:
    manager = JobManager(tmp_path, ("unused",), "a" * 40, tmp_path / "capabilities.toml")
    run_id = "a" * 32
    (tmp_path / "runs" / f"{run_id}.json").write_text('{"scheme_id":"demo"}')
    assert manager.read_state(run_id)["scheme_id"] == "demo"


def test_rerun_state_shows_original_scheme_id_or_invalid_label(tmp_path: Path, result: SchemeResult,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """快照檔名固定成 scheme.json 之後，狀態裡記的方案代號照樣是原本的代號；被動過的代號只記「代號無效」。"""
    labels: list[str] = []
    def fake_start(self: JobManager, path: Path, run_id: str, scheme_label: str) -> dict[str, object]:
        labels.append(scheme_label)
        return {"run_id": run_id, "status": "running"}
    monkeypatch.setattr(JobManager, "_start", fake_start)
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        assert client.post(f"/api/results/{run_id}/rerun", json={}).status_code == 200
        path = tmp_path / "results" / f"{run_id}.json"
        document = json.loads(path.read_text())
        document["scheme"]["scheme_id"] = "../x"
        path.write_text(json.dumps(document))
        assert client.post(f"/api/results/{run_id}/rerun", json={}).status_code == 200
    assert labels == [result.scheme.scheme_id, "（代號無效）"]


def test_rerun_problems_keep_one_per_line() -> None:
    from aosr.gui.app import STATIC
    assert "#rerun-state{white-space:pre-line}" in (STATIC / "style.css").read_text()



@pytest.mark.parametrize(("noted", "label", "baseline_for"), [
    ({"zone_baseline_for": "c" * 32}, "原牆計算", "c" * 32), ({}, "", ""), ({"zone_baseline_for": 7}, "", "")])
def test_a_baseline_row_says_which_design_run_it_was_made_for(tmp_path: Path, result: SchemeResult, noted: dict[str, object],
                                                              label: str, baseline_for: str) -> None:
    """原牆基準那一列帶出是替哪一跑設計算的（04 靠它對回母房）；不是基準、或紀錄寫壞的是空字串，不是 null。"""
    with _client(tmp_path) as client:
        run = tmp_path / "runs" / f"{_files(tmp_path, result)}.json"
        run.write_text(json.dumps(json.loads(run.read_text(encoding="utf-8")) | noted), encoding="utf-8")
        row, = client.get("/api/results").json()["results"]
    assert row["baseline_for"] == baseline_for and (row["calculation_label"] == "原牆計算") == bool(label)


def _slow_listing(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
    """清單解析卡在工作鎖裡面（真的持鎖那一段），等考卷放行；回傳「已卡住」與「放行」兩個旗號。"""
    entered, release = threading.Event(), threading.Event()
    original = ResultList.list

    def slow(self: ResultList, paths: list[Path], result_status: Callable[[str], ResultStatus],
             saved_scheme: SchemeLookup) -> list[ResultSummary]:
        entered.set()
        release.wait(20)
        return original(self, paths, result_status, saved_scheme)

    monkeypatch.setattr(ResultList, "list", slow)
    return entered, release


async def _loop_stays_free(tmp_path: Path, entered: threading.Event, release: threading.Event,
                           listing_route: str, waiting_routes: tuple[str, ...]) -> None:
    # 清單持鎖慢讀時，先送出要等同一把鎖的請求，再問不拿鎖的名稱表：名稱表要先回來，等鎖的請求要還沒回來。
    # 放一筆已結束的計算紀錄：計算清單要逐筆查狀態才會去拿鎖，資料夾空的時候它根本不拿。
    run_id = "d" * 32
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / f"{run_id}.json").write_text(json.dumps({
        "run_id": run_id, "scheme_id": "wall-1", "status": "done", "started_at": 0, "finished_at": 1,
        "pid": 0, "exit_code": 0, "result_path": str(tmp_path / "results" / f"{run_id}.json"),
        "stderr_path": str(tmp_path / "runs" / f"{run_id}.stderr")}))
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        listing = asyncio.create_task(client.get(listing_route))
        assert await asyncio.to_thread(entered.wait, 20)
        waiting = [asyncio.create_task(client.get(route)) for route in waiting_routes]
        await asyncio.sleep(0.05)
        labels = await client.get("/api/labels")
        pending = [not task.done() for task in (listing, *waiting)]
        release.set()
        assert labels.status_code == 200
        assert all(pending)
        assert (await listing).status_code == 200
        await asyncio.gather(*waiting)


@pytest.mark.parametrize("route", ["/api/results", "/api/archive"])
def test_result_lists_are_read_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  route: str) -> None:
    # #796：清單逐檔解析很慢時，別的請求照樣要回；解析卡在主迴圈上的話，名稱表要等清單讀完才回得來。
    entered, release = _slow_listing(monkeypatch)
    asyncio.run(_loop_stays_free(tmp_path, entered, release, route, ()))


@pytest.mark.parametrize("route", ["/api/runs", "/api/schemes", f"/api/runs/{'c' * 32}"])
def test_routes_waiting_on_the_job_lock_do_not_block_the_event_loop(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    # #796 審查：清單在執行緒裡持工作鎖慢讀時，首頁會反覆打的這幾條也要等同一把鎖；
    # 在主迴圈上等的話整個網頁跟著停，所以要在執行緒裡等。
    entered, release = _slow_listing(monkeypatch)
    asyncio.run(_loop_stays_free(tmp_path, entered, release, "/api/results", (route,)))


def test_result_api_returns_raw_reflection_level_db_matching_display_text(
        tmp_path: Path, result: SchemeResult) -> None:
    """4a 17：正式結果 API（/api/results/<id>）每條反射路徑都要帶未捨入的 level_db_raw，且跟顯示字一致。"""
    from aosr.gui.result_view import _fixed
    from aosr.scoring.contract import QualityCategory
    from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload

    payload = next(item.payload for item in result.candidate.evaluations
                   if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    stored = {(ch.speaker_id, ch.receiver_id): sorted(ch.reflections, key=lambda p: p.relative_direct_delay_s)
              for ch in payload.channels if ch.is_primary}
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        reply = client.get(f"/api/results/{run_id}")
        assert reply.status_code == 200, reply.text
        body = reply.json()
    checked = 0
    for channel in body["reflections"]:
        raw_paths = stored[(channel["speaker_id"], channel["receiver_id"])]
        for view_path, raw in zip(channel["paths"], raw_paths, strict=True):
            assert "level_db_raw" in view_path
            assert view_path["level_db_raw"] == raw.broadband_level_db
            if raw.broadband_level_db is not None:
                assert view_path["level_text"] == _fixed(view_path["level_db_raw"], 1, "dB")
                checked += 1
    assert checked > 0


# ---- #2261：結果頁、逐區結果與比較頁共用一份讀回；檢查類路由不佔主迴圈 ----

DESIGN, ORIGINAL_WALLS = "d" * 32, "e" * 32


def _moved_to(result: SchemeResult, scheme: Scheme) -> SchemeResult:
    """把控制組那一份換成另一份方案的結果：每一對的輸入照產品自己的寫法重排，聲場沿用（這裡不看數字對不對，只看讀幾次、答案一不一樣）。"""
    receivers = {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}
    pairs = tuple(pair.model_copy(update={"input_document": pair_input_document(
        scheme, scheme.speakers[pair.speaker_id], receivers[pair.receiver_id], pair.input_document["source_model"])})
        for pair in result.pairs)
    return result.model_copy(update={
        "scheme": scheme, "pairs": pairs, "candidate": CandidateEvaluation.model_validate_json(
            result.candidate.model_dump_json().replace(f'"{result.scheme.scheme_id}"', f'"{scheme.scheme_id}"'))})


@pytest.fixture(scope="module")
def zoned_pair(result: SchemeResult) -> tuple[SchemeResult, SchemeResult, Scheme]:
    """x 起點牆切兩區、只換一區的設計，產品推出來的原牆基準，和設計指的原方案。"""
    capabilities = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    original = result.scheme.model_copy(update={"scheme_id": "cache-original"})
    room, numbers = original.scene.room_m, original.scene.impedance_pa_s_per_m_by_wall
    assert numbers is not None
    zones: dict[str, tuple[WholeWallZone | RectangleZone, ...]] = {
        wall: (WholeWallZone(area="whole_wall", material=ConstantImpedance(impedance_pa_s_m=value)),) for wall, value in numbers.items()}
    zones["x0"] = tuple(RectangleZone(area="rectangle", id=name, u_m=u, v_m=(0.0, room.Lz), material=ConstantImpedance(impedance_pa_s_m=value))
                        for name, u, value in (("a", (0.0, room.Ly / 2), 950.0), ("b", (room.Ly / 2, room.Ly), numbers["x0"])))
    scene = original.scene.model_copy(update={"surface_zones_by_wall": zones, "impedance_pa_s_per_m_by_wall": None})
    design = Scheme.model_validate(original.model_copy(update={"scene": scene, "scheme_id": "cache-design"}).model_dump())
    walls = original_walls(original, design, capabilities=capabilities, directivity=directivity)
    settings = DesignSettings(scheme_id=design.scheme_id, original_scheme_id=original.scheme_id)
    return (_moved_to(result, design), _moved_to(result, derive_baseline(design, walls, settings=settings).scheme), original)


def _zoned_client(tmp_path: Path, pair: tuple[SchemeResult, SchemeResult, Scheme]) -> TestClient:
    design, baseline, original = pair
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
                                 startup_physics_identity=design.physics_identity))
    (tmp_path / "schemes" / f"{original.scheme_id}.json").write_text(original.model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / f"{design.scheme.scheme_id}.json").write_text(DesignSettings(
        scheme_id=design.scheme.scheme_id, original_scheme_id=original.scheme_id).model_dump_json(), encoding="utf-8")
    for run_id, item in ((DESIGN, design), (ORIGINAL_WALLS, baseline)):
        path = tmp_path / "results" / f"{run_id}.json"
        save_result(item, path)
        (tmp_path / "runs" / f"{run_id}.json").write_text(json.dumps({
            "run_id": run_id, "scheme_id": item.scheme.scheme_id, "status": "done", "started_at": 0, "finished_at": 1,
            "pid": 0, "exit_code": 0, "result_path": str(path), "stderr_path": str(path.with_suffix(".stderr"))}), encoding="utf-8")
    return TestClient(app, base_url="http://localhost")


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _counting(log: list[str], real: Callable[_P, _T]) -> Callable[_P, _T]:
    """照叫原本那一支；第一個參數是 results 資料夾裡的檔就記一筆代號。"""
    def counted(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        first = args[0]
        if isinstance(first, Path) and first.parent.name == "results":
            log.append(first.stem)
        return real(*args, **kwargs)
    return counted


def _count_loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """正式讀回（讀檔、重驗、重評）每跑一次記一筆。"""
    loads: list[str] = []
    monkeypatch.setattr("aosr.gui.app.load_result", _counting(loads, load_result))
    return loads


def _count_file_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """結果檔每被打開一次記一筆，不管是哪一支開的。"""
    reads: list[str] = []
    monkeypatch.setattr(io, "open", _counting(reads, io.open))
    return reads


def test_2261_result_zones_and_compare_pages_read_each_file_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoned_pair: tuple[SchemeResult, SchemeResult, Scheme]) -> None:
    routes = (f"/api/results/{DESIGN}", f"/api/results/{DESIGN}/zones", f"/api/results/{DESIGN}/scheme-note",
              f"/api/results/{ORIGINAL_WALLS}", f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}",
              f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}/brief",  # 比較頁的「改了哪裡」簡要版（#2263）也不另外讀檔
              f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}/export/summary")
    raw: dict[str, LoadedResult] = {}

    def remembering(real: Callable[_P, LoadedResult]) -> Callable[_P, LoadedResult]:
        def remember(*args: _P.args, **kwargs: _P.kwargs) -> LoadedResult:
            loaded = real(*args, **kwargs)
            raw[loaded.result.scheme.scheme_id] = loaded
            return loaded
        return remember

    loads: list[str] = []
    with monkeypatch.context() as counting:
        counting.setattr("aosr.gui.app.load_result", _counting(loads, remembering(load_result)))
        reads = _count_file_reads(counting)
        with _zoned_client(tmp_path / "shared", zoned_pair) as client:
            shared = [[client.get(route) for route in routes] for _round in range(2)]
    assert [item.status_code for item in shared[0]] == [200] * len(routes)
    zones = shared[0][1].json()
    assert zones["state"] == "done" and zones["improvement"] and zones["baseline_preview"], zones["state_text"]
    assert sorted(loads) == [DESIGN, ORIGINAL_WALLS]
    assert sorted(reads) == [DESIGN, ORIGINAL_WALLS]
    # 對照：同一套程式，只是打開過的一律不留，每一頁都重新凍、重新推；回的要逐位相同。讀檔重評每份只真的做一次（省時間）。
    by_run = {run_id: raw[item.scheme.scheme_id] for run_id, item in ((DESIGN, zoned_pair[0]), (ORIGINAL_WALLS, zoned_pair[1]))}
    opened: list[str] = []
    monkeypatch.setattr("aosr.gui.result_cache.ResultCache._keep", lambda *_unused: None)
    monkeypatch.setattr("aosr.gui.app.load_result", _counting(opened, lambda path, **_more: by_run[path.stem]))
    with _zoned_client(tmp_path / "fresh", zoned_pair) as client:
        for index, route in enumerate(routes):
            alone = client.get(route).content
            assert [again[index].content == alone for again in shared] == [True, True], route
    assert len(opened) > len(routes)


def test_the_result_list_is_led_by_the_note_and_folds_the_rest(tmp_path: Path, result: SchemeResult) -> None:
    """04 清單一筆一行：伺服器真的回的那一筆交給 app.js 自己那一支排。備註那一格就是看結果的連結（沒寫是「—」），名字與備註各一格；
    看結果、刪掉收在「···」，平常收著、打開一列就收掉另一列。擺位紀錄與救回刪掉的收在表底「紀錄與復原」，預設收著。"""
    with _client(tmp_path) as client:
        run_id, rows = _files(tmp_path, result), []
        for note in ("", "後牆加厚 <b>試</b>"):
            assert client.put(f"/api/results/{run_id}/note", json={"note": note}).status_code == 200
            rows += client.get("/api/results").json()["results"]
        html = client.get("/").text
    drawn = run_in_page(("app_shell.js", "finish_steps.js", "zone_frame.js", "app.js"), """
        const list = $("results-list"); list.append(...given.map(item => drawerRow(item)));
        const cells = [...list.children].map(row => [...row.children].map(cell => [cell.className, cell.textContent]));
        const links = list.querySelectorAll("a").map(node => [node.className, node.href, node.textContent]);
        const menus = list.querySelectorAll(".res-menu"), shut = () => menus.map(menu => Boolean(menu.hidden)), seen = [shut()];
        for (const more of list.querySelectorAll(".res-more")) { more.click(); seen.push(shut()); }
        return [cells, links, menus.map(menu => menu.children.map(node => node.textContent)), seen];
        """, rows, page="/?step=04", html="index.html")
    assert isinstance(drawn, list)
    cells, links, menus, seen = drawn
    when, url = rows[0]["finished_text"], f"/results/{run_id}"
    for row, note in zip(cells, ("—", "後牆加厚 <b>試</b>"), strict=True):
        assert [cell[0] for cell in row] == ["res-pick", "res-main", "res-note", "res-kind", "res-finished", "res-acts"]
        assert (row[1][1], row[2][1]) == (result.scheme.scheme_id, note) and row[4][1] in when
    assert links == [["res-open", url, "—"], ["", url, "看結果"], ["res-open", url, "後牆加厚 <b>試</b>"], ["", url, "看結果"]]
    assert menus == [["看結果", "刪掉"]] * 2
    assert seen == [[True, True], [False, True], [True, False]]
    table = html[html.index('<table id="results-table">'):].split("</thead>")[0]
    assert re.findall(r"<th[^>]*>([^<]*)</th>", table) == ["比較", "房間", "備註", "計算方式", "計算時間", ""]
    (attributes, past), = re.findall(r'(?s)<details id="results-past"([^>]*)>(.*?)<div class="results-put-away">', html)
    assert attributes == "" and past.startswith("<summary>紀錄與復原</summary>")
    assert all(f'id="{name}"' in past for name in ("results-searches", "results-archived"))


def test_the_compare_page_gets_its_vpr_line_without_reading_any_result_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoned_pair: tuple[SchemeResult, SchemeResult, Scheme]) -> None:
    """B 的結果頁判出 VPR 那一條警語（判準另有考卷，這裡直接給）：比較頁的回覆自己帶著同一句。頁面要的東西全部問兩輪，
    兩份結果檔各只打開一次（第二輪全由共用的那一份回，逐位相同）；頁面程式除了短備註，不准再去要整份結果。"""
    steel = zoned_pair[1].scheme.scheme_id
    line = result_caveat("vpr_low_frequency", ("低頻",), ("整句", "原因"), band="300")

    def judged(result: SchemeResult, *, quality_targets_path: Path) -> ResultView:
        view = build_result_view(result, quality_targets_path=quality_targets_path)
        return view.model_copy(update={"caveats": (*view.caveats, line)}) if result.scheme.scheme_id == steel else view

    compare = f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}"
    page = (compare, f"{compare}/brief", f"/api/results/{DESIGN}/note", f"/api/results/{ORIGINAL_WALLS}/note")
    with _zoned_client(tmp_path, zoned_pair) as client, monkeypatch.context() as counting:
        counting.setattr("aosr.gui.app.build_result_view", judged)
        reads = _count_file_reads(counting)
        rounds = [[client.get(route) for route in page] for _round in range(2)]
        assert [reply.status_code for reply in rounds[0]] == [200] * len(page), rounds[0][0].text[:300]
        assert sorted(reads) == [DESIGN, ORIGINAL_WALLS]
        told = [item["short"] for item in client.get(f"/api/results/{ORIGINAL_WALLS}").json()["caveats"] if item["code"] == "vpr_low_frequency"]
        assert sorted(reads) == [DESIGN, ORIGINAL_WALLS]
    assert [reply.content for reply in rounds[0]] == [reply.content for reply in rounds[1]]
    assert told == ["VPR 構造在 300 Hz 以下只能參考"] and rounds[0][0].json()["vpr_text"] == told[0]
    script = (STATIC / "compare.js").read_text(encoding="utf-8")
    assert re.findall(r"/api/results/[^`\"']*", script) == ["/api/results/${id}/note"]


def test_2261_zones_opened_first_still_share_one_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoned_pair: tuple[SchemeResult, SchemeResult, Scheme]) -> None:
    reads = _count_file_reads(monkeypatch)
    with _zoned_client(tmp_path, zoned_pair) as client:
        for route in (f"/api/results/{DESIGN}/zones", f"/api/results/{DESIGN}/zones", f"/api/results/{DESIGN}"):
            assert client.get(route).status_code == 200
    assert sorted(reads) == [DESIGN, ORIGINAL_WALLS]


def test_2261_zones_keep_refusing_a_result_whose_saved_scores_do_not_fit(
        tmp_path: Path, zoned_pair: tuple[SchemeResult, SchemeResult, Scheme]) -> None:
    """重評過得了、存下的評分包卻對不上現行格式：逐區那條照存檔讀，跟以前一樣講讀不出來，不因為共用讀回就變成讀得出。"""
    with _zoned_client(tmp_path, zoned_pair) as client:
        path = tmp_path / "results" / f"{DESIGN}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["candidate"]["schema_version"] = "aosr.candidate_evaluation.v0"
        path.write_text(json.dumps(document), encoding="utf-8")
        assert client.get(f"/api/results/{DESIGN}").status_code == 200
        reply = client.get(f"/api/results/{DESIGN}/zones")
    with pytest.raises(ValidationError) as refused:
        SchemeResult.model_validate_json(path.read_bytes())
    assert reply.status_code == 400 and reply.json()["error"] == f"分區附表讀不出來：{refused.value}"


def test_2261_a_replaced_deleted_or_broken_file_is_never_answered_from_memory(
        tmp_path: Path, result: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    loads = _count_loads(monkeypatch)
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        path, url = tmp_path / "results" / f"{run_id}.json", f"/api/results/{run_id}"
        first = client.get(url)
        assert client.get(url).content == first.content and len(loads) == 1
        # 換成同大小的另一份、修改時間也搬回原樣：一樣要認得出來。
        stat, text = path.stat(), path.read_text(encoding="utf-8")
        assert text.count('"scheme_id":"wall-1"') == 1
        other = text.replace('"scheme_id":"wall-1"', '"scheme_id":"wall-9"').replace('"candidate_id":"wall-1"', '"candidate_id":"wall-9"')
        path.write_text(other, encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns
        assert client.get(url).json()["scheme_id"] == "wall-9" and len(loads) == 2
        path.write_text("{", encoding="utf-8")
        for _again in range(2):
            assert client.get(url).status_code == 409
        path.unlink()
        assert client.get(url).status_code == 404
        path.write_text(text, encoding="utf-8")
        assert client.get(url).content == first.content


def test_2261_a_changed_scoring_registry_is_scored_again(
        tmp_path: Path, result: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = tmp_path / "quality_targets.toml"
    registry.write_bytes(config_path("quality_targets.toml").read_bytes())
    monkeypatch.setattr("aosr.gui.app.config_path", lambda name: registry if name == registry.name else config_path(name))
    loads = _count_loads(monkeypatch)
    with _client(tmp_path) as client:
        url = f"/api/results/{_files(tmp_path, result)}"
        before = client.get(url).json()
        assert client.get(url).json() == before and len(loads) == 1
        assert before["standing"] == "current"
        text = registry.read_text(encoding="utf-8")
        weight = 'name = "wide_dip_rms_low_db"\nvalue = 2.5\n'
        assert text.count(weight) == 2  # 兩種用途各一份
        registry.write_text(text.replace(weight, weight.replace("2.5", "3.5")), encoding="utf-8")
        after = client.get(url).json()
        assert after["standing"] != "current" and len(loads) == 2
        registry.write_text(text, encoding="utf-8")
        assert client.get(url).json() == before


def _loaded(result: SchemeResult) -> LoadedResult:
    return LoadedResult(result, ResultStanding.CURRENT, result.candidate)


def _editable(root: object) -> list[str]:
    """整棵走一遍，列出可以就地改的東西：一般的對照表、清單、集合，或沒有凍住的模型。"""
    from aosr.gui.result_cache import FrozenDict, FrozenList

    found: list[str] = []
    waiting: list[tuple[str, object]] = [("", root)]
    while waiting:
        where, value = waiting.pop()
        if isinstance(value, BaseModel):
            if not value.model_config.get("frozen"):
                found.append(f"{where}：{type(value).__name__}")
            waiting += [(f"{where}.{name}", item) for name, item in value.__dict__.items()]
        elif is_dataclass(value) and not isinstance(value, type):
            if not getattr(type(value), "__dataclass_params__").frozen:
                found.append(f"{where}：{type(value).__name__}")
            waiting += [(f"{where}.{item.name}", getattr(value, item.name)) for item in fields(value)]
        elif isinstance(value, FrozenDict):
            waiting += [(f"{where}[{key}]", item) for key, item in value.items()]
        elif isinstance(value, tuple | frozenset | FrozenList):
            waiting += [(f"{where}[]", item) for item in value]
        elif not isinstance(value, str | float | int | date | None):
            found.append(f"{where}：{type(value).__name__}")
    return found


def test_2261_shared_results_cannot_be_edited_in_place(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.gui.result_cache import ResultCache

    path = tmp_path / "one.json"
    save_result(result, path)
    cache = ResultCache()
    opened = cache.open(path, config_path("quality_targets.toml"), lambda source, _targets: _loaded(
        SchemeResult.model_validate_json(source.read_bytes())))
    shared, view = opened.loaded.result, opened.view(build_result_view)
    assert shared == result and shared.model_dump_json() == result.model_dump_json()
    assert opened.saved() == result
    document = shared.pairs[0].input_document
    edits: tuple[Callable[[], object], ...] = (
        lambda: document.update(room={}), lambda: document.pop("room_m"), lambda: document.__setitem__("room_m", 1),
        view.labels.clear, view.frequency_plot_data.popitem)
    for edit in edits:
        with pytest.raises(TypeError, match="不能就地改"):
            edit()
    # 要改的人自己複製一份：複製出來的是一般的對照表，改了也不影響大家那一份。
    mine = copy.deepcopy(document)
    mine["room_m"] = None
    assert type(mine) is dict and shared.pairs[0].input_document == result.pairs[0].input_document
    assert type(result.pairs[0].input_document) is dict  # 交進來的那一份沒有被動到
    assert _editable(opened.loaded) == [] and _editable(view) == []  # 日後多了哪一格可以就地改，這裡會點名


def test_2261_the_cache_is_bounded_and_drops_the_old_version_of_a_file(tmp_path: Path, result: SchemeResult) -> None:
    from aosr.gui.result_cache import ResultCache

    targets, loads = config_path("quality_targets.toml"), []

    def load(path: Path, _targets: Path) -> LoadedResult:
        loads.append(path.stem)
        return _loaded(result)

    paths = [tmp_path / f"{name}.json" for name in "abc"]
    for path in paths:
        path.write_text(path.stem, encoding="utf-8")
    cache = ResultCache(capacity=2)
    first, second, third = paths
    cache.open(first, targets, load), cache.open(second, targets, load), cache.open(first, targets, load)
    cache.open(third, targets, load)  # 擠掉最久沒用的 b，剛用過的 a 還在
    assert len(cache) == 2 and cache.ready(first, targets) is not None and cache.ready(second, targets) is None
    assert loads == ["a", "b", "c"]
    for version in range(5):
        third.write_text(f"{version}" * (version + 2), encoding="utf-8")
        cache.open(third, targets, load)
    assert len(cache) == 2 and cache.ready(first, targets) is not None  # 同一個檔換版不佔別人的格子

    def rewritten_while_reading(path: Path, _targets: Path) -> LoadedResult:
        path.write_text("換過了，長度也不同", encoding="utf-8")
        return _loaded(result)

    cache.open(second, targets, rewritten_while_reading)
    assert cache.ready(second, targets) is None  # 讀到一半被換掉的不留
    with pytest.raises(ValueError, match="正整數"):
        ResultCache(capacity=0)


def test_2261_simultaneous_requests_share_one_read_and_other_files_do_not_wait(
        tmp_path: Path, result: SchemeResult) -> None:
    from aosr.gui.result_cache import ResultCache

    targets, cache, loads = config_path("quality_targets.toml"), ResultCache(), []
    slow, other = tmp_path / "slow.json", tmp_path / "other.json"
    slow.write_text("1", encoding="utf-8"), other.write_text("2", encoding="utf-8")
    entered, release = threading.Event(), threading.Event()

    def load(path: Path, _targets: Path) -> LoadedResult:
        loads.append(path.stem)
        if path == slow:
            entered.set()
            assert release.wait(20)
        return _loaded(result)

    with ThreadPoolExecutor(6) as pool:
        waiting = [pool.submit(cache.open, slow, targets, load) for _ in range(4)]
        assert entered.wait(20)
        asked = pool.submit(cache.ready, slow, targets)  # 只問有沒有現成的：正在讀就等它
        assert pool.submit(cache.open, other, targets, load).result(10).loaded.result == result
        assert not any(item.done() for item in waiting)
        release.set()
        opened = {id(item.result(20)) for item in waiting} | {id(asked.result(20))}
    assert len(opened) == 1 and sorted(loads) == ["other", "slow"]

    def refuse(path: Path, _targets: Path) -> LoadedResult:
        loads.append("refused")
        raise ValueError("拒收")

    slow.write_text("333", encoding="utf-8")
    for _again in range(2):  # 拒收不留：每次都重讀、每次都照講原因，也不會卡住後來的人
        with pytest.raises(ValueError, match="拒收"):
            cache.open(slow, targets, refuse)
    assert loads.count("refused") == 2


@pytest.mark.parametrize(("blocked", "method", "route"), [
    ("aosr.gui.app.input_preview", "POST", "/api/input-preview"),
    ("aosr.gui.app.edit_input", "POST", "/api/input-edit"),
    ("aosr.gui.app.web_scheme_problems", "POST", "/api/validate"),
    ("aosr.gui.app.web_scheme_problems", "POST", "/api/plan"),
    ("aosr.gui.app.web_scheme_problems", "PUT", "/api/schemes/wall-1"),
    ("aosr.gui.app.calculation_fingerprint", "GET", f"/api/results/{'f' * 32}"),
    ("aosr.gui.app.calculation_fingerprint", "GET", f"/api/results/{'f' * 32}/zones"),
    ("aosr.gui.app.calculation_fingerprint", "GET", f"/api/compare/{'e' * 32}/{'f' * 32}"),
])
def test_2261_checks_and_previews_do_not_hold_up_other_requests(
        tmp_path: Path, result: SchemeResult, monkeypatch: pytest.MonkeyPatch, blocked: str, method: str, route: str) -> None:
    """檢查算到一半卡住：名稱表照樣先回來。修前整段在主迴圈上算，名稱表要等它算完。"""
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, startup_fingerprint="calc-v1:" + "0" * 64))
    entered, release = threading.Event(), threading.Event()

    def slow(*_args: object, **_kwargs: object) -> object:
        entered.set()
        release.wait(20)
        raise ValueError("考卷只看有沒有佔住主迴圈")

    monkeypatch.setattr(blocked, slow)
    scheme = result.scheme.model_dump(mode="json")
    body = {"scheme": scheme, "action": "shortcut", "value": "listening"} if route.endswith("input-edit") else scheme

    async def ask() -> bool:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://localhost") as client:
            checking = asyncio.create_task(client.request(method, route, json=body if method != "GET" else None))
            assert await asyncio.to_thread(entered.wait, 20)
            labels = await client.get("/api/labels")
            answered_first = not checking.done()
            release.set()
            await checking
            return labels.status_code == 200 and answered_first

    assert asyncio.run(ask())


_HALF_LOADED = """
import sys, threading
from pathlib import Path
from aosr.config.paths import config_path
from aosr.gui import app as gui
from aosr.gui.gradient_resumable import program_now

handlers = gui.GuiHandlers(gui.GuiSettings(engine_commit="a" * 40, data_dir=Path(sys.argv[1])))
half, weighed = threading.Event(), threading.Event()

class Half:
    def find_spec(self, name, path=None, target=None):
        if name.startswith("jax."):
            sys.meta_path.remove(self)
            half.set()
            weighed.wait(1)

def first_read(*_args, **_more):
    import jax.numpy

assert "jax" not in sys.modules
sys.meta_path.insert(0, Half())
gui.load_result = first_read
reading = threading.Thread(target=handlers._load_result, args=(Path("a.json"), Path("b.toml")))
reading.start()
assert half.wait(60)
found = program_now(config_path("capabilities.toml"))
weighed.set()
reading.join()
print("量到了" if found is not None else "量不出來")
"""


def test_2261_opening_a_result_first_does_not_make_the_program_look_like_it_is_changing(tmp_path: Path) -> None:
    """伺服器剛開、第一次讀回結果正在載入計算函式庫（JAX）：同一刻去量程式身分的（工作清單、最佳化材料那一頁）等它載完，
    不會看到載到一半的樣子，就跟使用者說「程式正在更新」。要一個還沒載過 JAX 的行程，所以另開一支。"""
    ran = subprocess.run([sys.executable, "-c", _HALF_LOADED, str(tmp_path)], capture_output=True, text=True, timeout=120, check=True)
    assert ran.stdout.strip() == "量到了", ran.stderr


# ---- #2263：看得懂的方案名、短備註與顯示平滑 ----

def test_list_and_detail_show_a_readable_name_beside_the_untouched_code(tmp_path: Path, result: SchemeResult) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, renamed(result, "wall-1-search-0123abcd-3"))
        row, = client.get("/api/results").json()["results"]
        detail = client.get(f"/api/results/{run_id}").json()
    for data in (row, detail):
        assert data["scheme_id"] == "wall-1-search-0123abcd-3"
        assert data.get("display_name") == "wall-1｜最佳化後・第 3 版"


def test_a_short_note_is_kept_beside_the_result_and_shows_up_at_once(tmp_path: Path, result: SchemeResult) -> None:
    """寫了馬上在清單看得到；結果檔與方案檔一個位元組都不動；存空的就是拿掉。"""
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        url = f"/api/results/{run_id}/note"
        kept = [tmp_path / "results" / f"{run_id}.json", tmp_path / "schemes" / "wall-1.json", tmp_path / "runs" / f"{run_id}.json"]
        before = [path.read_bytes() for path in kept]
        first = client.get(url)
        assert first.status_code == 200 and first.json()["note"] == ""
        assert client.get("/api/results").json()["results"][0]["note"] == ""
        saved = client.put(url, json={"note": "  玻璃棉\n加厚 <b>&\"引號\"</b> 🎧 "})
        assert saved.status_code == 200
        text = '玻璃棉 加厚 <b>&"引號"</b> 🎧'
        assert saved.json()["note"] == client.get(url).json()["note"] == text
        row, = client.get("/api/results").json()["results"]
        assert row["note"] == text and row["finished_text"] == saved.json()["finished_text"]
        assert client.put(url, json={"note": " \t\n "}).json()["note"] == ""
        assert client.get("/api/results").json()["results"][0]["note"] == ""
        assert [path.read_bytes() for path in kept] == before
        assert [path.name for path in (tmp_path / "run-notes").iterdir()] == []


def test_notes_change_at_once_while_the_results_themselves_come_from_memory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoned_pair: tuple[SchemeResult, SchemeResult, Scheme]) -> None:
    """共用讀回（#2261）留著兩份時寫、改、刪短備註、拿頻響去平滑（#2263）：清單、結果頁與比較頁問到的都是剛寫的那一句，
    共用的那一份沒被平滑過的曲線蓋掉，結果檔一次都不重讀。"""
    pages = (f"/api/results/{DESIGN}", f"/api/results/{DESIGN}/zones", f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}",
             f"/api/compare/{DESIGN}/{ORIGINAL_WALLS}/brief")
    loads = _count_loads(monkeypatch)
    with _zoned_client(tmp_path, zoned_pair) as client:
        before = [client.get(page).content for page in pages]
        client.get("/api/results")  # 清單自己的摘要也先留好
        frequencies, *curves = json.loads(before[0])["frequency_plot_data"]["left"]
        reads = _count_file_reads(monkeypatch)
        for design, walls in (("加厚玻璃棉", ""), ("加厚玻璃棉", "原牆對照"), ("改成 10 公分", "原牆對照"), ("", "原牆對照"), ("", "")):
            for run_id, text in ((DESIGN, design), (ORIGINAL_WALLS, walls)):
                assert client.put(f"/api/results/{run_id}/note", json={"note": text}).json()["note"] == text
            assert {row["run_id"]: row["note"] for row in client.get("/api/results").json()["results"]} == {
                DESIGN: design, ORIGINAL_WALLS: walls}
            assert [client.get(f"/api/results/{run_id}/note").json()["note"] for run_id in (DESIGN, ORIGINAL_WALLS)] == [design, walls]
            assert _smoothed(client, "1/6", frequencies, *curves) != curves
            assert [client.get(page).content for page in pages] == before
    assert sorted(loads) == [DESIGN, ORIGINAL_WALLS] and reads == []


def test_a_bad_note_is_refused_with_a_reason_and_keeps_the_old_one(tmp_path: Path, result: SchemeResult) -> None:
    with _client(tmp_path) as client:
        run_id = _files(tmp_path, result)
        url = f"/api/results/{run_id}/note"
        assert client.put(url, json={"note": "舊的"}).status_code == 200
        for body in ({"note": "長" * 61}, {"note": 7}, {"note": None}, {}, {"note": "x", "scheme_id": "y"}, ["x"]):
            answer = client.put(url, json=body)
            assert answer.status_code == 400 and re.match(r"備註", answer.json()["error"]), body
        assert client.get(url).json()["note"] == "舊的"
        # 控制字元、會倒轉字序的格式字元、半個代理字元：收掉，不讓整張清單壞掉。
        odd = client.put(url, content=b'{"note": "a\\u0000b\\u202ec\\ud800d"}', headers={"Content-Type": "application/json"})
        assert odd.status_code == 200 and odd.json()["note"] == "a bcd"
        assert client.put(url, json={"note": "長" * 60}).json()["note"] == "長" * 60
        # 沒有這一份結果、代號不是計算代號：不留下檔案。
        assert client.put(f"/api/results/{'f' * 32}/note", json={"note": "x"}).status_code == 404
        assert client.put("/api/results/..%2F..%2Fschemes%2Fwall-1/note", json={"note": "x"}).status_code in {400, 404}
        assert [path.name for path in (tmp_path / "run-notes").iterdir()] == [f"{run_id}.json"]
        # 側檔壞掉：清單照樣打得開，當成沒有備註，重寫一次就好。
        (tmp_path / "run-notes" / f"{run_id}.json").write_bytes(b"\xff{")
        assert client.get("/api/results").json()["results"][0]["note"] == ""
        assert client.put(url, json={"note": "新的"}).json()["note"] == "新的"


def _smoothed(client: TestClient, width: str, frequencies: list[float], *curves: list[float | None]) -> list[list[float | None]]:
    answer = client.post("/api/frequency-smoothing", json={"width": width, "frequencies_hz": frequencies, "curves": list(curves)})
    assert answer.status_code == 200, answer.text
    found: list[list[float | None]] = answer.json()["curves"]
    return found


@pytest.mark.parametrize(("width", "octave"), [("1/24", 1 / 24), ("1/12", 1 / 12), ("1/6", 1 / 6), ("1/3", 1 / 3)])
def test_the_drawn_smoothing_is_the_scoring_one(tmp_path: Path, width: str, octave: float) -> None:
    """圖上的平滑逐點等於計分那一支算的（能量域、對數頻率）；併軸時別條線才有的頻率空著，不參加平均。"""
    import numpy as np
    from aosr.scoring.timbre import _smooth_energy

    rng = np.random.default_rng(2263)
    frequencies = [float(value) for value in 20.0 * 2.0 ** (np.arange(480) / 48.0)]
    levels = [float(value) for value in -40.0 + 12.0 * rng.standard_normal(480)]
    expected = 10.0 * np.log10(_smooth_energy(np.log2(np.asarray(frequencies)), 10.0 ** (np.asarray(levels) / 10.0), octave))
    flat: list[float | None] = [-31.5] * 480
    with _client(tmp_path) as client:
        smoothed, same = _smoothed(client, width, frequencies, list(levels), flat)
        assert np.allclose(np.asarray(smoothed, dtype=float), expected, rtol=0, atol=1e-9)
        assert np.allclose(np.asarray(same, dtype=float), -31.5, rtol=0, atol=1e-9)
        # 兩條線併軸：每隔一點才有自己的取樣。
        sparse: list[float | None] = [value if index % 2 == 0 else None for index, value in enumerate(levels)]
        merged, = _smoothed(client, width, frequencies, sparse)
        own, = _smoothed(client, width, frequencies[::2], list(levels[::2]))
        assert merged[::2] == own and set(merged[1::2]) == {None}
        assert _smoothed(client, width, frequencies[:3], [None, None, None]) == [[None, None, None]]
    assert max(value for value in smoothed[1:-1] if value is not None) < max(levels)  # 真的有變平


@pytest.mark.parametrize("changed", [
    {"width": ""}, {"width": "1/2"}, {"width": 0.5}, {"frequencies_hz": [100, 50, 200]}, {"frequencies_hz": [0, 50, 200]},
    {"frequencies_hz": [50, None, 200]}, {"curves": [[1, 2]]}, {"curves": [[1, 2, "3"]]}, {"curves": [[1, 2, True]]},
    {"curves": 7}, {"curves": [[0, 0, 1e300]]}, {"extra": 1}])
def test_a_bad_smoothing_request_is_refused_in_plain_words(tmp_path: Path, changed: dict[str, object]) -> None:
    with _client(tmp_path) as client:
        body = {"width": "1/6", "frequencies_hz": [50, 100, 200], "curves": [[1, 2, 3]]} | changed
        answer = client.post("/api/frequency-smoothing", json=body)
        assert answer.status_code == 400 and answer.json()["error"].startswith("平滑")
