"""結果清單、讀回拒收與同方案重算的端點考卷。"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.testclient import TestClient

from tests.engine._gui_cache import gui_startup_identity_memo
from aosr.gui.app import RUN_ID, GuiHandlers, GuiSettings, _result_paths, create_app
from aosr.gui.jobs import JobManager, ResultStatus
from aosr.gui.result_list import ResultList, ResultSummary, SchemeLookup
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.evaluation import LoadedResult, ResultStanding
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


def renamed(result: SchemeResult, scheme_id: str) -> SchemeResult:
    """同一份結果換一個代號：方案、候選與每一類評估記的都要一起換，不然讀回核對會擋。"""
    return SchemeResult.model_validate_json(result.model_dump_json().replace(f'"{result.scheme.scheme_id}"', f'"{scheme_id}"'))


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
