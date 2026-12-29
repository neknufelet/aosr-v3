"""第三階段搜尋自動準備替身並接續開跑（#1742）：伺服器端接續、版本檢查、失敗／停止、重開中斷、已有替身直開。

開服務那一層換成假的（``FakeLauncher``）；方案與材料全是考卷自編，不讀真實房間資料。"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import cast

import httpx
from pydantic import BaseModel
import pytest

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.surrogate_files import (
    EXIT_FAILED, EXIT_INSTALLED, EXIT_NOT_USABLE, EXIT_STOPPED as BUILD_STOPPED, PROGRESS_FILE, RESULT_FILE,
    SurrogateProgress, SurrogateResult, Verdict,
)
from aosr.gui import gradient_exec
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PendingPrepare
from aosr.gui.material_editor import user_library_path
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX, SurrogateBuilds
from aosr.gui.surrogate_slots import SLOTS_DIR
from aosr.gui.zone_design import write_design
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_gradient_browser import REFUSED, _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _design, _finish, _jobs, _place_surrogate
from tests.engine.test_material_gradient_library import _optimizable

ASCII_TOKEN = re.compile(r"[A-Za-z_]{3,}|/tmp/|/home/|\\")


def _finish_build(data_dir: Path, launcher: FakeLauncher, build_id: str, *, exit_code: int,
                  verdict: Verdict | None = None, vanished: bool = False, log: str = "最後一行紀錄\n") -> None:
    unit = f"{BUILD_UNIT_PREFIX}{build_id}"
    build_dir = data_dir / SLOTS_DIR / "builds" / build_id
    work = build_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    (build_dir / "steps" / "0.log").write_text(log, encoding="utf-8")
    if verdict is not None:
        result = SurrogateResult(
            verdict=verdict, message="結果訊息", stop_reason="殘差達標", full_solves=32, rank=48,
            build_seconds=10.0, validation_seconds=5.0, within_contract=verdict == "installed", finished_at=time.time(),
        )
        (work / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    if not vanished:
        gradient_exec.write_exit(build_dir / "steps" / "0.exit.json",
                                 gradient_exec.StepExit(exit_code=exit_code, error=None, finished_at=time.time()))
    launcher.active.discard(unit)


def test_finish_build_records_exit_before_launcher_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """假服務不在時必須已寫好這一步的離開碼。"""
    launcher = FakeLauncher()
    build_id = "example"
    unit = f"{BUILD_UNIT_PREFIX}{build_id}"
    launcher.active.add(unit)
    exit_path = tmp_path / SLOTS_DIR / "builds" / build_id / "steps" / "0.exit.json"
    exit_path.parent.mkdir(parents=True)
    write_exit = gradient_exec.write_exit

    def record_exit(path: Path, step: gradient_exec.StepExit) -> None:
        assert launcher.is_active(unit), "服務已消失，伺服器可能把失敗誤判成中斷"
        write_exit(path, step)

    monkeypatch.setattr(gradient_exec, "write_exit", record_exit)
    _finish_build(tmp_path, launcher, build_id, exit_code=EXIT_FAILED)
    assert exit_path.is_file()
    assert not launcher.is_active(unit)


def _prepare(data_dir: Path, launcher: FakeLauncher, *, poll_interval: float = 0.05) -> GradientPrepare:
    jobs = _jobs(data_dir, launcher)
    builds = SurrogateBuilds(jobs)
    return GradientPrepare(jobs, builds, poll_interval=poll_interval)


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("等待伺服器自動接續逾時")


def test_prepare_builds_surrogate_and_auto_starts_search_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """沒有替身時先建替身；建好放進格子後伺服器背景自動接續開跑一次，不重複開。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher)
    commit_waiting = threading.Event()
    release_commit = threading.Event()
    original_commit = prep._commit_after_launch

    def hold_commit(target_build_id: str, updated: PendingPrepare, *, claimed: bool) -> None:
        commit_waiting.set()
        release_commit.wait()
        original_commit(target_build_id, updated, claimed=claimed)

    monkeypatch.setattr(prep, "_commit_after_launch", hold_commit)
    try:
        started = prep.start(NAME, GradientRequest(max_steps=42), max_full_solves=1200)
        assert started["preparing"] is True
        build = cast(Record, started["build"])
        build_id = str(build["build_id"])
        assert len(launcher.launched) == 1
        unit, argv, _, _ = launcher.launched[0]
        assert unit == f"{BUILD_UNIT_PREFIX}{build_id}"
        assert "--replace" not in argv
        assert argv[argv.index("--max-full-solves") + 1] == "1200"

        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: len(launcher.launched) == 2)
        _wait_until(commit_waiting.is_set)
        search_unit, search_argv, _, _ = launcher.launched[1]
        assert "surrogate" not in search_unit
        assert search_argv[search_argv.index("--max-steps") + 1] == "42"

        pending = cast(Record, prep.status()["prepare"])
        assert pending["state"] == "preparing" and pending["job_id"] is None
        release_commit.set()
        _wait_until(lambda: cast(Record, prep.status()["prepare"])["state"] == "started")
        status = cast(Record, prep.status()["prepare"])
        assert status["state"] == "started" and isinstance(status["job_id"], str)
        assert prep.advance() is False
        assert len(launcher.launched) == 2
    finally:
        release_commit.set()
        prep.close()


def test_prepare_does_not_auto_start_when_input_version_changed(tmp_path: Path) -> None:
    """準備期間方案、設計設定或材料庫改過：建好也不自動開跑，回指定白話訊息。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
        write_design(data_dir, _design({"x0": {"r0_c0": "search", "r1_c1": "keep_original"},
                                        "ceiling": {"r0_c1": "keep_original"}}), scheme)
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        prep.advance()
        assert len(launcher.launched) == 1
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "stale"
        assert view["message"] == "準備好了，但方案在準備時改過，看過再按一次"
    finally:
        prep.close()


@pytest.mark.parametrize(("kind", "exit_code", "verdict", "vanished"), [
    ("failed", EXIT_FAILED, None, False),
    ("not_validated", EXIT_NOT_USABLE, "not_validated", False),
    ("gate_refused", EXIT_NOT_USABLE, "gate_refused", False),
    ("stopped", BUILD_STOPPED, None, False),
    ("interrupted", 0, None, True),
])
def test_prepare_does_not_auto_start_when_build_fails_or_stops(
        tmp_path: Path, kind: str, exit_code: int, verdict: Verdict | None, vanished: bool) -> None:
    """建替身失敗、驗不過、閘門不收、被停掉或中斷都不接續開跑，訊息為純白話繁中、無路徑或英文代號。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        if kind == "stopped":
            prep.stop(build_id)
            assert launcher.stopped == [f"{BUILD_UNIT_PREFIX}{build_id}"]
        _finish_build(data_dir, launcher, build_id, exit_code=exit_code, verdict=verdict, vanished=vanished)
        prep.advance()
        assert len(launcher.launched) == 1
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "failed" and view["build_state"] == kind
        message = str(view["message"])
        assert message and not ASCII_TOKEN.search(message), message
    finally:
        prep.close()


def test_prepare_after_server_restart_reports_interrupted_and_never_auto_starts(tmp_path: Path) -> None:
    """伺服器重開後，上次待接續那一筆照實講「上次準備到一半被中斷」，建好也不自己開跑。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    first = _prepare(data_dir, launcher, poll_interval=10.0)
    started = first.start(NAME, GradientRequest())
    build_id = str(cast(Record, started["build"])["build_id"])
    first.close()

    restarted = _prepare(data_dir, launcher, poll_interval=0.05)
    try:
        view = cast(Record, restarted.status()["prepare"])
        assert view["state"] == "interrupted"
        assert "上次準備到一半被中斷" in str(view["message"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        restarted.advance()
        time.sleep(0.1)
        assert len(launcher.launched) == 1
    finally:
        restarted.close()


def test_start_with_usable_surrogate_starts_directly_without_building(tmp_path: Path) -> None:
    """已經有能用的替身時直接開跑，不先建替身。"""
    data_dir = _data(tmp_path, surrogate=True)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher)
    try:
        started = prep.start(NAME, GradientRequest())
        assert not started.get("preparing")
        assert isinstance(started["job_id"], str)
        assert len(launcher.launched) == 1 and "surrogate" not in launcher.launched[0][0]
    finally:
        prep.close()


def test_prepare_rebuilds_with_replace_for_untrained_and_gate_refused_slots(tmp_path: Path) -> None:
    """替身沒訓練過新材料或曾被閘門拒收：按開始挑材料會以 replace=True 重建，建好後自動開跑。"""
    # 情況一：材料庫新增了沒訓練過的可調材料
    first_dir = _data(tmp_path / "untrained", surrogate=True)
    user_library_path(first_dir).write_text(library.dump_user_library((_optimizable(),)), encoding="utf-8")
    first_launcher = FakeLauncher()
    prep1 = _prepare(first_dir, first_launcher, poll_interval=10.0)
    try:
        started = prep1.start(NAME, GradientRequest())
        assert started["preparing"] is True
        assert "--replace" in first_launcher.launched[0][1]
    finally:
        prep1.close()

    # 情況二：前一跑被閘門拒收（surrogate_refused）
    second_dir = _data(tmp_path / "refused", surrogate=True)
    second_launcher = FakeLauncher()
    jobs = _jobs(second_dir, second_launcher)
    refused = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    refused_id = str(refused["job_id"])
    (second_dir / "gradient" / refused_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(second_dir, second_launcher, refused, 1)

    prep2 = _prepare(second_dir, second_launcher, poll_interval=10.0)
    try:
        preview = prep2.preview(NAME, GradientRequest())
        surrogate_info = cast(Record, preview["surrogate"])
        assert surrogate_info["found"] is False
        started = prep2.start(NAME, GradientRequest())
        assert started["preparing"] is True
        build_id = str(cast(Record, started["build"])["build_id"])
        assert "--replace" in second_launcher.launched[-1][1]
        _finish_build(second_dir, second_launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        prep2.advance()
        assert len(second_launcher.launched) == 3
        assert "surrogate" not in second_launcher.launched[-1][0]
    finally:
        prep2.close()


def test_prepare_routes_start_progress_and_stop(tmp_path: Path) -> None:
    """經由網頁路由：送 prepare=True 啟動準備、清單回傳準備進度 N/M、停止後不再接續。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            plan = (await client.post(f"/api/gradient/schemes/{NAME}/plan", json={})).json()
            version = plan["input_version"]
            started = await client.post(f"/api/gradient/schemes/{NAME}/start?checked={version}",
                                        json={"prepare": True, "max_full_solves": 800})
            assert started.status_code == 200, started.text
            body = started.json()
            assert body["preparing"] is True
            build_id = body["build"]["build_id"]
            work = data_dir / SLOTS_DIR / "builds" / build_id / "work"
            work.mkdir(parents=True, exist_ok=True)
            progress = SurrogateProgress(
                phase="building", started_at=time.time() - 10, phase_started_at=time.time() - 5,
                updated_at=time.time(), workers=2, patches=6, max_full_solves=800, stop_residual=0.001,
                full_solves=24,
            )
            (work / PROGRESS_FILE).write_text(progress.model_dump_json(), encoding="utf-8")
            listed = (await client.get("/api/gradient/jobs")).json()
            assert listed["prepare"]["state"] == "preparing"
            assert "24/800" in listed["prepare"]["progress_text"]
            stopped = await client.post("/api/gradient/prepare/stop", json={"build_id": build_id})
            assert stopped.status_code == 200
            _finish_build(data_dir, launcher, build_id, exit_code=EXIT_STOPPED)
            after = (await client.get("/api/gradient/prepare")).json()["prepare"]
            assert after["state"] == "failed" and after["build_state"] == "stopped"
            assert len(launcher.launched) == 1

    asyncio.run(scenario())


def test_stop_requires_matching_build_id_and_refuses_stale_stop(tmp_path: Path) -> None:
    """審查 A1：停止請求必須帶 build_id，且只停對得上的那一筆；舊分頁送甲的代號或沒帶代號時，絕不停掉乙且回白話。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            first = (await client.post(f"/api/gradient/schemes/{NAME}/start", json={"prepare": True})).json()
            first_id = first["build"]["build_id"]
            _finish_build(data_dir, launcher, first_id, exit_code=EXIT_FAILED)
            await client.get("/api/gradient/prepare")
            second = (await client.post(f"/api/gradient/schemes/{NAME}/start", json={"prepare": True})).json()
            second_id = second["build"]["build_id"]
            assert second_id != first_id

            missing = await client.post("/api/gradient/prepare/stop", json={})
            assert missing.status_code == 400
            assert not ASCII_TOKEN.search(missing.json()["error"]), missing.json()
            assert launcher.stopped == []

            stale = await client.post("/api/gradient/prepare/stop", json={"build_id": first_id})
            assert stale.status_code == 409
            assert not ASCII_TOKEN.search(stale.json()["error"]), stale.json()
            assert launcher.stopped == []

            ok = await client.post("/api/gradient/prepare/stop", json={"build_id": second_id})
            assert ok.status_code == 200, ok.text
            assert launcher.stopped == [f"{BUILD_UNIT_PREFIX}{second_id}"]

    asyncio.run(scenario())


def test_write_failure_after_auto_start_never_starts_search_twice(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A2：搜尋已開跑但寫回 started 紀錄失敗，之後第一跑結束、再查清單或 advance 也不准重開第二次。"""
    import aosr.gui.gradient_prepare as prepare_module

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")

        from aosr.gui.gradient_jobs import write_text_atomic as real_write
        failed_once = False

        def fail_started_write(path: Path, text: str) -> None:
            nonlocal failed_once
            if path == prep.path and '"state":"started"' in text.replace(" ", "") and not failed_once:
                failed_once = True
                raise OSError("模擬磁碟暫時寫入失敗")
            real_write(path, text)

        monkeypatch.setattr(prepare_module, "write_text_atomic", fail_started_write)
        try:
            prep.advance()
        except OSError:
            pass
        assert failed_once is True
        assert len(launcher.launched) == 2

        # 第一跑搜尋結束，整台機器空出來，再查清單與 advance 絕不准再開第二跑
        search_unit = launcher.launched[1][0]
        job_id = search_unit.removeprefix("aosr-gradient-").rsplit("-", 1)[0]
        launcher.active.discard(search_unit)
        gradient_exec.write_exit(data_dir / "gradient" / job_id / "steps" / "0.exit.json",
                                 gradient_exec.StepExit(exit_code=0, error=None, finished_at=time.time()))
        prep.listing()
        prep.advance()
        assert len(launcher.launched) == 2
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "started" and view["job_id"] == job_id
    finally:
        prep.close()


def test_write_failure_after_build_launch_stops_build_and_reports_plain_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A2 另一頭：建模剛開起來但待接續紀錄寫檔失敗時，立刻停掉剛開的建模並回白話錯。"""
    import aosr.gui.gradient_prepare as prepare_module
    from aosr.gui.gradient_jobs import LaunchFailed

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        from aosr.gui.gradient_jobs import write_text_atomic as real_write

        def fail_prepare_write(path: Path, text: str) -> None:
            if path == prep.path:
                raise OSError("模擬磁碟滿了")
            real_write(path, text)

        monkeypatch.setattr(prepare_module, "write_text_atomic", fail_prepare_write)
        with pytest.raises(LaunchFailed) as exc_info:
            prep.start(NAME, GradientRequest())
        assert not ASCII_TOKEN.search(str(exc_info.value)), str(exc_info.value)
        assert len(launcher.launched) == 1
        assert launcher.stopped == [launcher.launched[0][0]]
    finally:
        prep.close()


def test_surrogate_build_view_reads_exit_before_result_avoiding_false_failure(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A3：結果檔與離開碼在查詢中途剛好落盤時，不把成功離開碼判成永久失敗，照常自動開跑。"""
    import aosr.gui.surrogate_builds as builds_module

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        real_read = builds_module._read
        finished = False

        def finish_between_read_and_status[T: BaseModel](path: Path, kind: type[T]) -> tuple[T | None, str | None]:
            nonlocal finished
            answer = real_read(path, kind)
            if path.name == RESULT_FILE and not finished:
                finished = True
                _place_surrogate(data_dir, _axis_scheme())
                _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
            return answer

        monkeypatch.setattr(builds_module, "_read", finish_between_read_and_status)
        # 先讓 _status 看到剛完成的 0.exit.json（若 view 先讀 result 再讀 _status，會讀到 None + exit 0 → 誤判 failed）
        prep.advance()
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "started" or (view["state"] == "preparing" and prep.advance() is False)
        assert len(launcher.launched) == 2
        assert cast(Record, prep.status()["prepare"])["state"] == "started"
    finally:
        prep.close()


def test_watcher_handoff_still_watches_new_prepare_when_old_watcher_is_exiting(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A4：舊監視剛跑完甲的 advance 還沒退出執行緒，乙就開始準備；舊監視退出後乙照樣會被背景接續。"""
    import threading

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=0.02)
    try:
        first = prep.start(NAME, GradientRequest())
        first_id = str(cast(Record, first["build"])["build_id"])
        entered = threading.Event()
        release = threading.Event()
        real_advance = prep.advance

        def paused_after_first() -> bool:
            keep = real_advance()
            if not keep and not entered.is_set():
                entered.set()
                release.wait(timeout=3.0)
            return keep

        monkeypatch.setattr(prep, "advance", paused_after_first)
        _finish_build(data_dir, launcher, first_id, exit_code=EXIT_FAILED)
        assert entered.wait(timeout=3.0)

        # 此時舊監視執行緒剛跑完 advance 回 False、仍活著；立刻開乙
        monkeypatch.setattr(prep, "advance", real_advance)
        second = prep.start(NAME, GradientRequest())
        second_id = str(cast(Record, second["build"])["build_id"])
        release.set()

        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, second_id, exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: len(launcher.launched) == 3, timeout=3.0)
        assert "surrogate" not in launcher.launched[2][0]
    finally:
        prep.close()


def test_restart_handoff_prevents_old_watcher_from_starting_after_interrupted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A5：舊執行緒已進接續但卡在讀輸入，新伺服器重開把紀錄標成中斷後，舊執行緒放行也不准開跑。"""
    import threading

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    old_prep = _prepare(data_dir, launcher, poll_interval=0.02)
    entered = threading.Event()
    release = threading.Event()
    real_version = old_prep._current_input_version

    def slow_version(scheme_id: str) -> str | None:
        entered.set()
        release.wait(timeout=3.0)
        return real_version(scheme_id)

    monkeypatch.setattr(old_prep, "_current_input_version", slow_version)
    new_prep: GradientPrepare | None = None
    try:
        started = old_prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        assert entered.wait(timeout=3.0)

        # 模擬新伺服器啟動並標記中斷（與舊行程短暫並存）
        new_prep = _prepare(data_dir, launcher, poll_interval=10.0)
        assert cast(Record, new_prep.status()["prepare"])["state"] == "interrupted"

        release.set()
        time.sleep(0.15)
        assert len(launcher.launched) == 1
        assert cast(Record, new_prep.status()["prepare"])["state"] == "interrupted"
    finally:
        release.set()
        old_prep.close()
        if new_prep is not None:
            new_prep.close()


def test_stop_after_build_finished_before_advance_still_cancels_auto_start(tmp_path: Path) -> None:
    """審查 A6：替身剛寫完成功離開碼、接續還沒跑時按停止，照樣取消接續，不會再開搜尋。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")

        stopped = prep.stop(build_id)
        assert cast(Record, stopped["prepare"])["state"] == "failed"
        assert cast(Record, stopped["prepare"])["build_state"] == "stopped"
        prep.advance()
        assert len(launcher.launched) == 1
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "failed" and view["build_state"] == "stopped"
    finally:
        prep.close()


def test_stop_requested_blocks_auto_start_even_if_build_finishes_installed(tmp_path: Path) -> None:
    """審查考卷漏洞 1：停止已受理，但建模卻仍回報安裝成功時，stop_requested 照樣擋住接續、狀態為 stopped。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        prep.stop(build_id)
        assert launcher.stopped == [f"{BUILD_UNIT_PREFIX}{build_id}"]

        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        prep.advance()
        assert len(launcher.launched) == 1
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "failed" and view["build_state"] == "stopped"
        assert view["message"] == "已停止準備，沒有開跑"
    finally:
        prep.close()


def test_prepare_start_launch_failure_returns_plain_chinese_without_internal_tokens(tmp_path: Path) -> None:
    """審查 A10：建模服務啟動失敗（例如 systemd-run 失敗）時，路由回純白話繁中，不外漏服務代號或路徑。"""
    from aosr.gui.gradient_jobs import LaunchFailed

    class BrokenLauncher(FakeLauncher):
        def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
            raise LaunchFailed(f"systemd-run 開不了服務 {unit}（離開碼 1）：/run/user/1000 bus error")

    data_dir = _data(tmp_path, surrogate=False)

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=BrokenLauncher()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            reply = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"prepare": True})
            assert reply.status_code == 503
            error = reply.json()["error"]
            assert error and not ASCII_TOKEN.search(error), error
            assert "systemd" not in error and "aosr-" not in error and "/run/" not in error

    asyncio.run(scenario())


def test_fixed_checking_progress_uses_validation_counters_not_full_solves(tmp_path: Path) -> None:
    """審查 A13：固定材料核對階段顯示 validation_done/validation_total，不顯示建模預算 full_solves/max_full_solves。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        work = data_dir / SLOTS_DIR / "builds" / build_id / "work"
        work.mkdir(parents=True, exist_ok=True)
        progress = SurrogateProgress(
            phase="fixed_checking", started_at=time.time() - 10, phase_started_at=time.time() - 5,
            updated_at=time.time(), workers=2, patches=6, max_full_solves=1000, stop_residual=0.001,
            full_solves=96, validation_done=94, validation_total=188,
        )
        (work / PROGRESS_FILE).write_text(progress.model_dump_json(), encoding="utf-8")
        view = cast(Record, prep.status()["prepare"])
        assert "94/188" in str(view["progress_text"]), view["progress_text"]
        assert "96/1000" not in str(view["progress_text"]), view["progress_text"]
    finally:
        prep.close()


def test_restart_handoff_write_failure_still_blocks_old_watcher_auto_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 N1／A5：新伺服器重開寫 interrupted 遇暫時磁碟錯，磁碟恢復後舊監視放行仍絕不准開搜尋。"""
    import threading
    import aosr.gui.gradient_prepare as prepare_module
    from aosr.gui.gradient_jobs import write_text_atomic as real_write

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    old_prep = _prepare(data_dir, launcher, poll_interval=0.02)
    entered = threading.Event()
    release = threading.Event()
    real_version = old_prep._current_input_version

    def slow_version(scheme_id: str) -> str | None:
        entered.set()
        release.wait(timeout=3.0)
        return real_version(scheme_id)

    monkeypatch.setattr(old_prep, "_current_input_version", slow_version)
    new_prep: GradientPrepare | None = None
    try:
        started = old_prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        assert entered.wait(timeout=3.0)

        # 新伺服器重開時寫 interrupted 失敗（模擬暫時磁碟錯誤）
        fail_writes = True

        def maybe_fail_write(path: Path, text: str) -> None:
            if fail_writes and path == old_prep.path:
                raise OSError("模擬重開寫入 interrupted 失敗")
            real_write(path, text)

        monkeypatch.setattr(prepare_module, "write_text_atomic", maybe_fail_write)
        new_prep = _prepare(data_dir, launcher, poll_interval=10.0)
        # 磁碟恢復後，舊監視放行也不准接續開搜尋
        fail_writes = False
        release.set()
        time.sleep(0.15)
        assert len(launcher.launched) == 1
        assert cast(Record, new_prep.status()["prepare"])["state"] == "interrupted"
    finally:
        release.set()
        old_prep.close()
        if new_prep is not None:
            new_prep.close()


def test_write_failure_after_build_launch_and_stop_failure_reports_build_still_running(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 A2：建替身已開、寫待接續紀錄失敗、回頭停服務也失敗時，回覆不准說已取消，照實講建替身還在跑。"""
    import aosr.gui.gradient_prepare as prepare_module
    from aosr.gui.gradient_jobs import LaunchFailed, write_text_atomic as real_write

    class UnstoppableLauncher(FakeLauncher):
        def stop(self, unit: str) -> None:
            raise LaunchFailed(f"停不了服務 {unit}")

    data_dir = _data(tmp_path, surrogate=False)
    launcher = UnstoppableLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        def fail_prepare_write(path: Path, text: str) -> None:
            if path == prep.path:
                raise OSError("模擬磁碟滿了")
            real_write(path, text)

        monkeypatch.setattr(prepare_module, "write_text_atomic", fail_prepare_write)
        with pytest.raises(LaunchFailed) as exc_info:
            prep.start(NAME, GradientRequest())
        message = str(exc_info.value)
        assert "已取消" not in message, message
        assert "建替身還在跑" in message, message
        assert not ASCII_TOKEN.search(message), message
    finally:
        prep.close()


def test_stop_racing_with_build_exit_and_unload_cancels_auto_start(tmp_path: Path) -> None:
    """複查 A6：查到建模還在跑，送停止命令前服務剛好結束卸載而回 LaunchFailed 時，照已取消處理、不准接續。"""
    from aosr.gui.gradient_jobs import LaunchFailed

    data_dir = _data(tmp_path, surrogate=False)

    class RacingStopLauncher(FakeLauncher):
        def stop(self, unit: str) -> None:
            build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
            _place_surrogate(data_dir, _axis_scheme())
            _finish_build(data_dir, self, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
            raise LaunchFailed(f"停不了服務 {unit}（離開碼 5）：Unit {unit}.service not loaded.")

    launcher = RacingStopLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])

        stopped = prep.stop(build_id)
        prepare_view = cast(Record, stopped["prepare"])
        assert prepare_view["state"] == "failed"
        assert prepare_view["build_state"] == "stopped"
        assert prepare_view["message"] == "已停止準備，沒有開跑"

        prep.advance()
        assert len(launcher.launched) == 1
        after = cast(Record, prep.status()["prepare"])
        assert after["state"] == "failed" and after["build_state"] == "stopped"
    finally:
        prep.close()


def test_start_timeout_expired_returns_plain_chinese_without_command_or_path(tmp_path: Path) -> None:
    """複查 A10：啟動指令逾時（TimeoutExpired）回白話繁中，不外漏原始命令、路徑與服務代號。"""
    import subprocess
    from aosr.gui.gradient_jobs import SystemdLauncher

    def timed_out_run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command and command[0] == "systemd-run":
            raise subprocess.TimeoutExpired(cmd=list(command), timeout=30)
        return subprocess.CompletedProcess(list(command), 0, stdout="", stderr="")

    lock_dir = tmp_path / "run_user"
    lock_dir.mkdir()
    launcher = SystemdLauncher(run=timed_out_run, lock_dir=lock_dir)
    data_dir = _data(tmp_path / "data", surrogate=False)

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://localhost",
        ) as client:
            reply = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"prepare": True})
            assert reply.status_code == 503, reply.text
            error = reply.json()["error"]
            assert error and not ASCII_TOKEN.search(error), error
            assert "systemd" not in error and "TimeoutExpired" not in error and "aosr-" not in error
            assert str(tmp_path) not in error

    asyncio.run(scenario())


def test_close_does_not_block_on_start_lock_and_auto_start_rechecks_after_lock(tmp_path: Path) -> None:
    """複查 N2：自動開跑不拿準備鎖等整機開跑鎖；close() 不超過 5 秒；拿到開跑鎖後重查關閉旗標與紀錄。"""
    import threading
    from collections.abc import Iterator
    from contextlib import contextmanager

    entered_start_lock = threading.Event()
    release_start_lock = threading.Event()
    block_next_start = False

    class BlockingStartLockLauncher(FakeLauncher):
        @contextmanager
        def starting(self) -> Iterator[None]:
            if block_next_start:
                entered_start_lock.set()
                release_start_lock.wait(timeout=8.0)
            yield

    data_dir = _data(tmp_path, surrogate=False)
    launcher = BlockingStartLockLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=0.02)
    safety_timer = threading.Timer(6.2, release_start_lock.set)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        block_next_start = True
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        assert entered_start_lock.wait(timeout=3.0)

        # 自動開跑正在等整機開跑鎖時，準備鎖必須已放掉
        got_prepare_lock = prep._lock.acquire(blocking=False)
        if got_prepare_lock:
            prep._lock.release()
        assert got_prepare_lock is True, "自動開跑拿著準備鎖在等整機開跑鎖"

        # 另一行程長期佔著開跑鎖時，close() 不准超過 5 秒（含些微排程誤差）
        safety_timer.start()
        t0 = time.monotonic()
        prep.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 5.6, f"close() 等了 {elapsed:.2f} 秒，超過 5 秒上限"

        # 放行開跑鎖後，背景執行緒重查關閉旗標，絕不再開搜尋
        release_start_lock.set()
        time.sleep(0.15)
        assert len(launcher.launched) == 1
    finally:
        safety_timer.cancel()
        release_start_lock.set()
        prep.close()
