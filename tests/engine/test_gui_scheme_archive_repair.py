"""整包封存中斷、壞紀錄與被改過的清單，都必須留得下可救的資料。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.jobs import JobManager, ResultMoveConflict
from aosr.gui.scheme_archive import ArchivePackage, SchemeArchive
from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo
from tests.engine.test_gui_archive import _archive, _bundle, _restore, _saved, _tree
from tests.engine.test_gui_compare_routes import pair
from tests.engine.test_gui_failed_results import _client, _path, _start


class Interrupted(BaseException):
    """像行程被砍，不經過一般例外的反向復原。"""


def test_manifest_write_failure_moves_nothing(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path, (sys.executable,)) as client:
        scheme = _saved(tmp_path, pair[0])
        _bundle(tmp_path, pair[0], "a" * 32)
        before = _tree(tmp_path)

        def fail(archive: SchemeArchive, folder: Path, package: ArchivePackage) -> None:
            raise OSError("清單尚未寫出")

        monkeypatch.setattr(SchemeArchive, "_write_manifest", fail)
        response = client.post(f"/api/schemes/{scheme.stem}/archive", json={})
        assert response.status_code == 500, response.text
        assert "檔案沒有搬動" in response.json()["error"]
        assert _tree(tmp_path) == before
        assert client.get("/api/archive").json()["packages"] == []


def test_completion_write_and_rollback_failure_keeps_incomplete_package(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path, (sys.executable,)) as client:
        scheme = _saved(tmp_path, pair[0])
        _bundle(tmp_path, pair[0], "a" * 32)
        before, write, replace = _tree(tmp_path), SchemeArchive._write_manifest, Path.replace

        def fail_complete(archive: SchemeArchive, folder: Path, package: ArchivePackage) -> None:
            if package.status == "complete":
                raise OSError("搬完後更新清單失敗")
            write(archive, folder, package)

        def fail_rollback(origin: Path, destination: Path) -> Path:
            if origin.is_relative_to(tmp_path / "archive" / "packages") and destination.name != "manifest.json":
                raise OSError("復原也失敗")
            return replace(origin, destination)

        with monkeypatch.context() as patch:
            patch.setattr(SchemeArchive, "_write_manifest", fail_complete)
            patch.setattr(Path, "replace", fail_rollback)
            response = client.post(f"/api/schemes/{scheme.stem}/archive", json={})
        assert response.status_code == 500, response.text
        assert "放回原處都失敗" in response.json()["error"]
        package = client.get("/api/archive").json()["packages"][0]
        assert package["status"] == "incomplete"
        assert package["restore_available"] is True
        _restore(client, package)
        assert _tree(tmp_path) == before


@pytest.mark.parametrize("stop_at", ["scheme", "state", "snapshot"])
def test_interrupted_archive_is_visible_and_restores_bytes(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch,
        stop_at: str) -> None:
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        scheme = _saved(tmp_path, result)
        before, replace = _tree(tmp_path), Path.replace
        stops = {"scheme": scheme, "state": _path(tmp_path, "runs", run_id),
                 "snapshot": tmp_path / "runs" / run_id}

        def interrupt(origin: Path, destination: Path) -> Path:
            moved = replace(origin, destination)
            if origin == stops[stop_at]:
                raise Interrupted()
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            with pytest.raises(Interrupted):
                SchemeArchive(JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")).archive(
                    result.scheme.scheme_id, [run_id])
        listing = client.get("/api/archive")
        assert listing.status_code == 200, listing.text
        package = listing.json()["packages"][0]
        assert package["status"] == "incomplete"
        assert package["status_text"] == "刪掉沒做完，請助理檢查"
        assert set(package["paths"]) == {f"schemes/{result.scheme.scheme_id}.json",
                                         f"results/{run_id}.json", f"runs/{run_id}.json",
                                         f"runs/{run_id}.stderr", f"runs/{run_id}"}
        _restore(client, package)
        assert _tree(tmp_path) == before
        assert client.get("/api/archive").json()["packages"] == []


def test_incomplete_archive_duplicate_moves_nothing(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        scheme = _saved(tmp_path, result)
        replace = Path.replace

        def interrupt(origin: Path, destination: Path) -> Path:
            moved = replace(origin, destination)
            if origin == scheme:
                raise Interrupted()
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            with pytest.raises(Interrupted):
                SchemeArchive(JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")).archive(
                    result.scheme.scheme_id, [run_id])
        package = client.get("/api/archive").json()["packages"][0]
        scheme.write_text("原位另有一份，不能蓋", encoding="utf-8")
        before = _tree(tmp_path)
        response = client.post(f"/api/archive/packages/{package['package_id']}/restore", json={})
        assert response.status_code == 409, response.text
        assert "對不上" in response.json()["error"]
        assert _tree(tmp_path) == before


@pytest.mark.parametrize("damage", ["broken", "missing", "false_finished"])
def test_live_process_and_damaged_state_block_archive(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], damage: str) -> None:
    result = pair[0]
    script = tmp_path / "hold"
    script.write_text("import time\nwhile True: time.sleep(0.05)\n")
    with _client(tmp_path, (sys.executable, str(script))) as client:
        run_id = _start(client, result)
        path = _path(tmp_path, "runs", run_id)
        original = path.read_bytes()
        try:
            if damage == "missing":
                path.unlink()
            elif damage == "broken":
                path.write_text("{", encoding="utf-8")
            else:
                state = json.loads(original)
                state["status"] = "failed"
                path.write_text(json.dumps(state))
            before = _tree(tmp_path)
            response = client.post(f"/api/schemes/{result.scheme.scheme_id}/archive", json={})
            assert response.status_code == 409, response.text
            assert "沒有搬動任何檔案" in response.json()["error"]
            assert _tree(tmp_path) == before
            assert client.get("/api/archive").json()["packages"] == []
        finally:
            path.write_bytes(original)
            assert client.post(f"/api/runs/{run_id}/stop", json={}).status_code == 200


def test_unreadable_state_without_process_blocks_all_archive(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _client(tmp_path, (sys.executable,)) as client:
        scheme = _saved(tmp_path, pair[0])
        _path(tmp_path, "runs", "a" * 32).write_text("{", encoding="utf-8")
        before = _tree(tmp_path)
        response = client.post(f"/api/schemes/{scheme.stem}/archive", json={})
        assert response.status_code == 409, response.text
        assert "計算紀錄讀不出" in response.json()["error"]
        assert "可能正在計算" in response.json()["error"]
        assert _tree(tmp_path) == before


@pytest.mark.parametrize("identity_source", ["state", "snapshot"])
def test_broken_result_members_and_counts_use_all_identity_sources(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], identity_source: str) -> None:
    result, run_id, artifact_id = pair[0], "a" * 32, "b" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        scheme = _saved(tmp_path, result)
        _bundle(tmp_path, result, run_id, "failed" if identity_source == "state" else "none")
        _path(tmp_path, "results", run_id).write_bytes(b"{\xff")
        if identity_source == "state":
            (tmp_path / "runs" / run_id / "scheme.json").unlink()
        _path(tmp_path, "runs", artifact_id).write_text(json.dumps(
            {"scheme_id": scheme.stem, "status": "failed"}))
        # 手寫答案：壞結果一筆，另有只有紀錄的成員；快照資料夾仍一起搬。
        expected_paths = {f"schemes/{scheme.stem}.json", f"results/{run_id}.json",
                          f"runs/{run_id}.stderr", f"runs/{run_id}", f"runs/{artifact_id}.json"}
        if identity_source == "state":
            expected_paths.add(f"runs/{run_id}.json")
        expected_results = [run_id]
        before = _tree(tmp_path)
        preview_response = client.get(f"/api/schemes/{scheme.stem}/archive-preview")
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        assert _tree(tmp_path) == before
        assert set(preview["paths"]) == expected_paths
        assert preview["result_ids"] == expected_results
        assert preview["result_count"] == len(expected_results)
        package = _archive(client, scheme.stem)
        assert set(cast(list[str], package["paths"])) == expected_paths
        assert set(cast(list[str], package["artifact_ids"])) == {run_id, artifact_id}
        assert package["result_ids"] == expected_results
        assert package["result_count"] == preview["result_count"]
        assert f"{len(expected_results)} 筆結果" in str(package["message"])
        folder = tmp_path / "archive" / "packages" / str(package["package_id"])
        expected_files = {key: value for key, value in before.items()
                          if str(key) in expected_paths or Path(f"runs/{run_id}") in key.parents}
        assert {key: value for key, value in _tree(folder).items() if key != Path("manifest.json")} == expected_files
        listing = client.get("/api/archive").json()["packages"][0]
        assert listing["result_count"] == preview["result_count"]
        _restore(client, package)
        assert _tree(tmp_path) == before


@pytest.mark.parametrize("tamper", ["paths", "scheme_id", "extra_file"])
def test_tampered_package_restores_nothing(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], tamper: str) -> None:
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        if tamper != "scheme_id":
            _saved(tmp_path, result)
        package = _archive(client, result.scheme.scheme_id)
        folder = tmp_path / "archive" / "packages" / str(package["package_id"])
        manifest = folder / "manifest.json"
        document = json.loads(manifest.read_text())
        if tamper == "paths":
            document["paths"] = [f"schemes/{result.scheme.scheme_id}.json"]
        elif tamper == "scheme_id":
            document["scheme_id"] = "other-scheme"
        else:
            (folder / "runs" / "extra.json").write_text("清單沒列到")
        manifest.write_text(json.dumps(document))
        before = _tree(tmp_path)
        response = client.post(f"/api/archive/packages/{package['package_id']}/restore", json={})
        assert response.status_code == 409, response.text
        assert "對不上" in response.json()["error"]
        assert _tree(tmp_path) == before
        assert client.get("/api/archive").json()["packages"]


def test_corrupt_manifest_keeps_healthy_packages_and_legacy_visible(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _client(tmp_path, (sys.executable,)) as client:
        _saved(tmp_path, pair[0])
        healthy = _archive(client, pair[0].scheme.scheme_id)
        _bundle(tmp_path / "archive", pair[1], "a" * 32)
        broken_id = "b" * 32
        folder = tmp_path / "archive" / "packages" / broken_id
        folder.mkdir()
        (folder / "manifest.json").write_text("{")
        before = _tree(tmp_path)
        response = client.get("/api/archive")
        assert response.status_code == 200, response.text
        listing = response.json()
        rows = {item["package_id"]: item for item in listing["packages"]}
        assert set(rows) == {healthy["package_id"], broken_id}
        assert rows[broken_id]["status_text"] == "這一包清單讀不出，請助理檢查"
        assert rows[broken_id]["restore_available"] is False
        assert rows[healthy["package_id"]]["restore_available"] is True
        assert {item["run_id"] for item in listing["results"]} == {"a" * 32}
        assert _tree(tmp_path) == before
        _restore(client, healthy)
        assert client.post(f"/api/archive/{'a' * 32}/restore", json={}).status_code == 200


def test_incomplete_package_with_member_missing_both_sides_moves_nothing(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    # #757 複查：設定檔搬進包裡就斷掉；之後結果檔在原位也不見了（兩邊都沒有）。
    # 搬回不准當成功、不准刪清單；包裡的設定檔留在包裡。
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        scheme = _saved(tmp_path, result)
        replace = Path.replace

        def interrupt(origin: Path, destination: Path) -> Path:
            moved = replace(origin, destination)
            if origin == scheme:
                raise Interrupted()
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            with pytest.raises(Interrupted):
                SchemeArchive(JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")).archive(
                    result.scheme.scheme_id, [run_id])
        _path(tmp_path, "results", run_id).unlink()
        package = client.get("/api/archive").json()["packages"][0]
        folder = tmp_path / "archive" / "packages" / str(package["package_id"])
        response = client.post(f"/api/archive/packages/{package['package_id']}/restore", json={})
        assert response.status_code == 404
        assert response.json()["error"] == "刪掉的方案有成員在原位和包裡都找不到，沒有搬動任何檔案；請助理檢查資料夾"
        assert (folder / "manifest.json").is_file()
        assert (folder / "schemes" / f"{result.scheme.scheme_id}.json").is_file() and not scheme.exists()


class _Watched:
    """假的行程：只准看 returncode，呼叫 poll() 就紅（poll 會順手收掉領頭）。"""

    def __init__(self, returncode: int | None) -> None:
        self.returncode = returncode

    def poll(self) -> int | None:
        raise AssertionError("封存不准呼叫 poll()")


def test_archive_never_reaps_other_processes_and_blocks_unreaped_own(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # #757 複查：別的方案還沒收的領頭不准被收（它的子行程可能還在算）；
    # 自己方案還沒收的行程一律當可能在算、擋下，一個檔都不動。
    result = pair[0]
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    jobs = JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")
    archive = SchemeArchive(jobs)
    jobs.processes["b" * 32] = cast("subprocess.Popen[bytes]", _Watched(None))
    jobs.process_schemes["b" * 32] = "other-scheme"
    jobs.processes["c" * 32] = cast("subprocess.Popen[bytes]", _Watched(None))
    jobs.process_schemes["c" * 32] = name
    before = _tree(tmp_path)
    with pytest.raises(ResultMoveConflict, match="正在計算，不能刪掉"):
        archive.archive(name, [])
    assert _tree(tmp_path) == before
    jobs.processes["c" * 32] = cast("subprocess.Popen[bytes]", _Watched(0))
    package = archive.archive(name, [])
    assert package.paths == [f"schemes/{name}.json"]



def test_finished_but_unsettled_run_is_settled_by_archive(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # #757 複查二：計算已經正常結束，但還沒有人查過狀態（紀錄仍寫在算、行程還沒收）。
    # 封存要自己先結算一次再判斷，不准一直擋；清單上一筆結果跟著進包。
    import os

    from tests.engine.test_gui_failed_results import _runner, _wait_file

    result = pair[0]
    name = result.scheme.scheme_id
    with _client(tmp_path, _runner(tmp_path, {name: (result, 0, False)})) as client:
        run_id = _start(client, result)
        _wait_file(_path(tmp_path, "results", run_id))
        pid = int(str(json.loads(_path(tmp_path, "runs", run_id).read_text())["pid"]))
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)  # 等它結束，但不收、不查狀態
        assert json.loads(_path(tmp_path, "runs", run_id).read_text())["status"] == "running"
        response = client.post(f"/api/schemes/{name}/archive", json={})
        assert response.status_code == 200, response.text
        assert response.json()["result_ids"] == [run_id]


def test_a_restore_interrupted_halfway_can_be_pressed_again(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審第二步第 1 組 2-12：完整的封存包救回到一半、網頁行程被砍（方案檔已搬回、結果還在包裡），清單照樣寫著完整；
    修前再按救回，剛搬回的方案被當成別人的同名檔擋下，剩下的永遠留在封存區。救回前先記「救回中」，重按認得自己搬回的。"""
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        scheme = _saved(tmp_path, result)
        before = _tree(tmp_path)
        package = _archive(client, result.scheme.scheme_id)
        replace = Path.replace

        def interrupt(origin: Path, destination: Path) -> Path:
            moved = replace(origin, destination)
            if destination == scheme:
                raise Interrupted()
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            with pytest.raises(Interrupted):
                SchemeArchive(JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")).restore(str(package["package_id"]))
        assert scheme.is_file() and not _path(tmp_path, "results", run_id).exists()
        listed = client.get("/api/archive").json()["packages"]
        assert [item["restore_available"] for item in listed] == [True]
        _restore(client, listed[0])
        assert _tree(tmp_path) == before
        assert client.get("/api/archive").json()["packages"] == []


def test_deleting_a_half_restored_package_says_press_restore_again(
        tmp_path: Path, pair: tuple[SchemeResult, SchemeResult], monkeypatch: pytest.MonkeyPatch) -> None:
    """Fable 審丙丁 L2（2-12 的字）：救回到一半被砍的包（清單記著「救回中」）不給永久刪除，修前單刪說「這一包封存沒做完，
    不能刪；請助理檢查」、全部清除說「請助理檢查」；其實再按一次「救回」就好，照白話叫人按。"""
    result, run_id = pair[0], "a" * 32
    with _client(tmp_path, (sys.executable,)) as client:
        _bundle(tmp_path, result, run_id)
        scheme = _saved(tmp_path, result)
        package_id = str(_archive(client, result.scheme.scheme_id)["package_id"])
        replace = Path.replace

        def interrupt(origin: Path, destination: Path) -> Path:
            moved = replace(origin, destination)
            if destination == scheme:
                raise Interrupted()
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupt)
            with pytest.raises(Interrupted):
                SchemeArchive(JobManager(tmp_path, (), "a" * 40, tmp_path / "unused")).restore(package_id)
        words = "這一包救回沒做完，不能刪；先按這一包的「救回」把剩下的救回來，沒有刪任何檔案"
        deleted = client.post(f"/api/archive/packages/{package_id}/delete", json={})
        assert (deleted.status_code, deleted.json()) == (409, {"error": words})
        cleared = client.post("/api/archive/clear", json={"package_ids": [package_id], "run_ids": []})
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["skipped"] == [{"kind": "package", "id": package_id, "reason": words}]
        assert cleared.json()["message"] == ("已永久刪除 0 份刪掉的方案、0 筆舊的單筆。\n"
                                             "有 1 份方案救回沒做完、沒有刪：請在清單上找標著「救回沒做完」的方案，逐一按「救回」，把剩下的救回來。")
