"""起算請求（POST /api/runs）帶上剛存成功的版本：後端讀到不同版本就拒絕並請使用者重看（#1845）。
方案尺寸與替代執行檔都是考卷自己編的，不呼叫真實物理計算核心。"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import zone_document

NAME = "run-version"


def _scheme(height: float) -> dict[str, object]:
    document = zone_document() | {"scheme_id": NAME}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 6.0, "Ly": 4.0, "Lz": height}
    return document


def _runner_script(tmp_path: Path, marker: Path) -> Path:
    script = tmp_path / "record_height.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "scheme = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        f"Path({str(marker)!r}).write_text(str(scheme['scene']['room_m']['Lz']), encoding='utf-8')\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "out.write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    return script


def _client(tmp_path: Path, marker: Path) -> TestClient:
    script = _runner_script(tmp_path, marker)
    settings = GuiSettings(
        engine_commit="a" * 40,
        data_dir=tmp_path,
        runner=(sys.executable, str(script)),
    )
    return TestClient(create_app(settings), base_url="http://127.0.0.1")


def _wait_done(client: TestClient, run_id: str) -> dict[str, object]:
    for _ in range(100):
        state = cast(dict[str, object], client.get(f"/api/runs/{run_id}").json())
        if state["status"] != "running":
            return state
        time.sleep(0.02)
    raise AssertionError("計算替身沒有結束")


def test_run_start_rejects_stale_if_match_when_another_tab_saves_in_between(tmp_path: Path) -> None:
    marker = tmp_path / "ran-height.txt"
    with _client(tmp_path, marker) as client:
        first = client.put(f"/api/schemes/{NAME}", json=_scheme(3.0), headers={"If-None-Match": "*"})
        assert first.status_code == 200, first.text
        v1 = cast(str, first.json()["version"])

        second = client.put(f"/api/schemes/{NAME}", json=_scheme(3.2), headers={"If-Match": v1})
        assert second.status_code == 200, second.text
        v2 = cast(str, second.json()["version"])
        assert v2 != v1

        refused = client.post("/api/runs", json={"scheme_id": NAME}, headers={"If-Match": v1})
        assert refused.status_code == 409, refused.text
        error = cast(str, refused.json()["error"])
        assert "改過" in error and "重" in error
        assert not marker.exists(), "版本不符卻啟動了計算子行程"


def test_run_start_accepts_body_version_and_rejects_mismatch(tmp_path: Path) -> None:
    marker = tmp_path / "ran-height.txt"
    with _client(tmp_path, marker) as client:
        first = client.put(f"/api/schemes/{NAME}", json=_scheme(3.0), headers={"If-None-Match": "*"})
        assert first.status_code == 200, first.text
        v1 = cast(str, first.json()["version"])

        second = client.put(f"/api/schemes/{NAME}", json=_scheme(3.2), headers={"If-Match": v1})
        assert second.status_code == 200, second.text
        v2 = cast(str, second.json()["version"])

        refused = client.post("/api/runs", json={"scheme_id": NAME, "version": v1})
        assert refused.status_code == 409, refused.text
        assert not marker.exists(), "版本不符卻啟動了計算子行程"

        started = client.post("/api/runs", json={"scheme_id": NAME, "version": v2})
        assert started.status_code == 200, started.text
        state = _wait_done(client, cast(str, started.json()["run_id"]))
        assert state["status"] == "done"
        assert marker.read_text(encoding="utf-8") == "3.2"


def test_run_start_rejects_archived_scheme_when_version_is_given(tmp_path: Path) -> None:
    marker = tmp_path / "ran-height.txt"
    with _client(tmp_path, marker) as client:
        first = client.put(f"/api/schemes/{NAME}", json=_scheme(3.0), headers={"If-None-Match": "*"})
        assert first.status_code == 200, first.text
        v1 = cast(str, first.json()["version"])

        archived = client.post(f"/api/schemes/{NAME}/archive", json={})
        assert archived.status_code == 200, archived.text

        refused = client.post("/api/runs", json={"scheme_id": NAME}, headers={"If-Match": v1})
        assert refused.status_code == 409, refused.text
        assert not marker.exists()


def test_run_start_holds_lock_until_running_state_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """檢查版本與登記計算狀態必須在同一把鎖裡：起算驗過版本到寫出 running 狀態之間，另一頁不得搶先覆寫方案檔。"""
    marker = tmp_path / "ran-height.txt"
    with _client(tmp_path, marker) as client:
        first = client.put(f"/api/schemes/{NAME}", json=_scheme(3.0), headers={"If-None-Match": "*"})
        assert first.status_code == 200, first.text
        v1 = cast(str, first.json()["version"])

        entered_start = threading.Event()
        release_start = threading.Event()
        from aosr.gui.jobs import JobManager

        original_start = JobManager.start

        def slow_start(
            self: JobManager,
            scheme_path: Path,
            *,
            reference_scheme: str | None = None,
            job_fields: Mapping[str, str] | None = None,
            run_id: str | None = None,
        ) -> dict[str, object]:
            entered_start.set()
            assert release_start.wait(timeout=5.0), "等待第二個寫入請求逾時"
            return original_start(
                self,
                scheme_path,
                reference_scheme=reference_scheme,
                job_fields=job_fields,
                run_id=run_id,
            )

        monkeypatch.setattr(JobManager, "start", slow_start)
        run_reply: list[int] = []

        def do_run() -> None:
            response = client.post("/api/runs", json={"scheme_id": NAME}, headers={"If-Match": v1})
            run_reply.append(response.status_code)

        worker = threading.Thread(target=do_run)
        worker.start()
        assert entered_start.wait(timeout=5.0)

        overwrite_reply: list[int] = []

        def do_overwrite() -> None:
            response = client.put(f"/api/schemes/{NAME}", json=_scheme(3.2), headers={"If-Match": v1})
            overwrite_reply.append(response.status_code)

        writer = threading.Thread(target=do_overwrite)
        writer.start()
        try:
            time.sleep(0.1)
            assert overwrite_reply == [], "起算尚未登記完成前，另一頁的存檔竟然繞過鎖寫進去了"
        finally:
            release_start.set()
            worker.join(timeout=5.0)
            writer.join(timeout=5.0)

        assert run_reply == [200]
        assert overwrite_reply == [409], f"起算已登記計算中，覆寫應回 409，實際：{overwrite_reply}"
        saved = Scheme.model_validate(json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")))
        assert saved.scene.room_m.Lz == 3.0
