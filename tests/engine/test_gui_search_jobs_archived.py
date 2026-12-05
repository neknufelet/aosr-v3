"""封存方案之後建同名的新方案，01／02 不准從搜尋清單撿到封存前那一份的搜尋（逐塊審主線第一步 #5，兩輪）。

01 的房型搜尋與 02 的擺位搜尋都照方案名字在 ``/api/search-jobs`` 找最新的一場；修前封存不碰搜尋工作，建回同名方案後
舊的那一場照樣被找到，按「採用」／「用第 N 組」就把舊方案的房型或擺位寫進新方案。修後封存時把那個名字底下的工作記上
封存包，清單不列；救回那一包時再列回來。服務換成假的，不真的跑搜尋。"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.jobs import JobManager, ResultMoveConflict
from aosr.gui.scheme_archive import ArchivePackage, SchemeArchive
from aosr.gui.search_jobs import SearchJobs
from aosr.reporting.scheme import Scheme
from aosr.search.settings import SearchSettings
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, _body


def test_an_archived_schemes_old_search_is_not_found_by_a_new_scheme_of_the_same_name(tmp_path: Path) -> None:
    data = tmp_path / "data"
    scheme = data / "schemes" / f"{NAME}.json"
    scheme.parent.mkdir(parents=True)
    scheme.write_text(flow_project("stand").model_dump_json(), encoding="utf-8")
    launcher = FakeLauncher()
    app = create_app(GuiSettings(engine_commit="c" * 40, data_dir=data, gradient_launcher=launcher,
                                 startup_fingerprint="f", startup_physics_identity="p"))

    async def calls() -> tuple[list[str], list[str], list[str]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            async def listed() -> list[str]:
                reply = await client.get("/api/search-jobs")
                assert reply.status_code == 200
                return [job["job_id"] for job in reply.json()["jobs"] if job["scheme_id"] == NAME]

            started = await client.post(f"/api/search-jobs/schemes/{NAME}/start", json=_body())
            assert started.status_code == 200
            job_id = started.json()["job_id"]
            # 那一場結束了（開跑那一步失敗、服務不在）：封存時沒有在算的搜尋。
            launcher.active.clear()
            write_exit(data / "search-jobs" / job_id / "steps" / "0.exit.json",
                       StepExit(exit_code=1, signals=(), finished_at=time.time()))
            before = await listed()
            archived = await client.post(f"/api/schemes/{NAME}/archive", json={})
            assert archived.status_code == 200, archived.text
            scheme.write_text(flow_project("stand").model_dump_json(), encoding="utf-8")  # 建回同名的新方案
            after = await listed()
            scheme.unlink()  # 救回前先把新的那份拿走（同名在原位不准救回）
            restored = await client.post(f"/api/archive/packages/{archived.json()['package_id']}/restore", json={})
            assert restored.status_code == 200, restored.text
            return before, after, await listed()

    before, after, back = asyncio.run(calls())
    assert len(before) == 1
    assert after == []
    assert back == before


def test_a_scheme_still_searching_is_not_archived(tmp_path: Path) -> None:
    """還在算的那一場封存後照名字列著（人才停得到），建回同名方案就會被當成新方案的那一場：封存先擋，什麼都不搬。"""
    data = tmp_path / "data"
    scheme = data / "schemes" / f"{NAME}.json"
    scheme.parent.mkdir(parents=True)
    scheme.write_text(flow_project("stand").model_dump_json(), encoding="utf-8")
    app = create_app(GuiSettings(engine_commit="c" * 40, data_dir=data, gradient_launcher=FakeLauncher(),
                                 startup_fingerprint="f", startup_physics_identity="p"))

    async def calls() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            started = await client.post(f"/api/search-jobs/schemes/{NAME}/start", json=_body())
            assert started.status_code == 200 and started.json()["state"] == "starting"
            return await client.post(f"/api/schemes/{NAME}/archive", json={})

    refused = asyncio.run(calls())
    assert refused.status_code == 409 and "正在搜尋" in refused.json()["error"]
    assert scheme.is_file()


def test_archiving_while_a_search_has_read_the_scheme_but_not_registered_yet(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審第二步第 1 組 2-15：甲按開始搜尋，伺服器已讀走方案、還在組設定（那一場還沒登記）；這時乙封存同一份。
    修前封存查不到在算的搜尋，照樣成功；甲隨後登記一場，掛在已經封存的名字底下（建回同名方案時清單會把舊房的搜尋
    列在新房下面）。讀方案那一刻就記著「準備開跑」，封存看得到、先擋；這一場照樣開得成。"""
    data = tmp_path / "data"
    scheme = data / "schemes" / f"{NAME}.json"
    scheme.parent.mkdir(parents=True)
    scheme.write_text(flow_project("stand").model_dump_json(), encoding="utf-8")
    jobs = JobManager(data, (), "c" * 40, config_path("capabilities.toml"))
    search = SearchJobs(data, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=jobs._lock)
    archive = SchemeArchive(jobs, searching=search.live)
    outcome: list[ArchivePackage | ResultMoveConflict] = []
    settings = SearchJobs.settings

    def archive_meanwhile(self: SearchJobs, read: Scheme, body: object) -> SearchSettings:
        try:
            outcome.append(archive.archive(NAME, []))
        except ResultMoveConflict as error:
            outcome.append(error)
        return settings(self, read, body)

    monkeypatch.setattr(SearchJobs, "settings", archive_meanwhile)
    started = search.start(NAME, _body())
    (archived,) = outcome
    assert isinstance(archived, ResultMoveConflict) and "正在搜尋" in str(archived)
    assert scheme.is_file() and started["scheme_id"] == NAME
