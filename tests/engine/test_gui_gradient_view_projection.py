"""#2208 K3：``GET /api/gradient/jobs`` 兩種格式——帶 ``X-AOSR-View: 1`` 的最佳化材料新頁、沒帶的共用頁。

新頁列得到舊工作、標唯讀、不送資料夾與內部路徑；共用頁格式照舊、不列只准看的工作（收尾清單會自己替做完沒採用的畫採用鍵）。
單筆網址兩種標頭都走正式網頁；清單網址正式網頁目前由「先準備資料」那一層接管，這裡直接考工作管理那一層的路由。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from aosr.gradient import folder_files
from aosr.gui.gradient_jobs import GradientJobs, gradient_routes
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._old_job_case import OLD_TEXT, Record, compact, nothing_written, write_job, write_search
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._gradient_gui_cases import NAME, _jobs

OLD, SHORT, STRANGE = "1" * 32, "2" * 32, "3" * 32
VIEW = {"X-AOSR-View": "1"}
ITEM = {"scheme_id", "job_id", "state", "state_text", "read_only", "progress", "scores", "actions", "action_labels", "error", "result_url",
        "created_at", "spent_s", "run"}


@pytest.fixture
def jobs(tmp_path: Path) -> GradientJobs:
    data_dir = _direct_data(tmp_path)
    write_search(write_job(data_dir, OLD, NAME))
    write_job(data_dir, SHORT, NAME, codes=(1,), job={"created_at": 1_790_000_005.0})
    strange = data_dir / "gradient" / STRANGE
    strange.mkdir()
    (strange / "job.json").write_text(compact({"schema_version": "aosr.gui.gradient_job.v9"}), encoding="utf-8")
    return _jobs(data_dir, FakeLauncher())


def _get(jobs: GradientJobs, url: str, headers: dict[str, str]) -> httpx.Response:
    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=Starlette(routes=gradient_routes(jobs)))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            return await client.get(url, headers=headers)
    return asyncio.run(go())


def test_the_new_page_lists_old_jobs_as_read_only(jobs: GradientJobs) -> None:
    with nothing_written(jobs.data_dir):
        answer = _get(jobs, "/api/gradient/jobs", VIEW)
    body: Record = answer.json()
    assert set(body) == {"version", "jobs", "busy", "busy_by", "busy_problem", "cards"} and body["version"] == 1 and body["busy"] is False
    assert body["busy_by"] is None and body["cards"] is None
    items = {item["job_id"]: item for item in answer.json()["jobs"]}
    assert set(items) == {OLD, SHORT, STRANGE} and all(set(item) == ITEM and item["read_only"] is True for item in items.values())
    assert items[OLD]["state_text"] == OLD_TEXT and items[OLD]["scores"] == {"search": 12.5, "stage_four": None, "original": None}
    allowed = {job_id: {name for name, given in item["actions"].items() if given} for job_id, item in items.items()}
    assert allowed == {OLD: {"recompute"}, SHORT: set(), STRANGE: set()}
    assert items[OLD]["action_labels"].keys() == {"recompute"}
    assert items[OLD]["created_at"] == 1_790_000_000.0 and items[STRANGE]["created_at"] is None and items[STRANGE]["spent_s"] is None
    assert items[STRANGE]["state"] == "unknown" and items[STRANGE]["state_text"] == folder_files.UNKNOWN_TEXT


def test_the_new_page_gets_no_internal_paths(jobs: GradientJobs) -> None:
    """不送資料夾、命令列、服務名、替身與裝置。"""
    for url in ("/api/gradient/jobs", f"/api/gradient/jobs/{OLD}"):
        text = json.dumps(_get(jobs, url, VIEW).json(), ensure_ascii=False)
        for secret in (str(jobs.data_dir), "aosr-gradient-", "argv", "surrogate", "gpu", "device", "folder"):
            assert secret not in text, (url, secret)


def test_shared_pages_keep_their_shape_without_the_read_only_jobs(jobs: GradientJobs) -> None:
    """沒帶標頭、或帶了別的值：格式照舊，舊工作不列。單筆照舊讀得到，只是動作全關。"""
    for headers in ({}, {"X-AOSR-View": "2"}):
        body = _get(jobs, "/api/gradient/jobs", headers).json()
        assert body["jobs"] == [] and {"busy", "busy_problem"} <= set(body) and "version" not in body
    one = _get(jobs, f"/api/gradient/jobs/{OLD}", {}).json()
    assert one["actions"] == {"stop": False, "resume": False, "endpoint": False} and one["state_text"] == OLD_TEXT and "version" not in one


@pytest.mark.parametrize("url", ("/api/gradient/jobs", f"/api/gradient/jobs/{OLD}"))
def test_both_shapes_are_never_cached_together(jobs: GradientJobs, url: str) -> None:
    """同一個網址看標頭回兩種：快取要分開，而且會變的狀態不准存。"""
    for headers in ({}, VIEW):
        answer = _get(jobs, url, headers)
        assert answer.headers["vary"] == "X-AOSR-View" and answer.headers["cache-control"] == "no-store"


def test_a_missing_job_answers_404_in_both_shapes(jobs: GradientJobs) -> None:
    assert [_get(jobs, f"/api/gradient/jobs/{'9' * 32}", headers).status_code for headers in ({}, VIEW)] == [404, 404]
