"""04 結果與房間選單考卷共用（#2089）：自編的房、停在各步的挑材料工作、假的清單回覆。名字與數字全是編的，不是哪一間真的房間。"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

from playwright.sync_api import Page, Route

from aosr.gradient import folder_files
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _finish, _folder, _jobs

ROOM = NAME          # 有挑材料紀錄的那一間
OTHER = "demo-other"  # 別間：沒挑過


def two_rooms(tmp_path: Path) -> Path:
    data_dir = _data(tmp_path)
    document = json.loads(_axis_scheme().model_dump_json()) | {"scheme_id": OTHER}
    (data_dir / "schemes" / f"{OTHER}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def searched(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """這一間挑材料挑好了，等著完整重算。"""
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(ROOM, GradientRequest())
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 0)
    return jobs, str(view["job_id"])


def recalculated(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """完整重算也做完、方案匯出了，等著放進 04。"""
    jobs, job_id = searched(data_dir, launcher)
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    view = jobs.endpoint(job_id)
    exported = cast(Record, json.loads(_axis_scheme().model_dump_json())) | {"scheme_id": f"{ROOM}-gradient-0123abcd"}
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(json.dumps(exported), encoding="utf-8")
    sha = hashlib.sha256((folder / folder_files.EXPORTED_SCHEME_FILE).read_bytes()).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")
    _finish(data_dir, launcher, view, 0)
    return jobs, job_id


def row(run: str, scheme: str = ROOM, *, label: str = "照牆上貼的算一次", when: str = "2026-12-20 10:00", **more: object) -> Record:
    return {"run_id": run * 32, "scheme_id": scheme, "finished_text": when, "calculation_label": label, "selected_label": "—",
            "run_status": "done", "status_text": "完成", "scheme_text": "", "registry_text": "同一套", "calculation_text": "",
            "calculation_detail": "", "result_url": f"/results/{run * 32}"} | more


def answer_results(page: Page, base: str, rows: Callable[[], list[Record]]) -> None:
    """結果清單照 rows 回（只考頁面怎麼排，不真的算一筆結果出來）。"""
    page.route(f"{base}/api/results", lambda route: route.fulfill(json={"results": rows(), "server_notice": ""}))


def hold(page: Page, pattern: str) -> list[Route]:
    """之後打到 pattern 的請求都扣著，考卷自己決定什麼時候放。"""
    held: list[Route] = []
    page.route(pattern, lambda route: held.append(route))
    return held


def wait_held(page: Page, held: list[Route]) -> None:
    for _ in range(100):
        if held:
            return
        page.wait_for_timeout(50)
    raise AssertionError("沒攔到那一次請求")
