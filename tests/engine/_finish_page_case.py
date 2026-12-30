"""04 結果與房間選單考卷共用（#2089）：自編的房、停在各步的最佳化材料工作、假的清單回覆。名字與數字全是編的，不是哪一間真的房間。"""
from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

from playwright.sync_api import Page, Route

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.zone_design import write_design
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult, save_result
from tests.engine.test_gui_gradient_browser import _data
from tests.engine._gradient_gui_cases import _axis_scheme, NAME, SEARCH, Record, _design, _finish, _folder, _jobs
from tests.engine._fake_launcher import FakeLauncher

ROOM = NAME          # 有最佳化材料紀錄的那一間
OTHER = "demo-other"  # 別間：沒最佳化過
DIGEST = "d" * 64    # 自編的替身摘要
OLD_PHYSICS = "phys-v1:" + "0" * 64  # 舊程式的物理身分（自編）


def two_rooms(tmp_path: Path) -> Path:
    data_dir = _data(tmp_path)
    document = json.loads(_axis_scheme().model_dump_json()) | {"scheme_id": OTHER}
    (data_dir / "schemes" / f"{OTHER}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def one_room(tmp_path: Path) -> Path:
    return _data(tmp_path)


def searched(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """這一間最佳化材料做好了，等著完整重算。"""
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(ROOM, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 0)
    return jobs, str(view["job_id"])


def started(data_dir: Path, launcher: FakeLauncher) -> None:
    """這一間正在最佳化材料。"""
    _jobs(data_dir, launcher).start(ROOM, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def failed(data_dir: Path, launcher: FakeLauncher) -> None:
    """這一間最佳化材料沒算成（那一支程式自己結束，代號 1）。"""
    _finish(data_dir, launcher, _jobs(data_dir, launcher).start(ROOM, GradientRequest()), 1)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


@functools.cache
def current_program() -> tuple[str, str]:
    """現在這一份程式的物理身分與計算程式指紋（整輪考卷不會變，算一次）。"""
    table = config_path("capabilities.toml")
    return (physics_identity(capabilities=load_capabilities(table),
                             directivity=load_directivity_defaults(config_path("directivity_defaults.toml"))),
            calculation_fingerprint(capabilities_path=table))


def write_project(data_dir: Path, view: Record, **changes: object) -> Path:
    """替這一跑寫一份格式完整的 ``project.json``，記的每一樣都跟現在相同（接得起來）；``changes`` 換掉其中幾格。
    替身說明檔補成有摘要的。回搜尋資料夾。"""
    directory = data_dir / "gradient" / str(view["job_id"])
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    surrogate = Path(job["surrogate"])
    manifest_path(surrogate).write_text(json.dumps({"manifest_sha256": DIGEST}), encoding="utf-8")
    folder = directory / "root" / ("f" * 32)
    folder.mkdir(parents=True, exist_ok=True)
    physics, program = current_program()
    project: Record = {
        "format_version": "aosr.material_gradient_project.v1", "gradient_id": "f" * 32,
        "scheme_path": str(directory / "scheme.json"),
        "scheme_sha256": hashlib.sha256((directory / "scheme.json").read_bytes()).hexdigest(),
        "surrogate_path": str(surrogate), "surrogate_manifest_sha256": DIGEST,
        "receipt_path": str(receipt_path(surrogate)),
        "receipt_sha256": hashlib.sha256(receipt_path(surrogate).read_bytes()).hexdigest(),
        "presets": ["x"] * 6, "purpose": "stereo", "settings_path": str(config_path("material_gradient.toml")),
        "settings_fingerprint": "1" * 64, "template_settings_fingerprint": "2" * 64, "program_fingerprint": program,
        "capabilities_path": str(config_path("capabilities.toml")), "physics_identity": physics, "mesh_hash": "mesh",
        "source_points": {}, "receiver_points": {}, "engine_commit": None, "started_at": "2026-12-22T09:25:00+08:00"}
    (folder / folder_files.PROJECT_FILE).write_text(json.dumps(project | changes), encoding="utf-8")
    return folder


def halted(data_dir: Path, launcher: FakeLauncher, *, code: int = EXIT_STOPPED, changes: Record | None = None) -> str:
    """這一間最佳化到一半停了（``code`` 1 是沒算成）；``project.json`` 照 :func:`write_project`。"""
    view = _jobs(data_dir, launcher).start(ROOM, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    write_project(data_dir, view, **(changes or {}))
    _finish(data_dir, launcher, view, code)
    return str(view["job_id"])


def add_rooms(data_dir: Path, names: list[str]) -> None:
    """再放幾間，照順序一間比一間新。"""
    for index, name in enumerate(names):
        path = data_dir / "schemes" / f"{name}.json"
        path.write_text(json.dumps(json.loads(_axis_scheme().model_dump_json()) | {"scheme_id": name}), encoding="utf-8")
        os.utime(path, (1700000000 + index, 1700000000 + index))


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


def with_design(data_dir: Path, name: str) -> None:
    """這一間也有合法的分區做法：挑材料那一頁換到它不會被拒。"""
    write_design(data_dir, _design(SEARCH).model_copy(update={"scheme_id": name}), _axis_scheme().model_copy(update={"scheme_id": name}))


def named_result(result: SchemeResult, name: str) -> SchemeResult:
    return result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})


def save_named_result(data_dir: Path, result: SchemeResult, name: str, run: str) -> None:
    """替 name 這一間存一份「照牆上貼的算一次」的結果（內容是合成的）。"""
    (data_dir / "results").mkdir(exist_ok=True)
    save_result(named_result(result, name), data_dir / "results" / f"{run * 32}.json")


def mark_baseline(data_dir: Path, run: str, design: str) -> None:
    """run 那一跑是替 design 那一跑另算的原牆基準：執行紀錄照 zone_result_routes.py 開算時寫的那樣記，標籤由伺服器自己給。"""
    (data_dir / "runs").mkdir(exist_ok=True)
    (data_dir / "runs" / f"{run * 32}.json").write_text(json.dumps(
        {"run_id": run * 32, "status": "done", "started_at": 1.0, "finished_at": 2.0, "exit_code": 0,
         "zone_baseline_for": design * 32, "stderr_path": str(data_dir / "runs" / f"{run * 32}.stderr")}), encoding="utf-8")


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
