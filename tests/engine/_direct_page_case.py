"""04 結果、房間選單與分區頁考卷共用（#2208）：停在各步的**直解**工作。函式名跟 :mod:`_finish_page_case`（舊流程那一份）相同。

工作紀錄、開服務、開完整重算都走產品自己的寫入端（``GradientJobs._launch``、``GradientJobs.endpoint``），只有「服務」是假的；
搜尋資料夾裡的檔由這裡寫，格式照直解那幾版。沒有一格是算出來的。名字與數字全是編的。
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import DIRECT_ENDPOINT_VERSION, DIRECT_PROJECT_VERSION, DirectProject, StartCheck, direct_gradient_id
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_records import GradientJob
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._direct_case import scheme_document
from tests.engine._finish_page_case import OTHER, ROOM, current_program
from tests.engine._old_job_case import Record, compact, direct_job
from tests.engine.test_gui_gradient_jobs import _finish, _jobs


def write_room(data_dir: Path, name: str) -> Scheme:
    """放一間直解收得下的自編小房（:mod:`_direct_case`），只有貼棉那一區交給搜尋。"""
    scheme = Scheme.model_validate(scheme_document(scheme_id=name))
    for folder in ("schemes", "designs"):
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
    (data_dir / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=name, zones={"x0": {"a": ZoneDesign(mode="search")}}), scheme)
    return scheme


def one_room(tmp_path: Path) -> Path:
    write_room(tmp_path / "data", ROOM)
    return tmp_path / "data"


def two_rooms(tmp_path: Path) -> Path:
    """有紀錄的那一間，與沒最佳化過的別間（別間只有方案，沒有分區做法）。"""
    data_dir = one_room(tmp_path)
    document = scheme_document(scheme_id=OTHER)
    (data_dir / "schemes" / f"{OTHER}.json").write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    return data_dir


def with_design(data_dir: Path, name: str) -> None:
    """這一間也有合法的分區做法：挑材料那一頁換到它不會被拒。"""
    write_room(data_dir, name)


def opened(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """這一間開了一個直解搜尋，服務（假的）還在跑，搜尋資料夾還沒開出來。"""
    jobs, job_id = _jobs(data_dir, launcher), uuid.uuid4().hex
    directory = jobs.root / job_id
    (directory / "root").mkdir(parents=True)
    (directory / "steps").mkdir()
    text, _, design = jobs.inputs(ROOM)
    (directory / "scheme.json").write_text(text, encoding="utf-8")
    if design is not None:
        (directory / "design.json").write_text(design.model_dump_json(), encoding="utf-8")
    record = direct_job(job_id, ROOM, steps=[], created_at=time.time())
    jobs._launch(GradientJob.model_validate_json(compact(record)), "start", ["start"])
    return jobs, job_id


def write_project(data_dir: Path, job_id: str, **changes: object) -> Path:
    """替這一跑寫一份格式完整的直解專案檔，記的每一樣都跟現在相同（接得起來）；``changes`` 換掉其中幾格。回搜尋資料夾。"""
    directory = data_dir / "gradient" / job_id
    physics, program = current_program()
    point = ("0x1.0p+0",) * 3
    fields: Record = {
        "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "input_version": "v-a", "direct_model_digest": "4" * 64,
        "slab_cuts": {"x0@a": (0.05, 0.1)}, "refinement_target": 1e-13, "residual_limit": 1e-9,
        "start_check": StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5),
        "scheme_path": str(directory / "scheme.json"), "scheme_sha256": hashlib.sha256((directory / "scheme.json").read_bytes()).hexdigest(),
        "presets": ("x", None), "purpose": "stereo", "settings_path": str(config_path("material_gradient.toml")),
        "settings_fingerprint": "1" * 64, "template_settings_fingerprint": "2" * 64, "objective_settings_fingerprint": "3" * 64,
        "program_fingerprint": program, "capabilities_path": str(config_path("capabilities.toml")), "physics_identity": physics,
        "mesh_hash": "mesh", "source_points": {"left": point}, "receiver_points": {"main": point}, "engine_commit": None,
        "started_at": "2026-12-27T09:25:00+08:00"} | changes
    name = direct_gradient_id(DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields}))
    project = DirectProject.model_validate({**fields, "gradient_id": name})  # 這一份假的也要是產品讀得進來的格式
    folder = directory / "root" / name
    folder.mkdir(exist_ok=True)
    (folder / folder_files.PROJECT_FILE).write_text(project.model_dump_json(), encoding="utf-8")
    return folder


def _ended(data_dir: Path, launcher: FakeLauncher, jobs: GradientJobs, job_id: str, code: int) -> None:
    _finish(data_dir, launcher, jobs.get(job_id), code)


def ended(data_dir: Path, launcher: FakeLauncher, job_id: str, code: int = 0) -> None:
    """網頁自己開的那一跑結束了（假服務收掉，寫下離開碼）。"""
    _ended(data_dir, launcher, _jobs(data_dir, launcher), job_id, code)


def searched(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """這一間最佳化材料做好了，等著完整重算。"""
    jobs, job_id = opened(data_dir, launcher)
    write_project(data_dir, job_id)
    _ended(data_dir, launcher, jobs, job_id, 0)
    return jobs, job_id


def started(data_dir: Path, launcher: FakeLauncher) -> None:
    """這一間正在最佳化材料。"""
    opened(data_dir, launcher)


def failed(data_dir: Path, launcher: FakeLauncher) -> None:
    """這一間最佳化材料沒算成（那一支程式自己結束，代號 1）。"""
    _ended(data_dir, launcher, *opened(data_dir, launcher), 1)


def halted(data_dir: Path, launcher: FakeLauncher, *, code: int = EXIT_STOPPED, changes: Record | None = None) -> str:
    """這一間最佳化到一半停了（``code`` 1 是沒算成）；專案檔照 :func:`write_project`。"""
    jobs, job_id = opened(data_dir, launcher)
    write_project(data_dir, job_id, **(changes or {}))
    _ended(data_dir, launcher, jobs, job_id, code)
    return job_id


def recalculated(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """完整重算也做完、方案匯出了，等著放進 04。"""
    jobs, job_id = searched(data_dir, launcher)
    folder, = (data_dir / "gradient" / job_id / "root").iterdir()
    view = jobs.endpoint(job_id)
    exported = json.loads((data_dir / "schemes" / f"{ROOM}.json").read_bytes()) | {"scheme_id": f"{ROOM}-gradient-0123abcd"}
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(json.dumps(exported), encoding="utf-8")
    sha = hashlib.sha256((folder / folder_files.EXPORTED_SCHEME_FILE).read_bytes()).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(
        json.dumps({"format_version": DIRECT_ENDPOINT_VERSION, "exported_scheme_sha256": sha}), encoding="utf-8")
    _finish(data_dir, launcher, view, 0)
    return jobs, job_id
