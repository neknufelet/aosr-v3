"""04 結果、房間選單與分區頁考卷共用（#2208）：停在各步的**直解**工作。函式名跟 :mod:`_finish_page_case`（舊流程那一份）相同。

工作紀錄、開服務、開完整重算都走產品自己的寫入端（``GradientJobs._launch``、``GradientJobs.endpoint``），只有「服務」是假的；
搜尋資料夾裡的檔由這裡寫，格式照直解那幾版。沒有一格是算出來的。名字與數字全是編的。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest

from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import (
    DIRECT_ENDPOINT_VERSION, DIRECT_PROJECT_VERSION, DIRECT_RESULT_VERSION, DirectProject, StartCheck, direct_gradient_id,
)
from aosr.gui.gradient_carry import write_carry
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import DirectPlan
from aosr.gui.gradient_records import GradientJob, dispatch_fingerprint
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._direct_case import scheme_document
from tests.engine._finish_page_case import OTHER, ROOM, current_program
from tests.engine._old_job_case import Record, compact, direct_job, write_job, write_search
from tests.engine.test_gui_gradient_jobs import _finish


def manager(data_dir: Path, launcher: FakeLauncher) -> GradientJobs:
    """這個資料夾的工作管理員；這台有兩張顯卡（考卷給的）。"""
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=lambda: 2)


def write_room(data_dir: Path, name: str) -> Scheme:
    """放一間直解收得下的自編小房（:mod:`_direct_case`）：``a`` 區還是原本的牆，只有它交給搜尋去貼材料。"""
    scheme = Scheme.model_validate(scheme_document(scheme_id=name, bare=True))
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
    document = scheme_document(scheme_id=OTHER, bare=True)
    (data_dir / "schemes" / f"{OTHER}.json").write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    return data_dir


def with_design(data_dir: Path, name: str) -> None:
    """這一間也有合法的分區做法：挑材料那一頁換到它不會被拒。"""
    write_room(data_dir, name)


def opened(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str]:
    """這一間開了一個直解搜尋，服務（假的）還在跑，搜尋資料夾還沒開出來。"""
    jobs, job_id = manager(data_dir, launcher), uuid.uuid4().hex
    _open(jobs, job_id, direct_job(job_id, ROOM, steps=[], created_at=time.time()))
    return jobs, job_id


def _open(jobs: GradientJobs, job_id: str, record: Record, *, card: int | None = None, carry_on: bool = False) -> None:
    directory = jobs.root / job_id
    (directory / "root").mkdir(parents=True)
    (directory / "steps").mkdir()
    text, _, design = jobs.inputs(ROOM)
    (directory / "scheme.json").write_text(text, encoding="utf-8")
    if design is not None:
        (directory / "design.json").write_text(design.model_dump_json(), encoding="utf-8")
    if carry_on:
        write_carry(directory)
    jobs._launch(GradientJob.model_validate_json(compact(record)), "start", ["start"], card=card)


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
    _ended(data_dir, launcher, manager(data_dir, launcher), job_id, code)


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
    jobs.endpoint(job_id)
    write_endpoint(data_dir, job_id)
    _ended(data_dir, launcher, jobs, job_id, 0)
    return jobs, job_id


def write_endpoint(data_dir: Path, job_id: str) -> None:
    """完整重算那一步留下的檔：匯出的方案與核它的那一份。"""
    folder, = (path for path in (data_dir / "gradient" / job_id / "root").iterdir() if path.is_dir())
    exported = json.loads((data_dir / "schemes" / f"{ROOM}.json").read_bytes()) | {"scheme_id": f"{ROOM}-gradient-0123abcd"}
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(json.dumps(exported), encoding="utf-8")
    sha = hashlib.sha256((folder / folder_files.EXPORTED_SCHEME_FILE).read_bytes()).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(
        json.dumps({"format_version": DIRECT_ENDPOINT_VERSION, "exported_scheme_sha256": sha}), encoding="utf-8")


# ---- 同一次開的兩份（兩張卡、兩種起點） ----

STARTS: Final = ("48K 玻璃棉（可調厚度與空腔）", "32K 玻璃棉（可調厚度與空腔）")


def pair(data_dir: Path, launcher: FakeLauncher, *, carry_on: bool = False) -> tuple[GradientJobs, list[str]]:
    """這一間一次開了兩份，兩個服務（假的）都還在跑；回工作代號，照卡的順序。"""
    jobs, batch, ids = manager(data_dir, launcher), uuid.uuid4().hex, [uuid.uuid4().hex, uuid.uuid4().hex]
    for card, (job_id, label) in enumerate(zip(ids, STARTS, strict=True)):
        record = direct_job(job_id, ROOM, steps=[], created_at=time.time() + card / 1000)
        plan = DirectPlan.model_validate_json(compact(record["plan"]))
        plan = plan.model_copy(update={"request": plan.request.model_copy(update={"device": "gpu", "gpu_index": card})})
        start_from = {"x0@a": label}
        dispatch = dispatch_fingerprint(input_version="v-a", scheme_id=ROOM, plan=plan, batch=batch, start_from=start_from)
        _open(jobs, job_id, record | {"plan": plan.model_dump(mode="json"), "batch": batch, "start_from": start_from, "dispatch": dispatch},
              card=card, carry_on=carry_on)
    return jobs, ids


def read_only_claim(data_dir: Path, job_id: str, partner: str, *, mixed: bool) -> Path:
    """一份只准看的工作，自稱跟直解的 ``partner`` 同一次：舊版的紀錄；``mixed`` 是直解那一版的紀錄、底下卻是舊流程的搜尋資料夾。"""
    directory = write_job(data_dir, job_id, ROOM, job={"batch": partner})
    write_search(directory)
    if mixed:
        steps = json.loads((directory / "job.json").read_bytes())["steps"]
        record = json.loads((data_dir / "gradient" / partner / "job.json").read_bytes()) | {"job_id": job_id, "batch": partner, "steps": steps}
        record["dispatch"] = dispatch_fingerprint(input_version=record["input_version"], scheme_id=record["scheme_id"], batch=partner,
                                                  plan=DirectPlan.model_validate_json(compact(record["plan"])), start_from=record["start_from"])
        (directory / "job.json").write_text(compact(record), encoding="utf-8")
    return directory


def write_result(data_dir: Path, job_id: str, score: float) -> None:
    """搜尋做完那一步留下的檔：專案檔，與記著搜尋自己分數的結果檔。"""
    folder = write_project(data_dir, job_id)
    (folder / folder_files.RESULT_FILE).write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION, "value": score}), encoding="utf-8")


def both_recalculated(data_dir: Path, launcher: FakeLauncher, scores: Sequence[float], *, only: Iterable[int] = (0, 1)) -> tuple[GradientJobs, list[str]]:
    """兩份的搜尋都做完；``only`` 那幾份連 04 也算好了。"""
    jobs, ids = pair(data_dir, launcher)
    for job_id, score in zip(ids, scores, strict=True):
        write_result(data_dir, job_id, score)
        _ended(data_dir, launcher, jobs, job_id, 0)
    for which in only:
        jobs.endpoint(ids[which])
        write_endpoint(data_dir, ids[which])
        _ended(data_dir, launcher, jobs, ids[which], 0)
    return jobs, ids


def judge_by(monkeypatch: pytest.MonkeyPatch, totals: Mapping[str, float], *, original: float = 20.0, state: str = "decided") -> None:
    """正式 04 的比較換成考卷給的總分；回的形狀照 ``endpoint_six.FormalVerdict``。還沒算完、停了、沒算成的照它的規矩不排名。"""
    from aosr.gui import gradient_carry

    def judge(contenders: Sequence[gradient_carry.Contender]) -> dict[str, object]:
        done = [one.name for one in contenders if one.folder is not None]
        found = ("stopped" if any(one.stopped for one in contenders) else "failed" if any(one.error for one in contenders)
                 else "incomplete" if len(done) < len(contenders) else state)
        rows = [{"name": one.name, "scores": {"total": totals[one.name]} if one.name in done else None,
                 "original_total": original if one.name in done else None} for one in contenders]
        return {"state": found, "winner": min(done, key=lambda name: totals[name]) if found == "decided" else None, "rows": rows}
    monkeypatch.setattr(gradient_carry, "formal_judge", judge)


class Chain(FakeLauncher):
    """會自動接著做的假服務層：:meth:`ends` 是「這一步的命令列結束了」，跟真的服務一樣先寫紀錄、再叫接續那一支、服務才不見。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        from aosr.gui import gradient_carry_run

        monkeypatch.setattr(gradient_carry_run, "SystemdLauncher", lambda: self)
        monkeypatch.setattr(gradient_carry_run, "card_numbers", lambda: (0, 1))
        monkeypatch.setattr(gradient_carry_run, "own_scope", lambda command: (sys.executable, "-c", "pass"))

    def ends(self, job_id: str, code: int = 0) -> None:
        from aosr.gui import gradient_carry_run

        unit, argv = next((unit, argv) for unit, argv, _, _ in reversed(self.launched) if unit.startswith(f"aosr-gradient-{job_id}-"))
        write_exit(Path(argv[3]), StepExit(exit_code=code, finished_at=time.time()))
        if "--then" in argv and code != EXIT_STOPPED:
            gradient_carry_run.main(argv[argv.index("--then") + 4:argv.index("--")])
        self.active.discard(unit)

    def opened(self) -> list[str]:
        """開過的每一步：哪一個工作的第幾步，照開的順序。"""
        return ["-".join(unit.split("-")[2:4]) for unit, *_ in self.launched]


# ---- 開跑前的檢查寫下的進度 ----

def write_check(data_dir: Path, job_id: str, done: int, *failures: tuple[str, Sequence[str]], total: int = 6) -> None:
    """計算行程寫的檢查進度（``aosr.gui.start_check.v1``）。"""
    kept = {"format_version": "aosr.gui.start_check.v1", "done": done, "total": total,
            "failures": [{"kind": kind, "surfaces": list(surfaces)} for kind, surfaces in failures]}
    (data_dir / "gradient" / job_id / "root" / "start-check.json").write_text(json.dumps(kept), encoding="utf-8")


def write_log(data_dir: Path, job_id: str, text: str, index: int = 0) -> None:
    (data_dir / "gradient" / job_id / "steps" / f"{index}.log").write_text(text, encoding="utf-8")


def timed_settings(folder: Path, hours: float) -> Path:
    """換樣板那一段給 ``hours`` 小時的搜尋設定檔：現在的設定檔只換那一個數字。"""
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    changed, count = re.subn(r"(?m)^max_seconds = \d+$", f"max_seconds = {round(hours * 3600)}", text)
    assert count == 1
    (folder / "timed.toml").write_text(changed, encoding="utf-8")
    return folder / "timed.toml"
