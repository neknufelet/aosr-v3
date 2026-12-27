"""直解搜尋資料夾的考卷共用（#2208）：真的方案、設定、帳本與結果格式，只有「聲壓怎麼來」換成手寫目標，幾秒就跑得完一場。"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.formal_04 import formal_context
from aosr.geometry.patch_keys import named_materials
from aosr.gradient import direct_start
from aosr.gradient.result_documents import (
    DIRECT_PROJECT_VERSION, DirectProject, StartCheck, direct_gradient_id, file_sha256, write_json_atomic,
)
from aosr.gradient.search_steps import GradientProblem
from aosr.gradient.template_rounds import TemplateContext
from aosr.reporting.scheme import Scheme, scheme_from_document
from tests.engine._direct_case import CAVITY_M, WOOL_M, scheme_document
from tests.engine._hand_objective import HandObjective
from tests.engine._old_job_case import Record

SIGMA = 2  # θ 裡流阻率是第幾格（前兩格是釘死的棉厚與空腔）
SETTINGS, CAPABILITIES = config_path("material_gradient.toml"), config_path("capabilities.toml")


@contextmanager
def one_plan() -> Iterator[None]:
    """這一段裡同一份方案、同一組參數的設計清單與評分常數只真的算一次（一次約 1.2 秒，跟資料夾、時鐘、帳本都無關），之後給同一份。

    核對輸入（指紋、摘要、每片做法）每次照跑，考的東西一件不少；方案或參數換了就重算。要在雙精度已開時叫到第一次。"""
    real = direct_start.search_plan
    kept: dict[tuple[object, ...], direct_start.SearchPlan] = {}

    def shared(scheme: Scheme, *, settings_path: Path, capabilities_path: Path, purpose: str, max_steps: int | None) -> direct_start.SearchPlan:
        key = (scheme.model_dump_json(), settings_path, capabilities_path, purpose, max_steps)
        if key not in kept:
            kept[key] = real(scheme, settings_path=settings_path, capabilities_path=capabilities_path, purpose=purpose, max_steps=max_steps)
        return kept[key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "search_plan", shared)
        yield


def written_project(folder: Path, **changes: object) -> DirectProject:
    """在 ``folder`` 旁邊放方案檔、在裡面寫一份直解專案檔；設定、程式與評分的指紋都是現在的，模型那幾格是編的。"""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder.parent / f"{folder.name}-scheme.json"
    path.write_text(json.dumps(scheme_document()), encoding="utf-8")
    scheme = scheme_from_document(json.loads(path.read_bytes()))
    plan = direct_start.search_plan(scheme, settings_path=SETTINGS, capabilities_path=CAPABILITIES, purpose=scheme.purpose, max_steps=None)
    point, version = ("0x1.0p+0",) * 3, formal_context(scheme.purpose, capabilities_path=CAPABILITIES, engine_commit=None).version
    fields: Record = {
        "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "input_version": "v-a", "direct_model_digest": "4" * 64,
        "slab_cuts": {plan.room.searched_name: (CAVITY_M, CAVITY_M + WOOL_M)}, "refinement_target": 1e-9, "residual_limit": 1e-9,
        "start_check": StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5), "scheme_path": str(path),
        "scheme_sha256": file_sha256(path), "presets": plan.presets, "purpose": scheme.purpose, "settings_path": str(SETTINGS),
        "settings_fingerprint": plan.settings.fingerprint, "template_settings_fingerprint": plan.settings.full_fingerprint,
        "objective_settings_fingerprint": direct_start._objective_fingerprint(scheme.purpose),
        "program_fingerprint": version.program_fingerprint, "capabilities_path": str(CAPABILITIES),
        "physics_identity": version.physics_identity, "mesh_hash": "mesh-hand", "source_points": {"left": point}, "receiver_points": {"main": point},
        "engine_commit": "c" * 40, "started_at": "2026-12-27T09:25:00+08:00", "mount": "on_wall", "fixed_surfaces": plan.fixed, "device": "cpu",
        "allowed_targets": plan.allowed} | changes
    name = direct_gradient_id(DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields}))
    project = DirectProject.model_validate({**fields, "gradient_id": name})
    write_json_atomic(folder / PROJECT_FILE, project)
    return project


def hand_problem(project: DirectProject, objective: HandObjective) -> GradientProblem:
    """跟 ``direct_start.opened_problem`` 交給搜尋的同一整包，只有目標函式換成手寫的。"""
    plan = direct_start.check_inputs(project)
    context = TemplateContext(plan.settings, plan.table, named_materials(plan.room.kept), lambda designs: objective, "on_wall", plan.fixed,
                              allowed=plan.expanded)
    return GradientProblem(plan.designs, plan.settings, objective, direct_start._header(plan, project), plan.room.kept, context, project.gradient_id)
