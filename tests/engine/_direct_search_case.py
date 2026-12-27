"""直解搜尋資料夾的考卷共用（#2208）：真的方案、設定、帳本與結果格式，只有「聲壓怎麼來」換成手寫目標，幾秒就跑得完一場。"""
from __future__ import annotations

import json
from pathlib import Path

from aosr.config.paths import config_path
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.geometry.patch_keys import named_materials
from aosr.gradient import direct_start
from aosr.gradient.result_documents import (
    DIRECT_PROJECT_VERSION, DirectProject, StartCheck, direct_gradient_id, file_sha256, write_json_atomic,
)
from aosr.gradient.search_steps import GradientProblem
from aosr.gradient.template_rounds import TemplateContext
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import scheme_from_document
from tests.engine._direct_case import CAVITY_M, WOOL_M, scheme_document
from tests.engine._hand_objective import HandObjective
from tests.engine._old_job_case import Record

SIGMA = 2  # θ 裡流阻率是第幾格（前兩格是釘死的棉厚與空腔）
SETTINGS, CAPABILITIES = config_path("material_gradient.toml"), config_path("capabilities.toml")


def written_project(folder: Path, **changes: object) -> DirectProject:
    """在 ``folder`` 旁邊放方案檔、在裡面寫一份直解專案檔；設定、程式與評分的指紋都是現在的，模型那幾格是編的。"""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder.parent / f"{folder.name}-scheme.json"
    path.write_text(json.dumps(scheme_document()), encoding="utf-8")
    scheme = scheme_from_document(json.loads(path.read_bytes()))
    plan = direct_start.search_plan(scheme, settings_path=SETTINGS, capabilities_path=CAPABILITIES, purpose=scheme.purpose, max_steps=None)
    point = ("0x1.0p+0",) * 3
    fields: Record = {
        "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "input_version": "v-a", "direct_model_digest": "4" * 64,
        "slab_cuts": {plan.room.searched_name: (CAVITY_M, CAVITY_M + WOOL_M)}, "refinement_target": 1e-9, "residual_limit": 1e-9,
        "start_check": StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5), "scheme_path": str(path),
        "scheme_sha256": file_sha256(path), "presets": plan.presets, "purpose": scheme.purpose, "settings_path": str(SETTINGS),
        "settings_fingerprint": plan.settings.fingerprint, "template_settings_fingerprint": plan.settings.full_fingerprint,
        "objective_settings_fingerprint": direct_start._objective_fingerprint(scheme.purpose),
        "program_fingerprint": calculation_fingerprint(capabilities_path=CAPABILITIES), "capabilities_path": str(CAPABILITIES),
        "physics_identity": "phys-hand", "mesh_hash": "mesh-hand", "source_points": {"left": point}, "receiver_points": {"main": point},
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
