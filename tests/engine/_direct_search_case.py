"""直解搜尋資料夾的考卷共用（#2208）：真的方案、設定、帳本與結果格式，只有「聲壓怎麼來」換成手寫目標，幾秒就跑得完一場。

可調材料是考卷自己的一種：棉厚與空腔釘死，只有流阻率在三個規格之間走，手寫的分數曲線才算得出每一步。產品的材料家族走同一支
設定程式，在 ``test_direct_plan.py`` 考。
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from aosr.config.material_gradient import DescentSettings, FamilySettings, WoolVariableSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import named_materials
from aosr.gradient import direct_plan, direct_start
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.formal_04 import formal_context
from aosr.gradient.result_documents import (
    DIRECT_PROJECT_VERSION, DirectProject, StartCheck, StartRequest, direct_gradient_id, file_sha256, write_json_atomic,
)
from aosr.gradient.search_steps import GradientProblem, start_search
from aosr.gradient.template_rounds import TemplateContext
from aosr.materials.construction_models import AirLayer, Assembly
from aosr.materials.search_library import LibraryPreset, SearchMaterials
from aosr.reporting.scheme import Scheme, scheme_from_document
from tests.engine._direct_case import CAVITY_M, NAMES, WOOL_M, scheme_document, wool
from tests.engine._hand_objective import HandObjective
from tests.engine._old_job_case import Record

SIGMA = 2  # θ 裡流阻率是第幾格（前兩格是釘死的棉厚與空腔）
SPECS, START = (8000.0, 12000.0, 16000.0), 12000.0
BACKTRACKS = 20  # 第一步縮到底最多折半幾次
SEARCHED, FAMILY, PRESET = "x0@a", "hand_wool", "hand_wool_on_wall"
SETTINGS, CAPABILITIES = config_path("material_gradient.toml"), config_path("capabilities.toml")


def hand_materials(inputs: direct_plan.SearchInputs) -> SearchMaterials:
    """產品設定換成只有這一種材料；步數、重調、候選、換樣板照產品。流阻率的數字比公尺大很多，步長與「斜率夠平」照範圍寬度換算：
    第一步就跨得過整段（之後靠投影與回溯縮回來），整段差不到百萬分之一才算平。"""
    family = FamilySettings(
        id=FAMILY, presets=(PRESET,), thicknesses_m=(WOOL_M,), cavity_range_m=(CAVITY_M, CAVITY_M), max_total_depth_m=WOOL_M + CAVITY_M,
        template_preset=PRESET, initial_thickness_m=WOOL_M, initial_cavity_m=CAVITY_M,
        extra=(WoolVariableSettings(layer=1, field="flow_resistivity_pa_s_m2", range_m=(SPECS[0], SPECS[-1]), choices_m=SPECS, initial_m=START),))
    product = load_material_gradient_settings(Path(inputs.settings_path))
    span = SPECS[-1] - SPECS[0]
    flat = 1e-6 / span
    descent = DescentSettings.model_validate(product.descent.model_dump() | {
        "gradient_norm_stop": flat, "initial_step": span / flat, "min_step": span / flat * product.descent.backtrack_ratio**BACKTRACKS})
    settings = product.model_copy(update={"family": (family,), "descent": descent})
    built = Assembly(layers=(wool(START), AirLayer(thickness_m=CAVITY_M)), backing="rigid")
    return direct_plan.this_run(SearchMaterials(settings, (LibraryPreset(id=PRESET, material=built.model_dump(), scattering=None),), ()), inputs, ())


@contextmanager
def one_plan() -> Iterator[None]:
    """這一段裡可調材料是 :func:`hand_materials`；同一份方案、同一組輸入的計畫只真的算一次（一次約 1.2 秒，跟資料夾、時鐘、帳本都無關），
    之後給同一份。

    核對輸入（指紋、摘要、每片做法）每次照跑，考的東西一件不少；方案或輸入換了就重算。要在雙精度已開時叫到第一次。"""
    real = direct_start.search_plan
    kept: dict[tuple[object, ...], direct_start.SearchPlan] = {}

    def shared(scheme: Scheme, inputs: direct_plan.SearchInputs, *, source_version: str) -> direct_start.SearchPlan:
        names = (name for name in vars(direct_plan.SearchInputs) if not name.startswith("_"))
        key = (scheme.model_dump_json(), *(repr(getattr(inputs, name)) for name in names))
        if key not in kept:
            kept[key] = real(scheme, inputs, source_version=source_version)
        return kept[key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_plan, "snapshot_materials", hand_materials)
        patch.setattr(direct_start, "search_plan", shared)
        yield


def hand_request(scheme: Path, purpose: str) -> StartRequest:
    """這一場的輸入：``x0@a`` 從考卷那一種棉開始、貼在原牆上，其餘六片照方案。"""
    return StartRequest(
        input_version="v-a", scheme_path=str(scheme), purpose=purpose, settings_path=str(SETTINGS), capabilities_path=str(CAPABILITIES),
        engine_commit="c" * 40, presets=tuple(PRESET if name == SEARCHED else None for name in NAMES), mount="on_wall",
        fixed_surfaces={name: "scheme-material" for name in sorted(NAMES) if name != SEARCHED}, allowed_targets={SEARCHED: (FAMILY,)})


def written_project(folder: Path, **changes: object) -> DirectProject:
    """在 ``folder`` 旁邊放方案檔、在裡面寫一份直解專案檔；設定、程式與評分的指紋都是現在的，模型那幾格是編的。"""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder.parent / f"{folder.name}-scheme.json"
    path.write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    scheme = scheme_from_document(json.loads(path.read_bytes()))
    request = hand_request(path, scheme.purpose)
    plan = direct_start.search_plan(scheme, request, source_version=file_sha256(path))
    point, version = ("0x1.0p+0",) * 3, formal_context(scheme.purpose, capabilities_path=CAPABILITIES, engine_commit=None).version
    fields: Record = request.model_dump(exclude={"format_version", "settings_fingerprint", "materials_path", "model_cache", "may_clean_cache"}) | {
        "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "direct_model_digest": "4" * 64, "materials_path": None,
        "slab_cuts": plan.cuts_m, "refinement_target": 1e-9, "residual_limit": 1e-9,
        "start_check": StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5),
        "scheme_sha256": file_sha256(path), "settings_fingerprint": plan.setup.settings.fingerprint,
        "template_settings_fingerprint": plan.setup.settings.full_fingerprint,
        "objective_settings_fingerprint": direct_start._objective_fingerprint(scheme.purpose), "program_fingerprint": version.program_fingerprint,
        "physics_identity": version.physics_identity, "mesh_hash": "mesh-hand", "source_points": {"left": point}, "receiver_points": {"main": point},
        "started_at": "2026-12-27T09:25:00+08:00"} | changes
    name = direct_gradient_id(DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields}))
    project = DirectProject.model_validate({**fields, "gradient_id": name})
    write_json_atomic(folder / PROJECT_FILE, project)
    return project


def searched(folder: Path, best: float) -> Path:
    """跑完的一場搜尋：從 12000 起步，手寫的分數在 ``best`` 最低，選定的就是那個流阻率。"""
    scores = [[sigma, 13.0 + abs(sigma - best) / 8000.0] for sigma in SPECS]
    start_search(folder, hand_problem(written_project(folder, input_version=f"v-{best:g}"), HandObjective({SIGMA: scores})), should_stop=None)
    return folder


def hand_problem(project: DirectProject, objective: HandObjective) -> GradientProblem:
    """跟 ``direct_start.problem_for`` 交給搜尋的同一整包，只有目標函式換成手寫的。"""
    plan = direct_start.check_inputs(project)
    setup = plan.setup
    context = TemplateContext(setup.settings, setup.table, named_materials(setup.room.kept), lambda designs: objective, setup.mount, setup.fixed,
                              max_depths=setup.caps, allowed=setup.allowed, ties=setup.ties, ranges=setup.ranges or None)
    return GradientProblem(setup.designs, setup.settings, objective, direct_start._header(plan, project), setup.room.kept, context,
                           project.gradient_id)
