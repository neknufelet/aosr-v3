"""牆面材料梯度搜尋的產品接線（#561 辛一）：從資料夾裡的 ``project.json`` 重建目標、把整條鏈跑完、寫帳本與結果。
整條：每面樣板當起點 → 連續下降（投影到盒界 ∩ 總深度）→ 取規格 → 空腔聯合重調 → 候選確認迴圈（庚二）
→ 換樣板（庚三，``template_segment``，寫 ``templates.jsonl``）→ 寫結果。
前段三段照帳本的 ``_PRE_LOOP_ORDER``（descent、snap、retune）分三批寫，迴圈交給 ``material_gradient_loop``；
帳本是唯一的接續來源。前段是一個單位：帳本前段沒有以「收好的重調段」結尾（沒有帳本、只有標頭、
只到下降或取規格、重調沒寫完），接續就截到標頭、從頭重跑前段；前段完整或已進迴圈就交給 ``resume_rounds``。
接續看資料夾在哪一段：``ledger.jsonl`` 沒收尾就接庚二（這時 ``templates.jsonl`` 在是矛盾、拒收）；收尾了、``templates.jsonl``
不在就開換樣板段（以庚二收尾那一列的 θ 與 ``project.json`` 的六面當起點）；在就接它。

重建目標要在雙精度已開的行程裡（子行程入口 ``aosr.gradient.worker`` 核過才叫這裡）。替身一律經准用閘門
（``load_validated_reduced``，兩把尺從精度契約登記簿讀），而且要對得上 ``project.json`` 記的網格雜湊、物理身分、
manifest 摘要與驗證收據摘要；方案檔與搜尋設定也要跟記的雜湊、指紋相同，任何一格不同就拒收、不跑。
替身的喇叭與座位要跟方案逐一對上（座位照方案座位組的順序）：目標常數照座位組的索引取替身的列，
順序不同會默默算錯座位。位置也要對上（審查 B1）：網格雜湊與物理身分都不含喇叭與座位座標，同一間房把喇叭移 0.1 m
拿舊替身會照樣過閘門、目標靜默算錯；所以開始、接續（父行程與子行程）都把方案的座標（``float.hex()``）交給閘門，
跟驗證收據記的逐名逐座標比，``project.json`` 也記一份。

``stop`` 記號（:func:`stop_requested`）在每兩次求值之間查一次，為真拋 ``SearchStopped``；帳本停在最後一列寫完整的地方，
不寫停止原因（迴圈停止原因是封閉集合，不含「人叫停」）。狀態檔與結果檔只由子行程寫，寫完整檔再換名（原子）。
``result.json``（v3）是交給終點的接口：**最後的**整房配置（換樣板帳本最後一列決定）的每面 preset、厚度與空腔
（公尺；空腔 0 照記 0、沒有空腔層記 None）、材料摘要、變數名、θ 的 hex、值與分項；庚二與換樣板兩段各自的停止原因、輪數、
求值次數與帳本摘要；終點完整模型重算、量大峰、材料匯出在 ``endpoint_run``。
preset 寫 none 的面是「不貼、保留方案原本的牆」（#561 辛三）：每面設計帶方案那一面原本的材料（:func:`scene_wall_materials`），
從替身鏈起就用它的阻抗，不是剛性。

#561 壬一（老闆 2026-10-30 拍 B）：梯度目標＝第一階段兩分項合分＋權重 × 大峰代理（``scoring.gradient_objective_jax``）。
``result.json`` 升 v4：``value`` 是新合分，另帶 ``screening_total``（舊合分）與三分項（含代理）；報告讀得回 v3（沒有代理）。
``project.json`` 多記梯度目標設定指紋（``objective_settings_fingerprint``：登記簿那三格加第一階段設定），資料夾名也算進去；
接續時重算比對，沒記（加代理之前開始的）或不同就拒收、講明梯度目標加了大峰代理項要重跑。

#990：安裝方式（``mount``，每次搜尋一個值）。``on_wall`` 是「貼在原牆上」：貼樣板的面新增層背後接那一面原本的牆
（:func:`scene_wall_materials`），換樣板沿用；``rigid`` 是原本的行為。新方式的分數不准沿用舊的：資料夾名只在非剛背時
多雜湊 ``"mount"``（剛背逐位不變）；``project.json`` 記 ``mount``（剛背不寫、缺這一格讀成剛背，舊資料夾照舊接續），
接續時跟帳本標頭逐格比（標頭也記安裝方式）。``result.json``：剛背照舊寫 v4（逐位等於加這一格之前，v4 就是剛背的
正式結果，終點照收）；貼在原牆上寫 v5，每面記安裝方式、摘要是貼牆構造的。v3 只准報告讀。
#2142（Florian 2026-12-24「改成一樣」）：低頻那一類換成跟 02、04 同一把的三項低頻尺，搜尋總分不再混大峰代理；
目標指紋 v3、帳本 v7、換樣板帳本 v4、結果 v8／v9。舊尺的資料夾照樣讀得回來，但不接續、不補算終點。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import jax
import numpy as np
from pydantic import TypeAdapter

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import (
    MaterialGradientSettings, load_material_gradient_settings, with_max_steps,
)
from aosr.config.paths import config_path
from aosr.config.construction_environment import construction_environment
from aosr.config.precision_contracts import default_precision_contracts_path, load_precision_contracts
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.gpu import single_precision_constants
from aosr.gradient.gpu_preflight import ensure_start_precision
from aosr.gradient.frequency_batch import frequency_batch_for
from aosr.gradient.start_config import (
    designs_for as designs_for, presets_table as presets_table, scene_wall_materials as scene_wall_materials,
)
from aosr.gradient.surrogate_guard import (
    SchemePoints as SchemePoints, check_same_points as _check_same_points, scheme_points_hex as scheme_points_hex,
    check_surrogate_axis_covers_scoring as check_surrogate_axis_covers_scoring, require_matching_patches,
)
from aosr.gradient.fixed_surfaces import (
    expanded_allowed_targets, expanded_ranges, fixed_targets_of,
)
from aosr.gradient.ties import check_ties_against_start
from aosr.gradient.material_gradient import (
    ChainObjective, StopCheck, SurfaceDesign,
)
from aosr.gradient.material_gradient_ledger import (
    OLD_RULER_RERUN_TEXT, PROXY_RERUN_TEXT, SCORED_RANGE_RERUN_TEXT, MaterialGradientHeader, header_for, read_ledger, write_ledger,
)
from aosr.gradient.template_ledger import (
    TemplateHeader,
)
from aosr.gradient.template_rounds import TemplateContext
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import FixedEntry
from aosr.materials.search_library import (
    PresetMaterial, SearchEntry, SearchMaterials, fixed_candidates, read_snapshot_entries, refuse_family_clash, with_user_materials,
    with_user_presets,
)
from aosr.gradient.boundary import (
    BoundaryKey, named_materials, scheme_corner_scattering, scheme_patch_keys, surface_ids,
)
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_receipt import HoldoutRulers, ReducedModelNotValidated, Ruler, load_validated_reduced, receipt_path
from aosr.gradient.surrogate_retired import located_surrogate
from aosr.gradient.surrogate_scoring_change import scoring_changes, scoring_refusal
from aosr.reporting.fem_reduced_scheme import scheme_fixed_fields
from aosr.reporting.stage_three_plan import checked_corner_ties
from aosr.reporting.scheme_coordinates import wall_materials_from_inputs
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.gradient_objective_jax import (
    GradientObjectiveConstants, gradient_objective_constants,
)
from aosr.scoring.gradient_objective_settings import (
    GradientObjectiveSettings, gradient_objective_settings, legacy_gradient_objective_settings, old_ruler_objective_fingerprint,
)
from aosr.scoring.six_category_jax import build_constants
from aosr.gradient.six_category_chain import six_category_chain_objective
from aosr.gradient.six_category_gpu import double_precision_score_arrays
from aosr.gradient.patch_merge import MergedDeviceConstants, merged_device_constants, search_patch_groups
from aosr.physics.fem_reduced_jax import ReducedConstants, reduced_constants
# 跟怎麼求解無關的編排住 search_steps、使用者材料的核對住 material_checks（#2208）；原名明示再匯出。
from aosr.gradient import search_steps
from aosr.gradient.material_checks import check_user_families as check_user_families
from aosr.gradient.search_steps import (
    final_designs as final_designs, _fresh as _fresh, GradientProblem as GradientProblem, Layout as Layout,
    ledger_closed as ledger_closed, ledger_progress as ledger_progress, _pre_loop as _pre_loop,
    pre_loop_complete as pre_loop_complete, _resume as _resume, stop_requested as stop_requested, surface_specs as surface_specs,
    template_header_for as template_header_for, _template_segment as _template_segment, template_start as template_start,
)
# 兩份檔的型別、版本代號與摘要住 search_documents（#1628 拆出去）；原名明示再匯出，既有呼叫端不必跟著改。
from aosr.gradient.search_documents import (
    BAND_RULER as BAND_RULER, FREQUENCY_RULER as FREQUENCY_RULER, LEGACY_RESULT_VERSION as LEGACY_RESULT_VERSION,
    LEGACY_RESULT_VERSIONS as LEGACY_RESULT_VERSIONS,
    LOW_FREQUENCY_MOUNTED_RESULT_VERSION as LOW_FREQUENCY_MOUNTED_RESULT_VERSION,
    LOW_FREQUENCY_RESULT_VERSION as LOW_FREQUENCY_RESULT_VERSION, MOUNTED_RESULT_VERSION as MOUNTED_RESULT_VERSION,
    PROJECT_VERSION as PROJECT_VERSION, RESULT_VERSION as RESULT_VERSION, SCORE_RULER as SCORE_RULER,
    Components as Components, GradientProject as GradientProject, GradientResult as GradientResult,
    SurfaceSpec as SurfaceSpec, file_sha256 as file_sha256, gradient_id as gradient_id,
    manifest_sha256 as manifest_sha256, manifest_sha256_of as manifest_sha256_of, now_text as now_text,
    parse_result as parse_result, read_project as read_project, write_json_atomic as write_json_atomic, _project_identity,
)
from aosr.gradient.folder_files import (
    LEDGER_FILE as LEDGER_FILE, PROJECT_FILE as PROJECT_FILE, RESULT_FILE as RESULT_FILE, STATUS_FILE as STATUS_FILE,
    STOP_FILE as STOP_FILE, TEMPLATES_FILE as TEMPLATES_FILE, GradientStatus as GradientStatus, State as State,
)


# ---- 小工具 ----

def holdout_rulers(purpose: str | None = None) -> HoldoutRulers:
    """准用閘門的尺（帶能量、分數誤差；逐頻留給舊收據與沿用抽查，#1603），數字從精度契約登記簿讀，程式裡不寫；給了用途就帶分數的用途與權重。"""
    from aosr.gradient.holdout_score import score_basis
    contracts = load_precision_contracts(default_precision_contracts_path())
    frequency, band, score = (Ruler(name, contracts[name].value) for name in (FREQUENCY_RULER, BAND_RULER, SCORE_RULER))
    return HoldoutRulers(frequency, band, score, None if purpose is None else score_basis(purpose))


# ---- 替身與方案 ----

def gated_surrogate(surrogate: Path, *, mesh_hash: str, physics_identity: str, points: SchemePoints, purpose: str,
                    current_operators_digest: str | None = None) -> ReducedModel:
    """准用閘門：尺從登記簿讀，網格雜湊、物理身分、喇叭與座位座標、分數的用途、權重與設定都要跟驗證收據對上；
    拒收時評分依據確實換過，就換成 ``SurrogateScoringChanged``、先講換了哪幾樣（#1628）。"""
    rulers = holdout_rulers(purpose)
    try:
        model = load_validated_reduced(surrogate, rulers=rulers, expected_mesh_hash=mesh_hash,
                                       expected_physics_identity=physics_identity, expected_source_points=points.sources,
                                       expected_receiver_points=points.receivers, current_operators_digest=current_operators_digest)
    except ReducedModelNotValidated as error:
        changes = scoring_changes(surrogate, rulers.score_basis)
        if not changes:
            raise
        raise scoring_refusal(changes, error) from error
    require_matching_patches(model)
    return model


def check_surrogate_matches_scheme(model: ReducedModel, scheme: Scheme, points: SchemePoints) -> None:
    """替身的座位要照方案座位組的順序逐一相同、喇叭要是方案的那幾支（不然目標常數會取錯列）；
    替身建模用的空氣（密度、聲速）要逐位等於方案場景的（不然材料阻抗用方案的空氣、縮減方程係數用替身的空氣，
    一個目標混用兩組條件；網格不取密度，同網格、同座標、另一組空氣建的合法替身真的存在）；
    交給閘門比的座標要就是這份方案的座標（不然閘門比的是別的位置）。"""
    require_matching_patches(model, keys=scheme_patch_keys(scheme))
    seats = tuple(point.receiver_id for point in scheme.receiver_set.points)
    if model.receiver_names != seats:
        raise ValueError(f"替身的座位 {list(model.receiver_names)} 跟方案座位組 {list(seats)} 不同（名字或順序），"
                         "目標常數會取錯座位，拒收")
    if sorted(model.source_names) != sorted(scheme.speakers):
        raise ValueError(f"替身的喇叭 {list(model.source_names)} 跟方案的 {sorted(scheme.speakers)} 不同，拒收")
    built = (model.density_kg_m3, model.sound_speed_m_s)
    wanted = (scheme.scene.density_kg_m3, scheme.scene.sound_speed_m_s)
    if built != wanted:
        raise ValueError(f"替身建模用的空氣跟方案的不同（替身 密度 {built[0]!r}、聲速 {built[1]!r}；"
                         f"方案 密度 {wanted[0]!r}、聲速 {wanted[1]!r}），拒收")
    _check_same_points(points, scheme_points_hex(scheme), "交給閘門的")
    # 非長方形房間（#1403 第四刀 e3）：斜牆換材質不換網格，網格雜湊一樣；替身記的斜牆材質要等於這份方案的。
    # 逐位比只在 CPU 上做：斜牆阻抗是材料模型在 JAX 預設裝置上算的，顯卡工人重算最後一位會跟建替身時不同。顯卡工人是
    # 開跑或接續的父行程（CPU）比過之後才起的，它自己另核方案檔雜湊與替身 manifest 摘要（check_inputs），同一份方案與替身。
    if jax.default_backend() == "cpu" and (
            (model.fixed_layers, model.fixed_impedances) != scheme_fixed_fields(scheme, model.frequencies_hz)):
        raise ValueError("替身的斜牆（固定圖層）材質跟方案的不同（斜牆換了材質就要重建替身），拒收")


def search_objective_settings(purpose: str) -> GradientObjectiveSettings:
    """這一次搜尋用途的梯度目標設定（品質登記簿第一階段那一段：搜尋用的三項低頻尺，加上終點歷史對照用的舊兩分項與代理）。"""
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose)


def search_program_fingerprint(capabilities_path: Path | str) -> str:
    """沿用第一、二階段搜尋的計算程式摘要，評分程式與設定資料一起收。"""
    from aosr.reporting.calculation_fingerprint import calculation_fingerprint

    return calculation_fingerprint(capabilities_path=Path(capabilities_path))


def project_materials(project: GradientProject) -> SearchMaterials:
    """這一跑的材料：讀 ``settings_path`` 與產品構造預設清單，有材料快照就把快照裡的使用者材料接成家族
    （讀資料夾裡那份、SHA-256 要等於記的，不讀網頁資料夾裡現在的材料庫）；代號跟家族同名照網頁那一句拒收；步數上限還沒套。"""
    settings = load_material_gradient_settings(project.settings_path)
    entries: tuple[SearchEntry, ...] = ()
    if project.materials_path is not None and project.materials_sha256 is not None:
        entries = read_snapshot_entries(Path(project.materials_path), project.materials_sha256).materials
    refuse_family_clash(settings, entries)
    return with_user_materials(settings, presets_table(), entries)


def project_allowed(project: GradientProject, names: Sequence[str]) -> dict[str, tuple[str, ...]] | None:
    """這一跑的准用清單展開到面片（``names`` 是設計清單的面代號）；沒有清單是 None（換樣板照舊）。"""
    return expanded_allowed_targets(project.allowed_targets, names) if project.allowed_targets else None


def project_settings(project: GradientProject) -> MaterialGradientSettings:
    """這一跑生效的搜尋設定：:func:`project_materials` 的設定，開跑時另外指定了步數上限就套上（#1073）；指紋由呼叫端比。"""
    settings = project_materials(project).settings
    return settings if project.max_steps is None else with_max_steps(settings, project.max_steps)


def project_presets(project: GradientProject) -> tuple[PresetMaterial, ...]:
    """這一跑的構造清單：產品構造預設，有材料快照就接上快照裡使用者材料生成的構造（不讀搜尋設定；快照 SHA-256 照核）；
    准用清單有固定材料就再接上每一個 ``fixed:<代號>`` 的那份材料（使用者的從快照、內建的從產品構造預設），
    而且每一份要跟開跑時做留出驗證的那份逐位同一份（``fixed_candidate_checks`` 記的摘要）：內建構造之後改了內容，
    舊的驗證不算數，拒收。"""
    from aosr.gradient.endpoint import material_digest

    table: tuple[PresetMaterial, ...]
    user_fixed: tuple[FixedEntry, ...]
    if project.materials_path is None or project.materials_sha256 is None:
        table, user_fixed = presets_table(), ()
    else:
        snapshot = read_snapshot_entries(Path(project.materials_path), project.materials_sha256)
        table, user_fixed = with_user_presets(presets_table(), snapshot.materials), snapshot.fixed
    targets = fixed_targets_of(project.allowed_targets)
    if not targets:
        return tuple(table)
    candidates = fixed_candidates(targets, table, user_fixed)
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    by_target = {candidate.id: candidate for candidate in candidates}
    for check in project.fixed_candidate_checks:
        if material_digest(adapter.validate_python(by_target[check.target].material)) != check.material_digest:
            raise ValueError(f"固定材料 {check.target} 的內容跟開跑時做留出驗證的那份不同（材料改過了），舊的驗證不算數，拒收")
    return (*table, *candidates)


def _check_project_coverage(project: GradientProject, scheme: Scheme, surrogate: Path) -> None:
    """用開跑時留下的准用清單、固定面與材料快照重核替身。"""
    from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces
    from aosr.gradient.surrogate_coverage import check_search_coverage, reachable_families

    names = surface_ids(scheme_patch_keys(scheme))
    allowed = project_allowed(project, names) or {}
    frozen = expanded_fixed_surfaces(project.fixed_surfaces, names)
    search = [name for name in names if name not in frozen]
    materials = project_materials(project)
    if fixed_targets_of(allowed):
        materials = materials._replace(presets=project_presets(project))
    reachable = reachable_families(materials.settings, search, allowed, frozen.values())
    check_search_coverage(surrogate, scheme, materials, allowed, frozen, search, reachable,
                          capabilities=load_capabilities(project.capabilities_path),
                          directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def check_inputs(project: GradientProject, *, allow_legacy_objective: bool = False,
                 recheck_coverage: bool | Literal["current_objective"] | None = None) -> tuple[Scheme, ReducedModel, MaterialGradientSettings]:
    """核接續與終點輸入；涵蓋重核可指定只核當前目標指紋，省略時沿用舊目標相容模式的預設。搜尋設定指紋先核、換樣板設定指紋後核：前者是後者扣掉換樣板那幾格，先核寬的會把「設定指紋變了」蓋掉（#1922）。"""
    quality = load_quality_targets(config_path("quality_targets.toml"))
    # 登記簿沒有這個用途的第一階段那一段，就沒有舊尺可比；讓後面原有的幾道照原順序講話。
    known = project.purpose in {section.name for section in quality.stage_one_sections}
    if known and project.objective_settings_fingerprint == old_ruler_objective_fingerprint(quality, project.purpose):
        raise ValueError(f"{OLD_RULER_RERUN_TEXT}，不接續")  # 早於程式指紋與替身那幾道：那幾句講不出是換了尺
    if not allow_legacy_objective:
        from aosr.gradient.gpu_preflight import require_search_contract
        require_search_contract(project)
        if project.program_fingerprint is not None and project.program_fingerprint != search_program_fingerprint(project.capabilities_path):
            raise ValueError("搜尋用的評分程式跟開始時不同，要從頭重跑")
    scheme_path, surrogate = Path(project.scheme_path), located_surrogate(Path(project.surrogate_path),
                                                                          project.surrogate_manifest_sha256)
    scheme_bytes = scheme_path.read_bytes()
    if hashlib.sha256(scheme_bytes).hexdigest() != project.scheme_sha256:
        raise ValueError(f"方案檔 {scheme_path} 跟開始時不同（scheme_sha256 變了），不接續")
    scheme = scheme_from_document(json.loads(scheme_bytes.decode("utf-8")))
    points = scheme_points_hex(scheme)
    _check_same_points(SchemePoints(project.source_points, project.receiver_points), points, "project.json 記的")
    model = gated_surrogate(surrogate, mesh_hash=project.mesh_hash,
                            physics_identity=project.physics_identity,
                            points=points, purpose=project.purpose, current_operators_digest=project.operators_digest)
    if manifest_sha256(surrogate) != project.surrogate_manifest_sha256:
        raise ValueError("替身跟開始時不同（manifest 摘要變了），不接續")
    if file_sha256(receipt_path(surrogate)) != project.receipt_sha256:
        raise ValueError("替身的驗證收據跟開始時不同（SHA-256 變了），不接續")
    settings = project_settings(project)
    if settings.fingerprint != project.settings_fingerprint:
        raise ValueError("搜尋設定跟開始時不同（設定指紋變了），不接續")
    if project.template_settings_fingerprint not in (None, settings.full_fingerprint) and not allow_legacy_objective:
        raise ValueError("換樣板設定跟開始時不同，要從頭重跑")
    objective = search_objective_settings(project.purpose)
    previous = legacy_gradient_objective_settings(quality, project.purpose)
    matches_legacy = allow_legacy_objective and project.objective_settings_fingerprint == previous.fingerprint
    matches_current = project.objective_settings_fingerprint == objective.fingerprint
    if not matches_current and not matches_legacy:
        recorded = "沒記（加大峰代理之前開始的）" if project.objective_settings_fingerprint is None else "跟現在不同"
        raise ValueError(f"project.json 的梯度目標設定指紋{recorded}：六類目標換版（梯度目標 v3／帳本 v7），"
                         f"舊資料夾只讀、要重跑；{PROXY_RERUN_TEXT}（或代理三格、第一階段設定改了）；{SCORED_RANGE_RERUN_TEXT}，不接續")
    check_surrogate_matches_scheme(model, scheme, points)
    check_surrogate_axis_covers_scoring(model, scheme, objective.stage_one)
    if (recheck_coverage is True or (recheck_coverage is None and not allow_legacy_objective)
            or (recheck_coverage == "current_objective" and matches_current)):
        _check_project_coverage(project, scheme, surrogate)
    return scheme, model, settings


def project_wall_materials(project: GradientProject, scheme: Scheme) -> dict[BoundaryKey, SurfaceMaterial]:
    """:func:`scene_wall_materials`，能力表取 ``project.json`` 記的、指向性取產品預設（跟 ``resume`` 核物理身分同一組）。"""
    return scene_wall_materials(scheme, capabilities=load_capabilities(project.capabilities_path),
                                directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def search_objective_constants(project: GradientProject, scheme: Scheme,
                               model: ReducedModel) -> GradientObjectiveConstants:
    """舊低頻目標的常數（終點的歷史低頻對照與舊低頻帳本標頭用；搜尋目標不讀）：替身的頻率軸、``project.purpose`` 的梯度目標設定、方案座位組、替身的喇叭數。"""
    return gradient_objective_constants(np.asarray(model.frequencies_hz), search_objective_settings(project.purpose),
                                        scheme.receiver_set, len(model.source_names), frequency_axis=scheme.scene.low_frequency_axis)


def load_problem(project: GradientProject) -> GradientProblem:
    """照 ``project.json`` 重建目標；輸入先過 :func:`check_inputs`。要在雙精度已開的行程裡叫。

    空氣的密度與聲速取方案場景那一格（``export_operators`` 建完整模型、替身建模用的同一組），熱黏常數與多孔範圍
    走設定層的 ``construction_environment``；這裡不自己拿產品預設的空氣。換樣板的目標工廠用同一份替身、常數、空氣與範圍
    對任何六面設計重建 ``six_category_chain_objective``（起點配置直接交回這一份目標，不重編譯）。
    """
    scheme, model, settings = check_inputs(project)
    channels = {channel.speaker_id: channel for channel in scheme.channel_group.channels}
    # 替身聲壓的第一軸照 model.source_names；幾何與評分必須同序，不能只核對喇叭數。
    group = scheme.channel_group.model_copy(update={"channels": tuple(channels[name] for name in model.source_names)})
    score_scheme = scheme.model_copy(update={"purpose": project.purpose, "channel_group": group})
    _, pairs = checked_scheme_inputs(score_scheme, capabilities=load_capabilities(project.capabilities_path),
                              directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    kept = wall_materials_from_inputs(score_scheme, next(iter(pairs.values()))[1])
    table = project_presets(project)
    designs = designs_for(project.presets, settings, kept=kept, mount=project.mount,
                          fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths, table=table,
                          ranges=project.ranges)
    air, ranges = construction_environment(density_kg_m3=scheme.scene.density_kg_m3,
                                           sound_speed_m_s=scheme.scene.sound_speed_m_s)
    six = build_constants(score_scheme, pair_inputs={key: item[1] for key, item in pairs.items()},
                          quality_targets_path=config_path("quality_targets.toml"))
    from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces

    names = tuple(d.surface_id for d in designs)
    single = project.device == 'gpu'
    # 顯卡那條（#2024）：整場固定、同材質的面片在裝置上合併成一片，常駐記憶體與自動分批都照合併後的份數；
    # 處理器雙精度那條（含開跑精度閘門的參考）不合併，數字逐位照舊，閘門就是拿它比合併後的顯卡單精度。
    groups = search_patch_groups(designs, model, frozen=expanded_fixed_surfaces(project.fixed_surfaces, names),
                                 air=air, ranges=ranges) if single else None
    batch = frequency_batch_for(project.frequency_batch, model, single_precision=single,
                                patches=None if groups is None else groups.matrix_count())
    # 合併過的裝置常數跟它的分組與來源替身綁成一包交給工廠（審查第 1 輪：分開傳時份數相同、組員不同會靜默算錯）。
    device_constants: ReducedConstants | MergedDeviceConstants | None = None
    if single:
        device_constants = single_precision_constants(reduced_constants(model)) if groups is None else merged_device_constants(model, groups)
    score_arrays = double_precision_score_arrays(six) if single else None
    corners = scheme_corner_scattering(scheme)
    objective = six_category_chain_objective(model, designs, six, air=air, ranges=ranges,
        frequencies=model.frequencies_hz, frequency_batch=batch, single_precision=single,
        device_constants=device_constants, score_arrays=score_arrays, scattering_by_wall=scheme.scene.scattering_by_wall,
        patch_groups=groups, corner_walls=corners.walls, inherited_corners=corners.inherited)

    def objective_for(candidate: tuple[SurfaceDesign, ...]) -> ChainObjective:
        if candidate == designs:
            return objective
        return six_category_chain_objective(model, candidate, six, air=air, ranges=ranges,
            frequencies=model.frequencies_hz, frequency_batch=batch, single_precision=single,
            device_constants=device_constants, score_arrays=score_arrays, scattering_by_wall=scheme.scene.scattering_by_wall,
            patch_groups=groups, corner_walls=corners.walls, inherited_corners=corners.inherited)

    zone_ranges = expanded_ranges(project.ranges, names)
    context = TemplateContext(settings, table, named_materials(kept),
                              objective_for, project.mount, expanded_fixed_surfaces(project.fixed_surfaces, names),
                              max_depths=project.max_depths, allowed=project_allowed(project, names), ties=project.ties,
                              ranges=zone_ranges or None)
    check_ties_against_start(project.ties, designs, context.allowed or {}, zone_ranges, settings=settings)
    checked_corner_ties(scheme.scene.plan, scheme.scene.room_m, project.ties)  # 斜牆分區只准左右對稱成對（#2026 第二棒）
    return GradientProblem(designs, settings, objective, header_for(model, designs, settings, objective_constants=six,
                              ties=project.ties, ranges=zone_ranges, table=table, program_fingerprint=project.program_fingerprint),
                           kept, context, _project_identity(project, scheme))


# ---- 整場 ----

def run_search(folder: Path, *, should_stop: StopCheck | None) -> GradientResult:
    """開始：帳本獨佔建檔（已有帳本就丟錯）、先寫標頭，再跑前段與迴圈、換樣板段；跑完寫 ``result.json``。"""
    project = read_project(folder)
    problem = load_problem(project)
    ensure_start_precision(folder, project, problem, should_stop=should_stop)
    path = folder / LEDGER_FILE
    write_ledger(path, problem.header, ())
    _fresh(problem, path, should_stop)
    _template_segment(problem, folder, should_stop)
    return write_result(folder, problem)


def resume_search(folder: Path, *, should_stop: StopCheck | None) -> GradientResult:
    """接續：看資料夾在哪一段。沒有帳本就從頭；標頭跟這一次重建的不同就拒收；庚二沒收尾就接庚二（前段不完整截到標頭
    重跑前段，否則 ``resume_rounds``），這時換樣板帳本在是矛盾、拒收；接著開或接換樣板段。跑完寫 ``result.json``（覆寫）。"""
    project = read_project(folder)
    problem = load_problem(project)

    def preflight() -> None:
        rebuilt_id = problem.rebuilt_id
        if rebuilt_id != project.gradient_id:
            raise ValueError(f"搜尋身分不符：存檔記的是 {project.gradient_id}，按輸入與綁定表重算是 {rebuilt_id}，不接續")
        ensure_start_precision(folder, project, problem, should_stop=should_stop)

    path, templates = folder / LEDGER_FILE, folder / TEMPLATES_FILE
    if templates.exists():
        if not (path.exists() and ledger_closed(read_ledger(path, expected_header=problem.header)[1])):
            raise ValueError(f"{TEMPLATES_FILE} 在，{LEDGER_FILE} 卻沒收尾：換樣板段只能接在庚二收尾之後，帳本與資料夾矛盾，不接續")
        _template_segment(problem, folder, should_stop, before_resume=preflight)
    else:
        if path.exists():
            read_ledger(path, expected_header=problem.header, allow_partial_tail=True)
        preflight()
        _resume(problem, path, should_stop)
        _template_segment(problem, folder, should_stop)
    return write_result(folder, problem)


# ---- 換樣板段 ----


# ---- 讀帳本：每面規格、進度、結果 ----


def result_from_ledger[K: BoundaryKey](folder: Path, settings: MaterialGradientSettings, kept: Mapping[K, SurfaceMaterial], *,
                       expected_header: MaterialGradientHeader | None = None, expected_template_header: TemplateHeader | None = None, legacy: bool = False,
                       table: Sequence[PresetMaterial] | None = None) -> GradientResult:
    """:func:`search_steps.result_from_ledger`，搜尋身分讀舊專案檔。"""
    return search_steps.result_from_ledger(
        folder, settings, kept, gradient_id=read_project(folder).gradient_id, expected_header=expected_header,
        expected_template_header=expected_template_header, legacy=legacy, table=table)


def write_result(folder: Path, problem: GradientProblem) -> GradientResult:
    """:func:`search_steps.write_result`，搜尋身分讀舊專案檔。"""
    return search_steps.write_result(folder, problem, read_project(folder).gradient_id)
