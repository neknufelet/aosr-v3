"""#2026 第二棒 R1 冷行程雙精度探針：審查擋項 1、3 的鏈尾，與擋項 2 的散射三條評分路徑對匯出方案重建。

兩段，各自收錯誤原文（改動前的程式在哪一步停，考卷就照那一句紅）：
- ``frame``：外框六面是六個固定阻抗、只有斜牆分區的兩間小房（只切前左一角、四角都切），真的走 ``run.load_problem``
  （``project.json`` 照驗證器讀進來，不用 ``model_copy`` 繞過）→ 起跑設計 → 目標求值 → ``exported_scene`` → 方案重驗 →
  六類常數重建。四角那間把六面外框與其他斜牆分區全固定、只留一區可調；另核全部面片固定照舊拒收。
- ``scatter``：六類房（後兩角各切兩區）的側牆 y0、yL 整面材料自帶散射，跟場景那面填的數不同；每一組換材，
  搜尋（``run.load_problem`` 與換樣板的工廠）、終點（``endpoint_six.score_comparison``）、留出（``holdout_score_records``）
  三條路徑實際用的散射列，逐位對匯出方案重驗後重建的六類常數；兩組另跑完整的終點評分，跟匯出方案當原牆的評分比。

合成房、合成替身與合成聲壓，不用任何真實房間資料；容差在考卷那邊只用既有登記的六類尺，不另立門檻。
"""
from __future__ import annotations

import hashlib
import json
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, SCHEME_MATERIAL, Mount
from aosr.config.paths import config_path
from aosr.gradient import endpoint, endpoint_six as es, holdout_score as ho, material_gradient as g, run
from aosr.gradient import six_category_chain as chain
from aosr.gradient.boundary import named_materials, scheme_patch_keys, surface_ids
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall
from aosr.materials.scattering import MaterialScattering
from aosr.physics.fem_reduced import ReducedModel
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants
from tests.engine import _corner_stage_three_cases as cases
from tests.engine._corner_wall_stage_three_probe import WOOL, _short, six_model
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_cases import _settings
from tests.engine.test_material_gradient_mount import _project

type Record = dict[str, object]

FRAME = ("floor", "ceiling", "x0", "xL", "y0", "yL")
# 場景那面填的散射（四面互異）、側牆整面材料自帶的散射、斜牆分區自帶的散射與換上的固定材料自帶的散射（考卷自編的數）。
SCENE_SCATTERING = {"floor": 0.11, "ceiling": 0.17, "x0": 0.21, "xL": 0.32, "y0": 0.43, "yL": 0.54}
Y0_OWN, YL_OWN, CORNER_OWN, NEW_OWN = 0.76, 0.61, 0.68, 0.83
# 每一組換材：可調的片、換上的材料自帶散射的片、固定（方案材料）的片。後左兩區都沒自帶散射、跟 y0；後右 a 自帶 0.68。
COMBOS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "b": (("back_left@b",), (), ()),
    "y0": (("y0",), (), ("back_left@a",)),
    "y0_own": (("y0",), ("y0",), ()),
    "y0_b": (("y0", "back_left@b"), (), ()),
    "y0_own_b": (("y0", "back_left@b"), ("y0",), ()),
    "yL": (("yL",), (), ()),
}
SCORED = ("b", "y0_own_b")


def _rebuilt(item: Scheme, designs: Sequence[g.SurfaceDesign], theta: np.ndarray) -> Scheme:
    scene = endpoint.exported_scene(item.scene, designs, theta, _settings())
    return Scheme.model_validate({**item.model_dump(mode="json"), "scene": scene.model_dump(mode="json")})


def _constants(item: Scheme) -> SixCategoryConstants:
    _, pairs = checked_scheme_inputs(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    return build_constants(item, pair_inputs={key: value[1] for key, value in pairs.items()})


def _project_for(names: Sequence[str], tuned: Sequence[str], fixed: Sequence[str], mount: Mount) -> run.GradientProject:
    """照 ``project.json`` 的驗證器讀進來（固定面那一格的「至少留一面可換」要照這一份的面片數核）。"""
    document = _project(mount).model_dump(mode="json")
    document.update(device="cpu", presets=[WOOL if name in tuned else None for name in names],
                    capabilities_path=str(config_path("capabilities.toml")), fixed_surfaces=dict.fromkeys(fixed, SCHEME_MATERIAL))
    return run.GradientProject.model_validate(document)


def _load(item: Scheme, model: ReducedModel, project: run.GradientProject) -> run.GradientProblem:
    with patch.object(run, "check_inputs", return_value=(item, model, _short(_settings()))):
        return run.load_problem(project)


def _dump(material: object) -> object:
    return None if material is None else cast(ConstantImpedance, material).model_dump(mode="json")


# ---- frame：外框六個固定阻抗、只有斜牆分區 ----

def _frame_room(item: Scheme, tuned: tuple[str, ...], fixed: tuple[str, ...]) -> Record:
    c = _constants(item)
    model = six_model(c, item)
    names = tuple(str(name) for name in c.patch_ids)
    problem = _load(item, model, _project_for(names, tuned, fixed, MOUNT_ON_WALL))
    designs = problem.designs
    # 小房的六類評分本來就停在「起點不可估」（R1 審查已記，主線同樣），這裡只核到目標建好、匯出與重建。
    theta = np.asarray(g.baseline_theta(designs), dtype=np.float64)
    after = _rebuilt(item, designs, theta)
    assert item.scene.plan is not None and after.scene.plan is not None
    zones = {f"{corner}@{cell.id}": cell for corner, cells in (item.scene.plan.corner_zones or {}).items() for cell in cells}
    written = {f"{corner}@{cell.id}": cell for corner, cells in (after.scene.plan.corner_zones or {}).items() for cell in cells}
    rebuilt = _constants(after)
    kept_by_name = named_materials(run.scene_wall_materials(after, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    return dict(
        surfaces=list(names), designs=[design.surface_id for design in designs],
        variables=list(g.design_names(designs)), objective_built=callable(problem.objective),
        fixed=[design.surface_id for design in designs if design.fixed_material_id is not None],
        header_fixed=sorted(problem.header.fixed_surfaces),
        frame_kept=[_dump(design.kept_material) for design in designs[:6]],
        frame_scene=[float(item.scene.impedance_pa_s_per_m_by_wall[name]) for name in FRAME]
        if item.scene.impedance_pa_s_per_m_by_wall is not None else None,
        tuned_backing={design.surface_id: _dump(design.backing_material) for design in designs if design.surface_id in tuned},
        zone_materials={name: _dump(cell.material) for name, cell in zones.items()},
        fixed_kept={design.surface_id: _dump(design.kept_material) for design in designs
                    if design.surface_id in zones and design.surface_id not in tuned},
        exported_frame=None if after.scene.impedance_pa_s_per_m_by_wall is None else
        [float(after.scene.impedance_pa_s_per_m_by_wall[name]) for name in FRAME],
        exported_zones_by_wall=after.scene.surface_zones_by_wall is not None,
        exported_tuned_on_original={name: isinstance(written[name].material, MountedOnWall)
                                    and cast(MountedOnWall, written[name].material).wall == zones[name].material for name in tuned},
        exported_others_same=all(written[name] == zones[name] for name in zones if name not in tuned),
        exported_geometry_same=all(written[name].model_dump(exclude={"material"}) == zones[name].model_dump(exclude={"material"})
                                   for name in zones),
        exported_patches=list(surface_ids(scheme_patch_keys(after))), rebuilt_patches=[str(name) for name in rebuilt.patch_ids],
        reread_same=all(kept_by_name[name] == written[name].material for name in zones))


def _all_fixed(item: Scheme) -> str:
    c = _constants(item)
    names = tuple(str(name) for name in c.patch_ids)
    try:
        _load(item, six_model(c, item), _project_for(names, (), names, MOUNT_ON_WALL))
    except ValueError as error:
        return str(error)
    return ""


def _guarded(call: Callable[[], object]) -> object:
    try:
        return call()
    except Exception:
        return {"error": traceback.format_exc()}


def frame() -> Record:
    """只切前左一角：外框六面不貼（保留原牆）、前左 b 固定、只調前左 a。四角都切：六面外框與其他斜牆分區全固定、只調前左 a。
    每一間各自收錯誤（改動前的程式兩間停在不同的地方）。"""
    one = cases.one_corner()
    every = cases.all_zoned()
    every_names = surface_ids(scheme_patch_keys(every))
    return dict(
        one=_guarded(lambda: _frame_room(one, ("front_left@a",), ("front_left@b",))),
        every=_guarded(lambda: _frame_room(every, ("front_left@a",),
                                           tuple(name for name in every_names if name != "front_left@a"))),
        every_all_fixed=_guarded(lambda: _all_fixed(every)))


# ---- scatter：側牆整面材料自帶散射，三條評分路徑對匯出方案重建 ----

def scatter_scheme() -> Scheme:
    """六類房：場景那面填四面互異的數；側牆 y0、yL 整面材料各自帶散射；後右 a 區自帶散射（後左兩區、後右 b 區沒帶）。"""
    document = cases.six_scheme().model_dump(mode="json")
    scene = document["scene"]
    scene["scattering_by_wall"] = dict(SCENE_SCATTERING)
    scene["surface_zones_by_wall"]["y0"][0]["scattering"] = {"value": Y0_OWN, "source": "考卷自編"}
    scene["surface_zones_by_wall"]["yL"][0]["scattering"] = {"value": YL_OWN, "source": "考卷自編"}
    scene["plan"]["corner_zones"]["back_right"][0]["scattering"] = {"value": CORNER_OWN, "source": "考卷自編"}
    document["scheme_id"] = "cs3-six-scatter"
    return Scheme.model_validate(document)


class _Seen(Exception):
    """終點、留出那兩條取到散射常數就停（後面的評分在完整評分那兩組另跑）。"""


def _rows(c: SixCategoryConstants) -> Record:
    """散射列：每片在報表第一個頻率的值，加整份散射陣列（含形狀）的 SHA-256（逐位比用；逐頻的整列都在裡面）。"""
    rows = np.ascontiguousarray(np.asarray(c.scattering_by_patch, dtype=np.float64))
    ids = [str(name) for name in (*c.patch_ids, *c.fixed_patch_ids)]
    first = rows.reshape(len(ids), -1)[:, 0]
    return dict(first={name: float(value) for name, value in zip(ids, first, strict=True)}, shape=list(rows.shape),
                sha256=hashlib.sha256(rows.tobytes()).hexdigest())


def _captured(module: object, call: Callable[[], object]) -> Record:
    """``module`` 裡那一支 ``design_scattering`` 實際交回的散射常數（取到就停）。"""
    seen: list[SixCategoryConstants] = []
    real = chain.design_scattering

    def capture(*args: object, **kwargs: object) -> SixCategoryConstants:
        result = cast(Callable[..., SixCategoryConstants], real)(*args, **kwargs)
        seen.append(result)
        raise _Seen

    with patch.object(module, "design_scattering", capture):
        try:
            call()
        except _Seen:
            pass
    assert len(seen) == 1, len(seen)
    return _rows(seen[0])


def _search(item: Scheme, model: ReducedModel, project: run.GradientProject, own: tuple[str, ...],
            ) -> tuple[tuple[g.SurfaceDesign, ...], Record]:
    """搜尋那一條：``run.load_problem`` 建目標（起點配置）、換上自帶散射的固定材料時換樣板的工廠（``objective_for``）
    建目標，實際用的散射常數。回（這一組設計, 散射列）。"""
    seen: list[SixCategoryConstants] = []
    real = chain.design_scattering

    def capture(*args: object, **kwargs: object) -> SixCategoryConstants:
        result = cast(Callable[..., SixCategoryConstants], real)(*args, **kwargs)
        seen.append(result)
        return result

    with patch.object(chain, "design_scattering", capture):
        problem = _load(item, model, project)
        designs = tuple(replace(design, scattering=MaterialScattering(value=NEW_OWN, source="考卷自編的固定材料"))
                        if design.surface_id in own else design for design in problem.designs)
        if designs != problem.designs:
            problem.templates.objective_for(designs)
    assert len(seen) == (2 if own else 1), len(seen)
    return designs, _rows(seen[-1])


def _pressure(model: ReducedModel) -> np.ndarray:
    """合成聲壓（頻點 × 喇叭 × 座位），平滑、有起伏、有相位；同 R1 審查那一支的做法。"""
    octaves = np.log2(np.asarray(model.frequencies_hz, dtype=np.float64))
    rows = [[(1.0 + 0.4 * i + 0.25 * j) * 10 ** ((2.4 * np.sin((1.3 + 0.07 * j) * octaves + 0.23 * i) + 0.3 * j * octaves) / 20.0)
             * np.exp(1j * (0.11 * j * octaves + 0.7 * i)) for j in range(len(model.receiver_names))]
            for i in range(len(model.source_names))]
    return np.asarray(rows, dtype=np.complex128).transpose(2, 0, 1)


def _reading(comparison: es.SixComparison) -> Record:
    return dict(categories=list(comparison.full.categories), objective_total=comparison.full.objective_total,
                product_total=comparison.full.product_total, numpy_categories=list(comparison.numpy_categories or ()),
                implementation=list(comparison.implementation_categories or ()))


def _combo(item: Scheme, c: SixCategoryConstants, model: ReducedModel, context: es.ScoringContext,
           name: str, tuned: tuple[str, ...], own: tuple[str, ...], fixed: tuple[str, ...]) -> Record:
    names = tuple(str(x) for x in c.patch_ids)
    designs, searched_rows = _search(item, model, _project_for(names, tuned, fixed, MOUNT_RIGID), own)
    theta = np.asarray(g.baseline_theta(designs), dtype=np.float64)
    ones = np.ones((len(model.frequencies_hz), len(model.source_names), len(model.receiver_names)), dtype=np.complex128)
    after = _rebuilt(item, designs, theta)
    fresh = _constants(after)
    record: Record = dict(
        search=searched_rows,
        endpoint=_captured(es, lambda: es.score_comparison(context, model, designs, theta, ones, ones, after)),
        holdout=_captured(ho, lambda: ho.holdout_score_records(context, model, [designs], ones[None], ones[None])),
        rebuilt=_rows(fresh),
        fixed=[design.surface_id for design in designs if design.fixed_material_id is not None])
    if not own and "back_left@b" not in tuned:
        # 留出那一條的另一種寫法（#1841）：換過的片攤成無樣板的原材、標 replaced_scattering。
        flat = run.designs_for([None] * len(names), _settings(), kept=run.scene_wall_materials(
            after, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
        flat = tuple(replace(design, replaced_scattering=design.surface_id in tuned) for design in flat)
        record["holdout_flat"] = _captured(ho, lambda: ho.holdout_score_records(context, model, [flat], ones[None], ones[None]))
    if name in SCORED:
        pressure = _pressure(model)
        searched = es.score_comparison(context, model, designs, theta, pressure, pressure, after)
        asbuilt = run.designs_for([None] * len(names), _settings(), kept=run.scene_wall_materials(
            after, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
        control = es.score_comparison(context._replace(scheme=after, constants=fresh), model, asbuilt, np.empty(0),
                                      pressure, None, after)
        record.update(scored=_reading(searched), control=_reading(control), weights=np.asarray(c.category_weights).tolist())
    return record


def scatter() -> Record:
    item = scatter_scheme()
    c = _constants(item)
    model = six_model(c, item)
    context = es.scoring_context(item, model, item.purpose, capabilities=CAPABILITIES, directivity=DIRECTIVITY,
                                 capabilities_path=config_path("capabilities.toml"), engine_commit=None)
    result: Record = dict(baseline=_rows(c))
    for name, (tuned, own, fixed) in COMBOS.items():
        try:
            result[name] = _combo(item, c, model, context, name, tuned, own, fixed)
        except Exception:
            result[name] = {"error": traceback.format_exc()}
    return result


SECTIONS: Mapping[str, Callable[[], Record]] = {"frame": frame, "scatter": scatter}


def main(output: Path) -> None:
    result: Record = {}
    for name, section in SECTIONS.items():
        try:
            result[name] = section()
        except Exception:
            result[name] = {"error": traceback.format_exc()}
    output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
