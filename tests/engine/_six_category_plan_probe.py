"""非長方形房間六類常數的冷行程雙精度實量（#1403 第四刀 e2）；答案走正式單一方案管線與排名。

外框跟長方體六類考卷同一間小房，後兩角各切 0.8 m，兩面斜牆各自給材質；有限元素注入同一份聲壓。

``angled`` 那一間（#2077）考「每次反彈照自己的入射角取 Z(f,θ)」：後右切大角、斜牆分兩區（24K 玻璃棉 100 mm 貼一般硬牆面、
固定阻抗），後左整面斜牆是多層構造；第一支喇叭的位置照幾何反推，讓打到 24K 那一區的一次反彈剛好 60.53°（票上那一點）。
獨立答案（:func:`independent_products`）只用逐角材料入口與 numpy 逐路徑相乘，不經過被測的阻抗查表與反射乘積。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.material_gradient import MOUNT_ON_WALL
from aosr.config.paths import config_path
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.shoebox import Wall
from aosr.gradient import start_config
from aosr.gradient.boundary import scheme_patch_keys, surface_ids
from aosr.gradient.descent import baseline_theta, design_names
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.material_gradient_ledger import objective_fingerprint
from aosr.gradient.impedance_angles import design_materials, four_route_impedances
from aosr.gradient.six_category_gpu import double_precision_score_arrays, score_array_names
from aosr.materials.construction import surface_impedance_at_angles
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.materials.library import builtin_entries, preview_material
from aosr.physics import amplitude_jax as aj, geometric_early_jax as early
from aosr.physics.shell_paths import ShellPathTable, shell_path_table
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
from aosr.reporting.result import PairResult, SchemeResult
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.receiver_set import primary_cross
from aosr.scoring.six_category_jax import (
    SixCategoryArrays, SixCategoryConstants, build_constants, constant_absorption_mask, six_category_costs,
)
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._material_gradient_cases import DIFFERENCE_STEP, _settings

CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
ASSEMBLY = {"kind": "assembly", "layers": [
    {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": .05, "flow_resistivity_pa_s_m2": 16000.0},
    {"kind": "air", "thickness_m": .05}], "backing": "rigid"}
# 票 #2077 的最小重現：24K 玻璃棉 100 mm 貼一般硬牆面（都是產品內建材料），99.35 Hz、入射角 60.53°。
TICKET_ANGLE_DEG = 60.531971
TICKET_FREQUENCY_HZ = 99.35
TICKET_WOOL = "glass_wool_24k_50mm"
TICKET_LAYER = "back_right.wool"
HARD_WALL = next(preview_material(entry) for entry in builtin_entries() if entry.id == "hard_surface_average")
WOOL_ON_HARD = {"kind": "mounted_on_wall", "wall": HARD_WALL.model_dump(mode="json"), "layers": [
    {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": .1, "flow_resistivity_pa_s_m2": 6900.0}]}
CONSTANT_WALL = {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}


def plan_case(name: str, *, corners: dict[str, object] | None = None) -> Scheme:
    """長方體六類考卷那幾間房加平面；``corner`` 那一題左後斜牆換成構造（不是固定阻抗）。"""
    document = cases.scheme_case('whole' if name == 'corner' else name).model_dump(mode='json')
    given = corners if corners is not None else {
        "back_left": {"material": ASSEMBLY if name == 'corner' else {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}},
        "back_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 2100.0}, "scattering": {"value": .3, "source": "考卷用"}}}
    document['scene']['plan'] = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": CUT, "back_right": CUT,
        "corner_materials": given}).model_dump(mode='json')
    return Scheme.model_validate(document)


def constants(scheme: Scheme) -> SixCategoryConstants:
    _, pairs = checked_scheme_inputs(scheme, capabilities=load_capabilities(config_path('capabilities.toml')), directivity=DIRECTIVITY)
    return build_constants(scheme, pair_inputs={key: value[1] for key, value in pairs.items()})


def angled_case(wool: dict[str, object] | None = None, *, slanted: dict[str, object] | None = None,
                walls_pa_s_m: float | None = None) -> Scheme:
    """合成切角房（#2077）：``wool`` 是 24K 那一區的材料（搜尋那一題換成還沒貼的硬牆），``slanted`` 是後左整面斜牆。"""
    document = plan_case('whole').model_dump(mode='json')
    plan = document['scene']['plan']
    plan['back_right'] = {"along_end_m": 2.0, "along_side_m": 2.0}
    plan['corner_materials'] = {"back_left": {"material": slanted or ASSEMBLY}}
    width = 2.0*math.sqrt(2.0)
    plan['corner_zones'] = {"back_right": [
        {"area": "rectangle", "id": "wool", "u_m": [0.0, width], "v_m": [0.0, 1.8], "material": wool or WOOL_ON_HARD},
        {"area": "rectangle", "id": "hard", "u_m": [0.0, width], "v_m": [1.8, 2.6], "material": CONSTANT_WALL}]}
    if walls_pa_s_m is not None:
        document['scene']['impedance_pa_s_per_m_by_wall'] = dict.fromkeys(Wall.wall_names(), walls_pa_s_m)
    document['source_model'] = 'omnidirectional'
    document['receiver_set'] = primary_cross(primary_position_m=(3.6, 1.1, 1.2), offset_m=.1).model_dump(mode='json')
    first, second = (channel['speaker_id'] for channel in document['channel_group']['channels'])
    document['speakers'][second] = _position((2.8, 0.9, 1.2))  # 這個位置有路徑打到後右斜牆兩次、兩次角度不同
    placed = Scheme.model_validate(document)
    document['speakers'][first] = _position(_ticket_source(placed))
    return Scheme.model_validate(document)


def _position(point: tuple[float, float, float]) -> dict[str, float]:
    return dict(zip(('x', 'y', 'z'), point, strict=True))


def _ticket_source(scheme: Scheme) -> tuple[float, float, float]:
    """喇叭離後右斜牆 0.7 m、跟主位同高，沿牆的距離照 ``tanθ = 沿牆距離 ÷ 兩邊離牆距離和`` 取，一次反彈就是票上那一角。"""
    assert scheme.scene.plan is not None
    faces = plan_faces(PlanRoom.of(scheme.scene.plan, scheme.scene.room_m))
    first = list(faces.layer_of).index(faces.layers.index(TICKET_LAYER))
    normal = faces.plane_normals[faces.plane_of[first]]
    seat = np.asarray((3.6, 1.1, 1.2))
    height = float((seat-faces.corners[first, 0]) @ normal)
    along = np.asarray((normal[1], -normal[0], 0.0))
    along *= math.copysign(1.0, float(along @ np.asarray((-1.0, 1.0, 0.0))))
    x, y, z = seat-height*normal+math.tan(math.radians(TICKET_ANGLE_DEG))*(height+.7)*along+.7*normal
    return float(x), float(y), float(z)


def _layer_material(scheme: Scheme, layer: str) -> SurfaceMaterial:
    """圖層對材料，照方案的寫法直接查（不用產品的 PlanLayerMaterials）。"""
    plan, walls = scheme.scene.plan, scheme.scene.impedance_pa_s_per_m_by_wall
    assert plan is not None and walls is not None  # 這間房的外框牆全是固定阻抗
    wall, _, zone = layer.partition('.')
    if zone:
        return next(cell.material for corner, cells in (plan.corner_zones or {}).items() if corner == wall
                    for cell in cells if cell.id == zone)
    own = next((item.material for corner, item in (plan.corner_materials or {}).items() if corner == wall), None)
    if own is not None:
        return own
    return ConstantImpedance(impedance_pa_s_m=walls[plan.frame(scheme.scene.room_m).box_wall(wall)])


def independent_products(scheme: Scheme, paths: ShellPathTable, frequencies: np.ndarray) -> np.ndarray:
    """獨立答案：每條路徑每次反彈各自拿 cosθ 換角、向逐角材料入口求 Z(f,θ)，用 numpy 一次一個乘進 ΠR。"""
    air, ranges = construction_environment(density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s)
    rho_c = scheme.scene.density_kg_m3*scheme.scene.sound_speed_m_s
    seen: dict[tuple[str, float], np.ndarray] = {}
    product = np.ones((paths.path_count, len(frequencies)), dtype=np.complex128)
    for path in range(paths.path_count):
        for bounce in range(int(paths.order[path])):
            layer, cos = paths.layers[int(paths.bounce_layer[path, bounce])], float(paths.bounce_cos[path, bounce])
            if (layer, cos) not in seen:
                angle = math.degrees(math.acos(min(cos, 1.0)))
                seen[layer, cos] = np.asarray(surface_impedance_at_angles(_layer_material(scheme, layer),
                    jnp.asarray(frequencies), jnp.asarray([angle]), air=air, ranges=ranges)[0])[:, 0]
            z = seen[layer, cos]*cos
            product[path] *= (z-rho_c)/(z+rho_c)
    return product


def _searched_products(c: SixCategoryConstants, inputs: tuple[jax.Array, ...]) -> list[np.ndarray]:
    """搜尋側每支喇叭對主位真的拿去算早期能量的 ΠR：攔 ``solve_geometric_early`` 收到的路徑表與逐片阻抗。"""
    seen: list[tuple[early.GeometricEarlyTable, tuple[jax.Array, ...]]] = []
    solve = early.solve_geometric_early

    def observe(table: early.GeometricEarlyTable, rows: tuple[jax.Array, ...], *rest: jax.Array) -> early.GeometricEarlyJaxResult:
        seen.append((table, rows))
        return solve(table, rows, *rest)
    with patch.object(early, 'solve_geometric_early', observe):
        six_category_costs(c, *inputs)
    table, rows = seen[0]
    paths = [table.pairs[index*table.shape[1]].paths for index in range(table.shape[0])]
    return [np.asarray(aj.reflection_products(p, aj.bounce_impedances_by_patch(p, rows), float(c.rho_c))) for p in paths]


def _worst(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual-expected)/np.maximum(np.abs(expected), np.finfo(np.float64).tiny)))


def _against_independent(scheme: Scheme, pair: PairResult, searched: np.ndarray) -> dict[str, object]:
    """一支喇叭對主位：報表的路徑表與細軸反射能量、搜尋側的反射乘積，逐路徑逐頻對獨立答案。"""
    report = pair.report
    order = scheme.scene.reflection_order_k
    assert report.path_table is not None and report.points is not None and scheme.scene.plan is not None and order is not None
    speaker = {channel.role: channel.speaker_id for channel in scheme.channel_group.channels}[pair.role]
    x, y, z = scheme.receiver_set.primary.position_m
    paths = shell_path_table(plan_faces(PlanRoom.of(scheme.scene.plan, scheme.scene.room_m)), scheme.speakers[speaker].as_tuple(),
                             (x, y, z), max_order=order, tol_m=SHELL_GEOMETRY_TOL_M)
    axis = np.asarray(report.path_table.frequencies_hz)
    expected = independent_products(scheme, paths, axis)
    kept = 1.0-np.asarray(report.path_table.scattering_coefficient)
    spread = paths.dist_m/paths.dist_m[0]
    relative = kept[None, :]**paths.order[:, None]*np.abs(expected)**2/spread[:, None]**2
    reported = np.asarray([row.relative_direct_energy for row in report.path_table.rows])
    pressure = expected*np.exp(-2j*np.pi*axis[None, :]*paths.dist_m[:, None]/scheme.scene.sound_speed_m_s)/paths.dist_m[:, None]
    reflected = np.abs((pressure[1:]*np.sqrt(kept)[None, :]**paths.order[1:, None]).sum(axis=0))**2
    layer, index = paths.layers.index(TICKET_LAYER), int(np.argmin(np.abs(axis-TICKET_FREQUENCY_HZ)))
    point = next(i for i in range(paths.path_count) if paths.order[i] == 1 and paths.bounce_layer[i, 0] == layer)
    twice = [i for i in range(paths.path_count) for name in range(len(paths.layers))
             if len({round(float(v), 6) for v in paths.bounce_cos[i][paths.bounce_layer[i] == name]}) > 1]
    return dict(frequency_hz=float(axis[index]), angle_deg=math.degrees(math.acos(float(paths.bounce_cos[point, 0]))),
        report_reflection=math.sqrt(reported[point, index]/kept[index])*float(spread[point]),
        search_reflection=abs(complex(searched[point, index])), independent_reflection=abs(complex(expected[point, index])),
        twice=len(twice), layers_hit=sorted({paths.layers[int(i)] for i in paths.bounce_layer.ravel() if i >= 0}),
        report_worst=_worst(reported, relative), search_worst=_worst(searched[:paths.path_count], expected),
        reflected_worst=_worst(np.asarray([p.reflected_energy for p in report.points]), reflected))


def angled() -> dict[str, object]:
    """合成切角房：兩支喇叭對主位各比獨立答案（第一支有票上那一點、第二支有同一片打兩次），再比搜尋鏈由 θ 求出的阻抗。"""
    scheme = angled_case()
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)
    result = cases.numpy_result(scheme, np.asarray(inputs[4]))
    primary = [pair for pair in result.pairs if pair.receiver_id == scheme.receiver_set.primary.receiver_id]
    speakers = [_against_independent(scheme, pair, searched)
                for pair, searched in zip(primary, _searched_products(c, inputs), strict=True)]
    # 搜尋鏈：同一間房 24K 還沒貼（那一區是硬牆），θ 的棉厚取 100 mm，四路阻抗走產品鏈那一支。
    bare = angled_case(HARD_WALL.model_dump(mode='json'))
    designs, before = _wool_designs(bare), constants(bare)
    air, ranges = construction_environment(density_kg_m3=bare.scene.density_kg_m3, sound_speed_m_s=bare.scene.sound_speed_m_s)
    theta = np.asarray(baseline_theta(designs), dtype=np.float64)
    assert len(theta) == 1, design_names(designs)
    chain = four_route_impedances(designs, before, air=air, ranges=ranges)(jnp.asarray([.1]), before)
    # #2077 之前的評分常數（每片一個 0° 角）：同一間房、同一組材料，指紋要不同，舊帳本才接不下去。
    count = len(c.patch_ids)
    old = c._replace(bounce_angle=np.zeros_like(c.bounce_angle), angle_offsets=np.arange(count+1), angles_deg=np.zeros(count),
                     cosines=np.ones(count))
    return dict(speakers=speakers, fingerprint_moved=objective_fingerprint(old) != objective_fingerprint(c), angle_counts=np.diff(c.angle_offsets).tolist(), same_angles=np.array_equal(before.angles_deg, c.angles_deg),
        chain_worst=[_worst(np.asarray(a), np.asarray(b)) for a, b in zip(chain[1:3], inputs[1:3], strict=True)])


def _wool_designs(bare: Scheme) -> tuple[SurfaceDesign, ...]:
    kept = start_config.scene_wall_materials(bare, capabilities=load_capabilities(config_path('capabilities.toml')), directivity=DIRECTIVITY)
    presets = tuple(TICKET_WOOL if name == 'back_right@wool' else None for name in surface_ids(scheme_patch_keys(bare)))
    return start_config.designs_for(presets, _settings(), kept=kept, mount=MOUNT_ON_WALL)


def angled_gradient() -> dict[str, object]:
    """目標對棉厚 θ 的自動微分跟中央差分比（θ → 逐角 Z → 早期 → 分數）；聲壓固定。

    交接權重照設計不帶導數，所以牆面全用很硬的固定阻抗，讓交接頻率停在上限（同 :func:`gradients`）。
    ``frozen`` 是早期那一路阻抗不帶導數時的梯度，跟全的差＝逐角 Z 真的傳回來的那一份。"""
    hard = {"kind": "constant_impedance", "impedance_pa_s_m": 411.6*500}
    bare = angled_case(HARD_WALL.model_dump(mode='json'), slanted=hard, walls_pa_s_m=411.6*500)
    designs = _wool_designs(bare)
    c = constants(bare)
    air, ranges = construction_environment(density_kg_m3=bare.scene.density_kg_m3, sound_speed_m_s=bare.scene.sound_speed_m_s)
    impedances = four_route_impedances(designs, c, air=air, ranges=ranges)
    pressure = cases.array_inputs(angled_case(slanted=hard, walls_pa_s_m=411.6*500), c)[4]
    flags = jnp.asarray(constant_absorption_mask(design_materials(designs), c.union_frequencies_hz))

    def costs(theta: jax.Array, freeze: bool = False) -> SixCategoryArrays:
        fem, normal, oblique, paris = impedances(theta, c)
        return six_category_costs(c, fem, normal, jax.lax.stop_gradient(oblique) if freeze else oblique, paris, pressure, flags)
    theta = jnp.asarray(baseline_theta(designs), dtype=jnp.float64)
    evaluate = jax.jit(lambda t: costs(t).objective_total)
    step = DIFFERENCE_STEP*theta[0]
    central = (float(evaluate(theta.at[0].add(step)))-float(evaluate(theta.at[0].add(-step))))/(2*float(step))
    return dict(automatic=float(jax.jit(jax.grad(evaluate))(theta)[0]*theta[0]), central=central*float(theta[0]),
        frozen=float(jax.jit(jax.grad(lambda t: costs(t, True).objective_total))(theta)[0]*theta[0]),
        capped=bool(costs(theta).capped_by_upper_limit))


def flat_against_box() -> dict[str, float]:
    """沒推沒切的平面對長方體（一面牆是多層構造）：長方體那一路早就逐角，是最強的獨立對照。細軸、密軸合成的報表帶與路徑表都比。"""
    box = cases.scheme_case('changed_wall')
    document = box.model_dump(mode='json')
    document['scene']['plan'] = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0}, "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}).model_dump(mode='json')
    pressure = np.asarray(cases.array_inputs(box, cases.constants(box))[4])

    def read(result: SchemeResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        report = result.pairs[0].report
        assert report.points is not None and report.path_table is not None
        early_names = ('direct_energy', 'reflected_energy', 'interference_energy')
        rows = sorted(report.path_table.rows, key=lambda row: (row.order, row.wall_sequence))
        return (np.asarray([[getattr(p, name) for name in early_names] for p in report.points]),
                np.asarray([[getattr(b, name) for name in early_names] for b in report.bands]),
                np.asarray([row.relative_direct_energy for row in rows]))
    pairs = zip(('points', 'bands', 'paths'), read(cases.numpy_result(Scheme.model_validate(document), pressure)),
                read(cases.numpy_result(box, pressure)), strict=True)
    return {name: _worst(flat, reference) for name, flat, reference in pairs}


def measure(name: str) -> dict[str, object]:
    scheme = angled_case() if name == 'angled' else plan_case(name)
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)
    result = six_category_costs(c, *inputs)
    compiled = jax.jit(lambda *args: six_category_costs(c, *args))(*inputs)
    reference = cases.numpy_result(scheme, np.asarray(inputs[4]))
    values, total = cases.numpy_costs(reference)
    swapped = six_category_costs(c._replace(fixed_normal=c.fixed_normal[::-1], fixed_late_alpha=c.fixed_late_alpha[::-1]), *inputs)
    # 只動固定斜牆那幾格逐角阻抗（垂直入射與晚期吸音不動）：早期那一路真的用它才會變。
    turned = six_category_costs(c._replace(fixed_early=c.fixed_early[:, ::-1]), *inputs)
    names = score_array_names(c)
    dynamic = jax.jit(lambda arrays, *args: six_category_costs(c._replace(**dict(zip(names, arrays, strict=True))), *args))(
        double_precision_score_arrays(c), *inputs) if name == 'whole' else None
    return dict(low_formal=cases.numpy_low_frequency(scheme, np.asarray(inputs[4])), low_double=cases.jax_low_frequency(c, inputs[4], result),
        low_compiled=cases.jax_low_frequency(c, inputs[4], compiled, compiled=True),
        reference=values.tolist(), reference_total=total, double=np.asarray(result[:6]).tolist(),
        compiled=np.asarray(compiled[:6]).tolist(), dynamic=None if dynamic is None else np.asarray(dynamic[:6]).tolist(),
        dynamic_names=[n for n in names if n.startswith('fixed_')], product_total=float(result.product_total), flags=np.asarray(result[6:12]).tolist(),
        swapped=np.asarray(swapped[:6]).tolist(), turned=np.asarray(turned[:6]).tolist(), weights=c.category_weights.tolist(),
        patch_ids=[str(x) for x in c.patch_ids], fixed_patch_ids=[str(x) for x in c.fixed_patch_ids],
        angles=c.angles_deg.tolist(), angle_offsets=c.angle_offsets.tolist(),
        reflection_orders=[int(max(c.order[int(c.path_offsets[int(i)]):int(c.path_offsets[int(i)+1])])) for i in c.primary_pair_indices],
        reflection_coverage=np.asarray(c.reflection_coverage).tolist())


def gradients() -> dict[str, object]:
    """兩種合分對四路阻抗與聲壓的自動微分，跟中央差分比（同長方體那一題的五個方向）。

    交接權重照設計不帶導數（crossover_weights_arrays），跟長方體那一題一樣避開可變權重：兩面斜牆給硬牆，
    Schroeder 頻率落在上限以上（硬切），差分裡就沒有權重跟著材料動的那一份。"""
    hard = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 411.6*150}}
    scheme = plan_case('zoned', corners={"back_left": hard, "back_right": hard})
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)

    def value(theta: jax.Array) -> jax.Array:
        perturbed = [x*(1.+theta[i]) for i, x in enumerate(inputs[:5])]+[inputs[5]]
        ripple = jnp.sin(jnp.log2(jnp.asarray(c.fem_frequencies_hz)))
        perturbed[4] = inputs[4]*(1.+theta[-1]*ripple[None, None, :])
        r = six_category_costs(c, *perturbed)
        return jnp.stack((r.objective_total, r.product_total))
    origin = jnp.zeros(5, dtype=jnp.float64)
    evaluate = jax.jit(value)
    automatic = np.asarray(jax.jit(jax.jacrev(value))(origin))
    central = np.empty_like(automatic)
    for i in range(5):
        delta = origin.at[i].set(DIFFERENCE_STEP)
        central[:, i] = (np.asarray(evaluate(delta))-np.asarray(evaluate(-delta)))/(2*DIFFERENCE_STEP)
    capped = bool(six_category_costs(c, *inputs).capped_by_upper_limit)
    return dict(automatic=automatic.tolist(), central=central.tolist(), capped=capped)


def refused() -> str:
    """切了角卻沒給斜牆材質：第三階段不准讓斜牆跟著側牆（設計面片）換。"""
    try:
        constants(plan_case('whole', corners={"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}}}))
    except ValueError as exc:
        return str(exc)
    return ''


def main(output: Path) -> None:
    # 長方體那一路的密軸最吃記憶體，趁行程還小先跑，不跟後面各案例留下的疊在一起。
    flat = flat_against_box()
    records = {name: measure(name) for name in ('whole', 'zoned', 'furniture', 'corner', 'angled')}
    output.write_text(json.dumps(dict(cases=records, gradients=gradients(), refused=refused(), angled=angled(),
                                      angled_gradient=angled_gradient(), flat=flat), allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
