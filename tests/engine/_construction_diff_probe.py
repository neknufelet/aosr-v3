"""可微構造入口的隔離算數子行程（#561）；雙精度由正式開機入口開，父考卷只讀它寫的結果。"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

from aosr.runtime import configure_calculation_jax

configure_calculation_jax()

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import TypeAdapter

from aosr.config.construction_presets import load_construction_presets
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants, load_physics_constants
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.materials import construction
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction_diff import ConstructionTemplate, build_template, surface_impedance_from_parameters
from aosr.materials.construction_models import SurfaceMaterial

# 20 Hz～8 kHz 對數取樣，涵蓋空腔共振與多孔材外推區；角度用無規入射那一格（Paris，0～90 度不含 90）。
FREQUENCIES = np.geomspace(20., 8000., 61)
GRADIENT_FREQUENCIES = (80., 1000.)
SHORT_AXES = tuple((start, start + 1., start + 2.) for start in (59., 100., 200., 500., 1000.))
OBLIQUE_DEG = 60.
STEP = 1e-5  # 中央差分相對步長，同 _transfer_matrix_probe.gradients。
# 單參數擾動倍數：夠小讓預設仍過既有入口的格式與範圍檢查（縫寬小於縫距、孔徑分界、Komatsu 流阻範圍），
# 又遠大於捨入：參數有接進公式時阻抗一定會變，沒接進去時 changed 為 False、考卷紅。不是容差。
PERTURB = 1.01

Parameters = dict[str, jax.Array]


def _bits(value: jax.Array) -> dict[str, object]:
    array = np.asarray(value)
    return {"real": [float(x).hex() for x in array.real.reshape(-1)],
            "imag": [float(x).hex() for x in array.imag.reshape(-1)],
            "dtype": str(value.dtype), "shape": list(array.shape)}


def _templates(air: PhysicsConstants, extra: dict[str, object]) -> dict[str, ConstructionTemplate]:
    """每筆預設，加上父考卷交來的考卷構造（#1171 黏住鋼板的背襯不是預設，從檔案帶進來）。"""
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    documents = {preset.id: preset.material for preset in load_construction_presets(config_path("construction_presets.toml"))}
    assert not set(documents) & set(extra), "考卷構造不准跟預設同名"
    return {name: build_template(adapter.validate_python(document), jnp.asarray(FREQUENCIES), air=air, ranges=ranges)
            for name, document in {**documents, **extra}.items()}


def identity(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """基準值上可微入口對既有兩個入口；父考卷逐位比。"""
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    frequencies, angles = jnp.asarray(FREQUENCIES), tmm.diffuse_incidence_angles_deg(method="paris")
    rows: dict[str, object] = {}
    for name, template in templates.items():
        base = template.baseline_parameters()
        rows[name] = {
            "variables": list(template.names),
            "normal": _bits(surface_impedance_from_parameters(template, base, frequencies, air=air)),
            "normal_existing": _bits(construction.surface_impedance(template.material, frequencies, air=air, ranges=ranges)[0]),
            "angles": _bits(surface_impedance_from_parameters(template, base, frequencies, air=air, incidence_angles_deg=angles)),
            "angles_existing": _bits(construction.surface_impedance_at_angles(
                template.material, frequencies, angles, air=air, ranges=ranges)[0]),
        }
    return rows


def _loss(template: ConstructionTemplate, air: PhysicsConstants, frequency: float, oblique: bool,
          dtype: type = jnp.float64) -> Callable[[Parameters], jax.Array]:
    """實數純量：阻抗實虛部（除 ρc）加吸音；斜入射那支用 60 度。頻率與角度照 dtype 建，單精度路才不被升回雙精度。"""
    def loss(parameters: Parameters) -> jax.Array:
        angles = jnp.asarray([OBLIQUE_DEG], dtype=dtype) if oblique else None
        z = surface_impedance_from_parameters(template, parameters, jnp.asarray([frequency], dtype=dtype), air=air,
                                              incidence_angles_deg=angles)
        alpha = tmm.reflection_and_absorption_coefficient(z, air=air, incidence_angles_deg=angles)[1]
        return jnp.sum((jnp.real(z) + 0.3 * jnp.imag(z)) / air.rho_c + 0.7 * alpha)
    return loss


def gradients(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> list[dict[str, object]]:
    """每筆預設的每個變數：jit(grad) 對中央差分，比無量綱 p·dL/dp。"""
    rows: list[dict[str, object]] = []
    for name, template in templates.items():
        base = template.baseline_parameters()
        for frequency in GRADIENT_FREQUENCIES:
            for oblique in (False, True):
                loss = jax.jit(_loss(template, air, frequency, oblique))
                automatic = jax.jit(jax.grad(_loss(template, air, frequency, oblique)))(base)
                for variable in template.names:
                    value = base[variable]
                    delta = value * STEP
                    central = (loss({**base, variable: value + delta}) - loss({**base, variable: value - delta})) / (2 * delta)
                    rows.append({"preset": name, "variable": variable, "frequency": frequency, "oblique": oblique,
                                 "automatic_scaled": float(automatic[variable] * value),
                                 "central_scaled": float(central * value)})
    return rows


def _short_axis(template: ConstructionTemplate, base: Parameters, air: PhysicsConstants) -> dict[str, object]:
    """四組參數、每段三個頻點（SHORT_AXES）的 vmap 對逐組直接呼叫：四組相同與四組不同各一輪。

    三個頻點逐組算時塞不滿一個向量暫存器，四組一起算就塞滿，兩邊走不同的機器碼；61 點的長軸看不到（#2082 審查第 1 輪）。
    """
    batched, pointwise = [], []
    for scales in ((1., 1., 1., 1.), (1., 1.01, 1.03, 1.07)):
        points = [{key: value * scale for key, value in base.items()} for scale in scales]
        batch = {key: jnp.stack([point[key] for point in points]) for key in base}
        for axis in SHORT_AXES:
            def evaluate(parameters: Parameters, frequencies: jax.Array = jnp.asarray(axis)) -> jax.Array:
                return surface_impedance_from_parameters(template, parameters, frequencies, air=air)
            batched.append(jax.vmap(evaluate)(batch))
            pointwise.append(jnp.stack([evaluate(point) for point in points]))
    base_axis = jnp.asarray(SHORT_AXES[0])
    def direct(parameters: Parameters) -> jax.Array:
        return surface_impedance_from_parameters(template, parameters, base_axis, air=air)
    return {"jit": _bits(jax.jit(direct)(base)), "direct": _bits(direct(base)),
            "vmap": _bits(jnp.stack(batched)), "pointwise": _bits(jnp.stack(pointwise))}


def transforms(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """jit 對直接呼叫；vmap 兩組參數（基準、基準乘 1.07）對逐組直接呼叫；另加短頻率軸 _short_axis。"""
    frequencies, angles = jnp.asarray(FREQUENCIES), jnp.asarray([0., 45., 80.])
    rows: dict[str, object] = {}
    for name, template in templates.items():
        base = template.baseline_parameters()
        batch = {key: jnp.stack([value, value * 1.07]) for key, value in base.items()}
        points = [{key: value[i] for key, value in batch.items()} for i in range(2)]
        row: dict[str, object] = {}
        for label, theta in (("normal", None), ("angles", angles)):
            def evaluate(parameters: Parameters, theta: jax.Array | None = theta, template: ConstructionTemplate = template) -> jax.Array:
                return surface_impedance_from_parameters(template, parameters, frequencies, air=air, incidence_angles_deg=theta)
            row[label] = {"jit": _bits(jax.jit(evaluate)(base)), "direct": _bits(evaluate(base)),
                          "vmap": _bits(jax.vmap(evaluate)(batch)),
                          "pointwise": _bits(jnp.stack([evaluate(point) for point in points]))}
        row["short"] = _short_axis(template, base, air)
        rows[name] = row
    return rows


def single(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """單精度路：同一個雙精度行程裡交 float32 的參數、頻率、角度；量跟雙精度差多少，不判。"""
    f64, f32 = jnp.asarray(FREQUENCIES), jnp.asarray(FREQUENCIES, dtype=jnp.float32)
    # Paris 那一格最後一點是 90 度往下一個雙精度位，轉單精度會捨成 90 被拒收；這裡用兩種精度都精確的整數度。
    a64, a32 = jnp.arange(0., 90., 1.), jnp.arange(0., 90., 1., dtype=jnp.float32)
    rows: dict[str, object] = {}
    for name, template in templates.items():
        base = template.baseline_parameters()
        low = {key: value.astype(jnp.float32) for key, value in base.items()}
        row: dict[str, object] = {}
        for label, (t64, t32) in (("normal", (None, None)), ("angles", (a64, a32))):
            exact = np.asarray(surface_impedance_from_parameters(template, base, f64, air=air, incidence_angles_deg=t64))
            value = surface_impedance_from_parameters(template, low, f32, air=air, incidence_angles_deg=t32)
            approx = np.asarray(value).astype(np.complex128)
            row[label] = {"dtype": str(value.dtype), "finite": bool(np.all(np.isfinite(approx))),
                          "max_rel": float(np.max(np.abs(approx - exact) / np.abs(exact)))}
        grad = jax.jit(jax.grad(_loss(template, air, GRADIENT_FREQUENCIES[1], True, jnp.float32)))(low)
        row["gradient_dtypes"] = sorted({str(value.dtype) for value in grad.values()})
        row["gradient_finite"] = all(bool(jnp.all(jnp.isfinite(value))) for value in grad.values())
        rows[name] = row
    return rows


def perturb(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """每個變數單獨乘 PERTURB：可微入口對「那一層那一格改成同一個值、重新驗證、走既有入口」；換錯層、換錯欄位、參數被忽略都對不上。"""
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    frequencies, angles = jnp.asarray(FREQUENCIES), tmm.diffuse_incidence_angles_deg(method="paris")
    rows: dict[str, object] = {}
    for name, template in templates.items():
        base = template.baseline_parameters()
        baseline = surface_impedance_from_parameters(template, base, frequencies, air=air)
        row: dict[str, object] = {}
        for variable in template.variables:
            value = variable.baseline * PERTURB
            document = template.material.model_dump()
            document["layers"][variable.layer_index - 1][variable.field] = value
            rebuilt = adapter.validate_python(document)
            parameters = {**base, variable.name: jnp.asarray(value)}
            normal = surface_impedance_from_parameters(template, parameters, frequencies, air=air)
            row[variable.name] = {
                "normal": _bits(normal),
                "normal_existing": _bits(construction.surface_impedance(rebuilt, frequencies, air=air, ranges=ranges)[0]),
                "angles": _bits(surface_impedance_from_parameters(template, parameters, frequencies, air=air, incidence_angles_deg=angles)),
                "angles_existing": _bits(construction.surface_impedance_at_angles(rebuilt, frequencies, angles, air=air, ranges=ranges)[0]),
                "changed": not bool(jnp.array_equal(normal, baseline)),
            }
        rows[name] = row
    return rows


def _error(action: Callable[[], object]) -> str:
    try:
        action()
    except ValueError as exc:
        return str(exc)
    return ""


def rejections(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """建樣板照舊走既有檢查；求值只認樣板列的鍵、零維值；固定阻抗與實測表不收。"""
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    frequencies = jnp.asarray(FREQUENCIES)
    porous = {"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 19100., "material_class": "fibrous"}
    low_sigma = adapter.validate_python({"kind": "assembly", "backing": "rigid", "layers": [{**porous, "flow_resistivity_pa_s_m2": 100.}]})
    constant = adapter.validate_python({"kind": "constant_impedance", "impedance_pa_s_m": 2000.})
    template = next(iter(templates.values()))
    base = template.baseline_parameters()
    first = template.names[0]
    subset = build_template(template.material, frequencies, air=air, ranges=ranges, variables=(first,))
    return {
        "existing_check": _error(lambda: build_template(low_sigma, frequencies, air=air, ranges=ranges)),
        "constant": _error(lambda: build_template(constant, frequencies, air=air, ranges=ranges)),
        "unknown_variable": _error(lambda: build_template(template.material, frequencies, air=air, ranges=ranges, variables=("layer9.thickness_m",))),
        "missing_key": _error(lambda: surface_impedance_from_parameters(template, {}, frequencies, air=air)),
        "extra_key": _error(lambda: surface_impedance_from_parameters(template, {**base, "layer9.thickness_m": base[first]}, frequencies, air=air)),
        "batched_value": _error(lambda: surface_impedance_from_parameters(template, {**base, first: jnp.stack([base[first]] * 2)}, frequencies, air=air)),
        "subset_names": list(subset.names),
        "first": first,
        # 只放一個變數時其他欄位固定在基準值；基準上跟全部當變數逐位相同。
        "subset_bitwise": bool(jnp.array_equal(surface_impedance_from_parameters(subset, {first: base[first]}, frequencies, air=air),
                                               surface_impedance_from_parameters(template, base, frequencies, air=air))),
    }


def table_hits(templates: dict[str, ConstructionTemplate], air: PhysicsConstants) -> dict[str, object]:
    """g3 2-19：實測表第一列正好是產品頻率軸上的 987.0149… Hz（單精度存不下），第二列高 0.00003 Hz；阻抗 1000、2000（考卷自編）。
    x0 是貼在這張表原牆上的構造，其餘五面保留這張表（頂層實測固定材料）。單精度求值兩條路：單片樣板那一條
    （``design_templates`` → ``surface_impedance_from_parameters``）、四路阻抗那一條（有限元素軸、報表軸、無規入射的聯集軸），
    直接與 jit 各一次；回 x0 與 x1 整條軸的值，與既有入口（雙精度）同一條軸的值。不用 ``templates``（預設構造與這題無關）。"""
    from types import SimpleNamespace

    from aosr.config.frequency_axis import GEOMETRIC_LANE_FREQUENCIES_HZ
    from aosr.config.material_gradient import MOUNT_ON_WALL, load_material_gradient_settings
    from aosr.geometry.shoebox import Wall
    from aosr.gradient import impedance_angles
    from aosr.gradient import descent
    from aosr.gradient import surface_design
    from aosr.gradient.boundary import surface_id
    from aosr.materials.construction_models import AirLayer, Assembly, MeasuredImpedance, MeasuredImpedancePoint, MountedOnWall
    from aosr.scoring.six_category_jax import SixCategoryConstants

    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    lane = np.asarray(GEOMETRIC_LANE_FREQUENCIES_HZ, dtype=np.float64)
    at = int(np.flatnonzero((lane > 986.) & (lane < 988.))[0])
    axis = lane[at - 2:at + 3]
    hit = float(axis[2])
    assert float(np.float32(hit)) != hit and float(np.float32(hit)) == float(np.float32(hit + .00003))
    wall = MeasuredImpedance(points=(MeasuredImpedancePoint(frequency_hz=hit, real_pa_s_m=1000., imag_pa_s_m=0.),
                                     MeasuredImpedancePoint(frequency_hz=hit + .00003, real_pa_s_m=2000., imag_pa_s_m=0.)),
                             base_assembly=Assembly(layers=(AirLayer(thickness_m=.1),), backing="air"), source_and_conditions="考卷自編")
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    walls = tuple(Wall.all())
    designs = surface_design.wall_designs_from_presets(
        ("glass_wool_48k_50mm_gap50", *(None,) * (len(walls) - 1)), settings, presets,
        kept={surface_id(item): wall for item in walls}, mount=MOUNT_ON_WALL)
    mounted = surface_design.design_template_material(designs[0])
    assert isinstance(mounted, MountedOnWall) and mounted.wall == wall and designs[1].kept_material == wall
    theta = jnp.asarray(descent.baseline_theta(designs), dtype=jnp.float32)
    bound = impedance_angles.design_templates(designs, jnp.asarray(axis), air=air, ranges=ranges)
    first = bound[0]
    assert first is not None
    single_axis = jnp.asarray(axis, dtype=jnp.float32)
    paris = np.asarray([45.])
    constants = SimpleNamespace(fem_frequencies_hz=axis, frequencies_hz=axis, union_frequencies_hz=axis,
                                angle_offsets=np.zeros(len(walls) + 1, dtype=int), angles_deg=np.zeros(0), paris_angles_deg=paris)
    arrays = cast(SixCategoryConstants, constants)
    impedances = impedance_angles.four_route_impedances(designs, arrays, air=air, ranges=ranges, single_precision=True)

    def chain(values: jax.Array) -> jax.Array:
        return surface_impedance_from_parameters(first, impedance_angles.surface_parameters(designs, values)[0], single_axis, air=air)

    def six(values: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return impedances(values, arrays)

    rows: dict[str, object] = {}
    for mode, run_chain, run_six in (("eager", chain, six), ("jit", jax.jit(chain), jax.jit(six))):
        fem, normal, _, diffuse = run_six(theta)
        rows[mode] = {"chain_x0": _bits(run_chain(theta)), "fem_x0": _bits(fem[0]), "normal_x0": _bits(normal[0]),
                      "paris_x0": _bits(diffuse[0][:, 0]), "fem_x1": _bits(fem[1]), "normal_x1": _bits(normal[1]),
                      "paris_x1": _bits(diffuse[1][:, 0])}
    exact, angles = jnp.asarray(axis), jnp.asarray(paris)
    rows["existing"] = {
        "x0": _bits(construction.surface_impedance(mounted, exact, air=air, ranges=ranges)[0]),
        "x0_paris": _bits(construction.surface_impedance_at_angles(mounted, exact, angles, air=air, ranges=ranges)[0][:, 0]),
        "x1": _bits(construction.surface_impedance(wall, exact, air=air, ranges=ranges)[0]),
        "x1_paris": _bits(construction.surface_impedance_at_angles(wall, exact, angles, air=air, ranges=ranges)[0][:, 0])}
    return rows


def tube(air: PhysicsConstants, cases: dict[str, object]) -> dict[str, object]:
    """#2076 一般圓孔板圓管黏性解：產品入口的阻抗與可微入口的梯度，父考卷拿獨立公式比。

    構造與頻率由父考卷從 _perforated_tube_cases 寫成檔交來（子行程不 import 考卷套件）。
    梯度是板＋空腔剛背那筆的 Re Z／ρc、Im Z／ρc 對板厚、孔徑、孔距，乘參數值成無量綱 p·dZ/dp。
    """
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    documents = cast(dict[str, dict[str, object]], cases["documents"])
    frequencies = jnp.asarray(cast(list[float], cases["frequencies"]))

    def normal(document: dict[str, object], axis: jax.Array) -> dict[str, object]:
        return _bits(construction.surface_impedance(adapter.validate_python(document), axis, air=air, ranges=ranges)[0])

    rows: dict[str, object] = {
        "cavity": normal(documents["cavity"], frequencies),
        "full_100": normal(documents["full"], jnp.asarray([100.])),
        **{"wide_" + name: normal(documents["wide_" + name], frequencies) for name in cast(list[str], cases["wide"])},
    }
    names = tuple(f"layer1.{field}" for field in cast(list[str], cases["fields"]))
    template = build_template(adapter.validate_python(documents["cavity"]), frequencies, air=air, ranges=ranges,
                              variables=names)
    base = template.baseline_parameters()
    gradients: list[dict[str, object]] = []
    for frequency in cast(list[float], cases["gradient_frequencies"]):
        for part, take in (("real", jnp.real), ("imag", jnp.imag)):
            def loss(parameters: Parameters, frequency: float = frequency,
                     take: Callable[[jax.Array], jax.Array] = take) -> jax.Array:
                z = surface_impedance_from_parameters(template, parameters, jnp.asarray([frequency]), air=air)
                return jnp.sum(take(z)) / air.rho_c
            automatic = jax.jit(jax.grad(loss))(base)
            for name in names:
                gradients.append({"frequency": frequency, "part": part, "field": name.split(".", 1)[1],
                                  "value": float(base[name]), "automatic_scaled": float(automatic[name] * base[name])})
    rows["gradients"] = gradients
    one = jnp.asarray(.01)
    rows["rejects_end_correction"] = _error(lambda: tmm.perforated_panel_layer(
        frequencies, one, one, air=air, open_area=jnp.asarray(.1), method="circular_tube", end_correction="jb"))
    return rows


def main() -> None:
    mode, output, extra = sys.argv[1:]
    air = load_physics_constants(config_path("physics_constants.toml"))
    if mode == "tube":
        rows: object = tube(air, json.loads(Path(extra).read_text()))
    else:
        templates = _templates(air, json.loads(Path(extra).read_text()))
        actions = {"identity": identity, "gradients": gradients, "transforms": transforms, "single": single,
                   "rejections": rejections, "perturb": perturb, "table_hits": table_hits}
        rows = actions[mode](templates, air)
    result = {"dtype": str(jnp.asarray(0.).dtype), "rows": rows}
    Path(output).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
