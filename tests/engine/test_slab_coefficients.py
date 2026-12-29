"""固定薄層的材料係數與導數（#2208 A2）：三型材料加布，值對另一套算法、導數對改材料物件的差分。

- 值的對照不走產品那條式子：材料列取 04 正式解用的 :func:`~aosr.physics.plan_linings.plan_lining`，薄層混合在這裡另寫一份
  （把切面與材料面排在一起、一小段一小段加起來）。
- 導數的對照是差分：把材料物件的那一格換掉、重新驗證、重算上面那份對照值；不碰任何可微入口。長度差 0.02 mm，
  其他參數各用自己單位的步長；相對差 1e-6。切面上用同一步長的單邊五點差分，相對差 1e-4（單邊差分自己比較粗）。
- 薄薄一條棉露在一片裡時，係數隨厚度彎得很快，0.02 mm 的兩點差分自己就差到 1e-6 以上；那一題用同一步長的四階差分核，
  另外核兩點差分的誤差照步長平方縮小（證明差的是差分、不是導數）。
- 材料數字全是公開預設（``construction_presets.toml``）或 W0 小房用過的那幾種。
"""
from __future__ import annotations

import ast
import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_environment import construction_environment
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.materials import slab_coefficients as slabs
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, ConstructionNote, FabricLayer, Layer, MeasuredImpedance, MeasuredImpedancePoint,
    MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer, SlottedLayer, SurfaceMaterial, layer_depth_m,
)
from aosr.materials.volume_coefficients import VolumeCoefficients, fluid_coefficients
from aosr.physics.plan_linings import plan_lining

RHO, SPEED = 1.2, 343.0
FREQUENCIES = tuple(float(value) for value in np.geomspace(20.0, 300.0, 12))
OMEGA = 2.0 * math.pi * np.asarray(FREQUENCIES)
CUTS = (0.05, 0.10, 0.15, 0.20)
ZONE = "x0.a"
WALL = ConstantImpedance(impedance_pa_s_m=40000.0)
FLOOR = ConstantImpedance(impedance_pa_s_m=15000.0)
RELATIVE = 1e-6  # 中央差分的尺
ONE_SIDED = 1e-4  # 切面上單邊差分的尺
LENGTH_STEP_M = 2e-5
CONNECTED = 1.0 / 1e-3  # 接回去的側邊、沒有布的切面：1/(1e-3 Pa·s/m)
Row = NDArray[np.complex128]
Rows = dict[str, Row]


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


@functools.cache
def _environment() -> tuple[PhysicsConstants, PorousModelRanges]:
    return construction_environment(density_kg_m3=RHO, sound_speed_m_s=SPEED)


# ---- 材料 ----

def _wool(thickness: float, sigma: float = 6900.0) -> PorousLayer:
    return PorousLayer(thickness_m=thickness, flow_resistivity_pa_s_m2=sigma, material_class="fibrous", model="komatsu")


def _miki(thickness: float, sigma: float = 10000.0) -> PorousLayer:
    return PorousLayer(thickness_m=thickness, flow_resistivity_pa_s_m2=sigma, material_class="fibrous", model="miki")


def _air(thickness: float) -> AirLayer:
    return AirLayer(thickness_m=round(thickness, 9))


def _mounted(*layers: Layer, wall: ConstantImpedance | MeasuredImpedance | Assembly = WALL) -> MountedOnWall:
    return MountedOnWall(layers=layers, wall=wall)


def _perforated_panel() -> PerforatedLayer:
    return PerforatedLayer(thickness_m=0.0125, hole_diameter_m=0.008, hole_spacing_m=0.018, hole_pattern="square",
                           backing_fabric_surface_mass_kg_m2=0.063, backing_fabric_flow_resistance_pa_s_m=236.0)


def _heavy_panel() -> PerforatedLayer:
    """同一片穿孔板，寫了板重：板厚動時板重跟著走。"""
    return PerforatedLayer(thickness_m=0.0125, hole_diameter_m=0.008, hole_spacing_m=0.018, hole_pattern="square", surface_mass_kg_m2=9.0,
                           backing_fabric_surface_mass_kg_m2=0.063, backing_fabric_flow_resistance_pa_s_m=236.0)


def _slotted_panel() -> SlottedLayer:
    return SlottedLayer(thickness_m=0.0125, slot_width_m=0.005, slot_spacing_m=0.0318,
                        backing_fabric_surface_mass_kg_m2=0.063, backing_fabric_flow_resistance_pa_s_m=236.0)


def _micro_panel() -> MicroPerforatedLayer:
    return MicroPerforatedLayer(thickness_m=0.001, hole_diameter_m=0.0005, hole_spacing_m=0.00505, hole_pattern="square",
                                surface_mass_kg_m2=1.13)


def _perforated(depth: float) -> MountedOnWall:
    return _mounted(_perforated_panel(), _wool(0.030), _air(depth - 0.0425))


def _slotted(depth: float) -> MountedOnWall:
    return _mounted(_slotted_panel(), _wool(0.025), _air(depth - 0.0375))


def _slotted_air(depth: float) -> MountedOnWall:
    return _mounted(_slotted_panel(), _air(depth - 0.0125))


def _micro(depth: float) -> MountedOnWall:
    return _mounted(_micro_panel(), _air(depth - 0.001))


def _micro_wool(depth: float) -> MountedOnWall:
    return _mounted(_micro_panel(), _wool(0.025), _air(depth - 0.026))


def _vpr(depth: float) -> MountedOnWall:
    return _mounted(BoardLayer(surface_mass_kg_m2=5.154026, resistance_pa_s_m=516.847107, thickness_m=0.001),
                    PorousLayer(thickness_m=round(depth - 0.001, 9), model="komatsu", material_class="foam",
                                flow_resistivity_pa_s_m2=8644.0, frame_compression_modulus_pa=1000.0, frame_loss_factor=1.0))


CLOTH = FabricLayer(surface_mass_kg_m2=0.120, flow_resistance_pa_s_m=462.0)
RIGID = Assembly(layers=(_wool(0.05), _air(0.05)), backing="rigid")
TABLE = MeasuredImpedance(
    points=tuple(MeasuredImpedancePoint(frequency_hz=f, real_pa_s_m=r, imag_pa_s_m=x)
                 for f, r, x in ((40.0, 900.0, -2400.0), (100.0, 700.0, -900.0), (200.0, 600.0, -150.0))),
    base_assembly=Assembly(layers=(_wool(0.05), _air(0.02)), backing="rigid"), source_and_conditions="考卷自編的表")


# ---- 另一套算法：值 ----

def _impedance(material: SurfaceMaterial) -> Row:
    air, ranges = _environment()
    return np.asarray(surface_impedance(material, jnp.asarray(FREQUENCIES), air=air, ranges=ranges)[0])


def _row(values: object) -> Row:
    return np.asarray(values, dtype=np.complex128)


def _reference(material: SurfaceMaterial, *, cuts: tuple[float, ...] = CUTS) -> Rows:
    """一區的係數；鍵省掉區名（``wall``、``0:normal``、``side0``、``cut0``、``open0``）。單位都是「乘 jωρ 之前」。"""
    edges, ones = (0.0, *cuts), _row(np.ones(len(FREQUENCIES)))
    lining = plan_lining(material, FREQUENCIES, density_kg_m3=RHO, sound_speed_m_s=SPEED, label="對照")
    rows: Rows = {"wall": _row(1.0 / (_impedance(material) if lining is None else _row(lining.face)))}
    for k in range(len(cuts)):
        rows |= {f"{k}:normal": ones, f"{k}:tangent": ones, f"{k}:mass": ones, f"side{k}": CONNECTED * ones,
                 f"cut{k}": CONNECTED * ones, f"open{k}": ones}
    if lining is None:
        return rows
    ends = lining.ends_m()
    if lining.carved():
        depth = ends[-1]
        rows["wall"] = _row(1.0 / (_row(lining.face) - 1j * OMEGA * RHO * depth))
        for k, (low, high) in enumerate(zip(edges, cuts, strict=False)):
            free = min(max(high - depth, 0.0), high - low) / (high - low)
            free = 0.0 if abs(depth - high) <= 1e-9 else free
            rows |= {name: free * ones for name in (f"{k}:tangent", f"{k}:mass", f"open{k}")}
            rows[f"side{k}"] = _row((0.0 if free == 0.0 else CONNECTED) * ones)
        return rows
    for k, (low, high) in enumerate(zip(edges, cuts, strict=False)):
        marks = sorted({low, high, *(end for end in ends if low < end < high)})
        series, along, inertia = 0.0 * ones, 0.0 * ones, 0.0 * ones
        for start, stop in zip(marks, marks[1:], strict=False):
            layer = next((item for item in lining.layers if item.start_m <= (start + stop) / 2.0 < item.end_m), None)
            fluid = layer is not None and layer.kind == "fluid"
            stiff = _row(layer.stiffness) if layer is not None and fluid else ones
            squeeze = _row(layer.mass) if layer is not None and fluid else ones
            series, along, inertia = series + (stop - start) / stiff, along + (stop - start) * stiff, inertia + (stop - start) * squeeze
        rows |= {f"{k}:normal": (high - low) / series, f"{k}:tangent": along / (high - low), f"{k}:mass": inertia / (high - low)}
    for sheet in lining.sheets:
        place = next(k for k, cut in enumerate(cuts) if abs(cut - sheet.depth_m) <= 1e-9)
        rows[f"cut{place}"] = _row(1.0 / _row(sheet.impedance))
    return rows


def _full_key(name: str, zone: str = ZONE) -> str:
    if name == "wall":
        return f"wall:{zone}"
    if name.startswith(("side", "cut")):
        head = "side" if name.startswith("side") else "cut"
        return f"{head}:{zone}:{name.removeprefix(head)}"
    return f"slab:{zone}:{name}"


# ---- 受測物件 ----

def _layout(zones: Mapping[str, tuple[float, ...]] | None = None, *, extra: Sequence[str] = (), cloth: bool = True) -> slabs.SlabLayout:
    cuts = dict(zones or {ZONE: CUTS})
    keys: list[str] = []
    for zone, own in cuts.items():
        keys.append(f"wall:{zone}")
        for k in range(len(own)):
            keys += [*(f"slab:{zone}:{k}:{part}" for part in ("normal", "tangent", "mass")), f"side:{zone}:{k}"]
            keys += [f"cut:{zone}:{k}"] if cloth else []
    return slabs.SlabLayout(cuts_m=cuts, coefficient_keys=(*keys, *extra))


def _model(material: SurfaceMaterial, variables: Sequence[str] = (), *, cloth: bool = True) -> slabs.SlabCoefficients:
    return _models({ZONE: (material, variables)}, _layout(cloth=cloth))


def _models(designs: Mapping[str, tuple[SurfaceMaterial, Sequence[str]]], layout: slabs.SlabLayout) -> slabs.SlabCoefficients:
    air, ranges = _environment()
    return slabs.SlabCoefficients(
        layout, {zone: slabs.SlabDesign(material=material, name=f"受測{zone}", variables=tuple(variables))
                 for zone, (material, variables) in designs.items()}, FREQUENCIES, air=air, ranges=ranges)


def _column(result: slabs.SweepCoefficients, key: str) -> Row:
    return result.coefficients[:, result.coefficient_keys.index(key)]


def _close(actual: Row, expected: Row, what: str) -> None:
    gap = float(np.max(np.abs(actual - expected)))
    assert gap <= 1e-13 * max(1.0, float(np.max(np.abs(expected)))) + 1e-12 * float(np.max(np.abs(expected))), f"{what}：差 {gap}"


# ---- 換掉材料的一格（跟產品無關的差分用） ----

def _value(material: SurfaceMaterial, name: str) -> float:
    assert isinstance(material, MountedOnWall | Assembly)
    head, field = name.split(".")
    return float(getattr(material.layers[int(head.removeprefix("layer")) - 1], field))


def _replaced(material: SurfaceMaterial, name: str, value: float) -> SurfaceMaterial:
    """換掉一格、整份重新驗證；有板重的板改板厚時板重等比例跟著（同一種板）。"""
    assert isinstance(material, MountedOnWall | Assembly)
    head, field = name.split(".")
    place = int(head.removeprefix("layer")) - 1
    document = material.model_dump()
    layer = document["layers"][place]
    if field == "thickness_m" and layer.get("surface_mass_kg_m2") is not None:
        layer["surface_mass_kg_m2"] = layer["surface_mass_kg_m2"] / layer[field] * value
    layer[field] = value
    return type(material).model_validate(document)


def _step(name: str, value: float) -> float:
    return LENGTH_STEP_M if name.endswith(".thickness_m") else value * 1e-4


def _central(rows: Callable[[float], Rows], value: float, step: float) -> Rows:
    high, low = rows(value + step), rows(value - step)
    return {key: (high[key] - low[key]) / (2.0 * step) for key in high}


def _one_sided(rows: Callable[[float], Rows], value: float, step: float) -> Rows:
    """``step`` 正的是往厚、負的是往薄（五點，四階）。"""
    points = [rows(value + count * step) for count in range(5)]
    return {key: sum((weight * point[key] for weight, point in zip((-25.0, 48.0, -36.0, 16.0, -3.0), points, strict=True)),
                     np.zeros(len(FREQUENCIES), dtype=np.complex128)) / (12.0 * step) for key in points[0]}


def _fourth_order(rows: Callable[[float], Rows], value: float, step: float) -> Rows:
    near, far = _central(rows, value, step), _central(rows, value, 2.0 * step)
    return {key: (4.0 * near[key] - far[key]) / 3.0 for key in near}


def _changing(material: SurfaceMaterial, variable: str) -> Callable[[float], Rows]:
    """這一格的值 → 對照的整份係數。"""
    return lambda value: _reference(_replaced(material, variable, value))


def _near(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)


def _same_slope(result: slabs.SweepCoefficients, slope: Row, difference: Mapping[str, Row], step: float, what: str,
                keys: Mapping[str, str], *, ruler: float = RELATIVE) -> None:
    """每個係數各比一次：逐頻最大差除以差分的最大值；差分自己的捨入（係數的末位除以步長）另外讓出來。"""
    for name, key in keys.items():
        at = result.coefficient_keys.index(key)
        rounding = 8.0 * np.finfo(np.float64).eps * float(np.max(np.abs(result.coefficients[:, at]))) / abs(step)
        gap = float(np.max(np.abs(slope[:, at] - difference[name])))
        size = float(np.max(np.abs(difference[name])))
        assert gap <= ruler * size + rounding, f"{what}：{key} 的導數差 {gap}，差分 {size}"


ZONE_KEYS = {name: _full_key(name) for name in ("wall", *(f"{k}:{part}" for k in range(4) for part in ("normal", "tangent", "mass")),
                                                *(f"side{k}" for k in range(4)), *(f"cut{k}" for k in range(4)))}


# ---- 值：三型與布 ----

VALUE_CASES: dict[str, SurfaceMaterial] = {
    "棉滿到切面": _mounted(_wool(0.10)), "棉停在片中間": _mounted(_wool(0.075)),
    "棉後有空腔": _mounted(_wool(0.05), _air(0.0625)), "棉只在一片裡": _mounted(_wool(0.012), _air(0.108)),
    "兩種棉夾空腔": _mounted(_wool(0.03), _air(0.031), _wool(0.052, 12000.0)), "舊三木": _mounted(_miki(0.085)),
    "穿孔": _perforated(0.125), "開槽": _slotted(0.1125), "開槽不放棉": _slotted_air(0.1375), "微穿孔": _micro(0.1125),
    "微穿孔加棉": _micro_wool(0.1625), "黏合成品": _vpr(0.1375), "穿孔剛好在切面": _perforated(0.15), "穿孔用滿": _perforated(0.20),
    "穿孔貼在實測牆": MountedOnWall(layers=_perforated(0.125).layers, wall=TABLE),
    "固定阻抗": ConstantImpedance(impedance_pa_s_m=1234.5), "實測表": TABLE, "剛背": RIGID,
    "只有布": _mounted(CLOTH), "沒寫板厚的薄板": _mounted(BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=100.0)),
    "布在棉的外面": _mounted(CLOTH, _wool(0.10)), "布在棉與空腔中間": _mounted(_wool(0.05), CLOTH, _air(0.10)),
    "布直接貼牆": _mounted(_wool(0.10), CLOTH), "兩片布疊在一起": _mounted(CLOTH, CLOTH, _wool(0.05)),
}


@pytest.mark.parametrize("name", VALUE_CASES)
def test_values_match_another_calculation(name: str) -> None:
    """每一種材料的每一個係數都對得上另一套算法（材料列取 04 正式解那一份）。"""
    result = _model(VALUE_CASES[name]).evaluate(())
    expected = _reference(VALUE_CASES[name])
    for short, key in ZONE_KEYS.items():
        _close(_column(result, key), expected[short], f"{name} {key}")


def test_volume_formulas_by_hand() -> None:
    """片厚 H、棉長 w、空氣長 e：a＝H/(e＋w/a_w)、b＝(e＋w·a_w)/H、m＝(e＋w·m_w)/H，用另一片滿棉讀出來的 a_w、m_w 手算。"""
    result = _model(_mounted(_wool(0.0625))).evaluate(())
    a_wool, m_wool = _column(result, f"slab:{ZONE}:0:normal"), _column(result, f"slab:{ZONE}:0:mass")
    w, e, whole = 0.0125, 0.0375, 0.05
    _close(_column(result, f"slab:{ZONE}:1:normal"), _row(whole / (e + w / a_wool)), "法向")
    _close(_column(result, f"slab:{ZONE}:1:tangent"), _row((e + w * a_wool) / whole), "切向")
    _close(_column(result, f"slab:{ZONE}:1:mass"), _row((e + w * m_wool) / whole), "質量")
    assert np.max(np.abs(a_wool - 1.0)) > 0.1  # 棉真的跟空氣不一樣，上面三行才有在比


def test_pure_air_is_exactly_the_bare_wall() -> None:
    """純空腔的三個係數逐位等於 1、牆面是原牆自己：自動退回沒貼的房間。"""
    lined, bare = (_model(material).evaluate(()) for material in (_mounted(_air(0.0733)), WALL))
    slab = [index for index, kind in enumerate(lined.coefficient_kinds) if kind != "admittance"]
    assert np.all(lined.coefficients[:, slab] == 1.0) and np.array_equal(lined.coefficients, bare.coefficients)


@pytest.mark.parametrize("material", [_perforated(0.125), _micro(0.0625), _vpr(0.18)])
def test_piston_formulas_by_hand(material: MountedOnWall) -> None:
    """活塞型：佔滿的片 a＝1、b＝m＝0；跨過總深 d 那一片 b＝m＝e/H；牆面 Z′＝Z目標−jωρd，實部跟目標同一個。"""
    result, depth = _model(material).evaluate(()), math.fsum(layer_depth_m(layer) for layer in material.layers)
    for k, (low, high) in enumerate(zip((0.0, *CUTS), CUTS, strict=False)):
        share = 0.0 if depth >= high else 1.0 if depth <= low else (high - depth) / (high - low)
        assert np.all(_column(result, f"slab:{ZONE}:{k}:normal") == 1.0)
        for part in ("tangent", "mass"):
            _close(_column(result, f"slab:{ZONE}:{k}:{part}"), np.full(len(FREQUENCIES), share, dtype=np.complex128), part)
    target = _impedance(material)
    seen = 1.0 / _column(result, f"wall:{ZONE}")
    _close(_row(seen + 1j * OMEGA * RHO * depth), target, "扣掉那段空氣質量之前")
    assert np.max(np.abs(seen.real - target.real)) <= 1e-9 * np.max(np.abs(target))


def test_measured_table_keeps_inside_and_outside_apart() -> None:
    """實測表：表內照表（命中列就是表值），表外照底構造；薄層全當空氣。"""
    result = _model(TABLE).evaluate(())
    axis = np.asarray(FREQUENCIES)
    outside = (axis < 40.0) | (axis > 200.0)
    base = _impedance(TABLE.base_assembly)
    assert outside.any() and not outside.all()
    _close(1.0 / _column(result, f"wall:{ZONE}")[outside], base[outside], "表外")
    assert np.min(np.abs(1.0 / _column(result, f"wall:{ZONE}")[~outside] - base[~outside])) > 1.0


def test_three_kinds_follow_the_shared_rule() -> None:
    """分型跟 04 同一份判斷：貼在原牆上、有深度、每一層都有體積模型的才照體積算；只有布或沒有深度的當牆面。"""
    assert {name: slabs.slab_kind(material) for name, material in VALUE_CASES.items()} == {
        name: ("piston" if name.startswith(("穿孔", "開槽", "微穿孔", "黏合")) else
               "surface" if name in {"固定阻抗", "實測表", "剛背", "只有布", "沒寫板厚的薄板"} else "volume") for name in VALUE_CASES}


# ---- 對接：單位、鍵序、唯讀 ----

def test_admittance_keys_leave_the_air_factor_to_the_solver() -> None:
    """求解那一支自己乘 jωρ：這裡交 1/Z，乘上去就是派工單的 jωρ/Z；有布 jωρ/Zs、沒有布與接回去的側邊 jωρ/1e-3。"""
    result = _model(_mounted(CLOTH, _wool(0.10))).evaluate(())
    factor = 1j * OMEGA * RHO
    sheet = 1.0 / (1.0 / 462.0 + 1.0 / (1j * OMEGA * 0.120))  # 面流阻與質量並聯，手算
    _close(_row(factor * _column(result, f"wall:{ZONE}")), _row(factor / 40000.0), "牆")
    _close(_row(factor * _column(result, f"cut:{ZONE}:1")), _row(factor / sheet), "布")
    for key in (f"cut:{ZONE}:0", f"cut:{ZONE}:2", f"side:{ZONE}:1"):
        _close(_row(factor * _column(result, key)), _row(factor / 1e-3), key)
    assert (slabs.LINK_ZS, slabs.NO_CLOTH_ZS, slabs.EDGE_TOL_M) == (1e-3, 1e-3, 1e-9)


def test_output_follows_the_key_list_it_was_given() -> None:
    """輸出照交進來的鍵序（倒過來給就倒過來回）、種類照鍵名、複數雙精度、不可寫。"""
    forward, material = _layout(), _perforated(0.125)
    backward = slabs.SlabLayout(cuts_m=forward.cuts_m, coefficient_keys=forward.coefficient_keys[::-1])
    first, second = (_models({ZONE: (material, ("layer1.hole_diameter_m",))}, layout).evaluate((0.008,)) for layout in (forward, backward))
    assert second.coefficient_keys == first.coefficient_keys[::-1] and np.array_equal(second.coefficients, first.coefficients[:, ::-1])
    assert first.direct_derivatives is not None and second.direct_derivatives is not None
    assert np.array_equal(second.direct_derivatives, first.direct_derivatives[:, ::-1])
    kinds = {key.split(":")[0] + ("" if key.count(":") < 3 else ":" + key.rsplit(":", 1)[1]): kind
             for key, kind in zip(first.coefficient_keys, first.coefficient_kinds, strict=True)}
    assert kinds == {"wall": "admittance", "slab:normal": "stiffness", "slab:tangent": "stiffness", "slab:mass": "mass",
                     "side": "admittance", "cut": "admittance"}
    count = len(first.coefficient_keys)
    assert first.frequencies_hz == FREQUENCIES and first.parameter_keys == (f"{ZONE}.layer1.hole_diameter_m",)
    assert first.coefficients.shape == (len(FREQUENCIES), count) and first.direct_derivatives.shape == (len(FREQUENCIES), count, 1)
    for array in (first.coefficients, first.direct_derivatives):
        assert array.dtype == np.complex128 and not array.flags.writeable


def test_value_only_evaluation_carries_no_derivative() -> None:
    model = _model(_perforated(0.125), ("layer1.hole_diameter_m",))
    plain, full = model.evaluate((0.008,), derivative=False), model.evaluate((0.008,))
    assert np.array_equal(plain.coefficients, full.coefficients)
    assert plain.direct_derivatives is None and plain.interfaces == ()
    with pytest.raises(ValueError, match="只求值"):
        plain.dc_dtheta()


# ---- 側邊、緊鄰、蓋住的邊界條 ----

def test_side_link_breaks_only_where_a_board_fills_the_slice() -> None:
    """板材佔滿的片斷開（0）、跨到一半與後面的片接著；剛好在切面上照值算是佔滿，照左極限算還接著。棉、空氣、牆面一律接著。"""
    links = {side: [_column(_model(_perforated(0.10)).evaluate((), side=side), f"side:{ZONE}:{k}")[0] for k in range(4)]
             for side in ("value", "left")}
    assert links == {"value": [0.0, 0.0, CONNECTED, CONNECTED], "left": [0.0, CONNECTED, CONNECTED, CONNECTED]}
    halfway = _model(_perforated(0.125)).evaluate(())
    assert [_column(halfway, f"side:{ZONE}:{k}")[0] for k in range(4)] == [0.0, 0.0, CONNECTED, CONNECTED]
    almost = _mounted(_perforated_panel(), _wool(0.030), AirLayer(thickness_m=0.10 - 0.0425 - 5e-10))
    inside_tolerance = _model(almost).evaluate(())  # 浮點加總誤差以內算剛好在切面上
    assert _column(inside_tolerance, f"side:{ZONE}:1")[0] == 0.0 and _column(inside_tolerance, f"slab:{ZONE}:1:mass")[0] == 0.0
    for material in (_mounted(_wool(0.10)), _mounted(_air(0.10)), WALL, RIGID):
        assert all(np.all(_column(_model(material).evaluate(()), f"side:{ZONE}:{k}") == CONNECTED) for k in range(4))


def test_left_limit_changes_nothing_but_the_links() -> None:
    value, left = (_model(_perforated(0.10)).evaluate((), side=side) for side in ("value", "left"))
    differs = {key for index, key in enumerate(value.coefficient_keys) if np.any(value.coefficients[:, index] != left.coefficients[:, index])}
    assert differs == {f"side:{ZONE}:1"}


def test_adjacent_linings_connect_only_when_both_do() -> None:
    """兩塊緊鄰貼材的交界：任一邊是板材而且佔滿那一片就斷開，兩邊都沒佔滿才接著。"""
    zones = {"x0.a": CUTS, "x0.b": CUTS}
    layout = _layout(zones, extra=[f"between:x0.a|x0.b:{k}" for k in range(4)])

    def links(first: SurfaceMaterial, second: SurfaceMaterial, side: slabs.EvaluationSide = "value") -> list[complex]:
        result = _models({"x0.a": (first, ()), "x0.b": (second, ())}, layout).evaluate((), side=side)
        return [complex(_column(result, f"between:x0.a|x0.b:{k}")[0]) for k in range(4)]

    assert links(_perforated(0.10), _mounted(_wool(0.15))) == [0.0, 0.0, CONNECTED, CONNECTED]
    assert links(_mounted(_wool(0.15)), _micro(0.15)) == [0.0, 0.0, 0.0, CONNECTED]
    assert links(_perforated(0.10), _micro(0.05), "left") == [0.0, CONNECTED, CONNECTED, CONNECTED]
    assert links(_mounted(_wool(0.05)), WALL) == [CONNECTED] * 4


def test_linings_meeting_in_a_corner_connect_like_neighbours() -> None:
    """兩面牆的薄層在牆角側面相接：兩邊片號各寫各的、切面不必對齊；接不接跟緊鄰兩區同一條規則，各看自己那一片。"""
    zones = {"x0.a": CUTS, "y0": (0.04, 0.09, 0.16)}
    faces = ((0, 2), (1, 0), (2, 1), (3, 2))
    layout = _layout(zones, extra=[f"corner:x0.a:{i}|y0:{k}" for i, k in faces])

    def links(first: SurfaceMaterial, second: SurfaceMaterial, side: slabs.EvaluationSide = "value") -> list[complex]:
        result = _models({"x0.a": (first, ()), "y0": (second, ())}, layout).evaluate((), side=side)
        return [complex(_column(result, f"corner:x0.a:{i}|y0:{k}")[0]) for i, k in faces]

    assert links(_perforated(0.10), _mounted(_wool(0.16))) == [0.0, 0.0, CONNECTED, CONNECTED]  # 只有 x0.a 的第 0、1 片佔滿
    assert links(_mounted(_wool(0.15)), _micro(0.09)) == [CONNECTED, 0.0, 0.0, CONNECTED]  # 只有 y0 的第 0、1 片佔滿
    assert links(_mounted(_wool(0.15)), _micro(0.09), "left") == [CONNECTED, 0.0, CONNECTED, CONNECTED]
    assert links(_mounted(_wool(0.05)), WALL) == [CONNECTED] * 4
    result = _models({"x0.a": (_perforated(0.10), ()), "y0": (WALL, ())}, layout).evaluate(())
    assert {kind for key, kind in zip(result.coefficient_keys, result.coefficient_kinds, strict=True) if key.startswith("corner:")} == {"admittance"}


def _covered(material: SurfaceMaterial, variables: Sequence[str], floor: SurfaceMaterial = FLOOR,
             floor_variables: Sequence[str] = ()) -> slabs.SlabCoefficients:
    layout = _layout({ZONE: CUTS, "floor": ()}, extra=[f"cover:{ZONE}:{k}:floor" for k in range(4)])
    return _models({ZONE: (material, variables), "floor": (floor, floor_variables)}, layout)


def test_covered_strip_closes_with_the_occupied_share() -> None:
    """板材蓋住的地板條照佔比關掉：(1−佔比)/Z地板；棉蓋住的照 04 保留原牆阻抗；地板自己有貼材時用它背後的原牆。"""
    board = _covered(_perforated(0.1125), ()).evaluate(())
    assert [_column(board, f"cover:{ZONE}:{k}:floor")[0] * 15000.0 for k in range(4)] == pytest.approx([0.0, 0.0, 0.75, 1.0], abs=1e-12)
    wool = _covered(_mounted(_wool(0.1125)), ()).evaluate(())
    assert all(_column(wool, f"cover:{ZONE}:{k}:floor")[0] * 15000.0 == pytest.approx(1.0, abs=1e-12) for k in range(4))
    rigid = _covered(_perforated(0.1125), (), RIGID).evaluate(())
    _close(_column(rigid, f"cover:{ZONE}:3:floor"), 1.0 / _impedance(RIGID), "地板是剛背構造")
    layout = _layout({ZONE: CUTS, "floor": CUTS}, extra=[f"cover:{ZONE}:3:floor"])
    lined = _models({ZONE: (_perforated(0.1125), ()), "floor": (MountedOnWall(layers=(_wool(0.05),), wall=FLOOR), ())}, layout).evaluate(())
    _close(_column(lined, f"cover:{ZONE}:3:floor"), np.full(len(FREQUENCIES), 1.0 / 15000.0, dtype=np.complex128), "地板自己貼了棉")


def test_covered_strip_slopes_in_depth_and_in_the_covered_material() -> None:
    """蓋住的那一條對佔比（深度）與對地板自己的參數都有導數，兩邊都對差分。"""
    floor = Assembly(layers=(_wool(0.05), _air(0.05)), backing="rigid")
    names = (("layer3.thickness_m", _perforated(0.1125), 0), ("layer1.flow_resistivity_pa_s_m2", floor, 1))
    model = _covered(_perforated(0.1125), ("layer3.thickness_m",), floor, ("layer1.flow_resistivity_pa_s_m2",))
    result = model.evaluate(model.baseline)
    slopes = result.dc_dtheta()
    for name, material, column in names:
        def rows(value: float, name: str = name, material: SurfaceMaterial = material, column: int = column) -> Rows:
            changed = _replaced(material, name, value)
            top, bottom = (changed, floor) if column == 0 else (_perforated(0.1125), changed)
            free = _reference(top)
            return {f"{k}": free[f"open{k}"] / _impedance(bottom) for k in range(4)}

        value = _value(material, name)
        step = _step(name, value)
        _same_slope(result, slopes[:, :, column], _central(rows, value, step), step, name,
                    {f"{k}": f"cover:{ZONE}:{k}:floor" for k in range(4)})
        assert np.any(slopes[:, result.coefficient_keys.index(f"cover:{ZONE}:2:floor"), column])


# ---- 導數：對差分 ----

BOARD_PANEL = {"穿孔": ("hole_diameter_m", "hole_spacing_m", "backing_fabric_flow_resistance_pa_s_m", "thickness_m"),
               "開槽": ("slot_width_m", "slot_spacing_m", "backing_fabric_flow_resistance_pa_s_m", "thickness_m"),
               "微穿孔": ("hole_diameter_m", "hole_spacing_m", "surface_mass_kg_m2")}
SLOPE_CASES: dict[str, tuple[SurfaceMaterial, tuple[str, ...]]] = {
    "純棉": (_mounted(_wool(0.0833)), ("layer1.thickness_m", "layer1.flow_resistivity_pa_s_m2")),
    "棉後有空腔": (_mounted(_wool(0.045), _air(0.0725)), ("layer1.thickness_m", "layer1.flow_resistivity_pa_s_m2", "layer2.thickness_m")),
    "兩種棉夾空腔": (_mounted(_wool(0.05), _air(0.033), _wool(0.042, 12000.0)),
                 ("layer1.thickness_m", "layer2.thickness_m", "layer3.thickness_m", "layer3.flow_resistivity_pa_s_m2")),
    "舊三木": (_mounted(_miki(0.085)), ("layer1.thickness_m", "layer1.flow_resistivity_pa_s_m2")),
    "穿孔": (_perforated(0.125), (*(f"layer1.{name}" for name in BOARD_PANEL["穿孔"]), "layer2.thickness_m",
                                "layer2.flow_resistivity_pa_s_m2", "layer3.thickness_m")),
    "穿孔帶板重": (_mounted(_heavy_panel(), _wool(0.03), _air(0.0825)), ("layer1.thickness_m",)),
    "穿孔貼在實測牆": (MountedOnWall(layers=_perforated(0.125).layers, wall=TABLE), ("layer1.hole_diameter_m", "layer3.thickness_m")),
    "開槽": (_slotted(0.1125), (*(f"layer1.{name}" for name in BOARD_PANEL["開槽"]), "layer2.thickness_m",
                              "layer2.flow_resistivity_pa_s_m2", "layer3.thickness_m")),
    "開槽不放棉": (_slotted_air(0.1375), (*(f"layer1.{name}" for name in BOARD_PANEL["開槽"]), "layer2.thickness_m")),
    "微穿孔": (_micro(0.1125), (*(f"layer1.{name}" for name in BOARD_PANEL["微穿孔"]), "layer2.thickness_m")),
    "微穿孔加棉": (_micro_wool(0.1375), (*(f"layer1.{name}" for name in BOARD_PANEL["微穿孔"]), "layer2.thickness_m",
                                    "layer2.flow_resistivity_pa_s_m2", "layer3.thickness_m")),
    "剛背棉": (RIGID, ("layer1.thickness_m", "layer1.flow_resistivity_pa_s_m2", "layer2.thickness_m")),
    "布的面密度": (_mounted(CLOTH, _wool(0.10)), ("layer1.surface_mass_kg_m2",)),
    "布在中間、外面的棉可調": (_mounted(_wool(0.045), CLOTH, _air(0.05)), ("layer1.thickness_m", "layer2.surface_mass_kg_m2")),
}


@pytest.mark.parametrize("name", SLOPE_CASES)
def test_slopes_match_differences(name: str) -> None:
    """白名單上的每一格都對差分；一次開整組變數，順便驗欄位沒有放錯。"""
    material, variables = SLOPE_CASES[name]
    model = _model(material, variables)
    assert model.parameter_keys == tuple(f"{ZONE}.{item}" for item in variables)
    assert model.baseline == tuple(_value(material, item) for item in variables)
    result = model.evaluate(model.baseline)
    assert result.held_parameters == ()
    left, right = result.dc_dtheta("left"), result.dc_dtheta("right")
    assert np.array_equal(left, right)  # 沒有任何一個面在切面上
    for column, variable in enumerate(variables):
        value = _value(material, variable)
        step = _step(variable, value)
        _same_slope(result, right[:, :, column], _central(_changing(material, variable), value, step), step, f"{name} {variable}", ZONE_KEYS)
        assert np.any(right[:, :, column]), f"{name} {variable} 的導數全是零"


@pytest.mark.parametrize("name", ["棉後有空腔", "穿孔", "穿孔帶板重", "開槽", "微穿孔加棉", "剛背棉", "布的面密度"])
def test_moved_parameters_equal_a_material_written_that_way(name: str) -> None:
    """參數離開基準值以後，值與導數都等於「一開始就把材料寫成那樣」：每一格往上 3%（板重跟著板厚走），一格一格換。"""
    material, variables = SLOPE_CASES[name]
    model = _model(material, variables)
    for place, variable in enumerate(variables):
        value = 1.03 * _value(material, variable)
        moved = model.evaluate((*model.baseline[:place], value, *model.baseline[place + 1:]))
        written = _model(_replaced(material, variable, value), variables)
        fresh, expected = written.evaluate(written.baseline), _reference(_replaced(material, variable, value))
        for short, key in ZONE_KEYS.items():
            _close(_column(moved, key), expected[short], f"{variable} {key}")
        slopes = fresh.dc_dtheta()
        assert np.max(np.abs(moved.dc_dtheta() - slopes)) <= 1e-9 * np.max(np.abs(slopes))
        assert np.any(moved.coefficients != model.evaluate(model.baseline).coefficients)


def test_wool_sliding_inside_one_slice_changes_nothing() -> None:
    """整條棉在同一片裡被空腔往外推：每一片的棉長都沒變，兩個面的貢獻剛好抵銷，導數是零、差分也是。"""
    material, variable = _mounted(_wool(0.030), _air(0.109)), "layer2.thickness_m"
    model = _model(material, (variable,))
    result = model.evaluate(model.baseline)
    assert len(result.interfaces) == 2 and np.all(np.abs(result.dc_dtheta()) <= 1e-12 * np.max(np.abs(result.coefficients)))
    _same_slope(result, result.dc_dtheta()[:, :, 0], _central(_changing(material, variable), 0.109, LENGTH_STEP_M), LENGTH_STEP_M, variable, ZONE_KEYS)


def test_thin_strip_of_wool_needs_a_finer_difference() -> None:
    """一片 50 mm 裡只露 12 mm 棉：兩點差分在 0.02 mm 自己差到 1e-6 以上，步長減半誤差剩四分之一；同一步長的四階差分對得上。"""
    material, variable = _mounted(_wool(0.012), _air(0.108)), "layer1.thickness_m"
    model, rows = _model(material, (variable,)), _changing(material, variable)
    result = model.evaluate(model.baseline)
    slope, at = result.dc_dtheta()[:, :, 0], result.coefficient_keys.index(f"slab:{ZONE}:2:normal")
    _same_slope(result, slope, _fourth_order(rows, 0.012, LENGTH_STEP_M), LENGTH_STEP_M, variable, ZONE_KEYS)
    whole, half = (float(np.max(np.abs(_central(rows, 0.012, step)["2:normal"] - slope[:, at]))) for step in (LENGTH_STEP_M, LENGTH_STEP_M / 2.0))
    assert whole > RELATIVE * float(np.max(np.abs(slope[:, at]))) and math.isclose(whole / half, 4.0, rel_tol=1e-2)


@pytest.mark.parametrize("material", [_mounted(_wool(0.10)), _mounted(_wool(0.05), _air(0.05)), _mounted(_wool(0.05), _air(0.10)),
                                      _mounted(_wool(0.15))])
def test_wool_has_both_one_sided_slopes_on_a_cut(material: MountedOnWall) -> None:
    """棉的面剛好在切面上：往厚、往薄各對單邊差分，兩邊真的不同；規格品的厚度全落在這裡。"""
    variables = tuple(f"layer{index}.thickness_m" for index in range(1, len(material.layers) + 1))
    model = _model(material, variables)
    result = model.evaluate(model.baseline)
    assert result.held_parameters == () and all(window.status == "continuous" for window in result.depth_windows)
    sides: dict[slabs.SlopeSide, float] = {"left": -LENGTH_STEP_M, "right": LENGTH_STEP_M}
    for column, variable in enumerate(variables):
        value = _value(material, variable)
        for side, step in sides.items():
            _same_slope(result, result.dc_dtheta(side)[:, :, column], _one_sided(_changing(material, variable), value, step), step,
                        f"{variable} {side}", ZONE_KEYS, ruler=ONE_SIDED)
        assert np.max(np.abs(result.dc_dtheta("left")[:, :, column] - result.dc_dtheta("right")[:, :, column])) > 1.0


def test_cavity_can_start_from_zero() -> None:
    """空腔的下限是 0：剛好 0 時值等於沒有那一層，往外拉的斜率照樣對得上差分。"""
    material = _mounted(_wool(0.075), _air(0.05))
    model = _model(material, ("layer1.thickness_m", "layer2.thickness_m"))
    result = model.evaluate((0.075, 0.0))
    without = _reference(_mounted(_wool(0.075)))
    for short, key in ZONE_KEYS.items():
        _close(_column(result, key), without[short], key)
    pulled = _changing(material, "layer2.thickness_m")
    difference = _one_sided(lambda moved: pulled(moved) if moved else without, 0.0, LENGTH_STEP_M)
    _same_slope(result, result.dc_dtheta("right")[:, :, 1], difference, LENGTH_STEP_M, "空腔從零拉開", ZONE_KEYS, ruler=ONE_SIDED)


def test_only_valid_materials_reach_the_shared_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """空腔收到 0 時，交給 04 正式入口的材料是「沒有那一層」、不是一層厚度 0 的空腔（驗證器不收那種）；整塊都是空腔就剩原牆。"""
    seen: list[SurfaceMaterial] = []

    def watched(material: SurfaceMaterial, frequencies_hz: jax.Array, *, air: PhysicsConstants,
                ranges: PorousModelRanges) -> tuple[jax.Array, tuple[ConstructionNote, ...]]:
        seen.append(type(material).model_validate(material.model_dump()))
        return surface_impedance(material, frequencies_hz, air=air, ranges=ranges)

    monkeypatch.setattr(slabs, "surface_impedance", watched)
    for material, variable in ((_perforated(0.0625), "layer3.thickness_m"), (RIGID, "layer2.thickness_m"), (_mounted(_air(0.02)), "layer1.thickness_m")):
        _model(material, (variable,)).evaluate((0.0,))
    assert _mounted(_perforated_panel(), _wool(0.030)) in seen and Assembly(layers=(_wool(0.05),), backing="rigid") in seen and WALL in seen


def test_slopes_are_not_conjugated() -> None:
    """複數一路帶到底：∂(1/Z′) 的虛部對得上差分、而且大到取錯共軛一定看得出來。"""
    material, variable = _perforated(0.125), "layer3.thickness_m"
    model = _model(material, (variable,))
    slope = model.evaluate(model.baseline).dc_dtheta()[:, 0, 0]
    value = _value(material, variable)
    difference = _central(_changing(material, variable), value, LENGTH_STEP_M)["wall"]
    size = float(np.max(np.abs(difference)))
    assert np.max(np.abs(slope - difference)) <= RELATIVE * size and np.max(np.abs(slope.conj() - difference)) > 0.5 * size


# ---- 左右貢獻：交給折點那一支 ----

def _weights(count: int) -> Row:
    rng = np.random.default_rng(2208)
    return rng.normal(size=(len(FREQUENCIES), count)) + 1j * rng.normal(size=(len(FREQUENCIES), count))


def test_contributions_split_into_direct_and_interfaces() -> None:
    """目標對係數的偏導縮成「直接項＋每個界面的分段斜率」：兩側合起來等於整份導數縮約，沒有重複算。"""
    material = _mounted(_wool(0.05), _air(0.05))
    variables = ("layer1.thickness_m", "layer1.flow_resistivity_pa_s_m2", "layer2.thickness_m")
    model = _model(material, variables)
    result = model.evaluate(model.baseline)
    weights = _weights(len(result.coefficient_keys))
    split = result.contributions(weights)
    assert [item.name for item in split.interfaces] == [f"{ZONE}:face1", f"{ZONE}:face2"]
    assert [item.mapping for item in split.interfaces] == [((2, 1.0),), ((0, 1.0), (2, 1.0))]
    assert all(item.cuts_m == CUTS[:-1] and len(item.slopes) == len(item.cuts_m) + 1 for item in split.interfaces)
    assert split.direct[0] == 0.0 and split.direct[2] == 0.0 and split.direct[1] != 0.0
    sides: dict[slabs.SlopeSide, int] = {"left": 0, "right": 1}
    for side, shift in sides.items():
        total = split.direct.copy()
        for item, segment in zip(split.interfaces, (0, 1), strict=True):
            for index, scale in item.mapping:
                total[index] += scale * item.slopes[segment + shift]
        whole = np.einsum("fk,fkp->p", weights, result.dc_dtheta(side)).real
        assert total == pytest.approx(whole, rel=1e-12)


def test_trading_wool_for_cavity_leaves_the_front_face_still() -> None:
    """棉厚加多少、空腔就減多少：外面那個面沒動，只剩中間那個面的貢獻，對得上沿著這個方向的差分。"""
    material = _mounted(_wool(0.0375), _air(0.0625))  # 總深剛好在切面上，中間那個面不在
    model = _model(material, ("layer1.thickness_m", "layer2.thickness_m"))
    weights = _weights(len(model.evaluate(model.baseline).coefficient_keys))

    def objective(shift: float) -> float:
        changed = _mounted(_wool(0.0375 + shift), AirLayer(thickness_m=0.0625 - shift))
        return float(np.sum(weights * _model(changed).evaluate(()).coefficients).real)

    split = model.evaluate(model.baseline).contributions(weights)
    moved = [sum(scale * (1.0, -1.0)[index] for index, scale in item.mapping) for item in split.interfaces]
    assert moved == [-1.0, 0.0] and not np.any(split.direct)
    difference = (objective(LENGTH_STEP_M) - objective(-LENGTH_STEP_M)) / (2.0 * LENGTH_STEP_M)
    assert moved[0] * split.interfaces[0].slopes[1] == pytest.approx(difference, rel=RELATIVE)


def test_weights_of_the_wrong_shape_are_refused() -> None:
    result = _model(_mounted(_wool(0.075)), ("layer1.thickness_m",)).evaluate((0.075,))
    with pytest.raises(ValueError, match="形狀"):
        result.contributions(_weights(3))


# ---- 深度窗：板材跨切面是跳階 ----

def _window(material: MountedOnWall, variable: str) -> tuple[slabs.SweepCoefficients, slabs.DepthWindow]:
    model = _model(material, (variable,))
    result = model.evaluate(model.baseline)
    [window] = result.depth_windows
    return result, window


@pytest.mark.parametrize(("material", "variable"), [(_perforated(0.125), "layer1.thickness_m"), (_perforated(0.125), "layer2.thickness_m"),
                                                    (_slotted_air(0.125), "layer2.thickness_m"), (_micro(0.125), "layer2.thickness_m")])
def test_board_depth_moves_only_inside_its_own_slice(material: MountedOnWall, variable: str) -> None:
    """會改總深的板材參數：連續區間只在所屬那一片裡、離兩邊切面各 2 mm。"""
    result, window = _window(material, variable)
    assert (window.status, window.zone, result.held_parameters) == ("continuous", ZONE, ())
    assert _near(window.depth_m, 0.125) and _near(window.low_m, 0.102) and _near(window.high_m, 0.148)
    value = _value(material, variable)
    [(key, low, high)] = window.parameter_limits
    assert key == f"{ZONE}.{variable}" and _near(low, max(value - 0.023, 0.0)) and _near(high, value + 0.023)


@pytest.mark.parametrize("depth", [0.10, 0.10 - 5e-10, 0.1015, 0.0985, 0.20])
def test_board_on_a_cut_is_a_step_not_a_slope(depth: float) -> None:
    """板材的總深在切面上（或離切面不到 2 mm）：標成跳階、上下限都是目前值、不給任何深度斜率；不改深度的參數照給。"""
    material = _mounted(_perforated_panel(), _wool(0.030), AirLayer(thickness_m=depth - 0.0425))
    model = _model(material, ("layer1.hole_diameter_m", "layer3.thickness_m"))
    result = model.evaluate(model.baseline)
    [window] = result.depth_windows
    assert window.status == "step" and window.low_m == window.high_m == window.depth_m
    assert window.parameter_limits == ((f"{ZONE}.layer3.thickness_m", model.baseline[1], model.baseline[1]),)
    assert result.held_parameters == (f"{ZONE}.layer3.thickness_m",) and result.interfaces == ()
    for side in ("left", "right"):
        slopes = result.dc_dtheta(side)
        assert not np.any(slopes[:, :, 1]) and np.any(slopes[:, :, 0])


@pytest.mark.parametrize(("depth", "status"), [(0.05, "continuous"), (0.10, "continuous"), (0.1234, "continuous"), (0.20, "continuous"),
                                               (0.03, "outside")])
def test_wool_moves_through_the_whole_verified_range(depth: float, status: str) -> None:
    """純棉沒有跳階：50～200 mm 整段連續；比 50 mm 薄的沒驗過，斜率照給、標成範圍外、上下限收成目前值。"""
    result, window = _window(_mounted(_wool(depth)), "layer1.thickness_m")
    limits = (0.05, 0.20) if status == "continuous" else (depth, depth)
    assert window.status == status and _near(window.low_m, limits[0]) and _near(window.high_m, limits[1])
    assert result.held_parameters == () and np.any(result.dc_dtheta()[:, :, 0])


def test_depths_nobody_verified_are_marked_not_opened() -> None:
    """板材整塊落在第一片（不到 50 mm）、棉深過 200 mm：沒有跳階、斜率照給，但標成範圍外、上下限收成目前值。"""
    deeper = _layout({ZONE: (*CUTS, 0.25)})
    for material, layout in ((_slotted_air(0.030), _layout()), (_mounted(_wool(0.22)), deeper)):
        variable = f"layer{len(material.layers)}.thickness_m"
        model = _models({ZONE: (material, (variable,))}, layout)
        result = model.evaluate(model.baseline)
        [window] = result.depth_windows
        assert window.status == "outside" and window.low_m == window.high_m == window.depth_m
        assert result.held_parameters == () and np.any(result.dc_dtheta())


# ---- 白名單與拒收 ----

@pytest.mark.parametrize("material", [_micro(0.125), _vpr(0.125), _mounted(_heavy_panel(), _air(0.10))])
def test_thickness_and_mass_of_one_panel_cannot_both_move(material: MountedOnWall) -> None:
    """板厚動時板重跟著走：同一層兩格一起開就停，不讓後寫的蓋掉先寫的。"""
    with pytest.raises(ValueError, match="不能同時"):
        _model(material, ("layer1.thickness_m", "layer1.surface_mass_kg_m2"))


REFUSED_VARIABLES: dict[str, tuple[SurfaceMaterial, str, str]] = {
    "微穿孔板厚": (_micro(0.125), "layer1.thickness_m", "不在連續白名單"),
    "黏合板重": (_vpr(0.125), "layer1.surface_mass_kg_m2", "黏合"), "黏合棉厚": (_vpr(0.125), "layer2.thickness_m", "黏合"),
    "黏合棉流阻": (_vpr(0.125), "layer2.flow_resistivity_pa_s_m2", "黏合"),
    "布的流阻": (_mounted(CLOTH, _wool(0.10)), "layer1.flow_resistance_pa_s_m", "不在連續白名單"),
    "直接貼牆的布": (_mounted(_wool(0.10), CLOTH), "layer2.surface_mass_kg_m2", "直接貼在原牆"),
    "布後面的棉厚": (_mounted(CLOTH, _wool(0.10)), "layer2.thickness_m", "離開切面"),
    "只有布": (_mounted(CLOTH), "layer1.surface_mass_kg_m2", "布"),
    "板後面的布": (_mounted(_perforated_panel(), CLOTH, _air(0.10)), "layer1.hole_diameter_m", "布"),
    "薄板": (_mounted(BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=100.0), _air(0.125)), "layer2.thickness_m", "薄板"),
    "固定阻抗": (WALL, "layer1.thickness_m", "固定"), "實測表": (TABLE, "layer1.thickness_m", "固定"),
    "空氣背": (Assembly(layers=(_wool(0.05),), backing="air"), "layer1.thickness_m", "剛背"),
    "沒有那一層": (_mounted(_wool(0.10)), "layer2.thickness_m", "沒有"), "名字不對": (_mounted(_wool(0.10)), "thickness", "沒有"),
    "層號前面多一個零": (_mounted(_wool(0.10)), "layer01.thickness_m", "沒有"),
    "沒驗過導數的多孔模型": (_mounted(PorousLayer(thickness_m=0.1, flow_resistivity_pa_s_m2=6900.0, material_class="fibrous", model="wilson_2015",
                                        porosity=0.98, tortuosity=1.0)), "layer1.thickness_m", "沒有驗過導數"),
    "沒寫孔距": (_mounted(PerforatedLayer(thickness_m=0.0125, hole_diameter_m=0.008, open_area=0.15), _air(0.1)),
             "layer1.hole_spacing_m", "沒有填"),
}


@pytest.mark.parametrize("name", REFUSED_VARIABLES)
def test_variables_off_the_list_are_refused(name: str) -> None:
    """不在白名單上的一律在建的時候就停，訊息點名哪一區、哪個材料、哪個參數。"""
    material, variable, reason = REFUSED_VARIABLES[name]
    with pytest.raises(ValueError, match=reason) as caught:
        _model(material, (variable,))
    assert all(part in str(caught.value) for part in (ZONE, f"受測{ZONE}", variable))


def test_repeated_variable_is_refused() -> None:
    with pytest.raises(ValueError, match="重複"):
        _model(_mounted(_wool(0.10)), ("layer1.thickness_m", "layer1.thickness_m"))


def test_fixed_materials_give_values_and_no_columns() -> None:
    """固定成品可以求值：參數軸是空的，導數那一軸長度 0。"""
    result = _model(_vpr(0.1375)).evaluate(())
    assert result.parameter_keys == () and result.dc_dtheta().shape == (*result.coefficients.shape, 0)


@pytest.mark.parametrize("material", [_mounted(CLOTH, _wool(0.075)), _mounted(_wool(0.05), CLOTH, _air(0.03)),
                                      _mounted(CLOTH, _wool(0.05 - 5e-6))])
def test_cloth_off_a_cut_is_refused(material: MountedOnWall) -> None:
    """布只能待在切面上：差一點也停，不悄悄拿掉、也不悄悄挪過去。"""
    with pytest.raises(ValueError, match="布.*切面") as caught:
        _model(material).evaluate(())
    assert ZONE in str(caught.value)


def test_cloth_needs_the_cut_unknowns() -> None:
    """網格沒有預留切面那一格就不能放布，要停、不能當作沒有布。"""
    with pytest.raises(ValueError, match="布"):
        _model(_mounted(CLOTH, _wool(0.10)), cloth=False).evaluate(())
    assert _model(_mounted(_wool(0.10), CLOTH), cloth=False).evaluate(()).coefficients.shape[1] == 17  # 直接貼牆的不需要


@pytest.mark.parametrize("theta", [(0.0,), (-0.01,), (math.nan,), (math.inf,), (0.1, 0.1), ()])
def test_illegal_parameter_values_are_refused(theta: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        _model(_mounted(_wool(0.10)), ("layer1.thickness_m",)).evaluate(theta)


def test_illegal_values_name_the_zone_and_the_parameter() -> None:
    model = _model(_mounted(_wool(0.10), _air(0.02)), ("layer1.thickness_m", "layer2.thickness_m"))
    for theta, name in (((0.0, 0.02), "layer1.thickness_m"), ((0.1, -1e-6), "layer2.thickness_m")):
        with pytest.raises(ValueError, match=name) as caught:
            model.evaluate(theta)
        assert ZONE in str(caught.value) and f"受測{ZONE}" in str(caught.value)


@pytest.mark.parametrize("material", [_mounted(_wool(0.2001)), _perforated(0.2001)])
def test_lining_deeper_than_its_slices_is_refused(material: MountedOnWall) -> None:
    with pytest.raises(ValueError, match="最後一刀"):
        _model(material).evaluate(())


def test_thick_lining_without_slices_is_refused() -> None:
    with pytest.raises(ValueError, match="沒有薄層"):
        _models({ZONE: (_mounted(_wool(0.05)), ())}, _layout({ZONE: ()})).evaluate(())


def test_negative_dissipation_is_refused_with_its_frequency() -> None:
    """三木在高流阻的最低頻會算出憑空生能量的棉：停，點名區、材料與頻率。"""
    with pytest.raises(ValueError, match="負耗散") as caught:
        _model(_mounted(_miki(0.10, 90000.0))).evaluate(())
    assert ZONE in str(caught.value) and f"受測{ZONE}" in str(caught.value) and "Hz" in str(caught.value)


def _faked(monkeypatch: pytest.MonkeyPatch, change: Callable[[Row], Row]) -> None:
    """把受測檔拿到的表面阻抗換成 ``change`` 改過的那一列；只動受測檔裡那個名字。"""
    def faked(material: SurfaceMaterial, frequencies_hz: jax.Array, *, air: PhysicsConstants,
              ranges: PorousModelRanges) -> tuple[jax.Array, tuple[()]]:
        return jnp.asarray(change(np.array(surface_impedance(material, frequencies_hz, air=air, ranges=ranges)[0]))), ()

    monkeypatch.setattr(slabs, "surface_impedance", faked)


def _with(index: int, value: complex) -> Callable[[Row], Row]:
    def change(row: Row) -> Row:
        row[index] = value
        return row
    return change


@pytest.mark.parametrize(("value", "reason"), [(-1.0 + 5.0j, "實部"), (complex(math.nan, 0.0), "有限"), (complex(math.inf, 0.0), "有限"),
                                               (1j * OMEGA[7] * RHO * 0.125, "共振")])
def test_bad_effective_impedance_names_zone_material_and_frequency(monkeypatch: pytest.MonkeyPatch, value: complex, reason: str) -> None:
    """扣掉空氣質量之後的 Z′ 自己再把一次關：實部負、非有限、剛好是零（共振奇異點）都停並點名頻率；只求值也一樣。"""
    model = _model(_perforated(0.125), ("layer1.hole_diameter_m",))
    _faked(monkeypatch, _with(7, value))
    for derivative in (True, False):
        with pytest.raises(ValueError, match=reason) as caught:
            model.evaluate(model.baseline, derivative=derivative)
        assert all(part in str(caught.value) for part in (ZONE, f"受測{ZONE}", f"{FREQUENCIES[7]:g} Hz"))


def test_bad_wool_slope_names_zone_material_and_frequency(monkeypatch: pytest.MonkeyPatch) -> None:
    """值是好的、只有導數壞掉（棉的流阻導數出現非有限值）：一樣停，點名區、材料、係數、參數與頻率。"""
    model = _model(_mounted(_wool(0.10)), ("layer1.flow_resistivity_pa_s_m2",))

    def spoiled(kc: jax.Array, zc: jax.Array, frequencies_hz: jax.Array, *, air: PhysicsConstants) -> VolumeCoefficients:
        row = fluid_coefficients(kc, zc, frequencies_hz, air=air)
        return row._replace(mass=row.mass.at[7].multiply(jnp.nan))

    monkeypatch.setattr(slabs, "fluid_coefficients", spoiled)
    with pytest.raises(ValueError, match="有限") as caught:
        model.evaluate(model.baseline)
    assert all(part in str(caught.value) for part in (f"slab:{ZONE}:0:mass", f"受測{ZONE}", f"{ZONE}.layer1.flow_resistivity_pa_s_m2", f"{FREQUENCIES[7]:g} Hz"))


def test_overflowing_slope_near_a_resonance_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Z′ 小到 1/Z′ 還有限、1/Z′² 已經溢位：值可以、導數要停。"""
    model = _model(_perforated(0.125), ("layer1.hole_diameter_m",))
    _faked(monkeypatch, _with(7, 1j * OMEGA[7] * RHO * 0.125 + 1e-200))
    model.evaluate(model.baseline, derivative=False)
    with pytest.raises(ValueError, match="共振") as caught:
        model.evaluate(model.baseline)
    assert f"{FREQUENCIES[7]:g} Hz" in str(caught.value)


def test_endpoints_of_the_box_are_checked_before_the_search() -> None:
    """開跑前把範圍兩端都算過：合法的整盒放行；流阻範圍寫過頭的那一端當場停並點名參數那一區。"""
    model = _model(_perforated(0.125), ("layer1.hole_diameter_m", "layer2.flow_resistivity_pa_s_m2"))
    model.check_endpoints((0.004, 5000.0), (0.012, 20000.0))
    with pytest.raises(ValueError, match="流阻") as caught:
        model.check_endpoints((0.004, 5000.0), (0.012, 1e7))
    assert ZONE in str(caught.value)
    with pytest.raises(ValueError, match="孔徑"):
        model.check_endpoints((0.004, 5000.0), (0.020, 20000.0))  # 孔徑大過孔距
    with pytest.raises(ValueError, match="下限"):
        model.check_endpoints((0.012, 5000.0), (0.004, 20000.0))


# ---- 版面與輸入 ----

@pytest.mark.parametrize(("keys", "reason"), [
    ((f"wall:{ZONE}",), "缺"), ((f"slab:{ZONE}:0:normal", f"slab:{ZONE}:0:tangent", f"slab:{ZONE}:0:mass"), "缺"),
    ((*_layout({ZONE: (0.05,)}).coefficient_keys, "wall:y9"), "y9"), ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"slab:{ZONE}:1:mass"), "第"),
    ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"wall:{ZONE}"), "重複"), ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"roof:{ZONE}"), "不認得"),
    ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"slab:{ZONE}:0:shear"), "不認得"),
    ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"cover:{ZONE}:0:floor"), "floor"),
    ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"side:{ZONE}:00"), "不認得"), ((*_layout({ZONE: (0.05,)}).coefficient_keys, f"cover:{ZONE}:0:{ZONE}"), "不同的區")])
def test_bad_key_lists_are_refused(keys: tuple[str, ...], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        slabs.SlabLayout(cuts_m={ZONE: (0.05,)}, coefficient_keys=keys)


@pytest.mark.parametrize("cuts", [(0.10, 0.05), (0.0, 0.05), (0.05, 0.05), (math.nan,)])
def test_bad_cuts_are_refused(cuts: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="切面"):
        _layout({ZONE: cuts})


def test_adjacent_zones_must_share_their_slices() -> None:
    with pytest.raises(ValueError, match="對齊"):
        _layout({"x0.a": (0.05, 0.10), "x0.b": (0.05, 0.12)}, extra=["between:x0.a|x0.b:1"])


def test_layout_keeps_its_own_copy_of_the_cuts() -> None:
    cuts: dict[str, tuple[float, ...]] = {ZONE: CUTS}
    layout = slabs.SlabLayout(cuts_m=cuts, coefficient_keys=_layout().coefficient_keys)
    cuts[ZONE] = (0.01,)
    assert dict(layout.cuts_m) == {ZONE: CUTS} and not hasattr(layout.cuts_m, "__setitem__")


def test_the_same_face_cannot_be_listed_twice() -> None:
    with pytest.raises(ValueError, match="重複"):
        _layout({"x0.a": CUTS, "x0.b": CUTS}, extra=["between:x0.a|x0.b:1", "between:x0.b|x0.a:1"])


@pytest.mark.parametrize(("keys", "reason"), [
    (("corner:x0.a:1|y0:4",), "第"), (("corner:x0.a:4|y0:1",), "第"), (("corner:x0.a:0|y9:0",), "y9"), (("corner:x0.a:0|x0.a:1",), "不同的區"),
    (("corner:x0.a:0",), "不認得"), (("corner:x0.a:0|y0",), "不認得"), (("corner:x0.a:0|y0:01",), "不認得"), (("corner:x0.a|y0:1",), "不認得"),
    (("corner:x0.a:0|y0:1:2",), "不認得"), (("corner:x0.a:0|y0:1", "corner:y0:1|x0.a:0"), "重複")])
def test_bad_corner_keys_are_refused(keys: tuple[str, ...], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _layout({"x0.a": CUTS, "y0": CUTS}, extra=keys)


def test_designs_must_match_the_layout() -> None:
    for designs in ({}, {ZONE: (WALL, ()), "y9": (WALL, ())}):
        with pytest.raises(ValueError, match="區"):
            _models(designs, _layout())


def test_single_precision_is_refused() -> None:
    with jax.enable_x64(False), pytest.raises(ValueError, match="雙精度"):
        _model(_perforated(0.125)).evaluate(())


# ---- 層次 ----

ALLOWED = ("aosr.config", "aosr.materials", "numpy", "jax")
UPPER = ("geometry", "physics", "scoring", "gradient", "reporting", "gui")


def _outside_imports(source: str) -> list[str]:
    """不在「標準函式庫、numpy、jax、aosr.config、aosr.materials」裡的匯入；寫在函式裡的也算。"""
    import sys
    found = []
    for node in ast.walk(ast.parse(source)):
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
            [f"{'.' * node.level}{node.module or ''}"] if isinstance(node, ast.ImportFrom) else [])
        if isinstance(node, ast.ImportFrom) and node.module == "aosr":
            names = [f"aosr.{alias.name}" for alias in node.names]
        found += [name for name in names if name.partition(".")[0] not in sys.stdlib_module_names
                  and not any(name == root or name.startswith(root + ".") for root in ALLOWED)]
    return found


def test_module_stays_below_geometry_and_physics() -> None:
    """只准拿設定與材料；量具自己先認得出六個上層資料夾的每一種寫法。"""
    for upper in UPPER:
        for line in (f"import aosr.{upper}.x", f"from aosr.{upper}.x import y", f"from aosr import {upper}", f"def f():\n    from aosr.{upper} import y"):
            assert _outside_imports(line), line
    assert _outside_imports("from . import x") and not _outside_imports("import math\nfrom aosr.materials.construction import x")
    assert slabs.__file__ is not None
    assert _outside_imports(Path(slabs.__file__).read_text(encoding="utf-8")) == []
