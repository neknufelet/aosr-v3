"""原牆與換上去的材料是實測表時，搜尋與正式評分讀到的是同一份（#2216）：四路阻抗、吸音、單精度的表端、拒收，到開跑、接續、終點。

四路阻抗的獨立答案是材料正式入口；房間是夾具那間自編 8×6×4 公尺房（``_direct_engine_cases.table_house``）與公開小房。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter

from aosr.config.material_gradient import Mount
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.geometry.shoebox import Wall
from aosr.gradient import direct_start, folder_files, worker
from aosr.gradient.direct_finish import run_direct_endpoint
from aosr.gradient.direct_objective import DirectInputError
from aosr.gradient.export_materials import checked_design_identity, material_digest
from aosr.gradient.formal_04 import FormalRunFailed
from aosr.gradient.impedance_angles import (
    ImpedanceParts, design_materials, four_route_impedances, impedance_at_angles_or_empty, kept_impedance_rows,
)
from aosr.gradient.result_documents import read_direct_project
from aosr.gradient.six_category_gpu import validate_score_angles
from aosr.gradient.surface_design import SurfaceDesign, designs_from_presets
from aosr.materials.construction import random_incidence_absorption, surface_impedance, surface_impedance_at_angles
from aosr.materials.construction_diff import ConstructionTemplate, build_template
from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.physics.layer_impedance import normal_impedance
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.scoring import six_category_jax
from aosr.scoring.six_category_jax import SixCategoryConstants, constant_absorption_mask, constant_material_flags
from tests.engine import _direct_engine_cases as case
from tests.engine._direct_case import scheme_document
from tests.engine._formal_case import context, one_version
from tests.engine._material_gradient_cases import _presets, _settings
from tests.engine._old_job_case import Record
from tests.engine._precision_contracts import contract_value

IMPEDANCE_REL, IMPEDANCE_ABS = 5e-12, 2e-10
WOOL: Final = "glass_wool_48k"
LANES: Final = ("fem", "normal", "oblique", "paris")


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.coarse_scoring():
        yield


@pytest.fixture(scope="module")
def house() -> case.TableHouse:
    return case.table_house()


def _materials(house: case.TableHouse, designs: tuple[SurfaceDesign, ...], theta: NDArray[np.float64]) -> tuple[SurfaceMaterial, ...]:
    """匯出方案裡每一片的材料，照面片次序。"""
    cells = case.scheme_cells(case.written_back(house.scheme, designs, theta))
    return tuple(cells[name].material for name in house.names)


def _inside(material: SurfaceMaterial, axis: NDArray[np.float64]) -> NDArray[np.bool_]:
    assert isinstance(material, MeasuredImpedance)
    return np.asarray((axis >= material.points[0].frequency_hz) & (axis <= material.points[-1].frequency_hz))


# ---- 四路材料阻抗對正式入口 ----

def _thin(c: SixCategoryConstants, knots: Sequence[float]) -> SixCategoryConstants:
    """只考材料怎麼算的那幾題：每條軸 8 格（表外、兩個接縫、表內都有），有反射打到的片各三個角、沒有的照舊零個。"""
    def picked(axis: NDArray[np.float64]) -> NDArray[np.float64]:
        edges = [int(np.argmin(np.abs(axis - knot))) for knot in (knots[0], knots[-1])]
        wanted = {0, len(axis) - 1, *edges, max(edges[0] - 1, 1), min(edges[1] + 1, len(axis) - 2)}
        spare = [index for index in range(edges[0] + 1, len(axis) - 1) if index not in wanted]
        return axis[sorted(wanted | set(spare[:8 - len(wanted)]))]
    counts = np.where(np.diff(c.angle_offsets) > 0, 3, 0)
    return c._replace(fem_frequencies_hz=picked(c.fem_frequencies_hz), frequencies_hz=picked(c.frequencies_hz), union_frequencies_hz=picked(c.union_frequencies_hz),
                      angle_offsets=np.concatenate([[0], np.cumsum(counts)]), angles_deg=np.tile([5.0, 40.0, 75.0], int(np.count_nonzero(counts))),
                      paris_angles_deg=np.asarray([0.0, 45.0, 78.0]))


def _product(materials: Sequence[SurfaceMaterial], c: SixCategoryConstants) -> case.Routes:
    """材料正式入口（表內內插、表外底構造）求四路，當獨立答案。"""
    def at(material: SurfaceMaterial, axis: NDArray[np.float64], angles: NDArray[np.float64] | None = None) -> NDArray[np.complex128]:
        if angles is None:
            return np.asarray(surface_impedance(material, jnp.asarray(axis), air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)[0])
        if not len(angles):
            return np.empty((len(axis), 0), dtype=np.complex128)
        return np.asarray(surface_impedance_at_angles(material, jnp.asarray(axis), jnp.asarray(angles), air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)[0])
    spans = [c.angles_deg[int(a):int(b)] for a, b in zip(c.angle_offsets[:-1], c.angle_offsets[1:], strict=True)]
    return (np.stack([at(m, c.fem_frequencies_hz) for m in materials]), np.stack([at(m, c.frequencies_hz) for m in materials]),
            np.concatenate([at(m, c.frequencies_hz, span) for m, span in zip(materials, spans, strict=True)], axis=1),
            np.stack([at(m, c.union_frequencies_hz, c.paris_angles_deg) for m in materials]))


class Thin(NamedTuple):
    """抽稀之後的四路：每種安裝方式一份，未編譯、編譯過、正式入口三邊。"""

    six: SixCategoryConstants
    designs: tuple[SurfaceDesign, ...]
    materials: tuple[SurfaceMaterial, ...]
    found: Mapping[str, case.Routes]
    expected: case.Routes
    compiled: Callable[[jax.Array], Sequence[jax.Array]]


@pytest.fixture(scope="module")
def thin(house: case.TableHouse) -> Callable[[Mount], Thin]:
    made: dict[str, Thin] = {}

    def get(mount: Mount) -> Thin:
        if mount not in made:
            table = house.kept[case.KEPT_TABLE]
            assert isinstance(table, MeasuredImpedance)
            c, designs = _thin(house.six, [point.frequency_hz for point in table.points]), house.designs(mount=mount)
            impedances = four_route_impedances(designs, c, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)
            compiled = jax.jit(lambda theta: impedances(theta, c))
            theta, materials = jnp.asarray(house.theta), _materials(house, designs, house.theta)
            found = {mode: tuple(np.asarray(route) for route in run(theta)) for mode, run in (("eager", lambda at: impedances(at, c)), ("jit", compiled))}
            made[mount] = Thin(c, designs, materials, found, _product(materials, c), compiled)
        return made[mount]
    return get


@pytest.mark.parametrize("lane", range(4), ids=LANES)
@pytest.mark.parametrize("mode", ("eager", "jit"))
@pytest.mark.parametrize("mount", ("rigid", "on_wall"))
def test_the_four_routes_match_the_exported_materials(thin: Callable[[Mount], Thin], mount: Mount, mode: str, lane: int) -> None:
    """搜尋的四路阻抗等於把同一組尺寸匯出成材料、再走正式入口：可調的棉、保留的分層原牆、固定阻抗、兩張實測表（表內、表外、接縫），
    剛背與貼在原牆上、編譯前後都是。"""
    found = thin(mount)
    kinds = {type(material) for material in found.materials}
    assert {ConstantImpedance, Assembly, MeasuredImpedance} <= kinds and (MountedOnWall in kinds) is (mount == "on_wall")
    actual, expected = found.found[mode][lane], found.expected[lane]
    assert actual.shape == expected.shape and actual.size > 0
    for part in (np.real, np.imag):
        np.testing.assert_allclose(part(actual), part(expected), rtol=IMPEDANCE_REL, atol=IMPEDANCE_ABS)


def test_the_case_covers_both_tables_inside_outside_and_the_seam(house: case.TableHouse, thin: Callable[[Mount], Thin]) -> None:
    """考卷自檢：兩張表都真的在材料裡（一張有虛部、一張整張 0），抽稀後每條軸兩側接縫都在、表內表外都有點；整條軸也是。"""
    found = thin("rigid")
    tables = {name: material for name, material in zip(house.names, found.materials, strict=True) if isinstance(material, MeasuredImpedance)}
    assert sorted(tables) == [case.SWAPPED, case.KEPT_TABLE]
    assert [all(point.imag_pa_s_m == 0.0 for point in tables[name].points) for name in (case.SWAPPED, case.KEPT_TABLE)] == [True, False]
    for table in tables.values():
        low, high = table.points[0].frequency_hz, table.points[-1].frequency_hz
        for axis in (found.six.fem_frequencies_hz, found.six.frequencies_hz, found.six.union_frequencies_hz, house.six.union_frequencies_hz):
            assert low in axis and 0 < int(np.count_nonzero(_inside(table, axis))) < len(axis)
        assert high in found.six.frequencies_hz and high in found.six.union_frequencies_hz and len(found.six.union_frequencies_hz) == 8


def test_a_zero_cavity_is_the_material_without_the_air_layer(house: case.TableHouse, thin: Callable[[Mount], Thin]) -> None:
    """可調片的空腔走到 0：四路阻抗等於匯出那份整層空氣拿掉的材料；匯出的材料裡真的沒有空氣層。"""
    found = thin("rigid")
    theta = house.theta.copy()
    theta[[1, 3]] = 0.0
    materials = _materials(house, found.designs, theta)
    for name in (case.TUNED, case.UNHIT[0]):
        material = materials[house.names.index(name)]
        assert isinstance(material, Assembly) and not any(isinstance(layer, AirLayer) for layer in material.layers)
    moved = tuple(np.asarray(route) for route in found.compiled(jnp.asarray(theta)))
    for actual, expected in zip(moved, _product(materials, found.six), strict=True):
        assert np.all(np.isfinite(actual))
        for part in (np.real, np.imag):
            np.testing.assert_allclose(part(actual), part(expected), rtol=IMPEDANCE_REL, atol=IMPEDANCE_ABS)
    assert not np.array_equal(moved[0][house.names.index(case.TUNED)], found.found["jit"][0][house.names.index(case.TUNED)])


def test_the_trial_axis_of_a_template_covers_all_four_routes(house: case.TableHouse) -> None:
    """換材料前的試算頻軸涵蓋低頻、報表、斜射、隨機入射四條軸，可調與保留的構造都是：某一路才會用到的頻率不會到正式算才發現超出範圍。"""
    seen: dict[str, list[NDArray[np.float64]]] = {"tuned": [], "kept": []}

    def watched(material: SurfaceMaterial, frequencies_hz: jax.Array, *, air: PhysicsConstants, ranges: PorousModelRanges,
                variables: tuple[str, ...] | None = None) -> ConstructionTemplate:
        seen["tuned" if variables else "kept"].append(np.asarray(frequencies_hz))
        return build_template(material, frequencies_hz, air=air, ranges=ranges, variables=variables)
    four_route_impedances(house.designs(), house.six, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES, parts=ImpedanceParts(build=watched))
    c = house.six
    for axes in seen.values():
        assert len(axes) >= 2
        for used in axes:
            assert all(np.isin(axis, used).all() for axis in (c.fem_frequencies_hz, c.frequencies_hz, c.union_frequencies_hz))


# ---- 保留的原牆 ----

def test_kept_walls_use_their_own_impedance_like_the_formal_run(house: case.TableHouse) -> None:
    """不貼的片用原牆自己的阻抗：逐位等於材料正式入口，也等於正式 04 逐片求低頻阻抗的那一支；都是有限的數，不是剛性。
    沒給原牆的設計才沒有這一列，而那種設計進不了六類評分。"""
    axis, scene = tuple(house.six.fem_frequencies_hz.tolist()), house.scheme.scene
    designs = house.designs()
    rows = dict(zip(house.names, kept_impedance_rows(designs, axis, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES), strict=True))
    assert {name for name, row in rows.items() if row is None} == {case.TUNED, case.UNHIT[0]}
    materials = dict(zip(house.names, design_materials(designs), strict=True))
    for name, row in rows.items():
        if row is None:
            continue
        assert row.shape == (len(axis),) and np.all(np.isfinite(row)), name
        np.testing.assert_array_equal(row, np.asarray(surface_impedance(materials[name], jnp.asarray(axis), air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)[0]))
        formal, _ = normal_impedance(materials[name], axis, density_kg_m3=scene.density_kg_m3, sound_speed_m_s=scene.sound_speed_m_s)
        np.testing.assert_array_equal(row, np.broadcast_to(np.asarray(formal, dtype=np.complex128), row.shape))
    rigid = designs_from_presets((("x0", case.START_PRESET), ("xL", None)), _settings(), _presets())
    assert kept_impedance_rows(rigid, axis, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES) == (None, None)
    with pytest.raises(ValueError, match="xL 必須有材料"):
        design_materials(rigid)


# ---- 零入射角的片 ----

def test_a_patch_no_reflection_ever_hits_still_scores(house: case.TableHouse) -> None:
    """可調與保留各一片剛好沒有任何反射打到：入射角零個，不叫材料求值、回 0 欄、型別跟著精度走；
    單雙精度的四路與分數都有限（分數對正式管線在 ``test_direct_scattering.py`` 核）。"""
    places = [house.names.index(name) for name in case.UNHIT]
    designs = {design.surface_id: design for design in house.designs()}
    assert designs[case.UNHIT[0]].variables and isinstance(designs[case.UNHIT[1]].kept_material, Assembly)
    assert [int(house.six.angle_offsets[place + 1] - house.six.angle_offsets[place]) for place in places] == [0, 0]
    assert int(np.count_nonzero(np.diff(house.six.angle_offsets))) == len(house.names) - 2
    for dtype, wanted in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        axis = jnp.asarray(house.six.frequencies_hz, dtype=dtype)
        empty = impedance_at_angles_or_empty(axis, jnp.empty(0, dtype=dtype), lambda: pytest.fail("空角度不准叫材料求值"))
        assert empty.shape == (len(axis), 0) and empty.dtype == wanted
    for single in (True, False):
        assert all(np.all(np.isfinite(route)) for route in house.routes(single=single))
        score = house.score("none", single=single)
        assert np.isfinite([score.objective_total, score.product_total, *(float(cost) for cost in score.aux.categories[:6])]).all()


# ---- 實測表的吸音與精度 ----

def test_the_absorption_mask_follows_the_table_frequency_by_frequency(house: case.TableHouse) -> None:
    """實測表逐頻決定走表內還是表外的吸音入口；固定阻抗整列走表值、構造整列走角度積分。"""
    materials, axis = design_materials(house.designs()), np.asarray(house.six.union_frequencies_hz)
    mask = case.scoring_looks(house.scheme, house.six, house.designs())[1]
    assert mask.shape == (len(materials), len(axis))
    for row, material in zip(mask, materials, strict=True):
        expected = _inside(material, axis) if isinstance(material, MeasuredImpedance) else np.full(len(axis), isinstance(material, ConstantImpedance))
        np.testing.assert_array_equal(row, expected)


class _Captured(Exception):
    """晚期聲場收到吸音那一刻就停。"""


def _late_absorption(c: SixCategoryConstants, paris: jax.Array, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """評分交給晚期聲場的逐片逐頻吸音。"""
    seen: list[NDArray[np.float64]] = []

    def stop(geometry: object, alpha: jax.Array, *args: object, **options: object) -> None:
        seen.append(np.asarray(alpha))
        raise _Captured
    with patch.object(six_category_jax, "late_family_arrays", stop), pytest.raises(_Captured):
        six_category_jax._late(c, paris, jnp.zeros(len(c.report_indices)), jnp.asarray(mask))
    return seen[0]


def test_the_late_absorption_is_the_random_incidence_absorption(house: case.TableHouse) -> None:
    """晚期聲場的吸音：每一片每一頻都等於正式的隨機入射吸音，實測表的表內與表外都在內。"""
    axis, mask = jnp.asarray(house.six.union_frequencies_hz), case.scoring_looks(house.scheme, house.six, house.designs())[1]
    actual = _late_absorption(house.six, jnp.asarray(house.routes()[3]), mask)
    expected = np.stack([np.asarray(random_incidence_absorption(material, axis, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)[0])
                         for material in _materials(house, house.designs(), house.theta)])
    assert actual.shape == expected.shape and np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)


def test_the_single_precision_routes_take_measured_tables(house: case.TableHouse) -> None:
    """單精度那一條吃得下實測表：四路都是 complex64、都有限，實測那兩片跟雙精度差在單精度的範圍內；總分有限。"""
    single, double = house.routes(single=True), house.routes()
    assert {route.dtype for route in single} == {np.dtype(np.complex64)} and {route.dtype for route in double} == {np.dtype(np.complex128)}
    for name in (case.SWAPPED, case.KEPT_TABLE):
        place = house.names.index(name)
        for lane in (0, 1, 3):
            assert np.all(np.isfinite(single[lane][place]))
            np.testing.assert_allclose(single[lane][place], double[lane][place], rtol=2e-4)
    assert np.isfinite(house.score("none", single=True).objective_total)


def test_single_precision_never_moves_a_table_end_to_the_other_side(house: case.TableHouse) -> None:
    """表的兩端換成「轉單精度就會捨到表外」的軸點：單精度那一條照樣選表那一支，晚期吸音的遮罩同判表內、吸音有限。"""
    union, kept = np.asarray(house.six.union_frequencies_hz), house.kept[case.KEPT_TABLE]
    assert isinstance(kept, MeasuredImpedance)
    points = [point.model_dump() for point in kept.points]
    lows = [f for f in union if union[0] < f < points[1]["frequency_hz"] and float(np.float32(f)) < f]
    highs = [f for f in union if points[-2]["frequency_hz"] < f < union[-1] and float(np.float32(f)) > f]
    points[0]["frequency_hz"], points[-1]["frequency_hz"] = ends = (float(lows[-1]), float(highs[0]))
    table = MeasuredImpedance.model_validate(kept.model_dump() | {"points": points})
    place = house.names.index(case.KEPT_TABLE)
    designs = tuple(dataclasses.replace(item, kept_material=table) if index == place else item for index, item in enumerate(house.designs()))
    c = _thin(house.six, ends)
    c = c._replace(frequencies_hz=c.union_frequencies_hz, report_indices=np.arange(len(c.union_frequencies_hz)))
    impedances = four_route_impedances(designs, c, air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES, single_precision=True)
    names = ("fem_frequencies_hz", "frequencies_hz", "union_frequencies_hz", "angles_deg", "paris_angles_deg")

    def at(theta: jax.Array, axes: Sequence[jax.Array]) -> Sequence[jax.Array]:
        moved = {name: cast(NDArray[np.float64], axis) for name, axis in zip(names, axes, strict=True)}  # 軸是執行時才進來的
        return impedances(theta, c._replace(fem_frequencies_hz=moved["fem_frequencies_hz"], frequencies_hz=moved["frequencies_hz"],
                                            union_frequencies_hz=moved["union_frequencies_hz"], angles_deg=moved["angles_deg"],
                                            paris_angles_deg=moved["paris_angles_deg"]))
    found = jax.jit(at)(jnp.asarray(house.theta, dtype=jnp.float32), [jnp.asarray(getattr(c, name), dtype=jnp.float32) for name in names])
    paris, axis = np.asarray(found[3])[place], np.asarray(c.union_frequencies_hz)
    mask = np.asarray(constant_absorption_mask(design_materials(designs), axis))
    alpha = _late_absorption(c, jnp.asarray(found[3], dtype=jnp.complex128), mask)[place]
    outside = np.asarray(surface_impedance_at_angles(kept.base_assembly, jnp.asarray(axis), jnp.asarray(c.paris_angles_deg), air=case.HOUSE_AIR, ranges=case.HOUSE_RANGES)[0])
    for end, point in zip(ends, (points[0], points[-1]), strict=True):
        column = int(np.flatnonzero(axis == end)[0])
        listed = complex(point["real_pa_s_m"], point["imag_pa_s_m"])
        assert bool(mask[place, column]) and np.all(np.abs(paris[column] - listed) < np.abs(paris[column] - outside[column]))
        assert np.isfinite(alpha[column]) and 0.0 < alpha[column] <= 1.0


# ---- 旗標與拒收 ----

def test_flags_and_guards_of_the_scoring_inputs(house: case.TableHouse) -> None:
    """固定阻抗才走固定那個吸音入口，構造、貼在原牆上、實測表都不是；入射角、隨機入射角、面片順序不對的常數與材料當場拒收，對的照收。"""
    wool, table = house.kept["xL"], house.kept[case.KEPT_TABLE]
    assert isinstance(wool, Assembly)
    hard = ConstantImpedance(impedance_pa_s_m=2100.0)
    assert constant_material_flags((hard, wool, MountedOnWall(layers=wool.layers, wall=hard), table)).tolist() == [True, False, False, False]
    c = house.six
    validate_score_angles(c)
    validate_score_angles(c._replace(angles_deg=np.empty(0)))
    for changes, words in (({"angles_deg": np.append(c.angles_deg[:-1], 90.0)}, "less|< 90"), ({"angles_deg": np.append(c.angles_deg[:-1], np.nan)}, "finite"),
                           ({"paris_angles_deg": np.empty(0)}, "nonempty"), ({"paris_angles_deg": np.asarray([30.0])}, "at least two angles"),
                           ({"paris_angles_deg": np.asarray([0.0, 45.0, 45.0])}, "strictly increasing")):
        with pytest.raises(ValueError, match=words):
            validate_score_angles(c._replace(**changes))
    state = house.state("none")
    house.objective._material(state)
    with pytest.raises(DirectInputError, match="面片"):
        house.objective._material(dataclasses.replace(state, patch_ids=state.patch_ids[::-1]))


# ---- 匯出材料的身分 ----

def _identity_case() -> tuple[SurfaceDesign, ...]:
    designs = designs_from_presets((("x0", case.START_PRESET), ("xL", None)), _settings(), _presets(), kept={"xL": ConstantImpedance(impedance_pa_s_m=9000.0)})
    checked_design_identity(designs, _presets())  # 沒動過的照收
    return designs


def test_a_design_that_is_not_its_preset_is_refused() -> None:
    """流阻乘二、代號照舊：報告的代號就認不出實際用的材料，拒收並點名那一面與代號。"""
    first, *rest = _identity_case()
    assert first.material is not None
    wool = first.material.layers[0]
    document = wool.model_dump() | {"flow_resistivity_pa_s_m2": 2.0 * cast(float, wool.model_dump()["flow_resistivity_pa_s_m2"])}
    layers = (type(wool).model_validate(document), *first.material.layers[1:])
    changed = dataclasses.replace(first, material=first.material.model_copy(update={"layers": layers}))
    with pytest.raises(ValueError, match=f"x0.*{case.START_PRESET}"):
        checked_design_identity((changed, *rest), _presets())


def test_a_design_without_a_preset_id_is_refused() -> None:
    """有樣板構造卻沒寫代號的面不放過、也不替它補一個。"""
    first, *rest = _identity_case()
    with pytest.raises(ValueError, match="面 x0 有樣板構造但沒有 preset id"):
        checked_design_identity((dataclasses.replace(first, preset_id=None), *rest), _presets())


def test_the_result_records_the_digest_of_each_material(tmp_path: Path) -> None:
    """結果檔每一面的材料摘要，等於考卷自己把那份構造整理成固定格式再算的 SHA-256；不貼的面是原牆那一份；各面不全相同。"""
    run = case.FolderCase()
    result = run.start(tmp_path)
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    table = {preset.id: adapter.validate_python(preset.material) for preset in _presets()}
    kept = {wall.wall_name(): material for wall, material in run.kept.items() if isinstance(wall, Wall)}
    for spec in result.surfaces:
        material = kept[spec.surface_id] if spec.preset_id is None else table[spec.preset_id]
        text = json.dumps(material.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert spec.material_digest == hashlib.sha256(text.encode("utf-8")).hexdigest() == material_digest(material), spec.surface_id
    assert {spec.preset_id is None for spec in result.surfaces} == {True, False}
    assert len({spec.material_digest for spec in result.surfaces if spec.preset_id is not None}) > 1


# ---- 方案原本就是實測表的牆 ----

FLOOR_TABLE: Final[Record] = case.impedance_table("合成考卷用表（非真實量測）", (40.0, 80.0, 1000.0), (30.0, 40.0, 50.0), (-3.0, -1.0, 0.5), Assembly.model_validate(
    {"kind": "assembly", "layers": [{"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": 0.05,
                                     "flow_resistivity_pa_s_m2": 16000.0}], "backing": "rigid"}))


def _measured_floor(root: Path, mount: Mount, floor: Record, physics_identity: str = "phys-v1:" + "0" * 64) -> Path:
    """公開小房，地板換成 ``floor``：``x0@a`` 貼棉起跑，地板不貼、但准換成棉；其餘的片固定。"""
    document = scheme_document(bare=True)
    cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])["floor"] = [{"area": "whole_wall", "material": floor}]
    root.mkdir()
    return case.staged_house(root, {"x0@a": case.START_PRESET, "floor": None}, {"x0@a": (WOOL,), "floor": ("none", WOOL)}, document=document,
                             settings=case.small_settings(root / "settings.toml"), mount=mount, physics_identity=physics_identity)


@pytest.mark.parametrize("mount", ("rigid", "on_wall"))
def test_a_measured_original_wall_goes_from_start_to_the_formal_run(tmp_path: Path, mount: Mount) -> None:
    """方案的地板本來就是一張實測表：開跑、從第一列接續、終點都收；選定方案不貼地板，交給正式 04 的那一份就是原表，
    搜尋與正式評分取到的阻抗逐位相同，落在表上的頻率就是表上的數字。"""
    with one_version():
        version = context().version.physics_identity
        folder = case.searched_house(_measured_floor(tmp_path / "root", mount, FLOOR_TABLE, physics_identity=version), {"floor->glass_wool_48k": 5.0})
        again = tmp_path / "again" / folder.name
        shutil.copytree(folder, again)
        case.cut_copy(folder / folder_files.LEDGER_FILE, again / folder_files.LEDGER_FILE, 1)
        for name in (folder_files.TEMPLATES_FILE, folder_files.RESULT_FILE):
            (again / name).unlink()
        with case.hand_engine(lambda project: case.house_problem(project, {"floor->glass_wool_48k": 5.0}), worker):
            assert worker.run_worker(again, "resume") == worker.EXIT_DONE
        assert case.without_seconds(again / folder_files.LEDGER_FILE) == case.without_seconds(folder / folder_files.LEDGER_FILE)
        (head, *rows), (first, *others) = (case.without_seconds(place / folder_files.TEMPLATES_FILE) for place in (again, folder))
        # 主帳本重寫過，換樣板標頭記的整份摘要跟著秒數變；其餘每一格相同。
        assert rows == others and {name for name in head if head[name] != first[name]} <= {"base_ledger_sha256"}
        handed: list[Scheme] = []

        def formal(arguments: Sequence[str]) -> tuple[int, str]:
            handed.append(scheme_from_document(json.loads(Path(arguments[1]).read_bytes())))
            return 1, "考卷只看交出來的方案"
        with pytest.raises(FormalRunFailed, match="考卷只看交出來的方案"):
            run_direct_endpoint(folder, run=formal)
        plan = direct_start.check_inputs(read_direct_project(folder))
    (scheme,) = handed
    table = MeasuredImpedance.model_validate(FLOOR_TABLE)
    assert case.scheme_cells(scheme)["floor"].material == table and case.scheme_cells(scheme)["x0@a"].material.kind == ("assembly" if mount == "rigid" else "mounted_on_wall")
    axis = tuple(plan.six.fem_frequencies_hz.tolist())
    searched = dict(zip(plan.setup.room.names, kept_impedance_rows(plan.designs, axis, air=plan.air, ranges=plan.ranges), strict=True))
    row = next(value for key, value in searched.items() if key in (Wall.FLOOR, (Wall.FLOOR, "")))
    formal_row, _ = normal_impedance(case.scheme_cells(scheme)["floor"].material, axis, density_kg_m3=1.2, sound_speed_m_s=343.0)
    assert row is not None and row.tolist() == list(cast(tuple[complex, ...], formal_row))
    for point in table.points[:2]:
        assert row[axis.index(point.frequency_hz)] == complex(point.real_pa_s_m, point.imag_pa_s_m)


def test_a_lining_already_on_a_measured_wall_is_not_a_bare_table(tmp_path: Path) -> None:
    """地板本來就在實測牆上貼好了棉：剛背安裝照樣開得成、匯出原樣交回；貼在原牆上的搜尋先拆回那張實測表（#2260），
    匯出的不是「不貼」的原表，就是只貼一層、背後是原表，不會貼在舊的那一層上。"""
    mounted = MountedOnWall(layers=Assembly.model_validate(FLOOR_TABLE["base_assembly"]).layers, wall=MeasuredImpedance.model_validate(FLOOR_TABLE))
    floor = cast(Record, mounted.model_dump(mode="json"))
    folder = case.searched_house(_measured_floor(tmp_path / "rigid", "rigid", floor), {"floor->glass_wool_48k": 5.0})
    assert case.scheme_cells(direct_start.final_schemes(folder).chosen)["floor"].material == mounted
    for name, offset in (("bare", 5.0), ("lined", -5.0)):
        again = case.searched_house(_measured_floor(tmp_path / name, "on_wall", floor), {"floor->glass_wool_48k": offset})
        chosen = case.scheme_cells(direct_start.final_schemes(again).chosen)["floor"].material
        assert (chosen == mounted.wall) if name == "bare" else (isinstance(chosen, MountedOnWall) and chosen.wall == mounted.wall and chosen != mounted)
