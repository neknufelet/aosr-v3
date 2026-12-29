"""直解的材料兩頭要說同一件事（#2216）：搜尋打分用的散射、原牆與實測表，跟匯出方案、正式評分、結果頁讀到的是同一份。

一間 8×6×4 公尺的自編房同時放進：可調的棉、保留的分層原牆、帶虛部的實測原牆、換上去的無虛部實測表（自帶散射三種）、
兩小片剛好沒有任何反射打到的牆。四路阻抗的獨立答案是材料正式入口，分數的獨立答案是正式 numpy 管線；聲壓是手寫的。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Final, NamedTuple, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter

from aosr.config.construction_environment import construction_environment
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import Mount
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.geometry.shoebox import Room, Wall
from aosr.gradient import direct_start, folder_files, worker
from aosr.gradient.descent import baseline_theta
from aosr.gradient.direct_finish import run_direct_endpoint
from aosr.gradient.direct_objective import DirectInputError, DirectObjective, DirectScore, FourRoutes, MaterialState
from aosr.gradient.export_materials import checked_design_identity, material_digest, materials_from_surfaces
from aosr.gradient.formal_04 import FormalRunFailed
from aosr.gradient.impedance_angles import (
    ImpedanceParts, design_materials, design_scattering, design_scattering_overrides, four_route_impedances, impedance_at_angles_or_empty,
    kept_impedance_rows,
)
from aosr.gradient.result_documents import read_direct_project
from aosr.gradient.six_category_gpu import double_precision_score_arrays, score_array_names, validate_score_angles
from aosr.gradient.surface_design import SurfaceDesign, designs_from_presets, fixed_candidate_design
from aosr.gui.zone_result import derive_baseline
from aosr.materials.construction import random_incidence_absorption, surface_impedance, surface_impedance_at_angles
from aosr.materials.construction_diff import ConstructionTemplate, build_template
from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import MeasuredTable
from aosr.materials.scattering import MaterialScattering, scattering_row
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.materials.search_library import FixedCandidate
from aosr.physics import geometric_lane, three_lane_report
from aosr.physics.layer_impedance import normal_impedance
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import exported_scheme, scene_with_materials
from aosr.reporting.validation import checked_inputs
from aosr.scoring import _six_category_build, six_category_jax
from aosr.scoring.six_category_jax import SixCategoryConstants, constant_absorption_mask, constant_material_flags, six_category_costs
from tests.engine import _direct_engine_cases as case
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine._direct_case import scheme_document
from tests.engine._directivity import DIRECTIVITY
from tests.engine._formal_case import context, one_version
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_cases import _presets, _settings
from tests.engine._old_job_case import Record
from tests.engine._precision_contracts import contract_value

type Complex = NDArray[np.complex128]
type Routes = tuple[NDArray[np.complexfloating], ...]

GAP50: Final = case.START_PRESET
WOOL: Final = "glass_wool_48k"
IMPEDANCE_REL, IMPEDANCE_ABS = 5e-12, 2e-10
LANES: Final = ("fem", "normal", "oblique", "paris")
SIX_RULERS: Final = ("timbre_cost_jax_vs_python", "listening_area_cost_jax_vs_python", "reflections_cost_jax_vs_python",
                     "reverberation_cost_jax_vs_python", "channel_matching_cost_jax_vs_python", "stage_one_objective_jax_vs_python")
TARGET, SWAPPED, TUNED, KEPT_TABLE = "fixed:measured_no_imag", "x0@a", "x0@b", "y0"
UNHIT: Final = ("x0@n", "x0@m")  # 沒有任何反射打到的兩小片：前一片可調、後一片保留分層原牆
ORIGINAL = MaterialScattering(value=0.12, source="合成考卷：原方案這一區明填的散射")
CARRIED: Final[Mapping[str, MaterialScattering | None]] = {
    "value": MaterialScattering(value=0.85, source="合成考卷：材料庫那一筆帶的散射"),
    "bands": MaterialScattering.model_validate({"source": "合成考卷：逐頻帶", "bands": [
        {"frequency_hz": 250.0, "value": 0.2}, {"frequency_hz": 2000.0, "value": 0.9}]}),
    "none": None}
AIR, RANGES = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    """雙精度；晚期反射每面牆都分 2 格：搜尋用的常數與正式管線的兩處（中高頻混合、殘響）要同一個數，兩頭才對得起來。"""
    with (case.doubles(), case.shared_plans(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2),
          patch.object(geometric_lane, "ART_N_PER_WALL_DEFAULT", 2), patch.object(three_lane_report, "ART_N_PER_WALL_DEFAULT", 2)):
        yield


# ---- 那一間房 ----

def _table(source: str, knots: Sequence[float], real: Sequence[float], imag: Sequence[float] | None, base: Assembly) -> Record:
    points: list[Record] = [{"frequency_hz": f, "real_pa_s_m": 411.6 * r} for f, r in zip(knots, real, strict=True)]
    for point, value in zip(points, imag or (), strict=imag is not None):
        point["imag_pa_s_m"] = 411.6 * value
    return {"kind": "measured_impedance", "base_assembly": base.model_dump(mode="json"), "source_and_conditions": source, "points": points}


def _pressure(c: SixCategoryConstants) -> Complex:
    """手寫的聲壓 [頻, 喇叭, 座位]：每一格都不同、有起伏、含虛部。"""
    speakers, seats = c.direct_distances_m.shape
    x, s, r = np.meshgrid(np.log2(c.fem_frequencies_hz), np.arange(speakers), np.arange(seats), indexing="ij")
    level = 2.4 * np.sin((1.3 + 0.07 * r) * x + 0.23 * s) + 0.3 * r * x
    return np.asarray((1.0 + 0.4 * s + 0.25 * r) * 10.0 ** (level / 20.0) * np.exp(1j * (0.11 * r * x + 0.7 * s)), dtype=np.complex128)


class Sweep(NamedTuple):
    """合成的求解結果：欄位照 ``SweepResult`` 契約那幾格。"""

    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    pressure: Complex
    coefficient_keys: tuple[str, ...] = ()
    dp_dc: Complex | None = None
    model_id: str = "room-1"
    model_digest: str = "digest-1"
    version: str = "SweepResult.v1"


def _exported(scheme: Scheme, designs: Sequence[SurfaceDesign], theta: NDArray[np.floating]) -> Scheme:
    """照搜尋的設計寫回方案（跟 ``final_schemes`` 同一條），寫成檔案再讀回來。"""
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, _settings()), scattering=scattering)
    return scheme_from_document(json.loads(exported_scheme(scheme, scene, "0" * 32).model_dump_json()))


def _cells(scheme: Scheme) -> dict[str, SurfaceZone]:
    """方案裡每一片（面片代號 → 那一格）。"""
    return {f"{wall}@{zone.id}" if isinstance(zone, RectangleZone) else wall: zone
            for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items() for zone in zones}


def _looks(scheme: Scheme, c: SixCategoryConstants, designs: tuple[SurfaceDesign, ...]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """搜尋打分時真的用的散射與實測遮罩：``DirectChainObjective`` 開頭叫的那一支。"""
    plan = cast(direct_start.SearchPlan, SimpleNamespace(six=c, setup=SimpleNamespace(room=SimpleNamespace(scheme=scheme))))
    found = direct_start._looks(plan, designs)
    return found.scattering, found.constant_material


def _by_frequency(rows: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    return rows if rows.ndim == 2 else np.repeat(rows[:, None], count, axis=1)


class House(NamedTuple):
    scheme: Scheme
    six: SixCategoryConstants
    objective: DirectObjective
    pressure: Complex
    theta: NDArray[np.float64]
    kept: dict[str, SurfaceMaterial]
    listed: MeasuredImpedance
    compiled: dict[bool, Routes]
    scored: dict[tuple[str, bool], DirectScore]
    formal: dict[str, tuple[NDArray[np.float64], float]]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(str(name) for name in self.six.patch_ids)

    def designs(self, form: str = "none", mount: Mount = "rigid") -> tuple[SurfaceDesign, ...]:
        """``x0@b``、``x0@n`` 貼可調的棉；剛背時 ``x0@a`` 整塊換成無虛部實測表（自帶 ``form`` 那種散射），其餘保留原牆。"""
        found = designs_from_presets(tuple((name, GAP50 if name in (TUNED, UNHIT[0]) else None) for name in self.names), _settings(), _presets(),
                                     kept=self.kept, mount=mount)
        listed = {TARGET: FixedCandidate(id=TARGET, material=self.listed.model_dump(mode="json"), scattering=CARRIED[form])}
        return tuple(fixed_candidate_design(SWAPPED, TARGET, listed, mount) if item.surface_id == SWAPPED else item for item in found)

    def materials(self, designs: tuple[SurfaceDesign, ...], theta: NDArray[np.float64]) -> tuple[SurfaceMaterial, ...]:
        cells = _cells(_exported(self.scheme, designs, theta))
        return tuple(cells[name].material for name in self.names)

    def routes(self, *, single: bool = False) -> Routes:
        """整條頻軸的四路阻抗（編譯過的那一條）；散射不影響它，一種精度只算一次。"""
        if single not in self.compiled:
            impedances = four_route_impedances(self.designs(), self.six, air=AIR, ranges=RANGES, single_precision=single)
            with jax.default_matmul_precision("highest"):
                found = jax.jit(lambda theta: impedances(theta, self.six))(jnp.asarray(self.theta, dtype=jnp.float32 if single else jnp.float64))
            self.compiled[single] = tuple(np.asarray(route) for route in found)
        return self.compiled[single]

    def state(self, form: str, *, single: bool = False) -> MaterialState:
        return MaterialState(self.names, FourRoutes(*self.routes(single=single)), *_looks(self.scheme, self.six, self.designs(form)))

    def score(self, form: str, *, single: bool = False) -> DirectScore:
        """搜尋那一邊的分數：直解每一點的評分那一段，聲壓換成手寫的。"""
        if (form, single) not in self.scored:
            c = self.six
            sweep = Sweep(tuple(c.fem_frequencies_hz.tolist()), tuple(str(name) for name in c.source_ids), self.objective._receivers, self.pressure)
            self.scored[form, single] = self.objective.evaluate(sweep, self.state(form, single=single), need_derivative=False)
        return self.scored[form, single]

    def reference(self, form: str) -> tuple[NDArray[np.float64], float]:
        """匯出方案用同一份聲壓走正式 numpy 管線重評的六類與總分。"""
        if form not in self.formal:
            exported = _exported(self.scheme, self.designs(form), self.theta)
            self.formal[form] = six_cases.numpy_costs(six_cases.numpy_result(exported, np.transpose(self.pressure, (1, 2, 0))))
        return self.formal[form]


@pytest.fixture(scope="module")
def house() -> House:
    base, size = six_cases.scheme_case("zoned"), Room(8.0, 6.0, 4.0)
    zones = dict(base.scene.surface_zones_by_wall or {})
    hard, wool = zones["x0"][1].material, zones["x0"][0].material
    assert isinstance(hard, ConstantImpedance) and isinstance(wool, Assembly)
    corners = {"a": ((0.0, 4.0), (0.0, 4.0)), "b": ((4.0, 6.0), (0.0, 3.8)), "n": ((4.0, 5.0), (3.8, 4.0)), "m": ((5.0, 6.0), (3.8, 4.0))}
    zones["x0"] = tuple(RectangleZone(area="rectangle", id=name, u_m=u, v_m=v, material=hard if name == "a" else wool,
                                      scattering=ORIGINAL if name == "a" else None) for name, (u, v) in corners.items())
    zones["xL"] = (WholeWallZone(area="whole_wall", material=wool),)

    def scheme_with(cells: Mapping[str, tuple[SurfaceZone, ...]]) -> Scheme:
        return Scheme.model_validate(base.model_copy(update={"scene": base.scene.model_copy(update={
            "room_m": size, "surface_zones_by_wall": dict(cells), "reflection_order_k": 1, "low_frequency_axis": LowFrequencyAxis.SEARCH})}).model_dump())

    knots = _knots(six_cases.constants(scheme_with(zones)))
    zones[KEPT_TABLE] = (WholeWallZone(area="whole_wall", material=MeasuredImpedance.model_validate(
        _table("合成考卷用表（非真實量測），有虛部", knots, (3.0, 5.5, 8.0, 4.0), (-2.0, -0.7, 0.4, 1.1), wool))),)
    library = MeasuredTable.model_validate(_table("合成考卷用表（非真實量測），沒有虛部", knots, (2.5, 6.0, 9.0, 3.5), None, wool))
    assert library.imaginary_missing
    scheme = scheme_with(zones)
    c, kept = six_cases.constants(scheme), {name: zone.material for name, zone in _cells(scheme).items()}
    objective = DirectObjective(c, receivers=tuple(point.receiver_id for point in scheme.receiver_set.points))
    found = House(scheme, c, objective, _pressure(c), np.empty(0), kept, library.to_physics(), {}, {}, {})
    return found._replace(theta=np.asarray(baseline_theta(found.designs()), dtype=np.float64))


def _knots(c: SixCategoryConstants) -> tuple[float, ...]:
    """表的頻點：兩端剛好落在求值軸上（最低那一點低頻那一路也有），中間兩點不在任何軸上（考內插）。"""
    shared = np.intersect1d(c.fem_frequencies_hz, c.union_frequencies_hz)
    union = np.asarray(c.union_frequencies_hz)
    low, high = float(shared[len(shared) // 2]), float(union[3 * len(union) // 5])
    middle = np.geomspace(low, high, 4)[1:3] * 1.013
    assert not np.isin(middle, union).any()
    return (low, float(middle[0]), float(middle[1]), high)


def _inside(material: SurfaceMaterial, axis: NDArray[np.float64]) -> NDArray[np.bool_]:
    assert isinstance(material, MeasuredImpedance)
    return np.asarray((axis >= material.points[0].frequency_hz) & (axis <= material.points[-1].frequency_hz))


# ---- 固定材料自帶的散射 ----

def test_the_search_and_the_exported_scheme_use_the_scattering_of_the_material(house: House) -> None:
    """``x0@a`` 整塊換上固定材料：帶一個數與逐頻帶兩種，搜尋打分的那一列與匯出方案那一區都是材料自己的，原方案的 0.12 不留；其他片不動。
    三種各自用正式 04 讀方案的那一支再讀一次也相同。"""
    report = tuple(np.asarray(house.six.union_frequencies_hz)[house.six.report_indices].tolist())
    place, before = house.names.index(SWAPPED), _by_frequency(house.six.scattering_by_patch, len(report))
    assert before[place].tolist() == [0.12] * len(report)
    for form in ("value", "bands"):
        carried = CARRIED[form]
        assert carried is not None
        rows = _by_frequency(_looks(house.scheme, house.six, house.designs(form))[0], len(report))
        assert rows[place].tolist() == list(carried.on_axis(report)), form
        np.testing.assert_array_equal(np.delete(rows, place, axis=0), np.delete(before, place, axis=0))
        exported = _exported(house.scheme, house.designs(form), house.theta)
        assert _cells(exported)[SWAPPED].scattering == carried
        np.testing.assert_array_equal(_formal_rows(exported, house.names, report), rows)


def test_a_material_without_scattering_falls_back_to_the_wall_or_the_default(house: House) -> None:
    """固定材料沒帶散射：匯出那一區不留舊數字，搜尋改用那面牆填的值；那面牆也沒填才是產品預設。"""
    walls = house.scheme.scene.scattering_by_wall
    assert walls is not None and len({walls["x0"], ORIGINAL.value, MATERIAL_SCATTERING_DEFAULT_S}) == 3
    designs, place = house.designs("none"), house.names.index(SWAPPED)
    assert _cells(_exported(house.scheme, designs, house.theta))[SWAPPED].scattering is None
    for given, expected in ((walls, walls["x0"]), ({}, MATERIAL_SCATTERING_DEFAULT_S), (None, MATERIAL_SCATTERING_DEFAULT_S)):
        row = design_scattering(designs, house.six, scattering_by_wall=given).scattering_by_patch[place]
        assert np.unique(row).tolist() == [expected]
    assert np.unique(_looks(house.scheme, house.six, designs)[0][place]).tolist() == [walls["x0"]]


def _rulers(expected: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray([contract_value(name) for name in SIX_RULERS])
    values[-1] *= max(abs(float(expected[-1])), 1.0)  # 低頻那把是相對的，近零用 1 當分母
    return values


def _agrees(house: House, costs: NDArray[np.float64], total: float, form: str) -> None:
    expected, formal_total = house.reference(form)
    rulers = _rulers(expected)
    assert np.all(np.isfinite(costs) & (np.abs(costs - expected) <= rulers)), (form, costs - expected, rulers)
    assert abs(total - formal_total) <= float(np.dot(house.six.category_weights, rulers))


@pytest.mark.parametrize("form", tuple(CARRIED))
def test_the_search_score_is_the_score_of_the_exported_scheme(house: House, form: str) -> None:
    """搜尋打的分等於把匯出方案用同一份聲壓交給正式 numpy 管線重評的分：六類各自在尺內、總分在加權和內；房裡同時有實測原牆、
    換上去的實測表與兩片零入射角的牆。"""
    score = house.score(form)
    _agrees(house, np.asarray(score.aux.categories[:6], dtype=np.float64), score.product_total, form)
    assert [bool(flag) for flag in score.aux.categories[6:12]] == [True] * 6


def test_the_scattering_of_the_material_moves_the_score(house: House) -> None:
    """散射從牆值換成 0.85，正式與搜尋兩邊的分數都真的動、動得一樣多：上面那一題不是兩邊都沒接上。"""
    carried, plain = (house.reference(form)[0] for form in ("value", "none"))
    assert np.any(np.abs(carried - plain) > _rulers(plain)), (carried, plain)
    searched = [np.asarray(house.score(form).aux.categories[:6], dtype=np.float64) for form in ("value", "none")]
    np.testing.assert_allclose(searched[0] - searched[1], carried - plain, rtol=0.0, atol=2.0 * float(np.max(_rulers(plain))))


@pytest.mark.parametrize("form", ("value", "bands"))
def test_shared_single_precision_scoring_keeps_the_scattering_of_the_material(house: House, form: str) -> None:
    """單精度材料那一條整場共用同一份雙精度評分陣列：進評分的是材料自己的散射，不是共用那一份裡原區的；評過別種散射再評一次逐位相同，
    分數跟沒帶散射的不同。"""
    place, name = house.names.index(SWAPPED), "scattering_by_patch"
    slot = score_array_names(house.six).index(name)
    shared = double_precision_score_arrays(house.six)
    np.testing.assert_array_equal(np.asarray(shared[slot]), house.six.scattering_by_patch)
    state = house.state(form, single=True)
    fed = house.objective._material(state)[2][slot]
    report = tuple(np.asarray(house.six.union_frequencies_hz)[house.six.report_indices].tolist())
    carried = CARRIED[form]
    assert carried is not None and np.asarray(fed)[place].tolist() == list(carried.on_axis(report)) and fed.dtype == jnp.float64
    first = house.score(form, single=True)
    plain = house.score("none", single=True)
    house.scored.pop((form, True))
    again = house.score(form, single=True)
    assert again.objective_total == first.objective_total != plain.objective_total
    np.testing.assert_array_equal(np.asarray(house.objective._arrays[slot]), house.six.scattering_by_patch)


# ---- 擴散板換材 ----

PANEL = MaterialScattering(value=0.7, source="合成考卷：換材料前的擴散板")
PANEL_BANDS = MaterialScattering.model_validate({"source": "合成考卷：新材料逐頻帶散射", "bands": [
    {"frequency_hz": 250.0, "value": 0.2}, {"frequency_hz": 4000.0, "value": 0.9}]})
REPLACEMENTS: Final[Mapping[str, MaterialScattering | None]] = {
    "family": None, "fixed_none": None, "carried": CARRIED["value"], "bands": PANEL_BANDS, "keep": PANEL}


class Panels(NamedTuple):
    scheme: Scheme
    six: SixCategoryConstants
    target: str


@pytest.fixture(scope="module")
def panels() -> Callable[[str, float | None], Panels]:
    made: dict[tuple[str, float | None], Panels] = {}

    def get(layout: str, wall_value: float | None) -> Panels:
        """每一片原本都是散射 0.7 的擴散板；``wall_value`` 是每面牆另外填的整面值。"""
        if (layout, wall_value) not in made:
            base = six_cases.scheme_case("zoned" if layout == "rectangle" else "changed_wall")
            zones = {wall: tuple(zone.model_copy(update={"scattering": PANEL}) for zone in cells)
                     for wall, cells in (base.scene.surface_zones_by_wall or {}).items()}
            walls = None if wall_value is None else dict.fromkeys(zones, wall_value)
            scheme = Scheme.model_validate(base.model_copy(update={"scene": base.scene.model_copy(
                update={"surface_zones_by_wall": zones, "scattering_by_wall": walls})}).model_dump())
            made[layout, wall_value] = Panels(scheme, six_cases.constants(scheme), "x0@a" if layout == "rectangle" else "x0")
        return made[layout, wall_value]
    return get


def _formal_rows(scheme: Scheme, names: tuple[str, ...], report: tuple[float, ...]) -> NDArray[np.float64]:
    """正式 04 收到這份方案時每一片的散射：走它自己讀方案的入口，不經搜尋那一支。"""
    inputs = next(iter(checked_inputs(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)[1].values()))[1]
    return _by_frequency(_six_category_build._scattering_by_patch(inputs, names, report), len(report))


@pytest.mark.parametrize("wall_value", (None, 0.23))
@pytest.mark.parametrize("kind", tuple(REPLACEMENTS))
@pytest.mark.parametrize("layout", ("rectangle", "whole"))
def test_a_replaced_panel_has_one_scattering_everywhere(panels: Callable[[str, float | None], Panels], layout: str, kind: str,
                                                       wall_value: float | None) -> None:
    """擴散板（0.7）換成棉、沒帶散射的固定材料、帶一個數的、帶逐頻帶的、或原樣保留：搜尋打分、匯出方案、正式 04、結果頁四處同一份；
    沒帶散射就退回整面值或產品預設，舊的 0.7 不留；其他片都還是 0.7。"""
    scheme, c, target = panels(layout, wall_value)
    names, carried = tuple(str(name) for name in c.patch_ids), REPLACEMENTS[kind]
    kept = {name: zone.material for name, zone in _cells(scheme).items()}
    designs = designs_from_presets(tuple((name, GAP50 if name == target and kind == "family" else None) for name in names), _settings(), _presets(), kept=kept)
    if kind in ("fixed_none", "carried", "bands"):
        listed = {"fixed:panel": FixedCandidate(id="fixed:panel", material={"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}, scattering=carried)}
        designs = tuple(fixed_candidate_design(target, "fixed:panel", listed, "rigid") if item.surface_id == target else item for item in designs)
    report = tuple(np.asarray(c.union_frequencies_hz)[c.report_indices].tolist())
    fallback = MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value
    expected = [fallback] * len(report) if carried is None else list(carried.on_axis(report))
    exported = _exported(scheme, designs, np.asarray(baseline_theta(designs), dtype=np.float64))
    wall, _, zone_id = target.partition("@")
    cell = _cells(exported)[target]
    (page,) = (zone for zone in derive_baseline(exported).zones if zone.wall == wall and zone.zone_id == (zone_id or "whole_wall"))
    searched = _by_frequency(_looks(scheme, c, designs)[0], len(report))
    formal, place = _formal_rows(exported, names, report), names.index(target)
    found = {"search": searched[place].tolist(), "formal": formal[place].tolist(), "export": list(scattering_row(cell.scattering, wall_value, report)),
             "page": list(scattering_row(page.design_scattering, wall_value, report))}
    assert all(row == expected for row in found.values()), found
    if carried is None:
        assert 0.7 not in expected and "scattering" not in cell.model_dump()
    for rows in (searched, formal):
        assert np.all(np.delete(rows, place, axis=0) == 0.7)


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


def _product(materials: Sequence[SurfaceMaterial], c: SixCategoryConstants) -> Routes:
    """材料正式入口（表內內插、表外底構造）求四路，當獨立答案。"""
    def at(material: SurfaceMaterial, axis: NDArray[np.float64], angles: NDArray[np.float64] | None = None) -> Complex:
        if angles is None:
            return np.asarray(surface_impedance(material, jnp.asarray(axis), air=AIR, ranges=RANGES)[0])
        if not len(angles):
            return np.empty((len(axis), 0), dtype=np.complex128)
        return np.asarray(surface_impedance_at_angles(material, jnp.asarray(axis), jnp.asarray(angles), air=AIR, ranges=RANGES)[0])
    spans = [c.angles_deg[int(a):int(b)] for a, b in zip(c.angle_offsets[:-1], c.angle_offsets[1:], strict=True)]
    return (np.stack([at(m, c.fem_frequencies_hz) for m in materials]), np.stack([at(m, c.frequencies_hz) for m in materials]),
            np.concatenate([at(m, c.frequencies_hz, span) for m, span in zip(materials, spans, strict=True)], axis=1),
            np.stack([at(m, c.union_frequencies_hz, c.paris_angles_deg) for m in materials]))


class Thin(NamedTuple):
    """抽稀之後的四路：每種安裝方式一份，未編譯、編譯過、正式入口三邊。"""

    six: SixCategoryConstants
    designs: tuple[SurfaceDesign, ...]
    materials: tuple[SurfaceMaterial, ...]
    found: Mapping[str, Routes]
    expected: Routes
    compiled: Callable[[jax.Array], Sequence[jax.Array]]


@pytest.fixture(scope="module")
def thin(house: House) -> Callable[[Mount], Thin]:
    made: dict[str, Thin] = {}

    def get(mount: Mount) -> Thin:
        if mount not in made:
            table = house.kept[KEPT_TABLE]
            assert isinstance(table, MeasuredImpedance)
            c, designs = _thin(house.six, [point.frequency_hz for point in table.points]), house.designs(mount=mount)
            impedances = four_route_impedances(designs, c, air=AIR, ranges=RANGES)
            compiled = jax.jit(lambda theta: impedances(theta, c))
            theta, materials = jnp.asarray(house.theta), house.materials(designs, house.theta)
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


def test_the_case_covers_both_tables_inside_outside_and_the_seam(house: House, thin: Callable[[Mount], Thin]) -> None:
    """考卷自檢：兩張表都真的在材料裡（一張有虛部、一張整張 0），抽稀後每條軸兩側接縫都在、表內表外都有點；整條軸也是。"""
    found = thin("rigid")
    tables = {name: material for name, material in zip(house.names, found.materials, strict=True) if isinstance(material, MeasuredImpedance)}
    assert sorted(tables) == [SWAPPED, KEPT_TABLE]
    assert [all(point.imag_pa_s_m == 0.0 for point in tables[name].points) for name in (SWAPPED, KEPT_TABLE)] == [True, False]
    for table in tables.values():
        low, high = table.points[0].frequency_hz, table.points[-1].frequency_hz
        for axis in (found.six.fem_frequencies_hz, found.six.frequencies_hz, found.six.union_frequencies_hz, house.six.union_frequencies_hz):
            assert low in axis and 0 < int(np.count_nonzero(_inside(table, axis))) < len(axis)
        assert high in found.six.frequencies_hz and high in found.six.union_frequencies_hz and len(found.six.union_frequencies_hz) == 8


def test_a_zero_cavity_is_the_material_without_the_air_layer(house: House, thin: Callable[[Mount], Thin]) -> None:
    """可調片的空腔走到 0：四路阻抗等於匯出那份整層空氣拿掉的材料；匯出的材料裡真的沒有空氣層。"""
    found = thin("rigid")
    theta = house.theta.copy()
    theta[[1, 3]] = 0.0
    materials = house.materials(found.designs, theta)
    for name in (TUNED, UNHIT[0]):
        material = materials[house.names.index(name)]
        assert isinstance(material, Assembly) and not any(isinstance(layer, AirLayer) for layer in material.layers)
    moved = tuple(np.asarray(route) for route in found.compiled(jnp.asarray(theta)))
    for actual, expected in zip(moved, _product(materials, found.six), strict=True):
        assert np.all(np.isfinite(actual))
        for part in (np.real, np.imag):
            np.testing.assert_allclose(part(actual), part(expected), rtol=IMPEDANCE_REL, atol=IMPEDANCE_ABS)
    assert not np.array_equal(moved[0][house.names.index(TUNED)], found.found["jit"][0][house.names.index(TUNED)])


def test_the_trial_axis_of_a_template_covers_all_four_routes(house: House) -> None:
    """換材料前的試算頻軸涵蓋低頻、報表、斜射、隨機入射四條軸，可調與保留的構造都是：某一路才會用到的頻率不會到正式算才發現超出範圍。"""
    seen: dict[str, list[NDArray[np.float64]]] = {"tuned": [], "kept": []}

    def watched(material: SurfaceMaterial, frequencies_hz: jax.Array, *, air: PhysicsConstants, ranges: PorousModelRanges,
                variables: tuple[str, ...] | None = None) -> ConstructionTemplate:
        seen["tuned" if variables else "kept"].append(np.asarray(frequencies_hz))
        return build_template(material, frequencies_hz, air=air, ranges=ranges, variables=variables)
    four_route_impedances(house.designs(), house.six, air=AIR, ranges=RANGES, parts=ImpedanceParts(build=watched))
    c = house.six
    for axes in seen.values():
        assert len(axes) >= 2
        for used in axes:
            assert all(np.isin(axis, used).all() for axis in (c.fem_frequencies_hz, c.frequencies_hz, c.union_frequencies_hz))


# ---- 保留的原牆 ----

def test_kept_walls_use_their_own_impedance_like_the_formal_run(house: House) -> None:
    """不貼的片用原牆自己的阻抗：逐位等於材料正式入口，也等於正式 04 逐片求低頻阻抗的那一支；都是有限的數，不是剛性。
    沒給原牆的設計才沒有這一列，而那種設計進不了六類評分。"""
    axis, scene = tuple(house.six.fem_frequencies_hz.tolist()), house.scheme.scene
    designs = house.designs()
    rows = dict(zip(house.names, kept_impedance_rows(designs, axis, air=AIR, ranges=RANGES), strict=True))
    assert {name for name, row in rows.items() if row is None} == {TUNED, UNHIT[0]}
    materials = dict(zip(house.names, design_materials(designs), strict=True))
    for name, row in rows.items():
        if row is None:
            continue
        assert row.shape == (len(axis),) and np.all(np.isfinite(row)), name
        np.testing.assert_array_equal(row, np.asarray(surface_impedance(materials[name], jnp.asarray(axis), air=AIR, ranges=RANGES)[0]))
        formal, _ = normal_impedance(materials[name], axis, density_kg_m3=scene.density_kg_m3, sound_speed_m_s=scene.sound_speed_m_s)
        np.testing.assert_array_equal(row, np.broadcast_to(np.asarray(formal, dtype=np.complex128), row.shape))
    rigid = designs_from_presets((("x0", GAP50), ("xL", None)), _settings(), _presets())
    assert kept_impedance_rows(rigid, axis, air=AIR, ranges=RANGES) == (None, None)
    with pytest.raises(ValueError, match="xL 必須有材料"):
        design_materials(rigid)


# ---- 零入射角的片 ----

def test_a_patch_no_reflection_ever_hits_still_scores(house: House) -> None:
    """可調與保留各一片剛好沒有任何反射打到：入射角零個，不叫材料求值、回 0 欄、型別跟著精度走；
    單雙精度的四路與分數都有限（分數對正式管線在 ``test_the_search_score_is_the_score_of_the_exported_scheme`` 核）。"""
    places = [house.names.index(name) for name in UNHIT]
    designs = {design.surface_id: design for design in house.designs()}
    assert designs[UNHIT[0]].variables and isinstance(designs[UNHIT[1]].kept_material, Assembly)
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

def test_the_absorption_mask_follows_the_table_frequency_by_frequency(house: House) -> None:
    """實測表逐頻決定走表內還是表外的吸音入口；固定阻抗整列走表值、構造整列走角度積分。"""
    materials, axis = design_materials(house.designs()), np.asarray(house.six.union_frequencies_hz)
    mask = _looks(house.scheme, house.six, house.designs())[1]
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


def test_the_late_absorption_is_the_random_incidence_absorption(house: House) -> None:
    """晚期聲場的吸音：每一片每一頻都等於正式的隨機入射吸音，實測表的表內與表外都在內。"""
    axis, mask = jnp.asarray(house.six.union_frequencies_hz), _looks(house.scheme, house.six, house.designs())[1]
    actual = _late_absorption(house.six, jnp.asarray(house.routes()[3]), mask)
    expected = np.stack([np.asarray(random_incidence_absorption(material, axis, air=AIR, ranges=RANGES)[0])
                         for material in house.materials(house.designs(), house.theta)])
    assert actual.shape == expected.shape and np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)


@pytest.mark.parametrize("mode", ("baked", "fed"))
def test_the_six_categories_with_tables_match_the_formal_scores(house: House, mode: str) -> None:
    """房裡有兩張實測表時六類與總分對正式 numpy 管線：直解每一點用的那一份（常數當輸入餵進去），與把常數直接寫進程式的那一份都在尺內。"""
    if mode == "fed":
        score = house.score("none")
        categories, total = score.aux.categories, score.product_total
    else:
        scattering, mask = _looks(house.scheme, house.six, house.designs())
        c, pressure = house.six._replace(scattering_by_patch=scattering), np.moveaxis(house.pressure, 0, -1)
        categories = jax.jit(lambda fem, normal, early, paris: six_category_costs(c, fem, normal, early, paris, jnp.asarray(pressure), jnp.asarray(mask)))(
            *(jnp.asarray(route) for route in house.routes()))
        total = float(categories.product_total)
    _agrees(house, np.asarray(categories[:6], dtype=np.float64), total, "none")


def test_the_single_precision_routes_take_measured_tables(house: House) -> None:
    """單精度那一條吃得下實測表：四路都是 complex64、都有限，實測那兩片跟雙精度差在單精度的範圍內；總分有限。"""
    single, double = house.routes(single=True), house.routes()
    assert {route.dtype for route in single} == {np.dtype(np.complex64)} and {route.dtype for route in double} == {np.dtype(np.complex128)}
    for name in (SWAPPED, KEPT_TABLE):
        place = house.names.index(name)
        for lane in (0, 1, 3):
            assert np.all(np.isfinite(single[lane][place]))
            np.testing.assert_allclose(single[lane][place], double[lane][place], rtol=2e-4)
    assert np.isfinite(house.score("none", single=True).objective_total)


def test_single_precision_never_moves_a_table_end_to_the_other_side(house: House) -> None:
    """表的兩端換成「轉單精度就會捨到表外」的軸點：單精度那一條照樣選表那一支，晚期吸音的遮罩同判表內、吸音有限。"""
    union, kept = np.asarray(house.six.union_frequencies_hz), house.kept[KEPT_TABLE]
    assert isinstance(kept, MeasuredImpedance)
    points = [point.model_dump() for point in kept.points]
    lows = [f for f in union if union[0] < f < points[1]["frequency_hz"] and float(np.float32(f)) < f]
    highs = [f for f in union if points[-2]["frequency_hz"] < f < union[-1] and float(np.float32(f)) > f]
    points[0]["frequency_hz"], points[-1]["frequency_hz"] = ends = (float(lows[-1]), float(highs[0]))
    table = MeasuredImpedance.model_validate(kept.model_dump() | {"points": points})
    place = house.names.index(KEPT_TABLE)
    designs = tuple(dataclasses.replace(item, kept_material=table) if index == place else item for index, item in enumerate(house.designs()))
    c = _thin(house.six, ends)
    c = c._replace(frequencies_hz=c.union_frequencies_hz, report_indices=np.arange(len(c.union_frequencies_hz)))
    impedances = four_route_impedances(designs, c, air=AIR, ranges=RANGES, single_precision=True)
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
    outside = np.asarray(surface_impedance_at_angles(kept.base_assembly, jnp.asarray(axis), jnp.asarray(c.paris_angles_deg), air=AIR, ranges=RANGES)[0])
    for end, point in zip(ends, (points[0], points[-1]), strict=True):
        column = int(np.flatnonzero(axis == end)[0])
        listed = complex(point["real_pa_s_m"], point["imag_pa_s_m"])
        assert bool(mask[place, column]) and np.all(np.abs(paris[column] - listed) < np.abs(paris[column] - outside[column]))
        assert np.isfinite(alpha[column]) and 0.0 < alpha[column] <= 1.0


# ---- 旗標與拒收 ----

def test_flags_and_guards_of_the_scoring_inputs(house: House) -> None:
    """固定阻抗才走固定那個吸音入口，構造、貼在原牆上、實測表都不是；入射角、隨機入射角、面片順序不對的常數與材料當場拒收，對的照收。"""
    wool, table = house.kept["xL"], house.kept[KEPT_TABLE]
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
    designs = designs_from_presets((("x0", GAP50), ("xL", None)), _settings(), _presets(), kept={"xL": ConstantImpedance(impedance_pa_s_m=9000.0)})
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
    with pytest.raises(ValueError, match=f"x0.*{GAP50}"):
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

FLOOR_TABLE: Final[Record] = _table("合成考卷用表（非真實量測）", (40.0, 80.0, 1000.0), (30.0, 40.0, 50.0), (-3.0, -1.0, 0.5), Assembly.model_validate(
    {"kind": "assembly", "layers": [{"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": 0.05,
                                     "flow_resistivity_pa_s_m2": 16000.0}], "backing": "rigid"}))


def _measured_floor(root: Path, mount: Mount, floor: Record, physics_identity: str = "phys-v1:" + "0" * 64) -> Path:
    """公開小房，地板換成 ``floor``：``x0@a`` 貼棉起跑，地板不貼、但准換成棉；其餘的片固定。"""
    document = scheme_document(bare=True)
    cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])["floor"] = [{"area": "whole_wall", "material": floor}]
    root.mkdir()
    return case.staged_house(root, {"x0@a": GAP50, "floor": None}, {"x0@a": (WOOL,), "floor": ("none", WOOL)}, document=document,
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
    assert _cells(scheme)["floor"].material == table and _cells(scheme)["x0@a"].material.kind == ("assembly" if mount == "rigid" else "mounted_on_wall")
    axis = tuple(plan.six.fem_frequencies_hz.tolist())
    searched = dict(zip(plan.setup.room.names, kept_impedance_rows(plan.designs, axis, air=plan.air, ranges=plan.ranges), strict=True))
    row = next(value for key, value in searched.items() if key in (Wall.FLOOR, (Wall.FLOOR, "")))
    formal_row, _ = normal_impedance(_cells(scheme)["floor"].material, axis, density_kg_m3=1.2, sound_speed_m_s=343.0)
    assert row is not None and row.tolist() == list(cast(tuple[complex, ...], formal_row))
    for point in table.points[:2]:
        assert row[axis.index(point.frequency_hz)] == complex(point.real_pa_s_m, point.imag_pa_s_m)


def test_a_lining_already_on_a_measured_wall_is_not_a_bare_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """地板本來就在實測牆上貼好了棉：剛背安裝照樣開得成、匯出原樣交回；要再貼一層在它上面的才拒收，講明是已經貼著材料。"""
    mounted = MountedOnWall(layers=Assembly.model_validate(FLOOR_TABLE["base_assembly"]).layers, wall=MeasuredImpedance.model_validate(FLOOR_TABLE))
    floor = cast(Record, mounted.model_dump(mode="json"))
    folder = case.searched_house(_measured_floor(tmp_path / "rigid", "rigid", floor), {"floor->glass_wool_48k": 5.0})
    assert _cells(direct_start.final_schemes(folder).chosen)["floor"].material == mounted
    staging = _measured_floor(tmp_path / "mounted", "on_wall", floor)
    with case.hand_engine(lambda project: case.house_problem(project, {}), worker):
        assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    assert "這裡已經貼著材料，不能再貼一層" in capsys.readouterr().err
