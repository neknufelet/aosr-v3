"""#2208 §5：前三道交接的固定樣本重播——幾何輸入、固定模型、求解結果進評分；加上每一種材料的薄層係數（M2）。

每一道只跑**收件那一側**，輸入與預期輸出都在 ``replay_contracts/`` 的檔裡（手算，或沒有注入搜尋聲壓的正式 04），不拿實作自己的輸出
當答案。換掉交件那一側的實作，這裡一個字都不必改；換掉收件那一側，這裡照跑就知道有沒有走樣。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
from aosr.geometry.shoebox import Point, Room, Wall
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._replay_samples import Record, changed, rejects, sample

if TYPE_CHECKING:
    from aosr.geometry.patch_keys import SlabRoomInput
    from aosr.gradient.direct_objective import MaterialState
    from aosr.gradient.direct_start import SearchPlan
    from aosr.physics.direct_api import FixedModel, SweepInput


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


# ---- 1 → 2.1：SlabRoomInput ----

def _cells(rows: list[list[object]]) -> tuple[ZoneCell, ...]:
    return tuple(ZoneCell(str(name), cast("tuple[float, float]", tuple(cast(list[float], u))), cast("tuple[float, float]", tuple(cast(list[float], v))))
                 for name, u, v in rows)


def _room_input(given: Record) -> SlabRoomInput:
    """樣本 → 標準輸入：房間殼照外層那一支翻譯，鍵、切面、單位照樣本寫的。"""
    from aosr.geometry.patch_keys import CornerWall, SlabMeshSettings, slab_room_input

    room = Room(*cast(list[float], given["room_m"]))
    frame, height, limits = PlanFrame("x0", room), room.Lz, PlanLimits(0.5, 1e-9)
    zones = {wall: _cells(rows) for wall, rows in cast("dict[str, list[list[object]]]", given["zones"]).items()}
    cut = cast("list[float] | None", given["corner_cut_m"])
    if cut is None:
        shell = zoned_room_shell(PlanWalls.rectangle(*frame.depth_width()), height, limits, frame, zones)
    else:
        none = CornerCut(0.0, 0.0)
        plan = PlanWalls(*frame.depth_width(), SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(*cut), none, none, none))
        shell = zoned_room_shell(plan, height, limits, frame, {}, corner_zones=zones)
    walls = {wall.wall_name(): wall for wall in Wall.all()}
    keys = tuple((walls.get(name) or CornerWall(name), zone) for name, zone in cast(list[list[str]], given["keys"]))
    cuts = {name: tuple(values) for name, values in cast(dict[str, list[float]], given["cuts_m"]).items()}
    points = {side: {name: Point(*values) for name, values in cast(dict[str, list[float]], given[side]).items()} for side in ("sources", "receivers")}
    build = cast("Callable[..., SlabRoomInput]", slab_room_input)
    return build(shell, source_version=given["source_version"], keys=keys, slabs={key: (cuts.get(key[1], ()), max(cuts.get(key[1], (0.0,)))) for key in keys},
                 **points, frequencies_hz=tuple(cast(list[float], given["frequencies_hz"])), mesh=SlabMeshSettings(**cast(dict[str, float], given["mesh"])),  # type: ignore[arg-type]  # expires=2027-12-31 reason=樣本檔的設定逐格由產品型別自己核，這裡刻意不先轉型
                 length_unit=given["length_unit"], frequency_unit=given["frequency_unit"])


@pytest.mark.parametrize("case", ("rectangle", "slanted"))
def test_room_input_reads_as_written(case: str) -> None:
    """鍵與次序、圖層、法向、切面都等於手寫的那一份；另開一次摘要相同。"""
    document = sample("room_input")
    given, wanted = (cast(dict[str, Record], document[side])[case] for side in ("input", "expected"))
    room = _room_input(given)
    assert room.version == document["version"]
    found = [[patch.key[0].wall_name(), patch.key[1], patch.layer] for patch in room.patches]
    assert found == [row[:3] for row in cast(list[list[object]], wanted["patches"])]
    for patch, row in zip(room.patches, cast(list[list[object]], wanted["patches"]), strict=True):
        assert patch.normal == pytest.approx(row[3], abs=1e-9)
        assert list(patch.cuts_m) == (cast(dict[str, list[float]], given["cuts_m"]).get(patch.key[1], []))
    assert list(room.fixed_layers) == wanted["fixed_layers"] and room.digest() == _room_input(given).digest()


@pytest.mark.parametrize(("case", "wall"), (("rectangle", "x0"), ("slanted", "front_left")))
def test_room_input_is_cut_into_the_hand_measured_solids(case: str, wall: str) -> None:
    """收件那一側（切網格）：兩層薄層、空氣的體積與兩區原牆的面積等於手算；切掉一個角的房間走同一支。"""
    from aosr.geometry.slab_room_mesh import build_slab_room_topology

    document = sample("room_input")
    hand = cast(Record, cast(dict[str, Record], document["expected"])[case]["mesh"])
    room = _room_input(cast(dict[str, Record], document["input"])[case])
    cut = build_slab_room_topology(room)
    assert cut.input_digest == room.digest()
    assert [(slab.zone_key, slab.slab_idx) for slab in cut.zone_slabs] == [(f"{wall}.a", 0), (f"{wall}.a", 1)]
    corners = cut.mesh.nodes[cut.mesh.tetrahedra]
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    cavity, wool, air = (float(volumes[cut.tetrahedron_domain == index].sum()) for index in (0, 1, -1))
    assert (cavity, wool, air) == pytest.approx([hand["cavity_m3"], hand["wool_m3"], hand["air_m3"]], rel=1e-9)
    layers = {zone: layer for layer, zone in cut.layer_keys}
    assert [cut.mesh.layer_area_m2(layers[f"{wall}.{zone}"]) for zone in ("a", "b")] == pytest.approx([hand["wall_a_m2"], hand["wall_b_m2"]], rel=1e-9)


@pytest.mark.parametrize(("name", "item"), rejects("room_input"), ids=[name for name, _ in rejects("room_input")])
def test_room_input_refuses_every_written_counterexample(name: str, item: Record) -> None:
    given = cast(Record, cast(Record, sample("room_input")["input"])["rectangle"])
    _room_input(given)
    with pytest.raises(ValueError, match=str(item["says"])):
        _room_input(cast(Record, changed(given, cast("list[str | int]", item["at"]), item["value"])))


# ---- 外層材料 → 2.2：每一種貼材的係數 ----

def _layer_rows(material: object, variables: list[str]) -> tuple[tuple[str, ...], NDArray[np.complex128]]:
    """樣本的一種材料 → 每個係數一欄；鍵與次序照樣本寫的那幾片。"""
    from pydantic import TypeAdapter

    from aosr.config.construction_environment import construction_environment
    from aosr.materials.construction_models import SurfaceMaterial
    from aosr.materials.slab_coefficients import SlabCoefficients, SlabDesign, SlabLayout

    given, wanted = (cast(Record, sample("layer_rows")[side]) for side in ("input", "expected"))
    air, ranges = construction_environment(density_kg_m3=cast(float, given["density_kg_m3"]), sound_speed_m_s=cast(float, given["sound_speed_m_s"]))
    keys = tuple(next(iter(cast("dict[str, Record]", wanted["rows"]).values())))
    parsed = cast("TypeAdapter[SurfaceMaterial]", TypeAdapter(SurfaceMaterial)).validate_python(material)
    found = SlabCoefficients(
        SlabLayout(cuts_m={"x0.a": tuple(cast("list[float]", given["cuts_m"]))}, coefficient_keys=keys),
        {"x0.a": SlabDesign(material=parsed, name="樣本", variables=tuple(variables))},
        tuple(cast("list[float]", given["frequencies_hz"])), air=air, ranges=ranges).evaluate(())
    return found.coefficient_keys, found.coefficients


@pytest.mark.parametrize("name", cast(Record, cast(Record, sample("layer_rows")["input"])["materials"]))
def test_layer_rows_match_what_the_formal_stage_four_uses(name: str) -> None:
    """棉、空腔、布、薄板、沖孔、開槽、微孔板與沒貼的牆：每一片的每一個係數等於主線正式 04 那一套材料列。"""
    material = cast(Record, cast(Record, sample("layer_rows")["input"])["materials"])[name]
    keys, found = _layer_rows(material, [])
    wanted = cast("dict[str, dict[str, list[list[float]]]]", cast(Record, sample("layer_rows")["expected"])["rows"])[name]
    assert keys == tuple(wanted)
    for column, (key, pairs) in enumerate(wanted.items()):
        values = np.array([complex(*pair) for pair in pairs])
        assert np.max(np.abs(found[:, column] - values)) <= 1e-12 * np.max(np.abs(values)), key


@pytest.mark.parametrize(("name", "item"), rejects("layer_rows"), ids=lambda value: value if isinstance(value, str) else "")
def test_layer_rows_refuse_every_written_counterexample(name: str, item: Record) -> None:
    with pytest.raises(ValueError, match=str(item["says"])):
        _layer_rows(item["material"], cast("list[str]", item["variables"]))


# ---- 2.1 → 2.2：FixedModel ----

def _hand_model(given: Record) -> FixedModel:
    from aosr.physics.direct_api import BasisMatrix, build_fixed_model
    from aosr.physics.fem_slabs import CoefficientKind

    named = {side: cast(dict[str, list[float]], given[side]) for side in ("loads", "samples")}
    return build_fixed_model(
        input_digest=str(given["input_digest"]), mesh_points=np.vstack([np.zeros((1, 3)), np.eye(3)]),
        mesh_cells=np.array([[0, 1, 2, 3]], dtype=np.int64), dof_points=np.zeros((2, 3)),
        stiffness=csr_matrix(np.asarray(given["stiffness"])), mass=csr_matrix(np.asarray(given["mass"])),
        bases=[BasisMatrix(str(key), CoefficientKind(str(kind)), csr_matrix(np.asarray(matrix))) for key, kind, matrix in cast(list[list[object]], given["bases"])],
        loads={name: np.asarray(row, dtype=np.complex128) for name, row in named["loads"].items()},
        samples={name: np.asarray(row, dtype=np.float64) for name, row in named["samples"].items()},
        sound_speed_m_s=cast(float, given["sound_speed_m_s"]), density_kg_m3=cast(float, given["density_kg_m3"]))


def _hand_scales(given: Record) -> list[complex]:
    """導納那一項每一頻的倍率 iω·密度。"""
    return [2j * math.pi * frequency * cast(float, given["density_kg_m3"]) for frequency in cast(list[float], given["frequencies_hz"])]


def _hand_request(fixed: FixedModel, given: Record, model_id: str) -> SweepInput:
    """係數讓每一頻的矩陣都是手算那一個。"""
    from aosr.physics.direct_api import BackendSettings, SolverBackend, SweepInput

    coefficients = np.array([[1j / scale, 1 - 1j, 1.0] for scale in _hand_scales(given)], dtype=np.complex128)
    return SweepInput(
        model_id=model_id, frequencies_hz=tuple(cast(list[float], given["frequencies_hz"])), frequency_unit="Hz", sources=fixed.source_keys,
        receivers=fixed.receiver_keys, coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units,
        coefficients=coefficients, need_derivative=True,
        backend=BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=1e-9, cpu_threads=1))


def test_fixed_model_solves_to_the_hand_answer() -> None:
    """聲壓與對第一個對角的導數都是手算式；頻率不同、矩陣相同，導數只差自己的倍率。"""
    from aosr.physics.direct_api import DirectSolver

    document = sample("fixed_model")
    given, wanted = cast(Record, document["input"]), cast(Record, document["expected"])
    fixed = _hand_model(given)
    assert fixed.version == document["version"]
    with DirectSolver() as solver:
        found = solver.solve(_hand_request(fixed, given, solver.open_model(fixed)))
    pressures = cast(dict[str, list[float]], wanted["pressure_S0"])
    slope = complex(*cast(list[float], wanted["d_first_diagonal"]))
    assert found.dp_dc is not None and found.sources == ("S0", "S1") and found.receivers == ("P0", "P1")
    for row, scale in enumerate(_hand_scales(given)):
        assert list(found.pressure[row, 0]) == [pytest.approx(complex(*pressures[seat]), rel=1e-14) for seat in ("P0", "P1")]
        assert complex(found.dp_dc[row, 0, 0, 0]) == pytest.approx(scale * slope, rel=1e-14)


CHILD = """
import sys
from pathlib import Path
from aosr.physics.direct_api import DirectSolver, load_fixed_model
model = load_fixed_model(Path(sys.argv[1]))
with DirectSolver() as solver:
    print(model.digest, solver.open_model(model), solver.open_model(model))
"""


def test_fixed_model_keeps_its_digest_across_processes_and_gets_new_identities(tmp_path: Path) -> None:
    """換一個行程重建：摘要逐字等於檔裡那一個；每開一次一個新識別；關掉之後舊識別不能用。"""
    from aosr.physics.direct_api import DirectSolver, UnknownModelError, save_fixed_model

    document = sample("fixed_model")
    given = cast(Record, document["input"])
    fixed = _hand_model(given)
    save_fixed_model(fixed, tmp_path / "model")
    environment = {**forward_cpu_pins(runtime.child_process_env(threads=1)), "PYTHONHASHSEED": "11"}
    done = subprocess.run([sys.executable, "-B", "-c", CHILD, str(tmp_path / "model")], capture_output=True, text=True, cwd=tmp_path,
                          env=environment, timeout=120)
    assert done.returncode == 0, done.stderr
    digest, first, second = done.stdout.split()
    assert digest == fixed.digest == cast(Record, document["expected"])["digest"]
    with DirectSolver() as solver:
        opened = solver.open_model(fixed)
        assert len({first, second, opened}) == 3
        solver.solve(_hand_request(fixed, given, opened))
        solver.close_model(opened)
        with pytest.raises(UnknownModelError):
            solver.solve(_hand_request(fixed, given, opened))


def _spoil(directory: Path, item: Record) -> None:
    """照樣本寫的那一種壞法弄壞存檔；除了「沒重算摘要」那一種，其餘都把摘要重封好，靠的就不是雜湊。"""
    from tests.engine.test_fem_adjoint import _reseal

    if item.get("truncate"):
        path = directory / "arrays.npz"
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
        return
    if axis := item.get("reorder"):
        path = directory / "manifest.json"
        document = json.loads(path.read_bytes())
        document["content"]["axes"][axis].reverse()
        path.write_text(json.dumps(document), encoding="utf-8")
        return

    def change(arrays: dict[str, NDArray[np.generic]], content: dict[str, object]) -> None:
        if "at" in item:
            content["version"] = item["value"]
        for name in cast(list[str], item.get("swap", [])):
            arrays[name] = arrays[name].copy()
            arrays[name][[0, 1]] = arrays[name][[1, 0]]
        if short := item.get("shorten"):
            arrays[str(short)] = arrays[str(short)][:-1]
    _reseal(directory, change)


@pytest.mark.parametrize(("name", "item"), rejects("fixed_model"), ids=[name for name, _ in rejects("fixed_model")])
def test_fixed_model_refuses_every_written_counterexample(tmp_path: Path, name: str, item: Record) -> None:
    from aosr.physics.direct_api import FixedModelError, load_fixed_model, save_fixed_model

    save_fixed_model(_hand_model(cast(Record, sample("fixed_model")["input"])), tmp_path / "model")
    load_fixed_model(tmp_path / "model")
    _spoil(tmp_path / "model", item)
    with pytest.raises(FixedModelError, match=str(item["says"])):
        load_fixed_model(tmp_path / "model")


# ---- 2.2 → 3.1：SweepResult ----

SIGMA = 16000.0
CATEGORIES = {"timbre_balance": 0, "listening_area_stability": 1, "reflections_and_echo": 2, "reverberation": 3, "channel_matching": 4,
              "low_frequency_response": 5}


@pytest.fixture(scope="module")
def plan() -> SearchPlan:
    """同一間公開小房的評分常數與材料那一側；不切網格、不求解。"""
    from aosr.gradient import direct_start
    from aosr.reporting.scheme import Scheme
    from tests.engine._direct_case import scheme_document
    from tests.engine._direct_search_case import hand_request, one_plan

    with jax.enable_x64(), one_plan():
        scheme = Scheme.model_validate(scheme_document(bare=True))
        return direct_start.search_plan(scheme, hand_request(Path("scheme.json"), scheme.purpose), source_version="replay")


def _material(plan: SearchPlan) -> MaterialState:
    from aosr.gradient.direct_objective import FourRoutes, MaterialState
    from aosr.gradient.impedance_angles import design_materials, design_scattering, four_route_impedances, route_evaluator
    from aosr.scoring.six_category_jax import constant_absorption_mask

    room = plan.setup.room
    routes, _ = route_evaluator(four_route_impedances(plan.designs, plan.six, air=plan.air, ranges=plan.ranges), plan.six)(
        jax.numpy.asarray([0.05, 0.05, SIGMA]))
    scattered = design_scattering(plan.designs, plan.six, scattering_by_wall=room.scheme.scene.scattering_by_wall)
    return MaterialState(tuple(room.names.values()), FourRoutes(*routes), np.asarray(scattered.scattering_by_patch, dtype=np.float64),
                         np.asarray(constant_absorption_mask(design_materials(plan.designs), plan.six.union_frequencies_hz)))


def _sweep(given: Record, *, move: float = 0.0, slope: bool = True) -> SimpleNamespace:
    """樣本那一份聲壓包成求解結果的欄位；``move`` 沿導數樣本的方向挪一點，``slope`` 帶那個方向當導數。"""
    pressure = np.asarray(given["pressure"], dtype=np.float64) @ np.array([1.0, 1.0j])
    sources, receivers = (cast(list[str], given[side]) for side in ("sources", "receivers"))
    order = np.arange(len(sources))[:, None] + np.arange(len(receivers))[None, :]
    along = pressure * (0.3 + 0.4j) * (1.0 + order)
    return SimpleNamespace(version=sample("sweep_result")["version"], model_id="replay", model_digest="replay", frequencies_hz=tuple(cast(list[float], given["frequencies_hz"])),
                           sources=tuple(sources), receivers=tuple(receivers), coefficient_keys=("along",), pressure=pressure + move * along,
                           dp_dc=along[..., None] if slope else None, computed_coefficients=np.ones(1, dtype=np.bool_) if slope else None)


def _slope(plan: SearchPlan, sweep: SimpleNamespace) -> float:
    """分數沿那個方向的斜率：係數對參數的導數是 1，阻抗那一路不動。"""
    from aosr.gradient.direct_objective import DirectObjective, ParameterMap

    score = DirectObjective(plan.six, receivers=sweep.receivers).evaluate(sweep, _material(plan), need_derivative=True)
    assert score.partials is not None
    ones = np.ones((len(sweep.frequencies_hz), 1, 1), dtype=np.complex128)
    return float(score.partials.gradient(ParameterMap(sweep.frequencies_hz, ("along",), ("t",), ones, lambda partials: np.zeros(1))).total[0])


def test_sweep_result_scores_like_the_formal_stage_four(plan: SearchPlan) -> None:
    """正式 04 自己解的那一份聲壓交進評分：六類與總分等於 04 報告的數字。"""
    from aosr.gradient.direct_objective import DirectObjective

    document = sample("sweep_result")
    given, wanted = cast(Record, document["input"]), cast(Record, document["expected"])
    sweep = _sweep(given)
    assert sweep.pressure.shape == (188, 2, 7) and np.abs(sweep.pressure.imag).min() > 0.0  # 三軸長度都不同、虛部都不是零
    score = DirectObjective(plan.six, receivers=sweep.receivers).evaluate(sweep, _material(plan), need_derivative=False)
    costs = cast(dict[str, float], wanted["costs"])
    assert {name: float(score.aux.categories[index]) for name, index in CATEGORIES.items()} == pytest.approx(costs, abs=1e-9)
    assert score.estimable and score.partials is None and score.product_total == pytest.approx(cast(float, wanted["total"]), abs=1e-9)


def _difference(plan: SearchPlan, given: Record) -> float:
    from aosr.gradient.direct_objective import DirectObjective

    step, material = 1e-5, _material(plan)
    objective = DirectObjective(plan.six, receivers=tuple(cast(list[str], given["receivers"])))
    high, low = (objective.evaluate(_sweep(given, move=sign * step), material, need_derivative=False).objective_total for sign in (1.0, -1.0))
    return (high - low) / (2.0 * step)


def test_sweep_result_slope_matches_a_difference_of_the_same_pressure(plan: SearchPlan) -> None:
    given = cast(Record, sample("sweep_result")["input"])
    assert _slope(plan, _sweep(given)) == pytest.approx(_difference(plan, given), rel=1e-6)


@pytest.mark.parametrize(("name", "item"), rejects("sweep_result"), ids=[name for name, _ in rejects("sweep_result")])
def test_sweep_result_refuses_every_written_counterexample(plan: SearchPlan, name: str, item: Record) -> None:
    """同長反序、漏頻、兩軸對調、只求值卻要梯度一律拒收；導數取了共軛的，形狀全對，靠數字抓得到。"""
    from aosr.gradient.direct_objective import DirectInputError

    given, change = cast(Record, sample("sweep_result")["input"]), item["change"]
    sweep = _sweep(given, slope=change != "value_only")
    if change == "conjugate":
        sweep.dp_dc = sweep.dp_dc.conj()
        assert _slope(plan, sweep) != pytest.approx(_difference(plan, given), rel=1e-3)
        return
    if change == "reverse":
        sweep.frequencies_hz = sweep.frequencies_hz[::-1]
    elif change == "drop":
        sweep.frequencies_hz, sweep.pressure, sweep.dp_dc = sweep.frequencies_hz[1:], sweep.pressure[1:], sweep.dp_dc[1:]
    elif change == "swap":
        sweep.pressure, sweep.dp_dc = sweep.pressure.transpose(0, 2, 1), sweep.dp_dc.transpose(0, 2, 1, 3)
    with pytest.raises(DirectInputError, match=str(item["says"])):
        _slope(plan, sweep)
