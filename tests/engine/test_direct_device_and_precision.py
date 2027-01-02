"""直解用什麼裝置算、單精度差多少（#2216）：開算前照規定表比對、卡號不進搜尋身分、四路材料阻抗真的走單精度，

以及兩把必留尺的植錯題：完整解逐頻 0.224 dB 與六類搜尋目標 0.001。尺一律讀登記簿。全部在處理器上跑，
顯卡分解器是真算單精度的替身；真顯卡上的數字在 ``slow_direct_*_gpu.py``。
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, NoReturn, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from aosr import runtime
from aosr.config import compute_devices
from aosr.config.construction_environment import construction_environment
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.full_solve import load_full_solve_settings
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli, gpu_cards
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient.descent import baseline_theta, design_bounds, objective_reading, snap_to_specs
from aosr.gradient.direct_objective import DirectObjective, DirectScore, FourRoutes, MaterialState
from aosr.gradient.gpu import PrecisionComparison, require_precision, six_category_precision_comparison
from aosr.gradient.impedance_angles import (
    ImpedanceParts, angle_impedance, design_materials, four_route_impedances, route_evaluator,
)
from aosr.gradient.six_category_gpu import score_array_names
from aosr.gradient.start_config import designs_for
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials.construction_diff import ConstructionTemplate, build_template, surface_impedance_from_parameters
from aosr.materials.construction_models import Assembly, SurfaceMaterial
from aosr.physics.fem_helmholtz import assemble_helmholtz_system
from aosr.physics.fem_sweep import GpuSweep, relative_residual
from aosr.reporting.scheme import Scheme
from aosr.scoring import _six_category_build
from aosr.scoring.six_category_jax import SixCategoryConstants, constant_absorption_mask
from tests.engine import _direct_engine_cases as case
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine._direct_search_case import one_plan, written_project
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._full_operator_cases import WALLS, _operators
from tests.engine._old_job_case import nothing_written
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value

type Complex = NDArray[np.complex128]

FREQUENCY_RULER = "fem_reduced_holdout_frequency_db"
SIX_RULER = "six_category_search_gpu_single_vs_cpu_double"
RESIDUAL = load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual
VISIBLE, ORDER = "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"
KINDS = ("normal", "kept")


@pytest.fixture(autouse=True)
def _double_precision() -> object:
    with case.doubles():
        yield


@pytest.fixture(scope="module", autouse=True)
def _one_plan() -> object:
    """手寫材料的計畫整支考卷只真的算一次。"""
    with one_plan():
        yield


# ---- 開算前照規定表比對 ----

def _command_line(arguments: Sequence[str]) -> int:
    """在這個行程裡跑一次命令列；手寫材料的計畫只真的算一次。"""
    with case.doubles(), one_plan():
        return cli.main(list(arguments))


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[case.Spawned]:
    return case.fake_worker(monkeypatch)


@pytest.fixture
def searched(tmp_path: Path) -> Path:
    """寫好專案檔、用處理器搜的資料夾。"""
    folder = tmp_path / "search"
    written_project(folder)
    return folder


def _allowed(monkeypatch: pytest.MonkeyPatch, cores: int) -> None:
    for module in (compute_devices, cli):
        monkeypatch.setattr(module, "allowed_cpu_cores", lambda: cores)


@pytest.mark.parametrize(("device", "cores", "said"), (
    ("gpu", 1, "實際：顯卡 1 張"), ("cpu", 6, "實際：處理器 6 核"), ("cpu", 9, "實際：處理器 6 核"), ("cpu", 1, "不准單核")))
def test_the_endpoint_check_uses_the_table(searched: Path, spawned: list[case.Spawned], monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str], device: str, cores: int, said: str) -> None:
    """算終點前拿實際裝置與機器准用的核數比規定表：合就印實際用什麼、再起計算行程；機器給得多也只用規定的六核。
    只剩單核就停，計算行程沒有起、資料夾一個位元都沒動。"""
    _allowed(monkeypatch, cores)
    if said == "不准單核":
        with nothing_written(searched):
            assert _command_line(["endpoint", str(searched), "--device", device, "--compute-check"]) == cli.EXIT_FAILED
        assert not spawned
    else:
        assert _command_line(["endpoint", str(searched), "--device", device, "--compute-check"]) == 0
        assert [item.arguments[1:] for item in spawned] == [["endpoint", "--device", device]]
    assert said in capsys.readouterr().err


def test_a_search_on_the_processor_reports_the_allowed_cores(tmp_path: Path, spawned: list[case.Spawned], monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    """處理器搜尋：機器准 16 核就照規定用 8 核，准 5 核就用 5 核，都照實印。"""
    for cores, used in ((16, 8), (5, 5)):
        _allowed(monkeypatch, cores)
        assert _command_line(case.start_arguments(tmp_path, "--compute-check")) == 0
        assert f"實際：處理器 {used} 核（1 行程 × {used} 緒；人選了退回處理器）" in capsys.readouterr().err
    assert len(spawned) == 2


def _forbidden(what: str) -> object:
    def refuse(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail(f"比對沒過就不准{what}")
    return refuse


def test_a_refused_start_stops_before_any_file_is_read(tmp_path: Path, spawned: list[case.Spawned], monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    """處理器搜尋、機器只准 1 核：讀設定、讀方案、建資料夾、起行程之前就停。"""
    from aosr.config import material_gradient

    arguments = case.start_arguments(tmp_path, "--compute-check")
    _allowed(monkeypatch, 1)
    monkeypatch.setattr(material_gradient, "load_material_gradient_settings", _forbidden("讀設定"))
    monkeypatch.setattr(cli, "_materials", _forbidden("讀方案與材料庫"))
    monkeypatch.setattr(cli, "_physics_now", _forbidden("量物理身分"))
    with case.doubles():
        assert cli.main(arguments) == cli.EXIT_FAILED
    assert re.search("第三階段搜材料.*不准單核", capsys.readouterr().err)
    assert not spawned and not (tmp_path / "root").exists()


def test_a_refused_resume_stops_before_the_lock_and_any_child(searched: Path, spawned: list[case.Spawned], monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    _allowed(monkeypatch, 1)
    monkeypatch.setattr(cli, "_locked", _forbidden("拿鎖"))
    with nothing_written(searched):
        assert _command_line(["resume", str(searched), "--compute-check"]) == cli.EXIT_FAILED
    assert "不准單核" in capsys.readouterr().err and not spawned


def test_the_compile_cache_of_the_page_reaches_the_worker(tmp_path: Path, spawned: list[case.Spawned], monkeypatch: pytest.MonkeyPatch) -> None:
    """網頁行程環境裡設的編譯快取位置要傳到計算行程；沒設就不替它開。"""
    name = runtime.COMPILATION_CACHE_DIR_VAR
    monkeypatch.delenv(name, raising=False)
    assert _command_line(case.start_arguments(tmp_path)) == 0
    monkeypatch.setenv(name, str(tmp_path / "compile"))
    assert _command_line(case.start_arguments(tmp_path)) == 0
    assert [item.env.get(name) for item in spawned] == [None, str(tmp_path / "compile")]


# ---- 哪一張卡 ----

@pytest.fixture
def two_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_cards, "card_numbers", lambda: (0, 1))
    for name in (VISIBLE, ORDER):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("two_cards")
def test_resume_runs_on_the_chosen_card(tmp_path: Path, spawned: list[case.Spawned]) -> None:
    """接續時指定 1 號卡，計算行程就只看得到 1 號卡；卡號不寫進資料夾。"""
    folder = tmp_path / "search"
    written_project(folder, device="gpu")
    before = (folder / "project.json").read_bytes()
    assert _command_line(["resume", str(folder), "--gpu-index", "1"]) == 0
    (seen,) = spawned
    assert seen.arguments == [str(folder), "resume"] and (seen.env[VISIBLE], seen.env[ORDER]) == ("1", "PCI_BUS_ID")
    assert seen.env["JAX_PLATFORMS"] == "cuda,cpu" and (folder / "project.json").read_bytes() == before


@pytest.mark.usefixtures("two_cards")
def test_resume_refuses_a_card_for_a_processor_search(searched: Path, spawned: list[case.Spawned], capsys: pytest.CaptureFixture[str]) -> None:
    with nothing_written(searched):
        assert _command_line(["resume", str(searched), "--gpu-index", "0"]) == cli.EXIT_FAILED
    assert "只有用顯卡算才給" in capsys.readouterr().err and not spawned


@pytest.mark.usefixtures("two_cards")
def test_the_card_number_stays_out_of_the_search_identity(tmp_path: Path, spawned: list[case.Spawned]) -> None:
    """同一組輸入用 0 號與 1 號卡各開一次：開跑請求逐位相同、裡面沒有卡號；同一份專案算出來的資料夾名也只有一個。"""
    from aosr.gradient.result_documents import DirectProject, direct_gradient_id

    for index in ("0", "1"):
        assert _command_line(case.start_arguments(tmp_path, "--device", "gpu", "--gpu-index", index)) == 0
    first, second = (item.files["start-request.json"] for item in spawned)
    assert first == second and b'"device": "gpu"' in first.replace(b'":"', b'": "')
    assert [item.env[VISIBLE] for item in spawned] == ["0", "1"]
    assert not any("card" in name or "gpu" in name for name in DirectProject.model_fields)
    names = {direct_gradient_id(written_project(tmp_path / "same", device="gpu")) for _ in range(2)}
    other = direct_gradient_id(written_project(tmp_path / "same", device="cpu"))
    assert len(names) == 1 and other not in names


# ---- 四路材料阻抗與六類評分：單精度對雙精度 ----

def _bits(routes: Sequence[object]) -> list[tuple[str, tuple[int, ...], bytes]]:
    return [(str(route.dtype), route.shape, route.tobytes()) for route in map(np.asarray, routes)]


@pytest.mark.parametrize("single", [True, False])
def test_patch_by_patch_is_the_whole_room_bit_for_bit(room: Room, single: bool) -> None:
    """逐片各編一支排起來，四路阻抗與反傳跟整房一支編譯的逐位相同；只要值的那一種末位也一樣（#2286）。換一面只多編那一面。"""
    from aosr.gradient.impedance_angles import PatchRoutes

    c, dtype = room.thin(), jnp.float32 if single else jnp.float64
    with case.doubles(), jax.default_matmul_precision("highest"):
        store = PatchRoutes(c, air=AIR, ranges=RANGES, single_precision=single)
        both = tuple(one if one.variables else other for one, other in zip(room.designs["normal"], room.designs["kept"], strict=True))
        for designs in (*room.designs.values(), both):
            whole = route_evaluator(four_route_impedances(designs, c, air=AIR, ranges=RANGES, single_precision=single), c)
            for theta in _points(designs, 2):
                answer, pull = whole(jnp.asarray(theta, dtype=dtype))
                weights = tuple(np.exp(1j * np.arange(z.size)).reshape(z.shape) / np.abs(np.asarray(z)).max() for z in answer)
                bare, nothing = store.of(designs)(theta, need=False)
                found, pullback = store.of(designs)(theta, need=True)
                assert nothing is None and pullback is not None and _bits(bare) == _bits(found) == _bits(answer)
                assert pullback(weights).tobytes() == pull(weights).tobytes() and np.any(pull(weights))
        # 三份配置裡 x0 與 xL 各有兩種設計，其餘四面從頭到尾同一種。
        assert store.trace_counts == {design.surface_id: 2 if design.surface_id in ("x0", "xL") else 1 for design in both}

class Room(NamedTuple):
    """公開小房（正式評分常數，頻軸較疏、晚期聲場每面切 2×2）：常數、評分入口、一份合成聲壓、空氣與兩種設計。

    ``normal`` 的 ``x0`` 貼可調樣板；``kept`` 的 ``x0`` 保留分層構造（棉＋空腔）、可調樣板在 ``xL``。"""

    constants: SixCategoryConstants
    objective: DirectObjective
    pressure: Complex
    designs: Mapping[str, tuple[SurfaceDesign, ...]]
    compiled: dict[tuple[str, bool], Callable[[jax.Array], tuple[Sequence[jax.Array], object]]]

    def routes(self, kind: str, theta: case.Vector, *, single: bool) -> tuple[NDArray[np.complexfloating], ...]:
        """這一點的四路阻抗；同一種設計與精度只編譯一次。"""
        if (kind, single) not in self.compiled:
            self.compiled[kind, single] = route_evaluator(
                four_route_impedances(self.designs[kind], self.constants, air=AIR, ranges=RANGES, single_precision=single), self.constants)
        with jax.default_matmul_precision("highest"):
            found = self.compiled[kind, single](jnp.asarray(theta, dtype=jnp.float32 if single else jnp.float64))[0]
        return tuple(np.asarray(route) for route in found)

    def thin(self) -> SixCategoryConstants:
        """只考材料怎麼算的那幾題：每條軸抽幾格、每片三個角。"""
        c, patches = self.constants, len(self.constants.patch_ids)
        return c._replace(fem_frequencies_hz=c.fem_frequencies_hz[::5], frequencies_hz=c.frequencies_hz[::20], union_frequencies_hz=c.union_frequencies_hz[::18],
                          angle_offsets=np.arange(patches + 1) * 3, angles_deg=np.tile([5.0, 40.0, 75.0], patches),
                          paris_angles_deg=np.asarray([0.0, 20.0, 45.0, 60.0, 78.0]))


AIR, RANGES = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)


@pytest.fixture(scope="module")
def room() -> Room:
    with case.doubles(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2):
        whole = six_cases.scheme_case("changed_wall")
        scheme = Scheme.model_validate(whole.model_copy(
            update={"scene": whole.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})}).model_dump())
        constants = six_cases.constants(scheme)
        kept: dict[Wall, SurfaceMaterial] = {wall: (scheme.scene.surface_zones_by_wall or {})[wall.wall_name()][0].material for wall in Wall.all()}
        assert isinstance(kept[Wall.X0], Assembly)
        designs = {name: designs_for(tuple(case.LINED[0] if wall.wall_name() == face else None for wall in Wall.all()), case.settings_with(), kept=kept)
                   for name, face in (("normal", "x0"), ("kept", "xL"))}
        objective = DirectObjective(constants, receivers=tuple(point.receiver_id for point in scheme.receiver_set.points))
        return Room(constants, objective, _pressure(constants), designs, {})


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


def _score(room: Room, designs: tuple[SurfaceDesign, ...], routes: Sequence[NDArray[np.complexfloating]]) -> DirectScore:
    """直解每一點的那一段：材料四路阻抗（照自己的精度）＋雙精度聲壓 → 六類。"""
    c = room.constants
    sweep = Sweep(tuple(c.fem_frequencies_hz.tolist()), tuple(str(name) for name in c.source_ids), room.objective._receivers, room.pressure)
    material = MaterialState(tuple(design.surface_id for design in designs), FourRoutes(*routes),
                             c.scattering_by_patch, np.asarray(constant_absorption_mask(design_materials(designs), c.union_frequencies_hz)))
    return room.objective.evaluate(sweep, material, need_derivative=False)


def _points(designs: tuple[SurfaceDesign, ...], count: int) -> list[case.Vector]:
    lower, upper = design_bounds(designs)
    start = np.asarray(snap_to_specs(baseline_theta(designs), designs).theta, dtype=np.float64)
    total = min(float(design.max_total_depth_m or np.inf) for design in designs if design.variables)
    found = [np.asarray(point) for point in np.random.default_rng(562).uniform(lower, upper, size=(8 * count, len(start))) if point.sum() <= total]
    return [start, *found[:count]]


def _comparison(theta: case.Vector, single: DirectScore, double: DirectScore) -> PrecisionComparison:
    def costs(score: DirectScore) -> tuple[float, ...]:
        return tuple(float(value) for value in score.aux.categories[:6])
    return six_category_precision_comparison(
        cpu_double=double.objective_total, gpu_single=single.objective_total, theta=tuple(theta.tolist()), cpu_product=double.product_total,
        gpu_product=single.product_total, cpu_categories=costs(double), gpu_categories=costs(single))


@pytest.mark.parametrize("kind", KINDS)
def test_single_precision_materials_keep_every_category_within_the_ruler(room: Room, kind: str) -> None:
    """同一份聲壓、起點加四個隨機點：材料走單精度與雙精度的六類與總分差都在 0.001 內，單精度那條的四路阻抗真的是 complex64；
    ``kept`` 是保留的原牆自己就是分層構造那一種。"""
    designs = room.designs[kind]
    assert any(isinstance(design.kept_material, Assembly) and design.material is None for design in designs) is (kind == "kept")
    ruler = contract_value(SIX_RULER)
    for theta in _points(designs, 4):
        single, double = (room.routes(kind, theta, single=precision) for precision in (True, False))
        assert {route.dtype for route in single} == {np.dtype(np.complex64)} and {route.dtype for route in double} == {np.dtype(np.complex128)}
        found = _comparison(theta, _score(room, designs, single), _score(room, designs, double))
        assert found.absolute_difference > 0.0 and max(found.absolute_difference, found.product_absolute_difference,
                                                       *found.category_absolute_differences) <= ruler, found
        require_precision(found)


def test_six_category_gpu_single_precision_mutant_beyond_tolerance_is_red(room: Room) -> None:
    """六類搜尋目標單精度對雙精度那把尺：正常的一對過；總分推到 (1−δ)·尺照過，推到 (1+δ)·尺、非數字、
    或真的把單精度那邊的四路阻抗弄錯一成都要拒跑。尺只從登記簿讀。"""
    ruler, designs = contract_value(SIX_RULER), room.designs["normal"]
    theta = _points(designs, 0)[0]
    single, double = (room.routes("normal", theta, single=precision) for precision in (True, False))
    reference = _score(room, designs, double)
    right = _comparison(theta, _score(room, designs, single), reference)
    assert right.absolute_difference <= ruler
    require_precision(right)

    def pushed(fraction: float) -> PrecisionComparison:
        moved = right.cpu_double + fraction * ruler
        return PrecisionComparison.model_validate(right.model_dump() | {"gpu_single": moved, "absolute_difference": abs(moved - right.cpu_double)})

    for sign in (1.0, -1.0):
        require_precision(pushed(sign * (1.0 - MUTANT_MARGIN)))
        with pytest.raises(ValueError, match="objective_total 絕對差"):
            require_precision(pushed(sign * (1.0 + MUTANT_MARGIN)))
    with pytest.raises(ValueError, match="gpu_single"):
        _comparison(theta, dataclasses.replace(reference, objective_total=math.nan), reference)
    wrong = _comparison(theta, _score(room, designs, [route * np.complex64(1.1) for route in single]), reference)
    assert wrong.absolute_difference > ruler
    with pytest.raises(ValueError, match="objective_total 絕對差"):
        require_precision(wrong)


def test_a_kept_assembly_is_computed_in_single_precision(room: Room) -> None:
    """保留的分層原牆在單精度那條要真的用 float32 重算、逐位等於單獨算那一面；不准拿雙精度算好的列降型充數。"""
    designs, c, seen = room.designs["kept"], room.thin(), []
    index = next(index for index, design in enumerate(designs) if design.surface_id == "x0")
    material = designs[index].kept_material
    assert isinstance(material, Assembly)

    def watched(material: SurfaceMaterial, template: ConstructionTemplate | None, parameters: dict[str, jax.Array], axis: jax.Array,
                angles: jax.Array | None, *, air: PhysicsConstants, outside: NDArray[np.bool_] | None = None,
                hits: NDArray[np.intp] | None = None) -> jax.Array:
        if not isinstance(material, Assembly) or angles is not None or axis.size != c.fem_frequencies_hz.size:
            return jnp.zeros(axis.shape if angles is None else (axis.size, angles.size), dtype=jnp.complex64)  # 這一題只看保留面的有限元素那一路
        value = angle_impedance(material, template, parameters, axis, angles, air=air, outside=outside, hits=hits)
        seen.append((str(axis.dtype), str(value.dtype)))
        return value

    axis = jnp.asarray(c.fem_frequencies_hz, dtype=jnp.float32)
    template = build_template(material, jnp.asarray(c.fem_frequencies_hz), air=AIR, ranges=RANGES, variables=())
    alone = surface_impedance_from_parameters(template, {}, axis, air=AIR)
    impedances = four_route_impedances(designs, c, air=AIR, ranges=RANGES, single_precision=True, parts=ImpedanceParts(angle=watched))
    row = impedances(jnp.asarray(baseline_theta(designs), dtype=jnp.float32), c)[0][index]
    assert seen == [("float32", "complex64")] and np.asarray(row).tobytes() == np.asarray(alone).tobytes()


ARITHMETIC = frozenset({
    "add", "subtract", "multiply", "divide", "remainder", "power", "exponential", "exponential-minus-one", "log", "log-plus-one", "sqrt", "rsqrt",
    "sine", "cosine", "tan", "tanh", "atan2", "abs", "negate", "sign", "maximum", "minimum", "clamp", "compare", "complex", "real", "imag", "dot",
    "convolution", "reduce", "cbrt", "ceil", "floor", "round-nearest-afz", "round-nearest-even", "logistic"})


def _arithmetic(text: str) -> list[tuple[str, str]]:
    """編譯後可執行程式裡的浮點算術：（型別, 那一行）。"""
    found = ((re.search(r"= (f32|f64|c64|c128)\[[^]]*\](?:\{[^}]*\})? ([\w-]+)\(", line), line.strip()) for line in text.splitlines())
    return [(match.group(1), line) for match, line in found if match is not None and match.group(2) in ARITHMETIC]


@pytest.mark.parametrize("kind", KINDS)
def test_the_four_routes_have_no_double_arithmetic(room: Room, kind: str) -> None:
    """單精度四路材料計算編譯之後，一個雙精度算術都沒有（偷偷升精度會吃掉顯卡的速度與記憶體）；雙精度那條當對照，掃得到。"""
    designs, c = room.designs[kind], room.thin()
    counts = {}
    for dtype in (jnp.float32, jnp.float64):
        impedances = four_route_impedances(designs, c, air=AIR, ranges=RANGES, single_precision=dtype is jnp.float32)
        text = jax.jit(impedances).lower(jnp.asarray(baseline_theta(designs), dtype=dtype)).compile().as_text()
        assert text is not None
        lines = _arithmetic(text)
        counts[dtype] = [line for kind_of, line in lines if kind_of in ("f64", "c128")]
        assert any(kind_of in ("f32", "c64") for kind_of, _ in lines) or dtype is jnp.float64
    assert counts[jnp.float32] == [] and counts[jnp.float64]


def test_large_constants_are_arguments_and_products_use_the_highest_precision(room: Room) -> None:
    """評分的大常數全部當執行時輸入（名單就是所有非純量浮點欄、都是雙精度），編譯圖裡沒有嵌著它們；矩陣乘法全用最高精度；
    換掉輸入的權重，分數就變。"""
    c, objective, designs = room.constants, room.objective, room.designs["normal"]
    wanted = tuple(name for name, value in zip(c._fields, c, strict=True) if value.ndim and value.dtype.kind in "fc")
    assert objective._names == score_array_names(c) == wanted
    assert {str(array.dtype) for array in objective._arrays} == {"float64", "complex128"}
    routes = room.routes("normal", baseline_theta(designs), single=False)
    material = MaterialState(tuple(design.surface_id for design in designs), FourRoutes(*routes), c.scattering_by_patch,
                             np.asarray(constant_absorption_mask(design_materials(designs), c.union_frequencies_hz)))
    values, mask, arrays = objective._material(material)
    numeric = tuple(jnp.asarray(value) for value in (*values, np.moveaxis(room.pressure, 0, 2)))
    with jax.default_matmul_precision("highest"):
        text = objective._value.lower(numeric, mask, arrays).as_text()
    shapes = [f"tensor<{'x'.join(str(size) for size in value.shape)}x{'complex<f64>' if value.dtype.kind == 'c' else 'f64'}>"
              for value in (c.form_factors, c.phase, c.response_tilt_smoothing, c.response_ripple_smoothing)]
    signature = text.split("func.func public @main", 1)[1].split("{\n", 1)[0]
    assert all(shape in signature for shape in shapes), shapes
    assert not [line for line in text.splitlines() if "stablehlo.constant" in line and any(shape in line for shape in shapes)]
    dots = [line for line in text.splitlines() if "stablehlo.dot_general" in line]
    assert dots and all("HIGHEST" in line and "DEFAULT" not in line for line in dots)
    changed = tuple(array * 2 if name == "category_weights" else array for name, array in zip(objective._names, arrays, strict=True))
    before, after = (float(objective._value(numeric, mask, found)[0]) for found in (arrays, changed))
    assert after == pytest.approx(2 * before) and before > 0.0


def test_a_single_precision_row_adds_up_in_the_ledger(room: Room, tmp_path: Path) -> None:
    """單精度材料算出來的六類（評分是雙精度）寫進直解帳本再讀回，分數恆等式過得了；評分若也只剩單精度就對不起來。"""
    designs, c = room.designs["normal"], room.constants
    snapped = snap_to_specs(baseline_theta(designs), designs)
    aux = _score(room, designs, room.routes("normal", snapped.theta, single=True)).aux
    reading, settings = objective_reading(aux), case.settings_with()
    header = case.main_header(designs, settings, {"score_constants": ledger.score_constants(c), "objective_fingerprint": ledger.objective_fingerprint(c)})
    row = ledger.snap_row(snapped, float(aux.objective_total), reading.screening_total, reading.components, 0.0, 0, breached=False, solve=case.NOTE)
    path = case.direct_folder(tmp_path) / "ledger.jsonl"
    ledger.write_ledger(path, header, (row,))
    assert ledger.read_ledger(path, expected_header=header)[1] == (row,)
    rounded = tuple(None if value is None else float(np.float32(value)) for value in row.components)
    with pytest.raises(ValueError):
        ledger.check_scores(ledger.score_constants(c), (row.model_copy(update={"components": rounded}),))


def _changed(name: str, value: np.ndarray) -> np.ndarray:
    """改一格的內容；空的、或只比形狀的欄位改成多一格。"""
    if value.size == 0:
        return np.zeros(tuple(max(size, 1) for size in value.shape), dtype=value.dtype)
    if name in ledger.DEVICE_DEPENDENT_FIELDS:
        return np.zeros((*value.shape[:-1], value.shape[-1] + 1), dtype=value.dtype)
    if value.dtype.kind == "b":
        return np.asarray(np.logical_not(value))
    if value.dtype.kind in "US":
        return np.asarray([f"{item}x" for item in value.ravel()]).reshape(value.shape)
    return np.asarray(value + np.asarray(1, dtype=value.dtype), dtype=value.dtype)


def test_every_scoring_constant_takes_part_in_the_fingerprint(room: Room) -> None:
    """六類評分常數逐一改一格：只有登記刻意不餵的那一欄（斜牆照哪面繼承散射，方案檔雜湊另守）指紋不變。"""
    c = room.constants
    plain = ledger.objective_fingerprint(c)
    assert plain == ledger.objective_fingerprint(c._replace(category_weights=c.category_weights.copy()))
    replaced = cast(Callable[..., SixCategoryConstants], c._replace)
    same = {name for name in c._fields if ledger.objective_fingerprint(replaced(**{name: _changed(name, np.asarray(getattr(c, name)))})) == plain}
    assert same == set(ledger.FINGERPRINT_SKIPPED_FIELDS)


# ---- 完整解：單精度分解加雙精度修正 ----

NEAR_A, NEAR_D = 2.0**-10, 1.0e-11
# 50 Hz 近共振的 2×2 系統：行列式只剩 NEAR_D；單精度把負載第二格的 NEAR_D 捨掉，初解的第二格就是 0。
NEAR_SYSTEM = csr_matrix(np.asarray([[-1.0, -NEAR_A], [-NEAR_A, -(NEAR_A**2 + NEAR_D)]], dtype=np.complex128))
NEAR_LOAD = np.asarray([1.0, NEAR_A + NEAR_D], dtype=np.complex128)
NEAR_SEAT = np.asarray([0.25, 0.75])


def _frequency_db(found: np.ndarray, reference: np.ndarray) -> float:
    """逐頻那把尺量的：每個座位的聲壓級差，取最大（非有限就是無限大）。"""
    level = np.abs(20.0 * np.log10(np.abs(found) / np.abs(reference)))
    return float(np.max(level)) if bool(np.all(np.isfinite(level))) else math.inf


def _refined(system: csr_matrix[np.complex128], loads: Sequence[Complex], frequency_hz: float) -> tuple[list[Complex], int]:
    sweep = GpuSweep(max_relative_residual=RESIDUAL, factor_factory=SingleFactor)
    try:
        return sweep.solve(system, loads, frequency_hz), sweep.refinement_steps[0]
    finally:
        sweep.close()


def _unrefined(system: csr_matrix[np.complex128], load: Complex) -> Complex:
    """只解一次、不修正的單精度答案。"""
    factor = SingleFactor(system.astype(np.complex64), load.astype(np.complex64))
    factor.factorize()
    return np.asarray(factor.solve(), dtype=np.complex128)


def test_the_first_single_precision_answer_is_refined_before_it_is_accepted() -> None:
    """近共振時單精度初解的殘差已在收解上限內，座位聲壓卻差十幾 dB；修一步後要回到逐頻尺內。"""
    exact = np.asarray(np.linalg.solve(NEAR_SYSTEM.toarray(), NEAR_LOAD))
    first = _unrefined(NEAR_SYSTEM, NEAR_LOAD)
    ruler = contract_value(FREQUENCY_RULER)
    assert relative_residual(NEAR_SYSTEM, first, NEAR_LOAD) <= RESIDUAL
    assert _frequency_db(first @ NEAR_SEAT, exact @ NEAR_SEAT) > 10.0 > ruler
    (found,), steps = _refined(NEAR_SYSTEM, [NEAR_LOAD], 50.0)
    assert steps >= 1 and _frequency_db(found @ NEAR_SEAT, exact @ NEAR_SEAT) <= ruler


def test_full_solve_frequency_ruler_mutant_beyond_tolerance_is_red() -> None:
    """完整解逐頻那把尺：小房間三個頻率、三組牆、每支喇叭每個座位，修正過的單精度解都在尺內；任一座位推到 (1−δ)·尺照過，
    推到 (1+δ)·尺、非數字、少了修正的近共振解、或一面牆的阻抗弄錯三成都要紅。尺只從登記簿讀。"""
    ruler, room = contract_value(FREQUENCY_RULER), _operators()
    seats = np.stack([room.receivers[name] for name in room.receivers])
    loads = [np.asarray(load, dtype=np.complex128) for load in room.sources.values()]

    def system(frequency: float, walls: Mapping[Wall, complex]) -> csr_matrix[np.complex128]:
        return assemble_helmholtz_system(room.p2, frequency_hz=frequency, wall_impedances=walls, density_kg_m3=room.density_kg_m3,
                                         sound_speed_m_s=room.sound_speed_m_s)

    for frequency, walls in zip((40.0, 63.0, 80.0), WALLS, strict=True):
        matrix = system(frequency, walls)
        solutions, steps = _refined(matrix, loads, frequency)
        found, exact = (np.stack([seats @ np.asarray(solution) for solution in each])
                        for each in (solutions, [spsolve(matrix.tocsc(), load) for load in loads]))
        assert steps >= 1 and _frequency_db(found, exact) <= ruler
        for index in np.ndindex(exact.shape):
            for fraction, holds in ((1.0 - MUTANT_MARGIN, True), (1.0 + MUTANT_MARGIN, False), (math.nan, False)):
                for sign in (1.0, -1.0):
                    pushed = exact.copy()
                    pushed[index] *= 10.0 ** (sign * fraction * ruler / 20.0)
                    assert (_frequency_db(pushed, exact) <= ruler) is holds, (index, fraction)
        damaged, _ = _refined(system(frequency, {**walls, Wall.X0: walls[Wall.X0] * 0.7}), loads, frequency)
        assert _frequency_db(np.stack([seats @ solution for solution in damaged]), exact) > ruler
    near = np.asarray(np.linalg.solve(NEAR_SYSTEM.toarray(), NEAR_LOAD)) @ NEAR_SEAT
    assert _frequency_db(_unrefined(NEAR_SYSTEM, NEAR_LOAD) @ NEAR_SEAT, near) > ruler


# ---- 六類那把尺的閘門：邊界、竄改、只讀自己那一把（原 test_six_category_gpu） ----


def test_six_category_precision_gate_and_tampered_difference() -> None:
    ruler = contract_value('six_category_search_gpu_single_vs_cpu_double')
    def comparison(delta: float) -> PrecisionComparison:
        return six_category_precision_comparison(cpu_double=0., gpu_single=delta, theta=(.05,),
            cpu_product=1., gpu_product=2., cpu_categories=(0.,)*6, gpu_categories=(1.,)*6)
    # product／六類的差只記錄，不參與閘門；J 的邊界是含等號。
    for delta in (0., ruler/2, ruler):
        item = comparison(delta)
        require_precision(item)
        assert item.contract == 'six_category_search_gpu_single_vs_cpu_double'
        assert item.absolute_difference == delta
        assert item.product_absolute_difference == 1. and item.category_absolute_differences == (1.,)*6
    for item in (comparison(ruler*2), comparison(ruler/2).model_copy(update={'absolute_difference':0.}),
                 comparison(0.).model_copy(update={'product_absolute_difference':0.}),
                 comparison(0.).model_copy(update={'category_absolute_differences':(0.,)*6})):
        with pytest.raises(ValueError):
            require_precision(item)


def test_six_category_gate_never_reads_legacy_db_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import gpu
    from aosr.config.precision_contracts import load_precision_contracts, default_precision_contracts_path
    registry = load_precision_contracts(default_precision_contracts_path())
    # 登記簿裡只留六類這一把：閘門改讀別把就會找不到鍵，不另訂數字。
    available = {gpu.SIX_CATEGORY_CONTRACT: registry[gpu.SIX_CATEGORY_CONTRACT]}
    monkeypatch.setattr(gpu,'load_precision_contracts',lambda path:available)
    gpu.require_precision(gpu.six_category_precision_comparison(cpu_double=0.,gpu_single=0.,theta=(),
        cpu_product=0.,gpu_product=0.,cpu_categories=(0.,)*6,gpu_categories=(0.,)*6))
