"""直解的固定模型快取、可達材料與開跑前六項檢查（#2208 B3）：純 CPU、公開合成小房，不碰替身與顯卡。

房間是公開考卷那一間 4.5×3.5×2.6 m（x0 分 b、a 兩區），網格與矩陣由這支檔自己切、自己組；第 4 項的「顯卡」是真算
complex64 的假分解器，第 5 項的「顯卡鏈」是在處理器上跑的單精度鏈。**這些只證明接線與拒收，真 RTX 3060 的數字要在本機補量。**

新檔在每一題裡面才匯入：還沒有這三支檔的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import ast
import dataclasses
import errno
import fcntl
import itertools
import json
import math
import multiprocessing
import os
import re
import shutil
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from aosr.config.construction_environment import construction_environment
from aosr.config.construction_presets import load_construction_presets
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.geometry.patch_keys import SlabMeshSettings, SlabRoomInput, surface_id
from aosr.geometry.slab_room_mesh import SlabMeshRules, slab_build_digest
from aosr.gradient.surface_design import designs_from_presets
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import (
    AirLayer, ConstantImpedance, FabricLayer, MicroPerforatedLayer, MountedOnWall, PorousLayer, SurfaceMaterial,
)
from aosr.materials.search_library import SearchMaterials
from aosr.physics import fem_sweep
from aosr.physics.direct_api import (
    BackendSettings, BasisMatrix, CoefficientKind, DirectSolver, FixedModel, SolverBackend, SweepInput, SweepResult,
    build_fixed_model, load_fixed_model, save_fixed_model,
)
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.reporting.scheme_coordinates import scheme_patch_keys, scheme_points, scheme_slab_room
from aosr.scoring import _six_category_build
from tests.engine import _six_category_jax_cases as cases
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._precision_contracts import CONTRACTS, contract_value

if TYPE_CHECKING:
    from aosr.gradient.direct_cache import CacheKey, ManagedRoot
    from aosr.gradient.direct_checks import ScoreReading, SharedScoreInput, SizeSlopes, StartCheck, StartJob, StartReport
    from aosr.gradient.direct_reach import MaterialReach, ReachablePoint

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]
SOURCE = Path(__file__).resolve().parents[2] / "src"
LIMIT = load_reduced_model_settings(config_path("fem_reduced.toml")).full_solve_max_relative_residual
TARGET = contract_value("fem_gpu_refinement_target")
PRESSURE_RULER = "stage_three_direct_gpu_pressure_vs_cpu"
GRADIENT_RULER = "stage_three_direct_gpu_gradient_vs_cpu"
TWO_POWER = contract_value(PRESSURE_RULER)  # 兩把尺同一個值，一律讀登記簿
PROGRAM = "calc-v1:" + "a" * 64
FAMILY = "glass_wool_48k"
CAP = 0.3
LINED = "x0@b"
WOOL, CAVITY = "x 起點牆（b 區）的棉厚", "x 起點牆（b 區）的空腔"  # 這一場能調的兩個尺寸，錯了要這樣點名
SEAM, SEAM_KEY = 4, "between:x0.a|x0.b:0"  # 最後一組牆面掛接縫那種鍵名：材料導數裡誰都動不到它
RULES = SlabMeshRules()
CPU = BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=LIMIT, cpu_threads=1)


# ---- 公開小房：方案、網格、固定模型 ----

def _scheme() -> Scheme:
    base = cases.scheme_case("zoned")
    return Scheme.model_validate(base.model_copy(update={"scene": base.scene.model_copy(
        update={"low_frequency_axis": LowFrequencyAxis.SEARCH})}).model_dump())


def _kept(scheme: Scheme) -> dict[str, SurfaceMaterial]:
    """方案原本每一片的牆（正式入口由 ``solver_inputs`` 建好交進來）。"""
    found: dict[str, SurfaceMaterial] = {}
    for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items():
        for zone in zones:
            found[f"{wall}@{zone.id}" if isinstance(zone, RectangleZone) else wall] = zone.material
    return found


def _grid(scheme: Scheme) -> tuple[Real, NDArray[np.int64]]:
    """長方格切成六個四面體；x0 前面 0.3 m 是貼材的最大深度，y 剛好切在兩區的界線。"""
    room = scheme.scene.room_m
    lines = ((0.0, CAP, 1.6, 3.05, room.Lx), (0.0, room.Ly / 3, 2 * room.Ly / 3, room.Ly), (0.0, 1.3, room.Lz))
    points = np.array(list(itertools.product(*lines)), dtype=np.float64)
    shape = tuple(len(line) for line in lines)
    cells = []
    for corner in np.ndindex(*(count - 1 for count in shape)):
        for order in itertools.permutations(range(3)):
            path, here = [corner], list(corner)
            for axis in order:
                here[axis] += 1
                path.append(cast(tuple[int, int, int], tuple(here)))
            cell = [int(np.ravel_multi_index(node, shape)) for node in path]
            edges = points[cell[1:]] - points[cell[0]]
            cells.append(cell if np.linalg.det(edges) > 0 else [cell[0], cell[1], cell[3], cell[2]])
    return points, np.array(cells, dtype=np.int64)


def _sum(size: int, blocks: list[tuple[list[int], Real]]) -> csr_matrix[np.float64]:
    rows = np.concatenate([np.repeat(nodes, len(nodes)) for nodes, _ in blocks])
    columns = np.concatenate([np.tile(nodes, len(nodes)) for nodes, _ in blocks])
    return csr_matrix(coo_matrix((np.concatenate([block.ravel() for _, block in blocks]), (rows, columns)), shape=(size, size)))


def _weights(points: Real, cells: NDArray[np.int64], place: tuple[float, float, float]) -> Real:
    for cell in cells:
        corners = np.vstack([points[cell].T, np.ones(4)])
        share = np.linalg.solve(corners, np.array([*place, 1.0]))
        if share.min() > -1e-12:
            row = np.zeros(len(points))
            row[cell] = share
            return row
    raise AssertionError(f"{place} 不在網格裡")


def _model(room: SlabRoomInput, scheme: Scheme, *, points: Real | None = None, cells: NDArray[np.int64] | None = None) -> FixedModel:
    """一階四面體：整間房的剛度與質量、x0 分區 b 那一塊的法向／切向／質量，與兩組牆面。"""
    own_points, own_cells = _grid(scheme)
    size = len(own_points)
    whole: dict[str, list[tuple[list[int], Real]]] = {name: [] for name in ("K", "M", "normal", "tangent", "mass", "b", "rest")}
    split = 2 * scheme.scene.room_m.Ly / 3
    for cell in own_cells:
        corners, nodes = own_points[cell], cell.tolist()
        slopes = np.linalg.inv(np.column_stack([np.ones(4), corners]))[1:]
        volume = np.linalg.det(corners[1:] - corners[0]) / 6.0
        normal = volume * np.outer(slopes[0], slopes[0])
        tangent = volume * (np.outer(slopes[1], slopes[1]) + np.outer(slopes[2], slopes[2]))
        mass = volume / 20.0 * (np.ones((4, 4)) + np.eye(4))
        whole["K"].append((nodes, normal + tangent))
        whole["M"].append((nodes, mass))
        middle = corners.mean(axis=0)
        if middle[0] < CAP and middle[1] > split:
            for name, block in (("normal", normal), ("tangent", tangent), ("mass", mass)):
                whole[name].append((nodes, block))
        for face in itertools.combinations(range(4), 3):
            flat = corners[list(face)]
            axis = next((i for i in range(3) if np.ptp(flat[:, i]) == 0 and flat[0, i] in (0.0, own_points[:, i].max())), None)
            if axis is not None:
                area = float(np.linalg.norm(np.cross(flat[1] - flat[0], flat[2] - flat[0]))) / 2.0
                lined = axis == 0 and flat[0, 0] == 0.0 and flat[:, 1].mean() > split
                whole["b" if lined else "rest"].append(([nodes[i] for i in face], area / 12.0 * (np.ones((3, 3)) + np.eye(3))))
    kinds = {"normal": CoefficientKind.STIFFNESS, "tangent": CoefficientKind.STIFFNESS, "mass": CoefficientKind.MASS,
             "b": CoefficientKind.ADMITTANCE, "rest": CoefficientKind.ADMITTANCE}
    return build_fixed_model(
        input_digest=slab_build_digest(room, RULES), mesh_points=own_points if points is None else points,
        mesh_cells=own_cells if cells is None else cells, dof_points=own_points,
        stiffness=_sum(size, whole["K"]), mass=_sum(size, whole["M"]),
        bases=[BasisMatrix(SEAM_KEY if name == "rest" else f"{LINED}/{name}", kind, _sum(size, whole[name])) for name, kind in kinds.items()],
        loads={name: _weights(own_points, own_cells, place.as_tuple()).astype(np.complex128) for name, place in room.sources},
        samples={name: _weights(own_points, own_cells, place.as_tuple()) for name, place in room.receivers},
        sound_speed_m_s=scheme.scene.sound_speed_m_s, density_kg_m3=scheme.scene.density_kg_m3)


def _mesh_settings(scheme: Scheme) -> SlabMeshSettings:
    return SlabMeshSettings(max_frequency_hz=400.0, elements_per_wavelength=6, sound_speed_m_s=scheme.scene.sound_speed_m_s,
                            random_seed=1, weld_m=1e-4)


def _materials() -> SearchMaterials:
    return SearchMaterials(load_material_gradient_settings(config_path("material_gradient.toml")),
                           load_construction_presets(config_path("construction_presets.toml")), ())


@dataclasses.dataclass(frozen=True, eq=False)
class World:
    """一間準備好開跑的房；``job`` 每一格都合格，壞例各換一格。"""

    scheme: Scheme
    kept: dict[str, SurfaceMaterial]
    room: SlabRoomInput
    model: FixedModel
    reach: MaterialReach
    job: StartJob

    def build(self) -> FixedModel:
        return self.model


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


@pytest.fixture(autouse=True)
def clean_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """直解要在沒登記過 04 顯卡分解器的行程裡跑；同一個考卷行程裡別題留下的登記不算數。"""
    for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
        monkeypatch.setattr(fem_sweep._GpuFactory, name, None)
    monkeypatch.setattr(fem_sweep._GpuFactory, "short_of_target", [])


def _coefficients(count: int) -> NDArray[np.complex128]:
    row = np.array([0.6 + 0.2j, 0.7 + 0.1j, 1.2 - 0.1j, 1 / 40000, 1 / 50000], dtype=np.complex128)
    return np.asarray(row[None, :] * (1.0 + 0.001 * np.arange(count))[:, None], dtype=np.complex128)


def _side(**sizes: dict[int, complex]) -> Complex:
    """手寫的一側材料導數 [係數, 尺寸]。係數次序是法向、切向、質量、貼材導納、其餘的牆；最後一個誰都動不到，就像兩區接縫那種係數。"""
    found = np.zeros((5, 2), dtype=np.complex128)
    for column, name in enumerate(("wool", "cavity")):
        for row, value in sizes.get(name, {}).items():
            found[row, column] = value
    return found


LARGER = _side(wool={0: 8 + 2j, 1: 10 - 3j, 2: 1 + 0.5j, 3: 1e-3 - 1e-3j}, cavity={1: 12 + 5j})
SMALLER = _side(wool={0: 5 - 1j, 1: 14 + 2j, 2: 0.5 - 1j, 3: 2e-3 + 1e-3j}, cavity={1: 7 - 6j})


def _slopes(larger: Complex = LARGER, smaller: Complex = SMALLER) -> Callable[[FixedModel, Sequence[int]], SizeSlopes]:
    from aosr.gradient.direct_checks import SizeSlopes

    names = (WOOL, CAVITY)[:larger.shape[1]]
    return lambda fixed, rows: SizeSlopes(names, np.array([larger] * len(rows)), np.array([smaller] * len(rows)))


@pytest.fixture(scope="module")
def world() -> World:
    from aosr.gradient.direct_checks import StartJob
    from aosr.gradient.direct_reach import scheme_reach

    # 晚期聲場每面切 2×2（正式 6×6）：只為了讓一次評分是毫秒級，公式與其餘輸入都是正式的。
    with jax.enable_x64(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2):
        scheme = _scheme()
        constants, kept, materials = cases.constants(scheme), _kept(scheme), _materials()
        axis = tuple(constants.fem_frequencies_hz.tolist())
        reach = scheme_reach(scheme, kept=kept, materials=materials, starts={LINED: "glass_wool_48k_50mm_gap50"},
                             allowed={LINED: (FAMILY, "none")}, caps_m={LINED: CAP}, frequencies_hz=axis, mount="on_wall")
        slabs = {key: ((0.05, 0.15, CAP), CAP) if surface_id(key) == LINED else ((), 0.0) for key in scheme_patch_keys(scheme)}
        room = scheme_slab_room(scheme, slabs, frequencies_hz=axis, mesh=_mesh_settings(scheme), source_version="scheme-考卷")
        designs = designs_from_presets(
            tuple((str(name), "glass_wool_48k_50mm_gap50" if str(name) == LINED else None) for name in constants.patch_ids),
            materials.settings, materials.presets, kept=kept, mount="on_wall")
        job = StartJob(
            device="gpu", room=room, rules=RULES, reach=reach, density_kg_m3=scheme.scene.density_kg_m3, program_fingerprint=PROGRAM,
            settings=(("material_gradient", materials.settings.full_fingerprint),), constants=constants, designs=designs,
            theta=(0.06, 0.04), coefficients=lambda fixed: _coefficients(len(axis)), slopes=_slopes(), scattering=constants.scattering_by_patch,
            constant_material=np.array([design.material is None and str(design.surface_id) != "x0@b" for design in designs]),
            cpu=CPU, gpu=_gpu())
        return World(scheme, kept, room, _model(room, scheme), reach, job)


def _gpu(factory: Callable[..., SingleFactor] = SingleFactor) -> BackendSettings:
    return BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=LIMIT, factor_factory=factory,
                           refinement_target=TARGET)


# ---- 快取 ----

def _root(tmp_path: Path, *, may_clean: bool = True) -> ManagedRoot:
    from aosr.gradient.direct_cache import ManagedRoot

    return ManagedRoot(tmp_path, may_clean=may_clean)


def _key(world: World, program: str = PROGRAM, room: SlabRoomInput | None = None, rules: SlabMeshRules | None = None) -> CacheKey:
    from aosr.gradient.direct_cache import cache_key

    return cache_key(room or world.room, rules or RULES, density_kg_m3=world.scheme.scene.density_kg_m3, program_fingerprint=program)


def _tree(root: Path) -> dict[str, tuple[int, int, bytes]]:
    """整棵樹的快照：路徑、模式、修改時刻與內容。"""
    found = {}
    for path in sorted(root.rglob("*")):
        status = path.lstat()
        found[path.relative_to(root).as_posix()] = (
            status.st_mode, status.st_mtime_ns, path.read_bytes() if path.is_file() and not path.is_symlink() else b"")
    return found


def _entries(root: Path) -> list[str]:
    from aosr.gradient.direct_cache import CACHE_PARTS

    folder = root.joinpath(*CACHE_PARTS)
    return sorted(path.name for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []


def _place(root: Path, key: CacheKey) -> Path:
    from aosr.gradient.direct_cache import CACHE_PARTS

    return root.joinpath(*CACHE_PARTS, key.digest)


def _refuse_build() -> FixedModel:
    raise AssertionError("命中就不該重建")


def _same_bits(one: FixedModel, other: FixedModel) -> bool:
    return one.digest == other.digest and one.manifest() == other.manifest() and all(
        getattr(one, item.name).tobytes() == getattr(other, item.name).tobytes()
        for item in dataclasses.fields(FixedModel) if isinstance(getattr(one, item.name), np.ndarray))


def test_cache_publishes_once_and_hits_bit_for_bit(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model, serialized_bytes

    key = _key(world)
    with hold_fixed_model(key, world.build, _root(tmp_path)) as first:
        assert (first.origin, first.stored) == ("built", True) and first.model is world.model
    place = _place(tmp_path, key)
    assert place == tmp_path / "cache" / "stage3-direct" / "v1" / key.digest and _entries(tmp_path) == [key.digest]
    assert sum((place / name).stat().st_size for name in ("arrays.npz", "manifest.json")) == serialized_bytes(world.model)
    with hold_fixed_model(key, _refuse_build, _root(tmp_path)) as again:
        assert (again.origin, again.stored) == ("disk", True) and _same_bits(again.model, world.model)
    assert _same_bits(load_fixed_model(place), world.model)  # 就是求解那一側的格式，不是另一份編碼


def test_cache_directory_holds_only_the_material_free_model(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model

    hold_fixed_model(_key(world), world.build, _root(tmp_path)).close()
    place = _place(tmp_path, _key(world))
    assert sorted(path.name for path in place.iterdir()) == ["arrays.npz", "manifest.json", "owner.json"]
    with np.load(place / "arrays.npz", allow_pickle=False) as stored:
        assert not {name for name in stored.files if "pressure" in name or name.startswith("dp") or "coefficient" in name}


def test_without_a_managed_root_nothing_is_written(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(direct_cache, "save_fixed_model", lambda *args: pytest.fail("沒有受管根卻落盤"))
    with direct_cache.hold_fixed_model(_key(world), world.build, None) as held:
        assert (held.origin, held.stored) == ("built", False) and "受管根" in held.reason
    assert not list(tmp_path.iterdir())


def _linked(tmp_path: Path, layer: str) -> Path:
    """在指定那一層放一個連到根外面的連結。"""
    root, outside = tmp_path / "data", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    if layer == "root":
        link = tmp_path / "linked"
        link.symlink_to(root, target_is_directory=True)
        return link
    target = root / Path(layer)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(outside, target_is_directory=True)
    return root


@pytest.mark.parametrize("layer", ["root", "cache", "cache/stage3-direct", "cache/stage3-direct/v1"])
def test_symlinked_layer_is_refused_and_nothing_leaks_outside(world: World, tmp_path: Path, layer: str) -> None:
    from aosr.gradient.direct_cache import UnsafeRootError, checked_directory, hold_fixed_model

    root = _linked(tmp_path, layer)
    before = _tree(tmp_path)
    with pytest.raises(UnsafeRootError, match="連結"):
        checked_directory(root)
    with hold_fixed_model(_key(world), world.build, _root(root)) as held:
        assert not held.stored and "連結" in held.reason
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("name", ["relative", "escaping", "missing", "file", "shared"])
def test_root_outside_our_control_is_refused(world: World, tmp_path: Path, name: str) -> None:
    from aosr.gradient.direct_cache import UnsafeRootError, checked_directory, hold_fixed_model

    inner = tmp_path / "data"
    inner.mkdir()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    roots = {"relative": Path("data"), "escaping": inner / ".." / "data", "missing": tmp_path / "missing",
             "file": tmp_path / "file", "shared": inner}
    if name == "shared":
        inner.chmod(0o777)  # 別人也寫得進來的資料夾，不能證明裡面的東西是自己的
    with pytest.raises(UnsafeRootError):
        checked_directory(roots[name])
    with hold_fixed_model(_key(world), world.build, _root(roots[name])) as held:
        assert (held.origin, held.stored) == ("built", False)
    assert not list(inner.iterdir())


def test_someone_elses_layer_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(direct_cache.UnsafeRootError, match="不是這個使用者"):
        direct_cache.checked_directory(tmp_path)


def test_size_limit_and_quota_fall_back_to_memory(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    key, need = _key(world), direct_cache.serialized_bytes(world.model)
    usage = shutil.disk_usage(tmp_path)
    for free, stored in ((need - 1, False), (usage.free, True)):
        monkeypatch.setattr(shutil, "disk_usage", lambda path, free=free: usage._replace(free=free))
        with direct_cache.hold_fixed_model(key, world.build, _root(tmp_path)) as held:
            assert held.stored is stored, held.reason
            assert stored or "空間" in held.reason
        assert _entries(tmp_path) == ([key.digest] if stored else [])


def test_unreadable_quota_falls_back_to_memory(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    def broken(path: object) -> None:
        raise OSError(errno.EIO, "讀不到")

    monkeypatch.setattr(shutil, "disk_usage", broken)
    with direct_cache.hold_fixed_model(_key(world), world.build, _root(tmp_path)) as held:
        assert not held.stored and "空間" in held.reason
    assert _entries(tmp_path) == []


def test_copy_larger_than_the_counted_size_is_not_published(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    def bloated(model: FixedModel, directory: Path) -> None:
        save_fixed_model(model, directory)
        with (directory / "manifest.json").open("a", encoding="utf-8") as handle:
            handle.write(" ")

    monkeypatch.setattr(direct_cache, "save_fixed_model", bloated)
    with direct_cache.hold_fixed_model(_key(world), world.build, _root(tmp_path)) as held:
        assert not held.stored and "單份上限" in held.reason
    assert _entries(tmp_path) == []


def test_crash_while_writing_leaves_no_entry_and_the_next_writer_recovers(
        world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    class Killed(BaseException):
        """行程被殺：收尾那一支也不會跑。"""

    def half(model: FixedModel, directory: Path) -> None:
        directory.mkdir()
        (directory / "arrays.npz").write_bytes(b"PK\x03\x04half")
        raise Killed

    key = _key(world)
    with monkeypatch.context() as crash:
        crash.setattr(direct_cache, "_discard", lambda *args: None)
        crash.setattr(direct_cache, "save_fixed_model", half)
        with pytest.raises(Killed):
            direct_cache.hold_fixed_model(key, world.build, _root(tmp_path))
    assert _entries(tmp_path) == [direct_cache.STAGING_NAME] and not _place(tmp_path, key).exists()
    with direct_cache.hold_fixed_model(key, world.build, _root(tmp_path, may_clean=False)) as cautious:
        assert not cautious.stored and "授權" in cautious.reason
    with direct_cache.hold_fixed_model(key, world.build, _root(tmp_path)) as held:
        assert (held.origin, held.stored) == ("built", True)
    assert _entries(tmp_path) == [key.digest]


def test_staged_copy_is_verified_before_the_rename(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_cache

    def flipped(model: FixedModel, directory: Path) -> None:
        save_fixed_model(model, directory)
        data = bytearray((directory / "arrays.npz").read_bytes())
        data[len(data) // 2] ^= 1
        (directory / "arrays.npz").write_bytes(bytes(data))

    monkeypatch.setattr(direct_cache, "save_fixed_model", flipped)
    with direct_cache.hold_fixed_model(_key(world), world.build, _root(tmp_path)) as held:
        assert held.model is world.model and not held.stored and "核" in held.reason
    assert _entries(tmp_path) == []


def _writer(root: str, start: str, results: str, index: int, digest: str) -> None:
    """另一個行程同時寫同一份；回報自己看到的結果。"""
    from aosr.gradient.direct_cache import CacheKey, ManagedRoot, hold_fixed_model

    model = load_fixed_model(Path(start) / "model")
    key = CacheKey(**json.loads((Path(start) / "key.json").read_text(encoding="utf-8")))
    (Path(results) / f"ready-{index}").touch()
    while not (Path(start) / "go").exists():
        pass
    with hold_fixed_model(key, lambda: model, ManagedRoot(Path(root), may_clean=True)) as held:
        (Path(results) / f"done-{index}").write_text(json.dumps([held.stored, held.reason, held.model.digest == digest]),
                                                     encoding="utf-8")


def test_concurrent_writers_leave_exactly_one_good_copy(world: World, tmp_path: Path) -> None:
    root, start, results = tmp_path / "root", tmp_path / "start", tmp_path / "results"
    for folder in (root, start, results):
        folder.mkdir()
    save_fixed_model(world.model, start / "model")
    key = _key(world)
    (start / "key.json").write_text(json.dumps(dataclasses.asdict(key)), encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_writer, args=(str(root), str(start), str(results), index, world.model.digest)) for index in range(3)]
    for worker in workers:
        worker.start()
    while len(list(results.glob("ready-*"))) < len(workers) and all(worker.is_alive() for worker in workers):
        pass
    (start / "go").touch()
    for worker in workers:
        worker.join(120)
    assert [worker.exitcode for worker in workers] == [0, 0, 0]
    seen = [json.loads(path.read_text(encoding="utf-8")) for path in results.glob("done-*")]
    assert len(seen) == 3 and all(right for _stored, _reason, right in seen) and any(stored for stored, _, _ in seen), seen
    assert _entries(root) == [key.digest] and _same_bits(load_fixed_model(_place(root, key)), world.model)


def test_writer_lock_held_elsewhere_means_memory(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import LOCK_NAME, hold_fixed_model

    folder = _place(tmp_path, _key(world)).parent
    folder.mkdir(parents=True)
    with (folder / LOCK_NAME).open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with hold_fixed_model(_key(world), world.build, _root(tmp_path)) as held:
            assert not held.stored and "別的行程" in held.reason
    assert _entries(tmp_path) == []


def test_old_copy_in_use_is_never_deleted(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model

    old, new = _key(world), _key(world, "calc-v1:" + "b" * 64)
    reader = hold_fixed_model(old, world.build, _root(tmp_path))
    before = _tree(_place(tmp_path, old))
    with hold_fixed_model(new, world.build, _root(tmp_path)) as skipped:
        assert not skipped.stored and "使用中" in skipped.reason
    assert _entries(tmp_path) == [old.digest] and _tree(_place(tmp_path, old)) == before
    reader.close()
    with hold_fixed_model(new, world.build, _root(tmp_path, may_clean=False)) as unauthorised:
        assert not unauthorised.stored and "授權" in unauthorised.reason
    assert _entries(tmp_path) == [old.digest]
    with hold_fixed_model(new, world.build, _root(tmp_path)) as replaced:
        assert replaced.stored
    assert _entries(tmp_path) == [new.digest]  # 每個受管根最多一份


@pytest.mark.parametrize("name", ["foreign-folder", "no-owner", "extra-file", "linked-file"])
def test_only_provably_own_copies_are_reclaimed(world: World, tmp_path: Path, name: str) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model

    old, new = _key(world), _key(world, "calc-v1:" + "b" * 64)
    hold_fixed_model(old, world.build, _root(tmp_path)).close()
    place = _place(tmp_path, old)
    if name == "foreign-folder":
        shutil.rmtree(place)
        (place.parent / "someone").mkdir()
        (place.parent / "someone" / "keep.txt").write_text("別人的", encoding="utf-8")
    elif name == "no-owner":
        (place / "owner.json").unlink()
    elif name == "extra-file":
        (place / "notes.txt").write_text("別人的", encoding="utf-8")
    else:
        precious = tmp_path / "precious"
        (place / "arrays.npz").rename(precious)
        (place / "arrays.npz").symlink_to(precious)
    before = _tree(tmp_path)
    with hold_fixed_model(new, world.build, _root(tmp_path)) as held:
        assert not held.stored and "證明" in held.reason
    after = _tree(tmp_path)
    assert {path: after[path][2] for path in before} == {path: row[2] for path, row in before.items()}
    assert not _place(tmp_path, new).exists()


def _spoil(place: Path, name: str) -> None:
    manifest = place / "manifest.json"
    if name == "截斷":
        data = (place / "arrays.npz").read_bytes()
        (place / "arrays.npz").write_bytes(data[:len(data) // 2])
    elif name == "版本不合":
        document = json.loads(manifest.read_text(encoding="utf-8"))
        document["content"]["version"] = "FixedModel.v0"
        manifest.write_text(json.dumps(document), encoding="utf-8")
    elif name == "半寫":
        manifest.unlink()
    elif name == "單一陣列檔":
        with (place / "arrays.npz").open("wb") as handle:
            np.save(handle, np.zeros(3))
    elif name == "裡面不是陣列":
        with zipfile.ZipFile(place / "arrays.npz") as kept:
            names = kept.namelist()
        with zipfile.ZipFile(place / "arrays.npz", "w") as other:
            for member in names:
                other.writestr(member, b"not an array")
    elif name == "清單套太多層":
        manifest.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    else:
        document = json.loads((place / "owner.json").read_text(encoding="utf-8"))
        document["key"] = "0" * 64
        (place / "owner.json").write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("name", ["截斷", "版本不合", "半寫", "單一陣列檔", "裡面不是陣列", "清單套太多層"])
def test_broken_copy_is_refused_then_rebuilt_by_the_writer(world: World, tmp_path: Path, name: str) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model, lookup

    key = _key(world)
    hold_fixed_model(key, world.build, _root(tmp_path)).close()
    _spoil(_place(tmp_path, key), name)
    before = _tree(tmp_path)
    found = lookup(key, _root(tmp_path))
    assert found.held is None and found.reason and _tree(tmp_path) == before  # 讀的人只拒收，不修、不刪
    with hold_fixed_model(key, world.build, _root(tmp_path)) as held:
        assert (held.origin, held.stored) == ("built", True)
    with hold_fixed_model(key, _refuse_build, _root(tmp_path)) as again:
        assert again.origin == "disk"


@pytest.mark.parametrize("name", ["arrays.npz", "manifest.json"])
def test_a_linked_file_inside_a_copy_is_never_a_hit(world: World, tmp_path: Path, name: str) -> None:
    """內容一個字都沒換、只是檔案變成連到別處的連結：不算命中，等鎖之後再核也不算，改用記憶體；連結與它指到的檔案都不動。"""
    from aosr.gradient.direct_cache import hold_fixed_model, lookup

    key, outside = _key(world), tmp_path / "outside" / name
    root = tmp_path / "data"
    root.mkdir()
    outside.parent.mkdir()
    hold_fixed_model(key, world.build, _root(root)).close()
    place = _place(root, key)
    (place / name).rename(outside)
    (place / name).symlink_to(outside)
    before = _tree(tmp_path)
    found = lookup(key, _root(root))
    assert found.held is None and "連結" in found.reason
    with hold_fixed_model(key, world.build, _root(root)) as held:
        assert (held.origin, held.stored) == ("built", False) and _same_bits(held.model, world.model)
    after = _tree(tmp_path)
    assert {path: after[path] for path in before if path.startswith("outside/") or path.endswith(name)} == {
        path: row for path, row in before.items() if path.startswith("outside/") or path.endswith(name)}
    assert (place / name).is_symlink() and _entries(root) == [key.digest]


def test_copy_filed_under_a_wrong_key_is_refused(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model, lookup

    key, other = _key(world), _key(world, "calc-v1:" + "b" * 64)
    hold_fixed_model(key, world.build, _root(tmp_path)).close()
    _place(tmp_path, key).rename(_place(tmp_path, other))  # 內容完整，只是放錯鍵
    assert lookup(other, _root(tmp_path)).held is None


def test_builder_answering_another_room_is_refused(world: World, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model

    moved = dataclasses.replace(world.room, source_version="別的方案")
    with pytest.raises(ValueError, match="不是這一題"):
        hold_fixed_model(_key(world, room=moved), world.build, _root(tmp_path))
    assert _entries(tmp_path) == []


def test_key_covers_every_input_that_changes_the_model(world: World) -> None:
    from aosr.gradient import direct_cache

    room, base = world.room, _key(world)
    lined = next(patch for patch in room.patches if patch.zoned and patch.cuts_m)
    recut = dataclasses.replace(lined, cuts_m=(0.05, 0.2, CAP))
    name, place = room.sources[0]
    rooms = {
        "切面": dataclasses.replace(room, patches=tuple(recut if patch is lined else patch for patch in room.patches)),
        "座標": dataclasses.replace(room, sources=((name, dataclasses.replace(place, x=place.x + 1e-9)), *room.sources[1:])),
        "座位序": dataclasses.replace(room, receivers=room.receivers[::-1]),
        "頻軸": dataclasses.replace(room, frequencies_hz=room.frequencies_hz[:-1]),
        "網格": dataclasses.replace(room, mesh=dataclasses.replace(room.mesh, random_seed=2)),
        "來源": dataclasses.replace(room, source_version="v2"),
    }
    digests = {what: _key(world, room=changed).digest for what, changed in rooms.items()}
    zone = frozenset({lined.key})
    digests |= {what: _key(world, rules=rules).digest for what, rules in (
        ("有布的區", SlabMeshRules(cloth_zones=zone)), ("可能有空腔的區", SlabMeshRules(cavity_zones=zone)),
        ("最小間距", SlabMeshRules(min_slab_thickness_m=0.03)))}
    digests["程式"] = _key(world, "calc-v1:" + "b" * 64).digest
    digests["密度"] = direct_cache.cache_key(room, RULES, density_kg_m3=1.3, program_fingerprint=PROGRAM).digest
    with patch.object(direct_cache, "FIXED_MODEL_VERSION", "FixedModel.v2"):
        digests["格式"] = _key(world).digest
    assert len({base.digest, *digests.values()}) == len(digests) + 1 and _key(world).digest == base.digest


def test_reading_never_cleans(world: World, tmp_path: Path) -> None:
    """讀取那一支在沒有、完整、半寫暫存、錯鍵四種狀態下都不動檔案系統；原始碼裡也叫不到任何清理。"""
    from aosr.gradient import direct_cache

    key, root = _key(world), _root(tmp_path)
    assert direct_cache.lookup(key, root).held is None and not list(tmp_path.iterdir())
    direct_cache.hold_fixed_model(key, world.build, root).close()
    (_place(tmp_path, key).parent / direct_cache.STAGING_NAME).mkdir()
    before = _tree(tmp_path)
    found = direct_cache.lookup(key, root)
    assert found.held is not None
    found.held.close()
    assert direct_cache.lookup(_key(world, "calc-v1:" + "c" * 64), root).held is None and _tree(tmp_path) == before
    tree = ast.parse(Path(str(direct_cache.__file__)).read_text(encoding="utf-8"))
    bodies = {node.name: {item.func.attr if isinstance(item.func, ast.Attribute) else getattr(item.func, "id", "")
                          for item in ast.walk(node) if isinstance(item, ast.Call)}
              for node in tree.body if isinstance(node, ast.FunctionDef)}
    reached, todo = set[str](), ["lookup"]
    while todo:
        name = todo.pop()
        if name in bodies and name not in reached:
            reached.add(name)
            todo.extend(bodies[name])
    used = set().union(*(bodies[name] for name in reached))
    assert not used & {"unlink", "rmdir", "rmtree", "remove", "rename", "replace", "mkdir", "write_text", "_discard"}


# ---- 網頁那一側的歸屬登記 ----

def test_gui_registers_the_same_managed_place(tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import CACHE_PARTS
    from aosr.gui import own_files

    assert own_files.direct_cache_dir(tmp_path) == tmp_path.joinpath(*CACHE_PARTS)
    assert own_files.managed_cache_root(tmp_path) == tmp_path and not list(tmp_path.iterdir())


@pytest.mark.parametrize("layer", ["root", "cache", "cache/stage3-direct", "cache/stage3-direct/v1"])
def test_gui_refuses_a_linked_layer(tmp_path: Path, layer: str) -> None:
    from aosr.gui import own_files

    root = _linked(tmp_path, layer)
    with pytest.raises(own_files.LinkedFile) as caught:
        own_files.managed_cache_root(root)
    assert str(tmp_path) not in str(caught.value)


def test_gui_refuses_someone_elses_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui import own_files

    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(own_files.LinkedFile, match="不是這個使用者"):
        own_files.managed_cache_root(tmp_path)


# ---- 可達材料（第 3 項） ----

def _reach(world: World, **changes: object) -> MaterialReach:
    from aosr.gradient.direct_reach import scheme_reach

    given: dict[str, object] = {
        "kept": world.kept, "materials": _materials(), "starts": {LINED: "glass_wool_48k_50mm_gap50"},
        "allowed": {LINED: (FAMILY, "none")}, "caps_m": {LINED: CAP}, "frequencies_hz": (20.0, 100.0, 300.0), "mount": "on_wall"}
    make: Callable[..., MaterialReach] = scheme_reach
    return make(world.scheme, **{**given, **changes})


def test_reach_lists_every_corner_of_the_allowed_range(world: World) -> None:
    found = _reach(world)
    corners = {tuple(round(value, 12) for _name, value in point.values) for point in found.points if point.surface_id == LINED and point.target == FAMILY}
    # 合法厚度 5～20 cm、空腔 0～25 cm、總深 30 cm：深的那兩角被總深切短，不越界也不漏掉。
    assert corners == {(0.05, 0.0), (0.05, 0.25), (0.2, 0.0), (0.2, 0.1)}
    assert found.max_depth_m[LINED] == pytest.approx(CAP) and found.max_depth_m["x0@a"] == 0.0
    assert {point.surface_id for point in found.points} == set(world.kept)
    assert {point.target for point in found.points if point.surface_id == LINED} == {FAMILY, "none"}


def test_reach_follows_allowed_list_cap_and_range(world: World) -> None:
    from aosr.gradient.depth_fit import ZoneRange

    everything = _reach(world, allowed={})
    assert {p.target for p in everything.points if p.surface_id == LINED} == {"none", *(f.id for f in _materials().settings.family)}
    shallow = _reach(world, caps_m={LINED: 0.12})
    assert shallow.max_depth_m[LINED] == pytest.approx(0.12)
    narrowed = _reach(world, ranges={LINED: {FAMILY: ZoneRange(porous_m=(0.1, 0.15), cavity_m=(0.05, 0.08))}})
    assert {tuple(v for _n, v in p.values) for p in narrowed.points if p.target == FAMILY} == {(0.1, 0.05), (0.1, 0.08), (0.15, 0.05), (0.15, 0.08)}


@pytest.mark.parametrize("changes,match", [
    ({"caps_m": {LINED: 0.03}}, "x0@b.*放不下"), ({"allowed": {LINED: ("glass_wool_99k",)}}, "x0@b.*glass_wool_99k"),
    ({"allowed": {"x9": (FAMILY,)}}, "x9"), ({"starts": {"x0@c": None}}, "x0@c"), ({"frequencies_hz": ()}, "頻率"),
])
def test_reach_refuses_what_it_cannot_resolve(world: World, changes: dict[str, object], match: str) -> None:
    from aosr.gradient.direct_reach import ReachRefused

    with pytest.raises(ReachRefused, match=match):
        _reach(world, **changes)


def test_material_table_must_match_the_scheme(world: World) -> None:
    from aosr.gradient.direct_reach import ReachRefused

    swapped = {**world.kept, "x0@a": world.kept["x0@b"], "x0@b": world.kept["x0@a"]}
    with pytest.raises(ReachRefused, match="x0@"):
        _reach(world, kept=swapped)


def _passive(world: World, reach: MaterialReach | None = None) -> object:
    from aosr.gradient.direct_reach import passive_reading

    return passive_reading(reach or world.reach, density_kg_m3=world.scheme.scene.density_kg_m3,
                           sound_speed_m_s=world.scheme.scene.sound_speed_m_s)


def test_every_reachable_corner_is_passive(world: World) -> None:
    from aosr.gradient.direct_reach import ReachReading

    reading = _passive(world)
    assert isinstance(reading, ReachReading) and reading.smallest_real_pa_s_m > 0.0
    assert reading.frequency_count == len(world.room.frequencies_hz) and reading.point_count == len(world.reach.points)


def _wall_impedance(world: World, material: SurfaceMaterial, axis: tuple[float, ...]) -> NDArray[np.complex128]:
    from aosr.gradient.direct_reach import ReachablePoint, wall_impedance

    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    return wall_impedance(ReachablePoint("xL", "考卷", (), material, 0.0), axis, air, ranges)


def test_wall_impedance_moves_only_the_reactance_of_a_board(world: World) -> None:
    """板材套 ``Z − jωρd``（實部逐位不變、虛部少 2πf·1.2·d）；棉與空腔底下仍是原牆；直接貼著牆的布併進原牆。"""
    axis, wall = (50.0, 200.0), ConstantImpedance(impedance_pa_s_m=30000.0)
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    plate = MicroPerforatedLayer(thickness_m=0.001, hole_diameter_m=0.0003, hole_spacing_m=0.003, hole_pattern="square")
    board = MountedOnWall(layers=(plate, AirLayer(thickness_m=0.099)), wall=wall)
    target = np.asarray(surface_impedance(board, jnp.asarray(axis), air=air, ranges=ranges)[0])
    moved = _wall_impedance(world, board, axis)
    assert moved == pytest.approx(target - 2j * math.pi * np.array(axis) * 0.12, rel=1e-12)
    wool = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=16000.0, material_class="fibrous")
    assert _wall_impedance(world, MountedOnWall(layers=(wool, AirLayer(thickness_m=0.05)), wall=wall), axis) == pytest.approx([30000.0, 30000.0], rel=1e-14)
    cloth = MountedOnWall(layers=(wool, FabricLayer(flow_resistance_pa_s_m=100.0, surface_mass_kg_m2=0.2)), wall=wall)
    assert (_wall_impedance(world, cloth, axis).real > 30000.0).all()


def test_real_porous_model_with_negative_dissipation_is_named(world: World) -> None:
    """真的壞例，不改任何公式：三木模型在高流阻的最低頻會憑空生出能量，貼在原牆上照體積算就要停。"""
    from aosr.gradient.direct_reach import ReachRefused

    layer = {"kind": "porous", "material_class": "fibrous", "model": "miki", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 60000.0}
    bad = MountedOnWall.model_validate({"layers": [layer], "wall": world.kept["xL"].model_dump()})
    points = tuple(dataclasses.replace(point, material=bad) if point.surface_id == "xL" else point for point in world.reach.points)
    with pytest.raises(ReachRefused, match=r"xL.*Hz"):
        _passive(world, dataclasses.replace(world.reach, points=points))


@pytest.mark.parametrize("value,match", [(-1.0, "負"), (float("nan"), "有限")])
def test_bad_corrected_impedance_names_zone_material_and_frequency(
        world: World, monkeypatch: pytest.MonkeyPatch, value: float, match: str) -> None:
    from aosr.gradient import direct_reach

    right = direct_reach.wall_impedance

    def wrong(point: ReachablePoint, axis: tuple[float, ...], air: PhysicsConstants, ranges: PorousModelRanges) -> NDArray[np.complex128]:
        found = right(point, axis, air, ranges)
        if point.depth_m > 0.0:
            found[3] = complex(value, 0.0)
        return found

    monkeypatch.setattr(direct_reach, "wall_impedance", wrong)
    with pytest.raises(direct_reach.ReachRefused, match=match) as caught:
        _passive(world)
    text = str(caught.value)
    assert LINED in text and FAMILY in text and f"{world.room.frequencies_hz[3]:g} Hz" in text


# ---- 六項前檢 ----

@pytest.fixture(scope="module")
def scores(world: World) -> dict[str, tuple[float, float, tuple[float, ...]]]:
    """同一份全頻聲壓的單、雙精度真評分，各算一次，後面的題共用。"""
    from aosr.gradient.direct_checks import score_shared_input

    with jax.enable_x64():
        shared = _shared(world)
        found: dict[str, tuple[float, float, tuple[float, ...]]] = {}
        for precision, single in (("double", False), ("single", True)):
            reading = score_shared_input(shared, single_precision=single).score
            found[precision] = reading.objective_total, reading.product_total, reading.categories
        return found


def _shared(world: World) -> SharedScoreInput:
    from aosr.gradient.direct_checks import shared_score_input

    fixed, job = world.model, world.job
    with DirectSolver() as solver:
        sweep = solver.solve(SweepInput(
            model_id=solver.open_model(fixed), frequencies_hz=job.room.frequencies_hz, frequency_unit="Hz", sources=fixed.source_keys,
            receivers=fixed.receiver_keys, coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units,
            coefficients=job.coefficients(world.model), need_derivative=False, backend=CPU))
    return shared_score_input(job, sweep)


Scorer = Callable[["SharedScoreInput"], "ScoreReading"]


def _scorer(scores: Mapping[str, tuple[float, float, tuple[float, ...]]], device: str, *, shift: float = 0.0,
            seen: Callable[[SharedScoreInput], SharedScoreInput] = lambda shared: shared) -> Scorer:
    """用真算過的分數回答；``shift`` 是注入的偏差，``seen`` 是這一邊真正收到的東西。"""
    from aosr.gradient.direct_checks import ScoreReading, received_fingerprints
    from aosr.gradient.gpu import PrecisionReading

    def score(shared: SharedScoreInput) -> ScoreReading:
        total, product, categories = scores["single" if device == "gpu" else "double"]
        return ScoreReading.model_validate({
            "device": device, "precision": "single" if device == "gpu" else "double",
            "received": received_fingerprints(seen(shared)),
            "score": PrecisionReading.model_validate({"objective_total": total + shift, "product_total": product, "categories": categories})})

    return score


class Nudged(DirectSolver):
    """顯卡那一份答案偏掉一點的求解器；處理器那一份不動。也記下每一次用了哪個裝置、幾個頻點。

    ``gradient`` 偏的是第三個頻點、第 ``which`` 個係數；``plant`` 收（是不是顯卡, 可以改的導數），任意植錯用。"""

    pressure = 0.0
    gradient = 0.0
    which = 1
    plant: Callable[[bool, Complex], object] | None = None
    fails = False
    calls: list[tuple[SolverBackend, int, bool]]

    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def solve(self, request: SweepInput) -> SweepResult:
        self.calls.append((request.backend.backend, len(request.frequencies_hz), request.need_derivative))
        on_gpu = request.backend.backend is SolverBackend.GPU_CUDSS
        if on_gpu and self.fails:
            raise RuntimeError("顯卡壞掉")
        found = super().solve(request)
        slope = None if found.dp_dc is None else found.dp_dc.copy()
        if slope is not None and self.plant is not None:
            self.plant(on_gpu, slope)
        if not on_gpu:
            return dataclasses.replace(found, dp_dc=slope)
        if slope is not None:
            slope[2, ..., self.which] *= 1.0 + self.gradient
        pressure = found.pressure.copy()
        if self.pressure and slope is not None:
            pressure[5] *= 1.0 + self.pressure
        return dataclasses.replace(found, pressure=pressure, dp_dc=slope)


def _run(world: World, scores: Mapping[str, tuple[float, float, tuple[float, ...]]], solver: DirectSolver | None = None, *,
         build: Callable[[], FixedModel] | None = None, root: ManagedRoot | None = None,
         gpu_score: Scorer | None = None, cpu_score: Scorer | None = None, **changes: object) -> StartReport:
    from aosr.gradient.direct_checks import run_start_checks

    swap: Callable[..., StartJob] = dataclasses.replace
    return run_start_checks(swap(world.job, **changes), build=build or world.build, root=root, solver=solver or Nudged(),
                            gpu_score=gpu_score or _scorer(scores, "gpu"), cpu_score=cpu_score or _scorer(scores, "cpu"))


def _refused(number: int, run: Callable[[], object]) -> tuple[str, StartCheck]:
    """這一項被擋下：說明、留下的證據，而且之後的項目沒有被填成通過。"""
    from aosr.gradient.direct_checks import StartRefused

    with pytest.raises(StartRefused) as caught:
        run()
    check = caught.value.check
    states = {item.number: item.status for item in check.checks}
    assert states[number] == "failed" and list(states) == [1, 2, 3, 4, 5, 6] and not check.gpu_verified
    detail = next(item.detail for item in check.checks if item.number == number)
    assert detail in str(caught.value)
    return detail, check  # 只回這一項自己的說明：整句訊息帶項目名稱，名稱裡就有「體積」「聲壓」這些字


Scores = Mapping[str, tuple[float, float, tuple[float, ...]]]


def test_six_checks_pass_and_leave_readable_evidence(world: World, scores: Scores, tmp_path: Path) -> None:
    from aosr.gradient.direct_checks import StartCheck, gradient_question, require_start_check

    solver = Nudged()
    report = _run(world, scores, solver, root=_root(tmp_path))
    check = report.check
    report.held.close()
    assert [item.status for item in check.checks] == ["passed"] * 6 and check.gpu_verified
    full = len(world.room.frequencies_hz)
    # 第 4 項兩邊各自真解同 8 頻、要導數；第 5 項的聲壓是顯卡自己的全頻、只求值。
    assert solver.calls == [(SolverBackend.CPU_PYDISO, 8, True), (SolverBackend.GPU_CUDSS, 8, True), (SolverBackend.GPU_CUDSS, full, False)]
    fourth, fifth = check.checks[3].values, check.checks[4].values
    assert len(cast(list[float], fourth["frequencies_hz"])) == 8 and 0.0 < cast(float, fourth["largest_pressure"]) <= TWO_POWER
    assert fifth["frequency_count"] == full and cast(float, fifth["absolute_difference"]) <= 0.001
    assert (check.room_digest, check.model_digest, check.cache) == (slab_build_digest(world.room, RULES), world.model.digest, report.held.reason)
    again = StartCheck.model_validate_json(check.model_dump_json())
    assert again == check
    hz = cast(list[float], fourth["frequencies_hz"])
    asked = gradient_question(_slopes()(world.model, range(8)), frequencies_hz=hz, coefficient_keys=world.model.coefficient_keys)
    require_start_check(again, room_digest=slab_build_digest(world.room, RULES), model_digest=world.model.digest, device="gpu", asked=asked)
    for stale in ({"room_digest": "0"}, {"model_digest": "0"}, {"device": "cpu"}):
        keys: dict[str, str] = {"room_digest": slab_build_digest(world.room, RULES), "model_digest": world.model.digest, "device": "gpu"}
        gate: Callable[..., None] = require_start_check
        with pytest.raises(ValueError):
            gate(again, **{**keys, **stale}, asked=asked)
    for change in ({"gradient": [1.1 * TWO_POWER] * 8}, {"gradient_of": None}):  # 存下的讀數照現在的尺重判；沒寫比哪一種的舊讀數不收
        forged = json.loads(check.model_dump_json())
        forged["checks"][3]["values"]["comparison"] = {
            key: value for key, value in (forged["checks"][3]["values"]["comparison"] | change).items() if value is not None}
        with pytest.raises(ValueError):
            require_start_check(StartCheck.model_validate(forged), room_digest=slab_build_digest(world.room, RULES),
                                model_digest=world.model.digest, device="gpu", asked=asked)


# 第 1 項

def test_check_one_flat_tetrahedron_names_its_zone(world: World, scores: Scores) -> None:
    points, cells = _grid(world.scheme)
    corner = int(np.flatnonzero((points[:, 0] == CAP) & (points[:, 1] == points[:, 1].max()) & (points[:, 2] == 1.3))[0])
    points[corner, 0] = 1e-4  # 貼材外緣那一點幾乎貼到牆：體積還是正的，四面體扁掉
    flat = _model(world.room, world.scheme, points=points, cells=cells)
    text, _ = _refused(1, lambda: _run(world, scores, build=lambda: flat))
    assert LINED in text and "品質" in text and "0.01" in text


def test_check_one_missing_cell_and_wrong_faces(world: World, scores: Scores) -> None:
    points, cells = _grid(world.scheme)
    holed = _model(world.room, world.scheme, cells=cells[1:])
    assert "體積" in _refused(1, lambda: _run(world, scores, build=lambda: holed))[0]
    stretched = points.copy()
    inner = np.isclose(points[:, 1], 2 * world.scheme.scene.room_m.Ly / 3)
    stretched[inner, 1] += 0.2  # 總體積不變，但兩區的界線移了 20 公分
    text, _ = _refused(1, lambda: _run(world, scores, build=lambda: _model(world.room, world.scheme, points=stretched)))
    assert "x0@" in text and "面積" in text


# 第 2 項

@pytest.mark.parametrize("what", ["sources", "receivers"])
def test_check_two_point_inside_the_deepest_lining(world: World, scores: Scores, what: str) -> None:
    from aosr.geometry.shoebox import Point

    named = getattr(world.room, what)
    moved = ((named[0][0], Point(0.25, 3.0, 1.2)), *named[1:])
    swap: Callable[..., SlabRoomInput] = dataclasses.replace
    room = swap(world.room, **{what: moved})
    text, check = _refused(2, lambda: _run(world, scores, build=lambda: pytest.fail("位置不對就不該建模型"), room=room))
    assert named[0][0] in text and LINED in text and "0.3" in text and check.model_digest is None
    outside = swap(world.room, **{what: ((named[0][0], Point(0.31, 3.0, 1.2)), *named[1:])})
    from aosr.gradient.direct_checks import placement_reading
    assert placement_reading(outside, world.reach)["point_count"] == len(outside.sources) + len(outside.receivers)


def test_check_two_uses_the_deepest_reachable_material_not_the_declared_one(world: World, scores: Scores) -> None:
    lined = next(patch for patch in world.room.patches if patch.cuts_m)
    shallow = dataclasses.replace(lined, cuts_m=(0.05,), depth_limit_m=0.1)
    room = dataclasses.replace(world.room, patches=tuple(shallow if patch is lined else patch for patch in world.room.patches))
    text, _ = _refused(2, lambda: _run(world, scores, room=room))
    assert LINED in text and "0.3" in text and "0.1" in text


# 第 3 項

def test_check_three_stops_the_start(world: World, scores: Scores, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import direct_reach

    right = direct_reach.wall_impedance
    monkeypatch.setattr(direct_reach, "wall_impedance",
                        lambda point, *rest: right(point, *rest) - (1e9 if point.depth_m > 0.0 else 0.0))
    text, check = _refused(3, lambda: _run(world, scores, build=lambda: pytest.fail("材料不合就不該建模型")))
    assert "Hz" in text and "@" in text and check.model_digest is None


# 第 4 項

def _plain(text: str) -> bool:
    """說明裡沒有代號：面片代號、係數鍵、變數名與登記簿的名字都不准出現。"""
    return not re.search(r"[A-Za-z_]{3,}|[@/:]", text.replace("Hz", ""))


@pytest.mark.parametrize("field,words", [("pressure", (PRESSURE_RULER, "聲壓")), ("gradient", (f"{CAVITY}（往大調）", "梯度"))])
def test_check_four_over_the_ruler_is_refused_without_falling_back(
        world: World, scores: Scores, field: str, words: tuple[str, ...]) -> None:
    solver = Nudged()
    setattr(solver, field, 4.0 * TWO_POWER)
    text, check = _refused(4, lambda: _run(world, scores, solver))
    axis = cast(list[float], check.checks[3].values["frequencies_hz"])
    assert all(word in text for word in words) and f"{axis[5 if field == 'pressure' else 2]:g} Hz" in text
    assert f"{LINED}/tangent" not in text and (field == "pressure" or _plain(text))
    assert solver.calls == [(SolverBackend.CPU_PYDISO, 8, True), (SolverBackend.GPU_CUDSS, 8, True)]  # 沒有拿處理器補算
    inside = Nudged()
    setattr(inside, field, 0.5 * TWO_POWER)
    assert _run(world, scores, inside).check.gpu_verified


EMPTY = np.zeros((5, 0), dtype=np.complex128)


def test_check_four_does_not_judge_a_coefficient_no_size_can_move(world: World, scores: Scores) -> None:
    """Florian 2026-12-28 核准（e5657）：只比真的能調的尺寸。接縫係數再怎麼差，搜尋用的梯度一點都不變；不擋，但格數、最大誤差與位置照列。"""
    solver = Nudged()
    solver.which, solver.gradient = SEAM, 1000.0 * TWO_POWER
    fourth = _run(world, scores, solver).check.checks[3]
    assert fourth.status == "passed" and 0.0 < cast(float, fourth.values["largest_gradient"]) <= TWO_POWER
    noted, hz = cast(dict[str, object], fourth.values["fixed_coefficients"]), cast(list[float], fourth.values["frequencies_hz"])[2]
    assert (noted["key"], noted["frequency_hz"], noted["cells"], noted["over_limit"], noted["zero_reference"]) == (SEAM_KEY, hz, 8, 1, 0)
    assert cast(float, noted["largest"]) == pytest.approx(1000.0 * TWO_POWER, rel=1e-3)
    assert "8 格" in fourth.detail and "只列不擋" in fourth.detail and f"{hz:g} Hz" in fourth.detail
    inside = cast(dict[str, object], fourth.values["coefficients_inside_sizes"])
    assert (inside["cells"], inside["over_limit"]) == (32, 0)
    solver.gradient, solver.plant = 0.0, lambda on_gpu, slope: slope[1, ..., SEAM].fill(1.0 if on_gpu else 0.0)
    noted = cast(dict[str, object], _run(world, scores, solver).check.checks[3].values["fixed_coefficients"])  # 沒有相對差的那一格另外數
    assert (noted["cells"], noted["over_limit"], noted["zero_reference"]) == (8, 1, 1) and cast(float, noted["largest"]) <= TWO_POWER


@pytest.mark.parametrize("name", [WOOL, CAVITY])
@pytest.mark.parametrize("way", ["往大調", "往小調"])
def test_check_four_names_the_size_the_side_and_the_frequency(world: World, scores: Scores, name: str, way: str) -> None:
    """質量那個係數只在一個尺寸的一側有份：另一側、另一個尺寸全對也照拒，而且點名的就是那一側。"""
    both = {"wool": {1: 10 - 3j}, "cavity": {1: 12 + 5j}}
    touched = _side(**{key: both[key] | ({2: 1 + 1j} if (key == "wool") is (name == WOOL) else {}) for key in both})
    untouched = _side(**both)
    solver = Nudged()
    solver.which, solver.gradient = 2, 100.0 * TWO_POWER
    pair = (touched, untouched) if way == "往大調" else (untouched, touched)
    text, check = _refused(4, lambda: _run(world, scores, solver, slopes=_slopes(*pair)))
    axis = cast(list[float], check.checks[3].values["frequencies_hz"])
    assert f"{name}（{way}）" in text and f"{axis[2]:g} Hz" in text and _plain(text)
    assert cast(dict[str, object], check.checks[3].values["fixed_coefficients"])["cells"] == 24  # 只在一側有份的不算固定的：剩三個係數


PLANTS: dict[str, Callable[[bool, Complex], object]] = {
    "取了共軛": lambda on_gpu, slope: np.conjugate(slope, out=slope) if on_gpu else None,
    "漏了負號": lambda on_gpu, slope: np.negative(slope, out=slope) if on_gpu else None,
    "漏掉一個係數": lambda on_gpu, slope: slope[..., 1].fill(0.0) if on_gpu else None,
    "處理器是零、顯卡不是": lambda on_gpu, slope: slope[..., 1].fill(1e-300 if on_gpu else 0.0)}


@pytest.mark.parametrize("name", list(PLANTS))
def test_check_four_still_catches_a_wrong_adjoint(world: World, scores: Scores, name: str) -> None:
    solver = Nudged()
    solver.plant = PLANTS[name]
    text, _ = _refused(4, lambda: _run(world, scores, solver))
    assert (CAVITY if "零" in name else "x 起點牆（b 區）的") in text and "Hz" in text and _plain(text)
    assert ("零" in text) is ("零" in name)


def test_check_four_accepts_a_size_both_devices_say_is_zero(world: World, scores: Scores) -> None:
    solver = Nudged()
    solver.plant = lambda on_gpu, slope: slope[..., 1].fill(0.0)
    fourth = _run(world, scores, solver).check.checks[3]
    assert fourth.status == "passed" and "2 個能連續調的尺寸" in fourth.detail and fourth.values["sizes_without_slope"] == []
    only_wool = _side(wool={1: 10 - 3j})
    fourth = _run(world, scores, slopes=_slopes(only_wool, only_wool)).check.checks[3]  # 沒有斜率的尺寸講明沒比，不算進過了的個數
    assert "1 個能連續調的尺寸" in fourth.detail and "另 1 個在起點沒有斜率" in fourth.detail
    assert fourth.values["sizes_without_slope"] == [f"{CAVITY}（往大調）", f"{CAVITY}（往小調）"]


@pytest.mark.parametrize("still", [EMPTY, np.zeros((5, 2), dtype=np.complex128)], ids=["沒有可調的格", "兩側斜率全是零"])
def test_check_four_without_an_adjustable_size_judges_every_coefficient(world: World, scores: Scores, still: Complex) -> None:
    """沒有尺寸可比不等於過：退回逐個係數比，證據與說明都講明比的是哪一種。"""
    slopes, solver = _slopes(still, still), Nudged()
    fourth = _run(world, scores, slopes=slopes).check.checks[3]
    assert fourth.status == "passed" and "沒有能連續調的尺寸" in fourth.detail
    assert cast(dict[str, object], fourth.values["comparison"])["gradient_of"] == "coefficients"
    solver.which, solver.gradient = SEAM, 4.0 * TWO_POWER
    text, check = _refused(4, lambda: _run(world, scores, solver, slopes=slopes))
    axis = cast(list[float], check.checks[3].values["frequencies_hz"])
    assert "沒有能連續調的尺寸" in text and f"{axis[2]:g} Hz" in text and _plain(text)


def test_check_four_broken_card_is_refused_without_falling_back(world: World, scores: Scores) -> None:
    solver = Nudged()
    solver.fails = True
    text, check = _refused(4, lambda: _run(world, scores, solver))
    assert "顯卡壞掉" in text and [call[0] for call in solver.calls].count(SolverBackend.CPU_PYDISO) == 1
    assert check.checks[4].status == "not_run"


def test_check_four_refuses_when_the_ruler_is_not_registered(
        world: World, scores: Scores, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import gpu

    monkeypatch.setattr(gpu, "load_precision_contracts",
                        lambda path: {name: item for name, item in CONTRACTS.items() if name not in (PRESSURE_RULER, GRADIENT_RULER)})
    assert PRESSURE_RULER in _refused(4, lambda: _run(world, scores))[0]


def test_eight_frequencies_span_the_axis() -> None:
    from aosr.gradient.direct_checks import sample_frequencies

    axis = tuple(float(value) for value in range(20, 301, 4))
    rows = sample_frequencies(axis)
    assert len(rows) == 8 and rows[0] == 0 and rows[-1] == len(axis) - 1 and list(rows) == sorted(set(rows))
    assert sample_frequencies(axis[:5]) == (0, 1, 2, 3, 4)


# 第 5 項

@pytest.mark.parametrize("side", ["gpu", "cpu"])
@pytest.mark.parametrize("name,match", [
    ("only-eight", "頻率"), ("one-bit", "聲壓"), ("swapped-seats", "座位"), ("other-theta", "參數"), ("other-settings", "設定"),
    ("other-design", "材料設計"),
])
def test_check_five_wants_bit_identical_input_on_both_sides(world: World, scores: Scores, side: str, name: str, match: str) -> None:
    from aosr.gradient.direct_checks import sample_frequencies

    def tampered(shared: SharedScoreInput) -> SharedScoreInput:
        if name == "only-eight":
            rows = list(sample_frequencies(shared.frequencies_hz))
            return dataclasses.replace(shared, frequencies_hz=tuple(shared.frequencies_hz[i] for i in rows), pressure=shared.pressure[rows])
        if name == "one-bit":
            pressure = shared.pressure.copy()
            pressure[3, 1, 2] = complex(np.nextafter(pressure[3, 1, 2].real, 9.0), pressure[3, 1, 2].imag)
            return dataclasses.replace(shared, pressure=pressure)
        if name == "swapped-seats":
            return dataclasses.replace(shared, receivers=shared.receivers[::-1])
        if name == "other-theta":
            return dataclasses.replace(shared, theta=(shared.theta[0], float(np.nextafter(shared.theta[1], 1.0))))
        if name == "other-settings":
            return dataclasses.replace(shared, settings=(("material_gradient", "f" * 64),))
        return dataclasses.replace(shared, designs=shared.designs[::-1])

    wrong = _scorer(scores, side, seen=tampered)
    text, _ = _refused(5, lambda: _run(world, scores, gpu_score=wrong if side == "gpu" else None, cpu_score=wrong if side == "cpu" else None))
    assert match in text and ("顯卡" if side == "gpu" else "處理器") in text


def test_check_five_sampled_pressure_cannot_stand_in_for_the_full_axis(world: World, scores: Scores) -> None:
    """兩邊收到的一樣、但都只有 8 頻：也不算。"""
    from aosr.gradient import direct_checks

    right = direct_checks.shared_score_input

    def sampled(job: StartJob, sweep: SweepResult) -> SharedScoreInput:
        rows = list(direct_checks.sample_frequencies(sweep.frequencies_hz))
        whole = right(job, sweep)
        return dataclasses.replace(whole, frequencies_hz=tuple(whole.frequencies_hz[i] for i in rows), pressure=whole.pressure[rows])

    with patch.object(direct_checks, "shared_score_input", sampled):
        text, _ = _refused(5, lambda: _run(world, scores))
    assert "全頻" in text


def test_check_five_over_a_thousandth_is_refused_without_falling_back(world: World, scores: Scores) -> None:
    solver = Nudged()
    text, check = _refused(5, lambda: _run(world, scores, solver, gpu_score=_scorer(scores, "gpu", shift=0.0015)))
    assert "objective_total" in text and "0.001" in text and check.checks[3].status == "passed"
    assert [call for call in solver.calls if call[1] > 8] == [(SolverBackend.GPU_CUDSS, len(world.room.frequencies_hz), False)]
    assert _run(world, scores, gpu_score=_scorer(scores, "gpu", shift=0.0005)).check.gpu_verified


def test_check_five_answers_must_come_from_the_named_devices(world: World, scores: Scores) -> None:
    text, _ = _refused(5, lambda: _run(world, scores, gpu_score=_scorer(scores, "cpu")))
    assert "顯卡" in text
    text, _ = _refused(5, lambda: _run(world, scores, cpu_score=_scorer(scores, "gpu")))
    assert "處理器" in text


def test_default_gpu_scorer_refuses_a_machine_without_a_card(world: World) -> None:
    from aosr.gradient.direct_checks import score_on_gpu

    assert jax.devices()[0].platform == "cpu"
    with pytest.raises(RuntimeError, match="顯卡"):
        score_on_gpu(_shared(world))


def test_cpu_reference_child_receives_the_same_bits(world: World, scores: Scores) -> None:
    """真的開獨立處理器行程：收到的逐位相同、雙精度答案跟同行程算的一致。"""
    from aosr.gradient.direct_checks import received_fingerprints, score_on_cpu

    shared = _shared(world)
    reading = score_on_cpu(shared)
    assert (reading.device, reading.precision) == ("cpu", "double") and reading.received == received_fingerprints(shared)
    # 同一台機器、執行緒數不同的兩個行程：只差捨入。
    assert reading.score.objective_total == pytest.approx(scores["double"][0], rel=1e-12)
    assert abs(scores["single"][0] - scores["double"][0]) <= contract_value("six_category_search_gpu_single_vs_cpu_double")


def test_single_chain_really_runs_single_precision(scores: Scores) -> None:
    assert scores["single"][0] != scores["double"][0]


@pytest.mark.parametrize("single", [True, False])
def test_both_chains_pass_their_precision_to_every_surface(world: World, monkeypatch: pytest.MonkeyPatch, single: bool) -> None:
    """保留牆要不要也走單精度看旗標，這間房的保留牆全是固定阻抗，答案看不出來：直接核交出去的旗標與四路阻抗的型別。"""
    from aosr.gradient import direct_checks, impedance_angles

    real, seen = impedance_angles.four_route_impedances, list[object]()

    def spy(*args: object, **more: object) -> object:
        made: Callable[..., object] = real
        inner = cast(Callable[..., tuple[jax.Array, ...]], made(*args, **more))
        seen.append(more.get("single_precision"))

        def routes(theta: jax.Array, *rest: object) -> tuple[jax.Array, ...]:
            found = inner(theta, *rest)
            seen.extend(str(row.dtype) for row in found)
            return found

        return routes

    monkeypatch.setattr(direct_checks, "four_route_impedances", spy)
    with jax.enable_x64():
        reading = direct_checks.score_shared_input(_shared(world), single_precision=single)
    assert reading.precision == ("single" if single else "double")
    assert seen[0] is single and set(seen[1:]) == {"complex64" if single else "complex128"}


# 第 6 項

@pytest.mark.parametrize("name,match", [("missing", "少了.*Hz"), ("extra", "多了.*Hz"), ("shifted", "Hz")])
def test_check_six_axis_must_cover_the_scored_range(world: World, scores: Scores, name: str, match: str) -> None:
    axis = world.room.frequencies_hz
    changed = {"missing": axis[:7] + axis[8:], "extra": (axis[0] - 1.0, *axis),
               "shifted": (*axis[:7], float(np.nextafter(axis[7], 0.0)), *axis[8:])}[name]
    room = dataclasses.replace(world.room, frequencies_hz=changed)
    text, check = _refused(6, lambda: _run(world, scores, room=room, coefficients=lambda fixed: _coefficients(len(changed)),
                                          build=lambda: pytest.fail("頻軸不對就不該建模型")))
    import re

    assert re.search(match, text) and check.model_digest is None
    if name != "extra":
        assert f"{axis[7]!r}" in text


def test_check_six_wants_the_same_speakers_and_seats(world: World, scores: Scores) -> None:
    room = dataclasses.replace(world.room, sources=world.room.sources[::-1])
    assert "喇叭" in _refused(6, lambda: _run(world, scores, room=room))[0]


# 裝置分流

def test_chosen_cpu_marks_device_checks_not_applicable(world: World, scores: Scores) -> None:
    from aosr.gradient.direct_checks import StartCheck, require_start_check

    solver = Nudged()
    check = _run(world, scores, solver, device="cpu", gpu=None).check
    assert [item.status for item in check.checks] == ["passed", "passed", "passed", "not_applicable", "not_applicable", "passed"]
    assert {check.checks[i].detail for i in (3, 4)} == {"裝置對照不適用（明選 CPU）"} and not check.gpu_verified
    assert {call[0] for call in solver.calls} == {SolverBackend.CPU_PYDISO} and check.cpu_verification is not None
    assert cast(float, check.cpu_verification["worst_residual"]) <= LIMIT
    require_start_check(check, room_digest=slab_build_digest(world.room, RULES), model_digest=world.model.digest, device="cpu", asked=None)
    with pytest.raises(ValueError, match="裝置"):
        require_start_check(check, room_digest=slab_build_digest(world.room, RULES), model_digest=world.model.digest, device="gpu", asked=None)
    forged = check.model_dump(mode="json")
    forged["device"] = "gpu"
    with pytest.raises(ValueError):
        StartCheck.model_validate(forged)
    forged = check.model_dump(mode="json")
    forged["checks"][3]["status"] = "passed"
    with pytest.raises(ValueError):
        StartCheck.model_validate(forged)


@pytest.mark.parametrize("device,gpu,match", [("gpu", False, "顯卡"), ("cpu", True, "明選")])
def test_device_and_backend_must_agree(world: World, device: str, gpu: bool, match: str) -> None:
    swap: Callable[..., StartJob] = dataclasses.replace
    with pytest.raises(ValueError, match=match):
        swap(world.job, device=device, gpu=_gpu() if gpu else None)


def test_refused_start_releases_the_cached_copy(world: World, scores: Scores, tmp_path: Path) -> None:
    from aosr.gradient.direct_cache import hold_fixed_model

    solver = Nudged()
    solver.fails = True
    _refused(4, lambda: _run(world, scores, solver, root=_root(tmp_path)))
    with hold_fixed_model(_key(world, "calc-v1:" + "b" * 64), world.build, _root(tmp_path)) as held:
        assert held.stored, held.reason  # 拒跑之後舊份不該還算使用中


# ---- 方案 → 房間輸入 ----

def test_room_input_keeps_scheme_order_points_and_depths(world: World) -> None:
    room, scheme = world.room, world.scheme
    speakers, seats = scheme_points(scheme)
    assert room.sources == tuple(speakers.items()) and room.receivers == tuple(seats.items())
    assert [(key[0].wall_name(), key[1]) for key in room.patch_keys()][2:4] == [("x0", "b"), ("x0", "a")]
    lined = {patch.key[1]: patch.depth_limit_m for patch in room.patches if patch.zoned}
    assert lined == {"b": CAP, "a": 0.0}


# ---- 分批的乾淨入口 ----

def test_direct_batch_counts_score_arrays_not_reduced_matrices() -> None:
    from aosr.gradient.frequency_batch import direct_score_batch

    arrays = (np.zeros(1000), np.zeros((10, 10), dtype=np.complex128))
    fixed = sum(array.nbytes for array in arrays)
    each = 16 * 2 * 7 * (2 + 2 * 5)
    given = {"frequencies": 40, "sources": 2, "receivers": 7, "coefficients": 5}
    batch: Callable[..., int | None] = direct_score_batch
    assert batch(arrays, **given, budget_bytes=fixed + 40 * each, max_batch=None) is None
    assert batch(arrays, **given, budget_bytes=fixed + 39 * each, max_batch=None) == 39
    assert batch(arrays, **given, budget_bytes=fixed + 40 * each, max_batch=12) == 12
    assert batch(arrays, **given, budget_bytes=1, max_batch=None) == 1
    for name in given:
        with pytest.raises(ValueError):
            batch(arrays, **{**given, name: 0}, budget_bytes=10**9, max_batch=None)


# ---- 靜態層次 ----

def _imports(path: Path) -> set[str]:
    """這支檔裡每一條 import（含函式內與只給型別用的）的完整名字。"""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {item.name for item in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = path.relative_to(SOURCE).with_suffix("").parts[:-node.level] if node.level else ()
            source = ".".join((*above, *((node.module,) if node.module else ())))
            found |= {source} | {f"{source}.{item.name}" for item in node.names}
    return found


def _module(name: str) -> Path | None:
    path = SOURCE.joinpath(*name.split("."))
    return next((item for item in (path / "__init__.py", path.with_suffix(".py")) if item.is_file()), None)


def _closure(name: str) -> set[str]:
    seen, todo = set[str](), [name]
    while todo:
        here = todo.pop()
        path = _module(here)
        if here in seen or path is None:
            continue
        seen.add(here)
        todo += [item for item in _imports(path) if item.startswith("aosr")]
        if "." in here:
            todo.append(here.rpartition(".")[0])
    return seen


def test_preflight_no_longer_imports_the_run_module() -> None:
    path = SOURCE / "aosr" / "gradient" / "gpu_preflight.py"
    assert not {name for name in _imports(path) if name.startswith("aosr.gradient.run")}
    assert "aosr.gradient.run" not in path.read_text(encoding="utf-8")


def test_gpu_module_no_longer_reaches_the_reduced_solver() -> None:
    assert not {name for name in _closure("aosr.gradient.gpu") if "fem_reduced" in name or "surrogate" in name}


SCHEME_NAMES = {"Scheme", "Scene", "load_scheme", "scheme_from_document"}


@pytest.mark.parametrize("name", ["direct_cache", "direct_reach", "direct_checks"])
def test_new_modules_never_reach_old_surrogates(name: str) -> None:
    module = f"aosr.gradient.{name}"
    assert _module(module) is not None
    reached = _closure(module)
    old = {item for item in reached if "surrogate" in item or "fem_reduced" in item or item.endswith((".patch_merge", ".holdout_score"))}
    assert not old and "aosr.gradient.run" not in reached and "aosr.gradient.gpu_preflight" not in reached
    own = _imports(cast(Path, _module(module)))
    borrowed = {item.removeprefix("aosr.reporting.scheme.") for item in own if item.startswith("aosr.reporting.scheme.")}
    reporting = {item for item in own if item.startswith("aosr.reporting") and not item.startswith("aosr.reporting.scheme.")}
    if name == "direct_cache":
        assert not borrowed and not reporting
    else:
        assert borrowed <= SCHEME_NAMES and reporting <= {"aosr.reporting.scheme"}


def test_gui_ownership_file_does_not_pull_in_the_solver_side() -> None:
    assert not {name for name in _imports(SOURCE / "aosr" / "gui" / "own_files.py") if name.startswith("aosr.gradient")}


def test_preflight_takes_settings_and_writer_as_arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """總控可以把設定指紋與寫檔那一支交進來；沒交時照舊寫出同樣的位元組。"""
    from types import SimpleNamespace

    from aosr.gradient import gpu_preflight
    from aosr.gradient.gpu import precision_comparison

    class Project(SimpleNamespace):
        def model_copy(self, *, update: dict[str, object]) -> Project:
            return Project(**{**vars(self), **update})

        def model_dump(self, *, mode: str) -> dict[str, object]:
            assert mode == "json"
            return {"名字": "考卷", "check": None if self.precision_check is None else self.precision_check.model_dump(mode="json")}

    comparison = precision_comparison(cpu_double=1.0, gpu_single=1.0001, theta=(0.5,))
    monkeypatch.setattr(gpu_preflight, "_start_theta", lambda problem: (0.5,))
    monkeypatch.setattr(gpu_preflight, "measure_start", lambda *args, **more: comparison)
    project = Project(device="gpu", purpose="listening", precision_check=None, objective_settings_fingerprint="old")
    start: Callable[..., None] = gpu_preflight.ensure_start_precision
    written: list[tuple[Path, object]] = []
    start(tmp_path, project, SimpleNamespace(), settings_fingerprint="new", write=lambda path, value: written.append((path, value)))
    assert [path for path, _ in written] == [tmp_path / "project.json"] and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="單精度包裝"):
        start(tmp_path, project, SimpleNamespace(), settings_fingerprint="old")
    start(tmp_path, project, SimpleNamespace(), settings_fingerprint="new")
    text = (tmp_path / "project.json").read_text(encoding="utf-8")
    assert text == json.dumps(project.model_copy(update={"precision_check": comparison}).model_dump(mode="json"), ensure_ascii=False) + "\n"
    assert [path.name for path in tmp_path.iterdir()] == ["project.json"]
