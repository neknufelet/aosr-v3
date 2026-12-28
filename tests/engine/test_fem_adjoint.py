"""第三階段固定薄層直解（#2208 第 2.2 塊）的求解、複對稱伴隨、殘差與兩把相對量尺。

真值不從產品拿：小題用手算的 2×2 複對稱矩陣，大題用這支檔自己逐元素組的八節點方塊房（法向、切向、質量分開，
另有貼材側邊分裂與跨布的聲壓差），再用 numpy 稠密解做中央差分。顯卡分解器是真算 complex64 的替身，
**只證明接線**；真顯卡 cuDSS 那一份要在本機跑。
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import weakref
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.config.full_solve import load_full_solve_settings
from aosr.config.paths import config_path
from aosr.physics import direct_api, fem_sweep
from aosr.physics.direct_api import (
    BackendSettings, BackendUnavailable, BasisMatrix, CoefficientKind, DirectContractError, DirectSolveError,
    DirectSolver, FixedModel, FixedModelError, SolverBackend, SweepInput, SweepResult, UnknownModelError,
    build_fixed_model, compare_sweeps, load_fixed_model, save_fixed_model, sweep_axis_digest,
)
from aosr.physics.fem_adjoint import (
    coefficient_cotangent, coefficient_sensitivity, gradient_differences, pressure_differences, real_objective_change,
)
from aosr.physics.fem_slabs import ColumnSweep, SlabSystem
from aosr.physics.fem_sweep import CpuSweep
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value

Complex = NDArray[np.complex128]
Real = NDArray[np.float64]
Sparse = csr_matrix[np.float64]

# 收解上限與修正目標沿用既有登記，這裡不另抄。
LIMIT = load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual
TARGET = contract_value("fem_gpu_refinement_target")
PRESSURE_RULER = contract_value("stage_three_direct_gpu_pressure_vs_cpu")
GRADIENT_RULER = contract_value("stage_three_direct_gpu_gradient_vs_cpu")

SOUND_SPEED = 343.0
DENSITY = 1.2
FREQUENCIES = (31.5, 63.0, 125.0)
CPU = BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=LIMIT, cpu_threads=1)
STIFFNESS, MASS, ADMITTANCE = CoefficientKind.STIFFNESS, CoefficientKind.MASS, CoefficientKind.ADMITTANCE


@pytest.fixture(autouse=True)
def clean_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """直解要在沒登記過 04 顯卡分解器的行程裡跑；同一支考卷行程裡別題留下的登記不算數。"""
    for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
        monkeypatch.setattr(fem_sweep._GpuFactory, name, None)
    monkeypatch.setattr(fem_sweep._GpuFactory, "short_of_target", [])


# ---- 顯卡替身 ----

class StrictFactor(SingleFactor):
    """nvmath 1.0.0 的 ``reset_operands`` 會核新運算元的形狀跟舊的相同（官方文件）；共用替身不核，這裡照真的擋。"""

    def reset_operands(self, *, a: csr_matrix[np.complex64] | None = None,
                       b: NDArray[np.complex64] | None = None) -> None:
        if b is not None and b.shape != self.b.shape:
            raise ValueError(f"operand shape mismatch: {b.shape} != {self.b.shape}")
        super().reset_operands(a=a, b=b)


Factory = Callable[[csr_matrix[np.complex64], NDArray[np.complex64]], SingleFactor]


def _factory(kind: type[SingleFactor] = StrictFactor) -> tuple[list[SingleFactor], Factory]:
    made: list[SingleFactor] = []

    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        made.append(kind(a, b))
        return made[-1]

    return made, factory


def _gpu(factory: Factory) -> BackendSettings:
    return BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=LIMIT, factor_factory=factory,
                           refinement_target=TARGET)


def _no_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime.preload_mkl()
    from pydiso import mkl_solver

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("選了顯卡卻用了處理器")

    monkeypatch.setattr(mkl_solver, "MKLPardisoSolver", refuse)


# ---- 案例 ----

@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """一題的固定模型，加上考卷自己那一份稠密矩陣（真值從這裡算，不經產品的組裝）。"""

    fixed: FixedModel
    stiffness: Real
    mass: Real
    bases: tuple[tuple[str, CoefficientKind, Real], ...]
    loads: Complex
    samples: Real
    coefficients: Complex
    frequencies: tuple[float, ...] = FREQUENCIES

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(key for key, _, _ in self.bases)


def _scale(kind: CoefficientKind, frequency_hz: float) -> complex:
    omega = 2.0 * math.pi * frequency_hz
    return {STIFFNESS: 1.0 + 0j, MASS: -((omega / SOUND_SPEED) ** 2) + 0j, ADMITTANCE: 1j * omega * DENSITY}[kind]


def _dense_system(case: Case, row: Complex, frequency_hz: float) -> Complex:
    matrix = np.asarray(case.stiffness + _scale(MASS, frequency_hz) * case.mass, dtype=np.complex128)
    for value, (_, kind, basis) in zip(row, case.bases, strict=True):
        neutral = 0.0 if kind is ADMITTANCE else 1.0
        matrix += _scale(kind, frequency_hz) * (complex(value) - neutral) * basis
    return matrix


def _dense_pressure(case: Case, row: Complex, frequency_hz: float) -> Complex:
    """[S, R]：稠密解，跟產品的稀疏組裝、分解器、伴隨都無關。"""
    solution = np.linalg.solve(_dense_system(case, row, frequency_hz), case.loads.T)
    return np.asarray((case.samples @ solution).T, dtype=np.complex128)


def _request(case: Case, model_id: str, *, need: bool, backend: BackendSettings = CPU,
             coefficients: Complex | None = None, frequencies: tuple[float, ...] | None = None) -> SweepInput:
    fixed = case.fixed
    return SweepInput(
        model_id=model_id, frequencies_hz=case.frequencies if frequencies is None else frequencies,
        frequency_unit="Hz", sources=fixed.source_keys, receivers=fixed.receiver_keys,
        coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units,
        coefficients=case.coefficients if coefficients is None else coefficients, need_derivative=need, backend=backend)


def _solve(case: Case, *, need: bool = True, backend: BackendSettings = CPU,
           coefficients: Complex | None = None) -> SweepResult:
    with DirectSolver() as solver:
        return solver.solve(_request(case, solver.open_model(case.fixed), need=need, backend=backend,
                                     coefficients=coefficients))


def _made_case(stiffness: Real, mass: Real, bases: tuple[tuple[str, CoefficientKind, Real], ...], *, loads: Complex,
               samples: Real, coefficients: Complex, points: Real, digest: str,
               frequencies: tuple[float, ...] = FREQUENCIES) -> Case:
    fixed = build_fixed_model(
        input_digest=digest, mesh_points=np.vstack([np.zeros((1, 3)), np.eye(3)]),
        mesh_cells=np.array([[0, 1, 2, 3]], dtype=np.int64), dof_points=points,
        stiffness=csr_matrix(stiffness), mass=csr_matrix(mass),
        bases=[BasisMatrix(key, kind, csr_matrix(matrix)) for key, kind, matrix in bases],
        loads={f"L{index}": row for index, row in enumerate(loads)},
        samples={f"P{index}": row for index, row in enumerate(samples)},
        sound_speed_m_s=SOUND_SPEED, density_kg_m3=DENSITY)
    return Case(fixed, stiffness, mass, bases, loads, samples, coefficients, frequencies)


# ---- 手算題：A = [[2+i, 1], [1, 3−i]]，行列式 6+i ----

DET = 6 + 1j
HAND_A = np.array([[2 + 1j, 1], [1, 3 - 1j]], dtype=np.complex128)
HAND_INVERSE = np.array([[3 - 1j, -1], [-1, 2 + 1j]], dtype=np.complex128) / DET
HAND_FREQUENCIES = (40.0, 100.0)


def _hand_case() -> Case:
    """虛部兩種來源：第一格是牆面導納 y＝1/(ωρ)（jωρ·y＝i），第二格是剛度係數 1−i。第三個係數只乘 −k²，值是 1（空氣）。

    兩個頻點的矩陣刻意一樣，導數只差各自的頻率倍率。聲源兩個、座位兩個，負載與取樣的倍率都不同，次序放錯就對不上。
    """
    corner, other = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    admittance = [1.0 / (2.0 * math.pi * f * DENSITY) for f in HAND_FREQUENCIES]
    return _made_case(
        np.array([[2.0, 1.0], [1.0, 3.0]]), np.zeros((2, 2)),
        (("wall", ADMITTANCE, corner), ("plate", STIFFNESS, other), ("air", MASS, other)),
        loads=np.array([[1, 0], [0, 5]], dtype=np.complex128), samples=np.array([[0.0, 1.0], [2.0, 0.0]]),
        coefficients=np.array([[y, 1 - 1j, 1] for y in admittance], dtype=np.complex128),
        points=np.zeros((2, 3)), digest="hand-2x2", frequencies=HAND_FREQUENCIES)


def _check_hand_answer(result: SweepResult) -> None:
    """聲壓 [頻, 聲源, 座位] 與導數 [頻, 聲源, 座位, 係數] 都是手算式。"""
    assert result.pressure[0, 0, 0] == pytest.approx(-1 / DET, rel=1e-14)
    assert result.dp_dc is not None
    first = (3 - 1j) / DET**2  # 第一個對角加實參數時，第一個聲源到第一個座位的導數
    for index, frequency in enumerate(HAND_FREQUENCIES):
        assert result.dp_dc[index, 0, 0, 0] == pytest.approx(_scale(ADMITTANCE, frequency) * first, rel=1e-14)
        for s, load in enumerate(([1, 0], [0, 5])):
            u = HAND_INVERSE @ np.array(load)
            for r, sample in enumerate(([0, 1], [2, 0])):
                w = HAND_INVERSE @ np.array(sample)
                assert result.pressure[index, s, r] == pytest.approx(complex(np.array(sample) @ u), rel=1e-14)
                expected = (-_scale(ADMITTANCE, frequency) * w[0] * u[0], -w[1] * u[1],
                            -_scale(MASS, frequency) * w[1] * u[1])
                assert list(result.dp_dc[index, s, r]) == [pytest.approx(complex(v), rel=1e-14) for v in expected]


def test_hand_matrix_pressure_transpose_and_derivative() -> None:
    case = _hand_case()
    assert np.allclose(_dense_system(case, case.coefficients[0], HAND_FREQUENCIES[0]), HAND_A, rtol=0, atol=1e-15)
    result = _solve(case)
    _check_hand_answer(result)
    assert result.pressure.shape == (2, 2, 2) and result.dp_dc is not None and result.dp_dc.shape == (2, 2, 2, 3)


Sensitivity = Callable[..., Complex]


def _mutants() -> dict[str, Sensitivity]:
    """五種植錯：收的參數跟正式那一支相同。"""
    samples = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.complex128)
    hermitian = np.asarray(np.linalg.solve(HAND_A.conj().T, samples.T), dtype=np.complex128)
    right = coefficient_sensitivity
    return {
        "伴隨取了共軛": lambda u, w, blocks, scales: right(u, w.conj(), blocks, scales),
        "正向取了共軛": lambda u, w, blocks, scales: right(u.conj(), w, blocks, scales),
        "解共軛轉置那一題": lambda u, w, blocks, scales: right(u, hermitian, blocks, scales),
        "漏了負號": lambda u, w, blocks, scales: -right(u, w, blocks, scales),
        "聲源與座位對調": lambda u, w, blocks, scales: right(u, w, blocks, scales).transpose(1, 0, 2),
    }


@pytest.mark.parametrize("name", list(_mutants()))
def test_wrong_conjugate_or_transpose_is_red(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(direct_api, "coefficient_sensitivity", _mutants()[name])
    with pytest.raises(AssertionError):
        _check_hand_answer(_solve(_hand_case()))


# ---- 較大的合成房：八節點方塊，x0 牆前三片薄層，y 向分 b、a 兩區 ----

SLABS, SPLIT = 3, 2
X = np.concatenate([[0.0, 0.05, 0.1, 0.15], 0.15 + 0.35 * np.arange(1, 7)])
Y = 0.36 * np.arange(6)
Z = 0.3 * np.arange(6)
Dof = tuple[int, int, int, bool, bool]
Entries = dict[tuple[int, int], float]


def _line(length: float) -> tuple[Real, Real]:
    return np.array([[1.0, -1.0], [-1.0, 1.0]]) / length, np.array([[2.0, 1.0], [1.0, 2.0]]) * length / 6.0


class _Assembly:
    """逐元素累加；自由度可以同一點兩份（貼材側邊一份、布的牆側一份）。"""

    def __init__(self, *, side: bool, cloth: int | None) -> None:
        self.side, self.cloth = side, cloth
        self.numbers: dict[Dof, int] = {}
        self.parts: dict[str, Entries] = {}

    def dof(self, element: tuple[int, int, int], corner: tuple[int, int, int]) -> int:
        i, j, _ = element
        a, b, c = (e + d for e, d in zip(element, corner, strict=True))
        lined = i < SLABS and j < SPLIT
        beside = self.side and lined and b == SPLIT and a < SLABS
        behind = self.cloth is not None and lined and a == self.cloth and i < self.cloth and (b < SPLIT or self.side)
        return self.numbers.setdefault((a, b, c, beside, behind), len(self.numbers))

    def add(self, name: str, rows: list[int], block: NDArray[np.floating]) -> None:
        target = self.parts.setdefault(name, {})
        for r, row in enumerate(rows):
            for c, column in enumerate(rows):
                target[row, column] = target.get((row, column), 0.0) + float(block[r, c])

    def dense(self, name: str) -> Real:
        size = len(self.numbers)
        matrix = np.zeros((size, size))
        for (row, column), value in self.parts[name].items():
            matrix[row, column] = value
        return matrix


CORNERS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def _assemble(*, side: bool, cloth: int | None) -> tuple[_Assembly, list[tuple[str, CoefficientKind]]]:
    work, kinds = _Assembly(side=side, cloth=cloth), dict[str, CoefficientKind]()
    size = (len(X) - 1, len(Y) - 1, len(Z) - 1)
    for i, j, k in np.ndindex(*size):
        (kx, mx), (ky, my), (kz, mz) = _line(X[i + 1] - X[i]), _line(Y[j + 1] - Y[j]), _line(Z[k + 1] - Z[k])
        normal = np.kron(kx, np.kron(my, mz))
        tangent = np.kron(mx, np.kron(ky, mz) + np.kron(my, kz))
        inertia = np.kron(mx, np.kron(my, mz))
        dofs = [work.dof((i, j, k), corner) for corner in CORNERS]
        work.add("K", dofs, normal + tangent)
        work.add("M", dofs, inertia)
        zone = "b" if j < SPLIT else "a"
        if i < SLABS:
            for name, kind, block in ((f"{zone}/s{i}/normal", STIFFNESS, normal),
                                      (f"{zone}/s{i}/tangent", STIFFNESS, tangent), (f"{zone}/s{i}/mass", MASS, inertia)):
                kinds[name] = kind
                work.add(name, dofs, block)
        for at, name in ((0, f"{zone}/wall"), (size[0] - 1, "xL/wall")):
            if i == at:
                face = [d for d, corner in zip(dofs, CORNERS, strict=True) if corner[0] == (0 if at == 0 else 1)]
                kinds[name] = ADMITTANCE
                work.add(name, face, np.kron(my, mz))
        jumps = [("b/side", (i, j + 1, k), 1, np.kron(mx, mz))] if side and i < SLABS and j == SPLIT - 1 else []
        if cloth is not None and i == cloth - 1 and j < SPLIT:
            jumps.append(("b/cloth", (i + 1, j, k), 0, np.kron(my, mz)))
        for name, neighbour, axis, area in jumps:
            near = [work.dof((i, j, k), corner) for corner in CORNERS if corner[axis] == 1]
            far = [work.dof(neighbour, corner) for corner in CORNERS if corner[axis] == 0]
            kinds[name] = ADMITTANCE
            work.add(name, near + far, np.block([[area, -area], [-area, area]]))
    return work, sorted(kinds.items())


def _cotton(frequency_hz: float) -> tuple[complex, complex]:
    return 1.0 / (1.3 - 1.1j * 100.0 / frequency_hz), 1.25 - 0.2j


def _coefficient(name: str, kind: CoefficientKind, frequency_hz: float, material: str) -> complex:
    """體積型：第三片只有一半是棉；活塞型：b 區前兩片被板佔滿、第三片剩四成空氣；其餘照體積型。"""
    a_w, m_w = _cotton(frequency_hz)
    zone, part = name.split("/")[0], name.split("/", 1)[1]
    impedance = SOUND_SPEED * DENSITY
    if part == "side":  # 板不接旁邊空氣；棉接回去（導納放大）
        return 0.0 if material == "piston" else 200.0 / impedance
    if part == "cloth":
        return 1.0 / (impedance * (0.8 + 0.3j * frequency_hz / 100.0))
    if kind is ADMITTANCE:
        piston = zone == "b" and material == "piston"
        return 1.0 / (impedance * ((1.5 - 2.0j) if piston else (12.0 - 4.0j)))
    slab, term = int(part[1]), part.split("/")[1]
    if zone == "b" and material == "piston":
        air = 0.4 if slab == SLABS - 1 else 0.0
        return 1.0 if term == "normal" else air
    wool = 0.5 if slab == SLABS - 1 else 1.0
    return {"normal": 1.0 / (1.0 - wool + wool / a_w), "tangent": 1.0 - wool + wool * a_w,
            "mass": 1.0 - wool + wool * m_w}[term]


ROOMS: Mapping[str, tuple[bool, int | None]] = {
    "volume": (False, None), "piston": (True, None), "cloth": (True, 2)}


@lru_cache(maxsize=None)
def _room(material: str) -> Case:
    side, cloth = ROOMS[material]
    work, kinds = _assemble(side=side, cloth=cloth)
    size = len(work.numbers)
    points = np.zeros((size, 3))
    for (a, b, c, _, _), number in work.numbers.items():
        points[number] = X[a], Y[b], Z[c]
    # 封死的小腔：兩個自由度跟整間房不相連，它的係數導數真值剛好是零（零參考那一條用）。
    sealed = np.array([[2.0, -1.0], [-1.0, 2.0]])

    def widened(matrix: Real, corner: Real) -> Real:
        full = np.zeros((size + 2, size + 2))
        full[:size, :size], full[size:, size:] = matrix, corner
        return full

    empty = np.zeros((2, 2))
    bases = [(name, kind, widened(work.dense(name), empty)) for name, kind in kinds]
    bases.append(("sealed/normal", STIFFNESS, widened(np.zeros((size, size)), sealed)))

    def cell(i: int, j: int, k: int, weights: tuple[float, float, float]) -> Real:
        row = np.zeros(size + 2)
        for corner in CORNERS:
            row[work.dof((i, j, k), corner)] = math.prod(
                w if bit else 1.0 - w for w, bit in zip(weights, corner, strict=True))
        return row

    sources = 4.0 * math.pi * np.array([cell(5, 1, 1, (0.2, 0.7, 0.4)), cell(5, 3, 2, (0.6, 0.1, 0.8))])
    receivers = np.array([cell(3 + n % 4, n % 5, (2 * n + 1) % 5, (0.1 * n, 0.9 - 0.1 * n, 0.35)) for n in range(7)])
    coefficients = np.array([[1.7 - 0.3j if name == "sealed/normal" else _coefficient(name, kind, f, material)
                              for name, kind, _ in bases] for f in FREQUENCIES], dtype=np.complex128)
    return _made_case(widened(work.dense("K"), sealed), widened(work.dense("M"), np.eye(2) * 0.1), tuple(bases),
                      loads=sources.astype(np.complex128), samples=receivers, coefficients=coefficients,
                      points=np.vstack([points, np.zeros((2, 3))]), digest=f"synthetic-{material}")


@lru_cache(maxsize=None)
def _room_answer(material: str) -> SweepResult:
    return _solve(_room(material))


def _slab_system(case: Case) -> SlabSystem:
    return direct_api.slab_system(case.fixed)


@pytest.mark.parametrize("material", list(ROOMS))
def test_system_is_complex_symmetric_not_hermitian(material: str) -> None:
    case, rng = _room(material), np.random.default_rng(2208)
    slabs = _slab_system(case)
    size = case.stiffness.shape[0]
    x, y = (np.asarray(rng.normal(size=size) + 1j * rng.normal(size=size), dtype=np.complex128) for _ in range(2))
    for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
        system = slabs.system(row, frequency)
        np.testing.assert_allclose(system.toarray(), _dense_system(case, row, frequency), rtol=1e-12, atol=1e-13)
        ax, ay = (np.asarray(system @ v, dtype=np.complex128) for v in (x, y))
        left, right = complex(np.sum(x * ay)), complex(np.sum(y * ax))
        assert abs(left - right) <= 1e-12 * abs(left)
        # 取了共軛的寫法一定不過：xᴴAy 不等於 yᴴAx，也不等於它的共軛（那是共軛對稱才有的事）。
        left, right = complex(np.sum(x.conj() * ay)), complex(np.sum(y.conj() * ax))
        assert min(abs(left - right), abs(left - right.conjugate())) > 1e-3 * abs(left)


def test_air_filled_slabs_equal_the_model_without_slabs() -> None:
    case = _room("volume")
    plain = _made_case(case.stiffness, case.mass, tuple(b for b in case.bases if b[1] is ADMITTANCE),
                       loads=case.loads, samples=case.samples, coefficients=np.zeros((3, 3), dtype=np.complex128),
                       points=np.asarray(case.fixed.dof_points), digest="no-slabs")
    walls = [index for index, (_, kind, _) in enumerate(case.bases) if kind is ADMITTANCE]
    plain = dataclasses.replace(plain, coefficients=case.coefficients[:, walls].copy())
    air = np.ones_like(case.coefficients)
    air[:, walls] = case.coefficients[:, walls]
    for row, wall_row, frequency in zip(air, plain.coefficients, FREQUENCIES, strict=True):
        filled, bare = _slab_system(case).system(row, frequency), _slab_system(plain).system(wall_row, frequency)
        for name in ("data", "indices", "indptr"):  # 逐位相同，不是接近
            assert np.array_equal(getattr(filled, name), getattr(bare, name)), name
    np.testing.assert_allclose(_solve(case, need=False, coefficients=air).pressure,
                               _solve(plain, need=False).pressure, rtol=1e-12)
    # 反面：只要有一片不是空氣，兩邊就不同。
    air[0, 0] = 0.9
    assert not np.array_equal(_slab_system(case).system(air[0], FREQUENCIES[0]).data,
                              _slab_system(plain).system(plain.coefficients[0], FREQUENCIES[0]).data)


def _central_difference(case: Case, index: int, k: int, direction: complex) -> Complex:
    """[S, R]：第 k 個係數沿實或虛方向的中央差分；導納的步長照空氣阻抗的倒數縮。"""
    size = 1.0 / (SOUND_SPEED * DENSITY) if case.bases[k][1] is ADMITTANCE else 1.0
    step = 1e-4 * max(size, abs(case.coefficients[index, k])) * direction
    high, low = case.coefficients[index].copy(), case.coefficients[index].copy()
    high[k] += step
    low[k] -= step
    frequency = case.frequencies[index]
    change = _dense_pressure(case, high, frequency) - _dense_pressure(case, low, frequency)
    return np.asarray(change / (2.0 * step), dtype=np.complex128)


@pytest.mark.parametrize("material", list(ROOMS))
def test_every_coefficient_matches_independent_central_difference(material: str) -> None:
    """每一頻、每一個係數，沿實軸與虛軸各差分一次；全部聲源×座位排成向量比長度，≤ 1e-6。零參考只收同零。"""
    case, result = _room(material), _room_answer(material)
    assert result.dp_dc is not None
    zero_references = set()
    for index in range(len(FREQUENCIES)):
        np.testing.assert_allclose(result.pressure[index], _dense_pressure(case, case.coefficients[index],
                                                                           FREQUENCIES[index]), rtol=1e-10)
        for k, key in enumerate(case.keys):
            for direction in (1.0 + 0j, 1j):
                truth = _central_difference(case, index, k, direction)
                length = float(np.linalg.norm(truth))
                if length == 0.0:
                    zero_references.add(key)
                    assert not np.any(result.dp_dc[index, :, :, k]), key
                    continue
                assert float(np.linalg.norm(result.dp_dc[index, :, :, k] - truth)) / length <= 1e-6, (key, index)
    assert zero_references == {"sealed/normal"}


def test_nine_columns_report_their_own_residual_and_are_reciprocal() -> None:
    """九欄各有各的殘差；互易：同一次分解的伴隨解乘負載（wᵀL）就是聲壓。"""
    case = _room("cloth")
    fixed, slabs = case.fixed, _slab_system(case)
    names, columns = tuple(f"q{i}" for i in range(9)), [*case.loads, *case.samples.astype(np.complex128)]
    system = slabs.system(case.coefficients[1], FREQUENCIES[1])
    sweep = ColumnSweep(CPU)
    try:
        solved = sweep.solve(system, columns, names=names, frequency_hz=FREQUENCIES[1])
    finally:
        sweep.close()
    # 殘差逐欄各報各的，量法跟 fem_sweep 同一條：不是只報最大、不是補零。
    expected = [float(np.linalg.norm(b - system @ solved.solutions[:, q]) / np.linalg.norm(b)) for q, b in enumerate(columns)]
    assert list(solved.residuals) == expected and len(set(expected)) == len(expected)
    forward, adjoint = solved.solutions[:, :2], solved.solutions[:, 2:]
    np.testing.assert_allclose(case.loads @ adjoint, (fixed.samples @ forward).T, rtol=1e-10)


# ---- 逐欄殘差、2／9／2 欄切換、每頻一次分解 ----

SOURCE_NAMES = ("source:L0", "source:L1")
ALL_NAMES = (*SOURCE_NAMES, *(f"receiver:P{i}" for i in range(7)))


@pytest.fixture
def cpu_factorizations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """記 pydiso 每一次建構（只排序）、分解與解。"""
    runtime.preload_mkl()
    from pydiso import mkl_solver

    calls: list[str] = []

    class Counted(mkl_solver.MKLPardisoSolver):
        def __init__(self, A: csr_matrix[np.complex128], matrix_type: str | int | None = None, factor: bool = True,
                     verbose: bool = False) -> None:
            calls.append("plan")
            super().__init__(A, matrix_type=matrix_type, factor=factor, verbose=verbose)

        def refactor(self, A: csr_matrix[np.complex128]) -> None:
            calls.append("factor")
            super().refactor(A)

        def solve(self, b: Complex, x: Complex | None = None, transpose: bool = False) -> Complex:
            calls.append("solve")
            return super().solve(b, x, transpose)

    monkeypatch.setattr(mkl_solver, "MKLPardisoSolver", Counted)
    return calls


def _check_value_then_gradient_then_value(case: Case, backend: BackendSettings) -> list[SweepResult]:
    results = []
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        for need in (False, True, False):
            result = solver.solve(_request(case, model_id, need=need, backend=backend))
            names = ALL_NAMES if need else SOURCE_NAMES
            assert result.residual_names == names and result.residual.shape == (len(FREQUENCIES), len(names))
            assert np.all(result.residual > 0.0) and np.all(result.residual <= LIMIT)
            assert result.worst_residual == float(np.max(result.residual))
            assert (result.dp_dc is None) is (not need)
            results.append(result)
    np.testing.assert_allclose(results[0].pressure, results[1].pressure, rtol=1e-9)
    np.testing.assert_allclose(results[2].pressure, results[1].pressure, rtol=1e-9)
    return results


def test_cpu_switches_two_nine_two_columns_with_one_factorization_each(cpu_factorizations: list[str]) -> None:
    results = _check_value_then_gradient_then_value(_room("piston"), CPU)
    count = len(FREQUENCIES)
    # 處理器一欄一欄解：同一個物件撐全程，只求值那兩次一欄伴隨都沒解。
    assert cpu_factorizations.count("plan") == 1
    assert cpu_factorizations.count("factor") == 3 * count
    assert cpu_factorizations.count("solve") == (2 + 9 + 2) * count
    assert all(result.refinement_steps == (0,) * count and result.short_of_target_hz == () for result in results)


def test_gpu_rebuilds_for_two_nine_two_columns_and_still_factors_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """替身照真的擋「換欄數」：欄數一變就把舊的放掉、照同一個結構重建；每頻仍只分解一次。只證明接線。"""
    _no_cpu(monkeypatch)
    made, factory = _factory()
    results = _check_value_then_gradient_then_value(_room("piston"), _gpu(factory))
    assert [factor.b.shape[1] for factor in made] == [2, 9, 2]
    for factor in made:
        assert factor.plans == 1 and factor.factorizations == len(FREQUENCIES) and factor.freed
    for result in results:
        assert len(result.refinement_steps) == len(FREQUENCIES) and min(result.refinement_steps) >= 1
        assert result.short_of_target_hz == () and np.all(result.residual <= TARGET)


def test_same_width_calls_keep_one_gpu_factor() -> None:
    made, factory = _factory()
    case = _room("volume")
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        whole = solver.solve(_request(case, model_id, need=True, backend=_gpu(factory)))
        # 逐頻分塊送，拼起來跟整條一樣；不重建、不重新排序。
        for index, frequency in enumerate(FREQUENCIES):
            part = solver.solve(_request(case, model_id, need=True, backend=_gpu(factory), frequencies=(frequency,),
                                         coefficients=case.coefficients[index:index + 1].copy()))
            assert part.dp_dc is not None and whole.dp_dc is not None
            np.testing.assert_allclose(part.pressure[0], whole.pressure[index], rtol=1e-9)
            np.testing.assert_allclose(part.dp_dc[0], whole.dp_dc[index], rtol=1e-8, atol=1e-14)
    assert len(made) == 1 and made[0].plans == 1 and made[0].factorizations == 2 * len(FREQUENCIES)


class _ShortFactor(StrictFactor):
    """修正每次只補到剩 2e-4：修得到收解上限、到不了 2^-40 之前就停在平台上。"""

    def solve(self) -> NDArray[np.complex64]:
        exact = super().solve()
        if self.calls > 3:
            return np.zeros_like(exact)
        return np.asarray(exact * np.float32(1.0 - 2e-4), dtype=np.complex64)


def test_frequencies_short_of_the_target_are_listed_not_hidden() -> None:
    _, factory = _factory(_ShortFactor)
    case = _room("volume")
    with DirectSolver() as solver:
        request = _request(case, solver.open_model(case.fixed), need=False, backend=_gpu(factory),
                           frequencies=FREQUENCIES[:1], coefficients=case.coefficients[:1].copy())
        result = solver.solve(request)
    assert result.short_of_target_hz == FREQUENCIES[:1]
    assert result.refinement_steps == (fem_sweep.MAX_REFINEMENT_STEPS,)
    assert TARGET < result.worst_residual <= LIMIT


# ---- 單欄超界、非有限、分解失敗：立刻停、點名、釋放 ----

BAD_COLUMN, BAD_FREQUENCY = 5, FREQUENCIES[1]


def _spoil(monkeypatch: pytest.MonkeyPatch, change: Callable[[Complex], Complex]) -> list[float]:
    """處理器第二頻的第六欄（座位 P3）換成壞的；回真的解過的頻率。"""
    original, seen = CpuSweep.solve, list[float]()

    def solve(self: CpuSweep, system: csr_matrix[np.complex128], loads: list[Complex],
              frequency_hz: float) -> list[Complex]:
        seen.append(frequency_hz)
        columns = original(self, system, loads, frequency_hz)
        if frequency_hz == BAD_FREQUENCY and len(columns) > BAD_COLUMN:
            columns[BAD_COLUMN] = change(columns[BAD_COLUMN])
        return columns

    monkeypatch.setattr(CpuSweep, "solve", solve)
    return seen


@pytest.mark.parametrize("change", [lambda u: u * (1.0 + 1e-6), lambda u: u * np.nan, lambda u: u * np.inf],
                         ids=["over-limit", "nan", "inf"])
def test_one_bad_column_stops_names_it_and_releases(monkeypatch: pytest.MonkeyPatch,
                                                    change: Callable[[Complex], Complex]) -> None:
    seen = _spoil(monkeypatch, change)
    case = _room("volume")
    with DirectSolver() as solver, np.errstate(invalid="ignore"):
        model_id = solver.open_model(case.fixed)
        with pytest.raises(DirectSolveError, match=rf"{BAD_FREQUENCY} Hz.*receiver:P3"):
            solver.solve(_request(case, model_id, need=True))
        assert seen == list(FREQUENCIES[:2])  # 第三頻沒有再算
        with pytest.raises(UnknownModelError):
            solver.solve(_request(case, model_id, need=False))


class _StuckColumn(StrictFactor):
    """第六欄永遠解成零：修正不會前進。"""

    def solve(self) -> NDArray[np.complex64]:
        solution = super().solve()
        if solution.shape[1] > BAD_COLUMN:
            solution[:, BAD_COLUMN] = 0
        return solution


def test_gpu_bad_column_is_named_too(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_cpu(monkeypatch)
    made, factory = _factory(_StuckColumn)
    case = _room("volume")
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        with pytest.raises(DirectSolveError, match=rf"{FREQUENCIES[0]} Hz.*receiver:P3"):
            solver.solve(_request(case, model_id, need=True, backend=_gpu(factory)))
        assert [factor.freed for factor in made] == [True]
        with pytest.raises(UnknownModelError):
            solver.solve(_request(case, model_id, need=True, backend=_gpu(factory)))


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_the_sweep_itself_releases_and_closes_after_a_failure(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """不靠外層的 DirectSolver 收尾：單用掃頻這一層，解壞了也要自己放掉分解器、不再收題。"""
    freed: list[str] = []
    monkeypatch.setattr(CpuSweep, "solve", lambda self, system, loads, frequency_hz: [np.zeros(1, dtype=np.complex128)])
    close = CpuSweep.close

    def closing(self: CpuSweep) -> None:
        freed.append("cpu")
        close(self)

    monkeypatch.setattr(CpuSweep, "close", closing)

    class Dead(StrictFactor):
        def solve(self) -> NDArray[np.complex64]:
            return np.zeros_like(super().solve())

    made, factory = _factory(Dead)
    sweep = ColumnSweep(CPU if device == "cpu" else _gpu(factory))
    one, load = csr_matrix(np.ones((1, 1), dtype=np.complex128)), np.ones(1, dtype=np.complex128)
    with pytest.raises(DirectSolveError, match=r"50\.0 Hz.*右側 q"):
        sweep.solve(one, [load], names=("q",), frequency_hz=50.0)
    assert (freed == ["cpu"] and not made) if device == "cpu" else [factor.freed for factor in made] == [True]
    with pytest.raises(DirectSolveError, match="已關閉"):
        sweep.solve(one, [load], names=("q",), frequency_hz=50.0)


def test_residual_limit_mutant_beyond_tolerance_is_red(monkeypatch: pytest.MonkeyPatch) -> None:
    """1×1 的 A＝1、b＝1、解 1−δ：殘差就是 δ。上限內推一點收，外推一點停。"""
    one = csr_matrix(np.ones((1, 1), dtype=np.complex128))
    for factor, accepted in ((1.0 - MUTANT_MARGIN, True), (1.0 + MUTANT_MARGIN, False)):
        answer = np.array([1.0 - LIMIT * factor], dtype=np.complex128)
        monkeypatch.setattr(CpuSweep, "solve", lambda self, system, loads, frequency_hz: [answer])
        sweep = ColumnSweep(CPU)
        if accepted:
            solved = sweep.solve(one, [np.ones(1, dtype=np.complex128)], names=("q",), frequency_hz=50.0)
            assert solved.residuals[0] == pytest.approx(LIMIT * factor, rel=1e-6)
        else:
            with pytest.raises(DirectSolveError, match=r"50\.0 Hz.*右側 q"):
                sweep.solve(one, [np.ones(1, dtype=np.complex128)], names=("q",), frequency_hz=50.0)
        sweep.close()


def test_unsymmetric_values_cannot_slip_past_the_residual() -> None:
    """伴隨要靠 A 轉置等於 A；分解器只看上三角，數值不對稱時解對不上整張矩陣，殘差會攔下。"""
    case = _hand_case()
    lopsided = dataclasses.replace(case, fixed=build_fixed_model(
        input_digest="lopsided", mesh_points=case.fixed.mesh_points, mesh_cells=case.fixed.mesh_cells,
        dof_points=case.fixed.dof_points, stiffness=csr_matrix(np.array([[2.0, 1.0], [1.001, 3.0]])),
        mass=csr_matrix((2, 2), dtype=np.float64),
        bases=[BasisMatrix(key, kind, csr_matrix(matrix)) for key, kind, matrix in case.bases],
        loads={"L0": case.loads[0], "L1": case.loads[1]}, samples={"P0": case.samples[0], "P1": case.samples[1]},
        sound_speed_m_s=SOUND_SPEED, density_kg_m3=DENSITY))
    with pytest.raises(DirectSolveError, match="殘差失常"):
        _solve(lopsided)


# ---- 稀疏形狀 ----

@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_changed_sparsity_is_refused_even_with_the_same_entry_count(device: str) -> None:
    """非零格數一樣、位置不同：pydiso 只比格數看不出來，這裡要擋；欄數切換重建之後也照第一次的結構擋。"""
    _, factory = _factory()
    sweep = ColumnSweep(CPU if device == "cpu" else _gpu(factory))
    base = np.diag(np.array([2 + 1j, 3, 4, 5], dtype=np.complex128))
    first, moved = base.copy(), base.copy()
    first[0, 1] = first[1, 0] = 1
    moved[2, 3] = moved[3, 2] = 1
    loads = [np.ones(4, dtype=np.complex128), np.arange(1, 5).astype(np.complex128)]
    try:
        sweep.solve(csr_matrix(first), loads, names=("a", "b"), frequency_hz=40.0)
        for columns in (2, 1):
            with pytest.raises(DirectContractError, match="非零位置"):
                sweep.solve(csr_matrix(moved), loads[:columns], names=("a", "b")[:columns], frequency_hz=50.0)
        sweep.solve(csr_matrix(first), loads[:1], names=("a",), frequency_hz=50.0)
    finally:
        sweep.close()


def test_exact_cancellation_keeps_the_entry() -> None:
    """係數剛好把某一格抵成零：位置照留（值是零），第二頻照樣解得對。固定矩陣彼此相消（1 與 −1）也不能把位置弄丟。"""
    coupling = np.array([[0.0, -1.0], [-1.0, 0.0]])
    case = _made_case(np.array([[2.0, 1.0], [1.0, 3.0]]), np.zeros((2, 2)), (("link", STIFFNESS, coupling),),
                      loads=np.array([[1, 1]], dtype=np.complex128), samples=np.array([[1.0, 1.0]]),
                      coefficients=np.array([[1 + 1j], [2], [1]], dtype=np.complex128), points=np.zeros((2, 3)),
                      digest="cancel")
    system = _slab_system(case).system(case.coefficients[1], FREQUENCIES[1])
    assert system.nnz == 4 and system[0, 1] == 0
    result = _solve(case)
    assert result.pressure[1, 0, 0] == pytest.approx(1 / 2 + 1 / 3, rel=1e-14)
    assert result.dp_dc is not None and result.dp_dc[1, 0, 0, 0] == pytest.approx(2 * (1 / 2) * (1 / 3), rel=1e-14)


# ---- 識別與釋放 ----

def test_closed_or_reopened_models_get_new_identities() -> None:
    case = _hand_case()
    solver = DirectSolver()
    first, twin = solver.open_model(case.fixed), solver.open_model(case.fixed)
    assert first != twin and str(case.fixed.digest) not in first
    _check_hand_answer(solver.solve(_request(case, first, need=True)))
    solver.close_model(first)
    solver.close_model(first)  # 收尾可以重複叫
    with pytest.raises(UnknownModelError):
        solver.solve(_request(case, first, need=True))
    with pytest.raises(UnknownModelError):
        solver.close_model("direct-model:never-issued")
    _check_hand_answer(solver.solve(_request(case, twin, need=True)))
    again = solver.open_model(case.fixed)
    assert again not in (first, twin)
    solver.close()
    for old in (first, twin, again):
        with pytest.raises(UnknownModelError):
            solver.solve(_request(case, old, need=True))
    with pytest.raises(DirectSolveError, match="已關閉"):
        solver.open_model(case.fixed)


def test_close_drops_the_cpu_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    alive: list[weakref.ref[CpuSweep]] = []
    original = CpuSweep.__init__

    def remember(self: CpuSweep, anchor: csr_matrix[np.complex128], *, threads: int) -> None:
        original(self, anchor, threads=threads)
        alive.append(weakref.ref(self))

    monkeypatch.setattr(CpuSweep, "__init__", remember)
    case = _hand_case()
    solver = DirectSolver()
    model_id = solver.open_model(case.fixed)
    solver.solve(_request(case, model_id, need=True))
    assert len(alive) == 1 and alive[0]() is not None
    solver.close_model(model_id)
    assert alive[0]() is None


def test_interruption_releases_the_factor_and_the_identity() -> None:
    class Interrupted(StrictFactor):
        def factorize(self) -> None:
            if self.factorizations == 1:
                raise KeyboardInterrupt
            super().factorize()

    made, factory = _factory(Interrupted)
    case = _room("volume")
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        with pytest.raises(KeyboardInterrupt):
            solver.solve(_request(case, model_id, need=True, backend=_gpu(factory)))
        assert len(made) == 1 and made[0].freed
        with pytest.raises(UnknownModelError):
            solver.solve(_request(case, model_id, need=True))


def test_changing_the_backend_frees_the_previous_one() -> None:
    made, factory = _factory()
    case = _room("volume")
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        gpu = solver.solve(_request(case, model_id, need=False, backend=_gpu(factory)))
        assert not made[0].freed
        cpu = solver.solve(_request(case, model_id, need=False))
        assert made[0].freed
    assert (gpu.backend, cpu.backend) == (SolverBackend.GPU_CUDSS, SolverBackend.CPU_PYDISO)


# ---- 裝置：未實作明拒、不退回處理器 ----

def test_native_double_precision_gpu_is_refused_and_leaves_the_model_open(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _hand_case()
    native = BackendSettings(backend=SolverBackend.GPU_FP64_NATIVE, max_relative_residual=LIMIT)
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        with monkeypatch.context() as patch:
            _no_cpu(patch)
            with pytest.raises(BackendUnavailable, match="#2205"):
                solver.solve(_request(case, model_id, need=True, backend=native))
        _check_hand_answer(solver.solve(_request(case, model_id, need=True)))


def test_broken_gpu_is_an_error_not_a_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_cpu(monkeypatch)

    def broken(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        raise OSError("libcudss.so: cannot open shared object file")

    with pytest.raises(BackendUnavailable, match="libcudss"):
        _solve(_hand_case(), backend=_gpu(broken))


def test_direct_solve_refuses_a_process_registered_for_stage_four(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """登記過 04 顯卡分解器的行程會再拿一次內鎖：兩層套取，明拒。"""
    made, factory = _factory()
    monkeypatch.setattr(fem_sweep._GpuFactory, "lock_path", tmp_path / "gpu.lock")
    monkeypatch.setattr(fem_sweep._GpuFactory, "max_relative_residual", LIMIT)
    with pytest.raises(BackendUnavailable, match="獨立"):
        _solve(_hand_case(), backend=_gpu(factory))
    assert made == [] and not (tmp_path / "gpu.lock").exists()


@pytest.mark.parametrize("fields", [
    {"backend": SolverBackend.CPU_PYDISO},
    {"backend": SolverBackend.CPU_PYDISO, "cpu_threads": 0},
    {"backend": SolverBackend.CPU_PYDISO, "cpu_threads": 1, "refinement_target": TARGET},
    {"backend": SolverBackend.CPU_PYDISO, "cpu_threads": 1, "max_relative_residual": math.nan},
    {"backend": SolverBackend.CPU_PYDISO, "cpu_threads": 1, "max_relative_residual": 0.0},
    {"backend": SolverBackend.GPU_CUDSS},
    {"backend": SolverBackend.GPU_CUDSS, "factor_factory": StrictFactor},
    {"backend": SolverBackend.GPU_CUDSS, "refinement_target": TARGET},
    {"backend": SolverBackend.GPU_CUDSS, "factor_factory": StrictFactor, "refinement_target": 2.0 * LIMIT},
    {"backend": SolverBackend.GPU_CUDSS, "factor_factory": StrictFactor, "refinement_target": TARGET, "cpu_threads": 2},
    {"backend": "cpu_pydiso", "cpu_threads": 1},
])
def test_backend_settings_must_be_complete_and_unambiguous(fields: dict[str, object]) -> None:
    build: Callable[..., BackendSettings] = BackendSettings
    with pytest.raises(DirectContractError):
        build(**{"max_relative_residual": LIMIT, **fields})


# ---- 求值輸入與結果 ----

def _changed(request: SweepInput, **fields: object) -> SweepInput:
    replace: Callable[..., SweepInput] = dataclasses.replace
    return replace(request, **fields)


BAD_INPUTS: Mapping[str, dict[str, object]] = {
    "頻率反序": {"frequencies_hz": HAND_FREQUENCIES[::-1]},
    "頻率重複": {"frequencies_hz": (40.0, 40.0)},
    "頻率少一格": {"frequencies_hz": (40.0,)},
    "頻率非正": {"frequencies_hz": (0.0, 40.0)},
    "頻率非有限": {"frequencies_hz": (40.0, math.inf)},
    "頻率單位": {"frequency_unit": "kHz"},
    "聲源同長反序": {"sources": ("L1", "L0")},
    "聲源重鍵": {"sources": ("L0", "L0")},
    "座位同長反序": {"receivers": ("P1", "P0")},
    "係數同長錯序": {"coefficient_keys": ("plate", "wall", "air")},
    "係數單位": {"coefficient_units": ("Pa*s/m", "1", "1")},
    "係數少一欄": {"coefficients": np.ones((2, 2), dtype=np.complex128)},
    "係數轉置": {"coefficients": np.ones((3, 2), dtype=np.complex128)},
    "係數非有限": {"coefficients": np.full((2, 3), np.nan, dtype=np.complex128)},
    "係數單精度": {"coefficients": np.ones((2, 3), dtype=np.complex64)},
    "版本": {"version": "SweepInput.v2"},
    "導數旗標": {"need_derivative": 1},
}


@pytest.mark.parametrize("name", list(BAD_INPUTS))
def test_bad_sweep_input_is_refused_and_leaves_the_model_open(name: str) -> None:
    case = _hand_case()
    with DirectSolver() as solver:
        good = _request(case, solver.open_model(case.fixed), need=True)
        with pytest.raises(DirectContractError):
            solver.solve(_changed(good, **BAD_INPUTS[name]))
        _check_hand_answer(solver.solve(good))


def test_later_changes_to_caller_arrays_do_not_reach_the_snapshot() -> None:
    case = _hand_case()
    loads, samples = case.loads.copy(), case.samples.copy()
    stiffness = csr_matrix(case.stiffness)
    fixed = build_fixed_model(
        input_digest="hand-2x2", mesh_points=case.fixed.mesh_points, mesh_cells=case.fixed.mesh_cells,
        dof_points=case.fixed.dof_points, stiffness=stiffness, mass=csr_matrix((2, 2), dtype=np.float64),
        bases=[BasisMatrix(key, kind, csr_matrix(matrix)) for key, kind, matrix in case.bases],
        loads={"L0": loads[0], "L1": loads[1]}, samples={"P0": samples[0], "P1": samples[1]},
        sound_speed_m_s=SOUND_SPEED, density_kg_m3=DENSITY)
    before = fixed.digest
    coefficients = case.coefficients.copy()
    with DirectSolver() as solver:
        request = _request(case, solver.open_model(fixed), need=True, coefficients=coefficients)
        for array in (loads, samples, stiffness.data, coefficients):
            array[...] = 99
        result = solver.solve(request)
        _check_hand_answer(result)
        assert result.dp_dc is not None
        for frozen in (fixed.stiffness, fixed.loads, request.coefficients, result.pressure, result.dp_dc, result.residual):
            with pytest.raises(ValueError):
                frozen[...] = 0
            with pytest.raises(ValueError):  # 連把可寫旗標翻回來都不行
                frozen.flags.writeable = True
        _check_hand_answer(solver.solve(request))
    assert dataclasses.replace(fixed).digest == before


def test_result_carries_its_axes_identity() -> None:
    case = _hand_case()
    with DirectSolver() as solver:
        model_id = solver.open_model(case.fixed)
        result = solver.solve(_request(case, model_id, need=True))
    assert (result.model_id, result.model_digest) == (model_id, case.fixed.digest)
    axes = {"frequencies_hz": HAND_FREQUENCIES, "sources": ("L0", "L1"), "receivers": ("P0", "P1"),
            "coefficient_keys": ("wall", "plate", "air"), "coefficient_units": case.fixed.coefficient_units}
    digest: Callable[..., str] = sweep_axis_digest
    assert result.axis_digest == digest(**axes)
    for name, value in (("frequencies_hz", (40.0, 100.5)), ("sources", ("L1", "L0")), ("receivers", ("P1", "P0")),
                        ("coefficient_keys", ("plate", "wall", "air"))):
        assert digest(**{**axes, name: value}) != result.axis_digest


# ---- 固定模型：摘要、存讀、壞檔 ----

CHILD = """
import dataclasses, sys
from pathlib import Path
from aosr.physics.direct_api import load_fixed_model, save_fixed_model
model = load_fixed_model(Path(sys.argv[1]))
again = dataclasses.replace(model)
save_fixed_model(again, Path(sys.argv[2]))
print(model.digest)
print(again.digest)
"""


def test_fixed_model_digest_survives_another_process(tmp_path: Path) -> None:
    case = _room("cloth")
    save_fixed_model(case.fixed, tmp_path / "first")
    environment = {**forward_cpu_pins(runtime.child_process_env(threads=1)), "PYTHONHASHSEED": "7"}
    done = subprocess.run([sys.executable, "-B", "-c", CHILD, str(tmp_path / "first"), str(tmp_path / "second")],
                          capture_output=True, text=True, cwd=tmp_path, env=environment, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [case.fixed.digest] * 2
    back = load_fixed_model(tmp_path / "second")
    assert back.digest == case.fixed.digest and back.source_keys == case.fixed.source_keys
    for field in dataclasses.fields(FixedModel):
        value, other = getattr(case.fixed, field.name), getattr(back, field.name)
        assert np.array_equal(value, other) and (not isinstance(value, np.ndarray) or value.dtype == other.dtype), field.name
    again, expected = _solve(dataclasses.replace(case, fixed=back)), _room_answer("cloth")
    np.testing.assert_allclose(again.pressure, expected.pressure, rtol=1e-12)
    with pytest.raises(FixedModelError):  # 不覆寫既有的那一份
        save_fixed_model(case.fixed, tmp_path / "first")


Arrays = dict[str, NDArray[np.generic]]
Content = dict[str, object]


def _reseal(directory: Path, change: Callable[[Arrays, Content], None]) -> None:
    """改檔案內容再照格式重算每一格摘要：摘要對得上，靠的就不是雜湊，是內容自己的檢核。"""
    with np.load(directory / "arrays.npz", allow_pickle=False) as stored:
        arrays: Arrays = {name: stored[name] for name in stored.files}
    content: Content = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["content"]
    change(arrays, content)
    content["arrays"] = {name: {"dtype": array.dtype.str, "shape": list(array.shape),
                                "sha256": hashlib.sha256(array.tobytes()).hexdigest()} for name, array in arrays.items()}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = "fixed-model-v1:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    np.savez(directory / "arrays.npz", allow_pickle=False, **arrays)
    (directory / "manifest.json").write_text(json.dumps({"digest": digest, "content": content}), encoding="utf-8")


def _set(name: str, index: int, value: float) -> Callable[[Arrays, Content], None]:
    def change(arrays: Arrays, content: Content) -> None:
        arrays[name] = arrays[name].copy()
        arrays[name].flat[index] = value

    return change


def _swap_columns(arrays: Arrays, content: Content) -> None:
    """第一列頭兩格對調（索引與每一份數值一起換）：是同一個矩陣，但自由度序不再是約定的那一種。"""
    for name in ("indices", "stiffness", "mass"):
        arrays[name] = arrays[name].copy()
        arrays[name][[0, 1]] = arrays[name][[1, 0]]


def _shorten(arrays: Arrays, content: Content) -> None:
    arrays["stiffness"] = arrays["stiffness"][:-1]


def _content(key: str, value: object) -> Callable[[Arrays, Content], None]:
    return lambda arrays, content: content.__setitem__(key, value)


def _foreign_bytes(arrays: Arrays, content: Content) -> None:
    arrays["mass"] = arrays["mass"].astype(">f8")


RESEALED: Mapping[str, tuple[Callable[[Arrays, Content], None], str]] = {
    "錯版本": (_content("version", "FixedModel.v2"), "版本"),
    "索引換序": (_swap_columns, "遞增"),
    "陣列截短": (_shorten, "形狀"),
    "剛度非有限": (_set("stiffness", 0, np.nan), "有限"),
    "負載非有限": (_set("loads", 0, np.inf), "有限"),
    "索引越界": (_set("indices", -1, 10**6), "超出"),
    "位元組序": (_foreign_bytes, "型別"),
    "多一格": (_content("note", "x"), "欄位"),
}


@pytest.mark.parametrize("name", list(RESEALED))
def test_resealed_bad_content_is_still_refused(tmp_path: Path, name: str) -> None:
    save_fixed_model(_hand_case().fixed, tmp_path / "model")
    _reseal(tmp_path / "model", lambda arrays, content: None)
    assert load_fixed_model(tmp_path / "model").digest == _hand_case().fixed.digest  # 照格式重封、沒改內容：照收
    change, reason = RESEALED[name]
    _reseal(tmp_path / "model", change)
    with pytest.raises(FixedModelError, match=reason):
        load_fixed_model(tmp_path / "model")


def _truncate(directory: Path) -> None:
    path = directory / "arrays.npz"
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def _reorder_keys(directory: Path) -> None:
    path = directory / "manifest.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["content"]["axes"]["sources"].reverse()
    path.write_text(json.dumps(document), encoding="utf-8")


def _one_value(directory: Path) -> None:
    with np.load(directory / "arrays.npz", allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["basis_values"][0] = np.nextafter(arrays["basis_values"][0], np.inf)
    np.savez(directory / "arrays.npz", allow_pickle=False, **arrays)


def _objects(directory: Path) -> None:
    with np.load(directory / "arrays.npz", allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["mass"] = np.array([{"x": 1}] * 4, dtype=object)
    np.savez(directory / "arrays.npz", allow_pickle=True, **arrays)


@pytest.mark.parametrize("damage", [
    _truncate, _reorder_keys, _one_value, _objects,
    lambda directory: (directory / "manifest.json").unlink(),
    lambda directory: (directory / "arrays.npz").unlink(),
    lambda directory: (directory / "manifest.json").write_text("[]", encoding="utf-8"),
    lambda directory: (directory / "manifest.json").write_text("{", encoding="utf-8"),
], ids=["truncated", "keys-reordered", "one-value", "objects", "no-manifest", "no-arrays", "not-a-table", "half-written"])
def test_damaged_files_are_refused(tmp_path: Path, damage: Callable[[Path], None]) -> None:
    save_fixed_model(_hand_case().fixed, tmp_path / "model")
    damage(tmp_path / "model")
    with pytest.raises(FixedModelError):
        load_fixed_model(tmp_path / "model")


@pytest.mark.parametrize("fields", [
    {"source_keys": ("L0", "L0")}, {"receiver_keys": ("P0",)}, {"coefficient_keys": ("wall", "wall", "air")},
    {"source_keys": ("", "L1")}, {"sound_speed_m_s": 0.0}, {"density_kg_m3": math.nan}, {"input_digest": " "},
    {"loads": np.array([[1, 0], [0, 0]], dtype=np.complex128)}, {"samples": np.zeros((2, 2))},
    {"loads": np.eye(2)}, {"dof_points": np.zeros((3, 3))}, {"mesh_cells": np.array([[0, 1, 2, 9]], dtype=np.int64)},
], ids=str)
def test_inconsistent_models_are_refused(fields: dict[str, object]) -> None:
    replace: Callable[..., FixedModel] = dataclasses.replace
    with pytest.raises(FixedModelError):
        replace(_hand_case().fixed, **fields)


# ---- 兩把相對量尺（顯卡對處理器）----

def _worst(values: Real) -> float:
    return float(np.max(values))


def test_direct_pressure_mutant_beyond_tolerance_is_red() -> None:
    """差剛好是尺收、多一點紅；逐頻取最大；整頻排成一個向量比長度，所以聲壓谷底那一格不會假紅。"""
    reference = np.zeros((2, 2, 3), dtype=np.complex128)
    reference[:, 0, 0] = 1.0
    reference[0, 1, 2] = 1e-12
    exact, beyond = reference.copy(), reference.copy()
    exact[1, 1, 1] = PRESSURE_RULER * 1j
    beyond[1, 1, 1] = PRESSURE_RULER * (1.0 + MUTANT_MARGIN) * 1j
    assert list(pressure_differences(exact, reference)) == [0.0, PRESSURE_RULER]
    assert _worst(pressure_differences(exact, reference)) <= PRESSURE_RULER < _worst(pressure_differences(beyond, reference))
    valley = reference.copy()
    valley[0, 1, 2] = 2e-12
    assert _worst(pressure_differences(valley, reference)) <= PRESSURE_RULER


def test_direct_gradient_mutant_beyond_tolerance_is_red() -> None:
    """逐參數各比各的：大參數蓋不住小參數的錯。"""
    reference = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    reference[:, 0, 0, 0], reference[:, 0, 0, 1] = 2.0**20, 1.0
    exact, beyond = reference.copy(), reference.copy()
    exact[1, 0, 1, 1] = GRADIENT_RULER
    beyond[1, 0, 1, 1] = GRADIENT_RULER * (1.0 + MUTANT_MARGIN)
    assert gradient_differences(exact, reference).tolist() == [[0.0, 0.0], [0.0, GRADIENT_RULER]]
    assert _worst(gradient_differences(exact, reference)) <= GRADIENT_RULER < _worst(gradient_differences(beyond, reference))


def _small_answer(count: int) -> SweepResult:
    """2 頻、1 支聲源、2 個座位、``count`` 個係數：量尺的考題換上自己的導數。版本一的導數一定是每一個係數一欄，軸要先對好才建得起來。"""
    answer = _room_answer("volume")
    return dataclasses.replace(answer, frequencies_hz=answer.frequencies_hz[:2], sources=answer.sources[:1], receivers=answer.receivers[:2],
                               coefficient_keys=answer.coefficient_keys[:count], pressure=np.ones((2, 1, 2), dtype=np.complex128),
                               dp_dc=np.ones((2, 1, 2, count), dtype=np.complex128))


def _forced(answer: SweepResult, dp_dc: Complex) -> SweepResult:
    """繞過建構時的檢查，把形狀不合的導數硬塞進去：比較那一支自己也要擋。"""
    forged = copy.copy(answer)
    object.__setattr__(forged, "dp_dc", dp_dc)
    return forged


def test_gradient_along_sizes_mutant_beyond_tolerance_is_red() -> None:
    """沿可調尺寸比（e5657）：兩邊的導數乘同一份材料導數再比，差剛好是尺收、多一點紅；對尺寸沒有份的係數不影響。"""
    answer = _small_answer(3)
    shape, slopes = (2, 1, 2, 3), np.zeros((2, 3, 2), dtype=np.complex128)
    reference = np.zeros(shape, dtype=np.complex128)
    reference[..., 0, 0], reference[..., 0, 1], reference[..., 2] = 0.5, 0.25j, 7.0
    slopes[:, 0, 0], slopes[:, 1, 0], slopes[:, 1, 1] = 1.0, -2j, 4.0  # 兩個尺寸的參考長度都是 1（取了共軛第一個會剛好相消），第三個係數全零

    def measured(row: int, change: complex) -> list[list[float]]:
        moved = reference.copy()
        moved[1, 0, 1, row] += change
        found: list[list[float]] = direct_api.compare_along_sizes(
            dataclasses.replace(answer, dp_dc=moved), dataclasses.replace(answer, dp_dc=reference), slopes).tolist()
        return found

    assert measured(1, GRADIENT_RULER * 0.25j) == [[0.0, 0.0], [GRADIENT_RULER * 0.5, GRADIENT_RULER]]
    assert max(measured(1, GRADIENT_RULER * 0.25 * (1.0 + MUTANT_MARGIN))[1]) > GRADIENT_RULER
    assert measured(2, 1e6) == [[0.0, 0.0], [0.0, 0.0]]
    for wrong in (slopes[:, :2], np.swapaxes(slopes, 1, 2), slopes[:1], slopes[..., 0], np.where(slopes == 4.0, np.nan, slopes)):
        with pytest.raises(DirectContractError):
            direct_api.compare_along_sizes(dataclasses.replace(answer, dp_dc=reference), dataclasses.replace(answer, dp_dc=reference), wrong)
    with pytest.raises(DirectContractError, match="處理器"):
        direct_api.compare_along_sizes(answer, dataclasses.replace(answer, backend=SolverBackend.GPU_CUDSS), slopes)
    with pytest.raises(DirectContractError, match="導數"):
        direct_api.compare_along_sizes(dataclasses.replace(answer, dp_dc=None), dataclasses.replace(answer, dp_dc=None), slopes)


def test_along_sizes_refuses_a_missing_name_and_a_lone_coefficient() -> None:
    """兩邊的係數名字要一樣；其中一邊只剩一個係數時不准攤成每個係數都一樣（攤開後差會剛好是 0）。"""
    answer = _small_answer(22)
    whole = np.ones((2, 1, 2, len(answer.coefficient_keys)), dtype=np.complex128)
    slopes = np.ones((2, whole.shape[-1], 1), dtype=np.complex128)
    reference = dataclasses.replace(answer, dp_dc=whole)
    assert whole.shape[-1] > 1 and direct_api.compare_along_sizes(reference, reference, slopes).tolist() == [[0.0], [0.0]]
    for lone in (whole[..., :1], whole[:, :, :1]):
        with pytest.raises(DirectContractError, match="形狀"):
            dataclasses.replace(answer, dp_dc=lone)
        for ours, theirs in ((lone, whole), (whole, lone)):
            with pytest.raises(DirectContractError, match="兩邊伴隨導數的形狀不同"):
                direct_api.compare_along_sizes(_forced(answer, ours), _forced(answer, theirs), slopes)
    keys = answer.coefficient_keys
    for names in (keys[:-1], ("someone/else", *keys[1:])):
        renamed = dataclasses.replace(reference, coefficient_keys=names, dp_dc=whole[..., :len(names)])
        for compare in (direct_api.compare_sweeps, lambda ours, theirs: direct_api.compare_along_sizes(ours, theirs, slopes)):
            with pytest.raises(DirectContractError, match="係數名字"):
                compare(renamed, reference)


def test_zero_reference_accepts_only_zero_and_nothing_nonfinite_passes() -> None:
    reference = np.zeros((1, 1, 2, 2), dtype=np.complex128)
    reference[..., 0] = 1.0
    assert gradient_differences(reference, reference).tolist() == [[0.0, 0.0]]
    tiny = reference.copy()
    tiny[0, 0, 0, 1] = 1e-300  # 平方會下溢成零；照樣不是同零
    assert gradient_differences(tiny, reference)[0, 1] == math.inf
    assert pressure_differences(tiny[..., 1], reference[..., 1]).tolist() == [math.inf]
    # 參考很小但不是零：照比，不當成零。
    assert pressure_differences(tiny[..., 1], tiny[..., 1]).tolist() == [0.0]
    assert pressure_differences(2.0 * tiny[..., 1], tiny[..., 1])[0] == pytest.approx(1.0)
    for bad in (np.nan, np.inf):
        spoiled = reference.copy()
        spoiled[0, 0, 0, 0] = bad
        for pair in ((spoiled, reference), (reference, spoiled)):
            with pytest.raises(DirectContractError, match="有限"):
                gradient_differences(*pair)
            with pytest.raises(DirectContractError, match="有限"):
                pressure_differences(pair[0][..., 0], pair[1][..., 0])
    with pytest.raises(DirectContractError, match="形狀"):
        pressure_differences(reference[..., 0], reference[..., :1, 0])


@pytest.mark.parametrize("material", list(ROOMS))
def test_fake_gpu_route_only_proves_the_wiring_against_both_rulers(material: str) -> None:
    """替身是處理器上的 complex64 分解：過了只代表接線、修正與比法接對，不代表真的 cuDSS 過尺。"""
    _, factory = _factory()
    difference = compare_sweeps(_solve(_room(material), backend=_gpu(factory)), _room_answer(material))
    assert difference.gradient is not None
    assert _worst(difference.pressure) <= PRESSURE_RULER and _worst(difference.gradient) <= GRADIENT_RULER
    assert _worst(difference.pressure) > 0.0  # 兩條路真的各算各的


def test_compare_refuses_results_from_different_questions() -> None:
    case, answer = _room("volume"), _room_answer("volume")
    _, factory = _factory()
    moved = case.coefficients.copy()
    moved[0, 0] += 1e-9
    with pytest.raises(DirectContractError, match="係數"):
        compare_sweeps(_solve(case, backend=_gpu(factory), coefficients=moved), answer)
    with pytest.raises(DirectContractError, match="模型"):
        compare_sweeps(_solve(_room("piston"), backend=_gpu(factory)), answer)
    with pytest.raises(DirectContractError, match="處理器"):  # 參考那一邊一定是處理器雙精度
        compare_sweeps(answer, _solve(case, backend=_gpu(factory)))
    with pytest.raises(DirectContractError, match="導數"):
        compare_sweeps(_solve(case, need=False, backend=_gpu(factory)), answer)


# ---- 接 JAX 的實數目標：dJ = Re(Σ g·dp) ----

def _objective_gradient(pressure: Complex, weight: Real) -> Complex:
    """J = Σ weight·|p|² 對複數聲壓的 JAX 慣例餘切。"""
    import jax
    import jax.numpy as jnp

    with runtime.double_precision():
        value = jax.grad(lambda p: jnp.sum(weight * jnp.abs(p) ** 2))(jnp.asarray(pressure))
        return np.asarray(value, dtype=np.complex128)


def test_real_objective_contracts_without_conjugation() -> None:
    case, result = _room("volume"), _room_answer("volume")
    assert result.dp_dc is not None
    weight = np.random.default_rng(3).uniform(0.5, 1.5, size=result.pressure.shape)

    def objective(coefficients: Complex) -> float:
        return sum(float(np.sum(weight[i] * np.abs(_dense_pressure(case, coefficients[i], f)) ** 2))
                   for i, f in enumerate(FREQUENCIES))

    g = _objective_gradient(result.pressure, weight)
    np.testing.assert_allclose(g, 2.0 * weight * result.pressure.conj(), rtol=1e-12)  # JAX 的慣例，手推
    cotangent = coefficient_cotangent(g, result.dp_dc)
    assert cotangent.shape == case.coefficients.shape
    rng = np.random.default_rng(4)
    step = 1e-5 * np.abs(case.coefficients) * (rng.normal(size=cotangent.shape) + 1j * rng.normal(size=cotangent.shape))
    truth = (objective(case.coefficients + step) - objective(case.coefficients - step)) / 2.0
    change = np.einsum("fsrk,fk->fsr", result.dp_dc, step)
    assert real_objective_change(g, change) == pytest.approx(truth, rel=1e-6)
    assert float(np.sum(cotangent * step).real) == pytest.approx(truth, rel=1e-6)
    # 取錯共軛差很多，不是末位的事。
    assert abs(real_objective_change(g.conj(), change) - truth) > 0.1 * abs(truth)


@pytest.fixture(scope="module", autouse=True)
def _forget_rooms() -> Iterator[None]:
    yield
    _room.cache_clear()
    _room_answer.cache_clear()


def test_the_inner_product_survives_a_nearly_flat_field() -> None:
    """貼牆那一片沿法向幾乎沒有變化：每一項約 1、加總只剩千萬分之一。答案由分數精確算術給；普通雙精度加總在這一題差過 2^-30。"""
    from fractions import Fraction

    from aosr.physics.fem_adjoint import BasisBlock

    size, generator = 160, np.random.default_rng(5)
    edges = generator.uniform(0.1, 1.0, size - 1)
    rows, below = np.arange(size - 1), np.arange(1, size)
    block = BasisBlock.from_entries(np.concatenate([rows, below, rows, below]), np.concatenate([rows, below, below, rows]),
                                    np.concatenate([edges, edges, -edges, -edges]))
    flat = np.asarray(1.0 + 0.5j + 1e-4 * (generator.standard_normal((size, 5)) + 1j * generator.standard_normal((size, 5))), dtype=np.complex128)
    forward, adjoint = flat[:, :2], flat[:, 2:]

    def exact(row: int, column: int) -> complex:
        matrix, parts = block.matrix.tocoo(), [Fraction(0), Fraction(0)]
        for i, j, value in zip(matrix.row.tolist(), matrix.col.tolist(), matrix.data.tolist(), strict=True):
            one, two = complex(forward[i, row]), complex(adjoint[j, column])
            a, b, c, d = (Fraction(number) for number in (one.real, one.imag, two.real, two.imag))
            parts[0] += Fraction(value) * (a * c - b * d)
            parts[1] += Fraction(value) * (a * d + b * c)
        return complex(float(parts[0]), float(parts[1]))

    wanted = np.array([[exact(row, column) for column in range(3)] for row in range(2)])
    np.testing.assert_allclose(block.product(forward, adjoint), wanted, rtol=2e-11)
    plain = np.asarray(block.matrix @ forward).T @ adjoint
    assert float(np.max(np.abs(plain - wanted) / np.abs(wanted))) > 9.4e-10
