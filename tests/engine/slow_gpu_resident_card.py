"""#2221 真卡短測：固定薄層直解全程留在顯存的那一條，拿真的 cuDSS、cuSPARSE 與 NVRTC 核一次。

本機合併前由驗收者跑（要真顯卡；雲端不收 slow_*.py），整支不到一分鐘。沒有卡的機器只驗得到接線、記憶體與修正規則
（``test_gpu_resident_sweep.py``），這裡驗它驗不到的：編出來的核心在卡上組的矩陣跟處理器逐位相同、解與導數對處理器雙精度過同一把尺、
寫死的常數跟裝著的程式庫一致、放掉之後顯存真的回到原來那麼多。

殘差不採信顯卡自己報的：交回來的每一欄都在處理器上用處理器組的矩陣重算一次。
"""
from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Iterator

import jax
import numpy as np
import pytest

from aosr.physics.direct_api import (
    BackendSettings, DirectSolveError, DirectSolver, FixedModel, SolverBackend, SweepInput, SweepResult, compare_along_sizes, compare_sweeps,
    formal_gpu_factor, slab_system,
)
from aosr.physics.fem_slabs import ReusedSystem
from aosr.physics.fem_sweep import relative_residual
from aosr.physics.gpu_resident_sweep import Card, ResidentSweep, Scope, _Matrix
from aosr.reporting import gpu_lease
from tests.engine import _direct_case
from tests.engine.test_direct_fixed_model import SIGMA, Solved, _named, _small
from tests.engine.test_fem_adjoint import (
    CPU, FREQUENCIES, GRADIENT_RULER, LIMIT, PRESSURE_RULER, ROOMS, TARGET, Case, Complex, _request, _room, _room_answer, _solve,
)
from tests.engine.test_fem_adjoint import clean_process as clean_process
from tests.engine.test_gpu_resident_sweep import same_bits

FORMAL = BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=LIMIT, factor_factory=formal_gpu_factor(), refinement_target=TARGET)


@pytest.fixture(autouse=True)
def whole_card() -> Iterator[None]:
    """整張卡的鎖：同一張卡上別的計算在跑就排隊，不搶。"""
    with gpu_lease.whole_card(gpu_lease.visible_card()):
        yield


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    """材料層只收雙精度。"""
    with jax.enable_x64():
        yield


def _free_bytes() -> int:
    """整張卡還剩多少顯存；卡鎖在手上，沒有別的計算在動它。"""
    runtime = importlib.import_module("cuda.bindings.runtime")  # 雲端沒裝、本機沒有型別宣告：直接 import 兩邊的型別檢查會各錯一種
    code, free, _ = runtime.cudaMemGetInfo()
    assert code == runtime.cudaError_t.cudaSuccess
    return int(free)


def _loads(fixed: FixedModel, count: int) -> tuple[list[Complex], list[str]]:
    columns = [row.copy() for row in fixed.loads] + list(fixed.samples.astype(np.complex128))
    return columns[:count], [f"右側 {index}" for index in range(count)]


def test_the_written_down_constants_are_the_installed_ones() -> None:
    """``CSR_ALG3``、一列一列放、32 位元位置：官方名字對得上我們寫死的數字。"""
    from aosr.physics import gpu_resident_sweep as resident

    cusparse = importlib.import_module("nvmath.bindings.cusparse")
    assert int(cusparse.SpMMAlg.CSR_ALG3) == 12
    assert int(cusparse.Order.ROW) == resident._BY_ROW and int(cusparse.IndexType.INDEX_32I) == resident._INDEX_32I
    assert int(cusparse.Operation.NON_TRANSPOSE) == resident._AS_IS


def _check_assembly(fixed: FixedModel, rows: Complex, frequencies: tuple[float, ...]) -> None:
    slabs = slab_system(fixed)
    reference, scope, card = ReusedSystem(slabs), Scope(), Card()
    try:
        matrix = _Matrix(card, scope, slabs.parts(), slabs.coefficients)
        double, single = np.empty(matrix.held, dtype=np.complex128), np.empty(matrix.held, dtype=np.complex64)
        for row, frequency in zip(rows, frequencies, strict=True):
            matrix.fill(*slabs.numbers(row, frequency))
            card.read(matrix.values, double)
            card.read(matrix.single, single)
            expected = reference.at(row, frequency).data
            assert same_bits(double, expected) and same_bits(single, expected.astype(np.complex64))
    finally:
        card.sync()
        scope.close()
        card.close()


@pytest.mark.parametrize("material", list(ROOMS))
def test_the_card_assembles_the_same_bits(material: str) -> None:
    """正常的係數與亂數係數（連最後一位都要進位）都逐位相同。"""
    case, random = _room(material), np.random.default_rng(2221)
    shape = case.coefficients.shape
    wild = (random.normal(size=shape) * 3.0 + 1j * random.normal(size=shape)).astype(np.complex128)
    for rows in (case.coefficients, wild):
        _check_assembly(case.fixed, rows, FREQUENCIES)


@pytest.mark.parametrize("need", [False, True])
@pytest.mark.parametrize("material", list(ROOMS))
def test_synthetic_rooms_pass_both_rulers(material: str, need: bool) -> None:
    case: Case = _room(material)
    found = _solve(case, need=need, backend=FORMAL)
    difference = compare_sweeps(found, _room_answer(material) if need else _solve(case, need=False))
    assert float(np.max(difference.pressure)) <= PRESSURE_RULER
    assert difference.gradient is None or float(np.max(difference.gradient)) <= GRADIENT_RULER
    assert found.worst_residual <= TARGET and min(found.refinement_steps) >= 1


def _solved(small: Solved, coefficients: Complex, frequencies: tuple[float, ...], backend: BackendSettings) -> SweepResult:
    fixed = small.fixed
    with DirectSolver() as solver:
        return solver.solve(SweepInput(
            model_id=solver.open_model(fixed), frequencies_hz=frequencies, frequency_unit="Hz", sources=fixed.source_keys, receivers=fixed.receiver_keys,
            coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units, coefficients=coefficients, need_derivative=True,
            backend=backend))


def test_a_real_mesh_passes_the_rulers_along_its_sizes() -> None:
    """真的切網格、棉的流阻率可調的公開小房：組裝逐位相同，聲壓與沿著可調尺寸的梯度過尺；殘差在處理器上重算也到目標。"""
    small, axis = _small(cloth=True), (31.5, 63.0, 90.0)
    chain = small.materials(_named(_direct_case.materials()), {"x0.a": (SIGMA,)}, axis)
    given = chain.evaluate(chain.baseline)
    _check_assembly(small.fixed, given.coefficients, axis)
    found, reference = _solved(small, given.coefficients, axis, FORMAL), _solved(small, given.coefficients, axis, CPU)
    assert float(np.max(compare_sweeps(found, reference).pressure)) <= PRESSURE_RULER
    assert float(np.max(compare_along_sizes(found, reference, given.dc_dtheta()))) <= GRADIENT_RULER
    slabs, columns = slab_system(small.fixed), len(small.fixed.source_keys) + len(small.fixed.receiver_keys)
    loads, names = _loads(small.fixed, columns)
    with ResidentSweep(slabs, FORMAL) as sweep:
        sweep.load(loads, names=names)
        for row, frequency in zip(given.coefficients, axis, strict=True):
            solved = sweep.solve(row, frequency)
            system = ReusedSystem(slabs).at(row, frequency)
            assert max(relative_residual(system, solved.solutions[:, column], load) for column, load in enumerate(loads)) <= TARGET


def test_the_card_gets_its_memory_back() -> None:
    """2 → 9 → 2 欄、正常關閉、修不到目標報錯，各跑幾輪：第一輪之後，整張卡剩下的顯存一個位元組都不再少。"""
    case = _room("cloth")
    impossible = dataclasses.replace(FORMAL, max_relative_residual=1e-30, refinement_target=1e-30)

    def once() -> None:
        with DirectSolver() as solver:
            model = solver.open_model(case.fixed)
            for need in (False, True, False):
                solver.solve(_request(case, model, need=need, backend=FORMAL))
        with DirectSolver() as solver, pytest.raises(DirectSolveError, match="殘差失常"):
            solver.solve(_request(case, solver.open_model(case.fixed), need=True, backend=impossible))

    once()
    left = [_free_bytes()]
    for _ in range(4):
        once()
        left.append(_free_bytes())
    assert min(left) >= left[0], left
