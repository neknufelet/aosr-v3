"""#2208 GPU-M1：直解掃頻的處理器端——大塊記憶體整場重用，修正時每一個解只乘一次矩陣。

只改怎麼算得快，不改算出什麼。答案一律拿沒動過的那一份來比：``fem_sweep``（04 的物理身分裡，不准改）的顯卡掃頻與
``relative_residual``，以及 scipy 自己的 ``@``；比的是逐位相同，不是接近。分解器是真算 complex64 的替身，只證明接線與修正迴圈。
"""
from __future__ import annotations

import tracemalloc
import weakref
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import _sparsetools, csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

from aosr.physics import fem_slabs, fem_sweep
from aosr.physics.direct_api import BackendSettings, DirectSolveError, DirectSolver, SolverBackend
from aosr.physics.fem_slabs import ColumnSweep, SolvedColumns
from aosr.physics.fem_sweep import GpuSweep, relative_residual
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine.test_fem_adjoint import (
    ALL_NAMES, FREQUENCIES, LIMIT, ROOMS, TARGET, Case, Complex, StrictFactor, _factory, _gpu, _request, _room, _slab_system,
)
from tests.engine.test_fem_adjoint import clean_process as clean_process

type Single = NDArray[np.complex64]


def _bits(array: NDArray[np.generic]) -> bytes:
    return np.ascontiguousarray(array).tobytes()


class _RoughFactor(StrictFactor):
    """每一次都差千分之一：修正要多走幾步才到目標。"""

    def solve(self) -> Single:
        exact = super().solve()
        return np.asarray(exact * np.float32(1.0 - 1e-3), dtype=np.complex64)


class _StuckFactor(StrictFactor):
    """每一頻只有前三次補得動，之後都是零：停在收解上限以內、修正目標以外，修滿步數。"""

    begun = 0

    def factorize(self) -> None:
        super().factorize()
        self.begun = self.calls

    def solve(self) -> Single:
        exact = super().solve()
        return np.asarray(exact * np.float32(1.0 - 2e-4) if self.calls - self.begun <= 3 else np.zeros_like(exact), dtype=np.complex64)


FACTORS: dict[str, type[SingleFactor]] = {"一步就到": StrictFactor, "要好幾步": _RoughFactor, "修滿還沒到目標": _StuckFactor}


def _columns(case: Case, count: int) -> tuple[list[Complex], tuple[str, ...]]:
    """只求值是 2 欄，連伴隨是 9 欄。"""
    return [*case.loads, *case.samples.astype(np.complex128)][:count], ALL_NAMES[:count]


# ---- 修正迴圈：跟沒動過的那一份逐位相同，乘法少一半 ----

@pytest.mark.parametrize("columns", [2, 9])
@pytest.mark.parametrize("kind", list(FACTORS))
@pytest.mark.parametrize("material", list(ROOMS))
def test_solutions_steps_and_residuals_equal_the_untouched_sweep(material: str, kind: str, columns: int) -> None:
    """同一個分解器各走一次：每一頻的解、步數、逐欄殘差、沒到目標的頻點都逐位相同。右側每一頻都換過，不能沿用上一頻的。"""
    case = _room(material)
    given, names = _columns(case, columns)
    slabs, (_, factory) = _slab_system(case), _factory(FACTORS[kind])
    old, new = GpuSweep(max_relative_residual=LIMIT, factor_factory=factory, refinement_target=TARGET), ColumnSweep(_gpu(factory))
    short: list[float] = []
    try:
        for place, (row, frequency) in enumerate(zip(case.coefficients, FREQUENCIES, strict=True)):
            system, loads = slabs.system(row, frequency), [load * (1.0 + place + 0.3j * column) for column, load in enumerate(given)]
            expected = old.solve(system, loads, frequency)
            found = new.solve(system, loads, names=names, frequency_hz=frequency)
            assert _bits(found.solutions) == _bits(np.stack(expected, axis=1))
            assert found.refinement_steps == old.refinement_steps[-1]
            assert list(found.residuals) == [relative_residual(system, u, b) for u, b in zip(expected, loads, strict=True)]
            short += [frequency] if max(found.residuals) > TARGET else []
        assert short == old.short_of_target and (kind == "修滿還沒到目標") == bool(short)
        assert new._sweep is not None and getattr(new._sweep, "short_of_target") == short
    finally:
        old.close()
        new.close()


@pytest.fixture
def multiplied(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """複數雙精度的矩陣乘法每叫一次，記乘了幾欄；從 scipy 最底下數，跟上面怎麼寫無關。"""
    seen: list[int] = []
    one, many = cast("Callable[..., None]", _sparsetools.csr_matvec), cast("Callable[..., None]", _sparsetools.csr_matvecs)

    def matvec(rows: int, columns: int, *arrays: NDArray[np.generic]) -> None:
        if arrays[2].dtype == np.complex128:
            seen.append(1)
        one(rows, columns, *arrays)

    def matvecs(rows: int, columns: int, count: int, *arrays: NDArray[np.generic]) -> None:
        if arrays[2].dtype == np.complex128:
            seen.append(count)
        many(rows, columns, count, *arrays)

    monkeypatch.setattr(_sparsetools, "csr_matvec", matvec)
    monkeypatch.setattr(_sparsetools, "csr_matvecs", matvecs)
    return seen


@pytest.mark.parametrize("kind", list(FACTORS))
def test_every_answer_meets_the_matrix_exactly_once(multiplied: list[int], kind: str) -> None:
    """初解一次、每修一步一次，收下之後不再乘：九欄的矩陣乘法剛好是「步數加一」次。"""
    case = _room("cloth")
    loads, names = _columns(case, 9)
    slabs, sweep = _slab_system(case), ColumnSweep(_gpu(_factory(FACTORS[kind])[1]))
    steps = []
    try:
        for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
            system = slabs.system(row, frequency)
            multiplied.clear()
            steps.append(sweep.solve(system, loads, names=names, frequency_hz=frequency).refinement_steps)
            assert sum(multiplied) == 9 * (steps[-1] + 1)
    finally:
        sweep.close()
    assert {"一步就到": max(steps) <= 2, "要好幾步": min(steps) >= 3, "修滿還沒到目標": max(steps) == fem_sweep.MAX_REFINEMENT_STEPS}[kind]


class _Scripted:
    """1×1 的 A＝1、b＝1：照劇本回答，殘差可以用手算。"""

    def __init__(self, *answers: float) -> None:
        self.answers, self.calls = answers, 0

    def __call__(self, a: csr_matrix[np.complex64], b: Single) -> _Scripted:
        return self

    def plan(self) -> None: ...
    def reset_operands(self, *, a: csr_matrix[np.complex64] | None = None, b: Single | None = None) -> None: ...
    def factorize(self) -> None: ...
    def free(self) -> None: ...

    def solve(self) -> Single:
        self.calls += 1
        return np.full((1, 1), self.answers[self.calls - 1] if self.calls <= len(self.answers) else 0.0, dtype=np.complex64)


def _scripted(factor: _Scripted, *, limit: float = LIMIT, target: float = TARGET) -> SolvedColumns:
    settings = BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=limit, factor_factory=factor, refinement_target=target)
    sweep = ColumnSweep(settings)
    try:
        return sweep.solve(csr_matrix(np.ones((1, 1), dtype=np.complex128)), [np.ones(1, dtype=np.complex128)], names=("q",), frequency_hz=50.0)
    finally:
        sweep.close()


@pytest.mark.parametrize(("off", "steps"), [(-(2.0**-24), 1), (0.0, 1), (2.0**-24, 2)], ids=["內一點", "剛好", "外一點"])
def test_the_refinement_target_is_still_two_to_the_minus_forty(off: float, steps: int) -> None:
    """初解差 2^-24、第一步補掉其中的 1 − (2^-16＋off)：剩下的殘差是 2^-40 內一點、剛好、外一點（只差 0.4%）。外一點就要再修一步。"""
    factor = _Scripted(1.0 - 2.0**-24, 1.0 - 2.0**-16 - off, 1.0)
    found = _scripted(factor)
    assert found.refinement_steps == steps and factor.calls == steps + 1
    assert found.residuals == ((2.0**-24 * (2.0**-16 + off),) if steps == 1 else (0.0,))


@pytest.mark.parametrize(("factor", "accepted"), [(0.99, True), (1.01, False)])
def test_the_acceptance_limit_is_still_one_part_in_a_billion(factor: float, accepted: bool) -> None:
    """修滿步數停在收解上限內一點就收、外一點就停下報錯；收下的照實回報自己的殘差，不是上一步的。"""
    script = _Scripted(1.0 - 2.0**-20, 1.0 - LIMIT * factor * 2.0**20)
    if not accepted:
        with pytest.raises(DirectSolveError, match=r"50\.0 Hz.*右側 q"):
            _scripted(script)
        return
    found = _scripted(script)
    assert found.refinement_steps == fem_sweep.MAX_REFINEMENT_STEPS == 10
    assert found.residuals[0] == pytest.approx(LIMIT * factor, rel=1e-4)


def test_the_first_single_precision_answer_is_never_taken_as_it_is() -> None:
    """初解的殘差已經在目標內也要修一步才收：接近共振時單精度把負載的小量捨掉，殘差很小、座位聲壓卻差好幾倍（同 ``refine_to_limit``）。"""
    factor = _Scripted(1.0 - 2.0**-20, 1.0)
    found = _scripted(factor, limit=1e-3, target=1e-4)
    assert (found.refinement_steps, factor.calls, found.residuals) == (1, 2, (0.0,))
    exact = _Scripted(1.0)  # 殘差剛好是零：沒有東西可修，不多解，但步數照舊記一步
    assert (_scripted(exact).refinement_steps, exact.calls) == (1, 1)


def test_an_exact_first_answer_counts_one_step_but_meets_the_matrix_once(multiplied: list[int]) -> None:
    """初解剛好就是答案：步數記一、只解一次、矩陣也只乘一次——解沒動過，殘差不必重算；要修的那種才是「步數加一」次。"""
    exact, rough = _Scripted(1.0), _Scripted(1.0 - 2.0**-20, 1.0)
    found = _scripted(exact)
    assert (found.refinement_steps, exact.calls, multiplied, found.residuals, found.solutions.tolist()) == (1, 1, [1], (0.0,), [[1.0]])
    multiplied.clear()
    assert (_scripted(rough).refinement_steps, rough.calls, multiplied) == (1, 2, [1, 1])


# ---- 逐頻矩陣：原地換數值，跟每次重組逐位相同 ----

def _assembled(case: Case, row: Complex, frequency: float) -> Complex:
    """考卷自己照原本的寫法重組：整張疊表一起乘，每一步都是新的陣列。"""
    slabs = _slab_system(case)
    wave_number = 2.0 * np.pi * frequency / slabs._sound_speed
    weights = slabs.scales(frequency) * (row - slabs._neutral)
    data = np.asarray(slabs._stiffness - wave_number**2 * slabs._mass, dtype=np.complex128)
    data.real += slabs._table @ weights.real
    data.imag += slabs._table @ weights.imag
    return data


@pytest.mark.parametrize("material", list(ROOMS))
def test_the_reused_matrix_equals_a_fresh_one_bit_for_bit(material: str) -> None:
    """同一張矩陣輪流填很不一樣的材料與頻率：上一頻不留痕跡，倍率是零的係數跳過也不差一個位元。"""
    case, rng = _room(material), np.random.default_rng(2208)
    neutral, count = _slab_system(case)._neutral, case.coefficients.shape[1]
    reused = fem_slabs.ReusedSystem(_slab_system(case))
    air = neutral.astype(np.complex128)
    lossless = air + rng.normal(size=count)  # 只有實部
    sparse = np.where(rng.random(count) < 0.6, air, case.coefficients[2])
    barely = air + 1e-9 * (1.0 + 1.0j)  # 倍率很小、但不是零：不准當成零跳過
    only_last, only_first = air.copy(), air.copy()
    only_last[-1], only_first[0] = 2.0 - 1.0j, 0.5 + 3.0j
    first = None
    for row, frequency in ((case.coefficients[0], 31.5), (air, 63.0), (sparse, 125.0), (lossless, 31.5), (only_last, 63.0), (only_first, 63.0),
                           (barely, 63.0), (case.coefficients[1], 125.0)):
        matrix = reused.at(row, frequency)
        assert _bits(matrix.data) == _bits(_assembled(case, row, frequency)) == _bits(_slab_system(case).system(row, frequency).data)
        first = matrix if first is None else first
        assert matrix is first and np.array_equal(matrix.indices, case.fixed.indices) and np.array_equal(matrix.indptr, case.fixed.indptr)


def test_a_fresh_matrix_is_still_nobody_elses() -> None:
    """``system`` 照舊每次一份新的：後面再組一張，前面那張不變。"""
    case, slabs = _room("volume"), _slab_system(_room("volume"))
    first = slabs.system(case.coefficients[0], FREQUENCIES[0])
    before = _bits(first.data)
    assert not np.shares_memory(slabs.system(case.coefficients[1], FREQUENCIES[1]).data, first.data) and _bits(first.data) == before


def test_multiplying_in_place_is_the_same_product_and_never_copies_quietly() -> None:
    case, rng = _room("cloth"), np.random.default_rng(7)
    system = _slab_system(case).system(case.coefficients[1], FREQUENCIES[1])
    vectors = np.asarray(rng.normal(size=(system.shape[0], 9)) + 1j * rng.normal(size=(system.shape[0], 9)), dtype=np.complex128)
    out = np.full(vectors.shape, np.nan, dtype=np.complex128)
    fem_slabs.multiply_into(system, vectors, out)
    assert _bits(out) == _bits(np.asarray(system @ vectors))
    for left, right in ((np.asfortranarray(vectors), out), (vectors, np.asfortranarray(out))):  # 排法不對要報錯，不是默默寫進複本
        with pytest.raises(ValueError):
            fem_slabs.multiply_into(system, left, right)


# ---- 大塊記憶體：一場一份，用完就還 ----

class _Watched(StrictFactor):
    """記下每一次收到的運算元；自己盡量不配新的（矩陣是複對稱，逐列讀跟逐欄讀是同一張，不必轉），好讓量到的都是產品配的。"""

    def __init__(self, a: csr_matrix[np.complex64], b: Single) -> None:
        super().__init__(a, b)
        self.matrices, self.sides, self.answer = [a.data], [b], np.empty(b.shape, dtype=np.complex64, order="F")

    def reset_operands(self, *, a: csr_matrix[np.complex64] | None = None, b: Single | None = None) -> None:
        super().reset_operands(a=a, b=b)
        self.matrices += [] if a is None else [a.data]
        self.sides += [] if b is None else [b]

    def factorize(self) -> None:
        self.factor = splu(csc_matrix((self.a.data, self.a.indices, self.a.indptr), shape=self.a.shape))
        self.factorizations += 1

    def solve(self) -> Single:
        self.answer[:] = super().solve()
        return self.answer


def _swept(case: Case, sweep: ColumnSweep, loads: Sequence[Complex], names: tuple[str, ...],
           watch: Callable[[], None] = lambda: None) -> list[SolvedColumns]:
    """照產品那一條逐頻組裝、求解；``watch`` 在每一頻之後叫。"""
    reused, found = fem_slabs.ReusedSystem(_slab_system(case)), []
    for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
        found.append(sweep.solve(reused.at(row, frequency), loads, names=names, frequency_hz=frequency))
        watch()
    return found


def test_one_sweep_hands_the_factor_the_same_blocks_every_time() -> None:
    made: list[_Watched] = []

    def factory(a: csr_matrix[np.complex64], b: Single) -> _Watched:
        made.append(_Watched(a, b))
        return made[-1]

    case = _room("cloth")
    with DirectSolver() as solver:
        solver.solve(_request(case, solver.open_model(case.fixed), need=True, backend=_gpu(factory)))
    (factor,) = made
    assert len(factor.matrices) == len(FREQUENCIES) and len(factor.sides) > 2 * len(FREQUENCIES)
    assert all(np.shares_memory(item, factor.matrices[0]) for item in factor.matrices)
    assert all(np.shares_memory(item, factor.sides[0]) for item in factor.sides)


def test_no_block_as_big_as_the_matrix_is_allocated_per_frequency() -> None:
    """第一頻之後，組裝加求解同時佔用的新記憶體不到半張矩陣；逐頻重配的寫法一頻就要好幾張。"""
    case = _room("cloth")
    loads, names = _columns(case, 9)
    half, peaks = case.fixed.indices.size * 16 // 2, list[int]()

    def watch() -> None:
        peaks.append(tracemalloc.get_traced_memory()[1] - before[-1])
        before.append(tracemalloc.get_traced_memory()[0])
        tracemalloc.reset_peak()

    sweep = ColumnSweep(_gpu(_factory(_Watched)[1]))
    kept = np.setbufsize(256)  # numpy 換精度時自己用的小暫存大小固定、跟矩陣無關；這間房太小，不縮就會蓋過要看的東西
    tracemalloc.start()
    try:
        before = [tracemalloc.get_traced_memory()[0]]
        _swept(case, sweep, loads, names, watch)
    finally:
        tracemalloc.stop()
        np.setbufsize(kept)
        sweep.close()
    assert peaks[0] > 4 * half and max(peaks[1:]) < half, (peaks, half)


def test_closing_gives_the_blocks_back() -> None:
    """關掉之後沒有人留著那幾塊；失敗收掉的也一樣。交出去的解是唯讀的，寫不進重用的那一塊。"""
    kept: list[weakref.ref[NDArray[np.generic]]] = []

    class Forgetful(StrictFactor):
        def __init__(self, a: csr_matrix[np.complex64], b: Single) -> None:
            super().__init__(a, b)
            kept.extend((weakref.ref(a.data), weakref.ref(b)))

        def free(self) -> None:
            super().free()
            nothing = np.zeros((1, 1), dtype=np.complex64)
            self.a, self.b = csr_matrix(nothing), nothing

    case = _room("volume")
    loads, names = _columns(case, 2)
    sweep = ColumnSweep(_gpu(_factory(Forgetful)[1]))
    found = _swept(case, sweep, loads, names)
    assert not any(item.solutions.flags.writeable for item in found) and np.shares_memory(found[0].solutions, found[1].solutions)
    whole = found[0].solutions.base
    assert whole is not None
    kept.append(weakref.ref(whole))
    del found, whole
    assert all(item() is not None for item in kept)
    sweep.close()
    assert [item() for item in kept] == [None, None, None]
