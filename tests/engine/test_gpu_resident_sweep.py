"""#2221：固定薄層直解全程留在顯存的那一條。沒有顯卡，用 ``_fake_cuda`` 那套假程式庫跑真的產品與真的核心原始碼。

對照的答案都不是它自己：組裝跟處理器那一份 ``ReusedSystem`` 比逐位，解與導數跟處理器雙精度比同一把尺，殘差另外在處理器上用
``fem_sweep.relative_residual`` 重算。真卡的數字、秒數與顯存由 ``slow_gpu_resident_card.py`` 驗。

新模組一律在函式裡才匯入：還沒有它的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import contextlib
import dataclasses
import sys
from collections.abc import Callable, Iterator
from types import CodeType
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.physics import direct_api, fem_sweep, gpu_factor
from aosr.physics.direct_api import (
    BackendSettings, BackendUnavailable, DirectContractError, DirectSolveError, DirectSolver, SolverBackend, SweepResult, compare_sweeps,
    formal_gpu_factor,
)
from aosr.physics.fem_slabs import CoefficientKind, ReusedSystem, SlabSystem, SolvedColumns
from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS, relative_residual
from tests.engine._fake_cuda import FakeCuda, LibraryFailure, Single, SpMMAlg
from tests.engine.test_fem_adjoint import (
    ALL_NAMES, FREQUENCIES, GRADIENT_RULER, LIMIT, PRESSURE_RULER, ROOMS, TARGET, Case, Complex, _factory, _gpu, _hand_case, _request, _room,
    _room_answer, _slab_system, _solve,
)
from tests.engine.test_fem_adjoint import clean_process as clean_process

if TYPE_CHECKING:
    from aosr.physics.gpu_resident_sweep import Card, DeviceArray, ResidentSweep, Scope


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeCuda]:
    """裝上假程式庫；考完一定要什麼都還了、也沒有用錯過。"""
    found = FakeCuda()
    found.install(monkeypatch)
    yield found
    assert found.misuses == [] and found.leaks == []


def same_bits(one: NDArray[np.generic], other: NDArray[np.generic]) -> bool:
    """形狀、型別與每一個位元都相同。只回是或否：直接在 ``assert`` 裡比幾 MB 的內容，紅的時候 pytest 光找差異就要好幾分鐘。"""
    return one.shape == other.shape and one.dtype == other.dtype and one.tobytes() == other.tobytes()


def _formal() -> BackendSettings:
    return BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=LIMIT, factor_factory=formal_gpu_factor(), refinement_target=TARGET)


def _columns(case: Case, count: int) -> tuple[list[Complex], tuple[str, ...]]:
    """只求值是 2 欄，連伴隨是 9 欄。"""
    return [*case.loads, *case.samples.astype(np.complex128)][:count], ALL_NAMES[:count]


def _sweep(case: Case, settings: BackendSettings | None = None) -> ResidentSweep:
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    return ResidentSweep(_slab_system(case), settings or _formal())


def _loaded(case: Case, count: int = 9) -> ResidentSweep:
    sweep, (loads, names) = _sweep(case), _columns(case, count)
    sweep.load(loads, names=names)
    return sweep


def _recomputed(case: Case, row: Complex, frequency_hz: float, solved: SolvedColumns, count: int) -> list[float]:
    """交回來的解，在處理器上用處理器組的矩陣從頭量一次殘差。"""
    system = ReusedSystem(_slab_system(case)).at(row, frequency_hz)
    return [relative_residual(system, solved.solutions[:, column], load) for column, load in enumerate(_columns(case, count)[0])]


# ---- 走哪一條 ----

def test_the_formal_factor_stays_on_the_card_and_every_other_factor_keeps_the_old_road(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """指名正式 cuDSS 的走顯存那一條，不碰處理器組裝與舊的修正迴圈；處理器與考卷換進來的分解器照走原路，一次都不碰新的程式庫。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    case = _room("volume")

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("走錯路")

    with monkeypatch.context() as patched:
        patched.setattr(direct_api, "ColumnSweep", refuse)
        patched.setattr(direct_api, "ReusedSystem", refuse)
        _solve(case, backend=_formal())
    assert fake.kernels.count("assemble") == len(FREQUENCIES)
    seen = len(fake.calls)
    monkeypatch.setattr(ResidentSweep, "solve", refuse)
    made, factory = _factory()
    _solve(case, backend=_gpu(factory))
    _solve(case)
    assert len(made) == 1 and len(fake.calls) == seen


def test_a_replaced_formal_factor_does_not_reach_the_card(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """考卷把 ``gpu_factor.nvmath_factor`` 換成別的（別的考卷這樣模擬卡壞掉）：換上去的那一支要真的被叫到。"""
    made, factory = _factory()
    monkeypatch.setattr(gpu_factor, "nvmath_factor", factory)
    _solve(_hand_case(), backend=_formal())
    assert len(made) == 1 and fake.calls == []


@pytest.mark.parametrize("need", [False, True])
@pytest.mark.parametrize("material", list(ROOMS))
def test_pressure_gradient_and_residuals_pass_the_same_rulers(fake: FakeCuda, material: str, need: bool) -> None:
    """三種牆、只求值與連伴隨：聲壓與逐係數導數對處理器雙精度過同一把尺，殘差全部到修正目標，一頻至少修一步。"""
    case = _room(material)
    found = _solve(case, need=need, backend=_formal())
    reference = _room_answer(material) if need else _solve(case, need=False)
    difference = compare_sweeps(found, reference)
    assert float(np.max(difference.pressure)) <= PRESSURE_RULER
    assert (difference.gradient is not None) == need
    if difference.gradient is not None:
        assert float(np.max(difference.gradient)) <= GRADIENT_RULER
    assert found.worst_residual <= TARGET and found.short_of_target_hz == () and min(found.refinement_steps) >= 1
    assert found.residual_names == ALL_NAMES[:9 if need else 2]


def test_active_coefficients_give_the_same_columns_as_the_full_gradient(fake: FakeCuda) -> None:
    """只算一部分係數的導數：跟全部都算的那幾欄逐位相同，聲壓與殘差也相同。"""
    case = _room("cloth")
    whole = _solve(case, backend=_formal())
    mask = np.arange(len(case.keys)) % 3 == 1
    with DirectSolver() as solver:
        request = dataclasses.replace(_request(case, solver.open_model(case.fixed), need=True, backend=_formal()), active_coefficients=mask)
        part = solver.solve(request)
    assert whole.dp_dc is not None and part.dp_dc is None and part.active_derivatives is not None
    assert same_bits(part.active_derivatives.values, whole.dp_dc[..., mask])
    assert same_bits(part.pressure, whole.pressure) and same_bits(part.residual, whole.residual)


# ---- 核心：真的原始碼逐格核 ----

@contextlib.contextmanager
def _open_card() -> Iterator[tuple[Card, Scope]]:
    from aosr.physics.gpu_resident_sweep import Card, Scope

    card, scope = Card(), Scope()
    try:
        yield card, scope
    finally:
        card.sync()
        scope.close()
        card.close()


def _read(card: Card, array: DeviceArray) -> NDArray[np.generic]:
    host = np.empty(array.shape, dtype=array.dtype, order=array.order)
    card.read(array, host)
    return host


@pytest.mark.parametrize("material", list(ROOMS))
def test_the_assembled_matrix_equals_the_processor_bit_for_bit(fake: FakeCuda, material: str) -> None:
    """亂數係數（連最後一位都要進位）、剛好是空氣的、只有實部或虛部的都有：雙精度逐位相同，單精度就是它四捨五入。"""
    from aosr.physics.gpu_resident_sweep import _Matrix

    case, random = _room(material), np.random.default_rng(2221)
    slabs = _slab_system(case)
    reference, count = ReusedSystem(slabs), len(case.keys)
    neutral = np.array([kind.neutral for _, kind, _ in case.bases], dtype=np.complex128)
    with _open_card() as (card, scope):
        matrix = _Matrix(card, scope, slabs.parts(), slabs.coefficients)
        for frequency in (17.3, 63.0, 199.9):
            row = random.normal(size=count) * 3.0 + 1j * random.normal(size=count)
            some = np.where(random.random(count) < 0.5, neutral, row)
            for turn, asked in enumerate((row, neutral, neutral + row.real, neutral + 1j * row.imag, some)):
                changed = asked.astype(np.complex128)
                matrix.fill(*slabs.numbers(changed, frequency))
                expected = reference.at(changed, frequency).data
                assert same_bits(_read(card, matrix.values), expected), (material, frequency, turn)
                assert same_bits(_read(card, matrix.single), expected.astype(np.complex64))


def test_the_compiler_is_told_to_keep_multiply_and_add_apart(fake: FakeCuda) -> None:
    """乘加併成一步會改掉末位；快速數學、把極小數當零也會。編譯選項逐格核，多給一格也要有人看過。"""
    with _open_card():
        assert fake.options == [{"std": "c++17", "arch": "sm_86", "fma": False, "ftz": False, "prec_div": True, "prec_sqrt": True}]


def test_the_kernel_source_would_show_a_fused_multiply_add(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐位那一題有沒有牙：准編譯器併乘加，同一份原始碼組出來的矩陣就跟處理器差在末位。"""
    from aosr.physics.gpu_resident_sweep import _Matrix

    original = fake.core.ProgramOptions
    monkeypatch.setattr(fake.core, "ProgramOptions", lambda **options: original(**(options | {"fma": True})))
    case = _room("cloth")
    slabs, row = _slab_system(case), (np.random.default_rng(5).normal(size=len(case.keys)) * (1.3 + 0.7j)).astype(np.complex128)
    with _open_card() as (card, scope):
        matrix = _Matrix(card, scope, slabs.parts(), slabs.coefficients)
        matrix.fill(*slabs.numbers(row, 63.0))
        assert not same_bits(_read(card, matrix.values), ReusedSystem(slabs).at(row, 63.0).data)


def test_a_copy_is_finished_before_the_call_returns(fake: FakeCuda) -> None:
    """搬進搬出都等做完才回：主機那一塊可能馬上被改掉或放掉。"""
    given = np.arange(6, dtype=np.float64)
    with _open_card() as (card, scope):
        block, back = card.upload(scope, "甲", given), np.zeros(6)
        assert fake.queue == []
        card.read(block, back)
        assert fake.queue == [] and same_bits(back, given)


def test_vector_kernels_equal_the_same_arithmetic_on_the_processor(fake: FakeCuda) -> None:
    """長到要用第二層分組的向量：換排法、縮放、相減逐位相同；平方和與最大模方對處理器同一個算式。"""
    from aosr.physics.gpu_resident_sweep import _GROUP, _SPAN, Use

    size, columns = _SPAN * _GROUP * 2 + 77, 3
    shape, random = (size, columns), np.random.default_rng(7)
    loads, product = (random.normal(size=shape) + 1j * random.normal(size=shape) for _ in range(2))
    chunks = -(-size // _SPAN)
    groups = -(-chunks // _GROUP)
    assert groups == 3
    with _open_card() as (card, scope):
        b, p = card.upload(scope, "b", loads), card.upload(scope, "p", product)
        r, u = (card.empty(scope, name, np.complex128, shape) for name in "ru")
        single = card.empty(scope, "s", np.complex64, shape, "F")
        parts, sums = (card.empty(scope, "加", np.complex128, (count, columns)) for count in (chunks, groups))
        card.run("residual_parts", chunks * columns, size, columns, Use(b, np.complex128, shape), Use(p, np.complex128, shape),
                 Use(r, np.complex128, shape, written=True), Use(parts, np.complex128, (chunks, columns), written=True))
        card.run("gather_parts", groups * columns, chunks, columns, Use(parts, np.complex128, (chunks, columns)),
                 Use(sums, np.complex128, (groups, columns), written=True))
        difference = loads - product
        squares = difference.real * difference.real + difference.imag * difference.imag
        assert same_bits(_read(card, r), difference)
        found = np.asarray(_read(card, sums), dtype=np.complex128)
        assert found.real.sum(axis=0) == pytest.approx(squares.sum(axis=0), rel=1e-13)
        assert found.imag.max(axis=0).tolist() == squares.max(axis=0).tolist()
        factor, scale = 1.0 / 3.7, 0.3
        card.run("lower_columns", size * columns, size, columns, Use(r, np.complex128, shape), factor, Use(single, np.complex64, shape, "F", written=True))
        lowered = np.empty(shape, dtype=np.complex64)
        lowered.real, lowered.imag = difference.real * factor, difference.imag * factor
        assert same_bits(_read(card, single), lowered)
        added = np.empty(shape, dtype=np.complex128)
        added.real, added.imag = lowered.real.astype(np.float64) * scale, lowered.imag.astype(np.float64) * scale
        for fresh, expected in ((1, added), (0, added + added)):
            card.run("raise_columns", size * columns, size, columns, Use(single, np.complex64, shape, "F"), scale, fresh,
                     Use(u, np.complex128, shape, written=True))
            assert same_bits(_read(card, u), expected)


# ---- 固定模型：交出去的改不回來，壞的上不了卡 ----

MODEL = ("indptr", "indices", "stiffness", "mass", "basis_offsets", "basis_slots", "basis_values")
SHARED = ("indptr", "indices", "stiffness", "mass")  # ``parts()`` 直接交出去、沒有另抄的那四塊


def _lent(sealed: bool) -> tuple[SlabSystem, dict[str, NDArray[np.generic]]]:
    """用真房的七塊另抄一份建組裝器（``_room`` 那份整檔共用，不能拿來改），連同交進去的那七塊一起回。

    ``sealed``：固定模型那一種，底下是改不動的 ``bytes``；否則是一般陣列。"""
    fixed = _room("volume").fixed
    lent = {name: cast("NDArray[np.generic]", getattr(fixed, name)).copy() for name in MODEL}
    if sealed:
        lent = {name: np.frombuffer(array.tobytes(), dtype=array.dtype) for name, array in lent.items()}
    slabs = SlabSystem(**lent, kinds=fixed.coefficient_kinds,  # type: ignore[arg-type]  # expires=2027-12-31 reason=七塊逐名交
                       sound_speed_m_s=fixed.sound_speed_m_s, density_kg_m3=fixed.density_kg_m3)
    return slabs, lent


type _State = dict[str, tuple[str, tuple[int, ...], bytes]]


def _state(arrays: dict[str, NDArray[np.generic]]) -> _State:
    """每一塊現在的型別、形狀與內容。只看、不拿去算：真的被改到時，一算就是讀寫到別人的記憶體。"""
    return {name: (str(array.dtype), array.shape, array.tobytes()) for name, array in arrays.items()}


def _kept_inside(slabs: SlabSystem) -> _State:
    """組裝器自己留的每一塊。"""
    return _state({name: cast("NDArray[np.generic]", getattr(slabs, f"_{name}")) for name in SHARED}
                  | {"疊表數值": slabs._table.data, "疊表位置": slabs._table.indices, "疊表段界": slabs._table.indptr})


@pytest.mark.parametrize("sealed", [True, False], ids=["固定模型那種", "一般陣列"])
def test_nothing_handed_out_reaches_back_into_the_assembler(fake: FakeCuda, sealed: bool) -> None:
    """``parts()`` 交出去的每一塊，連同從它往回找得到的每一層：開不回可寫、改型別只改到它自己，組裝器與當初交進來的固定模型都沒被
    動到。之後處理器與顯卡組出來的一格都沒變。"""
    from aosr.physics.gpu_resident_sweep import _Matrix

    case, (slabs, lent) = _room("volume"), _lent(sealed)
    row, frequency, before = case.coefficients[0], FREQUENCIES[0], (_kept_inside(slabs), _state(lent))
    expected, parts = slabs.system(row, frequency).data.copy(), slabs.parts()
    for name in SHARED:
        layer: object = getattr(parts, name)
        assert np.shares_memory(getattr(slabs, f"_{name}"), getattr(parts, name))  # 沒有為了隔開而多抄一份
        assert np.shares_memory(getattr(parts, name), lent[name]) == sealed
        while isinstance(layer, np.ndarray):
            with pytest.raises(ValueError, match="WRITEABLE"):
                layer.setflags(write=True)
            setattr(layer, "dtype", np.dtype(np.uint8))
            layer = layer.base
    for name in ("offsets", "owners", "entries"):  # 這三塊本來就是現做的
        getattr(parts, name)[:] = 99
    assert (_kept_inside(slabs), _state(lent)) == before
    assert same_bits(slabs.system(row, frequency).data, expected)
    with _open_card() as (card, scope):
        matrix = _Matrix(card, scope, slabs.parts(), slabs.coefficients)
        matrix.fill(*slabs.numbers(row, frequency))
        assert same_bits(_read(card, matrix.values), expected)


@pytest.mark.parametrize("sealed", [True, False], ids=["固定模型那種", "一般陣列"])
def test_changing_the_type_of_what_was_handed_in_changes_nothing(sealed: bool) -> None:
    """內容改不動的陣列，物件自己的型別與形狀還是改得動：建完才改交進來的那一把，組裝器留的不准跟著變。"""
    case, (slabs, lent) = _room("volume"), _lent(sealed)
    row, frequency, before = case.coefficients[0], FREQUENCIES[0], _kept_inside(slabs)
    expected = slabs.system(row, frequency).data.copy()
    for array in lent.values():
        setattr(array, "dtype", np.dtype(np.uint8))
    assert _kept_inside(slabs) == before
    assert same_bits(slabs.system(row, frequency).data, expected)


def _tiny() -> SlabSystem:
    """三個自由度的對角矩陣、兩個係數。照非零格排的疊表是段界 0、1、2、3，係數 0、1、0。"""
    return SlabSystem(indptr=np.arange(4, dtype=np.int32), indices=np.arange(3, dtype=np.int32), stiffness=np.full(3, 2.0), mass=np.zeros(3),
                      basis_offsets=np.array([0, 2, 3], dtype=np.int64), basis_slots=np.array([0, 2, 1], dtype=np.int32),
                      basis_values=np.ones(3), kinds=(CoefficientKind.STIFFNESS,) * 2, sound_speed_m_s=343.0, density_kg_m3=1.2)


def _places(*values: int) -> NDArray[np.int32]:
    return np.array(values, dtype=np.int32)


BAD_UPLOADS: dict[str, tuple[str, dict[str, NDArray[np.generic]]]] = {
    "段界不從零起": ("矩陣的段界", {"indptr": _places(1, 1, 2, 3)}), "段界不到總數": ("矩陣的段界", {"indptr": _places(0, 1, 2, 2)}),
    "段界超過總數": ("矩陣的段界", {"indptr": _places(0, 1, 2, 4)}), "段界倒退": ("矩陣的段界", {"indptr": _places(0, 2, 1, 3)}),
    "欄號超出": ("矩陣的位置", {"indices": _places(0, 1, 3)}), "欄號是負的": ("矩陣的位置", {"indices": _places(0, -1, 2)}),
    "欄號是 64 位元": ("矩陣的欄號.*32 位元", {"indices": np.arange(3, dtype=np.int64)}),
    "剛度少一格": ("剛度", {"stiffness": np.ones(2)}), "剛度是單精度": ("剛度", {"stiffness": np.ones(3, dtype=np.float32)}),
    "質量少一格": ("質量", {"mass": np.ones(2)}),
    "疊表段界不從零起": ("疊表的段界", {"offsets": _places(1, 1, 2, 3)}), "疊表段界不到總數": ("疊表的段界", {"offsets": _places(0, 1, 2, 2)}),
    "疊表段界倒退": ("疊表的段界", {"offsets": _places(0, 2, 1, 3)}), "疊表段界少一格": ("疊表的段界", {"offsets": _places(0, 1, 3)}),
    "疊表的係數超出": ("疊表的位置", {"owners": _places(0, 2, 0)}), "疊表的係數是負的": ("疊表的位置", {"owners": _places(0, -1, 0)}),
    "疊表數值少一格": ("疊表的數值", {"entries": np.ones(2)}),
}


@pytest.mark.parametrize("name", list(BAD_UPLOADS))
def test_a_malformed_model_is_refused_before_anything_is_uploaded(fake: FakeCuda, name: str) -> None:
    """程式庫與核心只收裸位址，位置錯了不會講。所以真的要搬的那一份，搬第一塊之前從頭核一次，講得出是哪一塊。"""
    from aosr.physics.gpu_resident_sweep import _Matrix

    said, changed = BAD_UPLOADS[name]
    slabs = _tiny()
    with _open_card() as (card, scope):
        _Matrix(card, scope, slabs.parts(), slabs.coefficients)  # 沒動過的是好的：下面被拒不是因為別的
        seen = len(fake.calls)
        with pytest.raises(DirectContractError, match=said):
            _Matrix(card, scope, slabs.parts()._replace(**changed), slabs.coefficients)  # type: ignore[arg-type]  # expires=2027-12-31 reason=逐格換成壞的
        assert len(fake.calls) == seen


@pytest.mark.parametrize(("where", "bad", "said"), [
    ("_indptr", _places(0, 2, 1, 3), "矩陣的段界"), ("_indptr", _places(0, 1, 2, 4), "矩陣的段界"), ("_indices", _places(2, 1, 3), "矩陣的位置"),
    ("indptr", _places(1, 2, 3), "疊表的段界"), ("indptr", _places(0, 4, 3), "疊表的段界"), ("indices", _places(0, 2, 3), "疊表的位置"),
])
def test_a_broken_assembler_never_reaches_any_library(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, where: str, bad: NDArray[np.int32],
                                                      said: str) -> None:
    """萬一組裝器自己留的那一份還是壞了（這裡直接換掉）：第一次上卡之前就停，講得出是哪一塊。壞的疊表連換排法的 scipy 都進不去。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    def reached() -> None:
        raise AssertionError("壞的位置交給 scipy 了")

    slabs = _tiny()
    if where.startswith("_"):
        monkeypatch.setattr(slabs, where, np.frombuffer(bad.tobytes(), dtype=bad.dtype))  # 底下照舊是 bytes，壞的只有內容
    else:
        monkeypatch.setattr(slabs._table, where, bad)
        monkeypatch.setattr(slabs._table, "tocsr", reached)
    fake.fail_on = "cusparse.create_csr"  # 沒擋下來的話到這裡為止，不讓假的那一套真的拿壞位置去算
    with ResidentSweep(slabs, _formal()) as sweep:
        sweep.load([np.ones(3, dtype=np.complex128)], names=("甲",))
        with pytest.raises(DirectSolveError, match=said) as caught:
            sweep.solve(np.ones(2, dtype=np.complex128), 40.0)
    assert not isinstance(caught.value, BackendUnavailable)  # 是模型壞了，不是顯卡不能用
    assert fake.calls == [] and fake.leaks == []


# 原本的疊表照係數排：段界 0、2、3，位置 0、2、1。這裡每一種都是 scipy 自己不核、直接拿去讀寫的。
BAD_TABLES: dict[str, tuple[str, str, object]] = {
    "段界少一格": ("疊表的段界", "indptr", _places(0, 3)), "段界多一格": ("疊表的段界", "indptr", _places(0, 1, 2, 3)),
    "段界是二維": ("疊表的段界", "indptr", _places(0, 2, 3).reshape(3, 1)), "段界是小數": ("疊表的段界", "indptr", np.array([0.0, 2.0, 3.0])),
    "段界跳著放": ("疊表的段界", "indptr", _places(0, 9, 2, 9, 3, 9)[::2]), "段界是 64 位元": ("疊表的段界", "indptr", np.array([0, 2, 3])),
    "位置是小數": ("疊表的位置", "indices", np.array([0.0, 2.0, 1.0])), "位置是二維": ("疊表的位置", "indices", _places(0, 2, 1).reshape(3, 1)),
    "數值是單精度": ("疊表的數值", "data", np.ones(3, dtype=np.float32)), "數值是二維": ("疊表的數值", "data", np.ones((3, 1))),
    "數值少一格": ("疊表的數值", "data", np.ones(2)),
    "形狀少一列": ("疊表的形狀", "_shape", (2, 2)), "形狀多一欄": ("疊表的形狀", "_shape", (3, 3)),
}


@pytest.mark.parametrize("name", list(BAD_TABLES))
def test_a_misshapen_table_is_refused_before_scipy_reorders_it(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """換排法的是 scipy 的底層程式，只照形狀去讀段界與位置：少一格、是小數或不是一維，都要在叫它之前拒，一次都不准叫到。"""
    said, field, bad = BAD_TABLES[name]
    slabs, reached = _tiny(), list[str]()
    slabs.parts()  # 沒動過的是好的：下面被拒不是因為別的

    def reorder() -> None:
        reached.append(name)
        raise AssertionError("壞的疊表交給 scipy 了")

    monkeypatch.setattr(slabs._table, field, bad)
    monkeypatch.setattr(slabs._table, "tocsr", reorder)
    with pytest.raises(DirectContractError, match=said):
        slabs.parts()
    assert reached == []


# ---- 收不收：跟原來同一套規則 ----

def _times(factor: float) -> Callable[[Single, int], Single]:
    return lambda found, turn: np.asarray(found * np.float32(factor), dtype=np.complex64)


def test_the_returned_residual_belongs_to_the_returned_solution(fake: FakeCuda) -> None:
    """每次回代都少兩成：停下來時殘差離捨入誤差還遠，交回的殘差跟在處理器上拿交回的解重算的對得到百分之一；沿用上一步的會差五倍。"""
    fake.spoil = _times(0.8)
    settings, case = dataclasses.replace(_formal(), max_relative_residual=1e-3, refinement_target=1e-3), _room("cloth")
    loads, names = _columns(case, 9)
    with _sweep(case, settings) as sweep:
        sweep.load(loads, names=names)
        for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
            solved = sweep.solve(row, frequency)
            assert solved.refinement_steps >= 3 and 1e-5 < max(solved.residuals) <= 1e-3
            assert list(solved.residuals) == pytest.approx(_recomputed(case, row, frequency, solved, 9), rel=1e-2)


def test_an_exact_first_answer_still_counts_one_step_and_is_not_solved_again(fake: FakeCuda) -> None:
    """單位矩陣乘二：單精度初解一格不差、殘差剛好是零，仍然記一步，而且不拿零去除、不再回代。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    slabs = SlabSystem(indptr=np.arange(4, dtype=np.int32), indices=np.arange(3, dtype=np.int32), stiffness=np.full(3, 2.0), mass=np.zeros(3),
                       basis_offsets=np.array([0, 1], dtype=np.int64), basis_slots=np.zeros(1, dtype=np.int32), basis_values=np.ones(1),
                       kinds=(CoefficientKind.STIFFNESS,), sound_speed_m_s=343.0, density_kg_m3=1.2)
    with ResidentSweep(slabs, _formal()) as sweep:
        sweep.load([np.array([1.0, 0.0, 4.0j])], names=("source:L0",))
        solved = sweep.solve(np.ones(1, dtype=np.complex128), 40.0)
        assert solved.residuals == (0.0,) and solved.refinement_steps == 1
        assert solved.solutions[:, 0].tolist() == [0.5, 0.0, 2.0j]
    assert fake.cudss.phases.count(fake.cudss.Phase.SOLVE) == 1


def test_a_good_enough_first_answer_is_still_refined_once(fake: FakeCuda) -> None:
    """把目標放鬆到千分之一，單精度初解（約千萬分之一）仍然不能直接收：至少修一步，收下的是修過的那一個。"""
    settings, case = dataclasses.replace(_formal(), max_relative_residual=1e-3, refinement_target=1e-3), _room("volume")
    loads, names = _columns(case, 2)
    with _sweep(case, settings) as sweep:
        sweep.load(loads, names=names)
        solved = sweep.solve(case.coefficients[0], FREQUENCIES[0])
        assert solved.refinement_steps == 1 and max(solved.residuals) < 1e-10


def test_stopping_between_target_and_limit_is_accepted_but_listed(fake: FakeCuda, capsys: pytest.CaptureFixture[str]) -> None:
    """每修一步只剩八分之一：修滿十步停在目標與上限之間，照收，但頻點要列名、關掉時講出來。"""
    fake.spoil = _times(0.875)
    case = _hand_case()
    result = _solve(case, backend=_formal())
    assert result.refinement_steps == (MAX_REFINEMENT_STEPS,) * 2 and TARGET < result.worst_residual <= LIMIT
    assert result.short_of_target_hz == case.frequencies == tuple(fem_sweep._GpuFactory.short_of_target)
    assert "沒到修正目標（照收）：40、100 Hz" in capsys.readouterr().err


def test_a_residual_beyond_the_limit_is_refused_by_name(fake: FakeCuda) -> None:
    """每修一步還剩一半：修滿十步遠遠超過上限，報錯點名頻率與右側，模型的識別作廢、全部還掉。"""
    fake.spoil = _times(0.5)
    case = _hand_case()
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        with pytest.raises(DirectSolveError, match=r"40\.0 Hz.*右側 source:L0.*殘差"):
            solver.solve(_request(case, model, need=True, backend=_formal()))
        assert fake.leaks == []
        with pytest.raises(DirectContractError):
            solver.solve(_request(case, model, need=True, backend=_formal()))


def test_a_residual_half_again_over_the_limit_is_refused(fake: FakeCuda) -> None:
    """修滿十步停在上限的一倍半，正是上限被放寬一倍就會漏掉的那一段。先用放寬一倍的上限證明殘差真的停在那裡，再考正式的必拒。"""
    fake.spoil = _times(0.8423018937318559)  # 每一步剩 0.158，十一次回代後約 1.5e-9
    case = _hand_case()
    loose = _solve(case, backend=dataclasses.replace(_formal(), max_relative_residual=2.0 * LIMIT))
    assert loose.refinement_steps == (MAX_REFINEMENT_STEPS,) * 2 and 1.4 * LIMIT < loose.worst_residual < 1.6 * LIMIT
    with pytest.raises(DirectSolveError, match=r"40\.0 Hz.*右側 source:L0.*殘差"):
        _solve(case, backend=_formal())


NAMES = ("甲", "乙", "丙")
JUST_OVER = [float(np.nextafter(LIMIT, 1.0)), 1.5 * LIMIT, 2.0 * LIMIT]


@pytest.mark.parametrize("over", JUST_OVER)
@pytest.mark.parametrize("place", range(3))
def test_refinement_accepts_the_limit_itself_and_nothing_above_it(place: int, over: float) -> None:
    """修滿十步：剛好等於上限的收，三欄裡只有一欄多出最後一位也拒，點名那一欄。"""
    from aosr.physics.fem_slabs import refine

    def stuck(residuals: tuple[float, ...]) -> tuple[tuple[float, ...], int]:
        return refine(lambda: residuals, lambda: True, names=NAMES, frequency_hz=40.0, goal=TARGET, limit=LIMIT)

    assert stuck((LIMIT,) * 3) == ((LIMIT,) * 3, MAX_REFINEMENT_STEPS)
    with pytest.raises(RuntimeError, match=f"右側 {NAMES[place]}、"):
        stuck(tuple(over if column == place else LIMIT for column in range(3)))


@pytest.mark.parametrize("over", JUST_OVER)
@pytest.mark.parametrize("place", range(3))
def test_the_last_gate_accepts_the_limit_itself_and_nothing_above_it(place: int, over: float) -> None:
    """交出去之前的最後一關，不靠修正那一關先擋：同一條界線、同樣點名。"""
    from aosr.physics.fem_slabs import require_within

    def leave(residuals: tuple[float, ...]) -> None:
        solved = SolvedColumns(np.zeros((1, 3), dtype=np.complex128), residuals, MAX_REFINEMENT_STEPS)
        require_within(solved, NAMES, frequency_hz=40.0, limit=LIMIT)

    leave((LIMIT,) * 3)
    with pytest.raises(DirectSolveError, match=f"右側 {NAMES[place]}、"):
        leave(tuple(over if column == place else LIMIT for column in range(3)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_one_non_finite_entry_anywhere_is_refused(fake: FakeCuda, bad: float) -> None:
    """一格非數字或無限大，不論在哪一欄、第幾次回代：不能被最大值那一格吃掉。"""
    def spoil(found: Single, turn: int) -> Single:
        changed = found.copy()
        if turn == 2:
            changed[len(changed) // 2, 5] = bad
        return changed

    fake.spoil = spoil
    case = _room("volume")
    with _loaded(case) as sweep, pytest.raises(DirectSolveError, match=ALL_NAMES[5]):
        sweep.solve(case.coefficients[0], FREQUENCIES[0])


def test_the_product_is_the_reproducible_algorithm_and_prepared_once(fake: FakeCuda) -> None:
    """官方只保證 ``CSR_ALG3`` 重跑逐位相同：整場只用它，前處理一種欄數只做一次；同一題算兩次，解與殘差逐位相同。"""
    fake.spoil = _times(1.0 - 1e-3)
    case, answers = _room("piston"), []
    for _ in range(2):
        prepared = fake.cusparse.prepared
        with _loaded(case) as sweep:
            solved = [sweep.solve(row, frequency) for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True)]
            answers.append((solved[-1].solutions.copy(), [found.residuals for found in solved]))
        assert fake.cusparse.prepared == prepared + 1
    assert same_bits(answers[0][0], answers[1][0]) and answers[0][1] == answers[1][1]
    assert set(fake.algorithms) == {int(SpMMAlg.CSR_ALG3)}


def test_every_frequency_is_ordered_once_and_factored_from_scratch(fake: FakeCuda) -> None:
    """排程整場一次；每一頻都是完整的分解。每一個解只乘一次矩陣。"""
    case = _room("volume")
    with _loaded(case) as sweep:
        steps = [sweep.solve(row, frequency).refinement_steps for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True)]
        assert sweep.refinement_steps == steps and sweep.short_of_target == []
    phase = fake.cudss.Phase
    assert fake.cudss.phases[0] == phase.ANALYSIS and fake.cudss.phases.count(phase.ANALYSIS) == 1
    assert fake.cudss.phases.count(phase.FACTORIZATION) == len(FREQUENCIES)
    assert fake.cusparse.products == sum(count + 1 for count in steps)


# ---- 裸位址：一格不合就不交出去 ----

def _wrong_uses(card: Card, scope: Scope) -> dict[str, Callable[[], list[int]]]:
    """每一條都是真的會讓程式庫讀寫到別處的寫法。"""
    from aosr.physics.gpu_resident_sweep import DeviceArray, Scope, Use

    good, column = card.empty(scope, "好的", np.complex128, (6, 2)), card.empty(scope, "欄優先", np.complex64, (6, 2), "F")
    places, other = card.upload(scope, "位置", np.arange(3, dtype=np.int32)), Scope()
    gone = card.empty(other, "放掉的", np.complex128, (6, 2))
    other.close()
    inside, zero = DeviceArray("疊著的", good.address + 32, np.dtype(np.complex128), (4, 2), "C"), DeviceArray("空位址", 0, good.dtype, (6, 2), "C")
    card._live[inside.address] = inside
    scope.own(inside, lambda array: card._live.pop(array.address))
    copied = dataclasses.replace(good)
    return {
        "複數當成單精度": lambda: card.places(Use(good, np.complex64, (6, 2))),
        "複數當成實數": lambda: card.places(Use(good, np.float64, (6, 2))),
        "整數位置當成小數": lambda: card.places(Use(places, np.float64, (3,))),
        "少一欄": lambda: card.places(Use(good, np.complex128, (6, 1))),
        "多一列": lambda: card.places(Use(good, np.complex128, (7, 2))),
        "攤成一維": lambda: card.places(Use(good, np.complex128, (12,))),
        "列優先當成欄優先": lambda: card.places(Use(good, np.complex128, (6, 2), "F")),
        "欄優先當成列優先": lambda: card.places(Use(column, np.complex64, (6, 2))),
        "已經放掉": lambda: card.places(Use(gone, np.complex128, (6, 2))),
        "空位址": lambda: card.places(Use(zero, np.complex128, (6, 2))),
        "不是這張卡登記的那一個": lambda: card.places(Use(copied, np.complex128, (6, 2))),
        "要寫的就是要讀的": lambda: card.places(Use(good, np.complex128, (6, 2)), Use(good, np.complex128, (6, 2), written=True)),
        "要寫的疊到要讀的": lambda: card.places(Use(good, np.complex128, (6, 2), written=True), Use(inside, np.complex128, (4, 2))),
    }


def test_every_wrong_use_of_a_device_address_is_refused(fake: FakeCuda) -> None:
    """型別、形狀、排法、死活、空位址、疊在一起，每一種都在交出去之前拒；對的那幾種照給。"""
    from aosr.physics.gpu_resident_sweep import DeviceError, Use

    with _open_card() as (card, scope):
        let_through = []
        for name, ask in _wrong_uses(card, scope).items():
            try:
                ask()
            except DeviceError:
                continue
            let_through.append(name)
        assert let_through == []
        fine = card.empty(scope, "好的", np.complex128, (6, 2))
        assert card.places(Use(fine, np.complex128, (6, 2)), Use(fine, np.complex128, (6, 2))) == [fine.address] * 2  # 都只讀，可以是同一塊
        assert (fine.lead, card.empty(scope, "欄優先", np.complex64, (6, 2), "F").lead) == (2, 6)


@pytest.mark.parametrize("shape", [(), (0,), (0, 2), (6, 0)])
def test_an_empty_block_is_never_allocated(fake: FakeCuda, shape: tuple[int, ...]) -> None:
    from aosr.physics.gpu_resident_sweep import DeviceError

    with _open_card() as (card, scope):
        before = len(fake.calls)
        with pytest.raises(DeviceError, match="空的"):
            card.empty(scope, "空的", np.complex128, shape)
        assert len(fake.calls) == before


def test_a_kernel_with_a_wrong_block_is_not_launched(fake: FakeCuda) -> None:
    from aosr.physics.gpu_resident_sweep import DeviceError, Use

    with _open_card() as (card, scope):
        values, out = card.empty(scope, "雙", np.complex128, (4,)), card.empty(scope, "單", np.complex64, (4,))
        with pytest.raises(DeviceError):
            card.run("lower_matrix", 4, 4, Use(values, np.complex128, (4,)), Use(out, np.complex128, (4,), written=True))
        assert fake.kernels == []


def _host_blocks() -> dict[str, NDArray[np.generic]]:
    right = np.zeros((6, 2), dtype=np.complex128)
    locked = right.copy()
    locked.flags.writeable = False
    return {"型別": right.astype(np.complex64), "形狀": np.zeros((2, 6), dtype=np.complex128), "欄優先": np.asfortranarray(right),
            "跳著放": np.zeros((6, 4), dtype=np.complex128)[:, ::2], "不可寫": locked}


@pytest.mark.parametrize("name", list(_host_blocks()))
def test_the_host_side_of_a_copy_is_checked_too(fake: FakeCuda, name: str) -> None:
    """搬進搬出的主機那一頭：型別、形狀、排法不合都拒；不可寫的只能拿來搬上去。"""
    from aosr.physics.gpu_resident_sweep import DeviceError

    host = _host_blocks()[name]
    with _open_card() as (card, scope):
        array = card.empty(scope, "一塊", np.complex128, (6, 2))
        seen = fake.calls.count("cudaMemcpyAsync")
        with pytest.raises(DeviceError):
            card.read(array, host)
        if name != "不可寫":
            with pytest.raises(DeviceError):
                card.write(array, host)
        assert fake.calls.count("cudaMemcpyAsync") == seen


def test_the_library_calls_check_their_blocks_before_every_use(fake: FakeCuda) -> None:
    """描述裡記的是裸位址：矩陣、向量或前處理那一塊暫存先被放掉，下一次乘或回代之前就要停。"""
    from aosr.physics.gpu_resident_sweep import DeviceError

    case = _room("volume")
    for victim in ("矩陣乘法的暫存", "解", "單精度右側", "雙精度矩陣"):
        with _loaded(case) as sweep:
            sweep.solve(case.coefficients[0], FREQUENCIES[0])
            card, columns = sweep._card, sweep._columns
            assert card is not None and columns is not None
            address = next(place for place, array in card._live.items() if array.what == victim)
            taken = card._live.pop(address)
            products, phases = fake.cusparse.products, len(fake.cudss.phases)
            with pytest.raises(DeviceError, match=victim):
                (columns._factor.solve if victim == "單精度右側" else columns._product)()
            assert (fake.cusparse.products, len(fake.cudss.phases)) == (products, phases)
            card._live[address] = taken


# ---- 還乾淨 ----

def test_closing_returns_everything_and_can_be_repeated(fake: FakeCuda) -> None:
    case = _room("volume")
    sweep = _loaded(case)
    solved = sweep.solve(case.coefficients[0], FREQUENCIES[0])
    kept = solved.solutions.copy()
    assert fake.leaks != []
    for _ in range(3):
        sweep.close()
        assert fake.leaks == [] and fake.live_bytes == 0
    assert same_bits(solved.solutions, kept)  # 主機那一塊還在交出去的人手上
    with pytest.raises(DirectSolveError, match="已關閉"):
        sweep.solve(case.coefficients[0], FREQUENCIES[0])
    loads, names = _columns(case, 2)
    with pytest.raises(DirectSolveError, match="已關閉"):
        sweep.load(loads, names=names)


def test_closing_before_the_first_solve_never_touches_the_card(fake: FakeCuda) -> None:
    _loaded(_room("volume")).close()
    assert fake.calls == []


def _short_run() -> None:
    """2 欄再 4 欄各解一頻：建立、換欄、關閉全部走過。"""
    case = _hand_case()
    columns = [*case.loads, *case.samples.astype(np.complex128)]
    with _sweep(case) as sweep:
        for count in (2, 4):
            sweep.load(columns[:count], names=[f"右側 {index}" for index in range(count)])
            sweep.solve(case.coefficients[0], 40.0)


def test_a_failure_at_any_library_call_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    """整場的每一次程式庫呼叫各失敗一次：每一次都要報錯，而且除了那一樣真的放不掉的，其餘全部還掉、之後也沒有再用到。"""
    clean = FakeCuda()
    clean.install(monkeypatch)
    _short_run()
    assert clean.leaks == [] and clean.misuses == [] and len(clean.calls) > 100
    for turn, name in enumerate(clean.calls, start=1):
        fake = FakeCuda()
        fake.install(monkeypatch)
        fake.fail_at = turn
        with pytest.raises(Exception, match="失敗|放不掉"):
            _short_run()
        assert fake.leaks == [] and fake.misuses == [] and fake.live_bytes == 0, (turn, name, fake.leaks, fake.misuses)
        assert len(fake.refused) == int(name == "cudaFree" or name.startswith("放掉")), (turn, name, fake.refused)


def test_everything_else_is_returned_when_one_release_keeps_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    """每一種資源各試一次「怎麼放都放不掉」：其餘的照放，最後把錯報出來，再關一次不會重放。"""
    case = _room("volume")
    for name in ("cudaFree", "放掉cuDSS 描述", "放掉cuDSS 資料", "放掉cuDSS 設定", "放掉cuDSS", "放掉cuSPARSE 向量", "放掉cuSPARSE 矩陣", "放掉cuSPARSE", "放掉工作序列"):
        fake = FakeCuda()
        fake.install(monkeypatch)
        sweep = _loaded(case)
        sweep.solve(case.coefficients[0], FREQUENCIES[0])
        fake.fail_on = name
        with pytest.raises(Exception, match="失敗|放不掉"):
            sweep.close()
        assert fake.leaks == [] and fake.misuses == [] and fake.refused, name
        seen = len(fake.calls)
        sweep.close()
        assert len(fake.calls) == seen


class _HostMemory:
    """``gpu_resident_sweep`` 每在主機配一塊就數一次；數到第 ``fail_at`` 次當作配不到。``inside`` 有給就只數那一支函式裡的。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, fail_at: int | None = None, inside: CodeType | None = None) -> None:
        from aosr.physics import gpu_resident_sweep

        self.count, self.thrown = 0, list[MemoryError]()
        self._fail_at, self._inside, self._file = fail_at, inside, gpu_resident_sweep.__file__
        for name in ("empty", "zeros", "array", "stack"):
            monkeypatch.setattr(np, name, self._counted(getattr(np, name)))

    def _counted(self, original: Callable[..., object]) -> Callable[..., object]:
        def allocate(*args: object, **kwargs: object) -> object:
            code = sys._getframe(1).f_code
            if code.co_filename == self._file and self._inside in (None, code):
                self.count += 1
                if self.count == self._fail_at:
                    self.thrown.append(MemoryError("主機記憶體不夠"))
                    raise self.thrown[-1]
            return original(*args, **kwargs)

        return allocate


def _reasons(error: BaseException) -> list[BaseException]:
    """這個錯、它是因為哪個錯才丟的，一路到最底下真正的那一個。"""
    found = [error]
    while (cause := found[-1].__cause__) is not None:
        found.append(cause)
    return found


@pytest.mark.parametrize("before", [0, 2], ids=["第一次建", "2 欄換 9 欄"])
def test_no_host_memory_while_building_the_columns_returns_everything(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, before: int) -> None:
    """建右側那一段時主機配不到暫存：報的是這件事，不是後來發現的「還有幾塊沒放掉」；顯存與控制物件一樣都不剩。"""
    from aosr.physics.gpu_resident_sweep import _Columns

    case = _room("volume")
    with _loaded(case, before or 9) as sweep:
        if before:
            sweep.solve(case.coefficients[0], FREQUENCIES[0])
            loads, names = _columns(case, 9)
            sweep.load(loads, names=names)
        host = _HostMemory(monkeypatch, fail_at=1, inside=_Columns.__init__.__code__)
        with pytest.raises(BackendUnavailable, match="MemoryError: 主機記憶體不夠") as caught:
            sweep.solve(case.coefficients[0], FREQUENCIES[0])
        assert len(host.thrown) == 1 and _reasons(caught.value)[-1] is host.thrown[0]
        assert (fake.live_bytes, fake.blocks, fake.handles) == (0, {}, {})


def test_the_columns_give_back_their_share_when_the_host_runs_out(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """只看右側那一段自己：配不到就原樣丟 ``MemoryError``，卡上剩的跟建之前一樣多（固定模型那一段不歸它放）。"""
    from aosr.physics.gpu_resident_sweep import _Columns, _Matrix

    slabs = _tiny()
    with _open_card() as (card, scope):
        matrix = _Matrix(card, scope, slabs.parts(), slabs.coefficients)
        held = fake.live_bytes, len(fake.blocks), len(fake.handles)
        host = _HostMemory(monkeypatch, fail_at=1, inside=_Columns.__init__.__code__)
        with pytest.raises(MemoryError, match="主機記憶體不夠"):
            _Columns(card, matrix, 2)
        assert len(host.thrown) == 1 and (fake.live_bytes, len(fake.blocks), len(fake.handles)) == held


def test_host_memory_running_out_anywhere_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    """整場在主機配記憶體的每一次各失敗一次：最底下都是那個 ``MemoryError``，顯卡那一頭一樣都不剩。"""
    with monkeypatch.context() as patched:
        FakeCuda().install(patched)
        host = _HostMemory(patched)
        _short_run()
    assert host.count > 5
    for turn in range(1, host.count + 1):
        with monkeypatch.context() as patched:
            fake = FakeCuda()
            fake.install(patched)
            failing = _HostMemory(patched, fail_at=turn)
            with pytest.raises(Exception, match="主機記憶體不夠") as caught:
                _short_run()
        assert _reasons(caught.value)[-1] is failing.thrown[0], turn
        assert (fake.live_bytes, fake.leaks, fake.misuses) == (0, [], []), turn


@pytest.mark.parametrize(("first", "then"), [
    ("compile", "放掉編譯"), ("compile", "放掉工作序列"), ("cudaMalloc", "放掉工作序列"), ("cusparse.create_csr", "cudaFree"),
    ("cudss.matrix_create_csr", "放掉cuSPARSE"), ("cudss.FACTORIZATION", "cudaFree"),
])
def test_a_failing_cleanup_does_not_hide_why_it_failed(monkeypatch: pytest.MonkeyPatch, first: str, then: str) -> None:
    """建到一半或算到一半失敗，收拾時又有一樣放不掉：最底下仍是第一個錯，放不掉的附註在後面；其餘照樣還掉。"""
    with monkeypatch.context() as patched:
        clean = FakeCuda()
        clean.install(patched)
        _short_run()
    fake = FakeCuda()
    fake.install(monkeypatch)
    fake.fail_at, fake.fail_on = clean.calls.index(first) + 1, then
    with pytest.raises(BackendUnavailable if first != "cudss.FACTORIZATION" else DirectSolveError) as caught:
        _short_run()
    reasons = _reasons(caught.value)
    assert not any("放" in str(reason) for reason in reasons), reasons
    assert any("放" in note for reason in reasons for note in getattr(reason, "__notes__", ()))
    assert fake.refused != [] and fake.leaks == [] and fake.misuses == [] and fake.live_bytes == 0


def _turn(calls: list[str], where: str) -> int:
    """乾淨那一場裡，要出事的那一步是第幾次呼叫（由 1 起）。"""
    if where == "編譯":
        return calls.index("compile") + 1
    if where == "換欄之前等卡做完":
        return calls.index("放掉cuDSS 描述")  # 第一樣要放的東西，前一次呼叫就是等卡
    return len(calls) - calls[::-1].index("set_current")


@pytest.mark.parametrize("interrupted", [False, True], ids=["一般的錯", "按中斷"])
@pytest.mark.parametrize(("where", "step", "then"), [
    ("編譯", "compile", "放掉編譯"), ("換欄之前等卡做完", "同步", "放掉cuDSS 描述"), ("收掉之前切回這張卡", "set_current", "cudaFree"),
])
def test_what_went_wrong_first_survives_a_failing_cleanup(monkeypatch: pytest.MonkeyPatch, where: str, step: str, then: str,
                                                          interrupted: bool) -> None:
    """這三步出錯或被按中斷，接著放東西又失敗：往外丟的仍是第一個（中斷就是中斷，不包成別的），放不掉的只附註，其餘照樣還掉。"""
    with monkeypatch.context() as patched:
        clean = FakeCuda()
        clean.install(patched)
        _short_run()
    turn = _turn(clean.calls, where)
    assert clean.calls[turn - 1] == step
    fake, first = FakeCuda(), KeyboardInterrupt() if interrupted else LibraryFailure("先出事的")
    fake.install(monkeypatch)
    original = fake.broken

    def broken(name: str) -> bool:
        failing = original(name)
        if len(fake.calls) == turn:
            fake.fail_on = then
            raise first
        return failing

    monkeypatch.setattr(fake, "broken", broken)
    with pytest.raises(BaseException) as caught:
        _short_run()
    assert _reasons(caught.value)[-1] is first and (caught.value is first or not interrupted)
    assert any("放不掉" in note for note in getattr(first, "__notes__", ()))
    assert fake.refused != [] and (fake.live_bytes, fake.leaks, fake.misuses) == (0, [], [])


class _Registry(list[object]):
    """登記簿：每登記一格就叫一次 ``turn``；``late`` 是已經寫進去了才叫。"""

    def __init__(self, turn: Callable[[], None], *, late: bool = False) -> None:
        super().__init__()
        self._turn, self._late = turn, late

    def append(self, thing: object) -> None:
        if self._late:
            super().append(thing)
        self._turn()
        if not self._late:
            super().append(thing)


class _Live(dict[int, object]):
    """``Card._live``：已經寫進去了才叫 ``turn``，所以那一筆也要撤掉。"""

    def __init__(self, turn: Callable[[], None]) -> None:
        super().__init__()
        self._turn = turn

    def __setitem__(self, address: int, array: object) -> None:
        super().__setitem__(address, array)
        self._turn()


class _Records:
    """拿到卡上的東西前後，主機這一頭要記的每一筆，一次只看一種 ``step``；數到第 ``fail_at`` 筆就丟 ``error``，``then`` 有給的話從那時起也放不掉。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, fake: FakeCuda, step: str, *, fail_at: int | None = None,
                 error: BaseException | None = None, then: str | None = None) -> None:
        from aosr.physics import gpu_resident_sweep
        from aosr.physics.gpu_resident_sweep import Card, DeviceArray, Scope

        self.count, self._fake, self._fail_at, self._error, self._then = 0, fake, fail_at, error, then
        opened, begun = Card.__init__, Scope.__init__

        def built(*args: object) -> DeviceArray:
            self._turn()
            return DeviceArray(*args)  # type: ignore[arg-type]  # expires=2027-12-31 reason=原樣轉交

        def card(this: Card) -> None:
            opened(this)
            setattr(this, "_live", _Live(self._turn))

        def scope(this: Scope) -> None:
            begun(this)
            setattr(this, "_held", _Registry(self._turn))

        where, name, changed = {"建 DeviceArray": (gpu_resident_sweep, "DeviceArray", built), "寫進 _live": (Card, "__init__", card),
                                "登記到 Scope": (Scope, "__init__", scope)}[step]
        monkeypatch.setattr(where, name, changed)

    def _turn(self) -> None:
        self.count += 1
        if self.count == self._fail_at and self._error is not None:
            self._fake.fail_on = self._then
            raise self._error


def _widths_run(*widths: int) -> None:
    """每一種欄數各解一頻，然後關掉。"""
    case = _room("volume")
    with _sweep(case) as sweep:
        for count in widths:
            loads, names = _columns(case, count)
            sweep.load(loads, names=names)
            sweep.solve(case.coefficients[0], FREQUENCIES[0])


def _recorded(monkeypatch: pytest.MonkeyPatch, step: str, *widths: int) -> int:
    """沒出事的那一場要記幾筆。"""
    with monkeypatch.context() as patched:
        clean = FakeCuda()
        clean.install(patched)
        records = _Records(patched, clean, step)
        _widths_run(*widths)
    assert clean.leaks == []
    return records.count


@pytest.mark.parametrize(("interrupted", "then"), [(False, None), (True, None), (False, "cudaFree")], ids=["配不到", "按中斷", "配不到又放不掉"])
@pytest.mark.parametrize("step", ["建 DeviceArray", "寫進 _live", "登記到 Scope"])
@pytest.mark.parametrize("before", [(), (2,)], ids=["第一次建", "2 欄換 9 欄"])
def test_a_resource_that_cannot_be_written_down_is_returned(monkeypatch: pytest.MonkeyPatch, before: tuple[int, ...], step: str,
                                                            interrupted: bool, then: str | None) -> None:
    """顯存或控制物件到手、還沒記好怎麼還的那一刻，每一筆各失敗一次：往外丟的就是那個錯，卡上一樣都不剩，配幾塊就剛好放幾次。"""
    widths = (*before, 9 if before else 2)
    skipped, count = _recorded(monkeypatch, step, *before) if before else 0, _recorded(monkeypatch, step, *widths)
    assert count - skipped >= 9  # 右側那一段自己就有九塊
    for turn in range(skipped + 1, count + 1):
        error = KeyboardInterrupt() if interrupted else MemoryError("主機記憶體不夠")
        with monkeypatch.context() as patched:
            fake = FakeCuda()
            fake.install(patched)
            _Records(patched, fake, step, fail_at=turn, error=error, then=then)
            with pytest.raises(BaseException) as caught:
                _widths_run(*widths)
        reasons = _reasons(caught.value)
        assert reasons[-1] is error and (caught.value is error or not interrupted), turn
        assert (fake.live_bytes, fake.blocks, fake.handles, fake.misuses) == (0, {}, {}, []), turn
        assert fake.calls.count("cudaFree") == fake.calls.count("cudaMalloc"), turn
        assert then or not any(getattr(reason, "__notes__", ()) for reason in reasons), turn  # 都還了，就不准又說有東西沒放掉


@pytest.mark.parametrize("late", [False, True], ids=["還沒寫進去", "已經寫進去"])
def test_a_thing_that_cannot_be_registered_is_released_exactly_once(late: bool) -> None:
    """登記不成：手上那一樣當場放掉、之後收的時候不再放一次；還沒去拿的就不去拿。已經收掉的那一段也一樣。"""
    from aosr.physics.gpu_resident_sweep import DeviceError, Scope

    def full() -> None:
        raise MemoryError("主機記憶體不夠")

    def acquire() -> int:
        acquired.append(2)
        return 2

    released, acquired, scope = list[int](), list[int](), Scope()
    setattr(scope, "_held", _Registry(full, late=late))
    with pytest.raises(MemoryError, match="主機記憶體不夠"):
        scope.own(1, released.append)
    assert released == [1]
    with pytest.raises(MemoryError, match="主機記憶體不夠"):
        scope.take(released.append, acquire)
    scope.close()
    with pytest.raises(DeviceError, match="已經收掉"):
        scope.own(3, released.append)
    with pytest.raises(DeviceError, match="已經收掉"):
        scope.take(released.append, acquire)
    scope.close()
    assert (released, acquired) == ([1, 3], [])


def test_an_interruption_while_releasing_still_releases_the_rest() -> None:
    """放到一半被按中斷：剩下的照放，最後丟的是中斷，不被前面那個一般的錯蓋掉；再關一次不重放。"""
    from aosr.physics.gpu_resident_sweep import Scope

    released, scope = list[int](), Scope()
    trouble: dict[int, BaseException] = {4: RuntimeError("放不掉"), 3: KeyboardInterrupt(), 2: RuntimeError("又一個")}

    def release(thing: int) -> None:
        released.append(thing)
        if thing in trouble:
            raise trouble[thing]

    for thing in range(1, 6):
        scope.own(thing, release)
    with pytest.raises(KeyboardInterrupt):
        scope.close()
    assert released == [5, 4, 3, 2, 1]
    scope.close()
    assert len(released) == 5


def test_switching_between_two_and_nine_columns_rebuilds_and_never_holds_both(fake: FakeCuda) -> None:
    """2 → 9 → 2 → 9 欄：每一次都重建、答案都對，佔的顯存回到原來那麼多，任何時候都不會兩份分解同時在卡上。"""
    case, held, peaks = _room("cloth"), dict[int, int](), list[int]()
    row, frequency = case.coefficients[1], FREQUENCIES[1]
    with _sweep(case) as sweep:
        for count in (2, 9, 2, 9):
            loads, names = _columns(case, count)
            sweep.load(loads, names=names)
            fake.peak_bytes = 0
            solved = sweep.solve(row, frequency)
            assert solved.solutions.shape == (case.fixed.size, count)
            assert max(_recomputed(case, row, frequency, solved, count)) <= TARGET
            assert held.setdefault(count, fake.live_bytes) == fake.live_bytes
            peaks.append(fake.peak_bytes)
            assert sum(kind == "cuDSS" for kind, _ in fake.handles.values()) == 1
    assert fake.cusparse.prepared == 4 and held[2] < held[9] == max(peaks)


def test_new_loads_of_the_same_width_are_used_without_rebuilding(fake: FakeCuda) -> None:
    """欄數沒變只換右側：不重新排程，但解的一定是新的那幾個，殘差照新的長度除。"""
    case = _room("volume")
    loads, names = _columns(case, 9)
    row, frequency = case.coefficients[0], FREQUENCIES[0]
    system = ReusedSystem(_slab_system(case)).at(row, frequency)
    with _sweep(case) as sweep:
        for scale in (1.0, 1e3):
            changed = [load * scale * (1.0 + column) for column, load in enumerate(loads)]
            sweep.load(changed, names=names)
            solved = sweep.solve(row, frequency)
            assert max(relative_residual(system, solved.solutions[:, column], load) for column, load in enumerate(changed)) <= TARGET
    assert fake.cusparse.prepared == 1


def test_the_thread_is_switched_back_to_the_card_every_time(fake: FakeCuda) -> None:
    """同一個行程裡別的程式庫可能把這條執行緒換到別張卡：每一頻開始與關閉之前都先切回來。"""
    case = _room("volume")
    sweep = _loaded(case)
    for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
        fake.current = False
        assert max(sweep.solve(row, frequency).residuals) <= TARGET
    fake.current = False
    sweep.close()
    assert fake.leaks == []


def test_an_interruption_returns_everything(fake: FakeCuda) -> None:
    """使用者按中斷（不是一般的錯）也要還乾淨、不再收題。"""
    def interrupt(found: Single, turn: int) -> Single:
        raise KeyboardInterrupt

    fake.spoil = interrupt
    case = _room("volume")
    sweep = _loaded(case)
    with pytest.raises(KeyboardInterrupt):
        sweep.solve(case.coefficients[0], FREQUENCIES[0])
    assert fake.leaks == []
    with pytest.raises(DirectSolveError, match="已關閉"):
        sweep.solve(case.coefficients[0], FREQUENCIES[0])


# ---- 用不了就照實講，不換處理器 ----

@pytest.mark.parametrize("missing", ["cuda", "cuda.bindings", "nvmath.bindings"])
def test_a_missing_package_is_a_named_error(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.setitem(cast("dict[str, object]", sys.modules), missing, None)
    with pytest.raises(BackendUnavailable, match="顯卡不能用"):
        _solve(_hand_case(), backend=_formal())


def test_running_out_of_card_memory_names_the_block_and_returns_the_rest(fake: FakeCuda) -> None:
    case = _room("volume")
    with _loaded(case, 2) as sweep:
        sweep.solve(case.coefficients[0], FREQUENCIES[0])
        fake.full_after = fake.live_bytes
        loads, names = _columns(case, 9)
        sweep.load(loads, names=names)
        with pytest.raises(BackendUnavailable, match="顯存不夠"):
            sweep.solve(case.coefficients[0], FREQUENCIES[0])
        assert fake.leaks == []


def test_a_process_registered_for_stage_four_is_refused_before_the_card(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fem_sweep._GpuFactory, "max_relative_residual", LIMIT)
    with pytest.raises(BackendUnavailable, match="已經替 04 登記過"):
        _solve(_hand_case(), backend=_formal())
    assert fake.calls == []


def _bad_loads() -> dict[str, tuple[list[Complex], tuple[str, ...]]]:
    one = np.array([1.0, 2.0j, 0.5])
    return {"沒有右側": ([], ()), "名字少一個": ([one, one], ("a",)), "短一格": ([one, one[:1]], ("a", "b")), "全是零": ([one, one * 0.0], ("a", "b")),
            "非數字": ([one * np.nan], ("a",)), "平方會掉成零": ([one * 1e-170], ("a",)),
            "殘差的平方會掉成零": ([one * 1e-150], ("a",))}


@pytest.mark.parametrize("name", list(_bad_loads()))
def test_bad_loads_are_refused_before_the_card(fake: FakeCuda, name: str) -> None:
    """算不出相對殘差的右側先拒：平方和在卡上直接相加，太小的會掉成零、看起來像解對了。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    slabs = SlabSystem(indptr=np.arange(4, dtype=np.int32), indices=np.arange(3, dtype=np.int32), stiffness=np.full(3, 2.0), mass=np.zeros(3),
                       basis_offsets=np.zeros(1, dtype=np.int64), basis_slots=np.zeros(0, dtype=np.int32), basis_values=np.zeros(0),
                       kinds=(), sound_speed_m_s=343.0, density_kg_m3=1.2)
    loads, names = _bad_loads()[name]
    with ResidentSweep(slabs, _formal()) as sweep:
        with pytest.raises(DirectContractError, match="右側"):
            sweep.load(loads, names=names)
        with pytest.raises(DirectContractError, match="還沒交右側"):
            sweep.solve(np.zeros(0, dtype=np.complex128), 40.0)
    assert fake.calls == []


def test_bad_coefficients_are_refused_and_the_card_stays_usable(fake: FakeCuda) -> None:
    case = _hand_case()
    with _loaded(case, 2) as sweep:
        with pytest.raises(DirectContractError, match="係數"):
            sweep.solve(case.coefficients[0][:-1], 40.0)
        assert max(sweep.solve(case.coefficients[0], 40.0).residuals) <= TARGET


def test_only_a_complete_cudss_setting_is_accepted() -> None:
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    with pytest.raises(DirectContractError, match="gpu_cudss"):
        ResidentSweep(_slab_system(_hand_case()), BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=LIMIT, cpu_threads=1))


def test_a_model_without_any_coefficient_is_solved_too(fake: FakeCuda) -> None:
    """整間都是硬牆：疊表是空的，仍然不准把空位址交給核心。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    case = _room("volume")
    fixed = case.fixed
    slabs = SlabSystem(indptr=fixed.indptr, indices=fixed.indices, stiffness=fixed.stiffness, mass=fixed.mass, basis_offsets=np.zeros(1, dtype=np.int64),
                       basis_slots=np.zeros(0, dtype=np.int32), basis_values=np.zeros(0), kinds=(), sound_speed_m_s=343.0, density_kg_m3=1.2)
    none, (loads, names) = np.zeros(0, dtype=np.complex128), _columns(case, 2)
    with ResidentSweep(slabs, _formal()) as sweep:
        sweep.load(loads, names=names)
        solved = sweep.solve(none, 47.0)
        system = ReusedSystem(slabs).at(none, 47.0)
        assert max(relative_residual(system, solved.solutions[:, column], load) for column, load in enumerate(loads)) <= TARGET


def test_the_solution_handed_out_is_read_only_and_reused(fake: FakeCuda) -> None:
    """交出去的是整場重用的那一塊、不可寫：解下一頻就被蓋掉，不會每頻多配一塊大的。"""
    case = _room("volume")
    with _loaded(case) as sweep:
        first = sweep.solve(case.coefficients[0], FREQUENCIES[0]).solutions
        kept = first.copy()
        second = sweep.solve(case.coefficients[1], FREQUENCIES[1]).solutions
        assert not first.flags.writeable and np.shares_memory(first, second) and not same_bits(first, kept)


def test_the_solution_can_be_picked_up_on_the_card(fake: FakeCuda) -> None:
    """日後要在卡上接著算伴隨的人從這裡接：解還在顯存、跟交回主機的那一份逐位相同，關掉之後就不能再用。"""
    from aosr.physics.gpu_resident_sweep import DeviceError, Use

    case = _room("volume")
    slabs, sweep = _slab_system(case), _loaded(case)
    kept = sweep._solved(*slabs.numbers(case.coefficients[0], FREQUENCIES[0]), FREQUENCIES[0])
    card, shape = sweep._card, (case.fixed.size, 9)
    assert card is not None and card.places(Use(kept.solutions, np.complex128, shape)) == [kept.solutions.address]
    assert same_bits(_read(card, kept.solutions), sweep._fetched(kept)) and max(kept.residuals) <= TARGET
    sweep.close()
    with pytest.raises(DeviceError):
        card.places(Use(kept.solutions, np.complex128, shape))


def test_value_gradient_value_through_the_public_entry(fake: FakeCuda) -> None:
    """公開入口連續三題（求值、連伴隨、求值）：同一套資源只拿一次卡，兩次求值逐位相同，關掉就還乾淨。"""
    case, results = _room("piston"), list[SweepResult]()
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        for need in (False, True, False):
            results.append(solver.solve(_request(case, model, need=need, backend=_formal())))
        assert fake.calls.count("Device") == 1 and fake.cusparse.prepared == 3
    assert same_bits(results[0].pressure, results[2].pressure)
    assert float(np.max(compare_sweeps(results[1], _room_answer("piston")).pressure)) <= PRESSURE_RULER
