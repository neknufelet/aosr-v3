"""#2226 真卡短測：伴隨縮約 ``uᵀ S_k w`` 在顯存裡就地做的那一條，拿真的 NVRTC、cuDSS 與 cuSPARSE 核一次。

本機合併前由驗收者跑（要真顯卡；雲端不收 slow_*.py），整支不到一分鐘。沒有卡的機器只驗得到算法、接線與記憶體
（``test_gpu_adjoint_contraction.py``），這裡驗它驗不到的：真正交給 NVRTC 的旗標、真卡編出來的核心有沒有把誤差約掉、放掉之後顯存真的
回到原來那麼多。真值照樣用分數精確算。
"""
from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable
from fractions import Fraction
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.physics import direct_api
from aosr.physics import gpu_resident_sweep as resident
from aosr.physics.direct_api import DirectSolver, SweepResult, compare_along_sizes, compare_sweeps, slab_system
from aosr.physics.fem_adjoint import BasisBlock, coefficient_sensitivity, gradient_differences
from aosr.physics.gpu_resident_sweep import Contraction, ResidentSweep, Wanted
from tests.engine import _direct_case
from tests.engine._fake_cuda import FakeCuda, FakeOptions
from tests.engine.slow_gpu_resident_card import FORMAL, _free_bytes, _loads, _solved
from tests.engine.slow_gpu_resident_card import double_precision as double_precision
from tests.engine.slow_gpu_resident_card import whole_card as whole_card
from tests.engine.test_direct_fixed_model import SIGMA, _named, _small
from tests.engine.test_fem_adjoint import CPU, GRADIENT_RULER, PRESSURE_RULER, Complex, _request, _room
from tests.engine.test_fem_adjoint import clean_process as clean_process
from tests.engine.test_gpu_adjoint_contraction import (
    SHAPES, STRICT, _block, _built, _cancelling, _closest, _exact, _hard_dot, _placed, _products, _some_blocks, _spread,
)
from tests.engine.test_gpu_resident_sweep import _open_card, _read, same_bits

Record = Callable[[str, object], None]  # 數字留在 JUnit 收據
GIVEN = {"std": "c++17", "arch": "sm_86", "fma": False, "ftz": False, "prec_div": True, "prec_sqrt": True}


def test_the_flags_handed_to_the_real_compiler_are_the_strict_ones(monkeypatch: pytest.MonkeyPatch, record_property: Record) -> None:
    """真的 cuda-core 換出來的旗標剛好是那六個，跟考卷的假卡逐字相同；改掉任何一個都過不了那道關。"""
    core, seen = importlib.import_module("cuda.core"), list[list[bytes]]()
    original = resident._require_strict

    def watched(flags: list[bytes], arch: str) -> None:
        seen.append(list(flags))
        original(flags, arch)

    monkeypatch.setattr(resident, "_require_strict", watched)
    with _open_card() as (card, _):
        card.ready_exact()
    arch = f"-arch=sm_{core.Device(0).arch}".encode()
    record_property("真正交給 NVRTC 的旗標", b" ".join(seen[0]).decode())
    assert len(seen) == 1 and sorted(seen[0]) == sorted((*(flag for flag in STRICT if not flag.startswith(b"-arch")), arch))
    for change in ({}, {"fma": True}, {"use_fast_math": True}, {"ftz": True}, {"prec_div": False}, {"prec_sqrt": False}):
        given = GIVEN | change
        real = core.ProgramOptions(**given).as_bytes("nvrtc")
        assert sorted(real) == sorted(FakeOptions(given).as_bytes("nvrtc")), change
        if change:
            with pytest.raises(resident.DeviceError, match="旗標不合"):
                original(real, "sm_86")


@pytest.mark.parametrize("name", list(_cancelling()))
def test_nothing_is_lost_where_the_large_terms_cancel(name: str) -> None:
    block, u, w = _spread(_cancelling()[name])
    truth = _exact(block, u[:, 0], w[:, 0])
    with _open_card() as (card, scope):
        assert np.all(_products(card, scope, [block], u, w) == complex(float(truth[0]), float(truth[1])))


@pytest.mark.parametrize("first", [True, False], ids=["相消在第一段", "相消在第二段"])
def test_an_ill_conditioned_sum_is_still_the_closest_double(first: bool) -> None:
    x, y = _hard_dot(200, 1e12, np.random.default_rng(39))
    dense = np.zeros((200, 200))
    if first:
        dense[0] = x
    else:
        np.fill_diagonal(dense, 1.0)
    block, u, w = _spread((_block(dense), y, _placed(200, _0=1.0)) if first else (_block(dense), x, y))
    with _open_card() as (card, scope):
        found = _products(card, scope, [block], u, w)
    assert all(_closest(complex(value), _exact(block, u[:, 0], w[:, 0])) for value in found.ravel())


def _parts(blocks: list[BasisBlock], whole: Complex, sources: int, seats: int) -> tuple[NDArray[np.generic], Complex]:
    """小段的部分和（高低位都在）與最後的乘積。"""
    solutions = np.concatenate([whole[:, :sources], whole[:, 9 - seats:]], axis=1)
    with _open_card() as (card, scope):
        made = _built(card, blocks, size=len(whole), sources=sources, seats=seats)
        found = made(card.upload(scope, "解", solutions))[1].copy()
        halves = _read(card, made._parts)
        made.close()
    return halves, found


@pytest.mark.parametrize(("sources", "seats"), SHAPES)
def test_the_card_and_the_processor_give_the_same_bits(monkeypatch: pytest.MonkeyPatch, sources: int, seats: int) -> None:
    """同一份原始碼，真卡與處理器的嚴格編譯連低位都逐位相同：雲端跑的那一份考卷考的就是卡上這一支。每一格也都是最近的雙精度。"""
    blocks, whole = _some_blocks(60, 2226)
    halves, found = _parts(blocks, whole, sources, seats)
    with monkeypatch.context() as patched:
        FakeCuda().install(patched)
        theirs = _parts(blocks, whole, sources, seats)
    assert same_bits(halves, theirs[0]) and same_bits(found, theirs[1])
    for k in range(0, 60, 13):
        assert all(_closest(complex(found[s, r, k]), _exact(blocks[k], whole[:, s], whole[:, 9 - seats + r])) for s, r in np.ndindex(sources, seats))


@pytest.mark.parametrize("change", [{"fma": True}, {"use_fast_math": True}], ids=["准併乘加", "快速數學"])
def test_the_card_really_breaks_without_the_strict_flags(monkeypatch: pytest.MonkeyPatch, change: dict[str, bool], record_property: Record) -> None:
    """負向對照：把旗標那道關拆掉硬編，真卡上同一份原始碼的低位就變了。那道關不是多的。"""
    core, blocks = importlib.import_module("cuda.core"), _some_blocks(20, 8)
    strict, original = _parts(*blocks, 2, 7), core.ProgramOptions
    monkeypatch.setattr(resident, "_require_strict", lambda flags, arch: None)
    monkeypatch.setattr(core, "ProgramOptions", lambda **options: original(**(options | change)))
    loose = _parts(*blocks, 2, 7)
    off = [name for name, case in _cancelling().items() if not _right(case)]
    record_property("低位不同", not same_bits(loose[0], strict[0]))
    record_property("算錯的相消題", off)
    assert not same_bits(loose[0], strict[0])


def _right(case: tuple[BasisBlock, object, object]) -> bool:
    block, u, w = _spread(case, 1, 1)
    with _open_card() as (card, scope):
        return _closest(complex(_products(card, scope, [block], u, w).item()), _exact(block, u[:, 0], w[:, 0]), Fraction(0))


def test_a_real_mesh_passes_the_rulers_with_the_adjoint_on_the_card(monkeypatch: pytest.MonkeyPatch, record_property: Record) -> None:
    """真的切網格的公開小房：從公開入口走到底過兩把尺；同一份解上，卡上縮約跟處理器延長精度差不到 1e-12，5 次重建逐位相同。"""
    small, axis = _small(cloth=True), (31.5, 63.0, 90.0)
    chain = small.materials(_named(_direct_case.materials()), {"x0.a": (SIGMA,)}, axis)
    given = chain.evaluate(chain.baseline)
    called = list[int]()
    with monkeypatch.context() as patched:
        patched.setattr(direct_api, "coefficient_sensitivity", lambda *args: called.append(1))
        found = _solved(small, given.coefficients, axis, FORMAL)
    reference = _solved(small, given.coefficients, axis, CPU)
    assert called == [] and float(np.max(compare_sweeps(found, reference).pressure)) <= PRESSURE_RULER
    assert float(np.max(compare_along_sizes(found, reference, given.dc_dtheta()))) <= GRADIENT_RULER
    slabs, sources = slab_system(small.fixed), len(small.fixed.source_keys)
    loads, names = _loads(small.fixed, sources + len(small.fixed.receiver_keys))
    blocks, sampled = slabs.blocks(), np.flatnonzero(small.fixed.samples.any(axis=0))
    ones = np.ones(len(blocks), dtype=np.complex128)
    with ResidentSweep(slabs, FORMAL) as sweep:
        sweep.load(loads, names=names)
        for row, frequency in zip(given.coefficients, axis, strict=True):
            solved = sweep._solved(*slabs.numbers(row, frequency), frequency)
            card, host = sweep._card, sweep._fetched(solved).copy()
            assert card is not None
            runs = list[bytes]()
            for _ in range(5):
                made = Contraction(card, Wanted(blocks, sources, sampled), size=slabs.size, columns=len(loads))
                made.build()
                picked, products = made(solved.solutions)
                assert same_bits(picked, host[sampled, :sources])
                runs.append(products.tobytes())
                gap = gradient_differences(products[None], -coefficient_sensitivity(host[:, :sources], host[:, sources:], blocks, ones)[None])
                made.close()
            record_property(f"{frequency} Hz 對延長精度的最大差", float(np.max(gap)))
            assert float(np.max(gap)) <= 1e-12 and len(set(runs)) == 1


def test_the_card_gets_its_memory_back() -> None:
    """求值、全部係數、一部分係數、換一部分、再求值，各跑幾輪：第一輪之後，整張卡剩下的顯存一個位元組都不再少。"""
    case = _room("cloth")
    count, answers = len(case.keys), list[SweepResult]()

    def once() -> None:
        with DirectSolver() as solver:
            model = solver.open_model(case.fixed)
            solver.solve(_request(case, model, need=False, backend=FORMAL))
            for chosen in (None, np.arange(count) % 2 == 0, np.arange(count) % 3 == 0):
                asked = dataclasses.replace(_request(case, model, need=True, backend=FORMAL), active_coefficients=chosen)
                answers.append(solver.solve(asked))
            solver.solve(_request(case, model, need=False, backend=FORMAL))

    once()
    left = [_free_bytes()]
    for _ in range(4):
        once()
        left.append(_free_bytes())
    assert min(left) >= left[0], left
    whole, some = answers[0], answers[1]
    assert some.active_derivatives is not None
    mine = some.active_derivatives.values
    assert float(np.max(gradient_differences(mine, cast(Complex, whole.dp_dc)[..., ::2]))) <= GRADIENT_RULER
