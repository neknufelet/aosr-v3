"""#2226：伴隨縮約 ``uᵀ S_k w`` 在顯存裡就地做，用兩個雙精度數接起來加。沒有顯卡，用 ``_fake_cuda`` 跑真的產品與真的核心原始碼。

真值一律用分數精確算，沒有任何捨入；處理器那一支延長精度只當比較對象，不當答案。真卡的旗標、秒數、顯存與重跑由
``slow_gpu_adjoint_card.py`` 驗。
新名字一律在函式裡才匯入：還沒有它們的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import contextlib
import dataclasses
import dis
import gc
import inspect
import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from itertools import pairwise
from types import CodeType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics import direct_api
from aosr.physics.direct_api import (
    BackendUnavailable, DirectContractError, DirectSolveError, DirectSolver, SweepResult, compare_sweeps,
)
from aosr.physics.fem_adjoint import BasisBlock, coefficient_sensitivity, gradient_differences, pressure_differences
from aosr.physics.fem_slabs import named_failure
from tests.engine._fake_cuda import CopyKind, FakeCuda, LibraryFailure
from tests.engine.test_fem_adjoint import (
    FREQUENCIES, GRADIENT_RULER, PRESSURE_RULER, ROOMS, TARGET, Case, Complex, Real, _factory, _gpu, _hand_case, _made_case, _request, _room,
    _slab_system, _solve,
)
from tests.engine.test_fem_adjoint import clean_process as clean_process
from tests.engine.test_gpu_resident_sweep import _columns, _formal, _HostMemory, _loaded, _open_card, _read, _reasons, _Records, _sweep, same_bits
from tests.engine.test_gpu_resident_sweep import fake as fake

if TYPE_CHECKING:
    from aosr.physics.gpu_resident_sweep import Card, Contraction, DeviceArray, Scope, Wanted

SHAPES = ((1, 1), (1, 8), (2, 7), (3, 6), (5, 4))  # 聲源 × 座位
TINY = 2.0**-80
EXACT = ("pick_rows", "multiply_rows", "multiply_pieces", "merge_pieces")


def _block(dense: Sequence[Sequence[float]] | Real) -> BasisBlock:
    matrix = csr_matrix(np.asarray(dense, dtype=np.float64))
    return BasisBlock(np.arange(matrix.shape[0], dtype=np.int64), matrix)


def _exact(block: BasisBlock, u: Complex, w: Complex) -> tuple[Fraction, Fraction]:
    """``uᵀ S w`` 的精確值（分數，不取共軛）；``u``、``w`` 是整張網格的一欄。"""
    real, imag, matrix = Fraction(0), Fraction(0), block.matrix
    near, far = u[block.nodes], w[block.nodes]
    for row in range(matrix.shape[0]):
        a = b = Fraction(0)
        for at in range(matrix.indptr[row], matrix.indptr[row + 1]):
            s, x = Fraction(float(matrix.data[at])), near[matrix.indices[at]]
            a, b = a + s * Fraction(float(x.real)), b + s * Fraction(float(x.imag))
        c, d = Fraction(float(far[row].real)), Fraction(float(far[row].imag))
        real, imag = real + a * c - b * d, imag + a * d + b * c
    return real, imag


def _off(value: complex, truth: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return abs(Fraction(float(value.real)) - truth[0]), abs(Fraction(float(value.imag)) - truth[1])


def _closest(value: complex, truth: tuple[Fraction, Fraction]) -> bool:
    """實虛逐位就是最近的那個雙精度：分數轉小數只在最後捨入一次。"""
    return same_bits(np.array(value), np.array(complex(float(truth[0]), float(truth[1]))))


def _within(value: complex, truth: tuple[Fraction, Fraction], slack: Fraction) -> bool:
    """實虛各離精確值不到半個末位再多 ``slack``：條件太差、連兩個雙精度都不保證最近的那幾題，照定理給的界核。"""
    return all(gap <= Fraction(2.0**-53) * abs(theirs) + slack for gap, theirs in zip(_off(value, truth), truth, strict=True))


def _wanted(blocks: Sequence[BasisBlock], sources: int, sampled: Sequence[int] = (0,)) -> Wanted:
    from aosr.physics.gpu_resident_sweep import Wanted

    return Wanted(tuple(blocks), sources, np.array(sampled, dtype=np.int64))


def _built(card: Card, blocks: Sequence[BasisBlock], *, size: int, sources: int, seats: int, sampled: Sequence[int] = (0,)) -> Contraction:
    from aosr.physics.gpu_resident_sweep import Contraction

    made = Contraction(card, _wanted(blocks, sources, sampled), size=size, columns=sources + seats)
    made.build()
    return made


def _products(card: Card, scope: Scope, blocks: Sequence[BasisBlock], u: Complex, w: Complex) -> Complex:
    """主機上的兩組欄搬上卡、縮約一次、還掉：``[聲源, 座位, 係數]``。"""
    solutions = card.upload(scope, "解", np.concatenate([u, w], axis=1))
    made = _built(card, blocks, size=len(u), sources=u.shape[1], seats=w.shape[1])
    try:
        return made(solutions)[1].copy()
    finally:
        made.close()


def _spread(case: tuple[BasisBlock, object, object], sources: int = 2, seats: int = 7) -> tuple[BasisBlock, Complex, Complex]:
    """一題的兩條向量抄到每一個聲源、每一個座位：每一格都要對。"""
    block, u, w = case
    return (block, np.repeat(np.asarray(u, dtype=np.complex128)[:, None], sources, axis=1),
            np.repeat(np.asarray(w, dtype=np.complex128)[:, None], seats, axis=1))


# ---- 誤差一點都不丟：小到可以手算的 ----

def _placed(size: int, **entries: float) -> Real:
    """長 ``size`` 的零向量，``_3=1.0`` 就是第 3 格放 1。"""
    found = np.zeros(size)
    for name, value in entries.items():
        found[int(name[1:])] = value
    return found


def _cancelling() -> dict[str, tuple[BasisBlock, object, object]]:
    """每一題都把大數抵掉，剩下的那一點只活在低位裡；哪一步漏了保護，答案就變成零或差很多。"""
    return {
        "第一段的加法": (_block([[1.0, 1e-16, -1.0], [0, 0, 0], [0, 0, 0]]), [1, 1, 1], [1, 0, 0]),
        "第一段的乘法": (_block([[1 + 2.0**-30, 1.0], [0, 0]]), [1 - 2.0**-30, -1.0], [1, 0]),
        "第一段的低位帶進第二段": (_block([[1.0, TINY], [-1.0, 0.0]]), [1, 1], [1, 1]),
        "第二段的加法": (_block(np.eye(3)), [1.0, 1e-16, -1.0], [1, 1, 1]),
        "第二段的乘法": (_block(np.eye(2)), [1 + 2.0**-30, 1.0], [1 - 2.0**-30, -1.0]),
        "實部收尾的相減": (_block(np.eye(2)), [1 + 1j, TINY], [1 + 1j, 1]),
        "虛部收尾的相加": (_block(np.eye(2)), [1 + 1j, TINY], [1 - 1j, 1j]),
        "誤差跨小段": (_block(np.eye(96)), _placed(96, _0=1.0, _40=TINY, _80=-1.0), np.ones(96)),
        "小段的低位進合併": (_block(np.eye(96)), _placed(96, _0=1.0, _1=TINY, _80=-1.0), np.ones(96)),
    }


@pytest.mark.parametrize("name", list(_cancelling()))
def test_nothing_is_lost_where_the_large_terms_cancel(fake: FakeCuda, name: str) -> None:
    block, u, w = _spread(_cancelling()[name])
    truth = _exact(block, u[:, 0], w[:, 0])
    assert any(truth)
    with _open_card() as (card, scope):
        found = _products(card, scope, [block], u, w)
    assert np.all(found == complex(float(truth[0]), float(truth[1])))


def _hard_dot(size: int, condition: float, rng: np.random.Generator) -> tuple[Real, Real]:
    """條件數約 ``condition`` 的內積（Ogita、Rump、Oishi 的造法）：後半段一項一項把前面的和抵掉。"""
    half, x, y = size // 2, np.zeros(size), np.zeros(size)
    exponents = np.rint(rng.random(half) * np.log2(condition) / 2)
    exponents[0], exponents[-1] = np.rint(np.log2(condition) / 2) + 1, 0
    x[:half], y[:half] = (2 * rng.random(half) - 1) * 2.0**exponents, (2 * rng.random(half) - 1) * 2.0**exponents
    total = sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x[:half], y[:half], strict=True)), Fraction(0))
    for at, exponent in zip(range(half, size), np.rint(np.linspace(np.log2(condition) / 2, 0, size - half)), strict=True):
        x[at] = (2 * rng.random() - 1) * 2.0**exponent
        y[at] = float(((2 * rng.random() - 1) * 2.0**exponent - float(total)) / x[at])
        total += Fraction(float(x[at])) * Fraction(float(y[at]))
    order = rng.permutation(size)
    return x[order], y[order]


@pytest.mark.parametrize("first", [True, False], ids=["相消在第一段", "相消在第二段"])
@pytest.mark.parametrize("condition", [1e12, 1e15])
def test_an_ill_conditioned_sum_is_still_the_closest_double(fake: FakeCuda, condition: float, first: bool) -> None:
    """200 項抵到剩萬億分之一以下。條件數 1e15 那兩題照定理多給 ``n²·2⁻¹⁰⁶·Σ|每一項|``；雙精度直接加在這裡一位都不剩。"""
    x, y = _hard_dot(200, condition, np.random.default_rng(int(np.log2(condition))))
    dense = np.zeros((200, 200))
    if first:
        dense[0] = x  # 整條內積塞在一列
    else:
        np.fill_diagonal(dense, 1.0)
    block, u, w = _spread((_block(dense), y, _placed(200, _0=1.0)) if first else (_block(dense), x, y), 1, 2)
    truth = _exact(block, u[:, 0], w[:, 0])
    size = Fraction(float(np.abs(x) @ np.abs(y)))
    assert abs(Fraction(float(x @ y)) - truth[0]) > Fraction(1e-6) * abs(truth[0])
    with _open_card() as (card, scope):
        found = _products(card, scope, [block], u, w)
    slack = Fraction(200)**2 * Fraction(2.0**-106) * size
    assert all(_within(complex(value), truth, slack) if condition > 1e13 else _closest(complex(value), truth) for value in found.ravel())


ORDERED = (1.0, 2.0**-120, 2.0**-60, -(2.0**-60), -1.0)


@pytest.mark.parametrize("step", ["一列裡", "小段裡", "小段之間"])
def test_the_order_of_adding_is_written_down(fake: FakeCuda, step: str) -> None:
    """低位也只有雙精度，所以加的次序看得出來：由前往後 ``2⁻¹²⁰`` 會被 ``2⁻⁶⁰`` 蓋掉、答案是零，倒過來就留得住。

    這一題不是在考準不準，是把次序釘死：次序跟著排班走，同一份解重跑就不會逐位相同。"""
    apart = {"一列裡": 1, "小段裡": 1, "小段之間": 32}[step]
    values = np.zeros(4 * apart + 1)
    values[::apart] = ORDERED
    dense, size = np.zeros((len(values), len(values))), len(values)
    with _open_card() as (card, scope):
        for given, expected in ((values, 0.0), (values[::-1], 2.0**-120)):
            if step == "一列裡":
                dense[0] = given
                block, u, w = _spread((_block(dense), np.ones(size), _placed(size, _0=1.0)))
            else:
                block, u, w = _spread((_block(np.eye(size)), given, np.ones(size)))
            assert np.all(_products(card, scope, [block], u, w) == expected)


# ---- 任意聲源、座位與係數數目 ----

def _some_blocks(count: int, seed: int, size: int = 500) -> tuple[list[BasisBlock], Complex]:
    """大小 3～70 列的稀疏小矩陣（不對稱、有空列、列長不一、有的跨好幾小段），與 9 欄亂數解。"""
    rng, made = np.random.default_rng(seed), []
    for _ in range(count):
        rows = int(rng.integers(3, 71))
        values = np.where(rng.random((rows, rows)) < rng.uniform(0.02, 0.4), rng.standard_normal((rows, rows)), 0.0)
        made.append(BasisBlock(np.sort(rng.choice(size, rows, replace=False)).astype(np.int64), csr_matrix(values)))
    return made, rng.standard_normal((size, 9)) + 1j * rng.standard_normal((size, 9))


@pytest.mark.parametrize(("sources", "seats"), SHAPES)
def test_any_number_of_sources_and_seats(fake: FakeCuda, sources: int, seats: int) -> None:
    """每一格都是最近的雙精度、比處理器延長精度那一支只準不差；而且跟同一對欄在別種形狀裡逐位相同。"""
    blocks, whole = _some_blocks(40, 2226)
    u, w = whole[:, :sources], whole[:, 9 - seats:]
    with _open_card() as (card, scope):
        found = _products(card, scope, blocks, u, w)
        pairs = [_products(card, scope, blocks, u[:, [s]], w) for s in range(sources)]
    assert found.shape == (sources, seats, 40) and same_bits(found, np.concatenate(pairs))
    for k in range(0, 40, 13):
        wide = blocks[k].product(u, w)
        for s, r in np.ndindex(sources, seats):
            truth = _exact(blocks[k], u[:, s], w[:, r])
            assert _closest(complex(found[s, r, k]), truth), (s, r, k)
            assert all(ours <= theirs for ours, theirs in zip(_off(complex(found[s, r, k]), truth), _off(complex(wide[s, r]), truth), strict=True))


def test_the_sampled_rows_are_the_source_columns(fake: FakeCuda) -> None:
    """聲壓要的那幾列原樣拉回來：照指名的次序、只有聲源那幾欄；兩塊都不可寫、整場重用。"""
    blocks, whole = _some_blocks(5, 3)
    with _open_card() as (card, scope):
        solutions = card.upload(scope, "解", whole)
        made = _built(card, blocks, size=500, sources=2, seats=7, sampled=(499, 0, 37))
        picked, products = made(solutions)
        assert same_bits(picked, whole[[499, 0, 37], :2]) and not picked.flags.writeable and not products.flags.writeable
        kept = products.copy()
        card.write(solutions, whole * 2.0)
        assert fake.queue == []  # 回來的時候卡已經做完：解可以馬上改寫
        again = made(solutions)
        assert np.shares_memory(again[0], picked) and np.shares_memory(again[1], products) and same_bits(again[1], kept * 4.0)
        made.close()


def test_the_same_solution_gives_the_same_bits_every_time(fake: FakeCuda) -> None:
    """重建整份表、換前後夾著的係數、換係數的次序，同一個係數的答案逐位不變：加的次序只跟它自己有關。"""
    blocks, whole = _some_blocks(40, 77)
    u, w, rng = whole[:, :2], whole[:, 2:], np.random.default_rng(1)
    with _open_card() as (card, scope):
        found = _products(card, scope, blocks, u, w)
        for chosen in (np.arange(40), rng.permutation(40), np.flatnonzero(rng.random(40) < 0.3)):
            assert same_bits(_products(card, scope, [blocks[k] for k in chosen], u, w), found[..., chosen])


# ---- 排表 ----

def test_the_tables_only_move_rows_around(fake: FakeCuda) -> None:
    """每一列的欄號與數值照原次序都在、一格不多；一小段最多 32 列、不跨係數、接起來剛好是全部的列。"""
    from aosr.physics.gpu_resident_sweep import _pack

    blocks, _ = _some_blocks(40, 9)
    packed, firsts = _pack(blocks, 500), np.cumsum([0, *(len(block.nodes) for block in blocks)])
    assert packed.nodes.tolist() == np.concatenate([block.nodes for block in blocks]).tolist()
    assert sorted(packed.places.tolist()) == list(range(len(packed.nodes))) and np.all(np.diff(packed.lengths.astype(int)) <= 0)
    used = np.zeros(len(packed.values), dtype=bool)
    for slot, row in enumerate(packed.places.tolist()):
        which = int(np.searchsorted(firsts, row, side="right")) - 1
        matrix, inside = blocks[which].matrix, row - firsts[which]
        held = slice(matrix.indptr[inside], matrix.indptr[inside + 1])
        at = packed.slices[slot // 32] + slot % 32 + 32 * np.arange(int(packed.lengths[slot]))
        assert packed.firsts[slot] == firsts[which] and not np.any(used[at])
        assert packed.inside[at].tolist() == matrix.indices[held].tolist() and packed.values[at].tolist() == matrix.data[held].tolist()
        used[at] = True
    assert not np.any(packed.values[~used]) and not np.any(packed.inside[~used])
    for which in range(40):
        pieces = range(packed.bounds[which], packed.bounds[which + 1])
        assert all(1 <= packed.counts[piece] <= 32 for piece in pieces)
        assert [row for piece in pieces for row in range(packed.starts[piece], packed.starts[piece] + packed.counts[piece])] == list(
            range(firsts[which], firsts[which + 1]))


def test_blocks_with_nothing_in_them_are_exact_zeros(fake: FakeCuda) -> None:
    """一個自由度都沒有的係數、每一列都空的係數、只存了一格零的係數：答案剛好是零，不配空的顯存，也不影響旁邊的。"""
    blocks, whole = _some_blocks(3, 5)
    none = BasisBlock(np.zeros(0, dtype=np.int64), csr_matrix((0, 0), dtype=np.float64))
    hollow = BasisBlock(np.array([3, 499], dtype=np.int64), csr_matrix((2, 2), dtype=np.float64))
    zero = BasisBlock(np.array([7], dtype=np.int64), csr_matrix((np.zeros(1), ([0], [0])), shape=(1, 1)))
    u, w = whole[:, :2], whole[:, 2:]
    with _open_card() as (card, scope):
        alone = _products(card, scope, blocks, u, w)
        mixed = _products(card, scope, [none, blocks[0], hollow, blocks[1], zero, blocks[2], none], u, w)
        assert same_bits(mixed[..., [1, 3, 5]], alone) and not np.any(mixed[..., [0, 2, 4, 6]])
        assert not np.any(_products(card, scope, [hollow], u, w))


def _spoiled() -> dict[str, tuple[BasisBlock, str]]:
    """一塊好的小矩陣，各弄壞一個地方；每一種照樣排表都會讓核心讀到別處。"""
    dense = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 4.0]])

    def broken(change: Callable[[csr_matrix[np.float64]], object], nodes: NDArray[np.generic] | None = None) -> BasisBlock:
        matrix = csr_matrix(dense)
        change(matrix)
        return BasisBlock(np.array([1, 4, 6]) if nodes is None else cast("NDArray[np.int64]", nodes), matrix)

    def put(name: str, at: int, value: int) -> Callable[[csr_matrix[np.float64]], object]:
        return lambda matrix: getattr(matrix, name).__setitem__(at, value)

    return {
        "欄號超出小矩陣": (broken(put("indices", 0, 3)), "位置"), "欄號是負的": (broken(put("indices", 0, -1)), "位置"),
        "段界倒退": (broken(put("indptr", 1, 6)), "段界"), "段界沒停在總數": (broken(put("indptr", 3, 6)), "段界"),
        "數值少一格": (broken(lambda matrix: setattr(matrix, "data", matrix.data[:-1])), "數值"),
        "數值是單精度": (broken(lambda matrix: setattr(matrix, "data", matrix.data.astype(np.float32))), "數值"),
        "自由度超出網格": (broken(csr_matrix.copy, np.array([1, 4, 8])), "自由度"), "自由度是負的": (broken(csr_matrix.copy, np.array([-1, 4, 6])), "自由度"),
        "自由度少一個": (broken(csr_matrix.copy, np.array([1, 4])), "csr_matrix"), "自由度是 32 位元": (broken(csr_matrix.copy, np.array([1, 4, 6], dtype=np.int32)), "自由度"),
    }


@pytest.mark.parametrize("name", list(_spoiled()))
def test_a_malformed_block_is_refused_before_anything_is_uploaded(fake: FakeCuda, name: str) -> None:
    block, reason = _spoiled()[name]
    with _open_card() as (card, _):
        seen = len(fake.calls)
        with pytest.raises(DirectContractError, match=reason):
            _built(card, [_block(np.eye(3)), block], size=8, sources=1, seats=1)
        assert len(fake.calls) == seen


@pytest.mark.parametrize(("sources", "sampled", "reason"), [
    (0, [0], "聲源"), (3, [0], "聲源"), (-1, [0], "聲源"), (1, [], "取樣"), (1, [8], "取樣"), (1, [-1], "取樣")])
def test_a_wrong_question_is_refused_before_the_card(fake: FakeCuda, sources: int, sampled: list[int], reason: str) -> None:
    """聲源或座位一欄都不剩、取樣指到網格外：還沒碰卡就拒，原來的資源留著、下一題照收。"""
    case = _hand_case()
    blocks = _slab_system(case).blocks()
    with _loaded(case, 3) as sweep:
        with pytest.raises(DirectContractError, match=reason):
            sweep.solve_gradient(case.coefficients[0], 40.0, _wanted(blocks, sources, sampled))
        assert fake.calls == []
        assert max(sweep.solve(case.coefficients[0], 40.0).residuals) <= TARGET


# ---- 位置表裝不下的 ----

def test_the_largest_block_that_fits_is_computed_and_one_more_row_is_refused(fake: FakeCuda) -> None:
    """65,536 列剛好收、一列 65,535 個非零元剛好收：最後那一個欄號（65,535）讀得到。再多一個就講明白不收。"""
    from aosr.physics.gpu_resident_sweep import _pack, oversized

    def arrow(rows: int, longest: int) -> BasisBlock:
        """第一列有 ``longest`` 個非零元、靠右放，其餘的列只有對角。"""
        columns = np.concatenate([np.arange(rows - longest, rows), np.arange(1, rows)])
        indptr = np.concatenate([[0], longest + np.arange(rows)])
        return BasisBlock(np.arange(rows, dtype=np.int64), csr_matrix((np.ones(len(columns)), columns, indptr), shape=(rows, rows)))

    most = arrow(65_536, 65_535)
    u, w = np.zeros((65_537, 1), dtype=np.complex128), np.zeros((65_537, 1), dtype=np.complex128)
    u[65_535], w[0], w[65_535] = 3.0, 1.0, 1j
    assert oversized([most]) is None
    with _open_card() as (card, scope):
        assert _products(card, scope, [most], u, w).item() == 3.0 + 3.0j
    for block, reason in ((arrow(65_537, 1), "自由度 65537 個"), (arrow(65_536, 65_536), "非零元 65536 個")):
        assert reason in str(oversized([most, block]))
        with pytest.raises(DirectContractError, match=reason):
            _pack([most, block], 65_537)


def test_the_total_is_counted_without_wrapping_around() -> None:
    """總格數超過 32 位元：算的時候就用 64 位元，不會先繞回負的、看起來像排得下。"""
    from aosr.physics.gpu_resident_sweep import oversized

    rows = 65_536
    huge = cast(BasisBlock, SimpleNamespace(nodes=np.zeros(rows), matrix=SimpleNamespace(indptr=np.arange(rows + 1, dtype=np.int64) * 65_535)))
    assert f"{rows * 65_535} 個" in str(oversized([huge]))


def _lone(node: int) -> BasisBlock:
    """只碰一個自由度的 1×1 小矩陣。"""
    return BasisBlock(np.array([node], dtype=np.int64), csr_matrix(np.eye(1)))


def test_a_node_number_beyond_32_bits_is_refused_before_it_wraps_around() -> None:
    """卡上的自由度號碼是有號的 32 位元：最後一號（2³¹ − 1）照收、轉過去還是同一號；再大一號就拒，不會默默繞成負的。"""
    from aosr.physics.gpu_resident_sweep import Contraction, _pack, oversized

    last, size = 2**31 - 1, 2**31 + 1
    _wanted([_lone(last)], 1, [last]).check(size, 2)
    assert _pack([_lone(last)], size).nodes.tolist() == [last] and oversized([_lone(last)]) is None
    beyond, nowhere = _wanted([_lone(last + 1)], 1, [last + 1]), cast("Card", None)
    for refused in (lambda: beyond.check(size, 2), lambda: Contraction(nowhere, beyond, size=size, columns=2), lambda: _pack(beyond.blocks, size)):
        with pytest.raises(DirectContractError, match=f"自由度.*0 到 {last} 之間"):
            refused()


@pytest.mark.parametrize("where", ["係數碰到的", "取樣的"])
def test_a_node_number_beyond_32_bits_goes_back_to_the_processor_and_says_so(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                                                             where: str) -> None:
    """上層先看號碼：係數或取樣碰到 2³¹ 號就不上卡、留一句警告；差一號的照常上卡。"""
    model = direct_api._OpenModel(_hand_case().fixed)
    for node, on_card in ((2**31 - 1, True), (2**31, False)):
        blocks = [_lone(node if where == "係數碰到的" else 0)]
        if where == "取樣的":
            monkeypatch.setattr(model, "_sampled", np.array([0, node]), raising=False)
        with caplog.at_level(logging.WARNING, logger=direct_api.__name__):
            assert (model._on_card(blocks) is not None) == on_card
        assert [record.levelname for record in caplog.records] == ([] if on_card else ["WARNING"])
    assert "退回處理器" in caplog.text and f"第 {2**31} 號" in caplog.text


@pytest.mark.parametrize("limit", ["_MOST_ROWS", "_LONGEST_ROW", "_MOST_STORED", "_LAST_NODE"])
def test_a_model_beyond_the_tables_goes_back_to_the_processor_and_says_so(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch,
                                                                          caplog: pytest.LogCaptureFixture, limit: str) -> None:
    """剛好等於上限走顯卡；少一就退回處理器延長精度那一支，留一句警告。退回去的導數就是那一支算的，聲壓與殘差兩條逐位相同。"""
    from aosr.physics import gpu_resident_sweep as resident

    case = _room("volume")
    blocks = _slab_system(case).blocks()
    lengths = np.concatenate([np.diff(block.matrix.indptr) for block in blocks])
    needed = {"_MOST_ROWS": max(len(block.nodes) for block in blocks), "_LONGEST_ROW": int(lengths.max()),
              "_MOST_STORED": int(np.sort(lengths)[::-1][::32].sum()) * 32,
              "_LAST_NODE": max(int(np.flatnonzero(case.samples.any(axis=0)).max()), *(int(block.nodes.max()) for block in blocks if len(block.nodes)))}[limit]
    results, called = list[SweepResult](), list[int]()

    def counted(*args: object) -> Complex:
        called.append(1)
        return coefficient_sensitivity(*args)  # type: ignore[arg-type]  # expires=2027-12-31 reason=原樣轉交

    monkeypatch.setattr(direct_api, "coefficient_sensitivity", counted)
    for most in (needed, needed - 1):
        monkeypatch.setattr(resident, limit, most)
        fake.kernels.clear()
        with caplog.at_level(logging.WARNING, logger=direct_api.__name__):
            results.append(_solve(case, backend=_formal()))
        on_card = most == needed
        assert (fake.kernels.count("merge_pieces"), len(called)) == ((len(FREQUENCIES), 0) if on_card else (0, len(FREQUENCIES)))
        assert [record.levelname for record in caplog.records] == ([] if on_card else ["WARNING"])
    assert "退回處理器" in caplog.text and str(needed - 1) in caplog.text
    ours, theirs = (cast(Complex, result.dp_dc) for result in results)
    assert same_bits(results[0].pressure, results[1].pressure) and same_bits(results[0].residual, results[1].residual)
    assert float(np.max(gradient_differences(ours, theirs))) <= 1e-13


# ---- 編譯：旗標不對就不編，用不到就不編 ----

STRICT = (b"--std=c++17", b"-arch=sm_86", b"--fmad=false", b"--ftz=false", b"--prec-div=true", b"--prec-sqrt=true")


@pytest.mark.parametrize("flags", [
    STRICT[:2] + STRICT[3:], (*STRICT, b"--use_fast_math"), (*STRICT, b"-use_fast_math"), (*STRICT, b"--fmad=true"), (*STRICT, b"--fmad=false"),
    tuple(b"--fmad=true" if flag == b"--fmad=false" else flag for flag in STRICT), tuple(b"--ftz=true" if flag == b"--ftz=false" else flag for flag in STRICT),
    (*STRICT, b"--Ofast-compile=max"), tuple(b"-arch=sm_90" if flag == b"-arch=sm_86" else flag for flag in STRICT), ()])
def test_only_the_exact_set_of_flags_is_let_through(flags: tuple[bytes, ...]) -> None:
    """少一個、多一個、換一個、重複給都不收；次序不管。"""
    from aosr.physics.gpu_resident_sweep import DeviceError, _require_strict

    _require_strict(STRICT[::-1], "sm_86")
    with pytest.raises(DeviceError, match="旗標不合"):
        _require_strict(flags, "sm_86")


@pytest.mark.parametrize("change", [{"fma": True}, {"fma": None}, {"use_fast_math": True}, {"ftz": True}, {"prec_div": False}], ids=str)
def test_the_exact_kernels_are_not_compiled_with_any_other_flag(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, change: dict[str, bool | None]) -> None:
    """核的是真正要交出去的那一份選項：被改掉就連編都不編；從公開入口走也停在這裡，報成顯卡不能用，不會默默給一份不準的梯度。"""
    from aosr.physics.gpu_resident_sweep import DeviceError

    original = fake.core.ProgramOptions
    monkeypatch.setattr(fake.core, "ProgramOptions", lambda **options: original(
        **{name: value for name, value in (options | change).items() if value is not None}))
    with _open_card() as (card, _):
        with pytest.raises(DeviceError, match="旗標不合"):
            card.ready_exact()
        assert fake.calls.count("Program") == fake.calls.count("compile") == 1
    with pytest.raises(BackendUnavailable, match="旗標不合"):
        _solve(_hand_case(), backend=_formal())
    assert not set(EXACT) & set(fake.kernels)


def _unguarded(monkeypatch: pytest.MonkeyPatch, fake: FakeCuda, **change: bool) -> None:
    """把旗標那道關拆掉，照 ``change`` 改過的選項硬編。"""
    from aosr.physics import gpu_resident_sweep as resident

    original = fake.core.ProgramOptions
    monkeypatch.setattr(resident, "_require_strict", lambda flags, arch: None)
    monkeypatch.setattr(fake.core, "ProgramOptions", lambda **options: original(**(options | change)))


def test_the_kernel_source_would_show_a_fused_multiply_add(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """負向對照（``-mfma``）：准編譯器併乘加，同一份原始碼算出來的低位就變了，所以旗標真的一路交到編譯器手上。

    這裡看的是低位：處理器的編譯器看到乘積還有別的用途就整組不併，收回雙精度之後看不出差。真卡同一題在 ``slow_gpu_adjoint_card.py``。"""
    blocks, whole = _some_blocks(20, 8)

    def parts() -> NDArray[np.generic]:
        with _open_card() as (card, scope):
            solutions = card.upload(scope, "解", whole)
            made = _built(card, blocks, size=500, sources=2, seats=7)
            made(solutions)
            found = _read(card, made._parts)
            made.close()
            return found

    strict = parts()
    assert same_bits(parts(), strict)
    _unguarded(monkeypatch, fake, fma=True)
    assert not same_bits(parts(), strict)


@pytest.mark.parametrize("name", ["第一段的加法", "第一段的低位帶進第二段", "第二段的加法", "誤差跨小段", "小段的低位進合併"])
def test_letting_the_compiler_rearrange_loses_everything(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """負向對照（快速數學）：准重排，量捨入誤差的那幾步就被約成零，相消的題一題都算不出來。"""
    _unguarded(monkeypatch, fake, use_fast_math=True)
    block, u, w = _spread(_cancelling()[name])
    with _open_card() as (card, scope):
        assert not _closest(complex(_products(card, scope, [block], u, w)[0, 0, 0]), _exact(block, u[:, 0], w[:, 0]))


def test_only_a_gradient_pays_for_the_exact_kernels(fake: FakeCuda) -> None:
    """只求值的不編、不配、不排表，跟沒有這一條以前一樣；第一次要導數才編，之後不重編。"""
    case = _room("volume")
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        solver.solve(_request(case, model, need=False, backend=_formal()))
        assert fake.calls.count("compile") == len(fake.options) == 1 and not set(EXACT) & set(fake.kernels)
        blocks = len(fake.blocks)
        for _ in range(2):
            solver.solve(_request(case, model, need=True, backend=_formal()))
        assert fake.calls.count("compile") == 2 and fake.options[0] == fake.options[1]
        assert len(fake.blocks) == blocks + 16
        fake.kernels.clear()
        solver.solve(_request(case, model, need=False, backend=_formal()))
        assert not set(EXACT) & set(fake.kernels)


# ---- 裸位址 ----

def test_every_block_is_checked_before_each_contraction(fake: FakeCuda) -> None:
    """表、暫存與借來的解，哪一塊先被放掉都要在用到它的那支核心發射之前停。"""
    from aosr.physics.gpu_resident_sweep import DeviceError

    blocks, whole = _some_blocks(5, 3)
    with _open_card() as (card, scope):
        solutions = card.upload(scope, "解", whole)
        made = _built(card, blocks, size=500, sources=2, seats=7)
        made(solutions)
        held = dict(card._live)
        assert len(held) == 17
        for address, array in held.items():
            launched = len(fake.kernels)
            del card._live[address]
            with pytest.raises(DeviceError, match="已經放掉"):
                made(solutions)
            card.sync()
            first_use = {"解": 0, "取樣的自由度": 0, "取樣的解": 0, "縮約的自由度": 1, "縮約要的解": 1, "小段的起點": 3, "小段的列數": 3, "小段的部分和": 3,
                         "係數的段界": 4, "伴隨乘積": 4}.get(array.what, 2)
            assert len(fake.kernels) == launched + first_use, array.what
            card._live[address] = array
        made.close()


def _wrong_solutions(card: Card, scope: Scope, whole: Complex) -> dict[str, DeviceArray]:
    from aosr.physics.gpu_resident_sweep import DeviceArray, Scope

    good, other = card.upload(scope, "解", whole), Scope()
    gone = card.upload(other, "放掉的", whole)
    other.close()
    return {"單精度": card.empty(scope, "單精度", np.complex64, whole.shape), "少一欄": card.empty(scope, "少一欄", np.complex128, (500, 8)),
            "少一列": card.empty(scope, "少一列", np.complex128, (499, 9)), "欄優先": card.empty(scope, "欄優先", np.complex128, whole.shape, "F"),
            "放掉的": gone, "別人記的": dataclasses.replace(good), "空位址": DeviceArray("空的", 0, good.dtype, good.shape, "C")}


def test_a_wrong_solution_is_refused_before_any_kernel(fake: FakeCuda) -> None:
    from aosr.physics.gpu_resident_sweep import DeviceError

    blocks, whole = _some_blocks(5, 3)
    with _open_card() as (card, scope):
        made = _built(card, blocks, size=500, sources=2, seats=7)
        for name, solutions in _wrong_solutions(card, scope, whole).items():
            with pytest.raises(DeviceError):
                made(solutions)
            assert fake.kernels == [], name
        made.close()


@pytest.mark.parametrize("victim", ["_picked", "_near", "_wide", "_parts", "_products"])
def test_an_output_lying_over_an_input_is_refused(fake: FakeCuda, victim: str) -> None:
    """要寫的那一塊疊到同一支核心要讀的任何一塊，發射之前就拒：一寫就蓋掉還沒讀的。"""
    from aosr.physics.gpu_resident_sweep import DeviceArray, DeviceError

    blocks, whole = _some_blocks(5, 3)
    with _open_card() as (card, scope):
        solutions = card.upload(scope, "解", whole)
        made = _built(card, blocks, size=500, sources=2, seats=7)
        read_first = {"_picked": solutions, "_near": solutions, "_wide": made._values, "_parts": made._wide, "_products": made._parts}[victim]
        mine = cast("DeviceArray", getattr(made, victim))
        over = DeviceArray("疊上去的", read_first.address + 8, mine.dtype, mine.shape, "C")
        card._live[over.address] = over
        setattr(made, victim, over)
        with pytest.raises(DeviceError, match="要寫的疊上去的疊到"):
            made(solutions)
        del card._live[over.address]
        made.close()


# ---- 公開入口 ----

@pytest.mark.parametrize("material", list(ROOMS))
def test_the_gradient_is_the_processors_on_the_same_solution(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, material: str) -> None:
    """三種牆：聲壓與殘差跟拉回整份解的那一條逐位相同，導數差不到 1e-13；封死的小腔那個係數兩條都剛好是零。過程中整份解一次都沒有拉回來。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep

    case, copied = _room(material), list[int]()
    with monkeypatch.context() as patched:
        patched.setattr(direct_api._OpenModel, "_on_card", lambda self, blocks: None)
        old = _solve(case, backend=_formal())
    original = fake.runtime.cudaMemcpyAsync

    def watched(to: int, source: int, count: int, kind: int, stream: int) -> object:
        if kind == CopyKind.cudaMemcpyDeviceToHost:
            copied.append(count)
        return original(to, source, count, kind, stream)

    def refuse(*args: object) -> None:
        raise AssertionError("整份解被拉回來了")

    monkeypatch.setattr(fake.runtime, "cudaMemcpyAsync", watched)
    monkeypatch.setattr(ResidentSweep, "_fetched", refuse)
    new = _solve(case, backend=_formal())
    assert same_bits(new.pressure, old.pressure) and same_bits(new.residual, old.residual) and new.refinement_steps == old.refinement_steps
    ours, theirs = cast(Complex, new.dp_dc), cast(Complex, old.dp_dc)
    assert float(np.max(gradient_differences(ours, theirs))) <= 1e-13
    sealed = case.keys.index("sealed/normal")
    assert not np.any(ours[..., sealed]) and not np.any(theirs[..., sealed])
    sampled = int(np.count_nonzero(case.samples.any(axis=0)))
    assert {16 * 2 * sampled, 16 * 2 * 7 * len(case.keys)} <= set(copied) and max(copied) < 16 * 9 * case.fixed.size


@pytest.mark.parametrize(("place", "bad"), [(0, 2e-9), (8, 2e-9), (3, float("nan"))])
def test_a_gradient_beyond_the_limit_never_leaves(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, place: int, bad: float) -> None:
    """最後一關：就算修正規則漏放，聲源或座位任何一欄超過收解上限，那一頻的梯度也交不出去，點名頻率與右側，資源全部還掉。"""
    from aosr.physics import gpu_resident_sweep as resident

    monkeypatch.setattr(resident, "refine", lambda *args, **kwargs: (tuple(bad if column == place else 1e-13 for column in range(9)), 1))
    case = _room("volume")
    with _loaded(case) as sweep:
        with pytest.raises(DirectSolveError, match=f"殘差失常：{FREQUENCIES[0]} Hz、右側 {_columns(case, 9)[1][place]}"):
            sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], _wanted(_slab_system(case).blocks(), 2))
        assert fake.leaks == []


@pytest.mark.parametrize(("sources", "seats"), SHAPES)
def test_every_shape_passes_the_rulers_through_the_public_entry(fake: FakeCuda, sources: int, seats: int) -> None:
    """同一間房換聲源與座位的數目，從公開入口走到底：聲壓、導數對處理器雙精度過同一把尺，形狀一格不差。"""
    room, rng = _room("cloth"), np.random.default_rng(10 * sources + seats)
    size = room.fixed.size - 2  # 封死的小腔不接聲源、也不坐人

    def scattered(count: int) -> Real:
        found = np.zeros((count, room.fixed.size))
        for row in found:
            row[rng.choice(size, 8, replace=False)] = rng.random(8)
        return found

    case = _made_case(room.stiffness, room.mass, room.bases, loads=scattered(sources).astype(np.complex128), samples=scattered(seats),
                      coefficients=room.coefficients, points=np.asarray(room.fixed.dof_points), digest=f"shape-{sources}x{seats}")
    found, reference = _solve(case, backend=_formal()), _solve(case)
    difference = compare_sweeps(found, reference)
    assert found.dp_dc is not None and found.dp_dc.shape == (len(FREQUENCIES), sources, seats, len(case.keys))
    assert float(np.max(difference.pressure)) <= PRESSURE_RULER
    assert difference.gradient is not None and float(np.max(difference.gradient)) <= GRADIENT_RULER
    assert fake.kernels.count("merge_pieces") == len(FREQUENCIES)


def test_the_processor_and_every_other_factor_keep_the_old_road(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """處理器與考卷換進來的分解器：照舊用延長精度那一支，不排表、不碰新的程式庫。"""
    from aosr.physics import gpu_resident_sweep as resident

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("走錯路")

    for name in ("_pack", "oversized", "Contraction"):
        monkeypatch.setattr(resident, name, refuse)
    monkeypatch.setattr(direct_api, "oversized", refuse)
    called = list[int]()

    def counted(*args: object) -> Complex:
        called.append(1)
        return coefficient_sensitivity(*args)  # type: ignore[arg-type]  # expires=2027-12-31 reason=原樣轉交

    monkeypatch.setattr(direct_api, "coefficient_sensitivity", counted)
    case = _hand_case()
    assert same_bits(cast(Complex, _solve(case).dp_dc), cast(Complex, _solve(case).dp_dc))
    _solve(case, backend=_gpu(_factory()[1]))
    assert len(called) == 3 * len(case.frequencies) and fake.calls == []


@pytest.mark.parametrize("shape", [(4, 1), (1, 4)], ids=str)
def test_reshaping_the_callers_samples_after_opening_changes_nothing(fake: FakeCuda, shape: tuple[int, int]) -> None:
    """開模型之後，呼叫端把手上那份唯讀取樣原地換形狀（內容一個位元組都沒動）：聲壓、導數、殘差、模型指紋逐位不變，聲壓也跟只求值的一樣。"""
    case = _hand_case()
    samples = case.fixed.samples
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        first = solver.solve(_request(case, model, need=True, backend=_formal()))
        content, samples.shape = samples.tobytes(), shape
        again, plain = (solver.solve(_request(case, model, need=need, backend=_formal())) for need in (True, False))
        assert samples.shape == shape and samples.tobytes() == content
    assert np.all(again.pressure != 0) and same_bits(again.pressure, first.pressure) and same_bits(again.residual, first.residual)
    assert same_bits(cast(Complex, again.dp_dc), cast(Complex, first.dp_dc)) and again.model_digest == first.model_digest == case.fixed.digest
    assert float(np.max(pressure_differences(again.pressure, plain.pressure))) <= PRESSURE_RULER


def _masked(case: Case, model: str, chosen: NDArray[np.bool_] | None) -> direct_api.SweepInput:
    return dataclasses.replace(_request(case, model, need=True, backend=_formal()), active_coefficients=chosen)


def test_an_empty_choice_of_coefficients_needs_no_tables(fake: FakeCuda) -> None:
    case = _room("volume")
    with DirectSolver() as solver:
        found = solver.solve(_masked(case, solver.open_model(case.fixed), np.zeros(len(case.keys), dtype=bool)))
    assert found.active_derivatives is not None and found.active_derivatives.values.shape == (len(FREQUENCIES), 2, 7, 0)
    assert not set(EXACT) & set(fake.kernels) and same_bits(found.pressure, _solve(case, backend=_formal()).pressure)


# ---- 換一組係數、換聲源座位、還乾淨 ----

def test_switching_the_active_coefficients_never_holds_two_tables(fake: FakeCuda) -> None:
    """全部 → 一部分 → 全部 → 一部分：答案就是全部那一次的那幾欄；舊表先放掉才建新的，佔的顯存回到原來那麼多。"""
    case = _room("cloth")
    some = np.arange(len(case.keys)) % 3 == 1
    held, whole = dict[bool, int](), cast(Complex, _solve(case, backend=_formal()).dp_dc)
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        solver.solve(_masked(case, model, None))
        before = fake.live_bytes
        for part in (True, False, True, False):
            fake.peak_bytes = 0
            found = solver.solve(_masked(case, model, some.copy() if part else None))
            values = found.active_derivatives.values if found.active_derivatives is not None else cast(Complex, found.dp_dc)
            assert same_bits(values, whole[..., some] if part else whole)
            assert held.setdefault(part, fake.live_bytes) == fake.live_bytes
            assert fake.peak_bytes <= max(before, fake.live_bytes)
            before = fake.live_bytes
        assert held[True] < held[False]


def test_the_same_choice_is_packed_once(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一組係數連解好幾題（中間夾一題只求值）：表只排一次、顯存不重配；換一組內容相同的遮罩也算同一組。"""
    from aosr.physics import gpu_resident_sweep as resident

    case, packed = _room("volume"), list[int]()
    original, some = resident._pack, np.arange(len(case.keys)) % 2 == 0

    def counted(blocks: Sequence[BasisBlock], size: int) -> object:
        packed.append(len(blocks))
        return original(blocks, size)

    monkeypatch.setattr(resident, "_pack", counted)
    with DirectSolver() as solver:
        model = solver.open_model(case.fixed)
        first = solver.solve(_masked(case, model, some))
        solver.solve(_request(case, model, need=False, backend=_formal()))
        again = solver.solve(_masked(case, model, some.copy()))
        asked = fake.calls.count("cudaMalloc")
        solver.solve(_masked(case, model, some.copy()))
        assert packed == [int(some.sum())] and fake.calls.count("cudaMalloc") == asked
    assert first.active_derivatives is not None and again.active_derivatives is not None
    assert same_bits(first.active_derivatives.values, again.active_derivatives.values)


def test_switching_sources_and_seats_rebuilds_the_buffers(fake: FakeCuda) -> None:
    """欄數一樣、聲源與座位的分法不同，或連欄數都不同：每一次都重建，答案跟處理器那一支在同一份解上的一樣。"""
    case = _room("volume")
    slabs, held = _slab_system(case), dict[tuple[int, int], int]()
    row, frequency = case.coefficients[1], FREQUENCIES[1]
    with _sweep(case) as sweep:
        for sources, seats in ((2, 7), (1, 8), (1, 1), (5, 4), (2, 7), (1, 8)):
            loads, names = _columns(case, sources + seats)
            sweep.load(loads, names=names)
            solved = sweep.solve(row, frequency).solutions.copy()
            found = sweep.solve_gradient(row, frequency, _wanted(slabs.blocks(), sources, (4, 2)))
            assert same_bits(found.picked.solutions, solved[[4, 2], :sources])
            ones = np.ones(len(case.keys), dtype=np.complex128)
            theirs = -coefficient_sensitivity(solved[:, :sources], solved[:, sources:], slabs.blocks(), ones)
            assert float(np.max(gradient_differences(found.products[None], theirs[None]))) <= 1e-13
            assert held.setdefault((sources, seats), fake.live_bytes) == fake.live_bytes


def test_changing_the_sampled_rows_in_place_is_noticed(fake: FakeCuda) -> None:
    """取樣的自由度在外面被原地改掉：認得出跟卡上那一份不同，拉回來的是新的那幾列。"""
    case = _room("volume")
    asked = _wanted(_slab_system(case).blocks(), 2, (4, 2))
    with _loaded(case) as sweep:
        solved = sweep.solve(case.coefficients[0], FREQUENCIES[0]).solutions.copy()
        for places in ((4, 2), (7, 9)):
            asked.sampled[:] = places
            found = sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], asked)
            assert same_bits(found.picked.solutions, solved[list(places), :2])


def test_closing_after_a_gradient_returns_everything_and_can_be_repeated(fake: FakeCuda) -> None:
    case = _room("volume")
    sweep = _loaded(case)
    asked = _wanted(_slab_system(case).blocks(), 2)
    kept = sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], asked)
    copied = kept.products.copy()
    for _ in range(3):
        sweep.close()
        assert fake.leaks == [] and fake.live_bytes == 0
    assert same_bits(kept.products, copied)
    with pytest.raises(DirectSolveError, match="已關閉"):
        sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], asked)


def test_the_thread_is_switched_back_to_the_card_every_time(fake: FakeCuda) -> None:
    case = _room("volume")
    asked = _wanted(_slab_system(case).blocks(), 2)
    with _loaded(case) as sweep:
        for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
            fake.current = False
            assert max(sweep.solve_gradient(row, frequency, asked).picked.residuals) <= TARGET


def _gradient_run() -> None:
    """全部係數、一個係數、換聲源與座位的分法各解一頻：第一次建、換一組、換形狀、關閉全部走過。"""
    case = _hand_case()
    blocks = _slab_system(case).blocks()
    with _sweep(case) as sweep:
        sweep.load([*case.loads, *case.samples.astype(np.complex128)], names=["甲", "乙", "丙", "丁"])
        for chosen, sources in ((blocks, 2), (blocks[1:2], 2), (blocks[1:2], 1)):
            sweep.solve_gradient(case.coefficients[0], 40.0, _wanted(chosen, sources))


def _clean(monkeypatch: pytest.MonkeyPatch) -> FakeCuda:
    with monkeypatch.context() as patched:
        found = FakeCuda()
        found.install(patched)
        _gradient_run()
    assert found.leaks == [] and found.misuses == [] and found.kernels.count("merge_pieces") == 3
    return found


@pytest.mark.parametrize("interrupted", [False, True], ids=["一般的錯", "按中斷"])
def test_a_failure_at_any_library_call_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch, interrupted: bool) -> None:
    """整場的每一次程式庫呼叫各出事一次（報錯，或使用者按中斷）：往外丟的就是那一個，除了真的放不掉的那一樣，其餘全部還掉、之後也沒有再用到。"""
    names = _clean(monkeypatch).calls
    assert len(names) > 200
    for turn, name in enumerate(names, start=1):
        with monkeypatch.context() as patched:
            fake = FakeCuda()
            fake.install(patched)
            if interrupted:
                _interrupted_at(patched, fake, turn)
            else:
                fake.fail_at = turn
            with pytest.raises(KeyboardInterrupt if interrupted else Exception) as caught:
                _gradient_run()
        assert interrupted or "失敗" in str(_reasons(caught.value)[-1]) or "放不掉" in str(_reasons(caught.value)[-1]), (turn, name)
        assert (fake.live_bytes, fake.leaks, fake.misuses) == (0, [], []), (turn, name)
        assert len(fake.refused) == int(not interrupted and (name == "cudaFree" or name.startswith("放掉"))), (turn, name)


def _interrupted_at(patched: pytest.MonkeyPatch, fake: FakeCuda, turn: int) -> None:
    original = fake.broken

    def broken(name: str) -> bool:
        failing = original(name)
        if len(fake.calls) == turn:
            raise KeyboardInterrupt
        return failing

    patched.setattr(fake, "broken", broken)


def _every_host_block(monkeypatch: pytest.MonkeyPatch, fail_at: int | None = None) -> _HostMemory:
    """排表那幾步用的 numpy 函式也算進去：它們每一個都要一塊新的。"""
    host = _HostMemory(monkeypatch, fail_at=fail_at)
    for name in ("concatenate", "arange", "repeat", "cumsum", "argsort", "sort", "minimum", "diff"):
        monkeypatch.setattr(np, name, host._counted(getattr(np, name)))
    return host


def test_host_memory_running_out_anywhere_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    """整場在主機配記憶體的每一次各失敗一次，排表也算：最底下都是那個 ``MemoryError``，顯卡那一頭一樣都不剩。"""
    with monkeypatch.context() as patched:
        FakeCuda().install(patched)
        host = _every_host_block(patched)
        _gradient_run()
    assert host.count > 60
    for turn in range(1, host.count + 1):
        with monkeypatch.context() as patched:
            fake = FakeCuda()
            fake.install(patched)
            failing = _every_host_block(patched, turn)
            with pytest.raises(Exception, match="主機記憶體不夠") as caught:
                _gradient_run()
        assert _reasons(caught.value)[-1] is failing.thrown[0], turn
        assert (fake.live_bytes, fake.leaks, fake.misuses) == (0, [], []), turn


@pytest.mark.parametrize(("interrupted", "then"), [(False, None), (True, None), (False, "cudaFree"), (True, "cudaFree")],
                         ids=["配不到", "按中斷", "配不到又放不掉", "按中斷又放不掉"])
@pytest.mark.parametrize("step", ["建 DeviceArray", "寫進 _live", "登記到 Scope"])
def test_a_resource_that_cannot_be_written_down_is_returned(monkeypatch: pytest.MonkeyPatch, step: str, interrupted: bool, then: str | None) -> None:
    """表與暫存到手、還沒記好怎麼還的那一刻，每一筆各出事一次：往外丟的就是那一個，配幾塊就剛好放幾次。"""
    with monkeypatch.context() as patched:
        clean = FakeCuda()
        clean.install(patched)
        records = _Records(patched, clean, step)
        _gradient_run()
    assert records.count > 3 * 16
    for turn in range(1, records.count + 1):
        error = KeyboardInterrupt() if interrupted else MemoryError("主機記憶體不夠")
        with monkeypatch.context() as patched:
            fake = FakeCuda()
            fake.install(patched)
            _Records(patched, fake, step, fail_at=turn, error=error, then=then)
            with pytest.raises(BaseException) as caught:
                _gradient_run()
        reasons = _reasons(caught.value)
        assert reasons[-1] is error and (caught.value is error or not interrupted), turn
        assert (fake.live_bytes, fake.blocks, fake.handles, fake.misuses) == (0, {}, {}, []), turn
        assert fake.calls.count("cudaFree") == fake.calls.count("cudaMalloc"), turn


@pytest.mark.parametrize("interrupted", [False, True], ids=["一般的錯", "按中斷"])
@pytest.mark.parametrize("where", ["multiply_rows", "merge_pieces", "cudaMalloc", "cudaMemcpyAsync"])
def test_what_went_wrong_first_survives_a_failing_cleanup(monkeypatch: pytest.MonkeyPatch, where: str, interrupted: bool) -> None:
    """縮約做到一半出事，接著每一塊顯存都放不掉：往外丟的仍是第一個，放不掉的只附註。"""
    calls = _clean(monkeypatch).calls
    turn = len(calls) - calls[::-1].index(where)  # 最後一次：前面建好的那幾段都在手上
    fake, first = FakeCuda(), KeyboardInterrupt() if interrupted else LibraryFailure("先出事的")
    fake.install(monkeypatch)
    original = fake.broken

    def broken(name: str) -> bool:
        failing = original(name)
        if len(fake.calls) == turn:
            fake.fail_on = "cudaFree"
            raise first
        return failing

    monkeypatch.setattr(fake, "broken", broken)
    with pytest.raises(BaseException) as caught:
        _gradient_run()
    assert _reasons(caught.value)[-1] is first and (caught.value is first or not interrupted)
    assert any("放不掉" in note for reason in _reasons(caught.value) for note in getattr(reason, "__notes__", ()))
    assert fake.refused != [] and (fake.live_bytes, fake.leaks, fake.misuses) == (0, [], [])


def test_running_out_of_card_memory_names_the_block_and_returns_the_rest(fake: FakeCuda) -> None:
    """表放不下：報成顯卡不能用、講是哪一塊，不換處理器硬算；卡上什麼都不留。"""
    case = _room("volume")
    with _loaded(case) as sweep:
        sweep.solve(case.coefficients[0], FREQUENCIES[0])
        fake.full_after = fake.live_bytes + 4096
        with pytest.raises(BackendUnavailable, match="伴隨縮約.*顯存不夠"):
            sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], _wanted(_slab_system(case).blocks(), 2))
        assert fake.leaks == []


def test_a_contraction_that_breaks_halfway_can_be_closed_again(fake: FakeCuda) -> None:
    """單獨拿來用的人：建到一半失敗自己就還乾淨，再關幾次都沒事。"""
    from aosr.physics.gpu_resident_sweep import Contraction

    blocks, _ = _some_blocks(5, 3)
    with _open_card() as (card, _):
        held = len(fake.blocks)
        made = Contraction(card, _wanted(blocks, 2), size=500, columns=9)
        fake.fail_at = len(fake.calls) + 30
        with pytest.raises(Exception, match="失敗"):
            made.build()
        assert len(fake.blocks) == held
        made.close()
        made.close()
    made.close()  # 卡都收掉了再關也沒事


# ---- 已經出事了，收拾時又被按中斷 ----

def test_trouble_in_the_cleanup_is_noted_below_the_notes_already_there() -> None:
    """原本的錯自己就帶著附註：收拾時每一次又出的錯都接在後面，不蓋掉它。"""
    from aosr.physics.gpu_resident_sweep import _given_back

    first = LibraryFailure("原本")
    first.add_note("早就有的")
    with pytest.raises(LibraryFailure, match="原本"):
        _given_back({}.popitem, partial((_ for _ in ()).throw, first))
    assert first.__notes__[0] == "早就有的" and {note[:10] for note in first.__notes__[1:]} == {"收拾時又有東西放不掉"}


@pytest.mark.parametrize("then", ["同步", "放掉cuDSS 描述", "放掉cuSPARSE", "cudaFree", "放掉工作序列"])
def test_an_interrupted_cleanup_does_not_replace_the_solve_error(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, then: str) -> None:
    """公開入口：縮約先失敗，收拾到一半又被按中斷。往外丟的仍是點名頻率的那個求解錯，中斷附註在後面；東西照樣全部還掉。"""
    original, events, first = fake.broken, list[str](), LibraryFailure("縮約先出事")

    def broken(name: str) -> bool:
        failing = original(name)
        if name == "merge_pieces":
            events.append(name)
            raise first
        if name == then and events == ["merge_pieces"]:
            events.append(name)
            raise KeyboardInterrupt("收拾時又按")
        return failing

    monkeypatch.setattr(fake, "broken", broken)
    case = _hand_case()
    with pytest.raises(BaseException) as caught, DirectSolver() as solver:
        solver.solve(_request(case, solver.open_model(case.fixed), need=True, backend=_formal()))
    assert events == ["merge_pieces", then]
    assert isinstance(caught.value, DirectSolveError) and "40.0 Hz" in str(caught.value) and _reasons(caught.value)[-1] is first
    assert any("KeyboardInterrupt: 收拾時又按" in note for note in getattr(caught.value, "__notes__", ()))
    assert (fake.leaks, fake.misuses) == ([], []) and fake.calls.count("cudaFree") == fake.calls.count("cudaMalloc") > 0


@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply")
def test_an_interrupted_cleanup_does_not_replace_an_error_found_after_the_solve(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    """公開入口：卡上解完了，主機這一頭才發現導數不是有限數，收拾時又被按中斷。往外丟的仍是那個錯，中斷附註在後面。"""
    from aosr.physics.gpu_resident_sweep import ResidentSweep, SolvedGradient

    original, solve, waiting = fake.broken, ResidentSweep.solve_gradient, [KeyboardInterrupt("收拾時又按")]

    def endless(this: ResidentSweep, coefficients: Complex, frequency_hz: float, wanted: Wanted) -> SolvedGradient:
        found = solve(this, coefficients, frequency_hz, wanted)
        return found._replace(products=np.full_like(found.products, np.inf))

    def broken(name: str) -> bool:
        failing = original(name)
        if name == "cudaFree" and waiting:
            raise waiting.pop()
        return failing

    monkeypatch.setattr(ResidentSweep, "solve_gradient", endless)
    monkeypatch.setattr(fake, "broken", broken)
    case = _hand_case()
    with pytest.raises(BaseException) as caught, DirectSolver() as solver:
        solver.solve(_request(case, solver.open_model(case.fixed), need=True, backend=_formal()))
    assert isinstance(caught.value, DirectSolveError) and "非有限數：40.0 Hz" in str(caught.value) and waiting == []
    assert any("KeyboardInterrupt: 收拾時又按" in note for note in getattr(caught.value, "__notes__", ()))
    assert (fake.leaks, fake.misuses) == ([], [])


@pytest.mark.parametrize("then", ["同步", "放掉cuDSS 描述", "cudaFree", "放掉工作序列"])
def test_an_interrupted_close_without_an_earlier_error_is_still_an_interruption(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, then: str) -> None:
    """沒有別的錯、單獨收掉時被按中斷：照樣往外丟那個中斷，其餘的還是全部還掉。"""
    case, original, error = _hand_case(), fake.broken, KeyboardInterrupt("收掉時按")
    sweep, waiting = _loaded(case, 4), [error]
    sweep.solve_gradient(case.coefficients[0], 40.0, _wanted(_slab_system(case).blocks(), 2))

    def broken(name: str) -> bool:
        failing = original(name)
        if name == then and waiting:
            raise waiting.pop()
        return failing

    monkeypatch.setattr(fake, "broken", broken)
    with pytest.raises(KeyboardInterrupt) as caught:
        sweep.close()
    assert caught.value is error and (fake.leaks, fake.misuses) == ([], [])


# ---- 搬到一半：卡還沒做完，兩頭的記憶體都不准放 ----

def _breaks(how: str) -> list[BaseException]:
    """等卡做完的那一步依次怎麼出事；第一個是原本的錯。"""
    first, again = KeyboardInterrupt("第一次"), KeyboardInterrupt("第二次")
    kinds: dict[str, list[BaseException]] = {
        "一次": [first], "兩次中斷": [first, again], "中斷又失敗": [first, LibraryFailure("第二次")], "先失敗又中斷": [LibraryFailure("第一次"), again]}
    return kinds[how]


def _break_waits(patched: pytest.MonkeyPatch, fake: FakeCuda, errors: Sequence[BaseException], turn: int = 1) -> None:
    """從現在起第 ``turn`` 次等卡做完開始，一次丟一個 ``errors`` 裡的，然後就好了。排著的工作原樣留著：卡真的還沒做完。"""
    original, left, seen = fake.broken, list(errors), fake.calls.count("同步")

    def broken(name: str) -> bool:
        failing = original(name)
        if name == "同步" and left and fake.calls.count(name) - seen >= turn:
            raise left.pop(0)
        return failing

    patched.setattr(fake, "broken", broken)


def _break_after_queuing(patched: pytest.MonkeyPatch, fake: FakeCuda, error: BaseException, turn: int = 1) -> None:
    """第 ``turn`` 次搬移：已經排進工作序列、還沒回到產品手上，就出事。"""
    original, seen = fake.runtime.cudaMemcpyAsync, fake.calls.count("cudaMemcpyAsync")

    def queued(to: int, source: int, count: int, kind: int, stream: int) -> object:
        done = original(to, source, count, kind, stream)
        if fake.calls.count("cudaMemcpyAsync") - seen == turn:
            raise error
        return done

    patched.setattr(fake.runtime, "cudaMemcpyAsync", queued)


@pytest.mark.parametrize("way", ["寫進顯存", "讀回主機"])
@pytest.mark.parametrize("how", ["一次", "兩次中斷", "中斷又失敗", "先失敗又中斷", "排進去就中斷"])
def test_a_broken_copy_is_finished_before_the_error_leaves(fake: FakeCuda, monkeypatch: pytest.MonkeyPatch, how: str, way: str) -> None:
    """單獨搬一塊：往外丟的一定是第一個錯，而且那時候卡已經做完、主機那一塊可以放手。"""
    with _open_card() as (card, scope):
        host = np.arange(6.0)
        array = card.upload(scope, "一塊", host)
        with monkeypatch.context() as patched:
            if how == "排進去就中斷":
                first: BaseException = KeyboardInterrupt("第一次")
                _break_after_queuing(patched, fake, first)
            else:
                first, *others = _breaks(how)
                _break_waits(patched, fake, [first, *others])
            with pytest.raises(BaseException) as caught:
                (card.write if way == "寫進顯存" else card.read)(array, host)
        assert caught.value is first and fake.queue == []
        assert len(getattr(first, "__notes__", ())) == (0 if how in ("一次", "排進去就中斷") else 1)


@pytest.mark.parametrize("how", ["一次", "兩次中斷", "中斷又失敗", "先失敗又中斷", "排進去就中斷"])
def test_a_broken_copy_anywhere_in_a_run_never_frees_what_is_still_moving(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """整場的每一次搬移（或等卡）各出事一次，連第一塊固定模型那次也算：卡還在做的時候一塊都不放，做完才還，最後一樣都不剩。"""
    turns = _clean(monkeypatch).calls.count("cudaMemcpyAsync" if how == "排進去就中斷" else "同步")
    for turn in range(1, turns + 1):
        fake = FakeCuda()
        with monkeypatch.context() as patched:
            fake.install(patched)
            errors = [KeyboardInterrupt("第一次")] if how == "排進去就中斷" else _breaks(how)
            if how == "排進去就中斷":
                _break_after_queuing(patched, fake, errors[0], turn)
            else:
                _break_waits(patched, fake, errors, turn)
            with pytest.raises(BaseException) as caught:
                _gradient_run()
        # 最後那兩次等卡是單獨收掉：前面沒有別的錯，照原來的規矩中斷優先於一般的錯
        assert _reasons(caught.value)[-1] is errors[0] or (turn > turns - 2 and caught.value is errors[1]), (turn, repr(caught.value))
        assert (fake.misuses, fake.leaks, fake.live_bytes) == ([], [], 0), turn
        assert fake.calls.count("cudaFree") == fake.calls.count("cudaMalloc"), turn


@pytest.mark.parametrize("where", ["搬第一塊", "解下一頻", "縮約讀回"])
def test_a_card_that_never_finishes_is_set_aside_and_nothing_is_freed(monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """等幾次都等不到做完：有上限、不會卡死；在途的工作還會讀寫，所以一塊都不放，連主機那一塊也留著，整張卡從此不再用。往外丟的仍是第一個錯。"""
    from aosr.physics import gpu_resident_sweep as resident

    kept = list["Card"]()
    monkeypatch.setattr(resident, "_STRANDED", kept, raising=False)
    fake, case, first, turn = FakeCuda(), _hand_case(), KeyboardInterrupt("第一次"), 1
    fake.install(monkeypatch)
    sweep, asked = _loaded(case, 4), _wanted(_slab_system(case).blocks(), 2)
    if where != "搬第一塊":
        sweep.solve_gradient(case.coefficients[0], 40.0, asked)
        before = fake.calls.count("同步")
        sweep.solve_gradient(case.coefficients[0], 40.0, asked)
        turn = fake.calls.count("同步") - before - 1 if where == "縮約讀回" else 1  # 最後兩次是把取樣的解與乘積拉回來
    _break_waits(monkeypatch, fake, [first, *(LibraryFailure(f"第 {number} 次") for number in range(2, 1000))], turn)
    started = len(fake.calls)
    with pytest.raises(KeyboardInterrupt) as caught:
        sweep.solve_gradient(case.coefficients[1], 100.0, asked)
    after = fake.calls[started:]
    assert fake.misuses == [] and [name for name in after if name == "cudaFree" or name.startswith(("放掉cu", "放掉工作序列"))] == []
    assert caught.value is first and any("隔離" in note for note in getattr(first, "__notes__", ()))
    assert after.count("同步") < turn + 20 and fake.live_bytes > 0 and fake.queue != []
    card, = kept
    assert len(card._lent) == 1  # 主機那一塊還在卡的手上：叫的人先放手也不會被回收
    seen = len(fake.calls)
    sweep.close()
    assert len(fake.calls) == seen
    with pytest.raises(resident.DeviceError, match="隔離"):
        card.places()


def test_a_failed_step_on_a_card_that_never_finishes_keeps_the_solver_handles_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """只求值那條：回代先失敗，收拾時怎麼等都等不到做完。除了顯存，求解器與矩陣的描述也不放：排著的那幾步還要用到。往外丟的仍是回代那個錯。"""
    from aosr.physics import gpu_resident_sweep as resident

    fake, case, kept, first, waits = FakeCuda(), _hand_case(), list["Card"](), LibraryFailure("回代失敗"), list[LibraryFailure]()
    monkeypatch.setattr(resident, "_STRANDED", kept, raising=False)
    fake.install(monkeypatch)
    sweep, original = _loaded(case, 4), fake.broken
    sweep.solve(case.coefficients[0], 40.0)
    started = len(fake.calls)

    def broken(name: str) -> bool:
        failing = original(name)
        if name == "cudss.SOLVE":
            raise first
        if name == "同步" and "cudss.SOLVE" in fake.calls[started:]:
            waits.append(LibraryFailure(f"等第 {len(waits) + 1} 次"))
            raise waits[-1]
        return failing

    monkeypatch.setattr(fake, "broken", broken)
    with pytest.raises(DirectSolveError) as caught:
        sweep.solve(case.coefficients[1], 100.0)
    sweep.close()
    after = fake.calls[started:]
    assert _reasons(caught.value)[-1] is first and any("隔離" in note for note in caught.value.__notes__)
    assert [name for name in after if name == "cudaFree" or name.startswith("放掉")] == [] and fake.misuses == []
    assert 1 < len(waits) < 20 and len(kept) == 1 and fake.queue != [] and fake.live_bytes > 0


@pytest.mark.parametrize("entry", ["配一塊", "照主機配一塊", "寫", "讀", "發射", "要位址", "編核心", "編過的核心再要一次", "建縮約"])
def test_a_card_set_aside_takes_nothing_new(monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    """隔離之後每一個會配、會編、會送件的入口都在動手之前就拒絕：叫了程式庫幾次、佔多少、排了幾件都不變，在途的原樣留著；收尾照舊安靜。"""
    from aosr.physics import gpu_resident_sweep as resident

    monkeypatch.setattr(resident, "_STRANDED", list["Card"]())
    fake, host = FakeCuda(), np.arange(4.0)
    fake.install(monkeypatch)
    card, scope = resident.Card(), resident.Scope()
    card.ready_exact()
    array, made = card.upload(scope, "在途的", host), resident.Contraction(card, _wanted([_block(np.eye(2))], 1), size=2, columns=2)
    _break_waits(monkeypatch, fake, [LibraryFailure("等不到") for _ in range(1000)])  # 每次一個新的：同一個反覆丟，附註會越疊越大
    with pytest.raises(LibraryFailure, match="等不到"):
        card.write(array, host)

    def held() -> tuple[object, ...]:
        return Counter(fake.calls), fake.live_bytes, len(fake.queue), fake.leaks, len(card._live), len(card._lent)

    entries: dict[str, Callable[[], object]] = {
        "配一塊": lambda: card.empty(scope, "新的", np.float64, (2,)), "照主機配一塊": lambda: card.upload(scope, "新的", host),
        "寫": lambda: card.write(array, host), "讀": lambda: card.read(array, host), "發射": lambda: card.run("lower_matrix", 1, 1),
        "要位址": card.places, "編過的核心再要一次": card.ready_exact, "建縮約": made.build,
        "編核心": lambda: card._compiled(card.tools.core, resident._KERNELS, resident._KERNEL_NAMES)}
    before, refused = held(), ""
    try:
        entries[entry]()
    except resident.DeviceError as error:
        refused = str(error)
    assert held() == before and before[1:3] == (host.nbytes, 1) and "隔離" in refused
    for close in (made.close, partial(card.release, scope), card.close):
        close()
    assert held() == before


def test_nothing_is_held_back_once_the_card_has_finished(fake: FakeCuda) -> None:
    """平常：每次搬完，主機那一塊就放手，也沒有欠著沒等的工作。"""
    case = _room("volume")
    with _loaded(case) as sweep:
        sweep.solve_gradient(case.coefficients[0], FREQUENCIES[0], _wanted(_slab_system(case).blocks(), 2))
        card = cast("Card", sweep._card)
        assert (card._lent, card._busy, card._stranded) == ([], False, False)


# ---- 中斷落在任何一條指令前面 ----

# 只排表、核形狀的那幾支，中斷落在裡面沒有東西可漏；``places`` 走哪一條還看位址高低，兩次跑的指令不一樣。
_HARMLESS = frozenset({"_pack", "_check_block", "_row_lengths", "_slice_bounds", "oversized", "_require_strict", "_host_address", "_only_read", "_tools",
                       "Wanted", "_Packed", "Use", "DeviceArray", "SolvedGradient", "CardSolution", "places"})
type Point = tuple[CodeType, int]


def _codes() -> list[CodeType]:
    """``gpu_resident_sweep`` 裡管拿與放的每一支函式（連巢狀的）、公開入口的那三支、換名字的那一支，加上標準庫 ``with`` 的進與出。"""
    from aosr.physics import gpu_resident_sweep as resident

    block = contextlib._GeneratorContextManager
    found = [block.__enter__.__code__, block.__exit__.__code__, DirectSolver.solve.__code__, DirectSolver.close_model.__code__,
             direct_api._OpenModel.close.__code__, inspect.unwrap(named_failure).__code__]
    for name, owner in vars(resident).items():
        if name in _HARMLESS or getattr(owner, "__module__", None) != resident.__name__:
            continue
        for member in vars(owner).values() if inspect.isclass(owner) else (owner,):
            if inspect.isfunction(member) and member.__name__ not in _HARMLESS:
                found.append(inspect.unwrap(member).__code__)
    return found + [inside for code in found for inside in code.co_consts if inspect.iscode(inside)]


class _Press:
    """第 ``turn`` 次要執行 ``at`` 那一條指令之前按一次中斷，之後每次再到那裡都按、共 ``times`` 次；沒給 ``at`` 就只數。``when`` 說現在算不算數。
    用 ``sys.monitoring``，不用 ``sys.settrace``：那一個以行為單位，看不到「拿到了、還沒記下」中間那一條。剛進函式那一條（``RESUME``）它當成另一種事件。
    盯著的時候不准自動回收垃圾：上一輪被打斷的 ``with`` 要等回收才跑收尾，剛好落在這一輪，中斷就按到它身上去了。"""

    def __init__(self, at: Point | None = None, turn: int = 1, when: Callable[[], bool] = lambda: True, times: int = 1) -> None:
        self._at, self._turn, self._when, self._times = at, turn, when, times
        self.hits, self.error, self.pressed = Counter[Point](), KeyboardInterrupt("按一次"), 0

    @property
    def where(self) -> str:
        return "沒有按" if self._at is None else f"{self._at[0].co_qualname} 第 {self._at[1]} 位、第 {self._turn} 次"

    def _before(self, code: CodeType, offset: int) -> None:
        if self.pressed == self._times or not self._when():
            return
        self.hits[code, offset] += 1
        if (code, offset) == self._at and self.hits[code, offset] >= self._turn:
            self.pressed += 1
            raise self.error

    def __enter__(self) -> _Press:
        gc.disable()
        watch = sys.monitoring
        watch.use_tool_id(4, "test_gpu_adjoint_contraction")
        for event in (watch.events.INSTRUCTION, watch.events.PY_START):
            watch.register_callback(4, event, self._before)
        self._codes = _codes() if self._at is None else [self._at[0]]
        for code in self._codes:
            watch.set_local_events(4, code, watch.events.INSTRUCTION | watch.events.PY_START)
        return self

    def __exit__(self, *exc_info: object) -> None:
        for code in self._codes:
            sys.monitoring.set_local_events(4, code, 0)
        for event in (sys.monitoring.events.INSTRUCTION, sys.monitoring.events.PY_START):
            sys.monitoring.register_callback(4, event, None)
        sys.monitoring.free_tool_id(4)
        gc.enable()


type Steps = tuple[Callable[[], object], Callable[[], object]]


def _one_contraction(_: FakeCuda) -> Steps:
    """（做什麼, 之後再收一次）：在開好的卡上建一份縮約、收掉，再收掉那張卡。"""
    from aosr.physics.gpu_resident_sweep import Card, Contraction

    card = Card()
    made = Contraction(card, _wanted([_block(np.eye(2))], 1), size=2, columns=2)
    left = [card.close, made.close]

    def close() -> None:
        while left:  # 好好收完的才劃掉：收到一半被打斷的，再收一次
            left[-1]()
            left.pop()

    def go() -> None:
        made.build()
        close()

    return go, close


def _whole_sweep(_: FakeCuda) -> Steps:
    """整場的拿與放，只差沒有解題：開卡、固定模型、4 欄、縮約、換一組、換成 2 欄、收掉。"""
    case = _hand_case()
    sweep, blocks, columns = _sweep(case), _slab_system(case).blocks(), [*case.loads, *case.samples.astype(np.complex128)]

    def go() -> None:
        with sweep:
            sweep.load(columns, names=list("甲乙丙丁"))
            sweep._contracting(_wanted(blocks[1:2], 2))
            sweep._contracting(_wanted(blocks[:1], 2))
            sweep.load(columns[:2], names=list("甲乙"))
            sweep._ready()

    return go, sweep.close


def _press_during(monkeypatch: pytest.MonkeyPatch, life: Callable[[FakeCuda], Steps], press: _Press) -> BaseException | None:
    """跑一場、按一次、再收一次：不管按在哪裡，卡上都不剩，配幾塊就剛好放幾次。回往外丟的那一個。"""
    with monkeypatch.context() as patched:
        fake, caught = FakeCuda(), None
        fake.install(patched)
        go, close = life(fake)
        try:
            with press:  # 放進產生器裡跑：按在收錯的那幾條上會弄亂「正在處理哪個錯」那一格；產生器自己有一格，亂不到下一場與考卷的回報
                next(go() for _ in "一")
        except BaseException as error:
            caught = error
        close()
    assert (fake.leaks, fake.misuses, fake.live_bytes) == ([], [], 0), press.where
    assert fake.calls.count("cudaFree") == fake.calls.count("cudaMalloc"), press.where
    return caught


def _points(hits: Counter[Point]) -> list[Point]:
    """跑過的指令裡，只挑直譯器真的會去看有沒有按中斷的那幾種：剛進函式、迴圈回頭、剛叫完一支。"""
    checked = {code: {step.offset for step in dis.get_instructions(code) if step.opname in ("RESUME", "JUMP_BACKWARD")} | {
        after.offset for before, after in pairwise(dis.get_instructions(code)) if before.opname in ("CALL", "CALL_FUNCTION_EX")} for code, _ in hits}
    return [(code, offset) for code, offset in hits if offset in checked[code]]


@pytest.mark.parametrize("last", [False, True], ids=["第一次跑到", "最後一次跑到"])
@pytest.mark.parametrize(("life", "every"), [(_one_contraction, True), (_whole_sweep, False)], ids=["一份縮約的每一條指令", "整場每個會查中斷的位置"])
def test_an_interruption_before_any_instruction_loses_nothing(monkeypatch: pytest.MonkeyPatch, life: Callable[[FakeCuda], Steps], every: bool,
                                                              last: bool) -> None:
    """中斷不管落在哪一條指令前面：往外丟的就是它，沒有一塊拿了沒記、也沒有一塊放兩次。"""
    _clean(monkeypatch)  # 假卡第一次用到核心才編，那一場會多走幾步標準庫；先編好，之後每一場走的才一樣
    clean = _Press()
    assert _press_during(monkeypatch, life, clean) is None
    points = list(clean.hits) if every else _points(clean.hits)
    assert len(points) > 200
    for at in points:
        press = _Press(at, clean.hits[at] if last else 1)
        assert _press_during(monkeypatch, life, press) is press.error and press.pressed, press.where


def test_an_interruption_between_getting_a_block_and_writing_it_down_loses_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一塊顯存配到手、到下一次叫程式庫之前，每一條指令各按一次；而且真的按到了「卡配了、產品還沒記」與「記了、還沒交回去」兩種時候。"""
    playing, known = list[FakeCuda](), list[int]()

    def life(fake: FakeCuda) -> Steps:
        playing.append(fake)
        return _one_contraction(fake)

    def between() -> bool:
        known.append(sum(len(card._live) for card in cards))
        return playing[-1].calls[-1:] == ["cudaMalloc"] and playing[-1].calls.count("cudaMalloc") == 1

    from aosr.physics.gpu_resident_sweep import Card

    cards, opened = list[Card](), Card.__init__

    def opening(this: Card) -> None:
        opened(this)
        cards[:] = [this]

    _clean(monkeypatch)
    monkeypatch.setattr(Card, "__init__", opening)
    clean, observed = _Press(when=between), set[int]()
    assert _press_during(monkeypatch, life, clean) is None
    for at in clean.hits:
        press = _Press(at, when=between)
        assert _press_during(monkeypatch, life, press) is press.error and press.pressed, press.where
        observed.add(known[-1])  # 按下去的那一刻產品自己記了幾塊；卡上那時候剛好是一塊
    assert len(clean.hits) > 30 and observed == {0, 1}


# 收尾的那幾支只有這幾條留不住原本的錯：``_given_back`` 剛接到它、還沒記下它是誰；收完了、正把它原樣丟出去。直譯器在這幾條上不會去看有沒有按中斷。
_EDGES = ("PUSH_EXC_INFO", "LOAD_GLOBAL", "CHECK_EXC_MATCH", "POP_JUMP_IF_FALSE", "STORE_FAST", "NOP",
          "LOAD_FAST", "RAISE_VARARGS", "LOAD_CONST", "STORE_FAST", "DELETE_FAST", "RERAISE", "COPY", "POP_EXCEPT", "RERAISE")
# 還沒開始收尾、錯還在換成公開的名字（點名頻率、「顯卡不能用」）的那幾支也留不住。後面是其中真的會查中斷的有幾條：已知的洞，釘住不准變多。
_NAMING = {"_GeneratorContextManager.__exit__": 2, "ResidentSweep.solve_gradient.<locals>.work": 0}
_FAILURES = {
    "縮約算到一半": ("merge_pieces", None, DirectSolveError, {"named_failure": 2}),
    "縮約算到一半，求解器又放不掉": ("merge_pieces", "放掉cuDSS", DirectSolveError, {"named_failure": 2}),
    "編縮約的核心": ("compile", None, BackendUnavailable, {"named_failure": 1, "ResidentSweep._contracting": 2}),
    "搬縮約的表": ("同步", None, BackendUnavailable, {"named_failure": 1, "ResidentSweep._contracting": 2})}


def _replacing(first: BaseException, clean: _Press, run: Callable[[_Press], BaseException | None],
               when: Callable[[], bool], times: int = 1) -> tuple[dict[str, int], tuple[str, ...]]:
    """出事之後跑過的每一條指令，第一次與最後一次跑到時各按一次（寫附註的 ``_put_away`` 每一次都按）：最外層要仍是原本那個錯（型別、整句、根因），中斷附註至少一次、不多於按的次數，放不掉的最多一次。
    回做不到的是哪幾支、各有幾條真的會查中斷，與 ``_given_back`` 裡做不到的是哪幾條。"""
    replaced, checked = set[Point](), _points(clean.hits)
    for at, turns in clean.hits.items():
        for press in [_Press(at, turn, when, times) for turn in (range(1, turns + 1) if at[0].co_qualname == "_put_away" else {1, turns})]:
            caught = run(press)
            assert press.pressed and caught is not None, press.where
            notes = "".join(note for error in _reasons(caught) for note in getattr(error, "__notes__", ()))
            if list(map(repr, _reasons(caught))) != list(map(repr, _reasons(first))) or not 1 <= notes.count("按一次") <= press.pressed or notes.count("放不掉 cuDSS") > 1:
                replaced.add(at)
    counts = {code.co_qualname: sum((code, offset) in checked for other, offset in replaced if other is code) for code, _ in replaced}
    edges = [step.opname for code in {code for code, _ in replaced if code.co_qualname == "_given_back"} for step in dis.get_instructions(code)
             if (code, step.offset) in replaced]
    return counts, tuple(edges)


def test_an_interruption_during_the_cleanup_never_loses_the_first_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """建到一半等卡失敗，收拾的時候在每一條指令前各按一次：一樣都不漏，往外丟的仍是等卡那個錯。"""
    playing = list[FakeCuda]()

    def life(fake: FakeCuda) -> Steps:
        steps = _one_contraction(fake)
        fake.fail_at = len(fake.calls) + 21  # 編核心三次，之後每一塊是配、搬、等：剛好是第六塊的等
        playing.append(fake)
        return steps

    def failed() -> bool:
        return len(playing[-1].calls) >= cast(int, playing[-1].fail_at)

    _clean(monkeypatch)
    clean = _Press(when=failed)
    first = _press_during(monkeypatch, life, clean)
    assert first is not None and "同步 失敗" in str(first) and not getattr(first, "__notes__", ()) and len(clean.hits) > 200
    assert _replacing(first, clean, lambda press: _press_during(monkeypatch, life, press), failed) == ({"_given_back": 0}, _EDGES)
    # 同一個位置連按兩次：會查中斷的只剩 ``_put_away`` 剛進去那兩條留不住，第一次按掉外面那一層，第二次又按在還沒有人接的地方。
    assert _replacing(first, clean, lambda press: _press_during(monkeypatch, life, press), failed, 2) == ({"_given_back": 0, "_put_away": 2}, _EDGES)


@pytest.mark.parametrize("where", _FAILURES)
def test_an_interruption_during_the_cleanup_never_replaces_the_public_error(monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """同一件事從公開入口看：``DirectSolver.solve`` 往外丟的仍是點名 40.0 Hz 的那個錯。最後兩種先在裡面收過一次，才換成公開的名字。"""
    case, playing, (name, stuck, kind, naming) = _hand_case(), list[FakeCuda](), _FAILURES[where]

    def life(fake: FakeCuda) -> Steps:
        solver = DirectSolver()
        asked = _request(case, solver.open_model(case.fixed), need=True, backend=_formal())
        fake.fail_at, fake.fail_on = turn, stuck if turn else None
        playing.append(fake)
        return lambda: solver.solve(asked), solver.close

    def failed() -> bool:
        return len(playing[-1].calls) >= turn

    turn = 0
    assert _press_during(monkeypatch, life, _Press()) is None
    calls = playing[0].calls
    compiled = len(calls) - calls[::-1].index("compile")
    turn = compiled if name == "compile" else calls.index(name, compiled) + 1
    clean = _Press(when=failed)
    first = _press_during(monkeypatch, life, clean)
    assert isinstance(first, kind) and "40.0 Hz" in str(first) and isinstance(_reasons(first)[-1], LibraryFailure)
    assert len(getattr(first, "__notes__", ())) == (stuck is not None)
    assert _replacing(first, clean, lambda press: _press_during(monkeypatch, life, press), failed) == (_NAMING | naming | {"_given_back": 0}, _EDGES)
    assert clean.hits[contextlib._GeneratorContextManager.__exit__.__code__, 0] == 1  # 整條路只剩換名字那一個 with；收尾的都不是
