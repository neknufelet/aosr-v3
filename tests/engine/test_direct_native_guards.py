"""#2208 GPU-M1：進 scipy 底層那兩支乘法之前，形狀、型別、位置與記憶體重疊全部先核完。

底層自己不核：長短差一點就讀寫到別人的記憶體，輸入跟輸出是同一塊就默默算成零。每一個壞輸入都要三件事一起成立——報錯、底層一次都
沒叫到、原本的內容一個位元沒動。底層換成只記帳的替身，壞輸入就算漏過去也不會真的寫壞記憶體。
"""
from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import _sparsetools, csc_matrix, csr_array, csr_matrix

from aosr.physics import direct_api, fem_slabs
from aosr.physics.fem_adjoint import DirectContractError
from aosr.physics.fem_slabs import ColumnSweep, CoefficientKind, ReusedSystem, SlabSystem
from tests.engine._old_job_case import Record
from tests.engine.test_fem_adjoint import FREQUENCIES, StrictFactor, _factory, _gpu, _room, _slab_system
from tests.engine.test_fem_adjoint import clean_process as clean_process

type Array = NDArray[np.generic]
type Complex = NDArray[np.complex128]
type Matrix = csr_matrix[np.complex128]


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """底層的兩支乘法都換成只記帳、不做事的替身。"""
    ledger = Mock()
    monkeypatch.setattr(_sparsetools, "csr_matvecs", ledger.csr_matvecs)
    monkeypatch.setattr(_sparsetools, "csc_matvec", ledger.csc_matvec)
    return ledger


def _whole(array: Array) -> Array:
    """切片底下的那一整塊：寫到切片外面也看得到。"""
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def _refused(native: Mock, call: Callable[[], object], arrays: list[Array], words: str | None = None) -> None:
    before = [_whole(array).tobytes() for array in arrays]
    with pytest.raises(DirectContractError, match=words) as refused:  # 是我們自己先擋的，不是寫到一半由別人報錯
        call()
    assert isinstance(refused.value, ValueError) and native.mock_calls == [] and [_whole(array).tobytes() for array in arrays] == before


# ---- 矩陣乘很多欄 ----

def _numbers(*shape: int) -> Complex:
    return np.asarray((np.arange(1, np.prod(shape) + 1) * (1.0 - 0.5j)).reshape(shape), dtype=np.complex128)


def _matrix(rows: int = 3, columns: int = 4, **parts: Array) -> Matrix:
    """列數跟欄數不同（拿錯一個就看得出來）、中間有一整列是空的；``parts`` 直接換掉其中一塊陣列。"""
    dense = _numbers(rows, columns)
    dense[1] = 0
    made = csr_matrix(dense)
    for name, array in parts.items():
        setattr(made, name, array)
    return made


def _index(*values: int, kind: type[np.generic] = np.int32) -> Array:
    return np.asarray(values, dtype=kind)


def _spread(array: Array) -> Array:
    """同樣的值、同樣的形狀，但是隔一格放一個。"""
    wide = np.zeros((*array.shape[:-1], 2 * array.shape[-1]), dtype=array.dtype)
    wide[..., ::2] = array
    return wide[..., ::2]


def _locked(array: Complex) -> Complex:
    array.flags.writeable = False
    return array


def _shared(part: str) -> tuple[Matrix, Complex, Complex]:
    """輸出就住在矩陣自己的某一塊裡。"""
    room, made = np.zeros(64, dtype=np.complex128), _matrix()
    held = getattr(made, part)
    inside = room.view(held.dtype)[:held.size]
    inside[:] = held
    setattr(made, part, inside)
    return made, _numbers(4, 2), room[:6].reshape(3, 2)


def _overlapping(shift: int) -> tuple[Matrix, Complex, Complex]:
    """輸入與輸出是同一塊，或只疊到一部分。"""
    room = _numbers(20)
    return _matrix(3, 3), room[:6].reshape(3, 2), room[shift:shift + 6].reshape(3, 2)


OUT = (3, 2)
BAD_PRODUCTS: dict[str, Callable[[], tuple[object, object, object]]] = {
    # 審查報告的那幾種
    "short_out": lambda: (_matrix(), _numbers(4, 2), _numbers(3, 2)[:2]),
    "short_x": lambda: (_matrix(), _numbers(4, 2)[:3], _numbers(*OUT)),
    "wrong_width": lambda: (_matrix(), _numbers(4, 2), _numbers(3, 1)),
    "alias": lambda: _overlapping(0),
    "3D": lambda: (_matrix(), _numbers(4, 2, 1), _numbers(*OUT)),
    "1D": lambda: (_matrix(), _numbers(4), _numbers(*OUT)),
    "C64": lambda: (_matrix(), _numbers(4, 2).astype(np.complex64), _numbers(*OUT)),
    "bad_out_type": lambda: (_matrix(), _numbers(4, 2), _numbers(*OUT).astype(np.complex64)),
    "F": lambda: (_matrix(), np.asfortranarray(_numbers(4, 2)), _numbers(*OUT)),
    "CSC": lambda: (csc_matrix(_matrix()), _numbers(4, 2), _numbers(*OUT)),
    "float_A": lambda: (csr_matrix(np.arange(12.0).reshape(3, 4)), _numbers(4, 2), _numbers(*OUT)),
    "stride": lambda: (_matrix(), _spread(_numbers(4, 2)), _numbers(*OUT)),
    # 同一類的其他寫法
    "結果是跨步切片": lambda: (_matrix(), _numbers(4, 2), _spread(_numbers(*OUT))),
    "結果是一欄一欄放": lambda: (_matrix(), _numbers(4, 2), np.asfortranarray(_numbers(*OUT))),
    "結果三維": lambda: (_matrix(), _numbers(4, 2), _numbers(3, 2, 1)),
    "結果一維": lambda: (_matrix(), _numbers(4, 1), _numbers(3)),
    "結果多一列": lambda: (_matrix(), _numbers(4, 2), _numbers(4, 2)),
    "結果不可寫": lambda: (_matrix(), _numbers(4, 2), _locked(_numbers(*OUT))),
    "輸入多一列": lambda: (_matrix(), _numbers(5, 2), _numbers(*OUT)),
    "輸入是實數": lambda: (_matrix(), np.ones((4, 2)), _numbers(*OUT)),
    "輸入不是陣列": lambda: (_matrix(), _numbers(4, 2).tolist(), _numbers(*OUT)),
    "只疊到一格": lambda: _overlapping(5),
    "結果住在矩陣數值裡": lambda: _shared("data"),
    "結果住在欄號裡": lambda: _shared("indices"),
    "結果住在段界裡": lambda: _shared("indptr"),
    "矩陣是一般陣列": lambda: (_matrix().toarray(), _numbers(4, 2), _numbers(*OUT)),
    "矩陣是新式稀疏陣列": lambda: (csr_array(_matrix()), _numbers(4, 2), _numbers(*OUT)),
    "矩陣單精度": lambda: (_matrix().astype(np.complex64), _numbers(4, 2), _numbers(*OUT)),
}
# 3×4、第二列是空的：段界是 0 4 4 8，欄號是 0 1 2 3 兩次。
BAD_PLACES: dict[str, Callable[[], Matrix]] = {
    "段界少一格": lambda: _matrix(indptr=_index(0, 4, 8)),
    "段界多一格": lambda: _matrix(indptr=_index(0, 4, 4, 8, 8)),
    "段界不從零起": lambda: _matrix(indptr=_index(1, 4, 4, 8)),
    "段界超過總數": lambda: _matrix(indptr=_index(0, 4, 4, 9)),
    "段界不到總數": lambda: _matrix(indptr=_index(0, 4, 4, 7)),
    "段界倒退": lambda: _matrix(indptr=_index(0, 5, 4, 8)),
    "段界中間衝出去": lambda: _matrix(indptr=_index(0, 4, 99, 8)),
    "段界二維": lambda: _matrix(indptr=_index(0, 4, 4, 8).reshape(4, 1)),
    "段界跨步": lambda: _matrix(indptr=_spread(_index(0, 4, 4, 8))),
    "欄號是負的": lambda: _matrix(indices=_index(0, 1, 2, -1, 0, 1, 2, 3)),
    "欄號超出": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 4)),
    "欄號少一格": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2)),
    "欄號多一格": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 3, 3)),
    "欄號二維": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 3).reshape(8, 1)),
    "欄號跨步": lambda: _matrix(indices=_spread(_index(0, 1, 2, 3, 0, 1, 2, 3))),
    "欄號與段界不同型": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 3, kind=np.int64)),
    "兩塊都是十六位元": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 3, kind=np.int16), indptr=_index(0, 4, 4, 8, kind=np.int16)),
    "兩塊都是小數": lambda: _matrix(indices=_index(0, 1, 2, 3, 0, 1, 2, 3, kind=np.float64), indptr=_index(0, 4, 4, 8, kind=np.float64)),
    "數值少一格": lambda: _matrix(data=_numbers(7)),
    "數值多一格": lambda: _matrix(data=_numbers(9)),
    "數值二維": lambda: _matrix(data=_numbers(8, 1)),
    "數值跨步": lambda: _matrix(data=_spread(_numbers(8))),
}


def _arrays(*items: object) -> list[Array]:
    """這一題碰得到的每一塊記憶體。"""
    found = [item for item in items if isinstance(item, np.ndarray)]
    for item in items:
        if isinstance(item, (csr_matrix, csc_matrix, csr_array)):
            found += [item.data, item.indices, item.indptr]
    return found


@pytest.mark.parametrize("name", list(BAD_PRODUCTS))
def test_a_malformed_product_is_refused_before_anything_is_written(native: Mock, name: str) -> None:
    system, vectors, out = BAD_PRODUCTS[name]()
    _refused(native, lambda: fem_slabs.multiply_into(cast(Matrix, system), cast(Complex, vectors), cast(Complex, out)), _arrays(system, vectors, out))


@pytest.mark.parametrize("name", list(BAD_PLACES))
def test_a_matrix_whose_places_lead_outside_is_refused(native: Mock, name: str) -> None:
    system, vectors, out = BAD_PLACES[name](), _numbers(4, 2), _numbers(*OUT)
    _refused(native, lambda: fem_slabs.multiply_into(system, vectors, out), _arrays(system, vectors, out))


@pytest.mark.parametrize("kind", [np.int32, np.int64])
@pytest.mark.parametrize("columns", [1, 2, 9])
def test_every_well_formed_product_still_goes_through(kind: type[np.generic], columns: int) -> None:
    """兩種整數、單欄（一欄一欄放跟一列一列放是同一件事）與多欄、輸入唯讀都收，答案逐位同 scipy 的 ``@``。"""
    system = _matrix()
    system.indices, system.indptr = system.indices.astype(kind), system.indptr.astype(kind)
    orders: list[Callable[[Complex], Complex]] = [np.ascontiguousarray, np.asfortranarray] if columns == 1 else [np.ascontiguousarray]
    for order in orders:
        vectors, out = _locked(order(_numbers(4, columns))), order(np.full((3, columns), np.nan, dtype=np.complex128))
        fem_slabs.multiply_into(system, vectors, out)
        assert out.tobytes() == np.asarray(system @ vectors).tobytes() and np.all(out[1] == 0) and np.all(out[0] != 0)


# ---- 組裝：係數 × 固定矩陣的疊表 ----

def _parts(**changed: object) -> Record:
    """2×2、三個非零格、兩個係數；``changed`` 換掉其中幾塊。"""
    return {"indptr": _index(0, 2, 3), "indices": _index(0, 1, 1), "stiffness": np.array([2.0, 3.0, 4.0]), "mass": np.ones(3),
            "basis_offsets": _index(0, 2, 4, kind=np.int64), "basis_slots": _index(0, 2, 1, 2), "basis_values": np.array([1.0, 2.0, 3.0, 4.0]),
            "kinds": [CoefficientKind.STIFFNESS] * 2, "sound_speed_m_s": 343.0, "density_kg_m3": 1.2} | changed


def _slabs(**changed: object) -> SlabSystem:
    return SlabSystem(**_parts(**changed))  # type: ignore[arg-type]  # expires=2027-12-31 reason=逐格換成壞的


GOOD = np.array([2.0 - 1.0j, 0.5 + 3.0j])
BAD_COEFFICIENTS: dict[str, Callable[[], object]] = {
    "(2,1) 會攤成 (2,2)": lambda: np.full((2, 1), 2 + 0j), "(1,2)": lambda: GOOD.reshape(1, 2).copy(), "只有一個會攤成兩個": lambda: GOOD[:1].copy(),
    "多一個": lambda: _numbers(3), "沒有軸": lambda: np.asarray(2 + 1j), "不是陣列": GOOD.tolist, "單精度": lambda: GOOD.astype(np.complex64),
    "實數": lambda: GOOD.real.copy(),
}


@pytest.mark.parametrize("name", list(BAD_COEFFICIENTS))
def test_coefficients_that_would_broadcast_are_refused_before_assembly(native: Mock, name: str) -> None:
    """係數只收剛好一排 [係數]：三個入口都在寫第一格之前擋下，重用的那張矩陣留著上一頻的數值。"""
    slabs, bad = _slabs(), cast(Complex, BAD_COEFFICIENTS[name]())
    reused, scratch = ReusedSystem(slabs), np.full(3, 7.0)
    kept = reused.at(GOOD, 50.0)
    kept.data[:] = _numbers(3)
    native.reset_mock()
    arrays = _arrays(kept, scratch, reused._scratch)
    for call in (lambda: slabs.system(bad, 50.0), lambda: reused.at(bad, 50.0), lambda: slabs.fill(kept, scratch, bad, 50.0)):
        _refused(native, call, arrays, "係數要是")


def _wide_offsets(count: int) -> NDArray[np.float64]:
    return np.arange(1.0, count + 1.0)


BAD_SCRATCH: dict[str, Callable[[], Array]] = {
    "少一格": lambda: _wide_offsets(2), "多一格": lambda: _wide_offsets(4), "只有一格": lambda: _wide_offsets(1), "二維": lambda: _wide_offsets(3).reshape(3, 1),
    "單精度": lambda: _wide_offsets(3).astype(np.float32), "複數": lambda: _numbers(3), "跨步": lambda: _spread(_wide_offsets(3)),
    "不可寫": lambda: _wide_offsets(3),
}


@pytest.mark.parametrize("name", list(BAD_SCRATCH))
def test_a_malformed_scratch_is_refused_before_assembly(native: Mock, name: str) -> None:
    slabs, scratch, matrix = _slabs(), cast("NDArray[np.float64]", BAD_SCRATCH[name]()), _slabs().blank()
    scratch.flags.writeable = name != "不可寫"
    matrix.data[:] = _numbers(3)
    _refused(native, lambda: slabs.fill(matrix, scratch, GOOD, 50.0), _arrays(matrix, scratch), "暫存")
    _refused(native, lambda: slabs._weighted(np.ones(2), scratch), [scratch], "暫存")


def _moved_in(holder: object, name: str, shelf: Array) -> None:
    """把 ``holder`` 的那一塊搬進 ``shelf`` 的開頭：內容一樣，只是跟別人住同一塊記憶體。"""
    held = getattr(holder, name)
    inside = shelf.view(held.dtype)[:held.size]
    inside[:] = held
    setattr(holder, name, inside)


# 填一頻的時候還要讀的每一塊：組裝器自己留的五塊（正常拿不到，這裡硬換）、矩陣自己的位置、這一頻的係數。
STILL_READ = ["剛度", "質量", "疊表數值", "疊表位置", "疊表段界", "矩陣欄號", "矩陣段界", "係數"]


@pytest.mark.parametrize("written", ["矩陣的數值", "暫存"])
@pytest.mark.parametrize("source", STILL_READ)
def test_an_output_inside_anything_still_needed_is_refused(native: Mock, source: str, written: str) -> None:
    """兩塊要寫的都不准疊到任何一塊還要讀的：寫第一格就把還沒讀的輸入、甚至已經核過的位置蓋掉。"""
    slabs, shelf, coefficients = _slabs(), np.zeros(8, dtype=np.complex128), GOOD.copy()
    matrix, scratch = slabs.blank(), np.full(3, 7.0)
    matrix.data[:] = 5.0
    holders: dict[str, tuple[object, str]] = {
        "剛度": (slabs, "_stiffness"), "質量": (slabs, "_mass"), "疊表數值": (slabs._table, "data"), "疊表位置": (slabs._table, "indices"),
        "疊表段界": (slabs._table, "indptr"), "矩陣欄號": (matrix, "indices"), "矩陣段界": (matrix, "indptr")}
    if source == "係數":
        coefficients = shelf[:2]
        coefficients[:] = GOOD
    else:
        _moved_in(*holders[source], shelf)
    if written == "矩陣的數值":
        matrix.data = shelf[:3]
    else:
        scratch = shelf.view(np.float64)[:3]
    _refused(native, lambda: slabs.fill(matrix, scratch, coefficients, 50.0), [*_arrays(matrix, scratch, coefficients), shelf], f"^{written}.*同一塊記憶體")


@pytest.mark.parametrize("first", [0, 1, 5], ids=["開頭", "中間", "只疊到最後一格"])
def test_the_two_outputs_may_not_share_memory(native: Mock, first: int) -> None:
    """暫存住在矩陣數值裡面：第一步把暫存抄進矩陣，抄到一半自己就變了。"""
    slabs, shelf = _slabs(), _numbers(5)
    matrix = slabs.blank()
    matrix.data = shelf[:3]
    _refused(native, lambda: slabs.fill(matrix, shelf.view(np.float64)[first:first + 3], GOOD, 50.0), [shelf], "同一塊記憶體")


def test_a_scratch_inside_the_inputs_is_refused(native: Mock) -> None:
    """只疊到一部分也拒：暫存住在係數的後半；單獨乘疊表的那一步，暫存住在倍率或疊表裡面也一樣。"""
    slabs, room = _slabs(), _numbers(3)
    matrix, inside = slabs.blank(), room.view(np.float64)[2:5]
    _refused(native, lambda: slabs.fill(matrix, inside, room[:2], 50.0), _arrays(matrix, room), "同一塊記憶體")
    weights, shelf = np.ones(4), np.zeros(8)
    _refused(native, lambda: slabs._weighted(weights[:2], weights[1:4]), [weights], "同一塊記憶體")
    for part in ("data", "indices", "indptr"):
        slabs = _slabs()
        _moved_in(slabs._table, part, shelf)
        _refused(native, lambda s=slabs: s._weighted(np.ones(2), shelf[:3]), [shelf], "同一塊記憶體")  # type: ignore[misc]  # expires=2027-12-31 reason=迴圈變數要當場綁住


@pytest.mark.parametrize("weights", [np.ones((2, 1)), np.ones(3), np.ones(1), np.ones(2, dtype=np.float32), np.ones(4)[::2], np.ones(2, dtype=np.complex128)],
                         ids=["二維", "多一個", "少一個", "單精度", "跨步", "複數"])
def test_malformed_weights_never_reach_the_table(native: Mock, weights: NDArray[np.float64]) -> None:
    out = np.full(3, 7.0)
    _refused(native, lambda: _slabs()._weighted(weights, out), [weights, out], "倍率")


@pytest.mark.parametrize("part", ["data 少一格", "data 單精度", "data 不可寫", "不是 CSR"])
def test_a_matrix_that_is_not_ours_to_fill_is_refused(native: Mock, part: str) -> None:
    slabs, scratch = _slabs(), np.full(3, 7.0)
    matrix = slabs.blank()
    if part == "不是 CSR":
        matrix = cast(Matrix, csc_matrix(matrix))
    else:
        setattr(matrix, "data", {"data 少一格": _numbers(2), "data 單精度": _numbers(3).astype(np.complex64), "data 不可寫": _locked(_numbers(3))}[part])
    _refused(native, lambda: slabs.fill(matrix, scratch, GOOD, 50.0), _arrays(matrix, scratch), "矩陣")


BAD_PARTS: dict[str, Record] = {
    "段界是小數": {"indptr": np.array([0.0, 2.0, 3.0])}, "段界二維": {"indptr": _index(0, 2, 3).reshape(3, 1)}, "段界跨步": {"indptr": _spread(_index(0, 2, 3))},
    "段界不從零起": {"indptr": _index(1, 2, 3)}, "段界不到總數": {"indptr": _index(0, 2, 2)}, "段界倒退": {"indptr": _index(0, 4, 3)},
    "段界空的": {"indptr": _index()}, "欄號是負的": {"indices": _index(0, -1, 1)}, "欄號超出": {"indices": _index(0, 1, 2)},
    "欄號少一格": {"indices": _index(0, 1)}, "欄號跨步": {"indices": _spread(_index(0, 1, 1))}, "欄號是小數": {"indices": np.array([0.0, 1.0, 1.0])},
    "剛度少一格": {"stiffness": np.ones(1)}, "剛度單精度": {"stiffness": np.ones(3, dtype=np.float32)}, "質量少一格": {"mass": np.ones(1)},
    "疊表段界比係數少": {"basis_offsets": _index(0, 4, kind=np.int64)}, "疊表段界比係數多": {"basis_offsets": _index(0, 2, 4, 4, kind=np.int64)},
    "疊表段界不從零起": {"basis_offsets": _index(1, 2, 4, kind=np.int64)}, "疊表段界超過總數": {"basis_offsets": _index(0, 2, 5, kind=np.int64)},
    "疊表段界不到總數": {"basis_offsets": _index(0, 2, 3, kind=np.int64)}, "疊表段界倒退": {"basis_offsets": _index(0, 5, 4, kind=np.int64)},
    "疊表段界跨步": {"basis_offsets": _spread(_index(0, 2, 4, kind=np.int64))}, "疊表段界是小數": {"basis_offsets": np.array([0.0, 2.0, 4.0])},
    "疊表位置是負的": {"basis_slots": _index(0, 2, -1, 2)}, "疊表位置超出": {"basis_slots": _index(0, 2, 1, 3)}, "疊表位置少一格": {"basis_slots": _index(0, 2, 1)},
    "疊表位置跨步": {"basis_slots": _spread(_index(0, 2, 1, 2))}, "疊表位置是小數": {"basis_slots": np.array([0.0, 2.0, 1.0, 2.0])},
    "疊表數值少一格": {"basis_values": np.ones(3)}, "疊表數值單精度": {"basis_values": np.ones(4, dtype=np.float32)},
    "疊表數值跨步": {"basis_values": np.ones(8)[::2]}, "疊表數值二維": {"basis_values": np.ones((4, 1))},
}


@pytest.mark.parametrize("name", list(BAD_PARTS))
def test_a_malformed_model_is_refused_when_it_is_built(name: str) -> None:
    with pytest.raises(DirectContractError):
        _slabs(**BAD_PARTS[name])


def test_the_table_cannot_be_changed_behind_the_check() -> None:
    """位置只在建立時核一次，所以交來的陣列事後再改也不准影響底層：可寫的另存一份，本來就不可寫的不多佔記憶體。"""
    parts = {"basis_offsets": _index(0, 2, 4, kind=np.int64), "basis_slots": _index(0, 2, 1, 2), "basis_values": np.array([1.0, 2.0, 3.0, 4.0])}
    slabs, expected = _slabs(**parts), _slabs().system(GOOD, 50.0).data.tobytes()
    table = slabs._table
    for array in parts.values():  # 先看有沒有共用，再真的改、真的叫底層：共用著就去叫，壞的是這個行程自己的記憶體
        assert not any(np.shares_memory(array, held) for held in (table.data, table.indices, table.indptr))
        array[:] = 99
    assert slabs.system(GOOD, 50.0).data.tobytes() == expected
    fixed = _room("volume").fixed
    held = direct_api.slab_system(fixed)._table
    assert np.shares_memory(held.data, fixed.basis_values) and np.shares_memory(held.indices, fixed.basis_slots)


HANDED_IN = ["indptr", "indices", "stiffness", "mass", "basis_offsets", "basis_slots", "basis_values"]


def _lent(good: Array, style: str) -> tuple[Array, Array]:
    """（外面還改得動的那一把, 交給組裝器的陣列）。除了第一種，交出去的那一把自己都是「不可寫」。"""
    if style == "本來就可寫":
        return good, good
    if style == "唯讀檢視，母陣列可寫":
        owner, given = good, good.view()
    elif style == "自己的記憶體，先前開過可寫檢視":
        owner, given = good.view(), good
    else:
        raw = bytearray(good.tobytes())
        owner, given = np.frombuffer(raw, dtype=good.dtype), np.frombuffer(raw, dtype=good.dtype)
    given.flags.writeable = False
    return owner, given


def _made_of(native: Mock, slabs: SlabSystem) -> list[bytes]:
    """組裝與導數讀到的全部內容：交給底層的每一塊、填出來的矩陣、每個係數的小矩陣。"""
    native.reset_mock()
    system = slabs.system(GOOD, 50.0)
    handed = [cast(Array, given).tobytes() for call in native.csc_matvec.call_args_list for given in call.args[2:6]]
    assert handed
    blocks = [array for block in slabs.blocks() for array in (block.nodes, block.matrix.data, block.matrix.indices, block.matrix.indptr)]
    return handed + [array.tobytes() for array in (system.data, system.indices, system.indptr, *blocks)]


@pytest.mark.parametrize("style", ["本來就可寫", "唯讀檢視，母陣列可寫", "自己的記憶體，先前開過可寫檢視", "底下是可寫的位元組"])
@pytest.mark.parametrize("part", HANDED_IN)
def test_nothing_handed_in_can_be_changed_afterwards(native: Mock, part: str, style: str) -> None:
    """「不可寫」只管那一把檢視，底下那一塊可能還有人寫得到。建完再改，交給底層的位置、組出來的矩陣與導數都還是建立當下那一份。"""
    lent = {name: _lent(cast(Array, _parts()[name]).copy(), style) for name in HANDED_IN}  # 七塊都用同一種方式交
    slabs, (owner, given) = _slabs(**{name: pair[1] for name, pair in lent.items()}), lent[part]
    owner[:] = 99
    assert given.tolist() == [99] * given.size  # 真的改到了交出去的那一把
    assert _made_of(native, slabs) == _made_of(native, _slabs())


def test_bytes_that_somebody_can_still_write_are_not_shared() -> None:
    """底下是位元組還不夠：讀回來的大陣列借用那塊位元組、自己卻可寫。中間有一層可寫就另存；每一層都不可寫的才直接用。"""
    owner = pickle.loads(pickle.dumps(np.arange(1000.0), protocol=4))
    assert owner.flags.writeable and isinstance(owner.base, bytes)
    given = owner.view()
    given.flags.writeable = False
    kept = fem_slabs._immutable_1d("數值", given, np.float64)
    owner[:] = 99.0
    assert kept.tolist() == list(range(1000)) and not kept.flags.writeable
    locked = np.frombuffer(np.arange(1000.0).tobytes())
    for same in (locked, locked.reshape(-1), locked[3:7]):
        assert fem_slabs._immutable_1d("數值", same, np.float64) is same


def test_positions_that_came_from_the_matrix_values_stay_what_was_checked(native: Mock) -> None:
    """位置原本借住在矩陣數值那一塊：填第一格就把外面那一份蓋掉，交給底層的仍是建立時核過的。"""
    room = np.zeros(3, dtype=np.complex128)
    borrowed = room.view(np.int32)[:4]
    borrowed[:] = [0, 2, 1, 2]
    borrowed.flags.writeable = False
    locked = {name: _lent(cast(Array, _parts()[name]).copy(), "唯讀檢視，母陣列可寫")[1] for name in ("basis_offsets", "basis_values")}
    slabs = _slabs(basis_slots=borrowed, **locked)
    matrix = slabs.blank()
    matrix.data = room
    slabs.fill(matrix, np.empty(3), GOOD, 50.0)
    assert borrowed.tolist() != [0, 2, 1, 2]
    assert {tuple(call.args[3].tolist()) for call in native.csc_matvec.call_args_list} == {(0, 2, 1, 2)}


def test_the_system_and_its_derivative_read_the_same_values() -> None:
    """建完才改疊表數值、再第一次要導數：矩陣對係數的差分還是等於那個係數的小矩陣，兩邊都是建立當下那一份。"""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    slabs = _slabs(basis_values=values, mass=np.zeros(3))  # 沒有質量，每一格都是整數與一半，差分沒有捨入
    before = slabs.system(GOOD, 50.0)
    values[:] = 9.0
    after = slabs.system(GOOD, 50.0)
    assert after.data.tobytes() == before.data.tobytes()
    for place, block in enumerate(slabs.blocks()):
        moved = slabs.system(GOOD + np.eye(2)[place], 50.0)
        slope, whole = np.zeros((2, 2)), np.ix_(block.nodes, block.nodes)
        slope[whole] = block.matrix.toarray()
        assert (moved - before).toarray().tolist() == slope.tolist() and slope.sum() == [3.0, 7.0][place]


def test_the_kept_copy_is_one_and_cannot_be_written() -> None:
    """組裝用的疊表與導數讀的是同一份，全部不可寫；固定模型交來的底下是不可變的位元組，直接用、不多佔記憶體。"""
    fixed = _room("volume").fixed
    for slabs in (_slabs(), direct_api.slab_system(fixed)):
        table = slabs._table
        for used, read in ((table.data, slabs._values), (table.indices, slabs._slots), (table.indptr, slabs._offsets)):
            assert np.shares_memory(used, read) and used.size == read.size
        for array in (table.data, table.indices, table.indptr, slabs._indptr, slabs._indices, slabs._stiffness, slabs._mass):
            assert not array.flags.writeable
    for name in ("indptr", "indices", "stiffness", "mass"):  # 疊表的數值與位置在上面那一題
        assert np.shares_memory(getattr(slabs, f"_{name}"), getattr(fixed, name)), name
    assert table.indptr.tolist() == fixed.basis_offsets.tolist()  # 段界是 64 位元，稀疏表要跟位置同一種整數，scipy 一定另存


def test_a_well_formed_small_model_assembles_the_hand_answer() -> None:
    """上面那個小模型本身是好的：每一格都對得上手算，壞的那幾題不是因為別的原因被拒。"""
    data = _slabs().system(GOOD, 343.0 / (2.0 * np.pi)).data  # 波數剛好是 1
    first, second = GOOD - 1.0
    assert data.tolist() == pytest.approx([2 - 1 + first, 3 - 1 + 3 * second, 4 - 1 + 2 * first + 4 * second], rel=1e-15)


# ---- 逐頻的熱路徑：從頭核只核一次，之後每一次乘法照樣先核後寫 ----

@pytest.fixture
def steps_of(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """「從頭核一次非零位置」與「乘一次」各記一筆。"""
    seen: list[str] = []
    scan, product = cast("Callable[..., None]", fem_slabs._Rows.__init__), cast("Callable[..., None]", _sparsetools.csr_matvecs)

    def scanning(self: fem_slabs._Rows, *given: object) -> None:
        seen.append("核")
        scan(self, *given)

    def multiplying(*given: object) -> None:
        if cast(Array, given[5]).dtype == np.complex128:
            seen.append("乘")
        product(*given)

    monkeypatch.setattr(fem_slabs._Rows, "__init__", scanning)
    monkeypatch.setattr(_sparsetools, "csr_matvecs", multiplying)
    yield seen


def test_the_places_are_read_through_only_once_per_sweep(steps_of: list[str]) -> None:
    """一場掃頻不管幾頻、每頻修幾步、欄數換不換，整條非零位置只從頭核一次；用來乘的是自己留的唯讀那一份，外面改不到。"""
    case, (_, factory) = _room("cloth"), _factory()
    slabs, sweep = _slab_system(case), ColumnSweep(_gpu(factory))
    reused, loads = ReusedSystem(slabs), [*case.loads, *case.samples.astype(np.complex128)]
    steps_of.clear()
    try:
        for count in (2, 9):
            for row, frequency in zip(case.coefficients, FREQUENCIES, strict=True):
                system = reused.at(row, frequency)
                sweep.solve(system, loads[:count], names=[str(place) for place in range(count)], frequency_hz=frequency)
        assert steps_of.count("核") == 1 and steps_of.count("乘") >= 4 * len(FREQUENCIES)
        rows = sweep._rows
        assert rows is not None and not rows.indices.flags.writeable and not rows.indptr.flags.writeable
        assert not np.shares_memory(rows.indices, system.indices) and not np.shares_memory(rows.indptr, system.indptr)
    finally:
        sweep.close()


class _Careful(StrictFactor):
    """壞矩陣要是漏到分解器，報錯就好、不真的分解：那也是自己不核的底層，會寫壞這個行程的記憶體。"""

    def factorize(self) -> None:
        a = self.a
        if a.indices.min() < 0 or a.indices.max() >= a.shape[1] or np.any(np.diff(a.indptr) < 0) or a.indptr[-1] != a.indices.size:
            raise AssertionError("壞矩陣走到了分解器")
        super().factorize()


@pytest.mark.parametrize("name", ["不是 CSR", "數值單精度", "數值少一格", "欄號超出", "段界倒退"])
@pytest.mark.parametrize("later", [False, True], ids=["第一頻", "後來那一頻"])
def test_a_malformed_system_is_refused_by_the_sweep_before_the_factor(native: Mock, name: str, later: bool) -> None:
    """掃頻收到壞矩陣：在碰分解器之前就用「輸入不合約定」拒掉，不算成顯卡壞掉；資源留著，換好的那一張照解。"""
    made, factory = _factory(_Careful)
    sweep, loads = ColumnSweep(_gpu(factory)), [np.ones(3, dtype=np.complex128)]
    dense = np.diag(_numbers(3)) + np.eye(3)
    good = csr_matrix(dense)
    bad = cast(Matrix, csc_matrix(good)) if name == "不是 CSR" else good.copy()
    if name == "數值單精度":
        bad.data = bad.data.astype(np.complex64)
    elif name == "數值少一格":
        bad.data = bad.data[:-1]
    elif name == "欄號超出":
        setattr(bad, "indices", _index(0, 1, 3))
    elif name == "段界倒退":
        setattr(bad, "indptr", _index(0, 2, 1, 3))
    native.csr_matvecs.side_effect = lambda *given: given[-1].__iadd__((dense @ given[-2].reshape(3, -1)).ravel())
    try:
        if later:
            sweep.solve(good, loads, names=("q",), frequency_hz=50.0)
        before = len(made), native.csr_matvecs.call_count
        with pytest.raises(DirectContractError, match="矩陣"):
            sweep.solve(bad, loads, names=("q",), frequency_hz=63.0)
        assert (len(made), native.csr_matvecs.call_count) == before == ((1, before[1]) if later else (0, 0))
        assert sweep.solve(good, loads, names=("q",), frequency_hz=63.0).refinement_steps >= 1
    finally:
        sweep.close()


@pytest.mark.parametrize("change", ["只有欄數不同", "只有欄號不同"])
def test_a_matrix_that_differs_in_one_way_is_not_the_same_model(change: str) -> None:
    """段界一樣、欄數或欄號不同，都不是同一個模型：不碰分解器，用第一次那一張照樣解得下去。"""
    made, factory = _factory()
    sweep, good, loads = ColumnSweep(_gpu(factory)), csr_matrix(np.diag(_numbers(3))), [np.ones(3, dtype=np.complex128)]
    wide = change == "只有欄數不同"
    places = good.indices if wide else np.array([1, 0, 2], dtype=np.int32)
    other: Matrix = csr_matrix((good.data, places, good.indptr), shape=(3, 4 if wide else 3))
    try:
        for system in (good, other, good):
            if system is not other:
                sweep.solve(system, loads, names=("q",), frequency_hz=50.0)
                continue
            with pytest.raises(DirectContractError, match="非零位置"):
                sweep.solve(system, loads, names=("q",), frequency_hz=50.0)
        assert len(made) == 1
    finally:
        sweep.close()


@pytest.mark.parametrize("shape", [(1,), (2,), (3, 1), ()], ids=["只有一格", "少一格", "二維", "沒有軸"])
def test_a_load_that_would_spread_over_every_row_is_refused(shape: tuple[int, ...]) -> None:
    """右側一定是跟矩陣一樣長的一條；只有一格的會被攤成整條一樣，解出來像真的。"""
    made, factory = _factory()
    sweep, good = ColumnSweep(_gpu(factory)), csr_matrix(np.diag(_numbers(3)))
    try:
        with pytest.raises(DirectContractError, match="右側"):
            sweep.solve(good, [np.ones(3, dtype=np.complex128), np.ones(shape, dtype=np.complex128)], names=("q", "r"), frequency_hz=50.0)
        assert not made
    finally:
        sweep.close()
