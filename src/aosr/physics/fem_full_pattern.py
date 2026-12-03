"""長方體（含分區）完整模型矩陣的固定非零位置組裝（#1612）。

建替身每次完整解都要組一份 ``K − k²M + jωρ Σ B/Z``。原本每次用 scipy 稀疏矩陣相加：每加一項就重排一次非零位置、
另開一份新矩陣，105,462 自由度、分區 2×2 的房間一次約 0.24 s（#1590 實量），顯卡一次完整解 0.53 s 裡將近一半。
這裡把非零位置只排一次（K、M 與用到的每一項邊界質量的聯集），每一項先記好它每一格落在聯集的第幾格，之後每次只填數值。

**數值逐位跟原本那一條一樣。** 每一格的加法照原本的順序做：先 ``K − k²M``，再整面牆照 :meth:`Wall.all` 的順序，
再分區照呼叫端給的順序；係數與乘法寫法也照 :func:`aosr.physics.fem_helmholtz.assemble_helmholtz_system`。
某一項沒有那一格時原本是「加 0」，加 0 不改值，這裡直接不加。考卷逐位比兩條。
唯一的例外：某一格加起來剛好是 0 時，原本的相加會把那一格丟掉（非零位置跟著變、解法器的錨定核對就報錯），
這裡留一格 0、位置不變，數值一樣。輸入矩陣同一格存兩次就拒收：那樣原本是逐筆乘 k² 再加，這裡會先加再乘，末位可能不同
（產品的 K、M、邊界質量都是標準格式，2026-12-03 核過）。
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics.fem_helmholtz import Impedance


def _clean(matrix: csr_matrix[np.float64]) -> csr_matrix[np.float64]:
    """每列排好、不存零（原本的相加本來就把零丟掉）；同一格存兩次就拒收（見模組說明）。"""
    result = csr_matrix(matrix, dtype=np.float64, copy=True)
    result.sort_indices()
    rows = np.repeat(np.arange(result.shape[0]), np.diff(result.indptr))
    if result.nnz > 1 and bool(np.any((rows[1:] == rows[:-1]) & (result.indices[1:] == result.indices[:-1]))):
        raise ValueError("組裝的輸入矩陣有同一格存兩次；固定非零位置組裝只收每格一筆的矩陣")
    result.eliminate_zeros()
    return result


class ShoeboxPattern:
    """一組固定的項（K、M、依序的邊界質量）；``system`` 每次只填數值、非零位置每次一樣。"""

    def __init__(self, stiffness: csr_matrix[np.float64], mass: csr_matrix[np.float64],
                 terms: Sequence[csr_matrix[np.float64]]) -> None:
        cleaned = [_clean(stiffness), _clean(mass), *(_clean(term) for term in terms)]
        union = abs(cleaned[0])
        for matrix in cleaned[1:]:
            union = union + abs(matrix)
        union = _clean(union)
        # PARDISO 吃 32 位元索引；超過就明說，不讓索引溢位成負數。
        if union.nnz >= np.iinfo(np.int32).max:
            raise ValueError(f"系統矩陣非零格數 {union.nnz} 超過 PARDISO 32 位元索引的上限")
        self.indices = np.array(union.indices, dtype=np.int32, order="C")
        self.indptr = np.array(union.indptr, dtype=np.int32, order="C")
        self.shape: tuple[int, int] = (int(union.shape[0]), int(union.shape[1]))
        union_keys = self._keys(union)
        self._slots = [self._slots_of(matrix, union_keys) for matrix in cleaned]

    def _keys(self, matrix: csr_matrix[np.float64]) -> NDArray[np.int64]:
        """每一格的「列 × 欄數 ＋ 欄」；標準格式的 CSR 照這個數由小到大存。"""
        rows = np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(matrix.indptr))
        return rows * self.shape[1] + np.asarray(matrix.indices, dtype=np.int64)

    def _slots_of(self, matrix: csr_matrix[np.float64], union_keys: NDArray[np.int64],
                  ) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
        """這個矩陣的每一格（照它自己的存放順序）落在聯集的第幾格，以及那一格的值。"""
        keys = self._keys(matrix)
        where = np.searchsorted(union_keys, keys)
        if where.size and (where.max() >= union_keys.size or not np.array_equal(union_keys[where], keys)):
            raise ValueError("組裝的非零位置對不上聯集")
        return where.astype(np.int32), np.asarray(matrix.data, dtype=np.float64)

    def system(self, k_squared: float, coefficients: Sequence[complex]) -> csr_matrix[np.complex128]:
        """``K − k²M + Σ c_t B_t``；``coefficients`` 跟建構時的 ``terms`` 同序。回可寫、C 連續的 complex128 CSR。"""
        if len(coefficients) != len(self._slots) - 2:
            raise ValueError(f"係數要 {len(self._slots) - 2} 個，收到 {len(coefficients)} 個")
        (k_where, k_values), (m_where, m_values), *terms = self._slots
        real = np.zeros(len(self.indices), dtype=np.float64)
        real[k_where] = k_values
        real[m_where] -= k_squared * m_values
        data = real.astype(np.complex128)
        for (where, values), coefficient in zip(terms, coefficients, strict=True):
            data[where] += values.astype(np.complex128) * coefficient
        return csr_matrix((data, self.indices.copy(), self.indptr.copy()), shape=self.shape)


def shoebox_coefficients(frequency_hz: float, impedances: Sequence[Impedance], *, density_kg_m3: float,
                         sound_speed_m_s: float) -> tuple[float, list[complex]]:
    """``k²`` 與每一項的 ``jωρ/Z``，算式逐字照 :func:`aosr.physics.fem_helmholtz.assemble_helmholtz_system`。"""
    omega = 2.0 * math.pi * frequency_hz
    wave_number = omega / sound_speed_m_s
    return wave_number**2, [1j * omega * density_kg_m3 / impedance for impedance in impedances]
