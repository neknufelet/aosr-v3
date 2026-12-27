"""固定薄層直解的複對稱伴隨靈敏度，以及顯卡對處理器的兩把相對量尺（#2208 第 2.2 塊）。

系統矩陣 ``A(c) = K − k²M + Σ_k s_k·(c_k − 中性值)·S_k``，每個 ``S_k`` 都是實對稱、只乘複數，所以 ``Aᵀ = A``，
**不是**共軛對稱（``Aᴴ ≠ A``）。因此伴隨跟正向用同一次分解、同一個矩陣，全程不取共軛：

- ``A u = L``（聲源負載）、``A w = Rᵀ``（座位取樣）、``p = R u``
- ``∂p/∂c_k = −wᵀ (∂A/∂c_k) u = −s_k · wᵀ S_k u``

接 JAX 的實數目標時，JAX 對複數聲壓給的餘切 ``g`` 滿足 ``dJ = Re(Σ g·dp)``，一樣直接相乘、不取共軛。

這一支只做代數：不開求解器、不讀設定、不認識材料。兩把量尺只回量到的值，界線住精度契約登記簿，由呼叫端比。
"""
from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix


class DirectContractError(ValueError):
    """交進直解的資料不合約定（軸、鍵序、形狀、單位、版本、非有限）；還沒碰到求解器就停。"""


@dataclass(frozen=True, eq=False)
class BasisBlock:
    """一個係數的固定實矩陣，只留它碰得到的自由度：內積不必走整張網格。"""

    nodes: NDArray[np.int64]
    matrix: csr_matrix[np.float64]

    @classmethod
    def from_entries(cls, rows: NDArray[np.int64], columns: NDArray[np.int64],
                     values: NDArray[np.float64]) -> BasisBlock:
        """整張矩陣的（列, 欄, 值）換成只含碰得到的自由度的小矩陣。"""
        nodes = np.unique(np.concatenate([rows, columns])).astype(np.int64)
        local = np.searchsorted(nodes, rows), np.searchsorted(nodes, columns)
        return cls(nodes, csr_matrix((values, local), shape=(len(nodes), len(nodes)), dtype=np.float64))

    @functools.cached_property
    def _wide(self) -> csr_matrix[np.longdouble]:
        """同一個矩陣、同樣的值，只是用延長精度存；一個模型只換一次。"""
        matrix = self.matrix
        return csr_matrix((matrix.data.astype(np.longdouble), matrix.indices, matrix.indptr), shape=matrix.shape)

    def product(self, forward: NDArray[np.complex128], adjoint: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """``uᵀ S w``，形狀 [聲源, 座位]，不取共軛；中間的加總用延長精度，最後才收回雙精度。

        貼牆那一片沿法向幾乎沒有變化，每一項約 1、加總只剩千萬分之一；用雙精度加，光是捨入就讓處理器自己跑兩次差到 8e-8
        （#2208 M2 實量），比兩種裝置的差還大。解本身夠準，準度是在這一步加總時丟的。
        """
        near, far = (_parts(vectors[self.nodes]) for vectors in (forward, adjoint))
        sources, seats = forward.shape[1], adjoint.shape[1]
        grid = np.asarray(self._wide @ near).T @ far
        real, mixed = grid[:sources, :seats] - grid[sources:, seats:], grid[:sources, seats:] + grid[sources:, :seats]
        return np.asarray(real, dtype=np.float64) + 1j * np.asarray(mixed, dtype=np.float64)


def _parts(vectors: NDArray[np.complex128]) -> NDArray[np.longdouble]:
    """複數欄拆成 [全部實部, 全部虛部] 兩組實數欄。"""
    return np.concatenate([vectors.real, vectors.imag], axis=1).astype(np.longdouble)


def coefficient_sensitivity(forward: NDArray[np.complex128], adjoint: NDArray[np.complex128],
                            blocks: Sequence[BasisBlock],
                            scales: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """一個頻點的 ``∂p/∂c``，形狀 [聲源, 座位, 係數]。

    ``forward`` 是 (自由度, 聲源) 的 ``u``，``adjoint`` 是 (自由度, 座位) 的 ``w``；``scales[k]`` 是 ``∂A/∂c_k`` 裡
    乘在固定矩陣前面的那個倍率。
    """
    result = np.empty((forward.shape[1], adjoint.shape[1], len(blocks)), dtype=np.complex128)
    for index, block in enumerate(blocks):
        result[:, :, index] = -scales[index] * block.product(forward, adjoint)
    return result


def coefficient_cotangent(pressure_cotangent: NDArray[np.complex128],
                          dp_dc: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """聲壓的餘切 [頻, 聲源, 座位] 接成係數的餘切 [頻, 係數]，慣例不變：``dJ = Re(Σ G·dc)``。"""
    if dp_dc.shape[:-1] != pressure_cotangent.shape:
        raise DirectContractError(f"聲壓餘切形狀 {pressure_cotangent.shape} 對不上導數 {dp_dc.shape}")
    return np.asarray(np.einsum("fsr,fsrk->fk", pressure_cotangent, dp_dc), dtype=np.complex128)


def real_objective_change(pressure_cotangent: NDArray[np.complex128],
                          pressure_change: NDArray[np.complex128]) -> float:
    """實數目標的一階變化 ``dJ = Re(Σ g·dp)``。"""
    if pressure_cotangent.shape != pressure_change.shape:
        raise DirectContractError(f"聲壓餘切形狀 {pressure_cotangent.shape} 對不上聲壓變化 {pressure_change.shape}")
    return float(np.sum(pressure_cotangent * pressure_change).real)


def _length(vector: NDArray[np.complex128]) -> float:
    """二範數；先除最大值再平方，極小的向量不會下溢成零、被當成零參考。"""
    largest = float(np.max(np.abs(vector)))
    return largest * float(np.linalg.norm(vector / largest)) if largest > 0.0 else 0.0


def _relative_difference(candidate: NDArray[np.complex128], reference: NDArray[np.complex128]) -> float:
    """``‖候選 − 參考‖₂ / ‖參考‖₂``；參考剛好是零時只有同樣是零才算沒差，不墊任何小數。"""
    length, gap = _length(reference), _length(candidate - reference)
    if length == 0.0:
        return 0.0 if gap == 0.0 else math.inf
    return gap / length


def _checked_pair(candidate: NDArray[np.complex128], reference: NDArray[np.complex128], axes: int) -> None:
    if candidate.shape != reference.shape or candidate.ndim != axes or not candidate.size:
        raise DirectContractError(f"兩邊形狀不同或是空的：{candidate.shape} 對 {reference.shape}，要 {axes} 個軸")
    if not (np.all(np.isfinite(candidate)) and np.all(np.isfinite(reference))):
        raise DirectContractError("量尺兩邊都要全為有限數")


def pressure_differences(candidate: NDArray[np.complex128],
                         reference: NDArray[np.complex128]) -> NDArray[np.float64]:
    """聲壓那把尺，逐頻一個數：全部聲源×座位排成一個向量，差的長度除以參考（處理器）的長度。跨頻取最大由呼叫端做。

    不逐點比：座位落在聲壓谷底時，逐點相對差會假性變大。
    """
    _checked_pair(candidate, reference, 3)
    return np.array([_relative_difference(ours, theirs) for ours, theirs in zip(candidate, reference, strict=True)],
                    dtype=np.float64)


def gradient_differences(candidate: NDArray[np.complex128],
                         reference: NDArray[np.complex128]) -> NDArray[np.float64]:
    """伴隨梯度那把尺，[頻, 係數]：每一頻每一個係數各自排成聲源×座位的向量再比，大的參數蓋不住小的。"""
    _checked_pair(candidate, reference, 4)
    frequencies, _, _, coefficients = reference.shape
    return np.array([[_relative_difference(candidate[f, :, :, k], reference[f, :, :, k]) for k in range(coefficients)]
                     for f in range(frequencies)], dtype=np.float64)
