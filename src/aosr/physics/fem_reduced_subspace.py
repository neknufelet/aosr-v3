"""替身建模的基底與投影改成逐輪長大（#1612 第二步）：每輪只處理新補進來的快照，不重做整份 SVD 與整份投影。

原本每輪把到目前為止的全部快照（[Re, Im] 兩欄）重做一次 SVD，再把整份基底重新投影 ``Vᵀ K V``、``Vᵀ M V``、
``Vᵀ B V``；秩長到兩千多時這兩段佔了整支建模的一半（#1591 109 房顯卡那一跑：SVD 648 s、投影 415 s，量的）。

替身只看基底張出來的子空間，不看是哪一組基底（Galerkin 投影：換一組張出同一個子空間的正交基底，小系統的解換算回
座位的聲壓在不計捨入時完全一樣）。所以這裡讓子空間逐輪長大：

1. 新快照的 [Re, Im] 兩欄先減掉在舊基底上的分量，做兩次（古典 Gram–Schmidt 兩遍，正交性回到機器精度）。
2. 剩下的部分做一次小 SVD（欄數只有這一輪的快照），奇異值不大於 ``s₀ × svd_relative_cutoff`` 的方向丟掉
   （``s₀`` 是到目前為止每一批快照最大奇異值的最大者；原本是全部快照合起來的最大奇異值）。前幾批截斷時的 ``s₀``
   可能比最後全部合起來的小，所以留下的方向只會多不會少：秩可能變大（快照重建誤差照樣在 ``s₀ × cutoff`` 內）；多留的方向反而讓替身變不準，見第 5 點。
3. 留下的方向再對舊基底與彼此正交化兩次（小奇異值把正交誤差放大，要再洗一次），接到基底後面。留下的方向正交誤差
   約為機器精度除以截斷值（設定 1e-12 時約 1e-4），洗完長度接近 1；截斷值設到機器精度附近時，新舊兩種做法都會留下捨入雜訊。
4. 投影只算新欄：``Vᵀ K U``、``Uᵀ K U``（K、M、B 都對稱，左下角取轉置），面片 B 照原本只在它的支撐上算。

跟原本的差別只在捨入與截斷的位置，替身准不准照舊由留出材料對完整解、同一把尺判；選點可能因末位差而不同。

5. 交出替身前收一次（:meth:`GrowingSubspace.compressed`）：逐批截斷會多留奇異值貼著截斷值的方向（前幾批的 ``s₀`` 比較小、
   每批丟掉的尾巴在後面的批又冒出來），這些方向幾乎是雜訊，Galerkin 投影不保證多一個方向就更準。#1612 第二步合併後
   長方體 12 組隨機材料那一場實量：同一批 128 個完整解，逐輪長大秩 472、整份 SVD 秩 451；固定材料核對的帶能量差
   0.0130 dB（超過 0.011 的尺）對 0.0099 dB。所以替身用的是全部快照在長大基底上的座標再做一次小 SVD、照整份快照的
   最大奇異值截斷、小矩陣做一次合同變換：跟整份重做張同一個子空間（只差捨入），不用再做整份 SVD 與整份投影。
   選點那幾輪仍用長大中的基底（不收），只有交出去的替身收。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import qr, svd
from scipy.sparse import csr_matrix

from aosr.physics.fem_reduced import FullOperators, ReducedMatrices

# 正交化做幾遍：兩遍就回到機器精度（Giraud et al. 2005「twice is enough」）；這是演算法的固定步數，不是精度門檻。
ORTHOGONALIZATION_PASSES = 2
# 交出替身時一次拆成 [Re, Im] 兩欄的快照數：只管記憶體尖峰，不影響結果。
COEFFICIENT_CHUNK = 64


@dataclass(frozen=True)
class _Support:
    """一個面片（或斜牆）邊界質量的支撐：用到的自由度與只留那幾列、那幾行的小矩陣。"""

    indices: NDArray[np.int64]
    local: csr_matrix[np.float64]


def _support(matrix: csr_matrix[np.float64]) -> _Support | None:
    if not matrix.nnz:
        return None
    indices = np.union1d(*matrix.nonzero()).astype(np.int64)
    return _Support(indices=indices, local=csr_matrix(matrix[indices][:, indices]))


def _columns(snapshots: Sequence[NDArray[np.complex128]]) -> NDArray[np.float64]:
    """每個複數快照拆 [Re, Im] 兩欄（同 :func:`aosr.physics.fem_reduced.snapshot_basis`）。"""
    stacked = np.asarray(snapshots).T
    columns = np.empty((stacked.shape[0], 2 * stacked.shape[1]), dtype=np.float64, order="F")
    columns[:, 0::2] = stacked.real
    columns[:, 1::2] = stacked.imag
    return columns


def _grown(old: NDArray[np.float64], cross: NDArray[np.float64], corner: NDArray[np.float64]) -> NDArray[np.float64]:
    """對稱矩陣接上新欄：``[[old, cross], [crossᵀ, corner]]``。"""
    r, k = cross.shape
    out = np.empty((r + k, r + k), dtype=np.float64)
    out[:r, :r] = old
    out[:r, r:] = cross
    out[r:, :r] = cross.T
    out[r:, r:] = corner
    return out


class GrowingSubspace:
    """逐輪長大的正交基底與它的投影小矩陣；:meth:`add` 一次收一輪新補的快照。"""

    def __init__(self, operators: FullOperators, cutoff: float) -> None:
        self.operators = operators
        self.cutoff = cutoff
        size = operators.stiffness.shape[0]
        self.basis: NDArray[np.float64] = np.empty((size, 0), dtype=np.float64, order="F")
        self.top = 0.0
        # 上一次交出去的小矩陣與當時的（快照數、秩）：沒有新快照、基底沒長就沿用（:meth:`compressed`）。
        self._handed: tuple[tuple[int, int], ReducedMatrices] | None = None
        self._boundary = [_support(matrix) for matrix in operators.boundary]
        self._fixed = [_support(matrix) for matrix in operators.fixed_boundary]
        self._loads = np.asarray(list(operators.sources.values()), dtype=np.complex128)
        self._rows = np.asarray(list(operators.receivers.values()), dtype=np.float64)
        patches, fixed = len(self._boundary), len(self._fixed)
        self.matrices = ReducedMatrices(
            stiffness=np.zeros((0, 0)), mass=np.zeros((0, 0)), boundary=np.zeros((patches, 0, 0)),
            sources=np.zeros((len(self._loads), 0), dtype=np.complex128), receivers=np.zeros((len(self._rows), 0)),
            fixed_boundary=np.zeros((fixed, 0, 0)) if fixed else None)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    def _orthogonal_to_basis(self, block: NDArray[np.float64]) -> NDArray[np.float64]:
        for _ in range(ORTHOGONALIZATION_PASSES):
            if self.rank:
                block = block - self.basis @ (self.basis.T @ block)
        return block

    def _new_directions(self, columns: NDArray[np.float64]) -> NDArray[np.float64]:
        """新快照欄裡不在舊基底上、奇異值大於 ``s₀ × cutoff`` 的方向，正交、單位長。"""
        self.top = max(self.top, float(svd(columns, compute_uv=False, check_finite=True, lapack_driver="gesdd")[0]))
        rest = self._orthogonal_to_basis(columns)
        left, singular, _ = svd(rest, full_matrices=False, check_finite=True, lapack_driver="gesdd")
        kept = left[:, singular > self.top * self.cutoff]
        for _ in range(ORTHOGONALIZATION_PASSES):  # 小奇異值會放大正交誤差：對舊基底與彼此再洗
            if not kept.shape[1]:
                break
            orthonormal, _ = qr(self._orthogonal_to_basis(kept), mode="economic", check_finite=True)
            kept = np.asarray(orthonormal, dtype=np.float64)
        return np.asarray(kept, dtype=np.float64)

    def directions(self, snapshots: Sequence[NDArray[np.complex128]]) -> NDArray[np.float64]:
        """一輪新快照要加進基底的方向（還沒加）；可能是 0 欄：新快照全在舊子空間裡。"""
        if not snapshots:
            return np.empty((self.basis.shape[0], 0), dtype=np.float64)
        return self._new_directions(_columns(snapshots))

    def kept_coordinates(self, snapshots: Sequence[NDArray[np.complex128]]) -> NDArray[np.float64]:
        """:meth:`compressed` 留下的方向在目前基底上的座標（秩 × 留下幾個，欄正交）：全部快照座標的小 SVD，
        奇異值大於最大者 × ``cutoff`` 的左奇異向量。"""
        # 分段算座標：一次只把一段快照拆成 [Re, Im] 兩欄，不整份複製（大房間交出替身那一刻的記憶體尖峰）。
        coefficients = np.concatenate([self.basis.T @ _columns(snapshots[start:start + COEFFICIENT_CHUNK])
                                       for start in range(0, len(snapshots), COEFFICIENT_CHUNK)], axis=1)
        left, singular, _ = svd(coefficients, full_matrices=False, check_finite=True, lapack_driver="gesdd")
        return np.asarray(left[:, singular > singular[0] * self.cutoff], dtype=np.float64)

    def compressed(self, snapshots: Sequence[NDArray[np.complex128]]) -> ReducedMatrices:
        """交出替身用的小矩陣（模組說明第 5 點）：全部快照在基底上的座標做小 SVD，奇異值不大於最大者 × ``cutoff`` 的方向丟掉，
        留下的方向 ``W`` 把每個小矩陣換成 ``Wᵀ A W``（喇叭、座位乘 ``W``）。快照都在基底張的子空間裡（長大時丟掉的尾巴
        小於截斷值，每批各自不超過 ``s₀ × cutoff``），所以座標的奇異值就是整份快照的奇異值（只差那幾段尾巴），結果跟整份重做
        SVD 再整份投影張同一個子空間。同一份快照、同一個秩再叫一次直接回上一次的結果（補訓練每核一次就交一次替身）；只認快照數與秩，所以只能傳建模那一份只增不減的快照。"""
        if not snapshots or not self.rank:
            return self.matrices
        key = (len(snapshots), self.rank)
        if self._handed is not None and self._handed[0] == key:
            return self._handed[1]
        kept, matrices = self.kept_coordinates(snapshots), self.matrices

        def squeeze(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(kept.T @ (matrix @ kept), dtype=np.float64)

        def squeezed(stack: NDArray[np.float64]) -> NDArray[np.float64]:
            out = np.empty((stack.shape[0], kept.shape[1], kept.shape[1]), dtype=np.float64)
            for index, matrix in enumerate(stack):  # 一片一片換，不疊整份中間陣列
                out[index] = squeeze(matrix)
            return out

        handed = ReducedMatrices(
            stiffness=squeeze(matrices.stiffness), mass=squeeze(matrices.mass),
            boundary=squeezed(matrices.boundary), sources=np.asarray(matrices.sources @ kept, dtype=np.complex128),
            receivers=np.asarray(matrices.receivers @ kept, dtype=np.float64),
            fixed_boundary=None if matrices.fixed_boundary is None else squeezed(matrices.fixed_boundary))
        self._handed = (key, handed)
        return handed

    def extend(self, fresh: NDArray[np.float64]) -> None:
        """把 :meth:`directions` 給的方向接到基底後面，投影只算新欄。"""
        if not fresh.shape[1]:
            return
        old, operators = self.basis, self.operators
        matrices = self.matrices

        def grow(previous: NDArray[np.float64], matrix: csr_matrix[np.float64]) -> NDArray[np.float64]:
            product = np.asarray(matrix @ fresh, dtype=np.float64)
            return _grown(previous, old.T @ product, fresh.T @ product)

        def grow_local(previous: NDArray[np.float64], support: _Support | None) -> NDArray[np.float64]:
            if support is None:
                size = previous.shape[0] + fresh.shape[1]
                return np.zeros((size, size), dtype=np.float64)
            product = np.asarray(support.local @ fresh[support.indices], dtype=np.float64)
            return _grown(previous, old[support.indices].T @ product, fresh[support.indices].T @ product)

        fixed = matrices.fixed_boundary
        self.matrices = ReducedMatrices(
            stiffness=grow(matrices.stiffness, operators.stiffness),
            mass=grow(matrices.mass, operators.mass),
            boundary=np.asarray([grow_local(previous, support)
                                 for previous, support in zip(matrices.boundary, self._boundary, strict=True)],
                                dtype=np.float64).reshape((len(self._boundary), *(2 * (old.shape[1] + fresh.shape[1],)))),
            sources=np.concatenate((matrices.sources, self._loads @ fresh), axis=1),
            receivers=np.concatenate((matrices.receivers, self._rows @ fresh), axis=1),
            fixed_boundary=None if fixed is None else np.asarray(
                [grow_local(previous, support) for previous, support in zip(fixed, self._fixed, strict=True)],
                dtype=np.float64).reshape((len(self._fixed), *(2 * (old.shape[1] + fresh.shape[1],)))))
        self.basis = np.asfortranarray(np.concatenate((old, fresh), axis=1))
