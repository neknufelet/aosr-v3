"""低頻有限元素裡的薄布（#2167）：零厚度的介面，兩側質點速度相同、聲壓差是速度乘布的阻抗 ``Zs``。

一般的網格兩塊介質共用介面上的自由度，聲壓只能連續。布兩側的聲壓不同，所以介面上的 P2 自由度要一側一份，再用

    ``jωρ0/Zs · ∫(p⁺ − p⁻)(q⁺ − q⁻) dS``

把兩側連起來。這一項的形狀跟牆面的 ``jωρ0/Z · ∫p·q dS`` 一樣，所以組好的介面矩陣直接當一個「圖層」交給既有的那條
路（阻抗列給 ``Zs``），系統矩陣照舊複對稱。

**哪些自由度要分開**：不看它在不在布上，看布兩側的介質在那一點還有沒有別的路相連。棉的側邊直接露在房間空氣裡時，
布的邊緣上棉與空氣還貼在一起，那一圈照舊共用；同一塊布橫跨兩塊相鄰的貼材時，兩塊棉彼此照舊相連。做法是把「第幾塊
介質的第幾個自由度」當成節點，不是布的介面把兩側對應的節點連起來，連得到的就是同一個自由度。房間空氣那一側沿用原來的
編號，喇叭與座位的取值列不必重算。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from skfem import ElementTetP2, FacetBasis, asm
from skfem.models.poisson import laplace, mass

from aosr.geometry.room_shell_mesh import DomainInterface, LinedRoomMesh
from aosr.physics.fem_helmholtz import P2_PRODUCT_INTEGRATION_ORDER
from aosr.physics.fem_shell import DofSplit, ShellOperators, facets_of


def _interior_pairs(operators: ShellOperators, domain: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """兩側不是同一塊介質的內部面：（面編號, 兩側的四面體 (2, 面數)）。"""
    beside = np.asarray(operators.basis.mesh.f2t, dtype=np.int64)
    inner = np.flatnonzero(beside[1] >= 0)
    differs = domain[beside[0, inner]] != domain[beside[1, inner]]
    return inner[differs], beside[:, inner[differs]]


def _split(operators: ShellOperators, domain: NDArray[np.int64], sheet_facets: NDArray[np.int64]) -> DofSplit:
    """``domain`` 是每個四面體屬於第幾塊介質（0 是房間空氣）。"""
    dofs = np.asarray(operators.basis.element_dofs, dtype=np.int64)
    count, blocks = int(operators.basis.N), int(domain.max()) + 1
    present = np.unique((domain[None, :] * count + dofs).ravel())
    facets, tets = _interior_pairs(operators, domain)
    tets = tets[:, ~np.isin(facets, sheet_facets)]
    one, two = dofs[:, tets[0]], dofs[:, tets[1]]
    shared = np.any(one[:, None, :] == two[None, :, :], axis=1).T  # 共用一個面的兩個四面體剛好共用面上六個自由度
    common = one.T[shared].reshape(-1, 6)
    left = (domain[tets[0]][:, None] * count + common).ravel()
    right = (domain[tets[1]][:, None] * count + common).ravel()
    size = blocks * count
    _, label = connected_components(coo_matrix((np.ones(len(left)), (left, right)), shape=(size, size)), directed=False)
    # 同一個自由度分成幾份時，含編號最小那塊介質（有房間空氣就是它）的那一份留原編號，其餘往後接新編號。
    leader = np.full(int(label.max()) + 1, size, dtype=np.int64)
    np.minimum.at(leader, label[present], present)
    leaders = np.unique(leader[label[present]])  # 照（介質, 自由度）排好
    order = np.lexsort((leaders // count, leaders % count))
    leaders = leaders[order]
    first = np.ones(len(leaders), dtype=bool)
    first[1:] = leaders[1:] % count != leaders[:-1] % count
    number = np.where(first, leaders % count, count - 1 + np.cumsum(~first))
    place = np.full(size, -1, dtype=np.int64)
    by_leader = np.argsort(leaders)
    place[present] = number[by_leader][np.searchsorted(leaders[by_leader], leader[label[present]])]
    return DofSplit(domain, place.reshape(blocks, count), count + int(np.count_nonzero(~first)))


@dataclass(frozen=True)
class _Pair:
    """同一片布夾在同兩塊介質之間的那些面。"""

    facets: NDArray[np.int64]
    wall_side: int
    room_side: int


def _pairs(interface: DomainInterface, facets: NDArray[np.int64]) -> list[_Pair]:
    sides = np.stack([interface.wall_side + 1, interface.room_side + 1])
    return [_Pair(facets[np.all(sides == pair[:, None], axis=0)], int(pair[0]), int(pair[1]))
            for pair in np.unique(sides, axis=1).T]


def with_sheets(operators: ShellOperators, volume: LinedRoomMesh, sheets: Mapping[str, DomainInterface]) -> ShellOperators:
    """把每片布的介面自由度分成兩側，矩陣照分開後的編號重組；每片布多一個同名的「圖層」，阻抗由呼叫端給。

    沒有布就原樣交回（同一個物件，矩陣逐位不變）。布全部頂在挖掉的貼材上、沒有露出來的那一片不算錯：它不動，矩陣是空的。
    """
    if not sheets:
        return operators
    basis = operators.basis
    domain = volume.tetrahedron_domain + 1
    pairs = {name: _pairs(sheet, facets_of(basis.mesh, sheet.triangles)) for name, sheet in sheets.items()}
    split = _split(operators, domain, np.concatenate([pair.facets for rows in pairs.values() for pair in rows]
                                                     or [np.zeros(0, dtype=np.int64)]))
    element = ElementTetP2()

    def on_facets(facets: NDArray[np.int64]) -> csr_matrix[np.float64]:
        return asm(mass, FacetBasis(basis.mesh, element, intorder=P2_PRODUCT_INTEGRATION_ORDER, facets=facets))

    def on_sheet(facets: NDArray[np.int64]) -> csr_matrix[np.float64]:
        # 面積分會連整個四面體的自由度一起列進來，不在面上的那幾個形狀函數在面上是零（只剩進位渣）；另一側沒有它們。
        on_face = np.zeros(basis.N, dtype=bool)
        on_face[np.asarray(basis.get_dofs(facets).all(), dtype=np.int64)] = True
        cells = on_facets(facets).tocoo()
        kept = on_face[cells.row] & on_face[cells.col]
        return csr_matrix((cells.data[kept], (cells.row[kept], cells.col[kept])), shape=cells.shape)

    def wall(name: str) -> csr_matrix[np.float64]:
        facets = facets_of(basis.mesh, volume.mesh.boundary_triangles[
            volume.mesh.boundary_layers == volume.mesh.layer_names.index(name)])
        owner = domain[np.asarray(basis.mesh.f2t, dtype=np.int64)[0, facets]]
        return split.total([split.widen(on_facets(facets[owner == index]), int(index), int(index))
                            for index in np.unique(owner)])

    def sheet(rows: Sequence[_Pair]) -> csr_matrix[np.float64]:
        parts = []
        for pair in rows:
            face, a, b = on_sheet(pair.facets), pair.wall_side, pair.room_side
            parts += [split.widen(face, a, a), split.widen(face, b, b), split.widen(-face, a, b), split.widen(-face, b, a)]
        return split.total(parts)

    everything = np.arange(len(domain), dtype=np.int64)
    return replace(operators, stiffness=split.assemble(laplace, basis.mesh, everything),
                   mass=split.assemble(mass, basis.mesh, everything), split=split,
                   layer_mass={**{name: wall(name) for name in operators.layer_mass},
                               **{name: sheet(rows) for name, rows in pairs.items()}})
