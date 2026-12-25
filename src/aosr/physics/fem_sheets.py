"""低頻有限元素裡的薄布（#2167）：零厚度的介面，兩側質點速度相同、聲壓差是速度乘布的阻抗 ``Zs``。

一般的網格兩塊介質共用介面上的自由度，聲壓只能連續。布兩側的聲壓不同，所以介面上的 P2 自由度要一側一份，再用

    ``jωρ0/Zs · ∫(p⁺ − p⁻)(q⁺ − q⁻) dS``

把兩側連起來。這一項的形狀跟牆面的 ``jωρ0/Z · ∫p·q dS`` 一樣，所以組好的介面矩陣直接當一個「圖層」交給既有的那條
路（阻抗列給 ``Zs``），系統矩陣照舊複對稱。

**未知數是聲壓差，不是另一側的聲壓。** 布越透明 ``1/Zs`` 越大；若兩側聲壓各當一個未知數，那個大數同時加在兩側，
兩側共同的聲壓要靠大數相減才看得到，布薄到 1e-13 就錯八成卻不報錯。改成「原編號那一份的聲壓」加「跨過布的聲壓差」
（``p = T·u``，每個矩陣換成 ``Tᵀ·A·T``，照舊對稱），布的項只落在聲壓差那幾格，共同的聲壓不沾到它。一條線上有三份以上
聲壓時，差值順著阻抗小的布先接：極透明的那片一定自成一個未知數，不會變成兩個未知數相減。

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
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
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


def _numbers(operators: ShellOperators, domain: NDArray[np.int64],
             sheet_facets: NDArray[np.int64]) -> tuple[NDArray[np.int64], int]:
    """分開後的編號（介質, 自由度）與總數；``domain`` 是每個四面體屬於第幾塊介質（0 是房間空氣）。"""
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
    return place.reshape(blocks, count), count + int(np.count_nonzero(~first))


def _jump_basis(size: int, links: Sequence[tuple[NDArray[np.int64], NDArray[np.int64], float]]) -> csr_matrix[np.float64]:
    """未知數（原編號的聲壓、跨過布的聲壓差）換成每一側聲壓的矩陣 T。

    ``links`` 是每片布連起來的兩側編號與那片布最小的阻抗大小。每一組由布連起來的編號，以最小的那個（原編號）為根，
    照阻抗由小到大長成一棵樹；每一份聲壓等於一路到根的聲壓差加總。沒碰到布的那一格就是自己。"""
    ends = np.concatenate([np.sort(np.stack([one, two]), axis=0) for one, two, _ in links], axis=1)
    ease = np.concatenate([np.full(len(one), 1.0 / impedance) for one, _, impedance in links])
    apart = ends[0] != ends[1]  # 布的邊緣兩側本來就是同一份
    ends, ease = ends[:, apart], ease[apart]
    joined = csr_matrix((ease, (ends[0], ends[1])), shape=(size, size))  # 同兩份之間有兩片布時加起來
    tree = minimum_spanning_tree(csr_matrix((1.0 / joined.data, joined.indices, joined.indptr), shape=joined.shape)).tocoo()
    _, group = connected_components(tree, directed=False)
    roots = np.unique(group, return_index=True)[1]
    # 多一個總根接到每組的根，走一次就知道每一份的上一份是誰。
    rows, columns = (np.concatenate(pair) for pair in ((tree.row, np.full(len(roots), size)), (tree.col, roots)))
    _, before = breadth_first_order(csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(size + 1, size + 1)), size,
                                    directed=False)
    linked = np.flatnonzero(before[:size] != size)
    step = csr_matrix((np.ones(len(linked)), (linked, before[linked])), shape=(size, size))
    basis = csr_matrix(identity(size, format="csr"))
    path = step
    while path.nnz:
        basis, path = csr_matrix(basis + path), csr_matrix(path @ step)
    return basis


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


def with_sheets(operators: ShellOperators, volume: LinedRoomMesh, sheets: Mapping[str, DomainInterface],
                impedances: Mapping[str, Sequence[complex]]) -> ShellOperators:
    """把每片布的介面自由度分成兩側，矩陣照分開後的未知數重組；每片布多一個同名的「圖層」，阻抗由呼叫端給
    （``impedances`` 在這裡只用來決定未知數怎麼取，不乘進矩陣）。

    沒有布就原樣交回（同一個物件，矩陣逐位不變）。布全部被更厚的貼材佔走、或頂在挖掉的貼材上，那一片的矩陣是空的；
    一片露出來的都沒有時，其餘矩陣也原樣不動。
    """
    if not sheets:
        return operators
    basis = operators.basis
    domain = volume.tetrahedron_domain + 1
    pairs = {name: _pairs(sheet, facets_of(basis.mesh, sheet.triangles)) for name, sheet in sheets.items()}
    if not any(pairs.values()):
        nothing = csr_matrix((basis.N, basis.N), dtype=np.float64)
        return replace(operators, layer_mass={**operators.layer_mass, **dict.fromkeys(sheets, nothing)})
    numbers, size = _numbers(operators, domain, np.concatenate([pair.facets for rows in pairs.values() for pair in rows]))
    element = ElementTetP2()

    def on_sheet(pair: _Pair) -> NDArray[np.int64]:
        return np.asarray(basis.get_dofs(pair.facets).all(), dtype=np.int64)

    links = [(numbers[pair.wall_side, dofs], numbers[pair.room_side, dofs], float(np.abs(impedances[name]).min()))
             for name, rows in pairs.items() for pair in rows for dofs in (on_sheet(pair),)]
    split = DofSplit(domain, numbers, size, _jump_basis(size, links))

    def on_facets(facets: NDArray[np.int64]) -> csr_matrix[np.float64]:
        return asm(mass, FacetBasis(basis.mesh, element, intorder=P2_PRODUCT_INTEGRATION_ORDER, facets=facets))

    def wall(name: str) -> csr_matrix[np.float64]:
        facets = facets_of(basis.mesh, volume.mesh.boundary_triangles[
            volume.mesh.boundary_layers == volume.mesh.layer_names.index(name)])
        owner = domain[np.asarray(basis.mesh.f2t, dtype=np.int64)[0, facets]]
        return split.total([split.widen(on_facets(facets[owner == index]), int(index), int(index))
                            for index in np.unique(owner)])

    def sheet(rows: Sequence[_Pair]) -> csr_matrix[np.float64]:
        result = csr_matrix((size, size), dtype=np.float64)
        for pair in rows:
            dofs = on_sheet(pair)  # 只取面上的：面積分連整個四面體的自由度都列進來，另一側沒有它們
            sides = (csr_matrix((np.ones(len(dofs)), (dofs, numbers[side, dofs])), shape=(basis.N, size))
                     for side in (pair.wall_side, pair.room_side))
            behind, front = (side @ split.pressures for side in sides)
            jump = csr_matrix(front - behind)  # 都是 0、±1，共同的聲壓在這裡剛好消掉，不留捨入
            jump.eliminate_zeros()
            result = result + jump.T @ on_facets(pair.facets) @ jump
        return csr_matrix(result)

    everything = np.arange(len(domain), dtype=np.int64)
    return replace(operators, stiffness=split.assemble(laplace, basis.mesh, everything),
                   mass=split.assemble(mass, basis.mesh, everything), split=split,
                   layer_mass={**{name: wall(name) for name in operators.layer_mass},
                               **{name: sheet(rows) for name, rows in pairs.items()}})
