"""任意形狀房間的低頻有限元素：硬牆模態與逐圖層阻抗的頻率響應（票 #1310）。

跟長方體那一路（:mod:`aosr.physics.fem_helmholtz`）同一套算式與慣例：P2 四面體、四階積分、
``e^(+jωt)``、``A = K - k²M + jωρ Σ_l (B_l / Z_l)``、右側是音源點 P2 基底值乘 ``4π``。
差別只在邊界：長方體每面一個牆名，這裡每個材料圖層一份邊界質量 ``B_l``，``None`` 表示硬牆。

求解跟長方體那一路同一個逐頻分解（處理器 PARDISO 或顯卡，見 :mod:`aosr.physics.fem_sweep`），模態用 scipy 的位移反轉 Lanczos（ARPACK）。
物理量（聲速、密度）一律由呼叫端傳入。

房間裡有不是空氣的介質（貼材的棉，#2167）時多給 ``regions``：每一區在空氣矩陣上疊 ``(a−1)·K − k²·(m−1)·M``，
a、m 是那一區逐頻的剛度與壓縮係數（空氣是 1，疊上去是零）。沒給就完全照上面那條式子，逐位不變。
貼材裡有布時，布兩側的聲壓不同，自由度一側一份（:mod:`aosr.physics.fem_sheets`、:class:`DofSplit`）。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse import vstack as sparse_vstack
from scipy.sparse.linalg import eigsh
from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, MeshTet, asm
from skfem.models.poisson import laplace, mass

from aosr.geometry.room_shell_mesh import ShellMesh
from aosr.physics.fem_helmholtz import P2_PRODUCT_INTEGRATION_ORDER, POINT_SOURCE_STRENGTH
from aosr.physics.fem_sweep import FrequencySweep, open_sweep

Vec3 = tuple[float, float, float]
# 取樣點一批找幾個：一次全丟，找元素的暫存跟「點數 × 元素數」一起長，大房間會吃到 1.7 GiB。
PROBE_BATCH_POINTS = 128
Impedance = float | complex
LayerImpedances = Mapping[str, Impedance | None | Sequence[Impedance | None]]


def _csr(matrix: csr_matrix[np.float64]) -> csr_matrix[np.float64]:
    result = csr_matrix(matrix, dtype=np.float64)
    result.sum_duplicates()
    result.sort_indices()
    return result


@dataclass(frozen=True)
class DofSplit:
    """薄布兩側聲壓不同時，介面上的自由度一側一份。``domain`` 逐四面體是第幾塊介質（0 是房間空氣）；
    ``numbers[d, i]`` 是第 d 塊介質的第 i 個自由度分開後的編號（那塊介質沒有這一格是 -1）；``size`` 是分開後的總數。
    房間空氣的編號跟原來一樣。

    系統矩陣的未知數不是每一側的聲壓，是「原編號那一份的聲壓」加上「跨過布的聲壓差」：``pressures`` 把未知數換成每一側的
    聲壓（:mod:`aosr.physics.fem_sheets` 說明為什麼）。原編號那一格兩種寫法是同一個數，喇叭與座位的取值列不受影響。"""

    domain: NDArray[np.int64]
    numbers: NDArray[np.int64]
    size: int
    pressures: csr_matrix[np.float64]

    def widen(self, matrix: csr_matrix[np.float64], row_domain: int, column_domain: int) -> csr_matrix[np.float64]:
        """照原編號組好的矩陣換成分開後的編號；列、欄各屬於哪塊介質。"""
        cells = matrix.tocoo()
        rows, columns = self.numbers[row_domain][cells.row], self.numbers[column_domain][cells.col]
        if len(rows) and min(rows.min(), columns.min()) < 0:
            raise ValueError("矩陣用到那塊介質沒有的自由度")
        return csr_matrix((cells.data, (rows, columns)), shape=(self.size, self.size))

    def total(self, parts: Sequence[csr_matrix[np.float64]]) -> csr_matrix[np.float64]:
        result = csr_matrix((self.size, self.size), dtype=np.float64)
        for part in parts:
            result = result + part
        return _csr(csr_matrix(self.pressures.T @ result @ self.pressures))

    def assemble(self, form: BilinearForm, mesh: MeshTet, elements: NDArray[np.int64]) -> csr_matrix[np.float64]:
        """只在這些四面體上組，每塊介質各組各的再換編號。"""
        owner = self.domain[elements]
        return self.total([self.widen(_csr(asm(form, _elements_basis(mesh, elements[owner == index]))), int(index), int(index))
                           for index in np.unique(owner)])


@dataclass(frozen=True)
class ShellOperators:
    """同一張網格的 P2 基底、K、M 與每個圖層一份邊界質量。``split`` 只有貼材裡有布時才有，矩陣就是分開後的編號。"""

    basis: Basis
    stiffness: csr_matrix[np.float64]
    mass: csr_matrix[np.float64]
    layer_mass: dict[str, csr_matrix[np.float64]]
    split: DofSplit | None = None


CoefficientRow = tuple[complex, ...]


@dataclass(frozen=True)
class MediumRegion:
    """房間裡一塊不是空氣的（等向）介質：佔哪些四面體、整條頻率軸的 a（剛度）、m（壓縮）。"""

    elements: NDArray[np.int64]
    stiffness_factor: CoefficientRow
    mass_factor: CoefficientRow


@dataclass(frozen=True)
class RegionOperators:
    """一塊介質自己的 K 與 M。"""

    region: MediumRegion
    stiffness: csr_matrix[np.float64]
    mass: csr_matrix[np.float64]

    def shifts(self, index: int) -> tuple[complex, complex]:
        """第 ``index`` 個頻點兩個係數各比空氣多多少。"""
        return self.region.stiffness_factor[index] - 1.0, self.region.mass_factor[index] - 1.0


def _elements_basis(mesh: MeshTet, elements: NDArray[np.int64]) -> Basis:
    return Basis(mesh, ElementTetP2(), intorder=P2_PRODUCT_INTEGRATION_ORDER, elements=elements)


def facets_of(mesh: MeshTet, triangles: NDArray[np.int64]) -> NDArray[np.int64]:
    """每個三角形（節點編號，次序不拘）是網格的第幾個面；不是網格的面就停。"""
    by_vertices = {tuple(row): index for index, row in enumerate(np.sort(mesh.facets, axis=0).T.tolist())}
    found = [by_vertices.get(tuple(row)) for row in np.sort(triangles, axis=1).tolist()]
    if any(index is None for index in found):
        raise ValueError("三角形不是四面體網格的面")
    return np.array([index for index in found if index is not None], dtype=np.int64)


def _layer_facets(finite: MeshTet, mesh: ShellMesh) -> dict[str, NDArray[np.int64]]:
    """邊界三角形逐一對到 scikit-fem 的 facet；對不上、重複或漏掉都擋。"""
    boundary = finite.boundary_facets()
    if len(boundary) != len(mesh.boundary_triangles):
        raise ValueError("四面體網格的邊界 facet 數與邊界三角形數不同")
    by_vertices = {tuple(sorted(int(n) for n in finite.facets[:, f])): int(f) for f in boundary}
    grouped: dict[str, list[int]] = {name: [] for name in mesh.layer_names}
    seen: set[int] = set()
    for triangle, layer in zip(mesh.boundary_triangles, mesh.boundary_layers, strict=True):
        facet = by_vertices.get(tuple(sorted(int(n) for n in triangle)))
        if facet is None or facet in seen:
            raise ValueError("邊界三角形不屬於四面體網格的表面，或重複")
        seen.add(facet)
        grouped[mesh.layer_names[int(layer)]].append(facet)
    return {name: np.asarray(facets, dtype=np.int64) for name, facets in grouped.items()}


def assemble_shell_operators(mesh: ShellMesh) -> ShellOperators:
    finite = MeshTet(np.asarray(mesh.nodes, dtype=np.float64).T, np.asarray(mesh.tetrahedra, dtype=np.int64).T,
                     sort_t=False, validate=True)
    element = ElementTetP2()
    basis = Basis(finite, element, intorder=P2_PRODUCT_INTEGRATION_ORDER)
    layer_mass = {
        name: _csr(asm(mass, FacetBasis(finite, element, intorder=P2_PRODUCT_INTEGRATION_ORDER, facets=facets)))
        for name, facets in _layer_facets(finite, mesh).items()
    }
    return ShellOperators(basis, _csr(asm(laplace, basis)), _csr(asm(mass, basis)), layer_mass)


def assemble_region(operators: ShellOperators, region: MediumRegion) -> RegionOperators:
    """只在這一塊的四面體上組 K 與 M；基底、積分階數跟整張網格同一份。"""
    mesh, elements = operators.basis.mesh, np.asarray(region.elements, dtype=np.int64)
    if operators.split is not None:
        return RegionOperators(region, *(operators.split.assemble(form, mesh, elements) for form in (laplace, mass)))
    basis = _elements_basis(mesh, elements)
    return RegionOperators(region, _csr(asm(laplace, basis)), _csr(asm(mass, basis)))


def _region_operators(operators: ShellOperators, regions: Sequence[MediumRegion],
                      frequencies_hz: Sequence[float]) -> tuple[RegionOperators, ...]:
    """每塊介質的係數列要跟頻率軸等長、有限，而且彼此不搶同一個四面體。"""
    taken = np.zeros(operators.basis.mesh.t.shape[1], dtype=np.int64)
    for region in regions:
        for row in (region.stiffness_factor, region.mass_factor):
            if len(row) != len(frequencies_hz) or not np.all(np.isfinite(np.asarray(row, dtype=np.complex128))):
                raise ValueError("介質係數列必須跟頻率軸等長且全為有限數")
        np.add.at(taken, region.elements, 1)
    if np.any(taken > 1):
        raise ValueError("同一個四面體不能屬於兩塊介質")
    return tuple(assemble_region(operators, region) for region in regions)


def rigid_mode_frequencies(operators: ShellOperators, *, count: int, sound_speed_m_s: float) -> NDArray[np.float64]:
    """全部硬牆時最低的 ``count`` 個模態頻率（Hz，含 0 Hz 的那一個），由低到高。"""
    # 位移取一個小負數：K 是半正定、有零特徵值，位移在 0 會奇異。
    shift = -((2.0 * math.pi / sound_speed_m_s) ** 2)
    # 起始向量固定，否則 ARPACK 每跑一次隨機起點、末位會飄。
    start = np.ones(operators.stiffness.shape[0], dtype=np.float64)
    values = eigsh(operators.stiffness, k=count, M=operators.mass, sigma=shift, which="LM", v0=start,
                   return_eigenvectors=False)
    wave_numbers = np.sqrt(np.clip(np.sort(np.real(values)), 0.0, None))
    return np.asarray(wave_numbers * sound_speed_m_s / (2.0 * math.pi), dtype=np.float64)


def _probe(operators: ShellOperators, point: Vec3) -> csr_matrix[np.float64]:
    """該點的精確 P2 取值列；點在網格外（房外或造型裡）時 scikit-fem 原樣丟 ValueError。"""
    row = csr_matrix(operators.basis.probes(np.asarray(point, dtype=np.float64).reshape((3, 1))))
    if operators.split is not None:
        # 喇叭與座位都在房間空氣裡（呼叫端用網格核過），空氣的編號沒變，只要補齊後面新增的欄。
        return csr_matrix((row.data, row.indices, row.indptr), shape=(1, operators.split.size))
    return row


def field_probe(operators: ShellOperators, points: NDArray[np.float64]) -> csr_matrix[np.float64]:
    """(N, 3) 的取樣點對求解器未知數的取值矩陣（N 列）；點可以在任何一塊介質裡，在網格外就停。

    貼材裡有布時布兩側各一份聲壓：每一點取它所在那個四面體那一側的，再換成未知數。"""
    basis, split = operators.basis, operators.split
    find, blocks = basis.mesh.element_finder(mapping=basis.mapping), []
    for start in range(0, len(points), PROBE_BATCH_POINTS):
        batch = np.ascontiguousarray(points[start:start + PROBE_BATCH_POINTS].T)
        cells = coo_matrix(basis.probes(batch))
        if split is not None:
            owner = split.domain[find(*batch)]
            cells = coo_matrix((cells.data, (cells.row, split.numbers[owner[cells.row], cells.col])),
                               shape=(batch.shape[1], split.size))
        blocks.append(csr_matrix(cells))
    probe = csr_matrix(sparse_vstack(blocks, format="csr"))
    return probe if split is None else csr_matrix(probe @ split.pressures)


def _checked(impedances: LayerImpedances, operators: ShellOperators,
             frequencies_hz: Sequence[float]) -> dict[str, tuple[complex | None, ...]]:
    """每個圖層一列逐頻阻抗（給單值就整軸同值）；整列硬牆或整列有值，有值須有限、實部 ≥ 0 且非零。"""
    if set(impedances) != set(operators.layer_mass):
        missing = sorted(set(operators.layer_mass) - set(impedances))
        extra = sorted(set(impedances) - set(operators.layer_mass))
        raise ValueError(f"每個圖層都要給阻抗（None＝硬牆）；少了 {missing}，多了 {extra}")
    if not len(frequencies_hz) or any(not math.isfinite(f) or f <= 0 for f in frequencies_hz):
        raise ValueError("頻率軸必須非空且全為有限正數")
    result: dict[str, tuple[complex | None, ...]] = {}
    for name, value in impedances.items():
        row = tuple(value) if isinstance(value, Sequence) else (value,) * len(frequencies_hz)
        if len(row) != len(frequencies_hz):
            raise ValueError(f"圖層 {name} 的阻抗列長度與頻率軸不同")
        if any(cell is None for cell in row) and any(cell is not None for cell in row):
            raise ValueError(f"圖層 {name} 混用硬牆與有值阻抗")
        cells: list[complex | None] = []
        for cell in row:
            if cell is None:
                cells.append(None)
                continue
            z = complex(cell)
            if not (math.isfinite(z.real) and math.isfinite(z.imag)) or z.real < 0 or z == 0:
                raise ValueError(f"圖層 {name} 的阻抗須有限、實部 ≥ 0 且非零")
            cells.append(z)
        result[name] = tuple(cells)
    return result


def solve_shell_responses(
    operators: ShellOperators, *, layer_impedances: LayerImpedances, source: Vec3, receivers: Sequence[Vec3],
    frequencies_hz: Sequence[float], density_kg_m3: float, sound_speed_m_s: float,
) -> NDArray[np.complex128]:
    """(頻點數, 接收點數) 的複數聲壓；每頻重新分解，跟長方體那一路同一個直接解。

    ``layer_impedances`` 每個圖層給單值（整軸同值）、``None``（硬牆）或與頻率軸等長的一列。
    """
    impedances = _checked(layer_impedances, operators, frequencies_hz)
    load = np.array(POINT_SOURCE_STRENGTH * _probe(operators, source).toarray().ravel(), dtype=np.complex128)
    probes = [_probe(operators, point) for point in receivers]
    result = np.zeros((len(frequencies_hz), len(receivers)), dtype=np.complex128)
    pattern = _Pattern(operators.stiffness, operators.mass, operators.layer_mass)
    sweep: FrequencySweep | None = None
    try:
        for row_index, frequency in enumerate(frequencies_hz):
            row_impedances = {name: row[row_index] for name, row in impedances.items()}
            system = pattern.system(row_impedances, float(frequency), density_kg_m3, sound_speed_m_s)
            if sweep is None:
                sweep = open_sweep(system)
            [pressure] = sweep.solve(system, [load], float(frequency))
            result[row_index] = [complex((probe @ pressure)[0]) for probe in probes]
    finally:
        if sweep is not None:
            sweep.close()
    return result


def solve_shell_responses_many[SourceKey: Hashable, ReceiverKey: Hashable](
    operators: ShellOperators, *, layer_impedances: LayerImpedances, sources: Mapping[SourceKey, Vec3],
    receivers: Mapping[ReceiverKey, Vec3], frequencies_hz: Sequence[float], density_kg_m3: float,
    sound_speed_m_s: float, frequency_indices: Sequence[int] | None = None, regions: Sequence[MediumRegion] = (),
    observe: Callable[[int, SourceKey, NDArray[np.complex128]], None] | None = None,
) -> dict[tuple[SourceKey, ReceiverKey], tuple[complex, ...]]:
    """好幾個聲源共用每頻一次分解：每一對（聲源, 接收點）一列複數聲壓，只算 ``frequency_indices`` 那幾頻。
    ``regions`` 是房間裡不是空氣的介質（貼材，#2167）；沒有就是空的。``observe`` 給了就每頻每個聲源各叫一次
    （第幾個頻點, 聲源, 整張網格的解），結果頁的聲壓場從這裡取值、不必另解一遍（#2168）；不影響回傳的數。

    算式、聲源強度、分解與取值跟 :func:`solve_shell_responses` 一樣；差別只在一次分解解好幾個右側
    （第一階段兩支喇叭共用一張網格）。阻抗照整條頻率軸給，切段只挑要算的那幾頻。
    """
    if not sources or not receivers:
        raise ValueError("聲源與接收點都不能是空的")
    impedances = _checked(layer_impedances, operators, frequencies_hz)
    indices = tuple(range(len(frequencies_hz))) if frequency_indices is None else tuple(frequency_indices)
    if not indices or any(not 0 <= index < len(frequencies_hz) for index in indices):
        raise ValueError("頻率索引必須非空且在頻率軸範圍內")
    loads = {name: np.array(POINT_SOURCE_STRENGTH * _probe(operators, point).toarray().ravel(), dtype=np.complex128)
             for name, point in sources.items()}
    probes = {name: _probe(operators, point) for name, point in receivers.items()}
    rows: dict[tuple[SourceKey, ReceiverKey], list[complex]] = {(s, r): [] for s in sources for r in receivers}
    media = _region_operators(operators, regions, frequencies_hz)
    pattern = _Pattern(operators.stiffness, operators.mass, operators.layer_mass, media)
    sweep: FrequencySweep | None = None
    try:
        for index in indices:
            row_impedances = {name: row[index] for name, row in impedances.items()}
            system = pattern.system(row_impedances, float(frequencies_hz[index]), density_kg_m3, sound_speed_m_s,
                                    [medium.shifts(index) for medium in media])
            if sweep is None:
                sweep = open_sweep(system)
            solutions = sweep.solve(system, list(loads.values()), float(frequencies_hz[index]))
            for source, pressure in zip(loads, solutions, strict=True):
                for receiver, probe in probes.items():
                    rows[source, receiver].append(complex((probe @ pressure)[0]))
                if observe is not None:
                    observe(index, source, pressure)
    finally:
        if sweep is not None:
            sweep.close()
    return {pair: tuple(values) for pair, values in rows.items()}


class _Pattern:
    """每頻系統矩陣共用一個固定的非零位置（K、M、全部圖層的聯集）。

    pydiso 的 refactor 只比非零個數；若某頻剛好有一格加起來精確為零，scipy 相加會把它丟掉，
    位置就跟第一頻不同。所以先把每個運算子的每一格對到聯集裡的位置，每頻只填數值、不重排位置。
    圖層照名字排序後依序疊加，呼叫端字典的次序不影響末位。``media`` 是貼材那幾塊介質（#2167），照給的次序疊在最後。

    填值是整個零件一次寫進去（``data[where] += v``，#2238），同一個位置出現兩次只會留最後一筆，所以每個零件先整理成
    「一格一筆、不存零」（:meth:`_entries`）；各零件一個接一個疊，次序與算式不變，數值跟逐格累加逐位相同。
    """

    def __init__(self, stiffness: csr_matrix[np.float64], mass: csr_matrix[np.float64],
                 layer_mass: Mapping[str, csr_matrix[np.float64]], media: Sequence[RegionOperators] = ()) -> None:
        stiffness, mass = self._entries(stiffness), self._entries(mass)
        layers = {name: self._entries(layer_mass[name]) for name in sorted(layer_mass)}
        regions = [(self._entries(medium.stiffness), self._entries(medium.mass)) for medium in media]
        union = abs(stiffness) + abs(mass)
        for part in (*layers.values(), *(part for pair in regions for part in pair)):
            union = union + abs(part)
        union = _csr(union)
        # PARDISO 吃 32 位元索引；超過就明說，不讓索引溢位成負數。
        if union.nnz >= np.iinfo(np.int32).max:
            raise ValueError(f"系統矩陣非零格數 {union.nnz} 超過 PARDISO 32 位元索引的上限")
        self.indices = np.array(union.indices, dtype=np.int32, order="C")
        self.indptr = np.array(union.indptr, dtype=np.int32, order="C")
        self.shape = union.shape
        cells = self._keys(union)

        def slots(matrix: csr_matrix[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
            return np.searchsorted(cells, self._keys(matrix)).astype(np.int64), matrix.data

        self.stiffness = slots(stiffness)
        self.mass = slots(mass)
        self.layers = {name: slots(part) for name, part in layers.items()}
        self.media = [(slots(rigidity), slots(inertia)) for rigidity, inertia in regions]

    @staticmethod
    def _entries(matrix: csr_matrix[np.float64]) -> csr_matrix[np.float64]:
        """這個零件的複本：同一格存好幾筆的先加成一筆、照列欄排好、零不留。零加上去不改值，可是聯集不收只有零的格，留著就沒有位置可放。"""
        result = _csr(matrix.copy())
        result.eliminate_zeros()
        return result

    @staticmethod
    def _keys(matrix: csr_matrix[np.float64]) -> NDArray[np.int64]:
        """每一格的「列 × 欄數 ＋ 欄」；排好的 CSR 照存放順序由小到大、不重複。"""
        rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
        return rows * matrix.shape[1] + matrix.indices

    def system(self, impedances: Mapping[str, complex | None], frequency_hz: float,
               density_kg_m3: float, sound_speed_m_s: float,
               shifts: Sequence[tuple[complex, complex]] = ()) -> csr_matrix[np.complex128]:
        """一個頻點的 ``K - k²M + jωρ Σ B_l/Z_l``，非零位置每頻一樣；每塊介質再疊 (a−1)K−k²(m−1)M。"""
        omega = 2.0 * math.pi * frequency_hz
        data = np.zeros(len(self.indices), dtype=np.complex128)
        data[self.stiffness[0]] += self.stiffness[1]
        data[self.mass[0]] += -((omega / sound_speed_m_s) ** 2) * self.mass[1]
        for name, (where, values) in self.layers.items():
            z = impedances[name]
            if z is not None:
                data[where] += (1j * omega * density_kg_m3 / z) * values
        for (stiffness, inertia), (a, m) in zip(self.media, shifts, strict=True):
            data[stiffness[0]] += a * stiffness[1]
            data[inertia[0]] += -((omega / sound_speed_m_s) ** 2) * m * inertia[1]
        return csr_matrix((data, self.indices.copy(), self.indptr.copy()), shape=self.shape)
