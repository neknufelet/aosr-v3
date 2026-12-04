"""長方體（含分區）逐頻系統矩陣的固定非零位置組裝，以及用它的多聲源頻率掃描（#1672）。

**為什麼。** :func:`aosr.physics.fem_helmholtz.solve_frequency_responses_many` 每頻用 scipy 稀疏矩陣逐項相加組
``K − k²M + jωρ Σ B/Z``，每加一項就重排一次非零位置；第一階段一片 188 頻光組矩陣就 17 s（florian-coder 實量，
處理器單緒，顯卡在旁邊等）。這裡改走建替身那一條已審過的固定位置組裝
:class:`~aosr.physics.fem_full_pattern.ShoeboxPattern`（#1612）：非零位置只排一次、每頻只填數值（雲端 8 萬自由度
每頻 160 → 46 ms）。

**數值逐位相同。** 閘門與報錯、加法順序（先 ``K − k²M``、整面牆照 :meth:`Wall.all`、再分區照 ``zone_boundary_mass``
的順序）、係數算式都照 :func:`~aosr.physics.fem_helmholtz.assemble_helmholtz_system`／
:func:`~aosr.physics.fem_helmholtz.assemble_zoned_helmholtz_system`；考卷逐位比矩陣，也逐位比掃描出來的聲壓。
唯一差別：某一格剛好加成 0 時這裡留一格 0（原本會把那一格丟掉，接著錨定核對報錯）。

**為什麼另開一支、不改 fem_helmholtz。** fem_helmholtz 在模態身分的閉包裡，改一個字模態快取就全部作廢
（每間房重解約九分鐘）；掃描迴圈照抄那一支、只換組矩陣那一步，考卷逐位比兩條守住兩支不漂開。
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.geometry.shoebox import Point, Wall
from aosr.physics.fem_full_pattern import ShoeboxPattern, shoebox_coefficients
from aosr.physics.fem_helmholtz import (
    FrequencyWallImpedances, FrequencyZoneImpedances, Impedance, P2Operators, _check_impedance, _checked_impedances,
    _frequency_indices, _point_operator, _response_pairs, checked_impedance_rows, checked_zone_impedance_rows,
)
from aosr.physics.fem_sweep import open_sweep

SourceKey = TypeVar("SourceKey", bound=Hashable)
ReceiverKey = TypeVar("ReceiverKey", bound=Hashable)


def _checked_zoned(operators: P2Operators, wall_impedances: Mapping[Wall, Impedance | None],
                   zone_impedances: Mapping[Wall, Mapping[str, Impedance]],
                   frequency_hz: float) -> dict[Wall, Impedance | None]:
    """逐字照 :func:`assemble_zoned_helmholtz_system` 開頭的閘門；回六面整面阻抗（分區那幾面是 None）。"""
    expected = operators.zone_boundary_mass
    if set(zone_impedances) != set(expected) or set(wall_impedances) != set(Wall.all()) - set(expected):
        raise ValueError("整面與分區阻抗必須恰好覆蓋各自的牆面")
    for wall, matrices in expected.items():
        if set(zone_impedances[wall]) != set(matrices):
            raise ValueError(f"{wall.wall_name()} 分區阻抗代號必須完整且無多餘")
        for value in zone_impedances[wall].values():
            if value is None:
                raise ValueError("矩形分區一定要有材料阻抗，不能給 None")
            _check_impedance(value, wall, frequency_hz)
    return {wall: wall_impedances.get(wall) for wall in Wall.all()}


class FrequencySystems:
    """一條頻率軸逐頻的系統矩陣（``systems(index)``），等於原本的 ``fem_helmholtz._frequency_system``。

    剛性（None）那面不加那一項；用到的項不同就另排一份位置（同一條軸通常只有一份）。
    """

    def __init__(self, operators: P2Operators, frequencies_hz: Sequence[float] | NDArray[np.float64],
                 rows: Mapping[Wall, tuple[Impedance | None, ...]],
                 zones: Mapping[Wall, Mapping[str, tuple[Impedance, ...]]], *,
                 density_kg_m3: float, sound_speed_m_s: float) -> None:
        self._operators, self._frequencies, self._rows, self._zones = operators, frequencies_hz, rows, zones
        self._density, self._speed = density_kg_m3, sound_speed_m_s
        self._patterns: dict[tuple[tuple[Wall, str], ...], ShoeboxPattern] = {}

    def __call__(self, index: int) -> csr_matrix[np.complex128]:
        operators, rows, zones = self._operators, self._rows, self._zones
        frequency = float(self._frequencies[index])
        expected = operators.zone_boundary_mass
        named: dict[Wall, dict[str, Impedance]] = {}
        if zones or expected:
            if any(rows[wall][index] is not None for wall in zones):
                raise ValueError("分區牆不可同時提供整面阻抗")
            named = {wall: {name: row[index] for name, row in cells.items()} for wall, cells in zones.items()}
            whole = _checked_zoned(operators, {wall: row[index] for wall, row in rows.items() if wall not in zones},
                                   named, frequency)
        else:
            whole = {wall: row[index] for wall, row in rows.items()}
        checked = _checked_impedances(whole, frequency)
        keys: list[tuple[Wall, str]] = []
        values: list[Impedance] = []
        for wall, value in checked.items():
            if value is not None:
                keys.append((wall, ""))
                values.append(value)
        for wall, matrices in expected.items():
            for name in matrices:
                keys.append((wall, name))
                values.append(named[wall][name])
        pattern = self._patterns.get(tuple(keys))
        if pattern is None:
            terms = [expected[wall][name] if name else operators.boundary_mass[wall] for wall, name in keys]
            pattern = ShoeboxPattern(operators.stiffness, operators.mass, terms)
            self._patterns[tuple(keys)] = pattern
        k_squared, coefficients = shoebox_coefficients(frequency, values, density_kg_m3=self._density,
                                                       sound_speed_m_s=self._speed)
        return pattern.system(k_squared, coefficients)


def solve_frequency_responses_many(
    operators: P2Operators,
    *,
    right_hand_sides: Mapping[SourceKey, NDArray[np.complex128]],
    receivers: Mapping[ReceiverKey, Point],
    frequencies_hz: Sequence[float] | NDArray[np.float64],
    wall_impedances: FrequencyWallImpedances,
    density_kg_m3: float,
    sound_speed_m_s: float,
    frequency_indices: Sequence[int] | None = None,
    pairs: Sequence[tuple[SourceKey, ReceiverKey]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None,
) -> dict[tuple[SourceKey, ReceiverKey], NDArray[np.complex128]]:
    """照抄 :func:`aosr.physics.fem_helmholtz.solve_frequency_responses_many`（閘門、錨定、逐一右側、只讀指定座位），
    只把每頻組矩陣換成 :class:`FrequencySystems`；回的聲壓逐位相同。"""
    rows = checked_impedance_rows(wall_impedances, frequencies_hz)
    zones = checked_zone_impedance_rows(zone_impedances or {}, frequencies_hz)
    indices = _frequency_indices(len(frequencies_hz), frequency_indices)
    selected_pairs = _response_pairs(right_hand_sides, receivers, pairs)
    if any(load.shape != (operators.basis.N,) for load in right_hand_sides.values()):
        raise ValueError("每個右邊向量必須是一維 (N,)")
    probes = {name: _point_operator(operators, point) for name, point in receivers.items()}
    targets = {source: tuple(receiver for key, receiver in selected_pairs if key == source)
               for source in right_hand_sides}
    pressures: dict[tuple[SourceKey, ReceiverKey], list[complex]] = {
        pair: [] for pair in selected_pairs}
    systems = FrequencySystems(operators, frequencies_hz, rows, zones,
                               density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    anchor = systems(0)
    loads = list(right_hand_sides.values())
    # 裝置照這個行程的設定（#1639）：處理器那一路跟改之前同一串 pydiso 呼叫，顯卡那一路修正到同一個殘差上限。
    sweep = open_sweep(anchor)
    try:
        for index in indices:
            system = anchor if index == 0 else systems(index)
            if not (np.array_equal(system.indptr, anchor.indptr)
                    and np.array_equal(system.indices, anchor.indices)):
                raise ValueError("有限元素矩陣非零位置與錨定矩陣不同")
            solutions = sweep.solve(system, loads, float(frequencies_hz[index]))
            for source, solution in zip(right_hand_sides, solutions, strict=True):
                for receiver in targets[source]:
                    pressures[source, receiver].append(complex((probes[receiver] @ solution)[0]))
    finally:
        sweep.close()
    return {pair: np.asarray(values, dtype=np.complex128)
            for pair, values in pressures.items()}
