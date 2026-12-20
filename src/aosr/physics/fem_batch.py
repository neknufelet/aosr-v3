"""多候選共用一張正式網格與頻域分解；能量逐個純量計算保留末位。

回傳值仍是能量 tuple；:class:`FemEnergyValues` 額外帶著同批複數聲壓供報表逐點保存（#434），
能量排序、逐位公式與計分都不變。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import NotRequired, TypedDict, cast

from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import CORNERS, PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import ZoneBox, plan_wall_of, zone_of, zoned_room_shell
from aosr.geometry.room_shell_mesh import generate_room_shell_mesh
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import MeshRectangle, generate_shoebox_mesh
from aosr.physics.fem_shell import assemble_shell_operators, solve_shell_responses_many
from aosr.physics.fem_helmholtz import (
    FrequencyWallImpedances, FrequencyZoneImpedances, Impedance, assemble_p2_operators, point_source_load,
)
from aosr.physics.fem_sweep_systems import solve_frequency_responses_many

Candidates = Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]]


class FemEnergyValues(tuple[float, ...]):
    """逐頻能量 tuple，另帶產生它的有限元素複數聲壓（#434）。

    ``tuple`` 的部分仍是原本的 ``float(abs(value) ** 2)`` 序列，所以既有消費者與
    考卷把它當一般 tuple 比對逐位不變；``pressures`` 只供報表多存實部／虛部，
    不參與能量或計分。
    """

    pressures: tuple[complex, ...]

    def __new__(
        cls, energies: Iterable[float], pressures: Iterable[complex]
    ) -> FemEnergyValues:
        result = super().__new__(cls, (float(value) for value in energies))
        result.pressures = tuple(complex(value) for value in pressures)
        return result


def solve_fem_energies_many(
    *, room: Room, candidates: Candidates, wall_impedances: FrequencyWallImpedances,
    frequencies_hz: Sequence[float], density_kg_m3: float, sound_speed_m_s: float,
    frequency_indices: Sequence[int] | None = None,
    partitions: Mapping[Wall, tuple[MeshRectangle, ...]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """建一次正式 300 Hz 網格與 P2，各候選只讀自己的座位，不組二維右側。

    複數聲壓先由求解器存為 complex128，再逐元素 float(abs(value) ** 2)；
    numpy 整批 abs 與平方的最後一位不同，不能代換這條純量公式。
    """
    if not candidates or any(not sources or not receivers
                             for sources, receivers in candidates.values()):
        raise ValueError("候選、聲源與座位都不能是空的")
    mesh = generate_shoebox_mesh(
        room, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
        sound_speed_m_s=sound_speed_m_s, random_seed=FEM_MESH_RANDOM_SEED, partitions=partitions)
    operators = assemble_p2_operators(mesh)
    pressures = solve_frequency_responses_many(
        operators,
        right_hand_sides={(candidate, name): point_source_load(operators, source)
                          for candidate, (sources, _) in candidates.items()
                          for name, source in sources.items()},
        receivers={(candidate, name): receiver
                   for candidate, (_, receivers) in candidates.items()
                   for name, receiver in receivers.items()},
        pairs=tuple(((candidate, source), (candidate, receiver))
                    for candidate, (sources, receivers) in candidates.items()
                    for source in sources for receiver in receivers),
        frequencies_hz=frequencies_hz, wall_impedances=wall_impedances,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        frequency_indices=frequency_indices, zone_impedances=zone_impedances)
    return cast(dict[str, dict[tuple[str, str], tuple[float, ...]]], {
        candidate: {(source, receiver): FemEnergyValues(
                        tuple(float(abs(value) ** 2) for value in
                              pressures[(candidate, source), (candidate, receiver)]),
                        pressures[(candidate, source), (candidate, receiver)])
                    for source in sources for receiver in receivers}
        for candidate, (sources, receivers) in candidates.items()})


class CornerZoneArguments(TypedDict):
    """:func:`solve_plan_fem_energies_many` 的斜牆分區那一格（#2026）：沒分區就不出現。"""
    corner_zones: NotRequired[Mapping[str, Sequence[ZoneBox]]]


def corner_zone_arguments(corner_zones: Mapping[str, Sequence[ZoneBox]] | None) -> CornerZoneArguments:
    """有斜牆分區才帶 ``corner_zones``；沒有就是空的，呼叫端收到的引數跟沒有這一格以前逐字一樣
    （搜尋與第二階段的有限元素替身照舊名寫死引數，#2026 雲端回歸）。"""
    return CornerZoneArguments(corner_zones=corner_zones) if corner_zones else CornerZoneArguments()


def solve_plan_fem_energies_many(
    *, plan: PlanWalls, frame: PlanFrame, limits: PlanLimits, candidates: Candidates,
    wall_impedances: FrequencyWallImpedances, frequencies_hz: Sequence[float], density_kg_m3: float,
    sound_speed_m_s: float, frequency_indices: Sequence[int] | None = None,
    layer_impedances: Mapping[str, Impedance | None | Sequence[Impedance | None]] | None = None,
    zones: Mapping[str, Sequence[ZoneBox]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None,
    corner_zones: Mapping[str, Sequence[ZoneBox]] | None = None,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """非長方形房間（票 #1403）：平面描出的直立牆房間殼切一次網格，各候選只讀自己的座位。

    網格的頻率上限、每波長格數與亂數種子跟長方體那一路同一組常數；每面平面牆的阻抗照
    :meth:`PlanFrame.box_wall` 取外框那一面的值（第一階段六面同一個阻抗，所以怎麼對都一樣），
    ``layer_impedances`` 給了的圖層（斜牆自己的材料，第四刀 a2；分區的子圖層，第四刀 d）用它的。
    ``zones`` 是外框牆名對矩形分區（只看位置），給了就照分區切開房間殼（:func:`~aosr.geometry.plan_zones.zoned_room_shell`）；
    分區子圖層沒在 ``layer_impedances`` 裡的，照 ``zone_impedances``（外框牆 → 區代號 → 阻抗，有限元素分片那一路，#1455）取。
    ``corner_zones``（#2026）是角名對斜牆自己的分區（只看位置）；它的子圖層（「角名.區代號」）一定要在 ``layer_impedances`` 裡，
    沒給就停，不退回側牆的值。能量照長方體那一路逐個純量 ``float(abs(value) ** 2)``。
    """
    if not candidates or any(not sources or not receivers for sources, receivers in candidates.values()):
        raise ValueError("候選、聲源與座位都不能是空的")
    declared = {(Wall.from_name(wall), cell.id) for wall, cells in (zones or {}).items() for cell in cells}
    stray = sorted(f"{wall.wall_name()}.{name}" for wall, rows in (zone_impedances or {}).items() for name in rows
                   if (wall, name) not in declared)
    if stray:
        # 給了阻抗卻不在分區清單裡的區不會進網格；悄悄略過會讓結果跟沒給一樣（#1458 回頭審）。
        raise ValueError(f"zone_impedances 有分區清單裡沒有的區：{'、'.join(stray)}")
    weld_m = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    room = (zoned_room_shell(plan, frame.room.Lz, limits, frame, zones or {}, snap_m=weld_m, corner_zones=corner_zones)
            if zones or corner_zones else plan.room_shell(frame.room.Lz, limits, frame=frame))
    mesh = generate_room_shell_mesh(
        room, weld_m=weld_m, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=sound_speed_m_s,
        random_seed=FEM_MESH_RANDOM_SEED)
    operators = assemble_shell_operators(mesh)
    own = layer_impedances or {}
    # 房間殼裡有、網格焊接後整塊消失的圖層（比焊接距離還窄的分區角）不算錯：它在網格上沒有面積，阻抗用不到。
    # 只認房間殼裡也沒有的才擋——第一版連前者也擋，反射那一路留著的窄區讓整個方案在求解前被拒（Astra 再審 #1470 r1-3）。
    unknown = sorted(set(own) - {triangle.layer for triangle in room.shell})
    if unknown:
        raise ValueError(f"layer_impedances 有房間殼裡沒有的圖層：{unknown}")
    layers = {name: own[name] if name in own else _layer_impedance(name, frame, wall_impedances, zone_impedances)
              for name in mesh.layer_names}
    # 全部候選的聲源一起解：每頻只分解一次；不同候選的座位彼此不配對，取值時只挑自己的。
    pressures = solve_shell_responses_many(
        operators, layer_impedances=layers,
        sources={(c, n): p.as_tuple() for c, (sources, _) in candidates.items() for n, p in sources.items()},
        receivers={(c, n): p.as_tuple() for c, (_, receivers) in candidates.items() for n, p in receivers.items()},
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        frequency_indices=frequency_indices)
    return cast(dict[str, dict[tuple[str, str], tuple[float, ...]]], {candidate: {(source, receiver): FemEnergyValues(
                            tuple(float(abs(value) ** 2)
                                  for value in pressures[(candidate, source), (candidate, receiver)]),
                            pressures[(candidate, source), (candidate, receiver)])
                        for source in sources for receiver in receivers}
            for candidate, (sources, receivers) in candidates.items()})


def _layer_impedance(name: str, frame: PlanFrame, wall_impedances: FrequencyWallImpedances,
                     zone_impedances: FrequencyZoneImpedances | None,
                     ) -> Impedance | None | Sequence[Impedance | None]:
    """沒自己給的圖層：給了 ``zone_impedances`` 時分區子圖層照那一區（缺了就停），其餘照外框那一面。
    斜牆分區的子圖層（#2026）沒有外框那一格可以退，缺了就停。"""
    if zone_of(name) is not None and plan_wall_of(name) in CORNERS:
        raise ValueError(f"斜牆分區圖層 {name} 沒有阻抗（layer_impedances 要給齊斜牆每一區）")
    wall = Wall.from_name(frame.box_wall(plan_wall_of(name)))
    zone = zone_of(name)
    if zone is None or zone_impedances is None:
        return wall_impedances[wall]
    rows = zone_impedances.get(wall, {})
    if zone not in rows:
        raise ValueError(f"分區圖層 {name} 沒有阻抗（外框 {wall.wall_name()} 那一面沒有 {zone} 這一區）")
    return rows[zone]
