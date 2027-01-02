"""多候選共用一張正式網格與頻域分解；能量逐個純量計算保留末位。

回傳值仍是能量 tuple；:class:`FemEnergyValues` 額外帶著同批複數聲壓供報表逐點保存（#434），
能量排序、逐位公式與計分都不變。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NotRequired, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import CORNERS, PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import ZoneBox, ZoneCell, plan_wall_of, zone_layer, zone_of, zoned_room_shell, zones_too_narrow
from aosr.geometry.room_shell import RoomShell
from aosr.geometry.room_shell_mesh import (
    HARD_SIDE_LAYER, LinedRoomMesh, ShellMesh, covered_layer, generate_lined_room_mesh, generate_room_shell_mesh, lining_interfaces,
    lining_space, points_in_linings, points_off_air, points_out_of_carved,
)
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import MeshRectangle, checked_partitions, generate_shoebox_mesh
from aosr.physics.fem_shell import (
    MediumRegion, ShellOperators, assemble_shell_operators, field_probe, solve_shell_responses_many,
)
from aosr.physics.fem_sheets import with_sheets
from aosr.physics.fem_helmholtz import (
    FrequencyWallImpedances, FrequencyZoneImpedances, Impedance, assemble_p2_operators, point_source_load,
)
from aosr.physics.fem_sweep_systems import solve_frequency_responses_many
from aosr.physics.plan_linings import PlanLining, Row, lining_address
from aosr.geometry.report_plan import plan_limits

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


@dataclass(frozen=True)
class FieldTap:
    """求解時順手在取樣點上取聲壓（結果頁的聲壓場，#2168）：``points`` 是 (N, 3) 的房間座標，``record`` 每頻每個聲源叫一次
    （第幾個頻點, 聲源, 每一點的複數聲壓），只叫 ``indices`` 那幾頻。落在挖掉的貼材裡的點取前表面外 ``inset_m`` 那裡的聲壓；
    前面被對面的貼材或牆封死、沒有空氣的點，聲壓剛好是 0（有空氣的點解出來不會剛好是 0）。"""

    points: NDArray[np.float64]
    indices: frozenset[int]
    record: Callable[[int, str, NDArray[np.complex128]], None]
    inset_m: float


def solve_fem_energies_many(
    *, room: Room, candidates: Candidates, wall_impedances: FrequencyWallImpedances,
    frequencies_hz: Sequence[float], density_kg_m3: float, sound_speed_m_s: float,
    frequency_indices: Sequence[int] | None = None,
    partitions: Mapping[Wall, tuple[MeshRectangle, ...]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None,
    linings: Mapping[str, PlanLining] | None = None,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """建一次正式 300 Hz 網格與 P2，各候選只讀自己的座位，不組二維右側。

    複數聲壓先由求解器存為 complex128，再逐元素 float(abs(value) ** 2)；
    numpy 整批 abs 與平方的最後一位不同，不能代換這條純量公式。

    ``linings`` 是牆上佔體積的貼材（#2168），給了就交給 :func:`solve_lined_box_energies_many`；沒有貼材的房間完全走
    原本這條路，網格、矩陣與結果逐位不變。
    """
    if linings:
        return solve_lined_box_energies_many(
            room=room, candidates=candidates, wall_impedances=wall_impedances, frequencies_hz=frequencies_hz,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, frequency_indices=frequency_indices,
            partitions=partitions, zone_impedances=zone_impedances, linings=linings)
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


def solve_lined_box_energies_many(
    *, room: Room, candidates: Candidates, wall_impedances: FrequencyWallImpedances, frequencies_hz: Sequence[float],
    density_kg_m3: float, sound_speed_m_s: float, linings: Mapping[str, PlanLining],
    frequency_indices: Sequence[int] | None = None,
    partitions: Mapping[Wall, tuple[MeshRectangle, ...]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None, field: FieldTap | None = None,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """牆上貼了材料的長方形房間（#2168）：當成零切角、零內推的平面，貼材的體積整套交給 :func:`solve_plan_fem_energies_many`
    （#2167），不另寫一份。前牆固定取 ``x0``，圖層照外框牆名對回來。最短牆長是平面描法的產品界線，長方形房間沒有這條
    限制，只要牆比焊接距離長。"""
    checked_partitions(room, partitions or {})
    frame = PlanFrame("x0", room)
    weld_m = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    return solve_plan_fem_energies_many(
        plan=PlanWalls.rectangle(*frame.depth_width()), frame=frame, limits=replace(plan_limits(), min_wall_m=weld_m),
        candidates=candidates, wall_impedances=wall_impedances, frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3,
        sound_speed_m_s=sound_speed_m_s, frequency_indices=frequency_indices,
        zones={wall.wall_name(): tuple(ZoneCell(*cell) for cell in cells) for wall, cells in (partitions or {}).items()} or None,
        zone_impedances=zone_impedances or None, linings=linings, field=field, box_names=True)


class CornerZoneArguments(TypedDict):
    """:func:`solve_plan_fem_energies_many` 的斜牆分區那一格（#2026）：沒分區就不出現。"""
    corner_zones: NotRequired[Mapping[str, Sequence[ZoneBox]]]


def corner_zone_arguments(corner_zones: Mapping[str, Sequence[ZoneBox]] | None) -> CornerZoneArguments:
    """有斜牆分區才帶 ``corner_zones``；沒有就是空的，呼叫端收到的引數跟沒有這一格以前逐字一樣
    （搜尋與第二階段的有限元素替身照舊名寫死引數，#2026 雲端回歸）。"""
    return CornerZoneArguments(corner_zones=corner_zones) if corner_zones else CornerZoneArguments()


class LiningArguments(TypedDict):
    """:func:`solve_plan_fem_energies_many` 與 :func:`solve_fem_energies_many` 的貼材那一格（#2167、#2168）：沒貼材就不出現。"""
    linings: NotRequired[Mapping[str, PlanLining]]


def lining_arguments(linings: Mapping[str, PlanLining]) -> LiningArguments:
    """有貼材才帶 ``linings``；沒有就是空的，呼叫端送出的引數跟沒有這一格以前逐字一樣（同 :func:`corner_zone_arguments`）。"""
    return LiningArguments(linings=linings) if linings else LiningArguments()


class _MediumArguments(TypedDict):
    regions: NotRequired[Sequence[MediumRegion]]
    observe: NotRequired[Callable[[int, tuple[str, str], NDArray[np.complex128]], None]]


LayerRow = Impedance | None | Sequence[Impedance | None]


def solve_plan_fem_energies_many(
    *, plan: PlanWalls, frame: PlanFrame, limits: PlanLimits, candidates: Candidates,
    wall_impedances: FrequencyWallImpedances, frequencies_hz: Sequence[float], density_kg_m3: float,
    sound_speed_m_s: float, frequency_indices: Sequence[int] | None = None,
    layer_impedances: Mapping[str, Impedance | None | Sequence[Impedance | None]] | None = None,
    zones: Mapping[str, Sequence[ZoneBox]] | None = None,
    zone_impedances: FrequencyZoneImpedances | None = None,
    corner_zones: Mapping[str, Sequence[ZoneBox]] | None = None,
    linings: Mapping[str, PlanLining] | None = None, field: FieldTap | None = None, box_names: bool = False,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """非長方形房間（票 #1403）：平面描出的直立牆房間殼切一次網格，各候選只讀自己的座位。

    網格的頻率上限、每波長格數與亂數種子跟長方體那一路同一組常數；每面平面牆的阻抗照
    :meth:`PlanFrame.box_wall` 取外框那一面的值（第一階段六面同一個阻抗，所以怎麼對都一樣），
    ``layer_impedances`` 給了的圖層（斜牆自己的材料，第四刀 a2；分區的子圖層，第四刀 d）用它的。
    ``zones`` 是外框牆名對矩形分區（只看位置），給了就照分區切開房間殼（:func:`~aosr.geometry.plan_zones.zoned_room_shell`）；
    分區子圖層沒在 ``layer_impedances`` 裡的，照 ``zone_impedances``（外框牆 → 區代號 → 阻抗，有限元素分片那一路，#1455）取。
    ``corner_zones``（#2026）是角名對斜牆自己的分區（只看位置）；它的子圖層（「角名.區代號」）一定要在 ``layer_impedances`` 裡，
    沒給就停，不退回側牆的值。能量照長方體那一路逐個純量 ``float(abs(value) ** 2)``。

    ``linings``（#2167）是貼在原牆上的材料（:func:`~aosr.physics.plan_linings.plan_linings`，鍵是材料寫在哪裡）：貼材照
    真的厚度從那面牆往房間裡長出來。照體積算的是網格裡另外的介質，那面牆改套貼材背後的阻抗；沒有體積模型的從房間裡
    挖掉，前表面套整塊的阻抗、側邊是硬的；布是介面上的壓力跳躍。喇叭或座位落在貼材裡就停：切網格前照同一份幾何先看，
    切完再用網格核一次。沒有貼材落在房間殼上時，網格、矩陣與結果跟沒有這一格逐位相同。

    ``field`` 給了就在同一次求解裡順手取取樣點的聲壓（:class:`FieldTap`，#2168），能量不受影響。
    ``box_names`` 讓喇叭座位落在貼材裡的訊息寫外框牆名（長方形房間的方案沒有「前牆、左牆」這種寫法）。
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
    own = layer_impedances or {}
    shell_layers = tuple(dict.fromkeys(triangle.layer for triangle in room.shell))
    _refuse_lost_linings(linings or {}, plan, limits, frame, zones or {}, shell_layers, weld_m)
    lined = _lined_layers(linings or {}, shell_layers, frame, own, zones=zones or {}, corner_zones=corner_zones or {})
    sheet_rows: dict[str, LayerRow] = {}
    if lined:
        volume = _lined_mesh(room, lined, candidates, weld_m=weld_m, sound_speed_m_s=sound_speed_m_s,
                             names={layer: lining_address(layer, frame, own) for layer in lined} if box_names else {})
        media = _MediumArguments(regions=_medium_regions(volume, lined))
        faces = {f"{layer} 的布 {index}": (interface, lined[layer].sheets[index].impedance)
                 for (layer, index), interface in lining_interfaces(
                     volume, {layer: [sheet.depth_m for sheet in lining.sheets] for layer, lining in lined.items()}).items()}
        sheet_rows = {name: row for name, (_, row) in faces.items()}
        mesh = volume.mesh
        operators = with_sheets(assemble_shell_operators(mesh), volume, {name: face for name, (face, _) in faces.items()},
                                {name: row for name, (_, row) in faces.items()})
    else:
        mesh = generate_room_shell_mesh(
            room, weld_m=weld_m, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ, elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
            sound_speed_m_s=sound_speed_m_s, random_seed=FEM_MESH_RANDOM_SEED)
        media = _MediumArguments()
        operators = assemble_shell_operators(mesh)
    # 房間殼裡有、網格焊接後整塊消失的圖層（比焊接距離還窄的分區角）不算錯：它在網格上沒有面積，阻抗用不到。
    # 只認房間殼裡也沒有的才擋——第一版連前者也擋，反射那一路留著的窄區讓整個方案在求解前被拒（Astra 再審 #1470 r1-3）。
    unknown = sorted(set(own) - set(shell_layers))
    if unknown:
        raise ValueError(f"layer_impedances 有房間殼裡沒有的圖層：{unknown}")

    def bare(name: str) -> LayerRow:
        return own[name] if name in own else _layer_impedance(name, frame, wall_impedances, zone_impedances)

    layers = {name: _backing_impedance(name, lined, bare) if lined else bare(name) for name in mesh.layer_names} | sheet_rows
    if field is not None:
        media["observe"] = _observer(field, operators, room, mesh, lined, weld_m)
    # 全部候選的聲源一起解：每頻只分解一次；不同候選的座位彼此不配對，取值時只挑自己的。
    pressures = solve_shell_responses_many(
        operators, layer_impedances=layers,
        sources={(c, n): p.as_tuple() for c, (sources, _) in candidates.items() for n, p in sources.items()},
        receivers={(c, n): p.as_tuple() for c, (_, receivers) in candidates.items() for n, p in receivers.items()},
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        frequency_indices=frequency_indices, **media)
    return cast(dict[str, dict[tuple[str, str], tuple[float, ...]]], {candidate: {(source, receiver): FemEnergyValues(
                            tuple(float(abs(value) ** 2)
                                  for value in pressures[(candidate, source), (candidate, receiver)]),
                            pressures[(candidate, source), (candidate, receiver)])
                        for source in sources for receiver in receivers}
            for candidate, (sources, receivers) in candidates.items()})


def _observer(field: FieldTap, operators: ShellOperators, room: RoomShell, mesh: ShellMesh,
              lined: Mapping[str, PlanLining], weld_m: float) -> Callable[[int, tuple[str, str], NDArray[np.complex128]], None]:
    """把 :class:`FieldTap` 換成求解器每頻要叫的那一支；取值矩陣只組一次，封死的點不進矩陣（全部封死就沒有矩陣）。"""
    points, carved = field.points, {layer for layer, lining in lined.items() if lining.carved()}
    sealed = np.zeros(len(points), dtype=np.bool_)
    if carved:
        space = lining_space(room, {layer: lining.ends_m() for layer, lining in lined.items()}, weld_m=weld_m)
        points, sealed = points_out_of_carved(space, carved, points, mesh, inset_m=field.inset_m)
    probe = None if sealed.all() else field_probe(operators, points[~sealed])

    def observe(index: int, source: tuple[str, str], solution: NDArray[np.complex128]) -> None:
        if index in field.indices:
            pressures = np.zeros(len(sealed), dtype=np.complex128)
            if probe is not None:
                pressures[~sealed] = probe @ solution
            field.record(index, source[1], pressures)

    return observe


def _refuse_lost_linings(linings: Mapping[str, PlanLining], plan: PlanWalls, limits: PlanLimits, frame: PlanFrame,
                         zones: Mapping[str, Sequence[ZoneBox]], shell_layers: Sequence[str], weld_m: float) -> None:
    """貼了有厚度的材料、卻窄到會被併線吃掉的分區就停：悄悄當成裸牆，喇叭落在貼材裡也會放行（#2168 審查）。"""
    if not linings or not zones:
        return
    narrow = zones_too_narrow(plan, frame.room.Lz, limits, frame, zones, shell_layers, snap_m=weld_m)
    lost = [address for address in narrow if address in linings]
    if lost:
        raise ValueError(f"分區 {'、'.join(lost)} 貼了有厚度的材料，但在這間房裡太窄（或太矮），低頻網格撐不起它的體積：區界彼此或離牆邊"
                         f"不到網格焊接距離的兩倍（{2.0 * weld_m:g} m）就併成同一條；請加寬，或併進隔壁區")


def _lined_layers(linings: Mapping[str, PlanLining], shell_layers: Sequence[str], frame: PlanFrame,
                  own: Mapping[str, object], *, zones: Mapping[str, Sequence[ZoneBox]],
                  corner_zones: Mapping[str, Sequence[ZoneBox]]) -> dict[str, PlanLining]:
    """房間殼每個圖層貼了哪一塊貼材。鍵不是這間房宣告過的牆、區或斜牆就停：悄悄略過會讓貼材不見。
    宣告過但整塊裁到平面外的區不算錯，它在房間殼裡沒有面；看得到卻窄到被併掉的由 :func:`_refuse_lost_linings` 擋。"""
    if not linings:
        return {}
    declared = {wall.wall_name() for wall in Wall.all()} - set(zones) | (set(CORNERS) & set(shell_layers))
    declared |= {zone_layer(name, cell.id) for name, cells in (*zones.items(), *corner_zones.items()) for cell in cells}
    stray = sorted(set(linings) - declared)
    if stray:
        raise ValueError(f"貼材貼在這間房沒有的牆或分區：{'、'.join(stray)}")
    found = {}
    for layer in shell_layers:
        address = lining_address(layer, frame, own)
        if address in linings:
            found[layer] = linings[address]
    return found


def _lined_mesh(room: RoomShell, lined: Mapping[str, PlanLining], candidates: Candidates, *, weld_m: float,
                sound_speed_m_s: float, names: Mapping[str, str]) -> LinedRoomMesh:
    """切貼了材料的房間，喇叭與座位都要在房間空氣裡；落在貼材的深度範圍（含剛好碰到表面）就停，點名是哪一支、哪一塊。

    切之前照切網格用的同一份幾何先看一次（不必等網格），切完再看每一點落在哪個四面體：兩邊講的不一樣時，以網格為準。
    ``names`` 是訊息裡圖層改用的名字，沒給就寫圖層名。
    """
    depths = {layer: lining.ends_m() for layer, lining in lined.items()}
    points = {f"{kind} {name}" if len(candidates) == 1 else f"方案 {candidate} 的{kind} {name}": point.as_tuple()
              for candidate, (sources, receivers) in candidates.items()
              for kind, items in (("喇叭", sources), ("座位", receivers)) for name, point in items.items()}

    def refuse(hits: Iterable[tuple[str, str]]) -> None:
        text = "；".join(f"{name} 在 {names.get(layer, layer)} 的貼材裡（厚 {depths[layer][-1]:g} m）" for name, layer in hits)
        if text:
            raise ValueError(f"喇叭與座位不能落在牆面貼材的厚度裡：{text}。請往房間裡移，或換薄一點的貼材")

    refuse(points_in_linings(lining_space(room, depths, weld_m=weld_m), points, tol_m=weld_m))
    volume = generate_lined_room_mesh(
        room, depths_m=depths, weld_m=weld_m, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=sound_speed_m_s,
        random_seed=FEM_MESH_RANDOM_SEED, carved={layer for layer, lining in lined.items() if lining.carved()})
    off = points_off_air(volume, points)
    refuse((name, layer) for name, layer in off.items() if layer is not None)
    if off:
        raise ValueError(f"喇叭與座位要在房間的空氣裡，這幾個不在低頻網格裡：{'、'.join(off)}")
    return volume


def _medium_regions(volume: LinedRoomMesh, lined: Mapping[str, PlanLining]) -> tuple[MediumRegion, ...]:
    """貼材裡的棉變成一塊塊介質：同一種棉不管貼在哪面牆併成一塊；空腔就是空氣，不必另外疊。"""
    groups: dict[tuple[Row, Row], list[int]] = {}
    for index, domain in enumerate(volume.domains):
        layer = lined[domain.layer].layers[domain.index]
        if layer.kind == "fluid":
            groups.setdefault((layer.stiffness, layer.mass), []).append(index)
    return tuple(MediumRegion(np.flatnonzero(np.isin(volume.tetrahedron_domain, indices)).astype(np.int64), stiffness, mass)
                 for (stiffness, mass), indices in groups.items())


def _backing_impedance(name: str, lined: Mapping[str, PlanLining], bare: Callable[[str], LayerRow]) -> LayerRow:
    """有貼材的房間，外殼一片要套的阻抗（``name`` 是 :class:`LinedRoomMesh` 的圖層名）。

    叫貼材圖層名的那一片照那塊貼材的 ``face``（照體積算的是背後的牆，挖掉的是前表面）；挖掉的貼材露出來的側邊不進聲、
    是硬的；前面是別塊棉或空腔（角落）時，背後是這面牆貼上去之前的原牆；沒貼材的牆照舊。"""
    if name == HARD_SIDE_LAYER:
        return None
    layer, owner = covered_layer(name)
    if layer not in lined:
        return bare(layer)
    return lined[layer].face if owner is None else lined[layer].wall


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
