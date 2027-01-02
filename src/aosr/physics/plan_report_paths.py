"""非長方形房間（票 #1403）的路徑表、反射時間窗與平行牆篩檢：輸出跟長方體那一路同一型。

- 路徑表一列的定義照 :func:`aosr.physics.report_path_table.build_path_table`：``(1−散射)^階數 × |路徑壓力|² ÷
  |同頻點直達壓力|²``，散射是報表那一格房間合成散射；路徑壓力用房間殼鏡像法（:mod:`aosr.physics.shell_paths`）。
- 到達方向：接收點指向最後一個反射點（跟指向鏡像源是同一個方向）；出發方向取房間殼路徑表那一格。
- 牆名：前後左右與地板天花用外框那一面的名字，四個角的斜牆用平面的名字（:func:`report_wall_name`）；
  次序跟長方體一樣從接收點那一側往回列。
- 時間窗：沒算的路徑最早多早到，用 :func:`~aosr.physics.shell_paths.shell_window_paths` 的鏡像距離下界與光束窗證明。
- 平行牆篩檢：只收真的平行的那幾對（前後、地板天花一定平行；兩面側牆推得不平行就不收，寫進 ``non_parallel_pairs``）。
  四個角的斜牆不進篩檢。

- 家具與天雲（第四刀 b）：牆面列乘家具的板邊遮擋倍率（不刪列，中心線被擋的序列另列）；家具一次反射列接在最後，
  用長方體那一路同一支（:func:`~aosr.physics.report_path_table._furniture_rows`），不乘整房散射。時間窗只減弱牆面列。

還不收牆面分區（呼叫端在門口擋）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np

from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shell_faces import FloatArray, ShellFaces
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.furniture_scene import FurnitureLaneInputs
from aosr.physics.plan_furniture import path_transmission, unblocked_paths
from aosr.physics.plan_layer_materials import PlanLayerMaterials, plan_wall_materials
from aosr.physics.report_path_table import (
    FURNITURE_MODEL, DirectionAnglesData, PathRowData, PathTableData, _furniture_materials, _furniture_rows, mean_loss_db,
)
from aosr.geometry.report_plan import CornerMaterials, PlanCornerMaterial, RoomPlan
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.geometry.report_surfaces import ZonesByWall
from aosr.physics.room_paths import SUPPORTED_MAX_ORDER
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_paths import BounceImpedance, ShellPathTable, path_pressures, shell_order_lower_bound_m, shell_path_table, shell_window_paths
from aosr.geometry.source_axis import SourceModel, speaker_axis
from aosr.physics.source_directivity import off_axis_degrees, pressure_factor_for_direction
from aosr.physics.three_lane_report_plan import PlanRoom, layer_impedance_rows, plan_faces, report_wall_name


PairAxis = Literal["x", "y", "z"]
_SCREEN_AXES: tuple[tuple[PairAxis, tuple[str, str]], ...] = (("x", ("x0", "xL")), ("y", ("y0", "yL")), ("z", ("floor", "ceiling")))


ImpedanceTable = np.ndarray[tuple[int, int], np.dtype[np.complex128]]


class PlanImpedance(NamedTuple):
    """每個圖層在報表軸上的垂直入射阻抗與材料；只看房間與材料，同一個候選的路徑表與時間窗共用，不准改。

    路徑表與時間窗的每一次反彈照自己的入射角從 ``bounces`` 求阻抗（#2077）；``table`` 給不隨角度變的材料用。"""

    frequencies_hz: tuple[float, ...]
    layers: tuple[str, ...]
    table: ImpedanceTable
    bounces: BounceSurfaces

    def along(self, paths: ShellPathTable) -> BounceImpedance:
        """這張路徑表每一次反彈的阻抗。"""
        return self.bounces.along(paths, self.table, self.frequencies_hz)


def plan_impedance(*, plan: RoomPlan, room_m: Room, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                   surface_zones_by_wall: ZonesByWall | None, frequencies_hz: tuple[float, ...],
                   density_kg_m3: float, sound_speed_m_s: float) -> PlanImpedance:
    """路徑表與時間窗用的阻抗表；逐對重算時也走這一支，所以共用與重算逐位相同。"""
    room = PlanRoom.of(plan, room_m, surface_zones_by_wall)
    faces = plan_faces(room)
    walls = plan_wall_materials(materials_by_wall, surface_zones_by_wall)
    layers = PlanLayerMaterials.of(room.frame, faces.layers, plan.corner_materials, room.zone_map(), room.corner_zone_map())
    return PlanImpedance(frequencies_hz, faces.layers, _impedance_table(
        room, faces, walls, frequencies_hz, density_kg_m3, sound_speed_m_s, plan.corner_materials),
        layers.bounce_surfaces(walls, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s))


def _checked(given: PlanImpedance, faces: ShellFaces, frequencies_hz: tuple[float, ...]) -> PlanImpedance:
    if given.layers != faces.layers or given.frequencies_hz != frequencies_hz:
        raise ValueError("共用的阻抗表跟這一次的圖層或頻率軸不同")
    return given


def _impedance_table(room: PlanRoom, faces: ShellFaces, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                     frequencies_hz: tuple[float, ...], density_kg_m3: float, sound_speed_m_s: float,
                     corner_materials: CornerMaterials | None) -> ImpedanceTable:
    rows = layer_impedance_rows(room, faces.layers, materials_by_wall, frequencies_hz,
                                density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
                                corner_materials=corner_materials)
    table = np.empty((len(faces.layers), len(frequencies_hz)), dtype=np.complex128)
    for index, layer in enumerate(faces.layers):
        value = rows[layer]
        table[index] = value if isinstance(value, float) else np.asarray(value, dtype=np.complex128)
    return table


def _unit(vector: np.ndarray[tuple[int], np.dtype[np.float64]]) -> tuple[float, float, float]:
    norm = float(np.linalg.norm(vector))
    return (float(vector[0]) / norm, float(vector[1]) / norm, float(vector[2]) / norm)


def _rows(room: PlanRoom, paths: ShellPathTable, impedance: BounceImpedance, *,
          source_model: SourceModelSpec, frequencies_hz: tuple[float, ...], scattering_coefficient: tuple[float, ...],
          sound_speed_m_s: float, rho_c: float,
          transmission: FloatArray | None = None) -> tuple[tuple[PathRowData, ...], tuple[float, ...]]:
    """（路徑表每一列（第 0 列是直達）, 同頻點直達能量）；能量相對同頻點直達。``transmission`` 是家具遮擋的逐頻聲壓倍率。"""
    pressure = path_pressures(paths, impedance, rho_c, sound_speed_m_s, np.asarray(frequencies_hz))
    if transmission is not None:
        pressure = pressure * transmission
    chosen = directivity_to_apply(source_model)
    source, receiver = Point(*paths.source), np.asarray(paths.receiver)
    axis = None if chosen is None else speaker_axis(source, chosen[1])
    if chosen is not None:
        pressure = pressure * np.stack([pressure_factor_for_direction(
            tuple(float(x) for x in direction), frequencies_hz, SourceModel.TWO_PARAMETER,
            source=source, aim=chosen[1], params=chosen[0]) for direction in paths.departure])
    direct = np.abs(pressure[0]) ** 2
    keep = np.asarray(scattering_coefficient)
    rows: list[PathRowData] = []
    for index in range(paths.path_count):
        order = int(paths.order[index])
        toward = (np.asarray(paths.source) if order == 0 else paths.bounce_points[index, order - 1]) - receiver
        vector = _unit(toward)
        dx, dy, dz = vector
        relative = (1.0 - keep) ** order * np.abs(pressure[index]) ** 2 / direct
        rows.append(PathRowData(
            order=order, wall_sequence=_wall_sequence(room, paths, index),
            delay_s=float(paths.dist_m[index]) / sound_speed_m_s, distance_m=float(paths.dist_m[index]),
            direction_vector=vector,
            direction_angles=DirectionAnglesData(math.degrees(math.atan2(dy, dx)),
                                                 math.degrees(math.atan2(dz, math.hypot(dx, dy)))),
            departure_off_axis_deg=None if axis is None else off_axis_degrees(
                tuple(float(x) for x in paths.departure[index]), axis),
            relative_direct_energy=tuple(float(value) for value in relative),
        ))
    return tuple(rows), tuple(float(value) for value in direct)


# 同一個反彈點連撞的幾面照長方體那一路的固定排列（Wall 的宣告次序），四個角的斜牆排在後面。
_FIXED_ORDER: tuple[str, ...] = tuple(wall.wall_name() for wall in Wall.all()) + CORNERS


def _wall_sequence(room: PlanRoom, paths: ShellPathTable, index: int) -> tuple[str, ...]:
    """跟長方體同一個次序（WALL_SEQUENCE_ORDER）：從接收點那一側往回列，房間殼的表是從聲源那一側數起；
    同一個反彈點（交線、角落）連撞的幾面相鄰並列、照牆的固定排列，不照房間殼鏡射的先後。

    「同一點」跟長方體那一路一樣只認真的同一點：房間殼兩次反射各自算交點，正好過交線時只差浮點捨入
    （幾個 ulp），所以只收差在外框最長邊的 64 個機器 ε 以內的；靠近交線但不同的兩點照鏡射先後列。"""
    order = int(paths.order[index])
    names = [report_wall_name(room, paths.layers[int(layer)]) for layer in paths.bounce_layer[index, :order][::-1]]
    points = paths.bounce_points[index, :order][::-1]
    box = room.frame.room
    same_point_m = 64.0 * float(np.finfo(np.float64).eps) * max(box.Lx, box.Ly, box.Lz)
    sequence: list[str] = []
    group: list[str] = []
    for position, name in enumerate(names):
        if group and float(np.linalg.norm(points[position] - points[position - 1])) > same_point_m:
            sequence += sorted(group, key=_FIXED_ORDER.index)
            group = []
        group.append(name)
    return tuple(sequence + sorted(group, key=_FIXED_ORDER.index))


def plan_path_table(*, plan: RoomPlan, room_m: Room, source: Point, receiver: Point, sound_speed_m_s: float,
                    density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                    frequencies_hz: tuple[float, ...], scattering_coefficient: tuple[float, ...],
                    reflection_order_k: int, source_model: SourceModelSpec,
                    furniture: FurnitureLaneInputs | None = None,
                    surface_zones_by_wall: ZonesByWall | None = None,
                    impedance: PlanImpedance | None = None) -> PathTableData:
    """非長方形房間的路徑表：直達＋ ``reflection_order_k`` 階以內每一條看得到的鏡面路徑（被家具擋的照頻率減弱），家具列接在最後。
    ``impedance`` 是同一間房、同一組材料已經算好的阻抗表（:func:`plan_impedance`），沒給就在這裡算。"""
    if len(frequencies_hz) != len(scattering_coefficient):
        raise ValueError("路徑表的頻率軸與散射係數數量不同")
    metadata = _furniture_materials(furniture)
    room = PlanRoom.of(plan, room_m, surface_zones_by_wall)
    faces = plan_faces(room)
    every = shell_path_table(faces, source.as_tuple(), receiver.as_tuple(), max_order=reflection_order_k,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    paths, blocked = unblocked_paths(every, furniture, direct_message="直達路徑不存在或被家具擋住，不符合擺位要求：")
    shared = impedance if impedance is not None else plan_impedance(
        plan=plan, room_m=room_m, materials_by_wall=materials_by_wall, surface_zones_by_wall=surface_zones_by_wall,
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    checked = _checked(shared, faces, frequencies_hz)
    rho_c = density_kg_m3 * sound_speed_m_s
    transmission = path_transmission(paths, furniture, frequencies_hz, c=sound_speed_m_s)
    rows, direct_energy = _rows(room, paths, checked.along(paths), source_model=source_model, frequencies_hz=frequencies_hz,
                                scattering_coefficient=scattering_coefficient, sound_speed_m_s=sound_speed_m_s, rho_c=rho_c,
                                transmission=transmission)
    if furniture is not None:
        rows += _furniture_rows(furniture, source, receiver, direct_energy, source_model,
                                frequencies_hz, rho_c, sound_speed_m_s)
    return PathTableData(
        reflection_order_k=reflection_order_k, frequencies_hz=frequencies_hz,
        scattering_coefficient=scattering_coefficient, source_model_kind=source_model.kind, rows=rows,
        furniture_ids=None if metadata is None else tuple(item.furniture_id for item in metadata),
        furniture_model=None if metadata is None else FURNITURE_MODEL,
        blocked_wall_paths=None if metadata is None else tuple(
            _wall_sequence(room, every, int(index)) for index in np.flatnonzero(blocked)),
        blocked_wall_path_loss_db=None if metadata is None or transmission is None else mean_loss_db(transmission[blocked]),
        furniture_materials=metadata)


def plan_window_rows(*, plan: RoomPlan, room_m: Room, source: Point, receiver: Point, sound_speed_m_s: float,
                     density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                     frequencies_hz: tuple[float, ...], scattering_coefficient: tuple[float, ...],
                     reflection_order_k: int, source_model: SourceModelSpec, window_s: float,
                     furniture: FurnitureLaneInputs | None = None, surface_zones_by_wall: ZonesByWall | None = None,
                     impedance: PlanImpedance | None = None,
                     ) -> tuple[tuple[PathRowData, ...], int, float, float | None]:
    """時間窗補算：（K 階以上、窗內的有效路徑列, 補到第幾階, 直達延遲, 沒算的路徑最早相對直達多久到；證明不了是 None）。

    有家具時只減弱牆面列、不加家具列（同長方體那一路）；減弱不改到達時間，窗外證明照舊。
    ``impedance`` 同 :func:`plan_path_table`。"""
    room = PlanRoom.of(plan, room_m, surface_zones_by_wall)
    faces = plan_faces(room)
    # 直達延遲跟路徑表直達那一列同一個算法（評分會逐位對兩邊）。
    direct_delay = float(np.linalg.norm(np.asarray(receiver.as_tuple()) - np.asarray(source.as_tuple()))) / sound_speed_m_s
    # 剪枝的上限放寬一個長度容差：剛好在窗邊的路徑換成公尺再比會差一個捨入，被剪掉就漏了一列；
    # 留下來的照樣用跟列同一個算法（延遲相減）判在不在窗內，剪掉的一定在窗外。
    found = shell_window_paths(faces, source.as_tuple(), receiver.as_tuple(), from_order=reflection_order_k,
                               max_length_m=(direct_delay + window_s) * sound_speed_m_s + SHELL_GEOMETRY_TOL_M,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    table, _ = unblocked_paths(found.table, furniture, direct_message="直達路徑被家具擋住，不符合擺位要求：")
    shared = impedance if impedance is not None else plan_impedance(
        plan=plan, room_m=room_m, materials_by_wall=materials_by_wall, surface_zones_by_wall=surface_zones_by_wall,
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    checked = _checked(shared, faces, frequencies_hz)
    rows, _ = _rows(room, table, checked.along(table), source_model=source_model, frequencies_hz=frequencies_hz,
                 scattering_coefficient=scattering_coefficient, sound_speed_m_s=sound_speed_m_s,
                 rho_c=density_kg_m3 * sound_speed_m_s,
                 transmission=path_transmission(table, furniture, frequencies_hz, c=sound_speed_m_s))
    direct_delay = rows[0].delay_s
    kept = tuple(row for row in rows if row.order > reflection_order_k and row.delay_s - direct_delay <= window_s)
    bound = None if found.bound_m is None else found.bound_m / sound_speed_m_s - direct_delay
    return kept, found.reached_order, direct_delay, bound


def plan_next_order_delay_s(*, plan: RoomPlan, room_m: Room, source: Point, receiver: Point,
                            sound_speed_m_s: float, reflection_order_k: int) -> float | None:
    """篩檢那一格「第 K+1 階最早多早到」：第 K+1 階全部鏡像源最近的那一個（更高階也不會更早，見
    :func:`~aosr.physics.shell_paths.shell_window_paths`）；超過支援上限沒有資料。"""
    if reflection_order_k + 1 > SUPPORTED_MAX_ORDER:
        return None
    faces = plan_faces(PlanRoom.of(plan, room_m))
    bound = shell_order_lower_bound_m(faces, source.as_tuple(), receiver.as_tuple(), order=reflection_order_k + 1,
                                      tol_m=SHELL_GEOMETRY_TOL_M)
    return None if bound is None else bound / sound_speed_m_s


def plan_parallel_pairs(plan: RoomPlan, room_m: Room) -> tuple[dict[PairAxis, float], tuple[PairAxis, ...]]:
    """（真的平行的每一軸 → 兩面距離（m）, 不平行的軸）；軸照外框牆名（x0/xL、y0/yL、地板天花）。

    兩面的法線要正好反向（差在長度容差以內）才算平行；距離是兩個平面之間的垂直距離。
    """
    room = PlanRoom.of(plan, room_m)
    faces = plan_faces(room)
    plane_of_layer: dict[str, int] = {}
    for triangle, layer in enumerate(faces.layer_of):
        plane_of_layer.setdefault(report_wall_name(room, faces.layers[int(layer)]), int(faces.plane_of[triangle]))
    parallel: dict[PairAxis, float] = {}
    skewed: list[PairAxis] = []
    for axis, (first, second) in _SCREEN_AXES:
        a, b = plane_of_layer[first], plane_of_layer[second]
        if float(np.linalg.norm(faces.plane_normals[a] + faces.plane_normals[b])) <= room.limits.tolerance_m:
            parallel[axis] = -float(faces.plane_offsets[a] + faces.plane_offsets[b])
        else:
            skewed.append(axis)
    return parallel, tuple(skewed)
