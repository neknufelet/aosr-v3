"""非長方形房間（平面描出的房間殼，#1403 第四刀 e2）的六類常數：幾何那幾段換成三路報表房間殼那一路的同一份。

長方體那一路（:mod:`aosr.scoring._six_category_build`）的鏡像、晚期分格、體積與時間窗全照外框算；這裡每一段換成
:mod:`aosr.physics.three_lane_report_plan` 用的那一支，評分與 JAX（可微陣列）那一半只多接斜牆那幾欄：

- 路徑表：房間殼鏡像法（:func:`~aosr.physics.shell_paths.shell_path_table`），家具遮擋的逐頻倍率乘進指向性那一格；指向性照出發方向。
- 早期：每一次反彈照自己的入射角取 ``Z(f,θ)``（#2077），跟長方體那一路同一張角表：每個面片列出全部喇叭、座位與反射窗
  真的打到的角，設計面片由呼叫端照 ``angles_deg`` 求斜入射阻抗，整面固定斜牆的在這裡求好（``fixed_early``）。
- 晚期：房間殼的分格與形狀因子；一個材料圖層一列（「牆」那一軸），面積照平面算（Eyring、家具分母、空氣 4V/S）。
- 反射窗：房間殼路徑表接上窗內補算的高階列（:func:`~aosr.physics.shell_paths.shell_window_paths`），窗外證明同一個下界。
- 斜牆：第三階段照固定材質，不是設計面片（``fixed_*`` 那幾欄）；每一面切出來的斜牆都要自己給材質，
  不准跟著側牆走——側牆是設計面片，搜尋換了它的材料，斜牆不能偷偷跟著換。斜牆分了區（#2026）的那一角，
  每一區是一片設計面片（#2026 第二棒，面片代號「角名@區代號」，排在外框牆的面片之後）；只有整面斜牆在固定那幾欄。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aosr.config.air_absorption_environment import air_absorption_environment
from aosr.config.shell_lane import SHELL_FORM_FACTOR_SPLITS, SHELL_GEOMETRY_TOL_M, SHELL_PATCH_EDGE_M
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.geometry.shoebox import Point
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics import amplitude_jax as aj
from aosr.physics import geometric_early_jax as early
from aosr.physics.air_absorption import air_absorption_fraction
from aosr.physics.amplitude import CANONICAL_WALLS
from aosr.physics.furniture_scene import FurnitureLaneInputs
from aosr.physics.geometric_lane import _add_furniture_pressure
from aosr.physics.plan_furniture import path_transmission, unblocked_paths
from aosr.physics.plan_layer_materials import PlanLayerMaterials, plan_wall_materials
from aosr.physics.report_io import ReportInput, solver_inputs
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.physics.room_paths import SUPPORTED_MAX_ORDER
from aosr.physics.shell_bounce_impedance import angle_impedances, incidence_cosines
from aosr.physics.shell_late_energy import ShellLateGeometry, shell_late_geometry
from aosr.physics.shell_paths import ShellPathTable, shell_path_table, shell_window_paths
from aosr.geometry.source_axis import SourceModel
from aosr.physics.source_directivity import pressure_factor_for_direction
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces

Coverage = tuple[int, float, float | None]


@dataclass(frozen=True)
class PlanShell:
    """一間非長方形房間建六類常數要的幾何：平面房間、晚期分格、圖層對面片與各圖層的材料來源。"""

    room: PlanRoom
    layers: tuple[str, ...]
    late: ShellLateGeometry
    layer_patch: NDArray[np.int64]
    patch_ids: tuple[str, ...]
    fixed_patch_ids: tuple[str, ...]
    layer_materials: PlanLayerMaterials

    @property
    def all_patch_ids(self) -> tuple[str, ...]:
        return (*self.patch_ids, *self.fixed_patch_ids)


@dataclass(frozen=True)
class PlanPair:
    """一組喇叭與座位：六類那一型的路徑表（含指向性與家具聲壓）、每條路徑的到達方向、反射窗的覆蓋。"""

    early: early.EarlyPairTable
    directions: NDArray[np.float64]
    coverage: Coverage | None


def plan_shell(inputs: ReportInput, patch_ids: tuple[str, ...]) -> PlanShell:
    """圖層對面片：外框牆整面或它的分區、斜牆分區（「角名@區代號」）對設計面片（跟 ``boundary_patches`` 同序），
    整面斜牆接在後面當固定面片。"""
    plan = inputs.plan
    if plan is None:
        raise ValueError("這一支只收非長方形房間")
    room = PlanRoom.of(plan, inputs.room_m, inputs.surface_zones_by_wall)
    layers = plan_faces(room).layers
    corners = tuple(layer for layer in layers if plan_wall_of(layer) in CORNERS)
    # 斜牆分了區（#2026）的那一角：每一區都是自己給材料的固定面片（「角名.區代號」），不算沒給。
    own = set(plan.corner_materials or {}) | set(plan.corner_zones or {})
    missing = [corner for corner in corners if plan_wall_of(corner) not in own]
    if missing:
        raise ValueError("第三階段的斜牆照固定材質，每一面切出來的斜牆都要自己給材質（不跟著側牆換）："
                         + "、".join(missing))
    fixed = tuple(layer for layer in corners if zone_of(layer) is None)
    every = (*patch_ids, *fixed)
    layer_patch = np.empty(len(layers), dtype=np.int64)
    for index, layer in enumerate(layers):
        wall = plan_wall_of(layer)
        zone = zone_of(layer)
        name = (wall if wall in CORNERS else room.frame.box_wall(wall)) + ("" if zone is None else "@" + zone)
        if name not in every:
            raise ValueError(f"圖層 {layer} 對到的面片 {name} 不在方案的面片清單裡")
        layer_patch[index] = every.index(name)
    late = shell_late_geometry(plan_faces(room), patch_edge_m=SHELL_PATCH_EDGE_M, splits=SHELL_FORM_FACTOR_SPLITS,
                               tol_m=SHELL_GEOMETRY_TOL_M)
    materials = PlanLayerMaterials.of(room.frame, layers, plan.corner_materials, room.zone_map(), room.corner_zone_map())
    return PlanShell(room, layers, late, layer_patch, patch_ids, fixed, materials)


def _directivity(paths: ShellPathTable, model: SourceModelSpec, frequencies_hz: tuple[float, ...]) -> NDArray[np.float64]:
    """每條路徑每個頻點的聲壓倍率（照出發方向，同房間殼那一路）；全向是 1。"""
    chosen = directivity_to_apply(model)
    if chosen is None:
        return np.ones((paths.path_count, len(frequencies_hz)), dtype=np.float64)
    curve, aim = chosen
    source = Point(*paths.source)
    return np.asarray(np.stack([
        pressure_factor_for_direction(tuple(float(x) for x in direction), frequencies_hz, SourceModel.TWO_PARAMETER,
                                      source=source, aim=aim, params=curve) for direction in paths.departure]),
        dtype=np.float64)


def _appended(table: ShellPathTable, extra: ShellPathTable, keep: NDArray[np.bool_]) -> ShellPathTable:
    """路徑表後面接另一張表的幾列（窗內補算的高階列）；反彈欄補到兩張表較高的階數。"""
    width = max(table.max_order, extra.max_order)

    def joined(name: str, fill: float) -> NDArray[np.generic]:
        parts = []
        for values in (getattr(table, name), getattr(extra, name)[keep]):
            shape = ((0, 0), (0, width - values.shape[1])) + ((0, 0),) * (values.ndim - 2)
            parts.append(np.pad(values, shape, constant_values=fill))
        return np.concatenate(parts)

    return ShellPathTable(
        table.layers, width, table.source, table.receiver, np.concatenate((table.order, extra.order[keep])),
        np.concatenate((table.dist_m, extra.dist_m[keep])), joined("bounce_layer", -1).astype(np.int64),
        joined("bounce_plane", -1).astype(np.int64), joined("bounce_cos", 0.0).astype(np.float64),
        joined("bounce_points", 0.0).astype(np.float64),
        np.concatenate((table.departure, extra.departure[keep])), table.blocked_count + extra.blocked_count)


def _path_table(shell: PlanShell, paths: ShellPathTable, frequencies_hz: tuple[float, ...],
                sound_speed_m_s: float) -> aj.PathTable:
    """房間殼路徑表換成六類那一型；反彈的面片照圖層對面片，每片列出打到它的入射角，相位與距離同房間殼那一路的寫法。"""
    width = max(1, int(paths.order.max()))
    layer = paths.bounce_layer[:, :width]
    mask = layer >= 0
    safe = np.where(mask, layer, 0)
    boxes = np.asarray([CANONICAL_WALLS.index(shell.room.frame.box_wall(plan_wall_of(name))) for name in shell.layers])
    delay = paths.dist_m / sound_speed_m_s
    axis = np.asarray(frequencies_hz, dtype=np.float64)
    patch = np.where(mask, shell.layer_patch[safe], 0)
    cos = np.where(mask, paths.bounce_cos[:, :width], 1.0)
    cosines, angles, indices = aj._angle_tables(patch, incidence_cosines(cos), mask, len(shell.all_patch_ids))
    return aj.PathTable(
        frequencies_hz=axis, order=paths.order.copy(), dist_m=paths.dist_m.copy(), delay_s=delay,
        bounce_wall=np.where(mask, boxes[safe], 0), bounce_cos=cos,
        bounce_mask=mask, inverse_distance=1.0 / paths.dist_m,
        phase=np.exp(-1j * (2.0 * np.pi * axis)[None, :] * delay[:, None]),
        patch_ids=shell.all_patch_ids, bounce_patch=patch, bounce_angle=indices, incidence_cosines=cosines, incidence_angles_deg=angles)


def _directions(paths: ShellPathTable) -> NDArray[np.float64]:
    """每條路徑的到達方向：接收點指向最後一個反射點（直達指向聲源），同房間殼那一路的路徑表。"""
    receiver = np.asarray(paths.receiver)
    last = np.asarray([paths.source if order == 0 else paths.bounce_points[index, order - 1]
                       for index, order in enumerate(int(o) for o in paths.order)], dtype=np.float64)
    toward = last - receiver
    return np.asarray(toward / np.linalg.norm(toward, axis=1)[:, None], dtype=np.float64)


def plan_pair(shell: PlanShell, item: ReportInput, frequencies_hz: tuple[float, ...], rho_c: float,
              furniture: FurnitureLaneInputs | None, *, window_s: float | None = None) -> PlanPair:
    """一組喇叭與座位；給了 ``window_s`` 就照反射窗補算到窗外證明為止（反射那一類的主位用）。"""
    solved = solver_inputs(item)
    faces = plan_faces(shell.room)
    source, receiver = item.source_m.as_tuple(), item.receiver_m.as_tuple()
    paths, _ = unblocked_paths(shell_path_table(faces, source, receiver, max_order=item.reflection_order_k,
                                                tol_m=SHELL_GEOMETRY_TOL_M),
                               furniture, direct_message="直達路徑被家具擋住，不符合擺位要求：")
    coverage: Coverage | None = None
    if window_s is not None:
        c = item.sound_speed_m_s
        direct_delay = float(np.linalg.norm(np.asarray(receiver) - np.asarray(source))) / c
        found = shell_window_paths(faces, source, receiver, from_order=item.reflection_order_k,
                                   max_length_m=(direct_delay + window_s) * c + SHELL_GEOMETRY_TOL_M,
                                   max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
        extra, _ = unblocked_paths(found.table, furniture, direct_message="直達路徑被家具擋住，不符合擺位要求：")
        paths = _appended(paths, extra, extra.order > item.reflection_order_k)
        coverage = (found.reached_order, direct_delay,
                    None if found.bound_m is None else found.bound_m / c - direct_delay)
    pressure = (0j,) * len(frequencies_hz)
    if furniture is not None:
        pressure = _add_furniture_pressure(pressure, furniture, item.source_m, item.receiver_m, frequencies_hz,
                                           rho_c, item.sound_speed_m_s, solved.source_model)
    table = _path_table(shell, paths, frequencies_hz, item.sound_speed_m_s)
    directivity = _directivity(paths, solved.source_model, frequencies_hz)
    transmission = path_transmission(paths, furniture, frequencies_hz, c=item.sound_speed_m_s)
    if transmission is not None:
        # 家具遮擋是每條路徑逐頻的實數倍率，跟指向性同一個通道乘進去（同長方體那一路）。
        directivity = directivity * transmission
    pair = early.EarlyPairTable(table, directivity,
                                np.asarray(pressure, dtype=np.complex128))
    return PlanPair(pair, _directions(paths), coverage)


def plan_geometry(shell: PlanShell, sound_speed_m_s: float) -> dict[str, NDArray[np.generic]]:
    """晚期一族：房間殼分格的形狀因子，一個圖層一列；面積、體積與碰撞頻率照平面算（同三路報表那一路）。"""
    areas = shell.room.layer_areas_m2()
    if set(areas) != set(shell.layers):
        raise ValueError("平面算的圖層面積跟房間殼的圖層對不上")
    wall_areas = np.asarray([areas[layer] for layer in shell.layers], dtype=np.float64)
    weights = np.zeros((len(shell.layers), len(shell.all_patch_ids)), dtype=np.float64)
    weights[np.arange(len(shell.layers)), shell.layer_patch] = 1.0
    surface, volume = float(wall_areas.sum()), shell.room.volume_m3()
    return dict(form_factors=shell.late.form_factors, late_patch_areas=shell.late.areas,
                late_wall_index=shell.late.patch_layer, wall_areas=wall_areas, wall_weights=weights,
                patch_weights=weights[shell.late.patch_layer],
                collision_frequency_hz=np.asarray(sound_speed_m_s * surface / (4.0 * volume)))


def plan_room_values(shell: PlanShell, item: ReportInput, report_hz: tuple[float, ...],
                     union_hz: tuple[float, ...], fixed_cosines: tuple[NDArray[np.float64], ...],
                     ) -> dict[str, NDArray[np.generic]]:
    """體積、空氣、面片面積（散射加權用晚期留下的面積）、散射與整面固定斜牆那幾欄。

    ``fixed_cosines`` 是每一面固定斜牆被打到的入射角餘弦（跟 ``shell.fixed_patch_ids`` 同序）。"""
    solved = solver_inputs(item)
    volume = shell.room.volume_m3()
    temperature, humidity, pressure = air_absorption_environment()
    epsilon = air_absorption_fraction(union_hz, 4.0 * volume / shell.room.surface_area_m2(), temperature_c=temperature,
                                      relative_humidity_percent=humidity, pressure_pa=pressure)
    patch_count = len(shell.all_patch_ids)
    # 散射：照三路報表那一路逐圖層取（沒填用預設），再照圖層對面片；被平面整塊裁掉的分區沒有圖層，用預設（面積是 0，不進加權）。
    by_layer = shell.layer_materials.scattering_on_axis(solved.scattering_by_wall, report_hz) or {}
    rows: list[float | tuple[float, ...]] = [MATERIAL_SCATTERING_DEFAULT_S] * patch_count
    for layer, patch in zip(shell.layers, shell.layer_patch, strict=True):
        if layer in by_layer:
            rows[int(patch)] = by_layer[layer]
    scattering = (np.asarray(rows, dtype=np.float64) if all(isinstance(row, float) for row in rows) else
                  np.asarray([np.full(len(report_hz), row) if isinstance(row, float) else row for row in rows],
                             dtype=np.float64))
    rho, c = solved.density_kg_m3, solved.sound_speed_m_s
    own = shell.layer_materials.own_normal_impedances(report_hz, density_kg_m3=rho, sound_speed_m_s=c)
    materials = plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall)
    absorption = shell.layer_materials.random_absorption(materials, union_hz, density_kg_m3=rho, sound_speed_m_s=c)
    normal, oblique = [], []
    for corner, cosines in zip(shell.fixed_patch_ids, fixed_cosines, strict=True):
        value = own[corner]
        if value is None:
            raise ValueError(f"非長方形房間還不收剛性牆：{corner}")
        row = np.asarray(np.broadcast_to(np.asarray(value, dtype=np.complex128), (len(report_hz),)))
        normal.append(row)
        oblique.append(angle_impedances(shell.layer_materials.own[corner].material, row, cosines, report_hz,
                                        density_kg_m3=rho, sound_speed_m_s=c, label=corner))
    return dict(
        volume_m3=np.asarray(volume), air_absorption_fraction=np.asarray(epsilon, dtype=np.float64),
        patch_areas_m2=np.bincount(shell.layer_patch, weights=shell.late.layer_areas(), minlength=patch_count),
        scattering_by_patch=scattering, fixed_patch_ids=np.asarray(shell.fixed_patch_ids, dtype=np.str_),
        fixed_normal=np.asarray(normal, dtype=np.complex128).reshape(len(shell.fixed_patch_ids), len(report_hz)),
        fixed_early=np.concatenate([np.zeros((0, len(report_hz)), dtype=np.complex128), *oblique]).T,
        fixed_late_alpha=np.asarray([absorption[corner] for corner in shell.fixed_patch_ids],
                                    dtype=np.float64).reshape(len(shell.fixed_patch_ids), len(union_hz)),
        fixed_scattering_source=np.asarray([_scattering_source(shell, corner) for corner in shell.fixed_patch_ids], dtype=np.int64))


def _scattering_source(shell: PlanShell, corner: str) -> int:
    """斜牆的散射照哪一片設計面片繼承（同 :meth:`PlanLayerMaterials.scattering_on_axis`）：斜牆自己給了散射、或外框那一面
    分了區（分區的牆照場景那一面填的數，不跟設計面片換）就不跟（-1）；否則是外框那一面整面一區那一片的序。"""
    own = shell.layer_materials.own.get(corner)
    wall = shell.layer_materials.box_wall[corner].wall_name()
    if own is not None and own.scattering is not None:
        return -1
    return shell.patch_ids.index(wall) if wall in shell.patch_ids else -1
