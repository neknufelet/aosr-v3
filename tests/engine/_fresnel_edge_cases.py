"""#702 板邊平滑過渡的合成場景與獨立答案；只走改動前後都有的入口，舊程式上紅在斷言、不是紅在匯入。

合成房 6×4×3 m、喇叭 (1,1.4,1.2)、主位 (3,2,1.2)，跟稽核的五條界線同一組。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import GEOMETRIC_LANE_FREQUENCIES_HZ
from aosr.geometry.furniture import FaceDirection, FurnitureBox, FurnitureFace, FurnitureKind, Vec3
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import furniture_scene as scene
from aosr.physics.furniture_paths import (
    Furniture, FurniturePath, furniture_path_amplitude, single_bounce_furniture_paths,
)
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.report_path_table import PathRowData, PathTableData, build_path_table
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from tests.engine._material_flow_cases import fixed_materials
from tests.engine._precision_contracts import contract_value

FloatArray = NDArray[np.float64]

ROOM = Room(6.0, 4.0, 3.0)
SOURCE, RECEIVER = Point(1.0, 1.4, 1.2), Point(3.0, 2.0, 1.2)
SPEED, DENSITY = 343.0, 1.2
RHO_C = DENSITY * SPEED
WALL_Z = 1646.4
WALLS = fixed_materials({wall: WALL_Z for wall in Wall.all()})
OMNI = SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL)
CONTACT_REL = contract_value("furniture_geometry_contact")
AXIS = GEOMETRIC_LANE_FREQUENCIES_HZ


def item(kind: str, size: Vec3, bottom_center: Vec3, *, name: str | None = None, yaw: float = 0.0,
         tilt: float = 0.0) -> AbsoluteFurniture:
    """寬沿房間 x、深沿房間 y（yaw=0）。"""
    return AbsoluteFurniture(furniture_id=name or kind, kind=FurnitureKind(kind),
                             material="fabric" if kind == "sofa" else "wood",
                             width_m=size[0], depth_m=size[1], height_m=size[2], bottom_center_m=bottom_center,
                             yaw_deg=yaw, tilt_deg=tilt)


def desk(near: float, *, length: float = 0.7, name: str = "desk") -> AbsoluteFurniture:
    """桌板 x 從 near 到 near+length、寬 2 m、頂面 0.72 m、厚 3 cm。"""
    return item("desk", (length, 2.0, 0.03), (near + length / 2.0, 2.0, 0.69), name=name)


def cloud(center_x: float, *, bottom: float = 2.4, tilt: float = 0.0, thick: float = 0.05,
          center_y: float = 2.0) -> AbsoluteFurniture:
    return item("ceiling_cloud", (1.2, 1.2, thick), (center_x, center_y, bottom), name="cloud", tilt=tilt)


def sofa(front: float, *, depth: float = 0.9, height: float = 0.65) -> AbsoluteFurniture:
    return item("sofa", (depth, 2.0, height), (front + depth / 2.0, 2.0, 0.0), name="sofa")


def lane(items: Sequence[AbsoluteFurniture], frequencies: tuple[float, ...] = AXIS) -> scene.FurnitureLaneInputs:
    furniture, margin = scene.furniture_scene(tuple(items), (ROOM.Lx, ROOM.Ly, ROOM.Lz), contact_rel=CONTACT_REL)
    return scene.FurnitureLaneInputs(furniture, margin,
                                     tuple((one, (WALL_Z,) * len(frequencies)) for one in items))


def table(items: Sequence[AbsoluteFurniture], *, order: int = 1, frequencies: tuple[float, ...] = AXIS,
          source: Point = SOURCE, receiver: Point = RECEIVER) -> PathTableData:
    return build_path_table(
        room=ROOM, source=source, receiver=receiver, sound_speed_m_s=SPEED, rho_c_pa_s_per_m=RHO_C,
        frequencies_hz=frequencies, scattering_coefficient=(0.1,) * len(frequencies), reflection_order_k=order,
        source_model=OMNI, furniture=lane(items, frequencies) if items else None, materials_by_wall=WALLS)


def wall_row(data: PathTableData, walls: tuple[str, ...]) -> PathRowData | None:
    return next((row for row in data.rows if row.wall_sequence == walls), None)


def wall_factor(items: Sequence[AbsoluteFurniture], walls: tuple[str, ...], *, order: int = 1,
                frequencies: tuple[float, ...] = AXIS, source: Point = SOURCE,
                receiver: Point = RECEIVER) -> FloatArray:
    """某一條牆面路徑有家具 ÷ 沒家具的逐頻聲壓比（實數振幅）；整條被刪掉就是 0。"""
    with_items = wall_row(table(items, order=order, frequencies=frequencies, source=source, receiver=receiver), walls)
    without = wall_row(table((), order=order, frequencies=frequencies, source=source, receiver=receiver), walls)
    assert without is not None, walls
    if with_items is None:
        return np.zeros(len(frequencies))
    return np.asarray(np.sqrt(np.asarray(with_items.relative_direct_energy) / np.asarray(without.relative_direct_energy)),
                      dtype=np.float64)


def face_path(path_of: Sequence[Furniture], name: str, face: FaceDirection, source: Vec3, receiver: Vec3
              ) -> FurniturePath | None:
    paths = single_bounce_furniture_paths(source, receiver, tuple(path_of), c=SPEED, margin_m=0.0)
    return next((path for path in paths if path.furniture_id == name and path.face_direction == face), None)


def reflection_amplitude(path: FurniturePath | None, frequencies: Sequence[float]) -> FloatArray:
    """家具反射聲壓拿掉材料反射係數與距離之後剩下的逐頻倍率；沒有那一條就是 0。"""
    axis = tuple(float(value) for value in frequencies)
    if path is None:
        return np.zeros(len(axis))
    coefficients, pressure = furniture_path_amplitude(path, axis, (WALL_Z,) * len(axis), rho_c=RHO_C, c=SPEED)
    return np.asarray(np.abs(np.asarray(pressure)) * path.dist_m / np.abs(np.asarray(coefficients)), dtype=np.float64)


def panel(lengths: tuple[float, float], center: tuple[float, float] = (0.0, 0.0), *, thick: float = 0.02,
          top: float = 1.0, name: str = "panel") -> Furniture:
    """一片水平板，頂面在 z=top；不在房間裡，只用來對公式。"""
    return Furniture(name, FurnitureBox(kind="desk", width_m=lengths[0], depth_m=lengths[1], height_m=thick,
                                        bottom_center_m=(center[0], center[1], top - thick), margin_m=0.0))


def largest_step(values: Callable[[float], FloatArray], positions: Sequence[float]) -> float:
    """相鄰兩個位置之間任一頻率最大的變化。"""
    rows = [values(position) for position in positions]
    assert all(np.all(np.isfinite(row)) for row in rows)
    return max(float(np.max(np.abs(b - a))) for a, b in zip(rows, rows[1:]))


# ── 獨立的數值積分：不用菲涅耳函式，直接在面上（公尺）積相位 ──

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def _phase_integral(low: float, high: float, curvature: float) -> complex:
    """∫ exp(−j·curvature·x²) dx，複合高斯積分；每段相位變化不超過 1 弧度。"""
    span = 2.0 * curvature * max(abs(low), abs(high)) * (high - low)
    pieces = max(8, math.ceil(span))
    edges = np.linspace(low, high, pieces + 1)
    half, middle = np.diff(edges) / 2.0, (edges[1:] + edges[:-1]) / 2.0
    x = middle[:, None] + half[:, None] * _NODES
    return complex(np.sum(np.exp(-1j * curvature * x * x) * _WEIGHTS * half[:, None]))


def integrated_window(low_high: tuple[tuple[float, float], tuple[float, float]], across: tuple[float, float],
                      cosine: float, near: float, far: float, frequency: float, speed: float = SPEED) -> complex:
    """規格書的 W：每條邊 ``√j·s·∫exp(−jπ s² x²)dx``，``s²=(1/d₁+1/d₂)/λ·cosθ/(a₁a₂)·a_i²``（含面積歸一）。

    ``low_high`` 是兩條邊相對聲線穿越點的起訖（公尺）；``across`` 是 ``√(1−(ê_i·r̂)²)``。
    """
    total = 1.0 + 0.0j
    for (low, high), own in zip(low_high, across, strict=True):
        squared = frequency / speed * (1.0 / near + 1.0 / far) * cosine / (across[0] * across[1]) * own * own
        total *= complex(math.sqrt(0.5), math.sqrt(0.5)) * math.sqrt(squared) * _phase_integral(
            low, high, math.pi * squared)
    return total


def integrated_face(face: FurnitureFace, hit: Vec3, ray: Vec3, near: float, far: float, frequency: float) -> complex:
    """把一個面與一條聲線換成 :func:`integrated_window` 的輸入。"""
    ends, across = [], []
    for edge, length in zip(face.edge_units, face.edge_lengths_m, strict=True):
        offset = sum((h - c) * e for h, c, e in zip(hit, face.center_m, edge, strict=True))
        ends.append((-length / 2.0 - offset, length / 2.0 - offset))
        along = sum(e * r for e, r in zip(edge, ray, strict=True))
        across.append(math.sqrt(1.0 - along * along))
    cosine = abs(sum(n * r for n, r in zip(face.normal, ray, strict=True)))
    return integrated_window((ends[0], ends[1]), (across[0], across[1]), cosine, near, far, frequency)


def integrated_occlusion(points: Sequence[Vec3], low: Vec3, high: Vec3, frequency: float, *,
                         speed: float = SPEED) -> float:
    """折線 ``points`` 被正放盒子 ``low``～``high`` 擋的倍率，照規格手算。

    每一段是一次入射：折線在反射點攤平成一條直線，那一段看到盒子的一個鏡像，所以沿那一段所在的直線找每個軸的
    進入面（交點在聲源與接收點之間就算，可以落在別段的範圍），W 乘離段權重 ``min(1, L/D)`` 後相加取 ``|1−ΣW|``
    （``L`` 是這一次入射的長度，``D`` 由交點在範圍外的沿線距離與離面矩形的面內距離合成；PR #2002 第 2 輪牆角反例）；
    同一件穿過好幾次時取擋得最多的那一次，不跨段混加（PR #2002 審查反例）。貼地盒子由呼叫端把 ``low`` 的高度寫成
    −H，這時地板反射點前後兩段在鏡像裡是同一條直線，算同一次入射（用前一段的直線）。"""
    vertices = [np.asarray(point, dtype=np.float64) for point in points]
    lengths = [float(np.linalg.norm(b - a)) for a, b in zip(vertices, vertices[1:])]
    total, grounded = sum(lengths), low[2] < 0.0

    def joins_previous(index: int) -> bool:
        """純地板反射點：這一段跟前一段在鏡像裡是同一條直線。"""
        if not (index and grounded and lengths[index] > 0.0 and lengths[index - 1] > 0.0):
            return False
        start = vertices[index]
        ray = (vertices[index + 1] - start) / lengths[index]
        previous = (start - vertices[index - 1]) / lengths[index - 1]
        return (abs(float(start[2])) <= 1e-9 and bool(np.allclose(previous[:2], ray[:2], rtol=0.0, atol=1e-9))
                and abs(previous[2] + ray[2]) <= 1e-9)

    terms: list[list[complex]] = []
    for index, (start, end) in enumerate(zip(vertices, vertices[1:])):
        if lengths[index] == 0.0 or joins_previous(index):
            continue  # 長度為零的段沒有方向；併進前一段的不另算
        last = index
        while last + 1 < len(lengths) and joins_previous(last + 1):
            last += 1
        span = (sum(lengths[:index]), sum(lengths[:last + 1]))
        ray = (end - start) / lengths[index]
        entered: list[complex] = []
        for axis in range(3):
            if float(ray[axis]) == 0.0:
                continue
            plane = low[axis] if ray[axis] > 0.0 else high[axis]
            distance = float((plane - start[axis]) / ray[axis])
            near = span[0] + distance
            if not 0.0 < near < total:
                continue
            point = start + distance * ray
            edges = [other for other in range(3) if other != axis]
            ends = [(float(low[edge] - point[edge]), float(high[edge] - point[edge])) for edge in edges]
            miss = math.hypot(*(max(0.0, lower, -upper) for lower, upper in ends))
            apart = math.hypot(max(0.0, span[0] - near, near - span[1]), miss)
            weight = min(1.0, (span[1] - span[0]) / apart) if apart > 0.0 else 1.0
            across = [math.sqrt(1.0 - float(ray[edge]) ** 2) for edge in edges]
            entered.append(weight * integrated_window((ends[0], ends[1]), (across[0], across[1]),
                                                      abs(float(ray[axis])), near, total - near, frequency, speed))
        terms.append(entered)
    return min(1.0, *(abs(1.0 - sum(entered)) for entered in terms))
