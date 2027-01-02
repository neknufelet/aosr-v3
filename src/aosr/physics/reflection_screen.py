"""反射評估器的物理資料：平行牆對留存能量與牆面下一階最早幾何到達。

牆對留存是**垂直入射、只算鏡面、逐面各扣自己的散射**（票 #351 第 4 格「兩面的鏡面留存能量相乘、
散射掉的扣掉」）；路徑表與晚期混響用的是整房合成的散射係數，兩邊的「來回剩多少」刻意不同，
不能拿來互相驗證。聲源或接收點貼在牆面、牆邊或角落時，下一階幾何那一段會跟路徑表一樣算不出來而報錯。
牆對留存不扣家具遮擋，家具形成的平行面不在篩查裡。非長方形房間只篩真的平行的那幾對（#1403）。第 K+1 階只算牆面、不扣遮擋、
不含家具參與的混合路徑；有家具時不是所有未算路徑的到達下界。
矩形牆先以區面積平均 |R(f,0)|²×(1−s)，再將兩面相乘；出處為主對話 11-08、#562 第 1 段，沿用 #1021 面積加權。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.wall_surfaces import wall_normal_impedances, zoned_wall_normal_impedances
from aosr.geometry.report_surfaces import RectangleZone, WallScattering, wall_scattering
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.amplitude import CANONICAL_WALLS, reflection_coefficient
from aosr.physics.report_io import ReportInput, scene_fingerprint
from aosr.physics.room_paths import (
    SUPPORTED_MAX_ORDER,
    SUPPORTED_MIN_ORDER,
    image_source_paths,
)


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
PairAxis = Literal["x", "y", "z"]
_FACES: dict[PairAxis, tuple[str, str]] = {
    "x": ("x0", "xL"),
    "y": ("y0", "yL"),
    "z": ("floor", "ceiling"),
}


class WallPairRow(BaseModel):
    """一對平行牆的一次來回；能量是逐頻線性比例。"""

    model_config = FROZEN

    pair: PairAxis
    faces: tuple[str, str]
    distance_m: float = Field(gt=0.0)
    round_trip_delay_s: float = Field(gt=0.0)
    face_retained_energy: tuple[tuple[float, ...], tuple[float, ...]]
    round_trip_retained_energy: tuple[float, ...]

    @model_validator(mode="after")
    def _faces_match_pair(self) -> Self:
        """牆名限規範清單，並固定一軸兩面牆的順序。"""
        if any(face not in CANONICAL_WALLS for face in self.faces):
            raise ValueError("faces 有非規範牆名")
        if self.faces != _FACES[self.pair]:
            raise ValueError(f"faces 跟 pair={self.pair} 不相符")
        return self


class ReflectionScreen(BaseModel):
    """與報表場景指紋綁定的反射篩查物理資料。"""

    model_config = FROZEN

    scene_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_m: Point
    receiver_m: Point
    reflection_order_k: int = Field(ge=SUPPORTED_MIN_ORDER, le=SUPPORTED_MAX_ORDER)
    frequencies_hz: tuple[float, ...] = Field(min_length=1)
    next_order_earliest_delay_s: float | None = Field(default=None, ge=0.0)
    pairs: tuple[WallPairRow, ...]
    non_parallel_pairs: tuple[PairAxis, ...] = Field(
        default=(), exclude_if=lambda value: not value,
        description="非長方形房間裡那一軸的兩面牆不平行，不進篩檢（#1403）；長方體永遠是空的")

    @field_validator("source_m", "receiver_m")
    @classmethod
    def _point_is_finite(cls, value: Point) -> Point:
        """Point 是普通 dataclass，逐軸擋住非有限座標。"""
        if not all(math.isfinite(coordinate) for coordinate in value.as_tuple()):
            raise ValueError("座標必須是有限數")
        return value

    @model_validator(mode="after")
    def _bands_and_pairs_match(self) -> Self:
        """逐頻列等長，頻率遞增，三軸各只有一對。"""
        if any(
            left <= 0.0 or left >= right
            for left, right in zip(self.frequencies_hz, self.frequencies_hz[1:])
        ) or self.frequencies_hz[0] <= 0.0:
            raise ValueError("frequencies_hz 必須是遞增的正頻率")
        listed = [row.pair for row in self.pairs] + list(self.non_parallel_pairs)
        if set(listed) != set(_FACES) or len(listed) != len(_FACES):
            raise ValueError("pairs 與 non_parallel_pairs 加起來必須是 x、y、z 各一次，不可重複")
        # 非長方形房間只有兩面側牆可能推得不平行：前後牆、地板天花一定平行，所以頂多少一對、而且不是 z。
        if len(self.non_parallel_pairs) > 1 or "z" in self.non_parallel_pairs:
            raise ValueError("non_parallel_pairs 頂多一軸（兩面側牆那一軸），地板天花一定平行")
        for row in self.pairs:
            bands = (*row.face_retained_energy, row.round_trip_retained_energy)
            if any(len(values) != len(self.frequencies_hz) for values in bands):
                raise ValueError(f"{row.pair} 的 face_retained_energy 或 "
                                 "round_trip_retained_energy 與 frequencies_hz 長度不同")
        return self


def _wall_pair(
    inputs: ReportInput, frequencies_hz: tuple[float, ...], pair: PairAxis,
    normal_impedances: Mapping[Wall, float | None | tuple[complex, ...]],
    retained_by_wall: Mapping[str, tuple[float, ...]] | None = None, distance_m: float | None = None,
) -> WallPairRow:
    """垂直入射反射能量，逐牆扣除散射後再相乘。"""
    rho_c = inputs.density_kg_m3 * inputs.sound_speed_m_s
    scattering = wall_scattering(inputs.scattering_by_wall, inputs.surface_zones_by_wall) or {}
    faces = _FACES[pair]
    retained = tuple(retained_by_wall[face] if retained_by_wall is not None and face in retained_by_wall else
        _retained_row(normal_impedances[Wall.from_name(face)],
        _face_scattering(scattering.get(face), frequencies_hz), rho_c, frequencies_hz) for face in faces)
    distance = getattr(inputs.room_m, f"L{pair}") if distance_m is None else distance_m
    return WallPairRow(
        pair=pair,
        faces=faces,
        distance_m=distance,
        round_trip_delay_s=2.0 * distance / inputs.sound_speed_m_s,
        face_retained_energy=(retained[0], retained[1]),
        round_trip_retained_energy=tuple(
            a * b for a, b in zip(*retained, strict=True)
        ),
    )


def _face_scattering(value: WallScattering | None, frequencies_hz: tuple[float, ...]) -> float | tuple[float, ...]:
    """整面填的一個數（或沒填＝預設值）原樣交出；整面分區材料自己帶的在這條頻率軸上取值（#1400）。"""
    if isinstance(value, MaterialScattering):
        return value.on_axis(frequencies_hz)
    return MATERIAL_SCATTERING_DEFAULT_S if value is None else value


def _retained_row(z: float | None | tuple[complex, ...], scattering: float | tuple[float, ...],
                  rho_c: float, frequencies_hz: tuple[float, ...]) -> tuple[float, ...]:
    """固定牆只算一次，構造每頻一格；此處的角度永遠是垂直入射。散射係數是一個數就每頻同一個，是一列就逐頻用。"""
    if z is None:
        raise ValueError("篩檢不接受未提供材料的牆")
    if isinstance(scattering, tuple):
        rows = (complex(z),) * len(frequencies_hz) if isinstance(z, float) else z
        return tuple(abs(reflection_coefficient(value, 1.0, rho_c)) ** 2 * (1.0 - s)
                     for value, s in zip(rows, scattering, strict=True))
    if isinstance(z, float):
        value = abs(reflection_coefficient(complex(z), 1.0, rho_c)) ** 2 * (1.0 - scattering)
        return (value,) * len(frequencies_hz)
    return tuple(abs(reflection_coefficient(value, 1.0, rho_c)) ** 2 * (1.0 - scattering) for value in z)


def _next_order_delay(inputs: ReportInput) -> float | None:
    """牆面第 K+1 階，不扣遮擋、不含家具參與的混合路徑；超過支援上限則無資料。"""
    if inputs.plan is not None:
        from aosr.physics.plan_report_paths import plan_next_order_delay_s

        return plan_next_order_delay_s(
            plan=inputs.plan, room_m=inputs.room_m, source=inputs.source_m, receiver=inputs.receiver_m,
            sound_speed_m_s=inputs.sound_speed_m_s, reflection_order_k=inputs.reflection_order_k)
    next_order = inputs.reflection_order_k + 1
    if next_order > SUPPORTED_MAX_ORDER:
        return None
    paths = image_source_paths(
        inputs.room_m, inputs.source_m, inputs.receiver_m,
        inputs.sound_speed_m_s, max_order=next_order, materials=None,
    )
    return min(
        (path.delay_s for path in paths if path.order == next_order), default=None
    )


class ScreenPairs(NamedTuple):
    """只看房間與材料的牆對資料；同一個候選的每一對喇叭與座位共用。"""

    frequencies_hz: tuple[float, ...]
    pairs: tuple[WallPairRow, ...]
    non_parallel_pairs: tuple[PairAxis, ...]


def screen_wall_pairs(
    inputs: ReportInput, frequencies_hz: tuple[float, ...],
    *, materials_by_wall: Mapping[Wall, SurfaceMaterial],
) -> ScreenPairs:
    """每一對平行牆的來回留存；跟聲源、座位無關，所以同一份方案只要算一次。"""
    partition = inputs.surface_zones_by_wall
    retained = {}
    if partition and any(isinstance(z, RectangleZone) for cells in partition.values() for z in cells):
        normal, zones = zoned_wall_normal_impedances(inputs.room_m, partition, frequencies_hz,
            density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s)
        clipped = None if inputs.plan is None else _plan_zone_areas(inputs)
        for wall, rows in zones.items():
            name = wall.wall_name()
            cells = tuple(z for z in partition[name] if isinstance(z, RectangleZone))
            areas = tuple((z.u_m[1]-z.u_m[0])*(z.v_m[1]-z.v_m[0]) if clipped is None else clipped.get((name, z.id), 0.0)
                          for z in cells)
            wall_value = (inputs.scattering_by_wall or {}).get(name)
            energy = tuple(_retained_row(rows[z.id], _face_scattering(z.scattering if z.scattering is not None else wall_value,
                frequencies_hz), inputs.density_kg_m3*inputs.sound_speed_m_s, frequencies_hz) for z in cells)
            retained[name] = tuple(sum(area*row[i] for area, row in zip(areas, energy, strict=True))/sum(areas)
                                   for i in range(len(frequencies_hz)))
    else:
        normal = wall_normal_impedances(materials_by_wall, frequencies_hz,
            density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s)
    if inputs.plan is not None:
        from aosr.physics.plan_report_paths import plan_parallel_pairs

        # 非長方形房間（#1403）：只篩真的平行的那幾對，距離用平面量的。兩面牆的材料照外框那一面（斜牆不進篩檢）；
        # 分了區的牆照每一區真的在平面裡的面積加權（第四刀 d，#1455）。
        parallel, skewed = plan_parallel_pairs(inputs.plan, inputs.room_m)
        return ScreenPairs(frequencies_hz, tuple(
            _wall_pair(inputs, frequencies_hz, axis, normal, retained, distance_m=distance)
            for axis, distance in parallel.items()), skewed)
    return ScreenPairs(frequencies_hz, tuple(_wall_pair(inputs, frequencies_hz, axis, normal, retained) for axis in _FACES), ())


def build_reflection_screen(
    inputs: ReportInput, frequencies_hz: tuple[float, ...],
    *, materials_by_wall: Mapping[Wall, SurfaceMaterial], wall_pairs: ScreenPairs | None = None,
) -> ReflectionScreen:
    """由同一份報表輸入產生牆對資料及下一階幾何到達。

    篩查只看牆面；家具不改數值，場景指紋仍納入家具。``wall_pairs`` 是同一個場景已經算好的那一份
    （:func:`screen_wall_pairs`），沒給就在這裡算；非長方形房間的第 K+1 階最早到達用房間殼的鏡像源下界。
    """
    if wall_pairs is None:
        wall_pairs = screen_wall_pairs(inputs, frequencies_hz, materials_by_wall=materials_by_wall)
    elif wall_pairs.frequencies_hz != frequencies_hz:
        raise ValueError("共用的牆對篩查跟這一次的頻率軸不同")
    return ReflectionScreen(
        scene_fingerprint=scene_fingerprint(inputs),
        source_m=inputs.source_m,
        receiver_m=inputs.receiver_m,
        reflection_order_k=inputs.reflection_order_k,
        frequencies_hz=frequencies_hz,
        next_order_earliest_delay_s=_next_order_delay(inputs),
        pairs=wall_pairs.pairs,
        non_parallel_pairs=wall_pairs.non_parallel_pairs,
    )


def _plan_zone_areas(inputs: ReportInput) -> dict[tuple[str, str], float]:
    """非長方形房間每一區真的在平面裡的面積（外框牆名, 區代號）：平面外面那一截不算，整塊在外面的是 0（#1455）。"""
    from aosr.geometry.plan_walls import CORNERS
    from aosr.geometry.plan_zones import plan_wall_of, zone_of
    from aosr.physics.three_lane_report_plan import PlanRoom

    assert inputs.plan is not None
    room = PlanRoom.of(inputs.plan, inputs.room_m, inputs.surface_zones_by_wall)
    areas: dict[tuple[str, str], float] = {}
    for layer, area in room.layer_areas_m2().items():
        zone = zone_of(layer)
        # 斜牆分區（#2026）的子圖層不是外框牆的區（代號可以跟側牆的區同名），不併進側牆。
        if zone is not None and plan_wall_of(layer) not in CORNERS:
            key = (room.frame.box_wall(plan_wall_of(layer)), zone)
            areas[key] = areas.get(key, 0.0) + area
    return areas
