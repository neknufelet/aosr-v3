"""家具一次反射、有限尺寸聲壓、牆面折線與直達遮擋的獨立計算零件。

Furniture 是凍結的 (furniture_id, FurnitureBox)；同一批 id 須唯一。
座標使用 geometry 的 Vec3（三軸公尺 tuple），多聲源／接收點使用 id→Vec3。
家具按 id、外露面按 geometry 的上／下／+x／−x／+y／−y 固定順序列舉。
margin_m、c、rho_c 都由呼叫端傳入，不讀設定、不內建容差或物理常數。

每條家具路徑只有一次反射，沒有牆面反射階數 K。聲源與接收點都在某個外露面外側就有一條，
鏡面點可以落在面外：反射乘板邊菲涅耳係數 min(1,|W|)，滑出板邊時漸弱、不是整條不見（票 #702）。
被別件家具擋與牆面折線被家具擋走同一套 W 的互補量 min(1,|1−W|)，不硬刪路徑；反射家具是凸盒子、
兩點又都在面外側，自己擋不到自己。家具一律不透聲，直達仍是被擋就剔除（direct_path_blockers）。
材料使用呼叫端提供的逐頻實數阻抗。公式與限制見 fresnel_edge。
不接能量加總、晚期混響、整房散射、時間窗、指向性、路徑表、報表、輸入關或搜尋。
"""
from __future__ import annotations

import cmath
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
from numpy.typing import NDArray

from aosr.geometry.furniture import (
    FaceDirection,
    PanelFace,
    FurnitureBox,
    FurnitureFace,
    Vec3,
    mirror_point,
    plane_bounce_point,
    point_inside_box,
    segment_blocked_by_box_direct,
)
from aosr.physics.amplitude import reflection_coefficient
from aosr.physics.finite_reflector import _finite_real, _positive, plain_float_row
from aosr.physics.fresnel_edge import is_dense_axis, reflection_factor, transmission_factors
from aosr.physics.room_paths import RoomPath


@dataclass(frozen=True)
class Furniture:
    """物件識別與不可變盒子綁定；不修改 geometry 的既有資料型別。"""

    furniture_id: str
    box: FurnitureBox

    def __post_init__(self) -> None:
        if not isinstance(self.furniture_id, str) or not self.furniture_id.strip():
            raise ValueError("家具 id 必須是非空文字")
        if not isinstance(self.box, FurnitureBox):
            raise ValueError("家具須提供 FurnitureBox")


@dataclass(frozen=True)
class FurniturePath:
    """家具一次反射；image 為聲源對面的無限平面之真鏡像，hit 是那個平面上的鏡面點（可在面外）。

    occlusion_line 是（聲源, 反射點, 接收點），occluders 是反射家具以外的每一件；逐頻遮擋照這兩格算。
    """

    furniture_id: str
    face: FurnitureFace
    hit: Vec3
    image: Vec3
    d_inc: float
    d_refl: float
    dist_m: float
    delay_s: float
    cos_theta: float
    departure_direction: Vec3
    occlusion_line: tuple[Vec3, Vec3, Vec3] | None = None
    occluders: tuple[FurnitureBox, ...] = ()

    @property
    def face_direction(self) -> FaceDirection | PanelFace:
        """面的房間座標方向（側板是本地面名）；順序沿用 geometry，不增加反射階數欄位。"""
        return self.face.direction


def _ordered_furniture(furniture: tuple[Furniture, ...]) -> tuple[Furniture, ...]:
    ordered = tuple(sorted(furniture, key=lambda item: item.furniture_id))
    ids = tuple(item.furniture_id for item in ordered)
    if len(set(ids)) != len(ids):
        raise ValueError("同一批家具 id 不准重複")
    return ordered


def _checked_margin(margin_m: float) -> float:
    margin = _finite_real(margin_m, "接觸界線")
    if margin < 0.0:
        raise ValueError("接觸界線須為非負數")
    return margin


def _reject_points_inside(points: Sequence[Vec3], furniture: tuple[Furniture, ...], margin_m: float) -> None:
    """聲源或接收點在家具深內部是輸入錯，不當成遮擋。"""
    if any(point_inside_box(point, item.box, margin_m=margin_m) for point in points for item in furniture):
        raise ValueError("線段端點在家具盒子內部超過接觸界線")


def _segment_blockers(start: Vec3, end: Vec3, furniture: tuple[Furniture, ...],
                      margin_m: float) -> tuple[str, ...]:
    """每件都查；一般直達與牆面線段不貼面，端點在深內部的幾何輸入錯不被短路藏起來。"""
    return tuple(item.furniture_id for item in furniture
                 if segment_blocked_by_box_direct(start, end, item.box, margin_m=margin_m))


def _one_furniture_path(source: Vec3, receiver: Vec3, item: Furniture, face: FurnitureFace,
                        furniture: tuple[Furniture, ...], c: float, margin_m: float) -> FurniturePath | None:
    hit = plane_bounce_point(source, receiver, face, margin_m=margin_m)
    if hit is None:
        return None
    d_inc = math.dist(source, hit)
    d_refl = math.dist(hit, receiver)
    direction: Vec3 = ((hit[0] - source[0]) / d_inc, (hit[1] - source[1]) / d_inc,
                       (hit[2] - source[2]) / d_inc)
    # 沿有限面修正的同一正規化與投影算式，捨入成零的邊沒有鏡面路徑；不改留下路徑的方向或數字。
    length = math.sqrt(sum(value * value for value in direction))
    unit = tuple(value / length for value in direction)
    for size, edge in zip(face.edge_lengths_m, face.edge_units, strict=True):
        projection = size * math.sqrt(1.0 - sum(a * b for a, b in zip(edge, unit, strict=True)) ** 2)
        if projection == 0.0:
            return None
    # 斜面的法向與方向都是浮點單位向量，正入射時內積可能捨入成略大於 1；正放的面不受影響。
    cosine = min(1.0, abs(sum(normal * ray for normal, ray in zip(face.normal, direction, strict=True))))
    dist_m = d_inc + d_refl
    return FurniturePath(item.furniture_id, face, hit, mirror_point(source, face, margin_m=margin_m),
                         d_inc, d_refl, dist_m, dist_m / c, cosine, direction, (source, hit, receiver),
                         tuple(other.box for other in furniture if other is not item))


def single_bounce_furniture_paths(source: Vec3, receiver: Vec3, furniture: tuple[Furniture, ...], *,
                                  c: float, margin_m: float) -> tuple[FurniturePath, ...]:
    """所有家具一次反射；不接牆面列舉，不受牆面階數 K 限制。

    每個外露面只要聲源與接收點都在外側就有一條，強弱由板邊係數與別件家具的遮擋係數決定，不在這裡刪。
    """
    speed, margin = _positive(c, "聲速"), _checked_margin(margin_m)
    ordered = _ordered_furniture(furniture)
    _reject_points_inside((source, receiver), ordered, margin)
    paths: list[FurniturePath] = []
    for item in ordered:
        for face in item.box.exposed_faces:
            path = _one_furniture_path(source, receiver, item, face, ordered, speed, margin)
            if path is not None:
                paths.append(path)
    return tuple(paths)


def furniture_reflection_coefficients(impedance_per_freq: tuple[float, ...], *,
                                      cos_theta: float, rho_c: float) -> tuple[complex, ...]:
    """呼叫端提供每件家具的逐頻實數 Z；沿用 amplitude 的局部反應反射係數。"""
    medium = _positive(rho_c, "空氣特性阻抗")
    cosine = _finite_real(cos_theta, "入射角餘弦")
    if not 0.0 <= cosine <= 1.0:
        raise ValueError("入射角餘弦須在零到一之間")
    row = plain_float_row(impedance_per_freq)
    if row is not None and bool(np.all(np.isfinite(row) & (row > 0.0))):
        # 實數 Z：複數寫法的虛部恆為 +0、實部是 (Z·cosθ − ρc)/(Z·cosθ + ρc)，陣列一次算、逐位相同。
        z_cos = row * cosine
        real: list[float] = ((z_cos - medium) / (z_cos + medium)).tolist()
        return tuple(complex(value, 0.0) for value in real)
    return tuple(reflection_coefficient(complex(_positive(z, "家具阻抗"), 0.0), cosine, medium)
                 for z in impedance_per_freq)


def furniture_path_pressure(frequencies_hz: tuple[float, ...], *, dist_m: float, c: float,
                            refl_per_freq: tuple[complex, ...],
                            energy_factors: tuple[float, ...]) -> tuple[complex, ...]:
    """逐頻聲壓 (1/dist)R√K exp(−i2πf dist/c)；K 是能量而非聲壓比。

    與 amplitude.path_pressure 使用同一運算順序，K=1 時逐位相等；這裡不接 Materials，
    也不呼叫該函式。相位只取兩段總距離；有限尺寸修正本身不帶相位。
    """
    distance, speed = _positive(dist_m, "路徑距離"), _positive(c, "聲速")
    if len(frequencies_hz) != len(refl_per_freq) or len(frequencies_hz) != len(energy_factors):
        raise ValueError("頻率、反射係數與有限尺寸能量的列長必須一致")
    fast = _path_pressure_row(frequencies_hz, distance, speed, refl_per_freq, energy_factors)
    if fast is not None:
        return fast
    out: list[complex] = []
    for frequency, coefficient, factor in zip(frequencies_hz, refl_per_freq, energy_factors, strict=True):
        f = _positive(frequency, "頻率")
        energy = _finite_real(factor, "有限尺寸能量比")
        if not 0.0 <= energy <= 1.0:
            raise ValueError("有限尺寸能量比須在零到一之間")
        if not math.isfinite(coefficient.real) or not math.isfinite(coefficient.imag):
            raise ValueError("反射係數須為有限數")
        omega = 2.0 * math.pi * f
        tau = distance / speed
        phase = cmath.exp(complex(0.0, -omega * tau))
        out.append((1.0 / distance) * coefficient * math.sqrt(energy) * phase)
    return tuple(out)


def _path_pressure_row(frequencies_hz: tuple[float, ...], distance: float, speed: float,
                       refl_per_freq: tuple[complex, ...], energy_factors: tuple[float, ...]
                       ) -> tuple[complex, ...] | None:
    """:func:`furniture_path_pressure` 的整列算法：每一格跟逐格寫法逐位相同，任一格要拒收就回 None 讓逐格報錯。

    複數乘法拆成實部虛部各自的乘、加減（跟 Python 的複數乘法同一條算式、各自捨入；numpy 的複數乘法會合併乘加，
    差最後一位）。實數乘複數照 Python 的寫法當成虛部為零的複數。相位的實部恰為 0，exp 逐位等於 cmath.exp。
    """
    frequencies, energy = plain_float_row(frequencies_hz), plain_float_row(energy_factors)
    if frequencies is None or energy is None or not all(type(value) is complex for value in refl_per_freq):
        return None
    coefficient = np.array(refl_per_freq, dtype=np.complex128)
    valid = (np.isfinite(frequencies) & (frequencies > 0.0) & np.isfinite(energy) & (energy >= 0.0) & (energy <= 1.0)
             & np.isfinite(coefficient.real) & np.isfinite(coefficient.imag))
    if not bool(np.all(valid)):
        return None
    argument = np.zeros(frequencies.shape, dtype=np.complex128)
    argument.imag = -(2.0 * math.pi * frequencies) * (distance / speed)
    phase = np.exp(argument)
    real, imag = _times_real(1.0 / distance, coefficient.real, coefficient.imag)
    real, imag = _times_real(np.sqrt(energy), real, imag)
    out = np.empty(frequencies.shape, dtype=np.complex128)
    out.real = real * phase.real - imag * phase.imag
    out.imag = real * phase.imag + imag * phase.real
    return tuple(cast(list[complex], out.tolist()))


def _times_real(factor: float | NDArray[np.float64], real: NDArray[np.float64], imag: NDArray[np.float64]
                ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Python 的「實數 × 複數」：把實數當成虛部為零的複數，用完整的複數乘法式。"""
    return factor * real - 0.0 * imag, factor * imag + 0.0 * real


def furniture_path_amplitude(path: FurniturePath, frequencies_hz: tuple[float, ...],
                             impedance_per_freq: tuple[float, ...], *, rho_c: float,
                             c: float) -> tuple[tuple[complex, ...], tuple[complex, ...]]:
    """組合單條家具路徑的 (逐頻 R, 逐頻聲壓)：含板邊係數與別件家具的遮擋，不乘整房散射或指向性。"""
    coefficients = furniture_reflection_coefficients(impedance_per_freq, cos_theta=path.cos_theta, rho_c=rho_c)
    dense = is_dense_axis(frequencies_hz)
    factor = reflection_factor(frequencies_hz, path.face, path.hit, path.departure_direction,
                               d_inc=path.d_inc, d_refl=path.d_refl, c=c, dense_axis=dense)
    if path.occluders and path.occlusion_line is not None:
        factor = factor * transmission_factors([path.occlusion_line], path.occluders, frequencies_hz, c=c,
                                               margin_m=0.0, dense_axis=dense)[0]  # 兩件家具不准貼在一起，反射點不會落在別件的面上
    energy = tuple(cast(list[float], (factor * factor).tolist()))
    pressure = furniture_path_pressure(frequencies_hz, dist_m=path.dist_m, c=c,
                                       refl_per_freq=coefficients, energy_factors=energy)
    return coefficients, pressure


def _polyline(path: RoomPath, source: Vec3, receiver: Vec3) -> tuple[Vec3, ...]:
    """實際折線的頂點：RoomPath.bounces 從接收點往聲源排列，所以反過來接。"""
    return (source, *(bounce.point for bounce in reversed(path.bounces)), receiver)


def room_path_transmission(paths: Sequence[RoomPath], source: Vec3, receiver: Vec3, furniture: tuple[Furniture, ...],
                           frequencies_hz: Sequence[float], *, c: float, margin_m: float) -> NDArray[np.float64]:
    """每條牆面路徑逐頻的家具遮擋聲壓倍率（路徑數, 頻點數），0 到 1。直達恆是 1：它只有被擋就剔除那一種判法。"""
    speed, ordered = _positive(c, "聲速"), _ordered_furniture(furniture)
    factors = np.ones((len(paths), len(frequencies_hz)), dtype=np.float64)
    walls = [index for index, path in enumerate(paths) if path.order > 0]
    if ordered and walls:
        factors[walls] = transmission_factors([_polyline(paths[index], source, receiver) for index in walls],
                                              [item.box for item in ordered], frequencies_hz, c=speed,
                                              margin_m=_checked_margin(margin_m),
                                              dense_axis=is_dense_axis(frequencies_hz))
    return factors


def attenuate_room_paths(paths: Sequence[RoomPath], source: Vec3, receiver: Vec3, furniture: tuple[Furniture, ...],
                         frequencies_hz: Sequence[float], *, c: float,
                         margin_m: float) -> tuple[list[RoomPath], NDArray[np.float64]]:
    """（聲壓乘上家具遮擋倍率的路徑, 倍率表）；一條都不刪，順序與身分照舊。"""
    factors = room_path_transmission(paths, source, receiver, furniture, frequencies_hz, c=c, margin_m=margin_m)
    attenuated = [path if path.order == 0 else replace(path, path_pressure=tuple(
        value * factor for value, factor in zip(path.path_pressure, cast(list[float], row.tolist()), strict=True)))
        for path, row in zip(paths, factors, strict=True)]
    return attenuated, factors


def occluded_room_paths(paths: Sequence[RoomPath], source: Vec3, receiver: Vec3, furniture: tuple[Furniture, ...], *,
                        margin_m: float) -> tuple[tuple[int, int, int, int, int, int], ...]:
    """中心線真的穿過某件家具的路徑 identity，沿輸入順序；只供說明哪幾條被擋，不刪路徑。直達也查。"""
    margin, ordered = _checked_margin(margin_m), _ordered_furniture(furniture)
    occluded = []
    for path in paths:
        vertices = _polyline(path, source, receiver)
        # 每一段都查完再判：端點在深內部的幾何輸入錯不被短路藏起來。
        if any([_segment_blockers(start, end, ordered, margin)
                for start, end in zip(vertices[:-1], vertices[1:], strict=True)]):
            occluded.append(path.identity)
    return tuple(occluded)


def direct_path_blockers(sources: Mapping[str, Vec3], receivers: Mapping[str, Vec3],
                         furniture: tuple[Furniture, ...], *,
                         margin_m: float) -> dict[tuple[str, str], tuple[str, ...]]:
    """每一對 (聲源 id, 接收點 id) 回所有擋住它的家具 id，空 tuple 就是暢通。

    主位、周圍點同樣逐對回傳，不在這裡決定搜尋剔除或方案拒收政策。
    單一聲源也用一項 mapping；鍵按聲源 id、接收點 id 排序，家具 id 亦固定排序。
    """
    margin, ordered = _checked_margin(margin_m), _ordered_furniture(furniture)
    return {(source_id, receiver_id): _segment_blockers(sources[source_id], receivers[receiver_id], ordered, margin)
            for source_id in sorted(sources) for receiver_id in sorted(receivers)}
