"""鞋盒房間的細頻率軸幾何能量路。

鏡像路徑、帶相位的反射壓力與同調總量分別委派給
:mod:`aosr.physics.room_paths`、:mod:`aosr.physics.amplitude` 與
:mod:`aosr.physics.totals`；晚期能量委派給 :mod:`aosr.physics.late_energy`。
本模組只接既有結果，不抄第二份算法。

幾何能量含干涉項（票 #302），不是上一代定義；此項是直達與反射同調和之間的交叉項。

**幾何路與晚期混響按反射階數分工**（票 #337，決策紙
``docs/decisions/stage-nine-reflection-order-is-a-setting.md`` 第 5 條）：交接階數 K 以內
的鏡面部分留在鏡像法，被散射掉的那一份與 K 階以上全部交給晚期混響。逐頻是

``E_geo = |p_direct + Σ_{k≤K} (1−s)^{k/2}·p_k + Σ_f p_f|² + Σ_{k≤K} [1−(1−s)^k]·A_k
+ (E_late − Σ_{k≤K} A_k)``

``p_k`` 是第 k 階牆面反射壓力複數和，每條先乘家具遮擋的板邊係數 ``min(1,|1−W|)``；``p_f`` 是家具
一次反射聲壓（含板邊係數 ``min(1,|W|)`` 與指向性、不乘房間散射），``(1−s)^{k/2}``
是「每次反射壓力幅值乘 √(1−s)」連乘 k 次；``A_k`` 是晚期混響精確解按反射階數展開的
第 k 階分量。報表四欄照這條定義拆：直達 ``|p_direct|²``、反射
``|Σ_{k≤K}(1−s)^{k/2}·p_k + Σ_f p_f|²``、干涉 ``2·Re(p_direct·conj(Σ …))``、晚期
``Σ_{k≤K}[1−(1−s)^k]·A_k + (E_late − Σ_{k≤K}A_k)``；四欄相加等於 ``E_geo``。

取代的是原定義 ``直達 + (1−s)·(反射 + 干涉) + s·晚期``——原式只乘一次 (1−s)、不是逐次
分流，而且 s=0 時 K 階以上鏡面沒有任何一路接手。

**K 是呼叫端可調的設定**（票 #341）：這一層每一支入口都吃一個 ``reflection_order_k``，
預設值是產品設定 ``config.three_lane_crossover.REFLECTION_ORDER_K``，所以沒給的呼叫端跟
先前逐位相同。合法範圍由 ``physics.room_paths`` 那一格
（``SUPPORTED_MIN_ORDER``～``SUPPORTED_MAX_ORDER``）守，這一層不再抄第二份界線；晚期那
一路的逐階展開跟鏡像法走**同一個** K，兩邊不准各拿各的。

家具模型的能量不守恆：被擋的牆面鏡面只減不補（散射進晚期仍照空房）；
家具鏡面只加、晚期不扣；板邊係數減掉的那一份不去任何地方。
板邊係數（票 #702，:mod:`aosr.physics.fresnel_edge`）是夾在 0 到 1 的實數：精確式在板邊附近會略超過 1 的起伏
截掉，所以任何一條路徑都不會被放大，只會少算；它不改相位、也不產生另一條繞射路徑。反射的 ``|W|`` 與遮擋的
``|1−W|`` 各自取振幅，兩者的能量相加不保證等於 1。直達不乘這個係數：被擋就整份剔除、沒擋維持原值。
家具吸音以整件吸音量進晚期一族（家具紙第 23 條），不逐路徑分配 (1−|R|²)；
家具不進有限元素，這些限制不是完整家具聲場的精度宣稱。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import repeat
from operator import attrgetter
from typing import cast

from aosr.config.art_lane import ART_N_PER_WALL_DEFAULT
from aosr.config.frequency_axis import (
    GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ,
    octave_cells_in_range,
)
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.amplitude import Materials
from aosr.physics.wall_reflections import WallReflectionSources
from aosr.physics.furniture_paths import attenuate_room_paths, direct_path_blockers, single_bounce_furniture_paths
from aosr.physics.furniture_scene import FurnitureLaneInputs, furniture_pressure_with_directivity
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.wall_surfaces import ZoneAbsorption, impedance_absorption_rows, zoned_wall_surface_response
from aosr.physics.late_energy import (
    LateEnergyInputs,
    LateEnergyOrderBand,
    LateEnergyOrderResult,
    solve_late_energy_by_order,
)
from aosr.physics.room_paths import RoomPath, image_source_paths
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.geometry.source_axis import SourceModel
from aosr.physics.source_directivity import apply_pressure_factor, two_parameter_power_ratio
from aosr.physics.totals import totals_and_pressure_sums_from_paths

WallImpedance = complex | float | Sequence[complex]
WallScattering = float | Sequence[float]


@dataclass(frozen=True)
class GeometricLaneResult:
    """細軸上逐頻的報表四欄、房間散射係數與幾何能量。

    ``reflected_energy`` 是**逐階縮放後**的鏡面同調和模平方
    ``|Σ_{k≤K}(1−s)^{k/2}·p_k + Σ_f p_f|²``、``interference_energy`` 是它與直達的交叉項，牆面
    已經含散射留存；``late_energy`` 是晚期混響交給幾何路的**那一份**
    ``Σ_{k≤K}[1−(1−s)^k]·A_k + (E_late − Σ_{k≤K}A_k)``，不是晚期混響總量 ``E_late``。
    四欄相加等於 ``geometric_energy``。``reflection_order_k`` 是這一跑用的交接階數。
    ``geometric_pressure`` 是早期鏡像法的複數總壓力（直達＋逐階縮放後的反射同調和，
    #434）；它的模平方對應早期三欄相加，不含晚期。
    被擋牆面鏡面只減不補；家具鏡面只加、晚期不扣；板邊係數減掉的不去任何地方。
    家具吸音以整件吸音量進晚期一族（家具紙第 23 條），不逐路徑分配 (1−|R|²)；家具不進有限元素。
    """

    frequencies_hz: tuple[float, ...]
    direct_energy: tuple[float, ...]
    reflected_energy: tuple[float, ...]
    interference_energy: tuple[float, ...]
    late_energy: tuple[float, ...]
    scattering: tuple[float, ...]
    geometric_energy: tuple[float, ...]
    reflection_order_k: int
    source_model: SourceModelSpec
    furniture: tuple[AbsoluteFurniture, ...] | None = None
    geometric_pressure: tuple[complex, ...] = ()


@dataclass(frozen=True)
class GeometricEarlyResult:
    """任意頻率軸上的鏡像法早期能量與房間散射係數。

    三欄早期能量與 :class:`GeometricLaneResult` 同名那三欄同一個定義（含散射留存），
    反射欄是 ``|Σ_{k≤K}(1−s)^{k/2}·p_k + Σ_f p_f|²``，干涉欄是其與直達的交叉項。
    三欄相加等於 ``|p_direct + Σ_{k≤K}(1−s)^{k/2}·p_k + Σ_f p_f|²``。
    ``geometric_pressure`` 是這個總和的複數本人（#434）；空 tuple 表示呼叫端自行建構的
    舊結果沒帶相位。
    被擋牆面鏡面只減不補；家具鏡面只加、晚期不扣；板邊係數減掉的不去任何地方。
    家具吸音以整件吸音量進晚期一族（家具紙第 23 條），不逐路徑分配 (1−|R|²)；家具不進有限元素。
    """

    frequencies_hz: tuple[float, ...]
    direct_energy: tuple[float, ...]
    reflected_energy: tuple[float, ...]
    interference_energy: tuple[float, ...]
    scattering: tuple[float, ...]
    reflection_order_k: int
    source_model: SourceModelSpec
    furniture: tuple[AbsoluteFurniture, ...] | None = None
    geometric_pressure: tuple[complex, ...] = ()


@dataclass(frozen=True)
class GeometricBandResult:
    """八度報表帶內依早期密軸、晚期細軸組成的算術平均。"""

    band_centers_hz: tuple[float, ...]
    direct_energy: tuple[float, ...]
    reflected_energy: tuple[float, ...]
    interference_energy: tuple[float, ...]
    late_energy: tuple[float, ...]
    scattering: tuple[float, ...]
    geometric_energy: tuple[float, ...]


def _impedance_rows(
    impedance_by_wall: Mapping[str, WallImpedance],
    frequencies_hz: tuple[float, ...],
) -> dict[str, tuple[complex, ...]]:
    rows: dict[str, tuple[complex, ...]] = {}
    for wall in Wall.wall_names():
        value = impedance_by_wall[wall]
        row = (
            tuple(complex(value) for _frequency in frequencies_hz)
            if isinstance(value, int | float | complex)
            else tuple(complex(item) for item in value)
        )
        if len(row) != len(frequencies_hz):
            if len(row) == len(GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ):
                raise ValueError(
                    "只有頻帶值的材料在細軸上怎麼取值待拍（實測資料要內插）"
                )
            raise ValueError(f"{wall} 的阻抗頻點數與 frequencies_hz 不同")
        rows[wall] = row
    return rows


def _scattering_rows(
    scattering_by_wall: Mapping[str, WallScattering],
    frequencies_hz: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    rows: dict[str, tuple[float, ...]] = {}
    for wall in Wall.wall_names():
        value = scattering_by_wall.get(wall, MATERIAL_SCATTERING_DEFAULT_S)
        row = (
            tuple(float(value) for _frequency in frequencies_hz)
            if isinstance(value, int | float)
            else tuple(float(item) for item in value)
        )
        if len(row) != len(frequencies_hz):
            raise ValueError(f"{wall} 的散射頻點數與 frequencies_hz 不同")
        rows[wall] = row
    return rows


def _wall_areas(room: Room) -> dict[str, float]:
    return {
        Wall.FLOOR.wall_name(): room.Lx * room.Ly,
        Wall.CEILING.wall_name(): room.Lx * room.Ly,
        Wall.X0.wall_name(): room.Ly * room.Lz,
        Wall.XL.wall_name(): room.Ly * room.Lz,
        Wall.Y0.wall_name(): room.Lx * room.Lz,
        Wall.YL.wall_name(): room.Lx * room.Lz,
    }


_WALL_NAMES = Wall.wall_names()


def _room_scattering(
    room: Room,
    rho_c_pa_s_per_m: float,
    impedance_by_wall: dict[str, tuple[complex, ...]],
    scattering_by_wall: dict[str, tuple[float, ...]],
    frequencies_hz: tuple[float, ...],
) -> tuple[float, ...]:
    """依 ``lib.physics.m4_pipeline`` 的反射能量權重合成房間 s。

    每面牆的阻抗與散射都不隨頻率變（:func:`_repeated`）時，每個頻帶是同一組運算、同樣的輸入，
    只算第一個頻帶再照頻帶數排開，數字跟逐頻帶算逐位相同；任何一面隨頻率變就逐頻帶算（#608）。
    """
    areas = _wall_areas(room)
    walls = Wall.wall_names()
    bands = len(frequencies_hz)
    if bands and all(
        len(impedance_by_wall[wall]) == bands and len(scattering_by_wall[wall]) == bands
        and _repeated(impedance_by_wall[wall]) and _repeated(scattering_by_wall[wall])
        for wall in walls
    ):
        return (_scattering_at(0, areas, rho_c_pa_s_per_m, impedance_by_wall, scattering_by_wall),) * len(
            frequencies_hz
        )
    return tuple(
        _scattering_at(frequency_index, areas, rho_c_pa_s_per_m, impedance_by_wall, scattering_by_wall)
        for frequency_index in range(len(frequencies_hz))
    )


def _scattering_at(
    frequency_index: int,
    areas: dict[str, float],
    rho_c_pa_s_per_m: float,
    impedance_by_wall: dict[str, tuple[complex, ...]],
    scattering_by_wall: dict[str, tuple[float, ...]],
) -> float:
    """一個頻帶的房間 s：原本迴圈裡那一段搬出來，只把牆名序列改成模組常數，算式一字未改。

    構造牆逐頻變，密軸每一對要算兩萬多個頻帶；每個頻帶重建兩次牆名序列就佔掉大半時間。
    """
    scattering_values = tuple(
        scattering_by_wall[wall][frequency_index] for wall in _WALL_NAMES
    )
    reflected_weights = tuple(
        areas[wall]
        * abs(
            (
                impedance_by_wall[wall][frequency_index]
                - rho_c_pa_s_per_m
            )
            / (
                impedance_by_wall[wall][frequency_index]
                + rho_c_pa_s_per_m
            )
        )
        ** 2
        for wall in _WALL_NAMES
    )
    denominator = sum(reflected_weights)
    if denominator == 0.0:
        return 0.0
    if all(value == scattering_values[0] for value in scattering_values):
        return scattering_values[0]
    numerator = sum(
        weight * scattering
        for weight, scattering in zip(
            reflected_weights, scattering_values, strict=True
        )
    )
    return numerator / denominator


def _repeated(values: Sequence[complex] | Sequence[float]) -> bool:
    """整條序列每一項都跟第一項逐位相同才算（#608）。

    先用 ``count`` 在 C 層比相等（同一個物件也算，NaN 只有同一個物件才算），再要求整條型別一致
    （0.0 == 0j 相等但算法不同）；第一項有零的那個分量再比整條的正負號（+0.0 與 -0.0 相等但乘出來的
    零號可能不同），都交給內建函式整條掃。
    """
    if not values:
        return False
    first = values[0]
    if values.count(first) != len(values) or set(map(type, values)) != {type(first)}:
        return False
    if isinstance(first, complex):
        columns: tuple[tuple[float, Iterable[float]], ...] = (
            (first.real, map(attrgetter("real"), values)),
            (first.imag, map(attrgetter("imag"), values)),
        )
    else:
        columns = ((float(first), cast(Sequence[float], values)),)
    return all(
        part != 0.0 or set(map(math.copysign, repeat(1.0), column)) == {math.copysign(1.0, part)}
        for part, column in columns
    )


def _geometric_energy(
    direct: tuple[float, ...],
    reflected: tuple[float, ...],
    interference: tuple[float, ...],
    late_share: tuple[float, ...],
) -> tuple[float, ...]:
    """報表四欄相加就是 ``E_geo``（決策紙第 5 條最後一行）。"""
    return tuple(
        direct_value + reflected_value + interference_value + late_value
        for direct_value, reflected_value, interference_value, late_value in zip(
            direct, reflected, interference, late_share, strict=True
        )
    )


def _order_scaled_reflected_pressure(
    reflected_pressure_by_order: tuple[tuple[complex, ...], ...],
    scattering: tuple[float, ...],
) -> tuple[complex, ...]:
    """逐頻算 ``Σ_{k=1..K} (1−s)^{k/2}·p_k``。

    能量乘 (1−s)、壓力幅值就乘 √(1−s)，連乘 k 次得 ``(1−s)^{k/2}``；散射掉的那一份不留
    在鏡像法這一路，改由晚期混響接手（``_late_share_energy``）。
    """
    combined = []
    for frequency_index, s_value in enumerate(scattering):
        retained = 1.0 - s_value
        total = 0j
        for order, column in enumerate(reflected_pressure_by_order, start=1):
            total += retained ** (order / 2.0) * column[frequency_index]
        combined.append(total)
    return tuple(combined)


def _late_share_energy(
    late_bands: tuple[LateEnergyOrderBand, ...],
    scattering: tuple[float, ...],
) -> tuple[float, ...]:
    """逐頻算晚期那一欄：``Σ_{k≤K}[1−(1−s)^k]·A_k + (E_late − Σ_{k≤K}A_k)``。

    前一段是 K 階以內被散射掉的那一份，後一段是 K 階以上那一整段尾巴；兩段都非負，
    所以這一欄不會把總能量拉成負的。
    """
    shares = []
    for band, s_value in zip(late_bands, scattering, strict=True):
        retained = 1.0 - s_value
        scattered = 0.0
        for order, energy in enumerate(band.energy_by_order, start=1):
            scattered += (1.0 - retained**order) * energy
        shares.append(scattered + band.tail_energy)
    return tuple(shares)


def _reflected_energy(reflected_pressure: tuple[complex, ...]) -> tuple[float, ...]:
    """反射那一欄：逐階縮放後同調和的模平方。"""
    return tuple(abs(pressure) ** 2 for pressure in reflected_pressure)


def _interference_energy(
    direct_pressure: tuple[complex, ...],
    reflected_pressure: tuple[complex, ...],
) -> tuple[float, ...]:
    """逐頻算 ``2*Re(pd*conj(pr))``；不用三個能量相減。"""
    return tuple(
        2.0 * (direct * reflected.conjugate()).real
        for direct, reflected in zip(
            direct_pressure, reflected_pressure, strict=True
        )
    )


def _selected_mean(values: tuple[float, ...], indices: tuple[int, ...]) -> float:
    return sum(values[index] for index in indices) / len(indices)


def average_geometric_lane_to_bands(
    result: GeometricLaneResult,
    *,
    band_centers_hz: tuple[float, ...] = GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ,
) -> GeometricBandResult:
    """依 ``[fc/√2, fc·√2)`` 算各項細頻點能量的算術平均。"""
    direct = []
    reflected = []
    interference = []
    late = []
    scattering = []
    geometric = []
    root_two = math.sqrt(2.0)
    for center in band_centers_hz:
        lower = center / root_two
        upper = center * root_two
        indices = tuple(
            index
            for index, frequency in enumerate(result.frequencies_hz)
            if lower <= frequency < upper
        )
        if not indices:
            raise ValueError(f"{center} Hz 頻帶內沒有頻點")
        direct.append(_selected_mean(result.direct_energy, indices))
        reflected.append(_selected_mean(result.reflected_energy, indices))
        interference.append(_selected_mean(result.interference_energy, indices))
        late.append(_selected_mean(result.late_energy, indices))
        scattering.append(_selected_mean(result.scattering, indices))
        geometric.append(_selected_mean(result.geometric_energy, indices))
    return GeometricBandResult(
        band_centers_hz=band_centers_hz,
        direct_energy=tuple(direct),
        reflected_energy=tuple(reflected),
        interference_energy=tuple(interference),
        late_energy=tuple(late),
        scattering=tuple(scattering),
        geometric_energy=tuple(geometric),
    )


def _same_order_k(
    fine_result: GeometricLaneResult,
    dense_early_result: GeometricEarlyResult,
    reflection_order_k: int,
) -> None:
    """兩軸與報表宣告的交接階數必須是同一個 K，不是就當場 ``ValueError``。

    K 不同的兩份平均起來會得到一份**誰的 K 都不是**的報表，而報表只印得出一個 K
    ——那種不一致沒有人看得出來，所以在平均之前就擋。
    """
    for name, result_k in (
        ("細軸", fine_result.reflection_order_k),
        ("密軸", dense_early_result.reflection_order_k),
    ):
        if result_k != reflection_order_k:
            raise ValueError(
                f"{name}那一份用的交接階數是 {result_k}，不是這一份報表宣告的 "
                f"{reflection_order_k}：兩軸與報表必須是同一個 K"
            )


def _indices_in_band(
    frequencies_hz: tuple[float, ...], lower: float, upper: float
) -> tuple[int, ...]:
    """帶內（``[lower, upper)``）的頻點索引。"""
    return tuple(
        index for index, frequency in enumerate(frequencies_hz) if lower <= frequency < upper
    )


def _octave_weighted_mean(
    frequencies_hz: tuple[float, ...],
    values: tuple[float, ...],
    indices: tuple[int, ...],
    bounds_hz: tuple[float, float],
) -> float:
    """#435：細軸逐點值按每點代表的八度寬度平均（格子切到帶的兩緣），加密不讓帶內低段多拿票。"""
    weights = octave_cells_in_range(tuple(frequencies_hz[index] for index in indices), bounds_hz)
    return sum(
        weight * values[index] for weight, index in zip(weights, indices, strict=True)
    ) / sum(weights)


def average_geometric_lane_to_bands_with_dense_early(
    fine_result: GeometricLaneResult,
    dense_early_result: GeometricEarlyResult,
    *,
    band_centers_hz: tuple[float, ...] = GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ,
    reflection_order_k: int = REFLECTION_ORDER_K,
) -> GeometricBandResult:
    """密軸平均鏡像法早期三欄，細軸平均晚期那一欄。

    兩欄早期與晚期都已經含散射留存（逐階分工，見模組說明），所以這裡只是各自取平均
    再相加，不再乘任何一次 ``1−s``。
    #435：細軸加密不能讓帶內低段多拿票；只有細軸晚期用八度寬度平均，密軸早期仍照舊。

    ``reflection_order_k`` 是這一份報表宣告用的交接階數，由 :func:`_same_order_k` 比對
    （理由見那一支）。"""
    _same_order_k(fine_result, dense_early_result, reflection_order_k)
    if fine_result.source_model != dense_early_result.source_model:
        raise ValueError("細軸與密軸的 source_model 不同")
    if fine_result.furniture != dense_early_result.furniture:
        raise ValueError("細軸與密軸使用的家具不同")
    direct = []
    reflected = []
    interference = []
    late = []
    scattering = []
    geometric = []
    root_two = math.sqrt(2.0)
    for center in band_centers_hz:
        lower = center / root_two
        upper = center * root_two
        dense_indices = _indices_in_band(dense_early_result.frequencies_hz, lower, upper)
        fine_indices = _indices_in_band(fine_result.frequencies_hz, lower, upper)
        if not dense_indices or not fine_indices:
            raise ValueError(f"{center} Hz 頻帶內沒有頻點")
        late_mean = _octave_weighted_mean(
            fine_result.frequencies_hz, fine_result.late_energy, fine_indices, (lower, upper)
        )
        direct.append(_selected_mean(dense_early_result.direct_energy, dense_indices))
        reflected.append(
            _selected_mean(dense_early_result.reflected_energy, dense_indices)
        )
        interference.append(
            _selected_mean(dense_early_result.interference_energy, dense_indices)
        )
        late.append(late_mean)
        scattering.append(
            _selected_mean(dense_early_result.scattering, dense_indices)
        )
        dense_early_energy = tuple(
            dense_early_result.direct_energy[index]
            + dense_early_result.reflected_energy[index]
            + dense_early_result.interference_energy[index]
            for index in dense_indices
        )
        geometric.append(
            _selected_mean(dense_early_energy, tuple(range(len(dense_early_energy))))
            + late_mean
        )
    return GeometricBandResult(
        band_centers_hz=band_centers_hz,
        direct_energy=tuple(direct),
        reflected_energy=tuple(reflected),
        interference_energy=tuple(interference),
        late_energy=tuple(late),
        scattering=tuple(scattering),
        geometric_energy=tuple(geometric),
    )


def require_clear_direct_path(source: Point, receiver: Point, furniture: FurnitureLaneInputs) -> None:
    """直達維持硬判：中心線被任何一件家具擋住就整份拒收，說出是哪幾件；沒擋不衰減。"""
    blockers = direct_path_blockers({"聲源": source.as_tuple()}, {"接收點": receiver.as_tuple()},
        furniture.furniture, margin_m=furniture.margin_m)[("聲源", "接收點")]
    if blockers:
        raise ValueError("直達路徑被家具擋住，不符合擺位要求：" + "、".join(blockers))


def _add_furniture_pressure(reflected_pressure: tuple[complex, ...], furniture: FurnitureLaneInputs,
                            source: Point, receiver: Point, frequencies_hz: tuple[float, ...],
                            rho_c: float, c: float, source_model: SourceModelSpec) -> tuple[complex, ...]:
    """牆面和已乘散射；依固定代號與面序逐條加入家具聲壓，不再乘散射。"""
    directivity = directivity_to_apply(source_model)
    impedances = {item.furniture_id: values for item, values in furniture.impedance_by_item}
    combined = reflected_pressure
    for path in single_bounce_furniture_paths(source.as_tuple(), receiver.as_tuple(), furniture.furniture,
                                              c=c, margin_m=furniture.margin_m):
        pressure = furniture_pressure_with_directivity(path, frequencies_hz, impedances[path.furniture_id],
            rho_c=rho_c, c=c, model=SourceModel.OMNIDIRECTIONAL if directivity is None else SourceModel.TWO_PARAMETER,
            source=source, aim=None if directivity is None else directivity[1],
            params=None if directivity is None else directivity[0])
        combined = tuple(wall + item for wall, item in zip(combined, pressure, strict=True))
    return combined



def _source_normal_rows(
    sources: WallReflectionSources, frequencies_hz: tuple[float, ...], rho_c_pa_s_per_m: float,
) -> dict[str, tuple[complex, ...]]:
    """反射來源要跟這一路同一條頻率軸、同一個 ρc；房間散射從它拿垂直入射列。"""
    if sources.fixed_materials.frequencies_hz != frequencies_hz:
        raise ValueError("反射來源的頻率軸與幾何路不同")
    if sources.fixed_materials.rho_c != rho_c_pa_s_per_m:
        raise ValueError("反射來源的 rho_c 與幾何路不同：反射與房間散射會用到兩組空氣")
    return {} if sources.has_rectangle_zones else sources.normal_rows()


def _partition_scattering(
    room: Room, sources: WallReflectionSources, scattering: dict[str, tuple[float, ...]],
) -> tuple[float, ...]:
    """#562：原 _scattering_at 算式，以面積×垂直入射反射能量逐區加權。

    矩形分區的材料自己帶了散射係數就用它（#1400），沒帶就用那面牆的列。
    """
    if sources.room != room:
        raise ValueError("分區反射來源的房間與幾何路不同")
    whole, zones = sources.partition_normal_rows()
    areas = _wall_areas(room)
    axis = sources.fixed_materials.frequencies_hz
    entries = []
    for wall in Wall.all():
        name = wall.wall_name()
        if wall in zones:
            for zone in (sources.rectangle_zones_by_wall or {})[wall]:
                row = scattering[name] if zone.scattering is None else zone.scattering.on_axis(axis)
                entries.append((row, (zone.u_m[1]-zone.u_m[0])*(zone.v_m[1]-zone.v_m[0]), zones[wall][zone.id]))
        else:
            z = whole[wall]
            assert z is not None
            entries.append((scattering[name], areas[name], z))
    result = []
    rho_c = sources.fixed_materials.rho_c
    for i in range(len(axis)):
        weights = tuple(area*abs(((z if isinstance(z, float) else z[i])-rho_c)/
            ((z if isinstance(z, float) else z[i])+rho_c))**2 for _row, area, z in entries)
        values = tuple(row[i] for row, _area, _z in entries)
        denominator = sum(weights)
        result.append(0.0 if denominator == 0.0 else values[0] if all(s == values[0] for s in values)
                      else sum(w*s for w, s in zip(weights, values, strict=True))/denominator)
    return tuple(result)


def _apply_source_directivity(
    paths: list[RoomPath],
    source_model: SourceModelSpec,
    source: Point,
    receiver: Point,
    frequencies_hz: tuple[float, ...],
) -> list[RoomPath]:
    """解析近似時逐路徑乘 D；全向原樣回傳。"""
    directivity = directivity_to_apply(source_model)
    if directivity is None:
        return paths
    curve, aim = directivity
    return apply_pressure_factor(
        paths, receiver, frequencies_hz, SourceModel.TWO_PARAMETER,
        source=source, aim=aim, params=curve,
    )


def _total_pressure(
    direct_pressure: tuple[complex, ...],
    reflected_pressure: tuple[complex, ...],
) -> tuple[complex, ...]:
    """直達與逐階縮放後反射同調和的複數總和（#434）。"""
    return tuple(
        direct + reflected
        for direct, reflected in zip(direct_pressure, reflected_pressure, strict=True)
    )


def _apply_late_power_ratio(
    late_energy: tuple[float, ...],
    source_model: SourceModelSpec,
    frequencies_hz: tuple[float, ...],
) -> tuple[float, ...]:
    """解析近似時晚期能量乘一次 g；全向原樣回傳。"""
    directivity = directivity_to_apply(source_model)
    if directivity is None:
        return late_energy
    g = two_parameter_power_ratio(frequencies_hz, directivity[0])
    return tuple(value * float(ratio) for value, ratio in zip(late_energy, g, strict=True))


def solve_geometric_early_lane(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    impedance_by_wall: Mapping[str, WallImpedance],
    scattering_by_wall: Mapping[str, WallScattering] | None = None,
    reflection_order_k: int = REFLECTION_ORDER_K,
    furniture: FurnitureLaneInputs | None = None,
    reflection_sources: WallReflectionSources | None = None,
) -> GeometricEarlyResult:
    """以既有鏡像法算任意頻率軸上的早期幾何項（含逐階散射留存），不求晚期。

    鏡像法只列舉到交接階數 ``reflection_order_k``；該階以上不在這一路，由晚期混響接手。
    不給就是產品設定 ``REFLECTION_ORDER_K``；超出合法範圍由 :func:`image_source_paths`
    丟 ``ValueError``（界線住那一支，這裡不抄第二份）。
    給了 ``reflection_sources`` 時，路徑反射與房間散射的阻抗都從它拿，``impedance_by_wall`` 只過格式檢查；
    它的頻率軸與 ρc 要跟這一路相同，不同就丟 ``ValueError``。
    ``geometric_pressure`` 是早期總壓力（#434）；密軸與細軸都用同一支，讓報表逐點有相位。
    """
    impedance_rows = (_impedance_rows(impedance_by_wall, frequencies_hz)
                      if reflection_sources is None or not reflection_sources.has_rectangle_zones else {})
    scattering_rows = _scattering_rows(scattering_by_wall or {}, frequencies_hz)
    materials = (Materials(rho_c_pa_s_per_m, frequencies_hz, impedance_rows)
                 if reflection_sources is None else None)
    if reflection_sources is not None:
        impedance_rows = _source_normal_rows(reflection_sources, frequencies_hz, rho_c_pa_s_per_m)
    paths = image_source_paths(
        room,
        source,
        receiver,
        sound_speed_m_s,
        max_order=reflection_order_k,
        materials=materials, reflection_sources=reflection_sources,
    )
    if furniture is not None:
        require_clear_direct_path(source, receiver, furniture)
    paths = _apply_source_directivity(paths, source_model, source, receiver, frequencies_hz)
    if furniture is not None:
        paths, _ = attenuate_room_paths(paths, source.as_tuple(), receiver.as_tuple(), furniture.furniture,
                                        frequencies_hz, c=sound_speed_m_s, margin_m=furniture.margin_m)
    path_totals, pressure_sums = totals_and_pressure_sums_from_paths(paths)
    scattering = (_partition_scattering(room, reflection_sources, scattering_rows)
        if reflection_sources is not None and reflection_sources.has_rectangle_zones else _room_scattering(
        room,
        rho_c_pa_s_per_m,
        impedance_rows,
        scattering_rows,
        frequencies_hz,
    ))
    reflected_pressure = _order_scaled_reflected_pressure(
        pressure_sums.reflected_pressure_by_order,
        scattering,
    )
    if furniture is not None:
        reflected_pressure = _add_furniture_pressure(reflected_pressure, furniture, source, receiver,
            frequencies_hz, rho_c_pa_s_per_m, sound_speed_m_s, source_model)
    geometric_pressure = _total_pressure(pressure_sums.direct_pressure, reflected_pressure)
    return GeometricEarlyResult(
        frequencies_hz=frequencies_hz,
        direct_energy=path_totals.direct_energy,
        reflected_energy=_reflected_energy(reflected_pressure),
        interference_energy=_interference_energy(
            pressure_sums.direct_pressure,
            reflected_pressure,
        ),
        scattering=scattering,
        reflection_order_k=reflection_order_k,
        source_model=source_model,
        furniture=None if furniture is None else furniture.absolute_furniture,
        geometric_pressure=geometric_pressure,
    )


def solve_geometric_lane(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    impedance_by_wall: Mapping[str, WallImpedance],
    scattering_by_wall: Mapping[str, WallScattering] | None = None,
    reflection_order_k: int = REFLECTION_ORDER_K,
    late_result: LateEnergyOrderResult | None = None,
    absorption_by_wall: Mapping[str, tuple[float, ...]] | None = None,
    absorption_by_zone: ZoneAbsorption | None = None,
    furniture: FurnitureLaneInputs | None = None, reflection_sources: WallReflectionSources | None = None,
) -> GeometricLaneResult:
    """以既有鏡像法與晚期精確解計算細軸上的報表四欄與幾何能量。

    晚期那一路按**同一個** ``reflection_order_k`` 展開（:func:`~aosr.physics.late_energy
    .solve_late_energy_by_order`），K 階以內被散射掉的那一份與 K 階以上的尾巴合成
    ``late_energy`` 那一欄；鏡像法那三欄只留 K 階以內沒被散射掉的部分。不給就是產品設定
    ``REFLECTION_ORDER_K``。可傳入同房間、同細軸、同 K 已算好的 ``late_result`` 共用；
    不給時以 absorption_by_wall（逐面吸音率）求解；舊阻抗呼叫由牆面響應換算。

    沒給 ``late_result`` 而由本函式自己算晚期的那一支**不含空氣與家具**：空氣吸收與家具整件
    吸音量都由呼叫端先算進吸音率列、再放進 ``late_result`` 帶進來（見
    :mod:`aosr.physics.three_lane_report_batch` 的 ``_prepare_late_family``）。產品唯一的呼叫點
    一定帶 ``late_result``，只有考卷走得到自己算的那一支。
    """
    if absorption_by_zone and (reflection_sources is None or not reflection_sources.has_rectangle_zones):
        raise ValueError("分區吸音率必須同時提供分區反射來源，不能用整面阻抗代替早期反射")
    impedance_rows = (_impedance_rows(impedance_by_wall, frequencies_hz)
                      if reflection_sources is None or not reflection_sources.has_rectangle_zones else {})
    early = solve_geometric_early_lane(
        source_model=source_model, room=room, source=source, receiver=receiver,
        sound_speed_m_s=sound_speed_m_s,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        frequencies_hz=frequencies_hz,
        impedance_by_wall=impedance_rows,
        scattering_by_wall=scattering_by_wall,
        reflection_order_k=reflection_order_k,
        furniture=furniture, reflection_sources=reflection_sources,
    )
    if late_result is None:
        absorption_by_wall, absorption_by_zone = _late_absorption_rows(room, frequencies_hz,
            sound_speed_m_s, reflection_sources, absorption_by_wall, absorption_by_zone, impedance_rows, rho_c_pa_s_per_m)
        late_result = _solve_geometric_late_energy_rows(
            room=room,
            rho_c_pa_s_per_m=rho_c_pa_s_per_m,
            frequencies_hz=frequencies_hz,
            absorption_by_wall=absorption_by_wall,
            absorption_by_zone=absorption_by_zone,
            reflection_order_k=reflection_order_k,
        )
    if late_result.max_order != reflection_order_k or tuple(
        band.frequency_hz for band in late_result.bands
    ) != frequencies_hz:
        raise ValueError("晚期混響的交接階數或頻率軸與幾何路不符")
    late_energy = _late_share_energy(late_result.bands, early.scattering)
    late_energy = _apply_late_power_ratio(late_energy, source_model, frequencies_hz)
    return GeometricLaneResult(
        frequencies_hz=frequencies_hz,
        direct_energy=early.direct_energy,
        reflected_energy=early.reflected_energy,
        interference_energy=early.interference_energy,
        late_energy=late_energy,
        scattering=early.scattering,
        geometric_energy=_geometric_energy(
            early.direct_energy,
            early.reflected_energy,
            early.interference_energy,
            late_energy,
        ),
        reflection_order_k=reflection_order_k,
        source_model=source_model,
        furniture=early.furniture,
        geometric_pressure=early.geometric_pressure,
    )


def _late_absorption_rows(
    room: Room, frequencies_hz: tuple[float, ...], sound_speed_m_s: float,
    reflection_sources: WallReflectionSources | None, absorption_by_wall: Mapping[str, tuple[float, ...]] | None,
    absorption_by_zone: ZoneAbsorption | None, impedance_rows: Mapping[str, tuple[complex, ...]], rho_c: float,
) -> tuple[Mapping[str, tuple[float, ...]], ZoneAbsorption | None]:
    """未提供晚期列時，分區來源用逐區響應；原整面入口仍沿原阻抗換算。"""
    if absorption_by_wall is None and reflection_sources is not None and reflection_sources.has_rectangle_zones:
        surfaces = zoned_wall_surface_response(room, reflection_sources.surface_partition(), frequencies_hz,
            density_kg_m3=reflection_sources.density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        absorption_by_wall = surfaces.named_rows(frequencies_hz)
        if absorption_by_zone is None:
            absorption_by_zone = surfaces.named_zone_rows(frequencies_hz)
    return (absorption_by_wall if absorption_by_wall is not None else impedance_absorption_rows(impedance_rows, rho_c),
            absorption_by_zone)


def solve_geometric_late_energy(
    *,
    room: Room,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    absorption_by_wall: Mapping[str, tuple[float, ...]],
    absorption_by_zone: ZoneAbsorption | None = None,
    reflection_order_k: int = REFLECTION_ORDER_K,
) -> LateEnergyOrderResult:
    """以細軸吸音率算不依賴聲源與接收點的逐階晚期混響。"""
    return _solve_geometric_late_energy_rows(
        room=room,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        frequencies_hz=frequencies_hz,
        absorption_by_wall=absorption_by_wall,
        absorption_by_zone=absorption_by_zone,
        reflection_order_k=reflection_order_k,
    )


def _solve_geometric_late_energy_rows(
    *,
    room: Room,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    absorption_by_wall: Mapping[str, tuple[float, ...]],
    absorption_by_zone: ZoneAbsorption | None = None,
    reflection_order_k: int,
) -> LateEnergyOrderResult:
    """共用牆面響應給的吸音率列及晚期混響算式。"""
    return solve_late_energy_by_order(
        LateEnergyInputs(
            room=room,
            rho_c_pa_s_per_m=rho_c_pa_s_per_m,
            frequencies_hz=frequencies_hz,
            absorption_by_wall=dict(absorption_by_wall),
            absorption_by_zone=absorption_by_zone,
            n_per_wall=ART_N_PER_WALL_DEFAULT,
            domain_alpha_bar_max=math.inf,
        ),
        max_order=reflection_order_k,
    )
