"""有限元素、幾何與晚期衰減的結構化物理量報表。

本模組只接既有純計算入口：阻抗先轉 Paris 無規入射吸音率，交給 crossover 算交接；
有限元素使用 300 Hz 正式網格；幾何逐點使用完整細軸，頻帶的鏡像法部分另用
0.5 Hz 密軸。頻帶的直達、反射、干涉與 s 欄是密軸平均；晚期、T20、T30
與權重欄是細軸平均，其中權重只供閱讀。幾何能量由密軸早期平均加細軸
晚期平均；幾何貢獻則在兩軸逐點乘各自權重後才平均，所以權重欄乘幾何
能量欄不等於幾何貢獻欄，總和要用 FEM 與幾何兩個貢獻欄驗算。
它不讀檔、不印字，也不提供命令列入口。
驗證報表把 300 Hz 以下換成 1 Hz 軸並重算整份逐點結果；頻帶細軸欄按八度寬度平均，
T20/T30 仍沿正式細軸，0.5 Hz 早期路不換軸（#435）。

幾何能量含干涉項（票 #302），不是上一代定義。幾何路與晚期混響按反射階數分工
（票 #337）：報表四欄的反射與干涉已經含散射留存、晚期那一欄是晚期混響交給幾何路
的那一份，四欄相加等於幾何能量；定義與算式住 :mod:`aosr.physics.geometric_lane`。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from aosr.config.art_lane import (
    ART_N_PER_WALL_DEFAULT,
    ART_WLS_T20_LO_DB,
    ART_WLS_T30_LO_DB,
    LATE_DECAY_ORDERS,
)
from aosr.config.capabilities import Capability
from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import (
    FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
    GEOMETRIC_BAND_FREQUENCIES_HZ,
    GEOMETRIC_LANE_FREQUENCIES_HZ,
    LATE_DECAY_FREQUENCIES_HZ,
    GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ,
    LowFrequencyAxis,
    low_frequency_axis_frequencies,
    octave_cells_in_range,
)
from aosr.config.three_lane_crossover import (
    CROSSOVER_LOWER_FLOOR_HZ,
    REFLECTION_ORDER_K,
)
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
from aosr.physics.wall_surfaces import ZoneAbsorption
from aosr.physics.crossover import (
    CrossoverWeights,
    crossover_weights,
    eyring_t60_by_band,
    schroeder_frequency_hz,
)
from aosr.physics.fem_batch import FemEnergyValues as FemEnergyValues, lining_arguments, solve_fem_energies_many
from aosr.physics.fem_helmholtz import (
    FrequencyWallImpedances,
    solve_fem_helmholtz,
)
from aosr.physics.geometric_lane import (
    GeometricEarlyResult,
    GeometricLaneResult,
    average_geometric_lane_to_bands_with_dense_early,
)
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.late_decay import (
    DecayRangeError,
    LateDecayBand,
    LateDecayResult,
    solve_late_decay,
    solve_late_decay_t20,
)
from aosr.physics.late_energy import LateEnergyInputs, LateEnergyOrderResult
from aosr.physics.plan_linings import PlanLining
from aosr.geometry.report_surfaces import WallScattering, ZonesByWall, report_materials_code
from aosr.geometry.report_source import SourceModelSpec
from aosr.physics.three_lane_report_materials import (
    _wall_impedances as _wall_impedances,
)

if TYPE_CHECKING:
    from aosr.physics.room_preparation import RoomPreparation


@dataclass(frozen=True)
class ThreeLanePoint:
    """一個有完整接合支撐的細軸頻點。

    ``reflected_energy``、``interference_energy`` 已經含散射留存，``late_energy`` 是
    晚期混響交給幾何路的那一份（不是晚期混響總量）；四欄相加等於 ``geometric_energy``。
    ``fem_pressure_*`` 與 ``geometric_pressure_*`` 是 #434 的複數聲壓（實部／虛部）；
    舊呼叫端或替身沒有提供時是 ``None``，能量欄不受影響。
    """

    frequency_hz: float
    fem_energy: float | None
    direct_energy: float
    reflected_energy: float
    interference_energy: float
    late_energy: float
    scattering: float
    geometric_energy: float
    w_fem: float
    w_geo: float
    total_energy: float
    fem_pressure_real: float | None = None
    fem_pressure_imag: float | None = None
    geometric_pressure_real: float | None = None
    geometric_pressure_imag: float | None = None


@dataclass(frozen=True)
class ThreeLaneBandReport:
    """一個八度帶的線性能量、平均權重與晚期衰減時間。

    ``fem_energy`` 只平均帶內實際有有限元素值的點；沒有就為 ``None``，
    ``fem_point_count`` 明列這個子集的點數。``direct_energy``、
    ``reflected_energy``、``interference_energy`` 與 ``scattering`` 是帶內密頻率
    點平均；``late_energy``、``t20_s``、``t30_s``、``w_fem`` 與 ``w_geo`` 是帶內
    細軸點平均，兩個權重欄只供閱讀。四欄能量都已經含散射留存（逐階分工），
    ``late_energy`` 是晚期混響交給幾何路的那一份，不是晚期混響總量。

    ``geometric_energy`` 是密頻率點的早期能量平均，加上細軸點的晚期那一欄
    平均。``geometric_contribution`` 在密頻率早期與細軸晚期各自逐點乘
    ``w_geo`` 後才平均。因此 ``w_geo * geometric_energy`` 不等於
    ``geometric_contribution``；``total_energy`` 要用 ``fem_contribution`` 與
    ``geometric_contribution`` 兩欄相加驗算。
    #435 的細軸帶內欄改按每八度等權；上面「點平均」只表示取值來源，密軸與 T20/T30 不變。
    """

    center_frequency_hz: float
    fem_energy: float | None
    fem_point_count: int
    direct_energy: float
    reflected_energy: float
    interference_energy: float
    late_energy: float
    scattering: float
    geometric_energy: float
    fem_contribution: float
    geometric_contribution: float
    total_energy: float
    w_fem: float
    w_geo: float
    f_s_hz: float
    capped_by_upper_limit: bool
    t20_s: float | None
    t20_unavailable_reason: str | None
    t30_s: float | None
    t30_unavailable_reason: str | None


@dataclass(frozen=True)
class _BandDecayUnavailable:
    """報表帶內只有衰減範圍不足可以轉成欄位狀態。"""

    t20_reason: str | None = None
    t30_reason: str | None = None


@dataclass(frozen=True)
class _ReportLateDecay:
    """報表專用的可用細軸結果與逐帶不可算原因。"""

    result: LateDecayResult
    unavailable_by_center_hz: dict[float, _BandDecayUnavailable]


@dataclass(frozen=True)
class _BandSelection:
    """一個報表帶在細軸、密軸、FEM 與衰減結果中的成員。"""

    geometric_indices: tuple[int, ...]
    dense_indices: tuple[int, ...]
    report_points: tuple[ThreeLanePoint, ...]
    fem_values: tuple[float, ...]
    fem_frequencies_hz: tuple[float, ...]
    decay_points: tuple[LateDecayBand, ...]


@dataclass(frozen=True)
class ReportCapability:
    """這份報表落在能力表哪一條組合，以及那一條本人（或沒查表）。

    報表帶著自己的驗證範圍走：讀報表的人不必另外翻能力表，就知道這條路
    今天是 validated 還是 experimental、憑什麼這麼說，以及那一條宣告的頻率
    範圍與輸出欄——只印狀態的話，validated 會看起來蓋到整條軸與所有欄位。

    ``record`` 只收表上那一條 :class:`~aosr.config.capabilities.Capability`
    本人或 ``None``（``None``＝呼叫端沒給能力表、這一跑沒有查證）。不再逐格收
    ``status``／``evidence``／``frequency_hz``／``outputs``：那條路讓「validated
    卻沒有 evidence」與「範圍沒給、輸出欄給了卻被丟掉」都造得出來；收成一格
    之後，規則只剩載入器一處，上面兩條在建構那一刻就 :class:`~pydantic.ValidationError`。
    """

    entry: str
    room: str
    materials: str
    record: Capability | None


@dataclass(frozen=True)
class ThreeLaneReport:
    """一個房間、源與收點的三路頻率域物理量報表。

    ``reflection_order_k`` 是這一跑幾何路與晚期混響的交接階數（決策紙要求報表把當次用
    的 K 印出來）；它就是 ``geometric_lane.reflection_order_k`` 那一格。
    ``low_frequency_axis`` 記錄這份完整報表的搜尋或驗證軸身分。
    """

    capability: ReportCapability
    source_model: SourceModelSpec
    low_frequency_axis: LowFrequencyAxis
    f_s_hz: float
    reflection_order_k: int
    crossover_lower_hz: float
    crossover_upper_hz: float
    capped_by_upper_limit: bool
    eyring_t60_by_band_s: dict[float, float]
    fem_frequencies_hz: tuple[float, ...]
    fem_energy: tuple[float, ...]
    full_axis_weights: CrossoverWeights
    geometric_lane: GeometricLaneResult
    late_decay: LateDecayResult
    points: tuple[ThreeLanePoint, ...]
    bands: tuple[ThreeLaneBandReport, ...]
    late_decay_frequency_policy: str
    furniture: tuple[AbsoluteFurniture, ...] | None = None
    construction_notes_by_wall: dict[str, tuple[ConstructionNote, ...]] | None = None


def stitch_energy_points(
    *,
    frequencies_hz: tuple[float, ...],
    fem_energy_by_frequency: Mapping[float, float],
    geometric_lane: GeometricLaneResult,
    geometric_indices: tuple[int, ...],
    weights: CrossoverWeights,
    fem_pressure_by_frequency: Mapping[float, complex] | None = None,
) -> tuple[ThreeLanePoint, ...]:
    """逐點接合能量；正 FEM 權重沒有 FEM 值時直接報錯。

    ``fem_pressure_by_frequency`` 是 #434 的複數聲壓；不給時（舊呼叫端與替身）逐點
    壓力欄留 ``None``，既有的能量接合與計分不受影響。幾何壓力從
    ``geometric_lane.geometric_pressure`` 取，長度對不上時同樣留空。
    """
    size = len(frequencies_hz)
    if not (
        len(geometric_indices) == size
        and len(weights.w_fem) == size
        and len(weights.w_geo) == size
    ):
        raise ValueError("接合頻率、幾何索引與權重長度不同")
    geometric_pressures = geometric_lane.geometric_pressure
    if len(geometric_pressures) != len(geometric_lane.frequencies_hz):
        geometric_pressures = ()
    points = []
    for index, frequency in enumerate(frequencies_hz):
        geometric_index = geometric_indices[index]
        if geometric_lane.frequencies_hz[geometric_index] != frequency:
            raise ValueError("接合頻率與幾何細軸沒有對齊")
        w_fem = weights.w_fem[index]
        fem_energy = fem_energy_by_frequency.get(frequency)
        if w_fem > 0.0 and fem_energy is None:
            raise ValueError(f"{frequency:g} Hz 的 w_fem > 0 卻沒有有限元素能量")
        fem_value = None if fem_energy is None else float(fem_energy)
        geometric_value = geometric_lane.geometric_energy[geometric_index]
        fem_contribution = 0.0 if fem_value is None else w_fem * fem_value
        total = fem_contribution + weights.w_geo[index] * geometric_value
        fem_pressure = None if fem_pressure_by_frequency is None else fem_pressure_by_frequency.get(frequency)
        geometric_pressure = geometric_pressures[geometric_index] if geometric_pressures else None
        points.append(
            ThreeLanePoint(
                frequency_hz=frequency,
                fem_energy=fem_value,
                direct_energy=geometric_lane.direct_energy[geometric_index],
                reflected_energy=geometric_lane.reflected_energy[geometric_index],
                interference_energy=geometric_lane.interference_energy[geometric_index],
                late_energy=geometric_lane.late_energy[geometric_index],
                scattering=geometric_lane.scattering[geometric_index],
                geometric_energy=geometric_value,
                w_fem=w_fem,
                w_geo=weights.w_geo[index],
                total_energy=total,
                fem_pressure_real=None if fem_pressure is None else float(fem_pressure.real),
                fem_pressure_imag=None if fem_pressure is None else float(fem_pressure.imag),
                geometric_pressure_real=None if geometric_pressure is None else float(geometric_pressure.real),
                geometric_pressure_imag=None if geometric_pressure is None else float(geometric_pressure.imag),
            )
        )
    return tuple(points)


def _mean(values: Sequence[float]) -> float:
    """平均接合總量、FEM 子集或權重；幾何分項用幾何路既有聚合入口。"""
    if not values:
        raise ValueError("頻帶內沒有可平均的頻點")
    return sum(values) / len(values)


def _octave_band_mean(
    frequencies_hz: tuple[float, ...], values: tuple[float, ...], center_hz: float
) -> float:
    """#435：細軸加密不能讓帶內低段多拿票，按每點代表的八度寬度平均。"""
    if not values or len(frequencies_hz) != len(values):
        raise ValueError("頻帶逐點頻率與能量數量不符或沒有頻點")
    bounds = (center_hz / math.sqrt(2.0), center_hz * math.sqrt(2.0))
    weights = octave_cells_in_range(frequencies_hz, bounds)
    return sum(weight * value for weight, value in zip(weights, values, strict=True)) / sum(weights)


def _band_contributions(
    points: tuple[ThreeLanePoint, ...],
    *,
    dense_early: GeometricEarlyResult,
    dense_indices: tuple[int, ...],
    dense_weights: CrossoverWeights,
    center_hz: float,
) -> tuple[float, float]:
    """逐點乘權重後平均：FEM 與晚期用細軸，幾何早期用密軸。

    早期三欄與晚期那一欄都已經含散射留存（逐階分工，見
    :mod:`aosr.physics.geometric_lane`），這裡不再乘任何一次 ``1−s`` 或 ``s``。
    #435：細軸加密不能讓帶內低段多拿票；FEM 與細軸晚期按八度寬度平均。
    """
    frequencies = tuple(point.frequency_hz for point in points)
    fem = _octave_band_mean(
        frequencies,
        tuple(
            0.0
            if point.fem_energy is None
            else point.w_fem * point.fem_energy
            for point in points
        ), center_hz,
    )
    dense_geometric = _mean(
        tuple(
            dense_weights.w_geo[index]
            * (
                dense_early.direct_energy[index]
                + dense_early.reflected_energy[index]
                + dense_early.interference_energy[index]
            )
            for index in dense_indices
        )
    )
    fine_late = _octave_band_mean(
        frequencies, tuple(point.w_geo * point.late_energy for point in points), center_hz
    )
    return fem, dense_geometric + fine_late


def _band_decay_values(
    *,
    center_hz: float,
    points: tuple[LateDecayBand, ...],
    unavailable: _BandDecayUnavailable,
) -> tuple[float | None, float | None]:
    """把可用細軸擬合平均成頻帶值；只有已記原因者可為 ``None``。"""
    if not points and unavailable.t20_reason is None:
        raise ValueError(f"{center_hz:g} Hz 頻帶內沒有晚期衰減細軸點")
    t30_values = tuple(point.t30_s for point in points if point.t30_s is not None)
    if unavailable.t30_reason is None and len(t30_values) != len(points):
        raise ValueError(f"{center_hz:g} Hz 頻帶內有晚期衰減沒有 T30")
    t20_s = (
        None
        if unavailable.t20_reason is not None
        else _mean(tuple(point.t20_s for point in points))
    )
    t30_s = (
        None if unavailable.t30_reason is not None else _mean(t30_values)
    )
    return t20_s, t30_s


def _select_band(
    *,
    center_hz: float,
    report_points: tuple[ThreeLanePoint, ...],
    fem_energy_by_frequency: Mapping[float, float],
    geometric_lane: GeometricLaneResult,
    dense_early_lane: GeometricEarlyResult,
    late_decay: LateDecayResult,
) -> _BandSelection:
    root_two = math.sqrt(2.0)
    lower, upper = center_hz / root_two, center_hz * root_two
    return _BandSelection(
        geometric_indices=tuple(
            index
            for index, frequency in enumerate(geometric_lane.frequencies_hz)
            if lower <= frequency < upper
        ),
        dense_indices=tuple(
            index
            for index, frequency in enumerate(dense_early_lane.frequencies_hz)
            if lower <= frequency < upper
        ),
        report_points=tuple(
            point for point in report_points if lower <= point.frequency_hz < upper
        ),
        fem_values=tuple(
            energy
            for frequency, energy in fem_energy_by_frequency.items()
            if lower <= frequency < upper
        ),
        fem_frequencies_hz=tuple(
            frequency for frequency in fem_energy_by_frequency
            if lower <= frequency < upper
        ),
        decay_points=tuple(
            decay
            for decay in late_decay.bands
            if lower <= decay.frequency_hz < upper
        ),
    )


def _selected_weight_means(
    weights: CrossoverWeights,
    indices: tuple[int, ...],
    frequencies_hz: tuple[float, ...],
    center_hz: float,
) -> tuple[float, float]:
    """#435：逐點權重按八度寬度平均，細軸加密不能讓帶內低段多拿票。"""
    selected_frequencies = tuple(frequencies_hz[index] for index in indices)
    return (
        _octave_band_mean(selected_frequencies, tuple(weights.w_fem[index] for index in indices), center_hz),
        _octave_band_mean(selected_frequencies, tuple(weights.w_geo[index] for index in indices), center_hz),
    )


def _band_decay(
    center_hz: float,
    selected: _BandSelection,
    decay_unavailable_by_center_hz: Mapping[float, _BandDecayUnavailable],
) -> tuple[_BandDecayUnavailable, float | None, float | None]:
    """一帶的 T20/T30 與不可算原因；T20/T30 兩種報表都在正式細軸上算（#435）。"""
    unavailable = decay_unavailable_by_center_hz.get(center_hz, _BandDecayUnavailable())
    t20_s, t30_s = _band_decay_values(
        center_hz=center_hz,
        points=selected.decay_points,
        unavailable=unavailable,
    )
    return unavailable, t20_s, t30_s


def _band_fem_energy(selected: _BandSelection, center_hz: float) -> float | None:
    """帶內有限元素能量每八度等權平均（#435）；帶內沒有有限元素點就是 ``None``。"""
    if not selected.fem_values:
        return None
    return _octave_band_mean(selected.fem_frequencies_hz, selected.fem_values, center_hz)


def _band_reports(
    *,
    report_points: tuple[ThreeLanePoint, ...],
    fem_energy_by_frequency: Mapping[float, float],
    geometric_lane: GeometricLaneResult,
    dense_early_lane: GeometricEarlyResult,
    full_axis_weights: CrossoverWeights,
    dense_axis_weights: CrossoverWeights,
    late_decay: LateDecayResult,
    decay_unavailable_by_center_hz: Mapping[float, _BandDecayUnavailable],
    f_s_hz: float,
) -> tuple[ThreeLaneBandReport, ...]:
    """依欄位契約分別從密軸與細軸逐帶組成頻帶報表（帶清單住 config，今天七帶）。

    密軸供直達、反射、干涉、s 與加權後早期貢獻；細軸供晚期、T20/T30、
    閱讀用權重與加權後晚期貢獻。幾何能量與貢獻都跨兩組取樣，不能拿頻帶
    權重平均乘頻帶幾何能量平均代替；總和只由兩個貢獻欄相加。
    #435：報表細軸帶平均改每八度等權，加密不能讓帶內低段多拿票；密軸與 T20/T30 保持原法。
    """
    reports = []
    geometric_bands = average_geometric_lane_to_bands_with_dense_early(
        geometric_lane, dense_early_lane, reflection_order_k=geometric_lane.reflection_order_k
    )
    for band_index, center in enumerate(GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ):
        selected = _select_band(
            center_hz=center,
            report_points=report_points,
            fem_energy_by_frequency=fem_energy_by_frequency,
            geometric_lane=geometric_lane,
            dense_early_lane=dense_early_lane,
            late_decay=late_decay,
        )
        unavailable, t20_s, t30_s = _band_decay(
            center, selected, decay_unavailable_by_center_hz
        )
        fem_contribution, geometric_contribution = _band_contributions(
            selected.report_points,
            dense_early=dense_early_lane,
            dense_indices=selected.dense_indices,
            dense_weights=dense_axis_weights,
            center_hz=center,
        )
        w_fem, w_geo = _selected_weight_means(
            full_axis_weights, selected.geometric_indices,
            geometric_lane.frequencies_hz, center,
        )
        reports.append(
            ThreeLaneBandReport(
                center_frequency_hz=center,
                fem_energy=_band_fem_energy(selected, center),
                fem_point_count=len(selected.fem_values),
                direct_energy=geometric_bands.direct_energy[band_index],
                reflected_energy=geometric_bands.reflected_energy[band_index],
                interference_energy=geometric_bands.interference_energy[band_index],
                late_energy=geometric_bands.late_energy[band_index],
                scattering=geometric_bands.scattering[band_index],
                geometric_energy=geometric_bands.geometric_energy[band_index],
                fem_contribution=fem_contribution,
                geometric_contribution=geometric_contribution,
                total_energy=fem_contribution + geometric_contribution,
                w_fem=w_fem,
                w_geo=w_geo,
                f_s_hz=f_s_hz,
                capped_by_upper_limit=full_axis_weights.capped_by_upper_limit,
                t20_s=t20_s,
                t20_unavailable_reason=unavailable.t20_reason,
                t30_s=t30_s,
                t30_unavailable_reason=unavailable.t30_reason,
            )
        )
    return tuple(reports)


def _solve_fem_energy(
    *,
    room: Room,
    source: Point,
    receiver: Point,
    wall_impedances: FrequencyWallImpedances,
    frequencies_hz: tuple[float, ...],
    density_kg_m3: float,
    sound_speed_m_s: float,
    linings: Mapping[str, PlanLining] | None = None,
) -> FemEnergyValues:
    """一對聲源與收點。``linings`` 是牆上佔體積的貼材（#2168），給了就走批次那一支的貼材路；沒有就照舊、逐位不變。"""
    if linings:
        solved = solve_fem_energies_many(
            room=room, candidates={"candidate": ({"source": source}, {"receiver": receiver})},
            wall_impedances=wall_impedances, frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3,
            sound_speed_m_s=sound_speed_m_s, linings=linings)["candidate"]["source", "receiver"]
        return cast(FemEnergyValues, solved)
    mesh = generate_shoebox_mesh(
        room,
        max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
        sound_speed_m_s=sound_speed_m_s,
        random_seed=FEM_MESH_RANDOM_SEED,
    )
    pressure = solve_fem_helmholtz(
        mesh,
        wall_impedances=wall_impedances,
        source=source,
        receiver=receiver,
        frequencies_hz=frequencies_hz,
        density_kg_m3=density_kg_m3,
        sound_speed_m_s=sound_speed_m_s,
    )
    return FemEnergyValues(
        (float(abs(value) ** 2) for value in pressure),
        pressure,
    )


def _solve_fem_energies(
    *,
    room: Room,
    sources: Mapping[str, Point],
    receivers: Mapping[str, Point],
    wall_impedances: FrequencyWallImpedances,
    frequencies_hz: tuple[float, ...],
    density_kg_m3: float,
    sound_speed_m_s: float,
    linings: Mapping[str, PlanLining] | None = None,
) -> dict[tuple[str, str], tuple[float, ...]]:
    """候選只建一次正式網格、組一次 P2，逐頻分解供所有聲源與收點共用；``linings`` 是牆上佔體積的貼材（#2168）。"""
    return solve_fem_energies_many(
        room=room, candidates={"candidate": (sources, receivers)},
        wall_impedances=wall_impedances, frequencies_hz=frequencies_hz,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, **lining_arguments(linings or {}),
    )["candidate"]


def _fem_pressures_by_frequency(
    fem_energy: Sequence[float], frequencies_hz: tuple[float, ...]
) -> dict[float, complex] | None:
    """從 FEM 能量 tuple 取出同批複數聲壓（#434）；舊替身沒有就回 ``None``。"""
    pressures = getattr(fem_energy, "pressures", None)
    if not pressures:
        return None
    if len(pressures) != len(frequencies_hz):
        raise ValueError("有限元素聲壓數量必須等於當次有限元素頻率軸")
    return {
        frequency: complex(value)
        for frequency, value in zip(frequencies_hz, pressures, strict=True)
    }


def _solve_report_late_decay(
    *,
    room: Room,
    absorption_by_wall: Mapping[str, tuple[float, ...]],
    absorption_by_zone: ZoneAbsorption | None = None,
    rho_c_pa_s_per_m: float,
    sound_speed_m_s: float,
) -> _ReportLateDecay:
    """長方體：逐報表帶求解，只捕捉 ``DecayRangeError`` 轉成不可算欄位。"""
    indices = {f: i for i, f in enumerate(LATE_DECAY_FREQUENCIES_HZ)}

    def solve(frequencies_hz: tuple[float, ...], include_t30: bool) -> LateDecayResult:
        inputs = LateEnergyInputs(
            room=room,
            rho_c_pa_s_per_m=rho_c_pa_s_per_m,
            frequencies_hz=frequencies_hz,
            absorption_by_wall={wall: tuple(row[indices[f]] for f in frequencies_hz)
                                for wall, row in absorption_by_wall.items()},
            n_per_wall=ART_N_PER_WALL_DEFAULT,
            domain_alpha_bar_max=math.inf,
            absorption_by_zone=({wall: tuple(replace(cell, absorption=tuple(cell.absorption[indices[f]]
                for f in frequencies_hz)) for cell in cells) for wall, cells in absorption_by_zone.items()}
                if absorption_by_zone else None),
        )
        if include_t30:
            return solve_late_decay(inputs, sound_speed_m_s=sound_speed_m_s)
        return solve_late_decay_t20(inputs, sound_speed_m_s=sound_speed_m_s)

    return report_late_decay_by_band(solve)


def report_late_decay_by_band(solve: Callable[[tuple[float, ...], bool], LateDecayResult]) -> _ReportLateDecay:
    """逐報表帶呼叫 ``solve(該帶的衰減頻點, 要不要 T30)``，只捕捉 ``DecayRangeError`` 轉成不可算欄位。

    長方體與房間殼（非長方形房間，票 #1403）共用這一段的帶切法與 T30 不可算時退回只算 T20 的規則。
    """
    root_two = math.sqrt(2.0)
    solved_bands: list[LateDecayBand] = []
    unavailable_by_center_hz: dict[float, _BandDecayUnavailable] = {}
    for center in GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ:
        frequencies_hz = tuple(
            frequency
            for frequency in LATE_DECAY_FREQUENCIES_HZ
            if center / root_two <= frequency < center * root_two
        )
        try:
            result = solve(frequencies_hz, True)
        except DecayRangeError as exc:
            if exc.lower_db == ART_WLS_T20_LO_DB:
                unavailable_by_center_hz[center] = _BandDecayUnavailable(
                    t20_reason=str(exc),
                    t30_reason=exc.reason_for(ART_WLS_T30_LO_DB),
                )
                continue
            if exc.lower_db != ART_WLS_T30_LO_DB:
                raise
            try:
                result = solve(frequencies_hz, False)
            except DecayRangeError as t20_exc:
                if t20_exc.lower_db != ART_WLS_T20_LO_DB:
                    raise
                unavailable_by_center_hz[center] = _BandDecayUnavailable(
                    t20_reason=str(t20_exc),
                    t30_reason=exc.reason_for(ART_WLS_T30_LO_DB),
                )
                continue
            unavailable_by_center_hz[center] = _BandDecayUnavailable(
                t30_reason=str(exc)
            )
        solved_bands.extend(result.bands)
    return _ReportLateDecay(
        result=LateDecayResult(
            orders_used=LATE_DECAY_ORDERS,
            bands=tuple(solved_bands),
        ),
        unavailable_by_center_hz=unavailable_by_center_hz,
    )


def _report_result(
    *,
    capability: ReportCapability,
    low_frequency_axis: LowFrequencyAxis,
    f_s_hz: float,
    t60: dict[float, float],
    fem_frequencies: tuple[float, ...],
    fem_energy: tuple[float, ...],
    full_weights: CrossoverWeights,
    geometric: GeometricLaneResult,
    dense_early: GeometricEarlyResult,
    dense_weights: CrossoverWeights,
    late_decay: LateDecayResult,
    decay_unavailable_by_center_hz: Mapping[float, _BandDecayUnavailable],
    points: tuple[ThreeLanePoint, ...],
    fem_by_frequency: Mapping[float, float],
) -> ThreeLaneReport:
    lower_hz = (
        FEM_GEOMETRIC_CROSSOVER_CAP_HZ
        if full_weights.capped_by_upper_limit
        else max(f_s_hz, CROSSOVER_LOWER_FLOOR_HZ)
    )
    bands = _band_reports(
        report_points=points,
        fem_energy_by_frequency=fem_by_frequency,
        geometric_lane=geometric,
        dense_early_lane=dense_early,
        full_axis_weights=full_weights,
        dense_axis_weights=dense_weights,
        late_decay=late_decay,
        decay_unavailable_by_center_hz=decay_unavailable_by_center_hz,
        f_s_hz=f_s_hz,
    )
    return ThreeLaneReport(
        capability=capability,
        source_model=geometric.source_model,
        furniture=geometric.furniture,
        low_frequency_axis=low_frequency_axis,
        f_s_hz=f_s_hz,
        reflection_order_k=geometric.reflection_order_k,
        crossover_lower_hz=lower_hz,
        crossover_upper_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        capped_by_upper_limit=full_weights.capped_by_upper_limit,
        eyring_t60_by_band_s=t60,
        fem_frequencies_hz=fem_frequencies,
        fem_energy=fem_energy,
        full_axis_weights=full_weights,
        geometric_lane=geometric,
        late_decay=late_decay,
        points=points,
        bands=bands,
        late_decay_frequency_policy=(
            "T20/T30 在每個頻帶的每個細軸頻點計算，再取帶內算術平均。"
        ),
    )


def _unchecked_capability(materials_by_wall: Mapping[Wall, SurfaceMaterial] | None = None,
                          surface_zones_by_wall: ZonesByWall | None = None) -> ReportCapability:
    """沒有能力表可查時的回報：record 留 None，不假裝 validated、也不自創第四個狀態。"""
    return ReportCapability(
        entry="three_lane_report",
        room="shoebox",
        materials=report_materials_code(materials_by_wall or {}, surface_zones_by_wall),
        record=None,
    )


def _eyring_t60_and_schroeder(
    room: Room, absorption_by_wall: Mapping[Wall, Mapping[float, float]]
) -> tuple[dict[float, float], float]:
    """逐帶艾林 T60 與由它算的 Schroeder 頻率（交接權重的下緣從這裡來）。"""
    t60 = eyring_t60_by_band(room, absorption_by_wall)
    return t60, schroeder_frequency_hz(room, t60)


def solve_three_lane_report(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    sound_speed_m_s: float,
    density_kg_m3: float,
    impedance_by_wall: Mapping[Wall, object] | None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None = None,
    capability: ReportCapability | None = None,
    reflection_order_k: int = REFLECTION_ORDER_K,
    low_frequency_axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    contact_rel: float | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
) -> ThreeLaneReport:
    """計算一個接收點的三路細軸結果與七個八度帶報表。

    ``capability`` 由命令列層從能力表查好傳進來；不給時代表呼叫端直接把這一支
    當純計算入口用（例如考卷），回報一筆沒有查證的紀錄——``record`` 是 ``None``，
    不假裝它 validated，也不自創第四個狀態。

    ``reflection_order_k`` 是幾何路與晚期混響的交接階數 K（票 #341）：命令列層從輸入檔
    那一格讀進來，不給就是產品設定 ``REFLECTION_ORDER_K``（跟先前逐位相同）。合法範圍由
    :func:`~aosr.physics.room_paths.image_source_paths` 守，這一層不抄第二份界線；報表把
    當次用的那個 K 印在 ``reflection_order_k`` 那一格。
    驗證軸只換有限元素與報表逐點路；T20/T30 仍走正式細軸，0.5 Hz 早期路不變。
    """
    from aosr.physics.three_lane_report_batch import solve_reports

    return solve_reports(
        source_model=source_model,
        room=room,
        sources={"source": source},
        receivers={"receiver": receiver},
        sound_speed_m_s=sound_speed_m_s,
        density_kg_m3=density_kg_m3,
        impedance_by_wall=impedance_by_wall, materials_by_wall=materials_by_wall,
        scattering_by_wall=scattering_by_wall,
        capability=capability,
        reflection_order_k=reflection_order_k,
        low_frequency_axis=low_frequency_axis,
        batch_fem=False,
        furniture=furniture, contact_rel=contact_rel, surface_zones_by_wall=surface_zones_by_wall,
    )[("source", "receiver")]


def solve_three_lane_reports(
    *,
    source_model: SourceModelSpec,
    room: Room,
    sources: Mapping[str, Point],
    receivers: Mapping[str, Point],
    sound_speed_m_s: float,
    density_kg_m3: float,
    impedance_by_wall: Mapping[Wall, object] | None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None = None,
    capability: ReportCapability | None = None,
    reflection_order_k: int = REFLECTION_ORDER_K,
    low_frequency_axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH,
    fem_energies: Mapping[tuple[str, str], Sequence[float]] | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    contact_rel: float | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
    preparation: RoomPreparation | None = None,
) -> dict[tuple[str, str], ThreeLaneReport]:
    """同一候選共用房間、有限元素分解與晚期混響，回傳每組位置的完整報表。
    ``preparation`` 是同一間房已經算好的材料與晚期那一段（#1974），鑰匙不符就拒收。"""
    from aosr.physics.three_lane_report_batch import solve_reports

    return solve_reports(
        source_model=source_model,
        room=room,
        sources=sources,
        receivers=receivers,
        sound_speed_m_s=sound_speed_m_s,
        density_kg_m3=density_kg_m3,
        impedance_by_wall=impedance_by_wall, materials_by_wall=materials_by_wall,
        scattering_by_wall=scattering_by_wall,
        capability=capability,
        reflection_order_k=reflection_order_k,
        low_frequency_axis=low_frequency_axis,
        batch_fem=True,
        fem_energies=fem_energies,
        furniture=furniture, contact_rel=contact_rel, surface_zones_by_wall=surface_zones_by_wall, preparation=preparation,
    )
