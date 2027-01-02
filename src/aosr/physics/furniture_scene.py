"""家具接入物理時共用的場景、逐頻材質與含指向性的路徑聲壓零件。

供幾何能量與三路報表共用，不供模態閉包匯入。介質、聲速與接觸契約由
呼叫端明給。材質是估計值，未知頻帶保留逐點旗標；指向性向下方向尚未
獨立驗證（家具決策紙第 27 條），桌面反射強度依賴此假設。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from aosr.config.directivity_defaults import DirectivityDefaults, TwoParameterCurve
from aosr.config.furniture_materials import FurnitureMaterialName, load_furniture_materials
from aosr.config.paths import config_path
from aosr.geometry.furniture import FurnitureBox, FurnitureKind, Vec3, contact_margin_m
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics.crossover import _room_measures
from aosr.physics.wall_surfaces import ZoneAbsorption, equivalent_absorption_rows
from aosr.materials.furniture_materials import FurnitureImpedanceOnAxis, furniture_impedance_on_axis
from aosr.physics.furniture_paths import Furniture, FurniturePath, furniture_path_amplitude
from aosr.geometry.report_furniture import AbsoluteFurniture, FurnitureRecord, calculation_furniture, normalized_furniture
from aosr.geometry.source_axis import SourceModel, unit_vector
from aosr.physics.source_directivity import TwoParameterValues, pressure_factor_for_direction

FurnitureCurve: TypeAlias = Literal["default", "lower", "upper"]


@dataclass(frozen=True)
class FurnitureLaneInputs:
    """一軸家具資料的三格：盒子清單、公尺界線、絕對家具綁逐頻實數阻抗。

    阻抗以原始絕對紀錄為鍵，讓結果可保存原樣的家具 tuple；全用凍結值，
    不藏可變 dict。路徑的加法順序由家具列舉零件依代號與面序固定。
    """

    furniture: tuple[Furniture, ...]
    margin_m: float
    impedance_by_item: tuple[tuple[AbsoluteFurniture, tuple[float, ...]], ...]

    @property
    def absolute_furniture(self) -> tuple[AbsoluteFurniture, ...] | None:
        return tuple(item for item, _impedance in self.impedance_by_item) or None


@dataclass(frozen=True)
class FurnitureReportInputs:
    """每份方案共用兩軸阻抗與同一個接觸尺；不共用逐對路徑列舉。"""

    fine: FurnitureLaneInputs
    dense: FurnitureLaneInputs
    contact_rel: float


@dataclass(frozen=True)
class FurnitureRows:
    """細軸與密軸上每件家具（代號）的逐頻實數阻抗；只看種類、材質、軸與介質，不看位置（#1974）。"""

    fine: dict[str, tuple[float, ...]]
    dense: dict[str, tuple[float, ...]]


def furniture_rows(items: Sequence[FurnitureRecord] | None, fine_frequencies_hz: tuple[float, ...],
                   dense_frequencies_hz: tuple[float, ...], rho_c: float, *,
                   curve: FurnitureCurve = "default") -> FurnitureRows | None:
    """兩軸各求一次；沒有要計算的家具回 None、不讀材質。"""
    kept = calculation_furniture(items)
    if not kept:
        return None
    return FurnitureRows(*({name: row.impedance_pa_s_per_m for name, row in furniture_impedances(
        kept, frequencies_hz, rho_c, curve=curve).items()} for frequencies_hz in (fine_frequencies_hz, dense_frequencies_hz)))


def furniture_lane_inputs(items: tuple[AbsoluteFurniture, ...] | None, room_size_m: Vec3,
                          frequencies_hz: tuple[float, ...], rho_c: float, *,
                          contact_rel: float | None, curve: FurnitureCurve = "default") -> FurnitureLaneInputs | None:
    """直接幾何報表入口的一軸準備；沒家具不讀材質，有家具必須明給接觸尺。"""
    items = calculation_furniture(items)
    if not items:
        return None
    if contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    furniture, margin = furniture_scene(items, room_size_m, contact_rel=contact_rel)
    impedances = furniture_impedances(items, frequencies_hz, rho_c, curve=curve)
    return _lane_inputs(items, furniture, margin, {name: row.impedance_pa_s_per_m for name, row in impedances.items()})


def _lane_inputs(items: tuple[AbsoluteFurniture, ...], furniture: tuple[Furniture, ...],
                 margin_m: float, rows: Mapping[str, tuple[float, ...]]) -> FurnitureLaneInputs:
    return FurnitureLaneInputs(furniture, margin_m, tuple((item, rows[item.furniture_id]) for item in items))


def furniture_report_inputs(items: tuple[AbsoluteFurniture, ...] | None, room_size_m: Vec3,
                            fine_frequencies_hz: tuple[float, ...], dense_frequencies_hz: tuple[float, ...],
                            rho_c: float, *, contact_rel: float | None,
                            curve: FurnitureCurve = "default",
                            rows: FurnitureRows | None = None) -> FurnitureReportInputs | None:
    """場景只換一次，兩軸各算一次阻抗，所有喇叭與座位對共用；``rows`` 是已經求好的兩軸阻抗，沒給就在這裡求。"""
    items = calculation_furniture(items)
    if not items:
        return None
    if contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    furniture, margin = furniture_scene(items, room_size_m, contact_rel=contact_rel)
    if rows is None:
        rows = furniture_rows(items, fine_frequencies_hz, dense_frequencies_hz, rho_c, curve=curve)
        assert rows is not None
    return FurnitureReportInputs(_lane_inputs(items, furniture, margin, rows.fine),
                                 _lane_inputs(items, furniture, margin, rows.dense), contact_rel)


def furniture_scene(items: Sequence[AbsoluteFurniture], room_size_m: Vec3, *,
                    contact_rel: float) -> tuple[tuple[Furniture, ...], float]:
    """絕對家具按代號換成盒子，回 (家具清單, 公尺接觸界線)；盒子錯句原樣往上丟。"""
    margin_m = contact_margin_m(room_size_m, contact_rel=contact_rel)
    ordered = calculation_furniture(normalized_furniture(tuple(items))) or ()
    furniture = tuple(Furniture(item.furniture_id, FurnitureBox(
        kind=item.kind, width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
        bottom_center_m=item.bottom_center_m, yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg, margin_m=margin_m,
    )) for item in ordered)
    return furniture, margin_m


def furniture_impedances(items: Sequence[FurnitureRecord], frequencies_hz: Sequence[float],
                         rho_c: float, *, curve: FurnitureCurve = "default") -> dict[str, FurnitureImpedanceOnAxis]:
    """按家具代號回所選曲線的逐頻實數阻抗與未知旗標。

    快取只住在這次呼叫內，預設曲線按材質共用，上下界還須分家具種類；軸與 ρc 在一次
    呼叫裡固定。另一條軸或另一個介質的呼叫重新計算，不跨候選藏狀態。
    每件仍先核適用種類，不能因為材質已快取而借用別種家具的曲線。
    config_path 的字面值讓本模組接進物理閉包後，資料檔自動納入物理身分。
    """
    ordered = normalized_furniture(tuple(items)) or ()
    materials = dict(load_furniture_materials(config_path("furniture_materials.toml")).materials())
    by_curve: dict[tuple[FurnitureMaterialName, FurnitureKind | None], FurnitureImpedanceOnAxis] = {}
    by_id: dict[str, FurnitureImpedanceOnAxis] = {}
    for item in ordered:
        material = materials[item.material]
        material.for_kind(item.kind.value)
        key = (item.material, None if curve == "default" else item.kind)
        if key not in by_curve:
            by_curve[key] = furniture_impedance_on_axis(
                material, frequencies_hz, rho_c, curve=curve, kind=item.kind.value)
        by_id[item.furniture_id] = by_curve[key]
    return by_id


def furniture_absorption_area_m2(items: Sequence[FurnitureRecord], frequencies_hz: Sequence[float],
                                 rho_c: float, *, curve: FurnitureCurve = "default") -> tuple[float, ...]:
    """家具紙第 23 條：整件原始 αObj 乘外露面積，不分位置與轉向。

    固定側反射板（#2013）只計朝房內的正面（寬 × 高），背面與四條薄邊不計，免得貼牆吸音板高估吸音；其他種類照舊。

    加總依代號從左到右；封閉式的運算順序固定，避免搜尋轉向改變 f_s 末位。
    不用阻抗反推所夾過的 absorption，讓未來上下界與早期反射共用曲線來源。
    """
    ordered = calculation_furniture(normalized_furniture(tuple(items))) or ()
    impedances = furniture_impedances(ordered, frequencies_hz, rho_c, curve=curve) if ordered else {}
    total = [0.0 for _ in frequencies_hz]
    for item in ordered:
        w, d, h = item.width_m, item.depth_m, item.height_m
        if item.kind == FurnitureKind.SIDE_PANEL:
            area = w * h
        else:
            area = w*d + 2.0*h*(w+d) if FurnitureKind(item.kind).grounded else 2.0*w*d + 2.0*h*(w+d)
        for i, alpha in enumerate(impedances[item.furniture_id].catalog_absorption):
            total[i] += area * alpha
    return tuple(total)


def furniture_adjusted_absorption(
    room: Room, frequencies_hz: tuple[float, ...],
    absorption_by_wall: Mapping[Wall, tuple[float, ...]], absorption_area_m2: tuple[float, ...],
    *, absorption_by_zone: ZoneAbsorption | None = None,
) -> dict[Wall, tuple[float, ...]]:
    """同一 ε 乘六面剩餘反射率；總吸音多 A_f，牆面積與體積都不改。

    有逐區列時回面積等效的整房吸音列；不回逐區修正，不可拿這份列取代輻射度的逐區資料。
    供方案晚期一族與物理性質考卷共用。無家具時呼叫端直接跳過，不走 ε=0。
    全吸牆 ART 原可接受，但有家具的總量分配無剩餘反射率，必須拒收。
    """
    if absorption_by_zone:
        effective = equivalent_absorption_rows(room, {wall.wall_name(): row for wall, row in absorption_by_wall.items()},
                                              absorption_by_zone)
        absorption_by_wall = {Wall.from_name(name): row for name, row in effective.items()}
    epsilon = furniture_absorption_fraction(room, frequencies_hz, absorption_by_wall, absorption_area_m2)
    return {wall: apply_furniture_absorption(absorption_by_wall[wall], epsilon) for wall in Wall.all()}


def apply_furniture_absorption(row: tuple[float, ...], epsilon: tuple[float, ...]) -> tuple[float, ...]:
    """把整房共用的家具 ε 套到一面牆或一格分區。"""
    return tuple(alpha + (1.0 - alpha) * extra for alpha, extra in zip(row, epsilon, strict=True))


def furniture_absorption_fraction(
    room: Room, frequencies_hz: tuple[float, ...], absorption_by_wall: Mapping[Wall, tuple[float, ...]],
    absorption_area_m2: tuple[float, ...],
) -> tuple[float, ...]:
    """原整面公式的 ε；逐區報表共用同一整房剩餘反射率分母。"""
    _, areas = _room_measures(room)
    epsilon = []
    for i, (frequency, af) in enumerate(zip(frequencies_hz, absorption_area_m2, strict=True)):
        denom = sum(areas[wall] * (1.0 - absorption_by_wall[wall][i]) for wall in Wall.all())
        extra = af / denom if denom > 0.0 else math.nan
        if not math.isfinite(extra) or not 0.0 <= extra < 1.0:
            raise ValueError(f"{frequency:g} Hz 家具吸音量無法分配：A_f={af!r}, denom={denom!r}")
        epsilon.append(extra)
    return tuple(epsilon)


def furniture_pressure_with_directivity(
    path: FurniturePath, frequencies_hz: tuple[float, ...], impedance_per_freq: tuple[float, ...],
    *, rho_c: float, c: float, model: SourceModel,
    source: Point | None = None, aim: Point | None = None,
    params: DirectivityDefaults | TwoParameterValues | TwoParameterCurve | None = None,
    baffle_width_m: float | None = None, piston_radius_m: float | None = None,
) -> tuple[complex, ...]:
    """家具路徑聲壓乘 D；反射角、板邊係數與兩段距離相位沿用家具振幅零件。

    不乘整房散射。全向直接回原聲壓，不做乘一；非全向沿聲源→反射點的
    departure_direction 算 D。上一代相容模型使用同一個呼叫端聲速 c。
    """
    _, pressure = furniture_path_amplitude(path, frequencies_hz, impedance_per_freq, rho_c=rho_c, c=c)
    if model == SourceModel.OMNIDIRECTIONAL:
        return pressure
    factors = pressure_factor_for_direction(
        unit_vector(path.departure_direction), frequencies_hz, model, source=source, aim=aim,
        params=params, baffle_width_m=baffle_width_m, piston_radius_m=piston_radius_m, sound_speed_m_s=c)
    return tuple(p * float(d) for p, d in zip(pressure, factors, strict=True))
