"""自訂房間（房間殼）的高音那一路：鏡像法早期反射＋晚期能量交換，接成跟長方體同樣的報表四欄。

**兩步。** :func:`prepare_shell_acoustics` 每間房（每組喇叭、聽位）算一次，只看幾何：面、
路徑表（含遮擋）、晚期分格與形狀因子。:func:`solve_shell_geometric_lane` 每個候選算一次，
只吃各材料圖層的阻抗與散射係數，所以最佳化時不會重算幾何。

鏡像法每一次反彈的阻抗照那一次的入射角取（#2077）：呼叫端把每個圖層的材料交進來（``bounces``，
:class:`~aosr.physics.shell_bounce_impedance.BounceSurfaces`）。``impedance_by_layer`` 是垂直入射那一列，
只給合成散射的權重與晚期吸音用；沒給 ``bounces`` 就只收每個圖層一個固定數，逐頻的阻抗會被擋下，
不會悄悄把垂直入射的值拿去算斜著打的反射。

**四欄的定義跟長方體那一路相同**（:mod:`aosr.physics.geometric_lane` 模組說明的那一條式子）：
直達 ``|p_d|²``、反射 ``|Σ_k p̃_k|²``、干涉 ``2·Re(p_d·conj(Σ_k p̃_k))``、晚期
``Σ_{k≤K}[1−(1−s̄)^k]·A_k + 尾巴``。差別只在散射跟著材料走：

- 鏡像法那一邊每條路徑乘 ``Π_b √(1−s_b)``——每一次反彈用打到那一面材料自己的散射係數；
  全部材料同一個 s 時就是長方體那一路的 ``(1−s)^{k/2}``。
- 晚期那一邊的 ``s̄`` 把各材料的 s 合成一個：``A_k`` 是整間房平均的逐階能量，分不出是哪幾面，所以只能用合成的
  那一個（已知近似）。加權是「面積 × 無規入射反射能量 ``1−α``」——``α`` 就是晚期那一欄自己用的那個吸音率
  （晚期是漫射場模型，決策紙 ``late-energy-random-incidence-reciprocal-air-absorption.md``），每一面在漫射場裡
  反射出去多少能量就佔多少份量。早期這邊每一次反彈照那一面自己的 s 扣，跟晚期看不看得到那一面、圖層叫什麼都無關。

  以前這一格照長方體那一路用「面積 × 垂直入射反射能量 ``|R(0°)|²``」，早期再把權重是 0 的面當成不散射
  （#1319-2 的修法）。阻抗剛好等於 ρc 的面垂直入射不反射、斜入射照樣反射，權重卻是 0：阻抗差 1e-6 反射就整條
  出現或消失；晚期取樣漏掉的裸牆（例如 5 mm 夾縫裡那一塊）散射係數 0→1 早期也不變，改個圖層名又變（Astra 補審
  #1480 第一輪第 3、4 條）。無規入射吸音率對有限阻抗一定小於 1，權重不會是 0，逐面扣散射的這一種對阻抗連續。

  三路報表的非長方形房間（``retention="room"``）早期、晚期共用同一個 ``s̄``，照舊跟長方體那一路同一條加權，
  兩路逐位對得上；所以那一種（跟長方體那一路一樣）在「每一面阻抗都剛好等於 ρc」時 ``s̄`` 仍從 0 跳到面積平均，
  早期、晚期一起跳、能量帳對得上，要改得連長方體那一路的決策紙一起改，不在這裡改。

材料沒填散射係數就用 0.1（:data:`aosr.materials.scattering_defaults.MATERIAL_SCATTERING_DEFAULT_S`）。
"""
from __future__ import annotations

from typing import Literal

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from aosr.config.room_shell_import import RoomShellImportSettings
from aosr.config.shell_lane import SHELL_FORM_FACTOR_SPLITS, SHELL_GEOMETRY_TOL_M, SHELL_PATCH_EDGE_M
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.room_shell import RoomShell, Vec3
from aosr.geometry.shell_faces import FloatArray, ShellFaces, shell_faces
from aosr.geometry.shoebox import Point
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.geometric_lane import (
    GeometricEarlyResult,
    GeometricLaneResult,
    _geometric_energy,
    _interference_energy,
    _late_share_energy,
    _reflected_energy,
)
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_late_energy import ShellLateGeometry, shell_late_geometry, solve_shell_late_energy_by_order
from aosr.physics.shell_paths import BounceImpedance, ComplexArray, ShellPathTable, path_pressures, shell_path_table
from aosr.geometry.source_axis import SourceModel
from aosr.physics.source_directivity import pressure_factor_for_direction, two_parameter_power_ratio
from aosr.physics.wall_surfaces import impedance_absorption_rows

LayerImpedance = complex | float | Sequence[complex]
LayerScattering = float | Sequence[float]


Retention = Literal["per_face", "room"]
# 反射和（已乘散射留存）→ 再加上別的鏡面之後的反射和（家具一次反射）。
ReflectedHook = Callable[[tuple[complex, ...]], tuple[complex, ...]]


@dataclass(frozen=True)
class ShellAcoustics:
    """一間房、一組喇叭與聽位只看幾何的準備：面、路徑表、晚期分格。跟材料無關，可以重複用。"""

    faces: ShellFaces
    paths: ShellPathTable
    late: ShellLateGeometry

    @property
    def reflection_order_k(self) -> int:
        """路徑表算到第幾階。"""
        return self.paths.max_order


def prepare_shell_acoustics(
    room: RoomShell,
    source: Vec3,
    receiver: Vec3,
    settings: RoomShellImportSettings,
    *,
    reflection_order_k: int = REFLECTION_ORDER_K,
    patch_edge_m: float = SHELL_PATCH_EDGE_M,
    splits: int = SHELL_FORM_FACTOR_SPLITS,
    tol_m: float = SHELL_GEOMETRY_TOL_M,
) -> ShellAcoustics:
    """每間房一次：同平面合面（用匯入檢查同一組共平面界線）、路徑表、晚期分格與形狀因子。"""
    faces = shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, tol_m)
    paths = shell_path_table(faces, source, receiver, max_order=reflection_order_k, tol_m=tol_m)
    late = shell_late_geometry(faces, patch_edge_m=patch_edge_m, splits=splits, tol_m=tol_m, listener=receiver)
    return ShellAcoustics(faces, paths, late)


def _rows(values: Mapping[str, LayerImpedance] | Mapping[str, LayerScattering], layers: tuple[str, ...],
          count: int, what: str, default: float | None) -> list[list[complex]]:
    """每個圖層一列、每個頻點一格；單一值照頻點數排開。沒填的圖層用預設，沒有預設就報出缺哪些。"""
    missing = [layer for layer in layers if layer not in values]
    if missing and default is None:
        raise ValueError(f"這些材料圖層還沒有{what}：{'、'.join(missing)}")
    rows: list[list[complex]] = []
    for layer in layers:
        value = values.get(layer, default)
        if value is None:
            raise ValueError(f"圖層「{layer}」的{what}是空的")
        cells = np.ravel(np.asarray(value))
        row = [complex(cells[0])] * count if np.ndim(value) == 0 else [complex(v) for v in cells]
        if len(row) != count:
            raise ValueError(f"圖層「{layer}」的{what}有 {len(row)} 格，頻點有 {count} 個")
        rows.append(row)
    return rows


def _impedance_table(layers: tuple[str, ...], impedance_by_layer: Mapping[str, LayerImpedance],
                     count: int) -> ComplexArray:
    table = np.asarray(_rows(impedance_by_layer, layers, count, "阻抗", None), dtype=np.complex128)
    if not np.isfinite(table).all():
        raise ValueError("阻抗必須是有限數")
    return table


def _scattering_table(layers: tuple[str, ...], scattering_by_layer: Mapping[str, LayerScattering] | None,
                      count: int) -> FloatArray:
    rows = _rows(scattering_by_layer or {}, layers, count, "散射係數", MATERIAL_SCATTERING_DEFAULT_S)
    table = np.asarray([[value.real for value in row] for row in rows], dtype=np.float64)
    if (any(value.imag != 0.0 for row in rows for value in row) or not np.isfinite(table).all()
            or bool(((table < 0) | (table > 1)).any())):
        raise ValueError("散射係數必須是 0 到 1 的實數")
    return table


@dataclass(frozen=True)
class ShellLaneTables:
    """一條頻率軸的阻抗表與散射表（圖層數 × 頻點數）：只看房間與材料，同一個候選的每一對喇叭與座位共用，不准改。"""

    layers: tuple[str, ...]
    frequencies_hz: tuple[float, ...]
    impedance: ComplexArray
    scattering: FloatArray


def shell_lane_tables(
    faces: ShellFaces, *, frequencies_hz: tuple[float, ...], impedance_by_layer: Mapping[str, LayerImpedance],
    scattering_by_layer: Mapping[str, LayerScattering] | None = None,
) -> ShellLaneTables:
    """把各圖層的阻抗與散射轉成陣列；逐對求解不給 ``tables`` 時也走這一支，所以算一次共用與逐對重算逐位相同。"""
    if not frequencies_hz:
        raise ValueError("frequencies_hz 不可為空")
    count = len(frequencies_hz)
    return ShellLaneTables(faces.layers, frequencies_hz, _impedance_table(faces.layers, impedance_by_layer, count),
                           _scattering_table(faces.layers, scattering_by_layer, count))


def _tables_for(prepared: ShellAcoustics, frequencies_hz: tuple[float, ...],
                impedance_by_layer: Mapping[str, LayerImpedance],
                scattering_by_layer: Mapping[str, LayerScattering] | None,
                tables: ShellLaneTables | None) -> ShellLaneTables:
    """呼叫端已經轉好就核對圖層與頻率軸後直接用，沒給就在這裡轉。"""
    if tables is None:
        return shell_lane_tables(prepared.faces, frequencies_hz=frequencies_hz, impedance_by_layer=impedance_by_layer,
                                 scattering_by_layer=scattering_by_layer)
    if tables.layers != prepared.faces.layers or tables.frequencies_hz != frequencies_hz:
        raise ValueError("共用的阻抗表與散射表跟這一次的圖層或頻率軸不同")
    return tables


def _bounce_impedance(prepared: ShellAcoustics, impedance_by_layer: Mapping[str, LayerImpedance],
                      table: ComplexArray, frequencies_hz: tuple[float, ...],
                      bounces: BounceSurfaces | None) -> BounceImpedance:
    """每一次反彈的阻抗：給了材料就照入射角求；沒給只收每個圖層一個固定數（固定阻抗，哪個角度都一樣）。"""
    if bounces is not None:
        return bounces.along(prepared.paths, table, frequencies_hz)
    varying = [layer for layer in prepared.faces.layers if np.ndim(impedance_by_layer[layer]) != 0]
    if varying:
        raise ValueError("這些圖層的阻抗逐頻不同，要連材料一起交，才能照每次反彈的入射角求："
                         + "、".join(varying))
    return BounceImpedance.by_layer(prepared.paths, table)


def _scattering_weights(areas: FloatArray, impedance: ComplexArray, rho_c: float) -> FloatArray:
    """房間合成散射的權重：每個圖層的面積 × 垂直入射反射能量（圖層數 × 頻點數）。"""
    return np.asarray(areas[:, None] * np.abs((impedance - rho_c) / (impedance + rho_c)) ** 2, dtype=np.float64)


def _room_scattering(areas: FloatArray, impedance: ComplexArray, scattering: FloatArray, rho_c: float) -> FloatArray:
    """``retention="room"`` 那一種（早期、晚期共用）：同長方體那一路 ``_scattering_at`` 的加權與判斷順序——權重和
    為 0 回 0、全部一樣回那一個值、其餘照面積 × 垂直入射反射能量加權。面積用晚期那邊留下來的（被板子蓋住、
    看不到的不算）；「全部一樣」只比權重大於 0 的圖層（見 :func:`_uniform_or_blended`），長方體六面面積都大於 0，
    只有某一面阻抗剛好等於 ρc 而散射又跟別面不同時，兩路差在末位。逐面扣散射的那一種晚期改用 :func:`_late_scattering`。"""
    weights = _scattering_weights(areas, impedance, rho_c)
    chosen = _uniform_or_blended(weights, scattering)
    return np.asarray(np.where(weights.sum(axis=0) == 0.0, 0.0, chosen), dtype=np.float64)


def _uniform_or_blended(weights: FloatArray, scattering: FloatArray) -> FloatArray:
    """逐頻照權重加權平均散射；權重大於 0 的圖層散射全部相同時直接回那一個值（逐位），權重全是 0 的那一頻回 0。

    權重是 0 的圖層（晚期看不到、面積 0，或垂直入射不反射）本來就不進平均，也不參加「全部相同」的判斷：
    算進去會讓判斷落空、改走加權除法，末位跟著變（#1319-6）。"""
    denominator = weights.sum(axis=0)
    blended = np.divide((weights * scattering).sum(axis=0), denominator,
                        out=np.zeros_like(denominator), where=denominator != 0.0)
    positive = weights > 0.0
    reference = scattering[np.argmax(positive, axis=0), np.arange(scattering.shape[1])]
    same = positive.any(axis=0) & ((scattering == reference) | ~positive).all(axis=0)
    return np.asarray(np.where(same, reference, blended), dtype=np.float64)


def _absorption_table(prepared: ShellAcoustics, impedance: ComplexArray, rho_c: float) -> FloatArray:
    """各圖層的無規入射吸音率（圖層數 × 頻點數）：晚期那一欄用的同一個換算。"""
    rows = impedance_absorption_rows(
        {layer: tuple(complex(z) for z in row) for layer, row in zip(prepared.faces.layers, impedance, strict=True)},
        rho_c)
    return np.asarray([rows[layer] for layer in prepared.faces.layers], dtype=np.float64)


def _late_scattering(areas: FloatArray, absorption: FloatArray, scattering: FloatArray) -> FloatArray:
    """逐面扣散射（``per_face``）時晚期那一欄的合成散射：每個圖層的面積 × 無規入射反射能量 ``1−α`` 加權。

    面積用晚期那邊留下來的（被板子蓋住、看不到的不算）；全部一樣回那一個值（逐位）。有限阻抗的 ``α`` 一定小於 1，
    房間又一定有看得到的面，權重和不會是 0；真的是 0 就回 0（同 :func:`_room_scattering`）。看得到的面散射全部相同時
    比的只有權重大於 0 的圖層，見 :func:`_uniform_or_blended`。

    晚期看不到的面（面積 0）在漫射場裡不反射能量，它的散射不進 ``s̄``；早期剛好有路徑打到它時，那幾條路徑扣掉的
    那一份晚期不另外補——跟「某一面的 s 比平均高或低」同一類，是 ``A_k`` 分不出哪幾面的已知近似。
    """
    return _uniform_or_blended(areas[:, None] * (1.0 - absorption), scattering)


def _retained_by_path(prepared: ShellAcoustics, scattering: FloatArray) -> FloatArray:
    """每條路徑每個頻點留在鏡面的壓力比例 ``Π_b √(1−s_b)``；直達是 1。

    每一次反彈照打到那一面的材料自己的散射係數扣，只看路徑碰到哪幾面：晚期看不看得到那一面、那一面的阻抗是不是
    剛好等於 ρc、圖層叫什麼都不改它（Astra 補審 #1480 第一輪第 3、4 條）。扣掉的那一份由晚期那一欄照
    :func:`_late_scattering` 接手：晚期看得到的面權重一定大於 0，阻抗等於 ρc 的面也一樣，所以不會像 #1319-2 那樣
    整份不見；只有晚期看不到的面（面積 0）扣掉的那一份不補，見 :func:`_late_scattering` 的已知近似。
    """
    paths = prepared.paths
    kept = np.ones((paths.path_count, scattering.shape[1]), dtype=np.float64)
    for bounce in range(paths.max_order):
        hit = paths.bounce_layer[:, bounce] >= 0
        kept[hit] *= 1.0 - scattering[paths.bounce_layer[hit, bounce]]
    return np.asarray(np.sqrt(kept), dtype=np.float64)


def _combined_scattering(prepared: ShellAcoustics, impedance: ComplexArray, scattering: FloatArray, rho_c: float,
                         retention: Retention, absorption: FloatArray | None = None) -> FloatArray:
    """晚期那一欄（與 ``room`` 那一種的早期）用的房間合成散射；``absorption`` 已經算過就帶進來，不再換算一次。

    ``per_face`` 的權重只用牆面自己的吸音率（由阻抗換算）；呼叫端另給的 ``late_result`` 若含空氣、家具吸音，
    權重不含那兩項（空氣、家具不是會散射的面）。"""
    areas = prepared.late.layer_areas()
    if retention == "room":
        return _room_scattering(areas, impedance, scattering, rho_c)
    if absorption is None:
        absorption = _absorption_table(prepared, impedance, rho_c)
    return _late_scattering(areas, absorption, scattering)


def _directivity(prepared: ShellAcoustics, source_model: SourceModelSpec,
                 frequencies_hz: tuple[float, ...]) -> tuple[FloatArray, FloatArray]:
    """（每條路徑每個頻點的聲壓倍率, 每個頻點的功率比）；全向兩者都是 1。"""
    paths = prepared.paths
    chosen = directivity_to_apply(source_model)
    if chosen is None:
        return np.ones((paths.path_count, len(frequencies_hz))), np.ones(len(frequencies_hz))
    curve, aim = chosen
    source = Point(*paths.source)
    factors = np.stack([
        pressure_factor_for_direction(tuple(float(x) for x in direction), frequencies_hz, SourceModel.TWO_PARAMETER,
                                      source=source, aim=aim, params=curve)
        for direction in paths.departure
    ])
    return np.asarray(factors, dtype=np.float64), np.asarray(two_parameter_power_ratio(frequencies_hz, curve))


def scattered_path_pressures(
    *,
    prepared: ShellAcoustics,
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    impedance_by_layer: Mapping[str, LayerImpedance],
    scattering_by_layer: Mapping[str, LayerScattering] | None = None,
    bounces: BounceSurfaces | None = None,
) -> ComplexArray:
    """每條路徑每個頻點留在鏡面的聲壓（全向聲源）：路徑聲壓乘 ``Π_b √(1−s_b)``。第 0 列是直達。"""
    if not frequencies_hz:
        raise ValueError("frequencies_hz 不可為空")
    tables = shell_lane_tables(prepared.faces, frequencies_hz=frequencies_hz, impedance_by_layer=impedance_by_layer,
                               scattering_by_layer=scattering_by_layer)
    impedance, scattering = tables.impedance, tables.scattering
    each = _bounce_impedance(prepared, impedance_by_layer, impedance, frequencies_hz, bounces)
    pressure = path_pressures(prepared.paths, each, rho_c_pa_s_per_m, sound_speed_m_s, np.asarray(frequencies_hz))
    kept = _retained_by_path(prepared, scattering)
    return np.asarray(pressure * kept, dtype=np.complex128)


def _pair_pressures(prepared: ShellAcoustics, source_model: SourceModelSpec, sound_speed_m_s: float,
                    rho_c_pa_s_per_m: float, frequencies_hz: tuple[float, ...],
                    impedance_by_layer: Mapping[str, LayerImpedance],
                    scattering_by_layer: Mapping[str, LayerScattering] | None, retention: Retention = "per_face",
                    tables: ShellLaneTables | None = None,
                    path_factors: FloatArray | None = None,
                    bounces: BounceSurfaces | None = None) -> tuple[tuple[complex, ...], tuple[complex, ...], ComplexArray, FloatArray, FloatArray]:
    """（直達, 反射和, 阻抗表, 散射表, 功率比）：細軸與早期密軸共用的那一段。

    ``retention`` 是鏡面留存怎麼扣：``per_face`` 每一次反彈扣那一面自己的散射（自訂房間那一頁）；
    ``room`` 跟長方體那一路一樣，k 階路徑乘 ``(1−s_房)^{k/2}``，``s_房`` 是房間合成散射（三路報表的非長方形房間，
    跟晚期那一欄、路徑表用同一個 s，能量帳才對得上）。
    ``path_factors`` 是每條路徑每個頻點另外乘的實數聲壓倍率（家具遮擋，#702）；沒給就不乘。
    """
    if not frequencies_hz:
        raise ValueError("frequencies_hz 不可為空")
    shared = _tables_for(prepared, frequencies_hz, impedance_by_layer, scattering_by_layer, tables)
    impedance, scattering = shared.impedance, shared.scattering
    paths = prepared.paths
    each = _bounce_impedance(prepared, impedance_by_layer, impedance, frequencies_hz, bounces)
    pressure = path_pressures(paths, each, rho_c_pa_s_per_m, sound_speed_m_s, np.asarray(frequencies_hz))
    factors, power_ratio = _directivity(prepared, source_model, frequencies_hz)
    if retention == "per_face":
        kept = _retained_by_path(prepared, scattering)
    else:
        room_s = _room_scattering(prepared.late.layer_areas(), impedance, scattering, rho_c_pa_s_per_m)
        kept = np.sqrt(1.0 - room_s)[None, :] ** paths.order[:, None]
    pressure = pressure * factors * kept
    if path_factors is not None:
        if path_factors.shape != pressure.shape:
            raise ValueError("逐路徑倍率要一條路徑一列、一個頻點一格")
        pressure = pressure * path_factors
    direct = tuple(complex(value) for value in pressure[0])
    reflected = tuple(complex(value) for value in pressure[1:].sum(axis=0))
    return direct, reflected, impedance, scattering, power_ratio


def solve_shell_geometric_lane(
    *,
    prepared: ShellAcoustics,
    source_model: SourceModelSpec,
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    impedance_by_layer: Mapping[str, LayerImpedance],
    scattering_by_layer: Mapping[str, LayerScattering] | None = None,
    retention: Retention = "per_face",
    late_result: LateEnergyOrderResult | None = None,
    added_reflected: ReflectedHook | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    tables: ShellLaneTables | None = None, path_factors: FloatArray | None = None,
    bounces: BounceSurfaces | None = None,
) -> GeometricLaneResult:
    """每個候選一次：各材料圖層的阻抗與散射 → 報表四欄與幾何能量（細軸逐頻）。

    ``late_result`` 是同一間房已經算好的逐階晚期能量（三路報表那一路每間房只算一次，晚期吸音另含空氣與家具）；
    沒給就照各圖層的阻抗自己算。給的那一份頻點與階數要跟這一次一樣。
    ``added_reflected`` 把已經乘過散射留存的反射和再加上別的鏡面（家具一次反射，#1403 第四刀 b），不再乘散射；
    ``furniture`` 原樣帶進結果。``tables`` 是同一份阻抗與散射已經轉好的陣列（:func:`shell_lane_tables`），給了就不再轉。
    ``path_factors`` 是（路徑數, 頻點數）的實數聲壓倍率，直達與反射都乘（家具遮擋，#702）；不給就逐位照舊。
    ``bounces`` 是每個圖層的材料，每一次反彈照自己的入射角求阻抗；不給只收固定阻抗（見模組說明）。
    """
    direct, reflected, impedance, scattering, power_ratio = _pair_pressures(
        prepared, source_model, sound_speed_m_s, rho_c_pa_s_per_m, frequencies_hz, impedance_by_layer,
        scattering_by_layer, retention, tables, path_factors, bounces)
    if added_reflected is not None:
        reflected = added_reflected(reflected)
    paths = prepared.paths
    absorption = None
    if late_result is None:
        absorption = _absorption_table(prepared, impedance, rho_c_pa_s_per_m)
        late_result = solve_shell_late_energy_by_order(prepared.late, absorption, frequencies_hz,
                                                       max_order=paths.max_order)
    elif (late_result.max_order != paths.max_order
          or tuple(band.frequency_hz for band in late_result.bands) != frequencies_hz):
        raise ValueError("給的晚期能量跟這一次的頻點或階數不一樣")
    room_s = _combined_scattering(prepared, impedance, scattering, rho_c_pa_s_per_m, retention, absorption)
    s_tuple = tuple(float(value) for value in room_s)
    late = tuple(value * float(ratio) for value, ratio in
                 zip(_late_share_energy(late_result.bands, s_tuple), power_ratio, strict=True))
    direct_energy = tuple(abs(value) ** 2 for value in direct)
    reflected_energy = _reflected_energy(reflected)
    interference = _interference_energy(direct, reflected)
    return GeometricLaneResult(
        frequencies_hz=frequencies_hz,
        direct_energy=direct_energy,
        reflected_energy=reflected_energy,
        interference_energy=interference,
        late_energy=late,
        scattering=s_tuple,
        geometric_energy=_geometric_energy(direct_energy, reflected_energy, interference, late),
        reflection_order_k=paths.max_order,
        source_model=source_model,
        furniture=furniture,
        geometric_pressure=tuple(
            direct_value + reflected_value
            for direct_value, reflected_value in zip(direct, reflected, strict=True)
        ),
    )


def solve_shell_early_lane(
    *,
    prepared: ShellAcoustics,
    source_model: SourceModelSpec,
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    frequencies_hz: tuple[float, ...],
    impedance_by_layer: Mapping[str, LayerImpedance],
    scattering_by_layer: Mapping[str, LayerScattering] | None = None,
    retention: Retention = "per_face",
    added_reflected: ReflectedHook | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    tables: ShellLaneTables | None = None, path_factors: FloatArray | None = None,
    bounces: BounceSurfaces | None = None,
) -> GeometricEarlyResult:
    """早期那三欄（直達、反射、干涉）加房間散射係數，任意頻率軸；三路報表的密軸早期用這一支。
    ``added_reflected``、``furniture``、``tables``、``path_factors``、``bounces`` 同 :func:`solve_shell_geometric_lane`。"""
    direct, reflected, impedance, scattering, _ = _pair_pressures(
        prepared, source_model, sound_speed_m_s, rho_c_pa_s_per_m, frequencies_hz, impedance_by_layer,
        scattering_by_layer, retention, tables, path_factors, bounces)
    if added_reflected is not None:
        reflected = added_reflected(reflected)
    room_s = _combined_scattering(prepared, impedance, scattering, rho_c_pa_s_per_m, retention)
    return GeometricEarlyResult(
        frequencies_hz=frequencies_hz,
        direct_energy=tuple(abs(value) ** 2 for value in direct),
        reflected_energy=_reflected_energy(reflected),
        interference_energy=_interference_energy(direct, reflected),
        scattering=tuple(float(value) for value in room_s),
        reflection_order_k=prepared.paths.max_order,
        source_model=source_model,
        furniture=furniture,
    )
