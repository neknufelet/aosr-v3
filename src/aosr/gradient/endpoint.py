"""第三階段梯度搜尋的終點（#561 辛二）：六面規格匯出成牆面材料、完整模型重算同一套分數、量大峰。

梯度在替身上找出一組六面規格之後，這一支把它變成方案檔認得的構造層清單（:func:`materials_from_surfaces`、
:func:`scene_with_materials`），用完整模型（不是替身）逐頻重解（:func:`full_model_pressures`），
並把替身值與完整模型值、兩者的差、每支喇叭的大峰並列成 :class:`EndpointReport`（:func:`endpoint_check`）。

只報數字、不下判決：替身準不準由決策紙 ``fem-reduced-model-holdout-score-ruler.md`` 的兩把尺管，
大峰門檻 #451 說先不訂。分數一律走第一階段低頻目標同一把尺（``objective_from_pressures``），大峰走第一階段
評分程式的低頻量測零件（``low_frequency_input`` → ``evaluate_stage_one_low_frequency`` 的最強峰），不另寫算式。
只用那幾個零件：第一階段整條入口（``reporting.stage_one_result`` 的前提檢查）今天不收構造牆，這是既有限制，
這一支不宣稱匯出的方案能直接走第一階段整條。

材料只有一個來源：每面的 ``SurfaceDesign.material``（替身鏈用的那一份），匯出時只換棉板厚度、照設定檔
``[export] min_cavity_m`` 決定空氣層放不放；「不貼」的面（``kept_material``，保留方案原本的牆）原樣交出那份材料，
替身鏈與完整模型都用同一支 ``surface_impedance`` 求它的阻抗；設計清單必須照 ``Wall.all()`` 的順序給六面。終點入口另外核身分：
每面的樣板構造必須等於它 preset id 在構造預設清單裡的那一份（:func:`checked_design_identity`），報告每面再記
樣板構造的摘要（``material_digest``），preset id 跟實際用的材料不會脫鉤。
貼在原牆上（#990，``SurfaceDesign.mount`` 是 ``on_wall``）：匯出的材料是 ``MountedOnWall``（換過厚度與空腔的層加那一面原牆），
完整模型、``scene_with_materials``、匯出方案與三路報表都走同一支 ``surface_impedance``；摘要是貼牆那份構造的（含原牆）。
材料求阻抗用的空氣（``air``）必須跟完整模型算子、替身同一組密度與聲速，不等就拒收。

方案格式沒有「剛性」的寫法（表面分區每面一種材料、固定阻抗欄只收正數），所以 :func:`scene_with_materials`
遇到真剛性面（樣板與保留原牆都沒有）刻意拒收；「沒設計的面保留方案原本的牆」從替身鏈起就一致（#561 辛三：
``SurfaceDesign.kept_material``），匯出時那一面寫回原材料。

完整模型的算子由呼叫端給（方案走 ``reporting.fem_reduced_scheme.export_operators``，跟建替身同一份或同網格重匯出）；
替身與算子的網格、喇叭、座位、空氣一致性由 :func:`aosr.physics.fem_reduced_check.validate_reduced` 核。
材料求阻抗要雙精度 JAX：在雙精度已開的行程裡呼叫。本模組不碰 JAX 全域設定、不印東西、沒有行程與檔案。

#561 壬一（老闆 2026-10-30 拍 B）：梯度目標多了大峰的平滑代理項。終點報告的 ``*_total``／``*_components``
仍是舊合分（第一階段兩分項，差與差的上界都只對它推）；另列替身與完整模型各自的新合分（``*_objective_total``）
與代理（``*_proxy_db``），和代理比內部最大殘差最多高出的 ``proxy_gap_bound_db``（T·ln N）。真大峰
（``big_peak_db*``）照舊由偵測器量，不動；代理對不對由報告並列「代理 − 真大峰」來看，只報不判。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple, Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_serializer, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import MaterialGradientSettings
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.geometry.shoebox import Wall
from aosr.geometry.patch_keys import BoundaryKey, material_keys
from aosr.gradient.export_materials import (
    _cavity_floor as _cavity_floor, checked_design_identity as checked_design_identity,
    checked_wall_designs as checked_wall_designs, design_digest as design_digest, _design_material as _design_material,
    exported_theta as exported_theta, kept_cavity as kept_cavity, material_digest as material_digest,
    materials_from_surfaces as materials_from_surfaces, surface_specs as surface_specs, SurfaceSpec as SurfaceSpec,
)
from aosr.physics.fem_reduced_boundary import FrequencyBoundaryImpedances, boundary_patches
from aosr.gradient.surrogate_guard import require_matching_patches
from aosr.gradient.descent import FloatVector, SurfaceDesign, checked_theta, is_feasible
from aosr.gradient.material_gradient import chain_objective
from aosr.materials.search_library import PresetMaterial
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import SurfaceMaterial
from aosr.gradient.six_category_chain import design_scattering_overrides
from aosr.physics.fem_reduced import FullOperators, ReducedModel, impedance_rows, walls_at
from aosr.gradient.gpu import Device
from aosr.physics.fem_full_batch import FullSolveBatch, checked_workers, collect_refinement_steps
from aosr.physics.fem_reduced_check import validate_reduced
from aosr.reporting.scheme import Scene
from aosr.reporting.scheme_coordinates import scene_with_materials as scene_with_materials
from aosr.scoring.low_frequency_input import low_frequency_input
from aosr.scoring.receiver_set import ReceiverSet
from aosr.scoring.stage_one_low_frequency import evaluate_stage_one_low_frequency
from aosr.scoring.gradient_objective_jax import (
    GradientObjectiveArrays, GradientObjectiveConstants, gradient_objective_constants, gradient_objective_from_pressures,
    objective_reading, proxy_gap_bound_db,
)
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings
from aosr.scoring.stage_one_objective_jax import StageOneObjectiveConstants, rms_floor_factor

_CANDIDATE_ID: Final = "gradient-endpoint"


def checked_air(air: PhysicsConstants, *, density_kg_m3: float, sound_speed_m_s: float, source: str) -> None:
    """材料求阻抗用的空氣必須跟有限元素那一份同密度、同聲速（逐位相等）；不等就拒收、訊息列出兩邊的值。"""
    if air.air_density_kg_m3 != density_kg_m3 or air.sound_speed_m_s != sound_speed_m_s:
        raise ValueError(
            f"材料的空氣（密度 {air.air_density_kg_m3}、聲速 {air.sound_speed_m_s}）跟{source}"
            f"（密度 {density_kg_m3}、聲速 {sound_speed_m_s}）不同，阻抗與有限元素會用兩組空氣")


def material_impedances[K: BoundaryKey](materials: Mapping[K, SurfaceMaterial | None], frequencies_hz: Sequence[float], *,
                        air: PhysicsConstants, ranges: PorousModelRanges) -> FrequencyBoundaryImpedances:
    """每面材料走產品 ``surface_impedance``（非可微入口）求垂直入射阻抗，攤成逐頻 Python 複數；剛性面 None。

    「不貼」面的阻抗跟替身鏈建目標時那一列（``kept_impedance_rows``）同一支函式、同一個頻率軸寫法，雙精度行程下逐位相同（單精度 θ 時鏈裡那一列轉成 complex64，是這一列的降精度版）。
    """
    axis = jnp.asarray(np.asarray(frequencies_hz, dtype=np.float64))
    by_key = cast(Mapping[BoundaryKey, SurfaceMaterial | None], materials)
    impedances: dict[BoundaryKey, tuple[complex, ...] | None] = {}
    for wall in (materials if any(isinstance(key, tuple) for key in materials) else Wall.all()):
        material = by_key[wall]
        if material is None:
            impedances[wall] = None
            continue
        values, _ = surface_impedance(material, axis, air=air, ranges=ranges)
        impedances[wall] = tuple(complex(value) for value in np.asarray(values))
    return cast(FrequencyBoundaryImpedances, impedances)


def full_model_pressures[K: BoundaryKey](operators: FullOperators, materials: Mapping[K, SurfaceMaterial | None],
                         frequencies_hz: Sequence[float], *, air: PhysicsConstants, ranges: PorousModelRanges,
                         max_relative_residual: float, workers: int = 1, device: Device = "cpu",
                         refinement_steps: list[int] | None = None) -> NDArray[np.complex128]:
    """完整模型逐頻解（CPU 用 pydiso；GPU 用 cuDSS 加雙精度殘差修正），回座位聲壓 ``(F, 喇叭, 座位)``。

    跟 :func:`~aosr.physics.fem_reduced_check.validate_reduced` 的完整解同一條路：阻抗過產品閘門
    （``impedance_rows``）、``FullSolver.solve`` 後乘座位取值列。頻率軸由呼叫端給（用替身的軸），不自己造。
    ``air`` 必須跟算子同密度、同聲速（:func:`checked_air`）。
    """
    checked_workers(workers)
    require_matching_patches(operators, keys=material_keys(materials))
    checked_air(air, density_kg_m3=operators.density_kg_m3, sound_speed_m_s=operators.sound_speed_m_s,
                source="完整模型算子")
    axis = tuple(float(value) for value in frequencies_hz)
    values = material_impedances(materials, axis, air=air, ranges=ranges)
    rows = (impedance_rows([values], axis, patch_keys=operators.patch_keys) if operators.patch_keys != boundary_patches()
            else impedance_rows([values], axis))[0]
    with FullSolveBatch(operators, max_relative_residual=max_relative_residual, workers=workers, device=device) as batch_solver:
        solver = batch_solver.solver
        parallel = (batch_solver.map([(frequency, walls_at(rows, index)) for index, frequency in enumerate(axis)])
                    if workers > 1 else None)
        receivers = np.asarray(list(operators.receivers.values()), dtype=np.float64)
        pressures = np.empty((len(axis), len(operators.sources), len(operators.receivers)), dtype=np.complex128)
        for index, frequency in enumerate(axis):
            solutions = (solver.solve(frequency, walls_at(rows, index))
                         if parallel is None else next(parallel))
            pressures[index] = solutions @ receivers.T
        collect_refinement_steps(solver, refinement_steps)
    return pressures


def big_peaks(pressures: NDArray[np.complex128], *, speaker_ids: Sequence[str], receiver_set: ReceiverSet,
              frequencies_hz: Sequence[float], low_frequency_axis: LowFrequencyAxis,
              scoring_range_hz: tuple[float, float]) -> dict[str, float | None]:
    """每支喇叭的大峰（主位扣自己直線後最強峰的深度，dB）；量不到（不可估或沒有峰）是 None。

    走第一階段評分程式本身：``low_frequency_input``（頻率軸逐位核對宣告軸）→
    ``evaluate_stage_one_low_frequency`` → ``features[strongest_peak_index].depth_db``，跟搜尋層
    ``big_peak`` 讀的是同一格；峰值演算法不在這裡重寫。``pressures`` 是 ``(F, 喇叭, 座位)``，座位照座位組原序。
    """
    values = np.asarray(pressures)
    points = receiver_set.points
    if values.shape != (len(frequencies_hz), len(speaker_ids), len(points)):
        raise ValueError(f"聲壓形狀必須是 (F, 喇叭, 座位)＝{(len(frequencies_hz), len(speaker_ids), len(points))}，"
                         f"收到 {values.shape}")
    energies = np.abs(values) ** 2
    data = low_frequency_input(
        candidate_id=_CANDIDATE_ID, speaker_ids=tuple(speaker_ids), receiver_set=receiver_set,
        axis=low_frequency_axis,
        energies={(speaker, point.receiver_id): tuple(float(value) for value in energies[:, s, r])
                  for s, speaker in enumerate(speaker_ids) for r, point in enumerate(points)},
        frequency_hex=tuple(float(value).hex() for value in frequencies_hz))
    evaluation = evaluate_stage_one_low_frequency(data, scoring_range_hz=scoring_range_hz)
    peaks: dict[str, float | None] = {}
    for speaker in evaluation.speakers:
        payload = speaker.payload
        index = None if payload is None else payload.strongest_peak_index
        peaks[speaker.speaker_id] = None if payload is None or index is None else payload.features[index].depth_db
    return peaks


def worst_big_peak(peaks: Mapping[str, float | None]) -> float | None:
    """各支取較大（較差）；任一支量不到就是 None——跟搜尋層 ``big_peak`` 同一個取法。"""
    values = list(peaks.values())
    if not values or any(value is None for value in values):
        return None
    return max(value for value in values if value is not None)


def objective_floor_db(*pressures: NDArray[np.complex128]) -> float:
    """這幾組聲壓交目標時，均方根零判地板的上限（dB）：目標同一個倍率（``rms_floor_factor``，雙精度）
    × max(各組全軸、全喇叭、全座位 |10·log10|p|²| 的最大值, 1)。

    目標的地板逐喇叭、只看計分範圍內的頻點，這裡取所有組、全軸的最大值，不會比任何一支喇叭的地板小。
    """
    scale = max(1.0, *(float(np.max(np.abs(10.0 * np.log10(np.abs(np.asarray(values)) ** 2))))
                       for values in pressures))
    return rms_floor_factor(np.float64) * scale


def score_difference_bound(constants: StageOneObjectiveConstants, level_db: float, floor_db: float) -> float:
    """座位聲壓逐頻 dB 差都不超過 ``level_db``（ε）、兩邊的均方根零判地板都不超過 ``floor_db``（F）時，
    兩邊合分之差的上界 (ε+F)·w_主/ref_主 + (2ε+F)·w_穩/ref_穩。

    推導：dB 差就是能量 dB（10·log10|p|²＝20·log10|p|）的差，每格不超過 ε。主項是主位曲線扣加權最小平方直線後的
    加權均方根；扣直線是同一個加權內積下的正交投影（範數不增），加權均方根是那個內積的範數，三角不等式給
    「未歸零的主項之差 ≤ ε」。座位穩健性是周圍點減主位的加權均方根，每格差不超過 2ε，所以「未歸零之差 ≤ 2ε」。
    目標把不高於地板的均方根當 0（#959）：兩邊都歸零差 0；都沒歸零差不變；一邊歸零時另一邊的值不超過
    「它的未歸零值 ≤ 歸零那邊的未歸零值＋差 ≤ F＋差」，所以每一項之差再加最多 F。聲道平均、等權平均都不放大。
    合分是兩項聲道平均各自乘權重除較差參考相加，權重與參考取 ``constants`` 那一份（主項、穩健性的固定順序）。
    """
    weights = np.asarray(constants.component_weights, dtype=np.float64)
    references = np.asarray(constants.worse_references, dtype=np.float64)
    return float((level_db + floor_db) * weights[0] / references[0]
                 + (2.0 * level_db + floor_db) * weights[1] / references[1])


def _components(result: GradientObjectiveArrays) -> tuple[float, float]:
    return float(result.mean_own_line_ripple_rms_db), float(result.mean_seat_robustness_rms_db)


def require_audible(result: GradientObjectiveArrays, speaker_ids: Sequence[str], walls: str) -> None:
    """完整模型聲壓交目標之後、建報告之前：有喇叭在計分範圍內有座位收不到聲音（能量是零或不是有限數），那支喇叭兩項
    是 NaN（不可估）、合分不是有限數（#1468 第三步 3b 04），就停在白話句、點名 ``walls``（改後或原牆）與那幾支喇叭，
    不把非有限數交給報告的模型（那裡只會丟英文驗證錯）。改後與原牆兩段講同一句；``speaker_ids`` 照聲壓第二軸的順序。"""
    finite = np.isfinite(np.asarray(result.own_line_ripple_rms_db)) & np.isfinite(np.asarray(result.seat_robustness_rms_db))
    silent = [speaker for speaker, ok in zip(speaker_ids, finite.tolist(), strict=True) if not ok]
    if silent:
        raise ValueError(f"{walls}有座位收不到聲音，喇叭 {'、'.join(silent)} 算不出分數（計分範圍內有座位的聲音能量是零"
                         "或算不出來），這一次終點不寫")


def require_audible_axis(pressures: Mapping[str, NDArray[np.complex128]], *, frequencies_hz: Sequence[float],
                         speaker_ids: Sequence[str], receiver_ids: Sequence[str], walls: str) -> None:
    """逐頻差（全軸 |20·log10(|p_替身|/|p_完整|)|）與均方根地板（:func:`objective_floor_db`，全軸 log10|p|²）用的是整條軸、
    不只計分範圍：計分範圍外有一點聲壓是零或不是有限數，兩個數都是 inf，報告的模型只會丟英文驗證錯（#1468 第三步 3b 04
    複查）。建報告之前逐點看每一份聲壓（``pressures`` 的鍵是給人看的名字、值是 ``(F, 喇叭, 座位)``）的 |p|² 是不是有限正數，
    不是就停在白話句，點名第一個那一點的頻率、喇叭、座位與一共幾點；計分範圍照設定、不動。"""
    for label, values in pressures.items():
        energies = np.abs(np.asarray(values)) ** 2
        bad = np.argwhere(~(np.isfinite(energies) & (energies > 0.0)))
        if bad.size:
            index, speaker, seat = (int(value) for value in bad[0])
            raise ValueError(f"{walls}在 {frequencies_hz[index]:g} Hz，喇叭 {speaker_ids[speaker]} 到座位 {receiver_ids[seat]} "
                             f"收不到聲音（{label}算出的聲壓是零或算不出來，一共 {len(bad)} 點），逐頻差算不出來，這一次終點不寫")


class FrequencyLevel(BaseModel):
    """一個頻點與能量或對擬線峰高的 dB；定義由所在欄位決定。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    frequency_hz: float
    db: float


class UnscoredSpeaker(BaseModel):
    """不計分段：主位對自己擬線的最強峰、座位平均能量的最大頻點。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    strongest_peak: FrequencyLevel | None
    seat_mean_max: FrequencyLevel | None


class UnscoredBand(BaseModel):
    """只加註、不計分；範圍左含右不含，沒有峰或無可用能量就記 None。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    range_hz: tuple[float, float]
    by_speaker: dict[str, UnscoredSpeaker]


class UnscoredImprovement(BaseModel):
    """原牆減終點的 dB 差；任一側缺值就不報差。峰中心可不同，各比該段最強峰。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    strongest_peak_db: float | None
    seat_mean_max_db: float | None


def below_scoring_notes(
    pressures: NDArray[np.complex128], *, speaker_ids: Sequence[str], receiver_set: ReceiverSet,
    frequencies_hz: Sequence[float], low_frequency_axis: LowFrequencyAxis,
    stage_one_range_hz: tuple[float, float], stage_three_lower_hz: float,
) -> UnscoredBand:
    """完整第一階段範圍量峰後篩出不計分段；座位間先平均 |p|² 再轉 dB，不改輸入、不進分數。"""
    values = np.asarray(pressures)
    if values.shape != (len(frequencies_hz), len(speaker_ids), len(receiver_set.points)):
        raise ValueError("不計分加註的聲壓形狀必須是 (F, 喇叭, 座位)")
    lower = stage_one_range_hz[0]
    if not math.isfinite(stage_three_lower_hz) or stage_three_lower_hz < lower:
        raise ValueError("第三階段下界不得低於第一階段下界")
    energies = np.abs(values) ** 2
    data = low_frequency_input(
        candidate_id=_CANDIDATE_ID, speaker_ids=tuple(speaker_ids), receiver_set=receiver_set,
        axis=low_frequency_axis,
        energies={(speaker, point.receiver_id): tuple(float(value) for value in energies[:, s, r])
                  for s, speaker in enumerate(speaker_ids) for r, point in enumerate(receiver_set.points)},
        frequency_hex=tuple(float(value).hex() for value in frequencies_hz))
    measured = evaluate_stage_one_low_frequency(data, scoring_range_hz=stage_one_range_hz)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    indices = np.flatnonzero((frequencies >= lower) & (frequencies < stage_three_lower_hz))
    notes: dict[str, UnscoredSpeaker] = {}
    for s, speaker in enumerate(measured.speakers):
        peaks = ([] if speaker.payload is None else [feature for feature in speaker.payload.features
                 if feature.kind == "peak" and lower <= feature.center_frequency_hz < stage_three_lower_hz])
        peak = max(peaks, key=lambda feature: feature.depth_db) if peaks else None
        strongest = None if peak is None else FrequencyLevel(frequency_hz=peak.center_frequency_hz, db=peak.depth_db)
        maximum = None
        mean = np.mean(energies[indices, s, :], axis=1)
        if mean.size and np.all(np.isfinite(mean)) and np.all(mean >= 0.0) and np.max(mean) > 0.0:
            index = int(np.argmax(mean))
            maximum = FrequencyLevel(frequency_hz=float(frequencies[indices[index]]), db=float(10.0 * np.log10(mean[index])))
        notes[speaker.speaker_id] = UnscoredSpeaker(strongest_peak=strongest, seat_mean_max=maximum)
    return UnscoredBand(range_hz=(lower, stage_three_lower_hz), by_speaker=notes)


def below_scoring_improvement(baseline: UnscoredBand, report: UnscoredBand) -> dict[str, UnscoredImprovement]:
    """原牆減終點，正數代表終點較低；頻段與喇叭必須相同。"""
    if baseline.range_hz != report.range_hz or baseline.by_speaker.keys() != report.by_speaker.keys():
        raise ValueError("不計分加註的頻段與喇叭必須相同才可比差")

    def difference(base: FrequencyLevel | None, end: FrequencyLevel | None) -> float | None:
        return None if base is None or end is None else base.db - end.db

    return {name: UnscoredImprovement(
        strongest_peak_db=difference(base.strongest_peak, report.by_speaker[name].strongest_peak),
        seat_mean_max_db=difference(base.seat_mean_max, report.by_speaker[name].seat_mean_max))
        for name, base in baseline.by_speaker.items()}


class EndpointReport(BaseModel):
    """終點重算的數字（只報不判）：替身值、完整模型值、差與差的上界、每座位逐頻最大 dB 差、帶能量差、大峰。

    ``reduced_*`` 是替身鏈（``chain_objective``）在 ``exported_theta`` 的值；``full_*`` 是完整模型解同一組匯出材料、
    交同一把尺（``objective_from_pressures``）的值；``total_difference`` ＝完整減替身。``max_frequency_db`` 是
    每座位、喇叭、頻點 |20·log10(|p_替身|/|p_完整|)| 的最大值（全軸），``rms_floor_db`` 是兩邊聲壓的均方根零判
    地板上限，``total_difference_bound`` 由兩者照 :func:`score_difference_bound` 推得。大峰是完整模型的。
    ``*_total``、``*_components``、差與上界都是舊合分（第一階段兩分項）；``*_objective_total``、``*_proxy_db`` 是梯度目標的
    新合分與大峰代理（#561 壬一），``*_interior_max_db`` 是代理夾擠的對象（內部最大殘差：同一個殘差、同一組內部點、
    左右取較大），``proxy_gap_bound_db`` 是 T·ln N：內部最大殘差 ≤ 代理 ≤ 內部最大殘差 ＋ 上界。真大峰（偵測器）只保證
    不大於內部最大殘差。加代理之前寫的報告（endpoint.json v2）沒有這七格，是 None；
    新版必帶（由 ``endpoint_run.EndpointRecord`` 照版本守）。
    ``surfaces`` 每面帶 preset id 與樣板構造摘要（``material_digest``），入口已核兩者是同一份構造；這是換 θ 之前的
    樣板摘要，只改 θ 不會變，實際求解用的是換厚度、處理空腔後的材料。
    非有限數不收（驗證時拒收，不靜默報一個壞數）。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    low_frequency_axis: LowFrequencyAxis
    speaker_ids: tuple[str, ...]
    receiver_ids: tuple[str, ...]
    search_theta: tuple[float, ...]
    exported_theta: tuple[float, ...]
    surfaces: tuple[SurfaceSpec, ...]
    dropped_cavities: tuple[str, ...]
    reduced_total: float
    reduced_components: tuple[float, float]
    full_total: float
    full_components: tuple[float, float]
    total_difference: float
    total_difference_bound: float
    max_frequency_db: float
    rms_floor_db: float
    frequency_db_by_seat: dict[str, float]
    band_db_by_seat: dict[str, float]
    partial_band_db_by_seat: dict[str, float]
    big_peak_db_by_speaker: dict[str, float | None]
    big_peak_db: float | None
    full_solves: int
    model_digest: str
    reduced_objective_total: float | None = None
    reduced_proxy_db: float | None = None
    full_objective_total: float | None = None
    full_proxy_db: float | None = None
    proxy_gap_bound_db: float | None = None
    reduced_interior_max_db: float | None = None
    full_interior_max_db: float | None = None
    below_scoring: UnscoredBand | None = None

    @field_serializer("surfaces")
    def _surfaces_without_empty_extras(self, surfaces: tuple[SurfaceSpec, ...]) -> list[list[object]]:
        """舊家族的面（沒有其他可調參數，#1564）照舊寫五格，報告位元組不變；有的才多寫第六格。"""
        return [[*spec[:5], [list(pair) for pair in spec.extras]] if spec.extras else list(spec[:5]) for spec in surfaces]

    @model_validator(mode="after")
    def _proxy_fields_together(self) -> Self:
        if len({value is None for value in self.proxy_fields()}) != 1:
            raise ValueError("梯度目標的新合分、代理、內部最大殘差與上界七格要一起有、或一起沒有（加代理之前的報告）")
        return self

    def proxy_fields(self) -> tuple[float | None, ...]:
        """梯度目標那七格（照欄位順序）；新版全有、舊版全 None。"""
        return (self.reduced_objective_total, self.reduced_proxy_db, self.full_objective_total, self.full_proxy_db,
                self.proxy_gap_bound_db, self.reduced_interior_max_db, self.full_interior_max_db)

    def to_json(self) -> str:
        return self.model_dump_json()


class EndpointResult(NamedTuple):
    """終點報告與兩邊的座位聲壓 ``(F, 喇叭, 座位)``（替身是 numpy ``evaluate_reduced``，同一組匯出材料）。"""

    report: EndpointReport
    full_pressure: NDArray[np.complex128]
    reduced_pressure: NDArray[np.complex128]


def _checked_endpoint_inputs(operators: FullOperators, model: ReducedModel, designs: Sequence[SurfaceDesign],
                             theta: jax.Array | FloatVector, receiver_set: ReceiverSet,
                             air: PhysicsConstants) -> FloatVector:
    require_matching_patches(operators, tuple(d.surface_id for d in designs))
    checked_air(air, density_kg_m3=operators.density_kg_m3, sound_speed_m_s=operators.sound_speed_m_s,
                source="完整模型算子")
    checked_air(air, density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s, source="替身")
    checked_wall_designs(designs)
    values = checked_theta(theta, designs)
    if not is_feasible(values, designs):
        raise ValueError("終點的 θ 必須是取過規格的可行解（厚度是合法值、厚度＋空腔不超過總深度上限）")
    if model.receiver_names != tuple(point.receiver_id for point in receiver_set.points):
        raise ValueError("替身的座位順序必須等於座位組的原序")
    return values


def _reduced_objective(model: ReducedModel, designs: Sequence[SurfaceDesign], constants: GradientObjectiveConstants,
                       exported: FloatVector, *, air: PhysicsConstants, ranges: PorousModelRanges,
                       frequencies: tuple[float, ...], frequency_batch: int | None = None) -> GradientObjectiveArrays:
    """替身鏈（``chain_objective``）在匯出 θ 的目標各分項：``jax.jit`` 包過再算、只要值（不求梯度）；θ 是編譯函式的引數。

    獨立成一支是為了讓鏈的閉包與編譯函式在回到 :func:`endpoint_check` 之前就沒人引用，不跟完整解疊在一起。
    """
    compiled = jax.jit(chain_objective(model, designs, constants, air=air, ranges=ranges,
                                                       frequencies=frequencies, frequency_batch=frequency_batch))
    _, result = compiled(jnp.asarray(exported))
    return cast(GradientObjectiveArrays, result)


def endpoint_check(operators: FullOperators, designs: Sequence[SurfaceDesign], theta: jax.Array | FloatVector, *,
                   model: ReducedModel, objective_settings: GradientObjectiveSettings, receiver_set: ReceiverSet,
                   low_frequency_axis: LowFrequencyAxis, presets: Sequence[PresetMaterial],
                   settings: MaterialGradientSettings, air: PhysicsConstants,
                   ranges: PorousModelRanges, workers: int = 1, frequency_batch: int | None = None,
                   device: Device = "cpu", refinement_steps: list[int] | None = None) -> EndpointResult:
    """同一組可行規格：替身值與完整模型值並列、兩者的差與差的上界、每座位逐頻最大 dB 差、每支喇叭的大峰。

    入口先核：``air`` 跟算子、替身同密度同聲速；設計清單照 ``Wall.all()`` 六面；每面樣板構造等於它的 preset
    （``presets`` 只用來核身分，:func:`checked_design_identity`）；θ 是可行解；座位順序一致。
    θ 照空腔匯出規則變成材料（:func:`materials_from_surfaces`，材料只從 ``design.material`` 來）；完整模型與替身都對
    **匯出的材料**算（替身用 :func:`exported_theta`），差裡只有替身誤差、沒有匯出的捨入。目標常數由
    ``gradient_objective_constants`` 以替身的頻率軸、``objective_settings``、``receiver_set`` 現算，跟搜尋那邊同一份；
    完整解殘差上限沿用建替身當次的設定。完整解用 :func:`~aosr.physics.fem_reduced_check.validate_reduced`
    （同時給替身聲壓、逐頻與帶能量 dB 差）。
    替身那一次求值（:func:`_reduced_objective`）只要值、先 ``jax.jit`` 再算，而且排在完整解之前（#990 終點記憶體）：
    鏈逐頻 × r² 的暫存（第四場 188 頻點、r=2265）沒編譯時峰值比編譯過高約四成，排在完整解之後還跟算子與完整解
    留下的記憶體疊在一起；它不需要完整解的任何東西。
    完整解有喇叭在計分範圍內有座位收不到聲音，建報告之前就停在白話句（:func:`require_audible`，跟原牆基準同一句）。
    全軸任一點完整解或替身的聲壓是零或不是有限數，也在建報告之前停在白話句（:func:`require_audible_axis`）。
    """
    require_matching_patches(model, tuple(d.surface_id for d in designs))
    require_matching_patches(operators, tuple(d.surface_id for d in designs))
    values = _checked_endpoint_inputs(operators, model, designs, theta, receiver_set, air)
    checked_design_identity(designs, presets)
    axis = tuple(float(value) for value in model.frequencies_hz)
    specs = surface_specs(designs, values)
    materials = materials_from_surfaces(designs, values, settings)
    constants = gradient_objective_constants(axis, objective_settings, receiver_set, len(model.source_names), frequency_axis=low_frequency_axis)
    exported = exported_theta(designs, values, settings)
    reduced_result = _reduced_objective(model, designs, constants, exported, air=air, ranges=ranges, frequencies=axis,
                                       frequency_batch=frequency_batch)
    validation = validate_reduced(model, operators, [material_impedances(materials, axis, air=air, ranges=ranges)],
                                  workers=workers, device=device, refinement_steps=refinement_steps)
    full, reduced_pressure = validation.full_pressure[0], validation.reduced_pressure[0]
    full_result = gradient_objective_from_pressures(constants, jnp.asarray(full))
    require_audible(full_result, model.source_names, "改後")
    require_audible_axis({"完整模型": full, "替身": reduced_pressure}, frequencies_hz=axis, speaker_ids=model.source_names,
                         receiver_ids=model.receiver_names, walls="改後")
    reduced, full_reading = objective_reading(reduced_result), objective_reading(full_result)
    level_db = max(validation.frequency_db_by_seat.values())
    floor_db = objective_floor_db(full, reduced_pressure)
    peaks = big_peaks(full, speaker_ids=model.source_names, receiver_set=receiver_set, frequencies_hz=axis,
                      low_frequency_axis=low_frequency_axis,
                      scoring_range_hz=objective_settings.stage_one.scored_range_hz)
    minimum = _cavity_floor(values, settings)
    report = EndpointReport(
        low_frequency_axis=low_frequency_axis, speaker_ids=model.source_names, receiver_ids=model.receiver_names,
        search_theta=tuple(float(value) for value in values),
        exported_theta=tuple(float(value) for value in exported), surfaces=specs,
        dropped_cavities=tuple(spec.surface_id for spec in specs
                               if spec.cavity_m is not None and kept_cavity(spec.cavity_m, minimum) is None),
        reduced_total=reduced.screening_total, reduced_components=_components(reduced_result),
        full_total=full_reading.screening_total, full_components=_components(full_result),
        total_difference=full_reading.screening_total - reduced.screening_total,
        total_difference_bound=score_difference_bound(constants.stage_one(), level_db, floor_db),
        max_frequency_db=level_db,
        rms_floor_db=floor_db,
        frequency_db_by_seat=dict(validation.frequency_db_by_seat), band_db_by_seat=dict(validation.band_db_by_seat),
        partial_band_db_by_seat=dict(validation.partial_band_db_by_seat),
        big_peak_db_by_speaker=peaks, big_peak_db=worst_big_peak(peaks),
        full_solves=validation.full_solves, model_digest=validation.model_digest,
        reduced_objective_total=reduced.objective_total, reduced_proxy_db=reduced.components[2],
        full_objective_total=full_reading.objective_total, full_proxy_db=full_reading.components[2],
        proxy_gap_bound_db=proxy_gap_bound_db(constants),
        reduced_interior_max_db=float(reduced_result.interior_max_residual_db),
        full_interior_max_db=float(full_result.interior_max_residual_db))
    return EndpointResult(report, full, reduced_pressure)


def exported_scene(scene: Scene, designs: Sequence[SurfaceDesign], theta: jax.Array | FloatVector,
                   settings: MaterialGradientSettings) -> Scene:
    """每片換上匯出的材料；散射照搜尋與終點共用的判法，新材料沒帶就拿掉，保留原牆的片照舊。"""
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    return scene_with_materials(scene, materials_from_surfaces(designs, theta, settings), scattering=scattering)


