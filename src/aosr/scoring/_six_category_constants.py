"""六類組裝器的扁平常數；所有欄都能直接 np.asarray 並逐欄雜湊。

用閉包帶進 jit（編譯）；靜態索引仍是 CPU 陣列，不把常數本身當可追蹤參數。
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from aosr.scoring.gradient_objective_jax import GradientObjectiveConstants
from aosr.scoring.stage_one_objective_jax import StageOneObjectiveConstants
from aosr.scoring.reverberation_cost_jax import ReverberationCostSettings, ReverberationEligibility
from aosr.scoring.timbre_jax import ResponseConstants
from aosr.scoring.timbre_cost_jax import CostConstants, PairConstants, ShapeConstants


# 六類的順序：``category_weights``、分數列與收據記的權重都照這一份排，別處一律匯入、不再寫一次（#1628）。
CATEGORY_NAMES = ('timbre_balance', 'listening_area_stability', 'reflections_and_echo',
                  'reverberation', 'channel_matching', 'low_frequency_response')
# 只有非長方形房間才有內容的欄：空的時候不進評分常數指紋，長方體那一路的指紋照舊（舊帳本續跑照收）。
PLAN_ONLY_FIELDS = ('fixed_patch_ids', 'fixed_normal', 'fixed_angle_offsets', 'fixed_angles_deg', 'fixed_cosines', 'fixed_early',
                    'fixed_late_alpha', 'fixed_scattering_source')


class SixCategoryConstants(NamedTuple):
    """面片、路徑、兩組低頻尺與各類設定，沒有巢狀欄位。"""

    frequencies_hz: NDArray[np.float64]
    fem_frequencies_hz: NDArray[np.float64]
    union_frequencies_hz: NDArray[np.float64]
    report_indices: NDArray[np.int64]
    decay_indices: NDArray[np.int64]
    midband_indices: NDArray[np.int64]
    paris_angles_deg: NDArray[np.float64]
    source_ids: NDArray[np.str_]
    patch_ids: NDArray[np.str_]
    angle_offsets: NDArray[np.int64]
    angles_deg: NDArray[np.float64]
    cosines: NDArray[np.float64]
    path_offsets: NDArray[np.int64]
    order: NDArray[np.int64]
    dist_m: NDArray[np.float64]
    delay_s: NDArray[np.float64]
    bounce_wall: NDArray[np.int64]
    bounce_cos: NDArray[np.float64]
    bounce_mask: NDArray[np.bool_]
    bounce_patch: NDArray[np.int64]
    bounce_angle: NDArray[np.int64]
    inverse_distance: NDArray[np.float64]
    phase: NDArray[np.complex128]
    directivity: NDArray[np.float64]
    furniture_pressure: NDArray[np.complex128]
    patch_areas_m2: NDArray[np.float64]
    rho_c: NDArray[np.float64]
    reflection_order_k: NDArray[np.int64]
    primary_pair_indices: NDArray[np.int64]
    direct_distances_m: NDArray[np.float64]
    reflection_zone_mask: NDArray[np.bool_]
    reflection_time_weight: NDArray[np.float64]
    reflection_frequency_weights: NDArray[np.float64]
    reflection_thresholds_db: NDArray[np.float64]
    reflection_zone_weights: NDArray[np.float64]
    reflection_worse_reference_db: NDArray[np.float64]
    reflection_coverage: NDArray[np.bool_]
    # 家具反射不隨材料變：建常數時就算好「時間權重 × 超標」的逐區逐頻最大值（#1984，原本存逐區最大能量）。
    reflection_furniture_excess_db: NDArray[np.float64]
    form_factors: NDArray[np.float64]
    late_patch_areas: NDArray[np.float64]
    late_wall_index: NDArray[np.int64]
    wall_areas: NDArray[np.float64]
    wall_weights: NDArray[np.float64]
    patch_weights: NDArray[np.float64]
    collision_frequency_hz: NDArray[np.float64]
    volume_m3: NDArray[np.float64]
    air_absorption_fraction: NDArray[np.float64]
    furniture_absorption_area_m2: NDArray[np.float64]
    has_furniture: NDArray[np.bool_]
    scattering_by_patch: NDArray[np.float64]
    source_power_ratio: NDArray[np.float64]
    decay_band_mask: NDArray[np.bool_]
    category_weights: NDArray[np.float64]
    timbre_input_layout: NDArray[np.bool_]
    timbre_primary: NDArray[np.int64]
    timbre_measured: NDArray[np.int64]
    timbre_primary_pairs_indices: NDArray[np.int64]
    timbre_primary_pairs_weights: NDArray[np.float64]
    timbre_peer_pairs_indices: NDArray[np.int64]
    timbre_peer_pairs_weights: NDArray[np.float64]
    timbre_channel_pairs: NDArray[np.int64]
    timbre_importance: NDArray[np.float64]
    timbre_weights: NDArray[np.float64]
    listening_weights: NDArray[np.float64]
    matching_weights: NDArray[np.float64]
    # #1468 六乙：量測開關獨立於主分權重；新增葉子沿既有做法改變評分常數指紋。
    matching_enabled: NDArray[np.bool_]
    sound_speed_m_s: NDArray[np.float64]
    timbre_shape_center: NDArray[np.float64]
    timbre_shape_tolerance: NDArray[np.float64]
    timbre_shape_worse_reference: NDArray[np.float64]
    timbre_shape_linear: NDArray[np.bool_]
    listening_shape_center: NDArray[np.float64]
    listening_shape_tolerance: NDArray[np.float64]
    listening_shape_worse_reference: NDArray[np.float64]
    listening_shape_linear: NDArray[np.bool_]
    matching_shape_center: NDArray[np.float64]
    matching_shape_tolerance: NDArray[np.float64]
    matching_shape_worse_reference: NDArray[np.float64]
    matching_shape_linear: NDArray[np.bool_]
    response_octaves: NDArray[np.float64]
    response_tilt_smoothing: NDArray[np.float64]
    response_ripple_smoothing: NDArray[np.float64]
    response_fit_weights: NDArray[np.float64]
    response_ripple_weights: NDArray[np.float64]
    response_matching_weights: NDArray[np.float64]
    response_broadband_weights: NDArray[np.float64]
    response_insufficient_coverage: NDArray[np.bool_]
    response_scoring_range_gap: NDArray[np.bool_]
    response_matching_coverage: NDArray[np.bool_]
    product_log2_frequencies: NDArray[np.float64]
    product_frequency_indices: NDArray[np.int64]
    product_frequency_weights: NDArray[np.float64]
    product_primary_index: NDArray[np.int64]
    product_surrounding_indices: NDArray[np.int64]
    product_speaker_indices: NDArray[np.int64]
    product_component_weights: NDArray[np.float64]
    product_worse_references: NDArray[np.float64]
    objective_log2_frequencies: NDArray[np.float64]
    objective_frequency_indices: NDArray[np.int64]
    objective_frequency_weights: NDArray[np.float64]
    objective_primary_index: NDArray[np.int64]
    objective_surrounding_indices: NDArray[np.int64]
    objective_speaker_indices: NDArray[np.int64]
    objective_component_weights: NDArray[np.float64]
    objective_worse_references: NDArray[np.float64]
    objective_interior_positions: NDArray[np.int64]
    objective_proxy_temperature_db: NDArray[np.float64]
    objective_proxy_weight: NDArray[np.float64]
    objective_proxy_worse_reference: NDArray[np.float64]
    reverb_lower_s: NDArray[np.float64]
    reverb_upper_s: NDArray[np.float64]
    reverb_interval_scale_s: NDArray[np.float64]
    reverb_jump_threshold: NDArray[np.float64]
    reverb_jump_scale: NDArray[np.float64]
    reverb_logarithm_base: NDArray[np.float64]
    reverb_weights: NDArray[np.float64]
    # 殘響三條排名資格（第六步 6-24）：逐帶是不是關鍵帶、不可估帶上限、最低有效帶數，帶序同 reverb_lower_s。
    reverb_critical_mask: NDArray[np.bool_]
    reverb_max_unavailable_bands: NDArray[np.int64]
    reverb_min_valid_bands: NDArray[np.int64]
    # 非長方形房間（#1403 第四刀 e2）的斜牆：第三階段照固定材質，不是設計面片；長方體這幾欄都是空的。
    # 路徑表與晚期幾何的面片序是 patch_ids 接 fixed_patch_ids；
    # fixed_normal 是報表軸的垂直入射阻抗 (C,F_report)，只給房間合成散射的權重用；fixed_late_alpha 是聯集軸的無規入射
    # 吸音率 (C,F_union)。早期照每一次反彈的入射角（#2077）：fixed_early 是 (F_report,ΣA)，每一面的角用
    # fixed_angle_offsets 切段，寫法同設計面片的 angle_offsets／angles_deg／cosines。
    fixed_patch_ids: NDArray[np.str_]
    fixed_normal: NDArray[np.complex128]
    fixed_angle_offsets: NDArray[np.int64]
    fixed_angles_deg: NDArray[np.float64]
    fixed_cosines: NDArray[np.float64]
    fixed_early: NDArray[np.complex128]
    fixed_late_alpha: NDArray[np.float64]
    # 斜牆沒給自己的散射、照外框那一面整面一區的散射時，那一面在 patch_ids 的序（其餘 -1），與 fixed_patch_ids 同序。
    # 搜尋與終點換上帶散射的固定材料時，跟它那一面的斜牆一起換，跟匯出方案重新繼承的一樣（逐塊審主線第三步 Astra 替-01）。
    fixed_scattering_source: NDArray[np.int64]

    def path_patch_ids(self) -> tuple[str, ...]:
        """路徑表與晚期幾何的面片序：設計面片接斜牆。"""
        return (*(str(x) for x in self.patch_ids), *(str(x) for x in self.fixed_patch_ids))

    def response(self) -> ResponseConstants:
        """重建既有核心吃的常數，不重新求值。"""
        return ResponseConstants(
            self.response_octaves, self.response_tilt_smoothing, self.response_ripple_smoothing,
            self.response_fit_weights, self.response_ripple_weights, self.response_matching_weights,
            self.response_broadband_weights, self.response_insufficient_coverage, self.response_scoring_range_gap,
            self.response_matching_coverage
        )

    def product(self) -> StageOneObjectiveConstants:
        """重建既有核心吃的常數，不重新求值。"""
        return StageOneObjectiveConstants(
            self.product_log2_frequencies, self.product_frequency_indices, self.product_frequency_weights,
            self.product_primary_index, self.product_surrounding_indices, self.product_speaker_indices,
            self.product_component_weights, self.product_worse_references
        )

    def objective(self) -> GradientObjectiveConstants:
        """重建既有核心吃的常數，不重新求值。"""
        return GradientObjectiveConstants(
            self.objective_log2_frequencies, self.objective_frequency_indices, self.objective_frequency_weights,
            self.objective_primary_index, self.objective_surrounding_indices, self.objective_speaker_indices,
            self.objective_component_weights, self.objective_worse_references, self.objective_interior_positions,
            self.objective_proxy_temperature_db, self.objective_proxy_weight, self.objective_proxy_worse_reference
        )

    def reverb(self) -> ReverberationCostSettings:
        """重建既有核心吃的常數，不重新求值。"""
        return ReverberationCostSettings(
            self.reverb_lower_s, self.reverb_upper_s, float(self.reverb_interval_scale_s),
            float(self.reverb_jump_threshold), float(self.reverb_jump_scale), float(self.reverb_logarithm_base),
            self.reverb_weights
        )

    def reverb_eligibility(self) -> ReverberationEligibility:
        """重建殘響排名資格，不重新讀登記簿。"""
        return ReverberationEligibility(self.reverb_critical_mask, int(self.reverb_max_unavailable_bands),
                                        int(self.reverb_min_valid_bands))

    def timbre(self) -> CostConstants:
        """攤平的音色設定重組；每個葉子仍在指紋欄位內。"""
        return CostConstants(
            self.response(), self.timbre_input_layout, self.timbre_primary, self.timbre_measured,
            PairConstants(self.timbre_primary_pairs_indices, self.timbre_primary_pairs_weights),
            PairConstants(self.timbre_peer_pairs_indices, self.timbre_peer_pairs_weights),
            self.timbre_channel_pairs, self.timbre_importance,
            ShapeConstants(self.timbre_shape_center, self.timbre_shape_tolerance,
                           self.timbre_shape_worse_reference, self.timbre_shape_linear),
            ShapeConstants(self.listening_shape_center, self.listening_shape_tolerance,
                           self.listening_shape_worse_reference, self.listening_shape_linear),
            ShapeConstants(self.matching_shape_center, self.matching_shape_tolerance,
                           self.matching_shape_worse_reference, self.matching_shape_linear),
            self.timbre_weights, self.listening_weights, self.matching_weights, self.sound_speed_m_s,
            self.matching_enabled)
