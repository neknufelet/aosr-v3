"""牆面材料梯度搜尋前半段（#561）：投影下降、取規格、空腔重調、評分常數指紋、拒收。

合成目標與純規則，不建模型、不求解；搜尋接到完整直解那一段由 ``test_direct_*`` 守。新盒界與深度另由
``test_material_gradient_max_depth`` 守住。
"""
from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from functools import cache
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_presets import ConstructionPreset, load_construction_presets
from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.config.material_gradient import (
    MaterialGradientSettings, load_material_gradient_settings,
)
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.receiver_set import ReceiverSet, primary_cross
from aosr.scoring.gradient_objective_jax import (
    GradientObjectiveArrays, GradientObjectiveConstants, gradient_objective_constants,
)
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings, gradient_objective_settings
from aosr.scoring.stage_one_score import StageOneScoreSettings
from aosr.gradient import descent
from aosr.gradient.impedance_angles import surface_parameters
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_ledger as ledger


PURPOSE = "dedicated_two_channel_listening_room"
# 兩組六面：兩面 48K 棉板＋空腔、一面 48K 貼牆、一面 24K、兩面剛性；與六面全貼（三面帶空腔）。
CASES: dict[str, tuple[str | None, ...]] = {
    "two_rigid": ("glass_wool_48k_50mm_gap50", None, "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm",
                  None, "glass_wool_24k_50mm"),
    "all_lined": ("glass_wool_48k_50mm_gap50", "glass_wool_96k_50mm", "glass_wool_48k_50mm_gap100",
                  "glass_wool_48k_50mm", "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm"),
}
DESCENT_CASE = "two_rigid"

@cache
def _settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


@cache
def _presets() -> tuple[ConstructionPreset, ...]:
    return load_construction_presets(config_path("construction_presets.toml"))


@cache
def _score() -> StageOneScoreSettings:
    return _gradient_settings().stage_one  # #1032：第三階段參考；第一階段原設定另有控制組。


@cache
def _receivers() -> ReceiverSet:
    return primary_cross(primary_position_m=(1.2, 0.7, 0.6), offset_m=0.1)


def _designs(name: str, *, settings: MaterialGradientSettings | None = None) -> tuple[surface_design.SurfaceDesign, ...]:
    return surface_design.wall_designs_from_presets(CASES[name], _settings() if settings is None else settings, _presets())


@cache
def _gradient_settings() -> GradientObjectiveSettings:
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), PURPOSE)


def _objective(score: StageOneScoreSettings | None = None) -> GradientObjectiveSettings:
    """梯度目標設定：正式那一份，給了第一階段設定就換掉那一半（代理三格不動）。"""
    base = _gradient_settings()
    return base if score is None else dataclasses.replace(base, stage_one=score)


def _probe_point(designs: tuple[surface_design.SurfaceDesign, ...]) -> NDArray[np.float64]:
    """梯度探點：48K 厚度 0.071、其他家族在唯一合法厚度、空腔各自不同的內點；不在任何盒界上（固定厚度除外）。"""
    values = []
    for index, design in enumerate(designs):
        if design.thickness_variable is not None:
            values.append(0.071 if len(design.legal_thicknesses_m) > 1 else design.legal_thicknesses_m[0])
        if design.cavity_variable is not None:
            values.append(0.037 + 0.011 * index)
    return np.asarray(descent.checked_theta(np.asarray(values, dtype=np.float64), designs), dtype=np.float64)


# ---- 下降 ----


def _on_slant(theta: NDArray[np.float64], t: int, c: int, top: float) -> bool:
    """貼在「厚度＋空腔＝上限」那條斜邊上：和不小於上限減 ``DEPTH_EDGE_ULPS`` 個上限的浮點間距——跟產品
    :func:`on_depth_edge` 同一份契約（#561 審查 B1），容差個數讀產品常數、不另寫一次。實數意義的貼邊，不是
    「再大一個浮點數放不放得下」——0.1＋0.04999999999999999 再加一個末位仍捨入成 0.15。"""
    total = theta[t] + theta[c]
    return bool(total >= top - descent.DEPTH_EDGE_ULPS * np.spacing(top))


def _inside_by(top: float, thickness: float, ulps: int) -> tuple[float, float]:
    """考卷自己找的近斜邊點：厚度固定，空腔從 top − thickness 往下退，直到「厚度＋空腔」恰好是上限往下第
    ``ulps`` 個浮點數（加法的捨入結果，不是實數）。回（厚度, 空腔）。"""
    target = np.float64(top)
    for _ in range(ulps):
        target = np.nextafter(target, -np.inf)
    cavity = np.float64(top) - np.float64(thickness)
    while np.float64(thickness) + cavity > target:
        cavity = np.nextafter(cavity, -np.inf)
    assert np.float64(thickness) + cavity == target
    return float(thickness), float(cavity)


def test_near_slant_interior_point_is_not_on_edge() -> None:
    """抓貼邊判法放太寬（#561 審查第 9 條）：離斜邊多於容差的真內點不算貼邊，投影梯度範數就是只遮盒界的範數；
    在容差內的算貼邊，往外推的分量被投掉。容差個數讀產品常數，考卷參照 ``_on_slant`` 跟產品逐點同判。"""
    top, edge = 0.15, descent.DEPTH_EDGE_ULPS
    limit = descent.DepthLimit(0, 1, top)
    # 父行程是單精度 JAX：θ 用 numpy 雙精度原樣交進去（產品判貼邊讀的是 numpy 的 θ），不經 jnp.asarray 降成 float32。
    lower, upper = cast(jax.Array, np.asarray([0.05, 0.0])), cast(jax.Array, np.asarray([0.1, 0.15]))
    gradient = cast(jax.Array, np.asarray([-1.0, -2.0]))
    for ulps in (edge + 1, edge + 8, 64):
        theta = np.asarray(_inside_by(top, 0.07, ulps))
        assert not descent.on_depth_edge(theta, limit) and not _on_slant(theta, 0, 1, top)
        norm = descent._projected_gradient_norm(cast(jax.Array, theta), gradient, lower, upper, (limit,))
        assert abs(norm - np.sqrt(5.0)) <= 1e-6 * np.sqrt(5.0), (ulps, norm)
    for ulps in (0, 1, edge):
        theta = np.asarray(_inside_by(top, 0.07, ulps))
        assert descent.on_depth_edge(theta, limit) and _on_slant(theta, 0, 1, top)
        norm = descent._projected_gradient_norm(cast(jax.Array, theta), gradient, lower, upper, (limit,))
        assert abs(norm - np.sqrt(0.5)) <= 1e-6, (ulps, norm)


def _below_by_floats(top: float, count: int) -> np.float64:
    """上限往下數 ``count`` 個浮點數（不是 count 倍間距：二的冪次處往下的間距只有一半）。"""
    value = np.float64(top)
    for _ in range(count):
        value = np.nextafter(value, -np.inf)
    return value


def test_depth_edge_tolerance_is_four_spacings_fixed() -> None:
    """抓貼邊容差被放寬（#561 差異複查另記 1）：這題的距離是寫死的，不讀產品常數——參照跟產品共用常數時，
    常數改成 16 兩邊一起寬、沒有題紅。契約是「厚度＋空腔 ≥ 上限 − 4·spacing(上限)」：
    D=0.15 時離上限 4 個間距算貼邊、5 與 12 個不算；D=0.125 是二的冪次，往下 5 個浮點數只離 2.5 個間距、仍算貼邊，
    往下 9 個（4.5 個間距）不算。
    """
    for top, inside_floats, outside_floats in ((0.15, (0, 4), (5, 12)), (0.125, (0, 5, 8), (9, 12))):
        limit = descent.DepthLimit(0, 1, top)
        spacing = np.spacing(np.float64(top))
        for count in inside_floats:
            total = _below_by_floats(top, count)
            assert top - total <= 4.0 * spacing
            # 厚度 0、空腔就是和：加法不捨入，量的就是這個距離。
            assert descent.on_depth_edge(np.asarray([np.float64(0.0), total]), limit), (top, count)
        for count in outside_floats:
            total = _below_by_floats(top, count)
            assert top - total > 4.0 * spacing
            assert not descent.on_depth_edge(np.asarray([np.float64(0.0), total]), limit), (top, count)


# ---- 合成目標（父行程單精度） ----

def _aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def test_armijo_backtracks_when_first_trial_only_slightly_decreases() -> None:
    """抓拿掉充分下降項（只要值有降就收）：一維二次式 f=a/2·x²，a 取成第一個試步 initial_step 讓值只降一點點、
    落在 Armijo 線之上；正確實作要回溯一次、收 initial_step×backtrack_ratio。

    u=a·α：試步後 f 乘 (1−u)²，Armijo 線是 f·(1−2c·u)；u 取 2−c 時 (1−u)² 小於 1、但大於 1−2c·u。
    """
    settings = _settings().descent
    curvature = (2.0 - settings.armijo_constant) / settings.initial_step

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = 0.5 * curvature * jnp.sum(theta * theta)
        return value, _aux(value)

    start = np.asarray([1.0], dtype=np.float32)
    bounds = (np.asarray([-10.0]), np.asarray([10.0]))
    first_trial = start - np.float32(settings.initial_step) * np.float32(curvature) * start
    assert float(objective(jnp.asarray(first_trial))[0]) < float(objective(jnp.asarray(start))[0])
    result = descent.projected_descent(objective, start, bounds, settings, limits=())
    expected_step = settings.initial_step * settings.backtrack_ratio
    assert result.steps[1].step_size == expected_step
    expected_theta = jnp.clip(jnp.asarray(start) - jnp.asarray(expected_step, dtype=jnp.float32)
                              * jax.grad(lambda x: objective(x)[0])(jnp.asarray(start)), -10.0, 10.0)
    # 值與 θ 是單精度一兩次運算的結果；編譯與未編譯可能差末位，容許幾個單精度間距，不放寬步長那一條。
    expected_value = np.float32(objective(expected_theta)[0])
    assert abs(result.steps[1].value - float(expected_value)) <= 4 * float(np.spacing(expected_value))
    assert np.allclose(result.steps[1].theta, np.asarray(expected_theta), rtol=0.0,
                       atol=4 * float(np.spacing(np.float32(settings.initial_step))))


def test_retune_from_non_descending_start_takes_zero_steps() -> None:
    """抓重調硬湊步數或把失敗的步走掉：起點沿投影方向任何不低於步長下限的步都不滿足 Armijo，
    要 0 步、θ 逐位不變、仍可行、原因是「步長到下限」、最後試的步長低於下限。"""
    settings = _settings()
    surfaces = (("a", "glass_wool_48k_50mm_gap50"), ("b", None), ("c", "glass_wool_48k_50mm_gap100"))
    designs = surface_design.designs_from_presets(surfaces, settings, _presets())
    start = descent.snap_to_specs(descent.baseline_theta(designs).astype(np.float32), designs).theta
    anchor = jnp.asarray(start)
    # 一次項給每格梯度 1（往空腔變淺、在盒內），二次項的曲率大到任何 α ≥ 步長下限都讓值上升。
    curvature = 1.0 / (settings.descent.min_step * settings.descent.backtrack_ratio ** 4)

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta - anchor
        value = jnp.sum(shift) + curvature * jnp.sum(shift * shift)
        return value, _aux(value)

    result = descent.retune_cavities(objective, start, designs, settings)
    assert result.stop_reason == descent.STOP_STEP
    assert result.steps[-1].step == 0 and result.final_trial_step < settings.descent.min_step
    assert result.theta.tobytes() == np.asarray(start).tobytes()
    assert descent.is_feasible(result.theta, designs)


# ---- 取規格（父行程直接跑） ----

def _theta_for(designs: tuple[surface_design.SurfaceDesign, ...], values: dict[str, float]) -> NDArray[np.float64]:
    base = np.asarray(descent.baseline_theta(designs), dtype=np.float64)
    for index, name in enumerate(descent.design_names(designs)):
        if name in values:
            base[index] = values[name]
    return base


def test_snap_nearest_thickness() -> None:
    """抓取最近取錯方向：0.071 → 0.050、0.080 → 0.100；空腔維持連續、沒被擋的面不記被擋。"""
    designs = _designs(DESCENT_CASE)
    for thickness, expected in ((0.071, 0.050), (0.080, 0.100)):
        theta = _theta_for(designs, {"floor.layer1.thickness_m": thickness, "floor.layer2.thickness_m": 0.033})
        snapped = descent.snap_to_specs(theta, designs)
        floor = snapped.surfaces[0]
        assert floor.thickness_m == expected and floor.nearest_thickness_m == expected
        assert floor.cavity_m == 0.033 and not floor.blocked_by_total_depth
        assert descent.is_feasible(snapped.theta, designs)


def test_snap_total_depth_clips_cavity_where_independent_rounding_violates() -> None:
    """抓各面各自取最近就交付：厚度 0.18 取最近是 0.200，配空腔 0.160 超過上限 0.300；取規格要切空腔並記下被擋。"""
    designs = _designs(DESCENT_CASE)
    theta = _theta_for(designs, {"floor.layer1.thickness_m": 0.18, "floor.layer2.thickness_m": 0.160})
    independent = theta.copy()
    independent[0] = 0.200
    assert not descent.is_feasible(independent, designs)
    snapped = descent.snap_to_specs(theta, designs)
    assert descent.is_feasible(snapped.theta, designs)
    floor = snapped.surfaces[0]
    assert floor.thickness_m == 0.200 and floor.cavity_clipped and not floor.thickness_retreated
    assert floor.cavity_m is not None and floor.cavity_m + 0.200 <= 0.300
    assert [choice.surface_id for choice in snapped.surfaces if choice.blocked_by_total_depth] == ["floor"]


def test_snap_retreats_to_thinner_when_cavity_zero_still_exceeds() -> None:
    """抓只切空腔不退厚度：總深度上限收到 0.090，厚度 0.100 連空腔 0 都放不下，要退到 0.050（貼牆面一樣退）。"""
    base = _settings()
    family = base.family[0].model_copy(update={"max_total_depth_m": 0.090})
    settings = base.model_copy(update={"family": (family, *base.family[1:])})
    presets = ("glass_wool_48k_50mm_gap50", None, None, "glass_wool_48k_100mm", None, None)
    designs = surface_design.wall_designs_from_presets(presets, settings, _presets())
    theta = _theta_for(designs, {"floor.layer1.thickness_m": 0.095, "floor.layer2.thickness_m": 0.060,
                                 "xL.layer1.thickness_m": 0.100})
    snapped = descent.snap_to_specs(theta, designs)
    assert descent.is_feasible(snapped.theta, designs)
    floor, x_l = snapped.surfaces[0], snapped.surfaces[3]
    assert floor.nearest_thickness_m == 0.100 and floor.thickness_m == 0.050 and floor.thickness_retreated
    assert floor.cavity_m is not None and floor.cavity_m + 0.050 <= 0.090 and floor.cavity_clipped
    assert x_l.thickness_m == 0.050 and x_l.thickness_retreated and x_l.cavity_m is None


# ---- 帳本 ----


def _reweighted(score: StageOneScoreSettings) -> StageOneScoreSettings:
    """分項權重改了：第一個分項的權重加倍（另一個不動）。"""
    return dataclasses.replace(score, weights=tuple(
        (name, value * 2.0 if index == 0 else value) for index, (name, value) in enumerate(score.weights)))


def _narrowed(score: StageOneScoreSettings, frequencies: Sequence[float]) -> StageOneScoreSettings:
    """計分頻帶改了：下緣移到範圍內頭兩個頻點中間，少掉範圍內第一個頻點。"""
    inside = [value for value in frequencies if score.scored_range_hz[0] <= value <= score.scored_range_hz[1]]
    return dataclasses.replace(score, scored_range_hz=((inside[0] + inside[1]) / 2.0, score.scored_range_hz[1]))


def _nudged(values: NDArray[np.generic]) -> NDArray[np.generic]:
    """改一個元素：整數加 1、浮點加一個 np.spacing；其餘逐位不動、dtype 與形狀不變。"""
    changed = np.array(values, copy=True)
    first = changed.flat[0]
    changed.flat[0] = first + 1 if np.issubdtype(changed.dtype, np.integer) else first + np.spacing(first)
    assert changed.dtype == values.dtype and changed.shape == values.shape and changed.tobytes() != values.tobytes()
    return changed


def test_objective_fingerprint_changes_with_every_field() -> None:
    """抓指紋漏餵某一欄：評分常數逐欄各改一個元素，每改一欄指紋都變、彼此也不同（欄位照 NamedTuple 走，不寫死欄位數）。"""
    constants = gradient_objective_constants(FEM_LANE_FREQUENCIES_HZ, _objective(), _receivers(), 2)
    baseline = ledger.objective_fingerprint(constants)
    seen = {baseline}
    for index, name in enumerate(constants._fields):
        fields: list[NDArray[np.generic]] = list(constants)
        fields[index] = _nudged(fields[index])
        fingerprint = ledger.objective_fingerprint(GradientObjectiveConstants._make(fields))
        assert fingerprint not in seen, name
        seen.add(fingerprint)
    assert ledger.objective_fingerprint(constants) == baseline


def _fingerprint_with(constants: GradientObjectiveConstants, index: int, value: NDArray[np.generic]) -> str:
    fields: list[NDArray[np.generic]] = list(constants)
    fields[index] = value
    return ledger.objective_fingerprint(GradientObjectiveConstants._make(fields))


def test_objective_fingerprint_keeps_scalar_shape() -> None:
    """抓指紋丟掉形狀（#561 審查 P2）：主位索引由純量 () 改成一個元素的 (1,)，位元組相同、分數不同，指紋要不同
    （審查原樣重現）；每一欄各補一個長度 1 的尾軸（純量那幾欄就是 () → (1,)），位元組不變、指紋都要變。"""
    constants = gradient_objective_constants(FEM_LANE_FREQUENCIES_HZ, _objective(), _receivers(), 2)
    baseline = ledger.objective_fingerprint(constants)
    assert constants.primary_index.shape == ()
    assert ledger.objective_fingerprint(constants._replace(primary_index=constants.primary_index.reshape(1))) != baseline
    scalars = [name for name, value in zip(constants._fields, constants, strict=True) if np.asarray(value).ndim == 0]
    assert scalars
    for index, name in enumerate(constants._fields):
        original = np.asarray(constants[index])
        reshaped = original.reshape((*original.shape, 1))
        assert reshaped.tobytes() == original.tobytes() and reshaped.dtype == original.dtype
        assert _fingerprint_with(constants, index, reshaped) != baseline, name


def test_objective_fingerprint_distinguishes_dtype_with_same_bytes() -> None:
    """抓指紋漏餵 dtype：每一欄換成同寬的另一種 dtype 的視圖（float64 ↔ int64），形狀與位元組完全相同，指紋都要變；
    審查舉的例子是計分頻帶權重 float64 視成 int64。"""
    constants = gradient_objective_constants(FEM_LANE_FREQUENCIES_HZ, _objective(), _receivers(), 2)
    baseline = ledger.objective_fingerprint(constants)
    for index, name in enumerate(constants._fields):
        original = np.asarray(constants[index])
        other = np.int64 if original.dtype == np.float64 else np.float64
        viewed = original.view(other)
        assert viewed.tobytes() == original.tobytes() and viewed.shape == original.shape and viewed.dtype != original.dtype
        assert _fingerprint_with(constants, index, viewed) != baseline, name


# ---- 任意面數（不碰替身） ----

@pytest.mark.parametrize("surfaces", (
    (("x0.zone1", "glass_wool_48k_50mm_gap50"), ("x0.zone2", None), ("y0.zone1", "glass_wool_24k_50mm")),
    (("a", "glass_wool_48k_50mm_gap50"), ("b", "glass_wool_48k_100mm"), ("c", None), ("d", "glass_wool_96k_50mm"),
     ("e", "glass_wool_48k_50mm_gap100"), ("f", "glass_wool_48k_50mm"), ("g", "glass_wool_48k_50mm_gap50")),
))
def test_flatten_and_snap_work_for_any_surface_count(surfaces: tuple[tuple[str, str | None], ...]) -> None:
    """抓扁平化或取規格把面數寫死成六：3 面與 7 面的設計照樣列名、切參數、取規格、算重調盒界。"""
    designs = surface_design.designs_from_presets(surfaces, _settings(), _presets())
    names = descent.design_names(designs)
    expected_names = [f"{design.surface_id}.{name}" for design in designs for name in design.variables]
    assert list(names) == expected_names
    lower, upper = descent.design_bounds(designs)
    # 不取中點：48K 厚度與空腔的中點都是 0.075，接錯格也看不出來。
    theta = lower + 0.3 * (upper - lower)
    single = jnp.asarray(theta, dtype=jnp.float32)
    parameters = surface_parameters(designs, single)
    assert [list(item) for item in parameters] == [list(design.variables) for design in designs]
    flattened = [float(item[name]) for design, item in zip(designs, parameters, strict=True) for name in design.variables]
    assert flattened == [float(value) for value in np.asarray(single)]
    snapped = descent.snap_to_specs(theta, designs)
    assert [choice.surface_id for choice in snapped.surfaces] == [surface_id for surface_id, _ in surfaces]
    assert descent.is_feasible(snapped.theta, designs)
    retune_lower, retune_upper = descent.retune_bounds(snapped.theta, designs)
    assert np.all(retune_lower <= snapped.theta) and np.all(snapped.theta <= retune_upper)


# ---- 拒收 ----

def _never_called(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
    raise AssertionError("起點超界要在求值之前就拒收")


def test_rejections() -> None:
    """抓六面不是六個、preset 不認識、不在家族、設計變數名樣板沒有、θ 長度不對、θ 超界、非浮點照樣收。"""
    settings, presets = _settings(), _presets()
    with pytest.raises(ValueError, match="六面"):
        surface_design.wall_designs_from_presets(CASES[DESCENT_CASE][:-1], settings, presets)
    with pytest.raises(ValueError, match="不認識"):
        surface_design.wall_designs_from_presets(("no_such_preset", *CASES[DESCENT_CASE][1:]), settings, presets)
    with pytest.raises(ValueError, match="家族"):
        surface_design.wall_designs_from_presets(("fabric_pet_a_gap100", *CASES[DESCENT_CASE][1:]), settings, presets)
    designs = _designs(DESCENT_CASE)
    floor = designs[0]
    with pytest.raises(ValueError, match="樣板沒有"):
        dataclasses.replace(floor, variables=("layer1.thickness_m", "layer3.thickness_m"))
    theta = descent.baseline_theta(designs)
    with pytest.raises(ValueError, match="長度"):
        descent.checked_theta(theta[:-1], designs)
    outside = theta.copy()
    outside[1] = 0.26
    with pytest.raises(ValueError, match="超出盒界"):
        descent.snap_to_specs(outside, designs)
    with pytest.raises(TypeError, match="浮點"):
        descent.checked_theta(np.ones(theta.shape, dtype=np.int64), designs)
    with pytest.raises(ValueError, match="有限"):
        descent.checked_theta(np.full(theta.shape, np.nan), designs)
    with pytest.raises(ValueError, match="盒界"):
        descent.projected_descent(_never_called, outside, descent.design_bounds(designs), settings.descent,
                                          limits=descent.depth_limits(designs))


def test_surface_design_thickness_bounds_must_span_legal_thicknesses() -> None:
    """抓厚度界跟合法厚度脫鉤：下界不是最薄、上界不是最厚，各一組，都要拒收。"""
    floor = _designs(DESCENT_CASE)[0]
    assert floor.legal_thicknesses_m[0] < floor.legal_thicknesses_m[-1]
    for lower, upper in (((floor.legal_thicknesses_m[0] / 2, *floor.lower[1:]), floor.upper),
                         (floor.lower, (floor.legal_thicknesses_m[-1] * 1.5, *floor.upper[1:]))):
        with pytest.raises(ValueError, match="合法厚度"):
            dataclasses.replace(floor, lower=lower, upper=upper)
