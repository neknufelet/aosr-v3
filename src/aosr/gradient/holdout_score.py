"""留出材料的分數誤差：同一組留出材料，替身聲壓與完整解聲壓各算一次搜尋目標，差多少（#1603）。

老闆 2026-12-03 拍板：替身准不准用，逐頻 dB 那把尺換成這個分數誤差（尺 ``fem_reduced_holdout_score`` 住精度契約登記簿），
帶能量那把照守。道理寫在決策紙：換樣板與候選確認要好過 ``improvement_threshold`` 才換；每個候選的分數誤差都不超過門檻的
一半時，兩個候選的差最多被算錯一個門檻，替身不會讓搜尋換到真的比較差的方案。

分數是搜尋那條目標（六類代價的 ``objective_total``，候選確認比的就是它），評分常數跟終點同一支 :func:`scoring_context` 建。
同一組留出材料、同一份四路阻抗與評分常數，兩邊只差有限元素那一路的聲壓（替身或完整解），所以差裡只有替身誤差；
阻抗照產品材料入口從那一組材料本身求（:func:`~aosr.gradient.endpoint_six.baseline_impedances`），散射照方案場景。
評分固定中央處理器雙精度。

只比跟聲壓有關的幾類：音色、聆聽、匹配三類（拼接能量裡有有限元素那一段）與低頻目標，照 ``category_weights`` 加權相減。
反射與殘響兩類只吃阻抗與幾何，兩邊同一個值、相減恆為零；兩邊合分都有限時，這樣算出來的就是 ``|J(完整解) − J(替身)|``。
不把它們放進來，是因為某間房反射類估不出（合分 NaN）時，再準的替身也會被判成算不出。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.gradient.endpoint_six import CATEGORY_NAMES, ScoringContext, baseline_impedances
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_check import HoldoutScore, holdout_status
from aosr.physics.fem_reduced_receipt import ScoreBasis
from aosr.reporting.display import LABELS
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import SixCategoryArrays, six_category_costs

# category_weights 的順序是（音色、聆聽、反射、殘響、匹配、低頻）；跟聲壓有關的是這四格。
_PRESSURE_CATEGORIES = (0, 1, 4, 5)


def failed_category_names(categories: Sequence[str]) -> tuple[str, ...]:
    """給結果頁用的白話類名，沿用 CATEGORY_NAMES 對應的產品顯示文字，網頁不必印類別鍵。"""
    return tuple(LABELS[name] for name in categories)


def _failed(values: NDArray[np.float64]) -> tuple[str, ...]:
    return tuple(CATEGORY_NAMES[index] for index, value in zip(_PRESSURE_CATEGORIES, values, strict=True)
                 if not np.all(np.isfinite(value)))


def _probe_terms(terms: Callable[..., jax.Array], impedances: tuple[jax.Array, ...], pressures: jax.Array,
                 flags: jax.Array) -> NDArray[np.float64]:
    """固定全 1 的有限非零複數聲壓，形狀照原聲壓；同材料、同常數重算，排除聲壓造成失效。

    1 是合成輸入的選擇，並非精度尺或門檻。另跑探針，例外時無法證明材料路徑失效，不能略過。
    """
    return np.asarray(terms(*impedances, jnp.ones_like(pressures[:1]), flags)[0], dtype=np.float64)


def _score_record(values: NDArray[np.float64], weights: NDArray[np.float64], probe: tuple[str, ...] | None) -> HoldoutScore:
    full, reduced = _failed(values[0]), _failed(values[1])
    status = holdout_status(full, reduced, probe)
    difference = abs(float(np.sum(weights * (values[0] - values[1])))) if status == "算得出" else math.inf
    if not math.isfinite(difference):
        difference = math.inf
        if status == "算得出":
            status = "判不過"
    # 逐組原因只供收據留證；畫面與命令列用 surrogate_files 的統一組句，不直接顯示這一格。
    reason = ("材料或房間幾何那一路算不出（" + "、".join(failed_category_names(full)) + "）" if status == "略過" else None)
    return HoldoutScore(status, difference, full, reduced, probe, reason)


def _pressure_terms(costs: SixCategoryArrays) -> jax.Array:
    return jnp.stack((costs.timbre_cost, costs.listening_cost, costs.matching_cost, costs.low_frequency_objective))


def score_basis(purpose: str) -> ScoreBasis:
    """這個用途現在的六類權重（照 ``CATEGORY_NAMES`` 的序，跟評分常數 ``category_weights`` 同一份登記簿、同一個序）；
    寫進驗證收據、准用時再算一次比，用途或權重換了，收據記的分數就不算數。"""
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.scoring.ranking import read_ranking_rules

    weights = read_ranking_rules(load_quality_targets(config_path("quality_targets.toml")), purpose).category_weights
    return ScoreBasis(purpose, tuple(float(weights[name]) for name in CATEGORY_NAMES))


def holdout_score_errors(context: ScoringContext, model: ReducedModel, holdouts: Sequence[Sequence[SurfaceDesign]],
                         full: NDArray[np.complex128], reduced: NDArray[np.complex128]) -> tuple[float, ...]:
    """舊差值入口：非有限組仍回 inf；新准用流程要拿 :func:`holdout_score_records` 的完整證據才可略過。"""
    return tuple(row.error for row in holdout_score_records(context, model, holdouts, full, reduced))


def holdout_score_records(context: ScoringContext, model: ReducedModel, holdouts: Sequence[Sequence[SurfaceDesign]],
                          full: NDArray[np.complex128], reduced: NDArray[np.complex128]) -> tuple[HoldoutScore, ...]:
    """每組一筆三態紀錄；聲壓形狀為（組、頻點、喇叭、座位），材料、四路阻抗與評分常數在兩側及探針間完全共用。"""
    configure_calculation_jax()
    if full.shape != reduced.shape or full.ndim != 4 or full.shape[0] != len(holdouts):
        raise ValueError(f"留出聲壓的形狀 {full.shape}／{reduced.shape} 跟 {len(holdouts)} 組留出材料對不上")
    c = context.constants
    for designs in holdouts:
        if tuple(design.surface_id for design in designs) != tuple(str(item) for item in c.patch_ids):
            raise ValueError("留出材料的面片順序跟評分常數的面片清單不同，阻抗會對錯面")
    weights = np.asarray([float(c.category_weights[index]) for index in _PRESSURE_CATEGORIES])

    # 兩份聲壓（完整解、替身）沿第一軸一起算：跟聲壓無關的幾何、反射路徑只算一次；同一份常數整次建模只編譯一次。
    def pair(z_fem: jax.Array, z_normal: jax.Array, z_early: jax.Array, z_paris: jax.Array, pressures: jax.Array,
             flags: jax.Array) -> jax.Array:
        return _pressure_terms(six_category_costs(c, z_fem, z_normal, z_early, z_paris, pressures, flags))

    terms = jax.jit(jax.vmap(pair, in_axes=(None, None, None, None, 0, None)))
    cpu = jax.local_devices(backend="cpu")[0]
    records: list[HoldoutScore] = []
    for designs, full_pressure, reduced_pressure in zip(holdouts, full, reduced, strict=True):
        impedances, flags = baseline_impedances(tuple(designs), c, model=model)
        z = tuple(jax.device_put(jnp.asarray(item, dtype=jnp.complex128), device=cpu) for item in impedances)
        both = np.stack((full_pressure, reduced_pressure)).transpose(0, 2, 3, 1)
        p = jax.device_put(jnp.asarray(both, dtype=jnp.complex128), device=cpu)
        cpu_flags = jax.device_put(flags, device=cpu)
        values = np.asarray(terms(*z, p, cpu_flags), dtype=np.float64)
        probe = None
        if _failed(values[0]):
            try:
                probe = _failed(_probe_terms(terms, z, p, cpu_flags))
            except Exception:
                # 例外不是非有限類別的證據；不以探針故障換取略過資格。
                probe = None
        records.append(_score_record(values, weights, probe))
    return tuple(records)
