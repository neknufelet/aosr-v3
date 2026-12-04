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
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.gradient.endpoint_six import CATEGORY_NAMES, ScoringContext, baseline_impedances
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_receipt import ScoreBasis
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import SixCategoryArrays, six_category_costs

# category_weights 的順序是（音色、聆聽、反射、殘響、匹配、低頻）；跟聲壓有關的是這四格。
_PRESSURE_CATEGORIES = (0, 1, 4, 5)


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
    """每一組留出材料一格：跟聲壓有關的幾類，完整解聲壓與替身聲壓加權合分的差（模組說明）。``holdouts`` 是每一組的
    六面（或面片）設計，每一片都是保留那一組材料、沒有變數（:meth:`~aosr.gradient.surrogate_training.TrainingSets.scoring_designs`）；
    ``full``、``reduced`` 是留出驗證報告那兩份聲壓（組、頻點、喇叭、座位）。任一邊有一類算不出有限數，那一組記無限大（判不過）。"""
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
    errors: list[float] = []
    for designs, full_pressure, reduced_pressure in zip(holdouts, full, reduced, strict=True):
        impedances, flags = baseline_impedances(tuple(designs), c, model=model)
        z = tuple(jax.device_put(jnp.asarray(item, dtype=jnp.complex128), device=cpu) for item in impedances)
        both = np.stack((full_pressure, reduced_pressure)).transpose(0, 2, 3, 1)
        p = jax.device_put(jnp.asarray(both, dtype=jnp.complex128), device=cpu)
        values = np.asarray(terms(*z, p, jax.device_put(flags, device=cpu)), dtype=np.float64)
        difference = abs(float(np.sum(weights * (values[0] - values[1]))))
        errors.append(difference if math.isfinite(difference) else math.inf)
    return tuple(errors)
