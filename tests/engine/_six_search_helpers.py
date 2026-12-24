"""低頻演算法控制題的六類帳本外殼；不冒充物理六類答案。

舊控制題維持原來的純量與梯度：低頻那一類放合成的低頻目標，三軸那三格借來放它的三個分項（主位起伏、座位穩健性、代理），
三軸權重就是那三項的權重，加起來剛好是合成目標；另外五類是合成值。
物理六類接線由 test_six_category_search 與 test_six_category_chain 的獨立答案守。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gradient.material_gradient import COMPONENT_NAMES, SurfaceDesign
from aosr.gradient.material_gradient_ledger import MaterialGradientHeader
from aosr.physics.fem_reduced import ReducedModel

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.six_category_chain import SixCategoryChainAux
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays, GradientObjectiveConstants
from aosr.scoring.ranking import read_ranking_rules
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants
from tests.engine._six_category_jax_cases import NAMES


OLD_LOW_NAMES = ("own_line_ripple_rms_db", "seat_robustness_rms_db", "big_peak_proxy_db")


@cache
def weights() -> tuple[float, ...]:
    values = read_ranking_rules(load_quality_targets(config_path('quality_targets.toml')),
                                'dedicated_two_channel_listening_room').category_weights
    return tuple(values[name] for name in NAMES)


def ledger_constants(low: GradientObjectiveConstants) -> SixCategoryConstants:
    values = {name: np.asarray(0.) for name in SixCategoryConstants._fields}
    # 合成題的低頻常數不是三項低頻尺：整份攤平放進直線權重那一欄，換任一個數標頭指紋照樣會變。
    values['low_line_weights'] = np.concatenate([np.asarray(value, dtype=np.float64).ravel() for value in low])
    values['low_axis_weights'] = np.append(low.component_weights / low.worse_references, low.proxy_weight / low.proxy_worse_reference)
    values['category_weights'] = np.asarray(weights())
    # 長方體沒有斜牆：斜牆那幾欄照正式長方體常數給空陣列（指紋不餵空欄，帳本標頭跟加欄之前一樣）。
    values.update(fixed_patch_ids=np.zeros(0, dtype=np.str_), fixed_normal=np.zeros((0, 0), dtype=np.complex128),
                  fixed_late_alpha=np.zeros((0, 0)), fixed_scattering_source=np.zeros(0, dtype=np.int64),
                  fixed_angle_offsets=np.zeros(0, dtype=np.int64), fixed_angles_deg=np.zeros(0), fixed_cosines=np.zeros(0),
                  fixed_early=np.zeros((0, 0), dtype=np.complex128))
    return SixCategoryConstants(**values)


def six_aux(value: jax.Array, low: GradientObjectiveArrays) -> SixCategoryChainAux:
    zero, valid = jnp.zeros_like(value), jnp.asarray(True)
    first = value - weights()[-1] * low.objective_total
    axes = jnp.stack((low.mean_own_line_ripple_rms_db, low.mean_seat_robustness_rms_db, low.big_peak_proxy_db))
    categories = SixCategoryArrays(first, zero, zero, zero, zero, low.objective_total,
        valid, valid, valid, valid, valid, valid, axes, value, value,
        jnp.asarray(1), jnp.asarray(1), zero, jnp.asarray(False), jnp.asarray(False))
    return SixCategoryChainAux(categories, value, value)


def six_objective(objective: Callable[[jax.Array], tuple[jax.Array, GradientObjectiveArrays]]
                  ) -> Callable[[jax.Array], tuple[jax.Array, SixCategoryChainAux]]:
    def wrapped(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        value, low = objective(theta)
        return value, six_aux(value, low)
    return wrapped


def six_header_for(model: ReducedModel, designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings, *,
                   objective_constants: GradientObjectiveConstants) -> MaterialGradientHeader:
    from aosr.gradient.material_gradient_ledger import header_for

    return header_for(model, designs, settings, objective_constants=ledger_constants(objective_constants))


def expand_components(value: float, screening: float, low: tuple[float, ...]) -> tuple[float, ...]:
    """把合成題的一個值裝進六類外殼：三軸那三格放 ``low``（照標頭權重加起來就是這個值），低頻那一類是 ``screening``。
    合成題的低頻目標就是整個值，所以兩個數要相同；差的那一份記在音色那一類。"""
    assert screening == value
    return (*low, value - weights()[-1] * value, 0., 0., 0., 0., screening, value, value)


def old_low_components(components: dict[str, object] | list[object]) -> dict[str, object] | list[object]:
    """六類外殼的分項換回換尺之前那三格（合成題的三軸就是那三項）；字典連欄名一起換。"""
    if isinstance(components, list):
        return components[:3]
    return dict(zip(OLD_LOW_NAMES, (components[name] for name in COMPONENT_NAMES[:3]), strict=True))


def old_screening(components: dict[str, object] | list[object], low: GradientObjectiveConstants) -> float:
    """換尺之前的舊合分：兩個低頻分項照權重相加，不含代理（照目標同一個次序）。"""
    values = list(components.values()) if isinstance(components, dict) else components
    total = 0.0
    for weight, value, reference in zip(low.component_weights, values[:2], low.worse_references, strict=True):
        assert isinstance(value, float)
        total += float(weight) * (value / float(reference))
    return total
