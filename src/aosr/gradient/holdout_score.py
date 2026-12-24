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

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.gradient.boundary import scheme_corner_scattering
from aosr.gradient.endpoint_six import CATEGORY_NAMES, ScoringContext, baseline_impedances
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.gradient.six_category_chain import design_scattering, design_scattering_overrides
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_check import HoldoutScore, holdout_status
from aosr.physics.fem_reduced_receipt import ScoreBasis
from aosr.reporting.display import LABELS
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import SixCategoryArrays, six_category_costs

if TYPE_CHECKING:
    from aosr.config.quality_targets import QualityTargets
    from aosr.gradient.surrogate_training import MaterialSet, TrainingSets

# category_weights 的順序是（音色、聆聽、反射、殘響、匹配、低頻）；跟聲壓有關的是這四格。
_PRESSURE_CATEGORIES = (0, 1, 4, 5)
PURPOSE_SETTINGS_PREFIX: Final = "purpose-settings-v1:"
_SCORE_CLOSURE_ENTRIES: Final[tuple[str, ...]] = (
    "aosr.gradient.holdout_score",
    "aosr.gradient.surrogate_training",
    "aosr.gradient.surrogate_build",
)


def failed_category_names(categories: Sequence[str]) -> tuple[str, ...]:
    """給結果頁用的白話類名，沿用 CATEGORY_NAMES 對應的產品顯示文字，網頁不必印類別鍵。"""
    return tuple(LABELS[name] for name in categories)


def _failed(values: NDArray[np.float64]) -> tuple[str, ...]:
    return tuple(CATEGORY_NAMES[index] for index, value in zip(_PRESSURE_CATEGORIES, values, strict=True)
                 if not np.all(np.isfinite(value)))


def _probe_terms(terms: Callable[..., jax.Array], impedances: tuple[jax.Array, ...], pressures: jax.Array,
                 flags: jax.Array, *extra: jax.Array) -> NDArray[np.float64]:
    """固定全 1 的有限非零複數聲壓，形狀照原聲壓；同材料、同常數重算，排除聲壓造成失效。

    1 是合成輸入的選擇，並非精度尺或門檻。另跑探針，例外時無法證明材料路徑失效，不能略過。
    """
    return np.asarray(terms(*impedances, jnp.ones_like(pressures[:1]), flags, *extra)[0], dtype=np.float64)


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
    return jnp.stack((costs.timbre_cost, costs.listening_cost, costs.matching_cost, costs.low_frequency_cost))


def purpose_settings_digest(registry: QualityTargets, purpose: str) -> str:
    """收據綁的設定摘要（#1628）：這個用途整節（六類目標、資格、低頻衰減、權重）加搜尋目標指紋（第一階段那一段走它）。

    搜尋目標指紋只收六類前綴那幾格，殘響資格與低頻衰減參考改了它不變；收據改綁整節，改任一格都要重驗。第一階段那一段
    由搜尋目標指紋整段收：三項低頻尺第三階段也讀了（#2142，Florian 2026-12-24），改那把尺收據就不算數。
    開頭那個代號跟舊收據記的（只有搜尋目標指紋）不同，舊收據一律對不上、照「要重驗」拒收，不會被當成已經綁好。
    """
    from aosr.scoring.gradient_objective_settings import gradient_objective_settings

    content = json.dumps({"search_objective": gradient_objective_settings(registry, purpose).fingerprint,
                          "purpose": registry.purpose(purpose).canonical()},
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"{PURPOSE_SETTINGS_PREFIX}{hashlib.sha256(content.encode('utf-8')).hexdigest()}"


def score_basis(purpose: str, *, package_root: Path | None = None) -> ScoreBasis:
    """這個用途現在的完整評分身分：用途與六類權重、這個用途整節設定的摘要（#1628）、以及留出評分閉包公式摘要（#1603、#1841）；
    寫進驗證收據、准用時再算一次比，用途、權重、任一格設定或評分公式換了，舊收據記的分數就不算數。"""
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting.closure_code import scan_import_closure_code
    from aosr.reporting.import_closure import feed_segment
    from aosr.scoring.ranking import read_ranking_rules

    registry = load_quality_targets(config_path("quality_targets.toml"))
    weights = read_ranking_rules(registry, purpose).category_weights
    root = package_root if package_root is not None else Path(__file__).resolve().parents[1]
    dumps: dict[str, str] = {}
    for entry in _SCORE_CLOSURE_ENTRIES:
        _, entry_dumps = scan_import_closure_code(root, entry)
        dumps.update(entry_dumps)
    digest = hashlib.sha256()
    for name in sorted(dumps):
        feed_segment(digest, name.encode(), dumps[name].encode("utf-8"))
    return ScoreBasis(
        purpose,
        tuple(float(weights[name]) for name in CATEGORY_NAMES),
        objective_fingerprint=purpose_settings_digest(registry, purpose),
        formula_digest=f"holdout-score-v2:{digest.hexdigest()}",
    )


def holdout_set_score_records(
    context: ScoringContext, model: ReducedModel, sets: TrainingSets, holdout_sets: Sequence[MaterialSet],
    full: NDArray[np.complex128], reduced: NDArray[np.complex128],
) -> tuple[HoldoutScore, ...]:
    """由留出材料群組組出評分設計後計算分數誤差紀錄（#1841），讓分數計算與材料散射組裝共用同一個閉包入口。"""
    designs = [sets.scoring_designs(item) for item in holdout_sets]
    return holdout_score_records(context, model, designs, full, reduced)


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

    # 兩份聲壓（完整解、替身）沿第一軸一起算：跟聲壓無關的幾何、反射路徑只算一次；同一份散射常數形狀整次建模只編譯一次。
    def pair(z_fem: jax.Array, z_normal: jax.Array, z_early: jax.Array, z_paris: jax.Array, pressures: jax.Array,
             flags: jax.Array) -> jax.Array:
        return _pressure_terms(six_category_costs(c, z_fem, z_normal, z_early, z_paris, pressures, flags))

    def pair_with_scattering(z_fem: jax.Array, z_normal: jax.Array, z_early: jax.Array, z_paris: jax.Array,
                             pressures: jax.Array, flags: jax.Array, scattering_by_patch: jax.Array) -> jax.Array:
        return _pressure_terms(six_category_costs(
            c._replace(scattering_by_patch=cast("NDArray[np.float64]", scattering_by_patch)),
            z_fem, z_normal, z_early, z_paris, pressures, flags,
        ))

    terms: Callable[..., jax.Array] = jax.jit(jax.vmap(pair, in_axes=(None, None, None, None, 0, None)))
    dynamic_terms: dict[tuple[int, ...], Callable[..., jax.Array]] = {}
    cpu = jax.local_devices(backend="cpu")[0]
    records: list[HoldoutScore] = []
    for designs, full_pressure, reduced_pressure in zip(holdouts, full, reduced, strict=True):
        frozen = tuple(designs)
        changed = design_scattering_overrides(frozen)
        corners = scheme_corner_scattering(context.scheme) if changed else None
        c_set = c if corners is None else design_scattering(
            frozen, c, scattering_by_wall=context.scheme.scene.scattering_by_wall, corner_walls=corners.walls,
            inherited_corners=corners.inherited)
        impedances, flags = baseline_impedances(frozen, c_set, model=model)
        z = tuple(jax.device_put(jnp.asarray(item, dtype=jnp.complex128), device=cpu) for item in impedances)
        both = np.stack((full_pressure, reduced_pressure)).transpose(0, 2, 3, 1)
        p = jax.device_put(jnp.asarray(both, dtype=jnp.complex128), device=cpu)
        cpu_flags = jax.device_put(flags, device=cpu)
        extra: tuple[jax.Array, ...] = ()
        runner: Callable[..., jax.Array]
        if c_set is c:
            runner = terms
        else:
            scattering_arr = jax.device_put(jnp.asarray(c_set.scattering_by_patch, dtype=jnp.float64), device=cpu)
            shape = tuple(int(dim) for dim in scattering_arr.shape)
            if shape not in dynamic_terms:
                dynamic_terms[shape] = jax.jit(
                    jax.vmap(pair_with_scattering, in_axes=(None, None, None, None, 0, None, None))
                )
            runner = dynamic_terms[shape]
            extra = (scattering_arr,)
        values = np.asarray(runner(*z, p, cpu_flags, *extra), dtype=np.float64)
        probe = None
        if _failed(values[0]):
            try:
                probe = _failed(_probe_terms(runner, z, p, cpu_flags, *extra))
            except Exception:
                # 例外不是非有限類別的證據；不以探針故障換取略過資格。
                probe = None
        records.append(_score_record(values, weights, probe))
    return tuple(records)
