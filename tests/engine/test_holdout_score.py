"""留出材料的分數誤差與分數尺（#1603，老闆 2026-12-03 拍板：逐頻 dB 那把換成分數誤差，帶能量照守）。

分數尺的判法（:func:`scored_within_contract`）只從登記簿讀尺；分數誤差本身（:func:`holdout_score_errors`）在雙精度冷行程裡
用真的六類評分常數算：同一份聲壓差是零、聲壓差越大分數差越大、算不出有限數的那一組記無限大。
"""
from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aosr.gradient import run
from aosr.physics.fem_reduced_check import scored_within_contract
from aosr.physics.fem_reduced_receipt import Ruler
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value
from tests.engine.test_material_gradient_cli import _env

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aosr.reporting.scheme import Scheme

    from aosr.gradient.endpoint_six import ScoringContext
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.physics.fem_reduced import ReducedModel

SCORE_NAME = "fem_reduced_holdout_score"
SCORE = contract_value(SCORE_NAME)
BAND = contract_value("fem_reduced_holdout_band_db")
SEATS = ("main", "left", "right")
HOLDOUTS = 4


def test_score_ruler_mutant_beyond_tolerance_is_red() -> None:
    """分數那把尺：每組推到 (1−δ)·尺判綠，任一組推到 (1+δ)·尺判紅；算不出有限數、一組都沒有也紅。帶能量照守：任一座位
    推過尺一樣紅。逐頻 dB 差不在判法裡（分數尺之後只報不判）。尺只從登記簿讀，產品讀到的也是同一個值。"""
    assert run.holdout_rulers().score == Ruler(SCORE_NAME, SCORE)
    inside = [(1.0 - MUTANT_MARGIN) * SCORE] * HOLDOUTS
    band = {seat: (1.0 - MUTANT_MARGIN) * BAND for seat in SEATS}
    assert scored_within_contract(band, inside, band_db=BAND, score=SCORE)
    for index in range(HOLDOUTS):
        outside = [*inside[:index], (1.0 + MUTANT_MARGIN) * SCORE, *inside[index + 1:]]
        assert not scored_within_contract(band, outside, band_db=BAND, score=SCORE)
        for bad in (math.nan, math.inf):
            assert not scored_within_contract(band, [*inside[:index], bad, *inside[index + 1:]], band_db=BAND, score=SCORE)
    assert not scored_within_contract(band, [], band_db=BAND, score=SCORE)
    for seat in SEATS:
        assert not scored_within_contract({**band, seat: (1.0 + MUTANT_MARGIN) * BAND}, inside, band_db=BAND, score=SCORE)
        assert not scored_within_contract({**band, seat: math.nan}, inside, band_db=BAND, score=SCORE)


def _objective_totals(context: ScoringContext, model: ReducedModel, designs: Sequence[SurfaceDesign],
                      pressure: NDArray[np.complex128]) -> float:
    """搜尋那條合分 ``objective_total`` 直接算一次：兩邊都有限時，分數誤差要等於它的差（反射、殘響兩類相減為零）。"""
    import jax.numpy as jnp
    from aosr.gradient.endpoint_six import baseline_impedances
    from aosr.scoring.six_category_jax import six_category_costs

    c = context.constants
    impedances, flags = baseline_impedances(tuple(designs), c, model=model)
    z = [jnp.asarray(item, dtype=jnp.complex128) for item in impedances]
    p = jnp.asarray(pressure.transpose(1, 2, 0), dtype=jnp.complex128)
    return float(six_category_costs(c, z[0], z[1], z[2], z[3], p, flags).objective_total)


def _tall_small_scheme() -> Scheme:
    """端點探針那間小分區房（2.25×1.75×1.3 m）只把高度拉到 2.6 m、x0 分區跟著拉高，其餘一格不動。

    #1468 產品反射窗改 20 ms 後，1.3 m 高的箱子補到支援上限第 8 階仍證明不了窗外完整，反射類不可估、
    合分變 nan（這一題要的是有限的合分）。加高到 2.6 m：主位與六個周圍點、兩支喇叭共 14 對都在第 7 階
    就證明完整（正式補算一次性量過；2.0 m 還有 8 對證明不了）。端點探針自己那間不動。
    """
    from aosr.geometry.shoebox import Room
    from aosr.physics.report_surfaces import RectangleZone
    from aosr.reporting.scheme import Scheme
    from tests.engine._six_category_endpoint_probe import _small_scheme

    base = _small_scheme()
    scene = base.scene
    height = 2.0 * scene.room_m.Lz
    zones = {name: tuple(zone.model_copy(update={"v_m": tuple(2.0 * value for value in zone.v_m)})
                         if isinstance(zone, RectangleZone) and name != "floor" and name != "ceiling" else zone
                         for zone in rows)
             for name, rows in (scene.surface_zones_by_wall or {}).items()}
    return Scheme.model_validate(base.model_copy(update={"scene": scene.model_copy(update={
        "room_m": Room(scene.room_m.Lx, scene.room_m.Ly, height), "surface_zones_by_wall": zones})}).model_dump())


def _score_check() -> None:
    """雙精度冷行程：小方案的真六類常數、一階替身（只供常數查身分與軸）、方案原牆的材料；合成兩組聲壓比分數。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gradient.holdout_score import holdout_score_errors, score_basis
    from tests.engine.test_endpoint_input_guards import _context, _model
    from tests.engine.test_material_gradient_mount import _project

    scheme = _tall_small_scheme()
    model = _model(scheme)
    context = _context(scheme, model)
    kept = run.scene_wall_materials(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                    directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    designs = run.designs_for((None,) * len(model.patch_keys),
                              load_material_gradient_settings(config_path("material_gradient.toml")), kept=kept)
    rng = np.random.default_rng(1603)
    shape = (2, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
    full = rng.uniform(0.05, 0.2, shape) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
    holdouts = [designs, designs]
    assert holdout_score_errors(context, model, holdouts, full, full.copy()) == (0.0, 0.0)
    small = holdout_score_errors(context, model, holdouts, full, full * 10.0 ** (rng.uniform(-0.1, 0.1, shape) / 20.0))
    large_pressure = full * 10.0 ** (rng.uniform(-2.0, 2.0, shape) / 20.0)
    large = holdout_score_errors(context, model, holdouts, full, large_pressure)
    assert all(math.isfinite(value) and value > 0.0 for value in (*small, *large)), (small, large)
    assert max(small) < min(large), (small, large)
    totals = [_objective_totals(context, model, designs, pressure) for pressure in (full[0], large_pressure[0])]
    assert all(math.isfinite(value) for value in totals), totals
    assert math.isclose(large[0], abs(totals[0] - totals[1]), rel_tol=1e-9, abs_tol=1e-12), (large, totals)
    broken = full.copy()
    broken[1, 0, 0, 0] = np.nan
    assert holdout_score_errors(context, model, holdouts, full, broken) == (0.0, math.inf)
    assert holdout_score_errors(context, model, holdouts, broken, full) == (0.0, math.inf)
    # 收據記的權重（照類名序從登記簿讀）要逐位等於評分常數算分數用的那一份。
    assert score_basis(_project().purpose).category_weights == tuple(float(value) for value in context.constants.category_weights)
    with pytest.raises(ValueError, match="面片順序"):
        holdout_score_errors(context, model, [designs[::-1], designs], full, full)
    with pytest.raises(ValueError, match="對不上"):
        holdout_score_errors(context, model, [designs], full, full)


def test_holdout_score_is_zero_for_the_same_pressure_and_grows_with_the_error(tmp_path: Path) -> None:
    """抓分數誤差算錯邊（同一份聲壓不是零）、對聲壓差不敏感、或算不出的那一組被當成零（會讓壞替身過尺）。"""
    source = "from tests.engine.test_holdout_score import _score_check; _score_check()"
    done = subprocess.run([sys.executable, "-c", source], cwd=tmp_path, env=_env(tmp_path),
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
