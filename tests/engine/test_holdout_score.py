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
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from aosr.gradient import run
from aosr.physics.fem_reduced_check import scored_within_contract
from aosr.physics.fem_reduced_receipt import Ruler
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value
from tests.engine.test_material_gradient_cli import _env

if TYPE_CHECKING:
    from numpy.typing import NDArray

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


def _score_check() -> None:
    """雙精度冷行程：小方案的真六類常數、一階替身（只供常數查身分與軸）、方案原牆的材料；合成兩組聲壓比分數。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gradient.holdout_score import holdout_score_errors, score_basis
    from tests.engine._six_category_endpoint_probe import _small_scheme
    from tests.engine.test_endpoint_input_guards import _context, _model
    from tests.engine.test_material_gradient_mount import _project

    scheme = _small_scheme()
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


def _synthetic_records(monkeypatch: pytest.MonkeyPatch, full_bad: tuple[int, ...], reduced_bad: tuple[int, ...],
                       probe_bad: tuple[int, ...], *, probe_raises: bool = False) -> tuple[object, ...]:
    """只替換六類評分結果；仍走正式批次聲壓、同材料探針與逐組判定。2／3 是兩側聲壓，1 是探針。"""
    import jax
    import jax.numpy as jnp
    from aosr.gradient import holdout_score as hs
    from aosr.scoring.six_category_jax import SixCategoryArrays

    def costs(*args: object) -> SixCategoryArrays:
        pressure = cast(jax.Array, args[-2])
        marker = pressure[0, 0, 0].real
        vectors = [jnp.asarray([math.nan if index in bad else 0.0 for index in range(4)])
                   for bad in (full_bad, reduced_bad, probe_bad)]
        values = jnp.where(marker == 2, vectors[0], jnp.where(marker == 3, vectors[1], vectors[2]))
        fields = {name: jnp.asarray(0.0) for name in SixCategoryArrays._fields}
        fields.update(zip(("timbre_cost", "listening_cost", "matching_cost", "low_frequency_objective"), values, strict=True))
        return SixCategoryArrays(**fields)

    def broken_probe(*args: object, **kwargs: object) -> object:
        raise ValueError("合成探針例外")

    monkeypatch.setattr(hs, "six_category_costs", costs)
    monkeypatch.setattr(hs, "baseline_impedances", lambda *a, **kw: ((np.ones(1),) * 4, jnp.ones(1, dtype=bool)))
    if probe_raises:
        monkeypatch.setattr(hs, "_probe_terms", broken_probe, raising=False)
    context = cast("ScoringContext", SimpleNamespace(constants=SimpleNamespace(patch_ids=("wall",), category_weights=np.ones(6))))
    designs = [cast("SurfaceDesign", SimpleNamespace(surface_id="wall"))]
    full = np.full((1, 2, 1, 2), 2.0, dtype=np.complex128)
    evaluator = getattr(hs, "holdout_score_records", hs.holdout_score_errors)
    return cast(tuple[object, ...], evaluator(context, cast("ReducedModel", None), [designs], full, full * 1.5))


@pytest.mark.parametrize(("full_bad", "reduced_bad", "probe_bad", "status"), [
    ((0, 1, 2), (0, 1, 2), (0, 1, 2), "略過"),
    ((), (0,), (0,), "判不過"),
    ((0,), (1,), (0,), "判不過"),
    ((0,), (0,), (), "判不過"),
    ((3,), (3,), (3,), "判不過"),
], ids=["same-material-failure", "one-sided", "different-categories", "pressure-dependent", "low-frequency"])
def test_holdout_classifies_each_failure_path(monkeypatch: pytest.MonkeyPatch, full_bad: tuple[int, ...],
                                            reduced_bad: tuple[int, ...], probe_bad: tuple[int, ...], status: str) -> None:
    row, = _synthetic_records(monkeypatch, full_bad, reduced_bad, probe_bad)
    assert getattr(row, "status", None) == status
    assert math.isinf(getattr(row, "error"))
    assert len(getattr(row, "full_failed_categories")) == len(full_bad)
    assert len(getattr(row, "reduced_failed_categories")) == len(reduced_bad)
    if status == "略過":
        assert getattr(row, "probe_failed_categories") == getattr(row, "full_failed_categories")
        assert "材料或房間幾何那一路算不出" in getattr(row, "skip_reason")


def test_skips_require_a_computable_group_and_still_check_all_band_energy(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.physics import fem_reduced_check as check

    skipped, = _synthetic_records(monkeypatch, (0,), (0,), (0,))
    assert getattr(skipped, "status", None) == "略過"
    assert isinstance(skipped, check.HoldoutScore)
    finite = check.HoldoutScore("算得出", 0.0, (), (), None, None)
    band = {"main": 0.0}
    assert scored_within_contract(band, [skipped, finite], band_db=BAND, score=SCORE)
    assert not scored_within_contract(band, [skipped], band_db=BAND, score=SCORE)
    assert not scored_within_contract(band, [], band_db=BAND, score=SCORE)
    assert not scored_within_contract({"main": (1.0 + MUTANT_MARGIN) * BAND}, [skipped, finite], band_db=BAND, score=SCORE)


def test_probe_exception_cannot_qualify_for_a_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    row, = _synthetic_records(monkeypatch, (0,), (0,), (0,), probe_raises=True)
    assert getattr(row, "status", None) == "判不過"
    assert getattr(row, "probe_failed_categories") is None


def _absorbing_room_check() -> None:
    """自編 1.6×1.2×1 m 小房間，六面換成特性阻抗（垂直入射完全吸收）；不建替身、不完整求解。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.gradient import holdout_score as hs
    from aosr.gradient.endpoint_six import baseline_impedances
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.reporting.display import LABELS
    from tests.engine._material_gradient_zones_case import scheme as small_scheme
    from tests.engine.test_endpoint_input_guards import _context, _model
    import jax
    import jax.numpy as jnp
    from aosr.scoring.six_category_jax import six_category_costs

    scheme = small_scheme()
    model = _model(scheme)
    context = _context(scheme, model)
    kept = run.scene_wall_materials(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                   directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    rho_c = scheme.scene.density_kg_m3 * scheme.scene.sound_speed_m_s
    absorbing = {key: ConstantImpedance(impedance_pa_s_m=rho_c) for key in kept}
    from aosr.config.material_gradient import load_material_gradient_settings
    designs = run.designs_for((None,) * len(kept), load_material_gradient_settings(config_path("material_gradient.toml")), kept=absorbing)
    shape = (1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
    full = np.full(shape, 2.0, dtype=np.complex128)
    evaluator = getattr(hs, "holdout_score_records", hs.holdout_score_errors)
    # 這個自編小房間配特性阻抗，真常數實算未重現 NaN；按施工單，改在同一條 Eyring 殘響失效路徑注入。
    from aosr.scoring import six_category_jax as scoring
    from aosr.physics.crossover_jax import CheckedBands

    def invalid_t60(areas: object, volume: object, alpha: jax.Array) -> CheckedBands:
        return CheckedBands(jnp.full_like(alpha[0], jnp.nan), jnp.ones_like(alpha[0], dtype=bool))

    patch = pytest.MonkeyPatch()
    patch.setattr(scoring, "eyring_t60_arrays", invalid_t60)
    row, = evaluator(context, model, [designs], full, full * 1.01)
    assert getattr(row, "status", None) == "略過", row
    assert getattr(row, "full_failed_categories") == ("timbre_balance", "listening_area_stability", "channel_matching")
    assert hs.failed_category_names(getattr(row, "full_failed_categories")) == tuple(
        LABELS[name] for name in getattr(row, "full_failed_categories"))
    impedances, flags = baseline_impedances(designs, context.constants, model=model)
    z = tuple(jnp.asarray(item) for item in impedances)
    costs = six_category_costs(context.constants, z[0], z[1], z[2], z[3],
                               jnp.ones(shape[2:] + (shape[1],), dtype=jnp.complex128), flags)
    assert not np.isfinite(costs.schroeder_frequency_hz)
    # 一個頻點／一個座位的壞聲壓仍是壞資料，不能藉相同材料的 NaN 取得略過。
    partial = full.copy()
    partial[0, 0, 0, 0] = np.nan
    bad, = evaluator(context, model, [designs], partial, partial)
    assert getattr(bad, "status", None) == "判不過"
    assert "low_frequency_response" in getattr(bad, "full_failed_categories")
    patch.undo()


def test_real_absorbing_room_is_skipped_but_partial_pressure_nan_is_not(tmp_path: Path) -> None:
    source = "from tests.engine.test_holdout_score import _absorbing_room_check; _absorbing_room_check()"
    done = subprocess.run([sys.executable, "-c", source], cwd=tmp_path, env=_env(tmp_path),
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


def test_validation_wires_records_to_the_v4_writer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from aosr.gradient import surrogate_build as build
    from aosr.physics import fem_reduced_check as check, fem_reduced_receipt as receipt

    records = (object(),)
    calls: dict[str, object] = {}
    report = SimpleNamespace(band_db_by_seat={"main": 0.0}, frequency_db_by_seat={"main": 0.0})
    monkeypatch.setattr(check, "validate_reduced", lambda *a, **kw: report)
    monkeypatch.setattr(check, "scored_within_contract", lambda band, scores, **kw: scores is records)
    monkeypatch.setattr(build, "_holdout_scores", lambda *a: records)

    def save(*args: object, **kwargs: object) -> None:
        calls.update(kwargs)
    monkeypatch.setattr(receipt, "save_validation_receipt", save)
    job = SimpleNamespace(scheme=SimpleNamespace(purpose="dedicated_two_channel_listening_room"), workers=1, device="cpu", dense_threads=1,
                          progress=SimpleNamespace(validation=lambda *a: None))
    prepared = SimpleNamespace(operators=object(), holdout=())
    result = build._validate(cast(build._Run, job), cast(build._Prepared, prepared), cast("ReducedModel", object()),
                             tmp_path / "rom.npz", tmp_path / "capabilities.toml")
    assert calls.get("score_records") is records
    assert result[2] is records and result[3] is True
