"""六類接線的端到端考卷：正式 numpy 為答案，不從組裝器倒推答案。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.six_category_jax import category_totals
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._precision_contracts import contract_value
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine.test_stage_one_objective_jax import _within_contract
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL
import ast
from aosr.scoring import six_category_jax

CONTRACTS = ('timbre_cost_jax_vs_python', 'listening_area_cost_jax_vs_python',
             'reflections_cost_jax_vs_python', 'reverberation_cost_jax_vs_python',
             'channel_matching_cost_jax_vs_python', 'stage_one_objective_jax_vs_python')


@pytest.fixture(scope='module')
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, object]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('six-category')
        output = directory/'measure.json'
        env = child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)).copy()
        configure_jax(platforms='cpu', enable_x64=True, env=env)
        env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
        with heavy_probe_slot():
            run = subprocess.run([sys.executable, '-m', 'tests.engine._six_category_jax_probe', str(output)],
                cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        assert run.returncode == 0, run.stdout+run.stderr
        return output.read_text()
    return cast(dict[str, object], json.loads(shared_json(tmp_path_factory, worker_id, 'six-category-measure', produce)))


def _record(measured: dict[str, object], name: str) -> dict[str, object]:
    return cast(dict[str, dict[str, object]], measured['cases'])[name]


def _tolerances(expected: np.ndarray) -> np.ndarray:
    values = np.asarray([contract_value(name) for name in CONTRACTS])
    # 低頻既有尺是相對；類代價無單位，近零沿契約用 1 dB 當分母。
    values[-1] *= max(abs(float(expected[-1])), 1.)
    return values


@pytest.mark.parametrize('name', ('whole', 'zoned', 'furniture'))
def test_end_to_end_each_category_and_product_total(measured: dict[str, object], name: str) -> None:
    """抓：軸、晚期功率比、分區、反射補階、任一類權重與產品低頻誤混代理。"""
    record = _record(measured, name)
    expected = np.asarray(record['reference'], dtype=float)
    tolerances = _tolerances(expected)
    assert np.all(expected > 0), expected
    for key in ('double', 'compiled'):
        actual = np.asarray(record[key], dtype=float)
        assert np.all(np.isfinite(actual) & (np.abs(actual-expected) <= tolerances)), (name,key,actual-expected,tolerances)
    assert abs(float(cast(float, record['product_total']))-float(cast(float, record['reference_total']))) <= np.dot(np.asarray(record['weights']), tolerances)
    assert record['flags'] == [True]*6
    # 小房 4.5×3.5×2.6 補算到第幾階跟著產品窗走：15 ms 時 [4, 4]，#1468 起 20 ms 是 [5, 5]。
    assert record['reflection_orders'] == ([3, 3] if name=='no_extension' else [5, 5])
    assert record['reflection_coverage'] == (['approximate']*2 if name=='furniture' else ['complete']*2)
    assert record['dtypes'] == ['float64']*6
    assert record['single_dtypes'] == ['float32']*6
    assert np.isfinite(np.asarray(record['single'], dtype=float)).all()


@pytest.mark.parametrize('name', ('whole', 'zoned', 'furniture'))
def test_low_frequency_axes_match_the_formal_ruler_and_nothing_else_enters_the_total(measured: dict[str, object], name: str) -> None:
    """抓：七細項或三軸排錯、漏一項，或搜尋總分又混進正式評分沒有的項（#2142）；照登記的相對差比，不加下限。"""
    record = _record(measured, name)
    formal = np.asarray(record['low_formal'], dtype=float)
    assert formal.shape == (11,)
    for key in ('double', 'compiled'):
        actual = np.asarray(record['low_'+key], dtype=float)
        assert _within_contract(actual, formal, contract_value('stage_one_objective_jax_vs_python')), (name, key, actual, formal)
    assert record['objective_total'] == record['product_total']


def test_both_totals_gradient_matches_central_difference(measured: dict[str, object]) -> None:
    """抓：阻抗／聲壓任何一路斷梯度；避開最強路徑平手與交接可變權重。"""
    record = cast(dict[str, object], measured['gradients'])
    actual, expected = np.asarray(record['automatic']), np.asarray(record['central'])
    assert np.all(np.isfinite(actual) & (np.abs(actual-expected) <= GRADIENT_ABS+GRADIENT_REL*np.abs(expected))), (actual,expected)
    assert np.count_nonzero(np.abs(expected[:,1:]) > GRADIENT_ABS) >= 6
    assert cast(float, record['reflection_margin']) > 0
    assert np.array_equal(actual[0], actual[1])  # 搜尋總分就是正式總分，不再多混一項（#2142）


def test_unprovable_reflections_unavailable_on_both_paths(measured: dict[str, object]) -> None:
    """抓：拿三階表冒充完整窗，或到補階上限仍標可估。"""
    record = cast(dict[str, object], measured['unavailable'])
    assert record == dict(jax_valid=False, jax_nan=True, product_nan=True, objective_nan=True,
                          numpy_state='unavailable', numpy_cost_missing=True)


@pytest.mark.parametrize('index', range(6))
def test_each_invalid_category_reaches_both_totals(index: int) -> None:
    """抓：任一類有效旗標漏傳總分；有效類的導數必須仍有限。"""
    weights = jnp.asarray([1., 1., 1., 1., 1., .25])
    costs = jnp.arange(1., 7.)
    valid = jnp.ones(6, dtype=jnp.bool_).at[index].set(False)
    values, total = jax.jit(category_totals)(costs, valid, weights)
    assert jnp.isnan(values[index]) & jnp.isnan(total)
    assert np.isfinite(np.asarray(values)[np.arange(6)!=index]).all()
    derivative = jax.grad(lambda x: jnp.nansum(category_totals(x, valid, weights)[0]))(costs)
    assert np.isfinite(derivative).all()
    assert derivative[index] == 0
    assert np.array_equal(np.asarray(derivative)[np.arange(6)!=index], np.ones(5))


@pytest.mark.parametrize('index', range(6))
def test_real_invalid_inputs_reach_category_and_totals(measured: dict[str, object], index: int) -> None:
    """抓：真實組裝器忽略上游旗標；每種失效都經整個六類入口。"""
    record = cast(list[dict[str, object]], measured['invalid'])[index]
    assert cast(list[bool], record['flags'])[index] is False
    assert record['nan'] and record['product_nan'] and record['objective_nan']
    assert record['valid_gradient_finite'] is True


def _x64_check(*args: str, jax_cache_dir: Path | None = None) -> None:
    """建常數要雙精度行程（numpy 正式那組 Paris 角）；斷言在冷子行程跑，失敗原文帶回。"""
    env = child_process_env(threads=1, jax_cache_dir=jax_cache_dir).copy()
    configure_jax(platforms='cpu', enable_x64=True, env=env)
    env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
    run = subprocess.run([sys.executable, '-m', 'tests.engine._six_category_jax_x64_checks', *args],
        env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout+run.stderr


def test_flat_constants_every_field_changes_fingerprint(
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """逐欄植錯：漏掉任一幾何、索引、設定或巢狀音色葉子就紅。"""
    _x64_check('fingerprint', jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))


@pytest.mark.parametrize('name', ('zoned', 'reordered'))
def test_patch_order_matches_boundary_and_input_zone_order(
        name: str, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """抓：面片排序抹掉方案區序，或幾何表與邊界面片表不一致。"""
    _x64_check('patch-order', name, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))


def test_mismatched_geometric_patch_order_rejected(
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """抓：建常數時面片順序守門被拿掉；舊逐對輸入不能套新區序。"""
    _x64_check('mismatched-order', jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))


def _check_partial_decay_band() -> None:
    """在雙精度子行程驗六類的真實殘響路徑，Python 裁判獨立指定缺帶。"""
    from aosr.physics.late_decay_jax import LateDecayGeometry, late_decay_arrays
    from aosr.scoring import reverberation_cost_jax as cost
    from aosr.scoring import six_category_jax as six
    from tests.engine import _six_category_jax_cases as cases
    from tests.engine._t20_jax_cases import python_cost

    c = cases.constants(cases.scheme_case('whole'))
    mask = c.decay_band_mask
    band = len(mask)//2
    members = np.flatnonzero(mask[band])
    assert len(members) > 1
    frequency = members[len(members)//2]
    good = jnp.full((len(c.late_patch_areas), len(c.union_frequencies_hz)), .3, dtype=jnp.float64)
    bad = good.at[:, int(c.decay_indices[frequency])].set(.001)
    geometry = LateDecayGeometry(c.form_factors, c.late_patch_areas, float(c.collision_frequency_hz))
    decay = late_decay_arrays(geometry, bad[:, jnp.asarray(c.decay_indices)])
    expected_failed = np.arange(len(c.decay_indices)) == frequency
    assert np.array_equal(np.asarray(decay.insufficient_decay_range), expected_failed)
    assert np.array_equal(np.asarray(~decay.valid), expected_failed)
    observed: list[cost.ReverberationCostArrays] = []

    def observe(settings: cost.ReverberationCostSettings, values: jax.Array, unavailable: jax.Array) -> cost.ReverberationCostArrays:
        result = cost.reverberation_cost_arrays(settings, values, unavailable)
        observed.append(result)
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(six, 'reverberation_cost_arrays', observe)
        _good_cost, good_count, _good_pairs = six._reverberation(c, good)
        actual, bad_count, _bad_pairs = six._reverberation(c, bad)
    unavailable = np.arange(len(mask)) == band
    assert not np.any(np.asarray(observed[0].unavailable_bands))
    assert np.array_equal(np.asarray(observed[1].unavailable_bands), unavailable)
    assert int(good_count) == len(mask)
    assert int(bad_count) == int(good_count)-1
    good_decay = late_decay_arrays(geometry, good[:, jnp.asarray(c.decay_indices)])
    means = np.asarray([np.mean(np.asarray(good_decay.t20_s)[row]) for row in mask])
    expected, _components = python_cost(means, unavailable)
    assert abs(float(actual)-expected) <= contract_value('reverberation_cost_jax_vs_python')


def test_one_insufficient_frequency_excludes_its_whole_decay_band(
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """抓：八度帶內只平均剩餘好頻點，誤把部分衰減不足的帶算可估。"""
    env = child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)).copy()
    configure_jax(platforms='cpu', enable_x64=True, env=env)
    env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
    script = 'from tests.engine.test_six_category_jax import _check_partial_decay_band; _check_partial_decay_band()'
    run = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout+run.stderr


# ---- 六類順序只有一份（#1628；原 test_surrogate_purpose_gate） ----


ENGINE_SOURCE = Path(six_category_jax.__file__).resolve().parents[1]


def test_the_six_category_order_is_written_once() -> None:
    """照分數順序寫六個類名的字面值，整個引擎只准一份。"""
    names = list(six_category_jax.CATEGORY_NAMES)
    found = []
    for path in sorted(ENGINE_SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Tuple, ast.List)) and [getattr(item, "value", None) for item in node.elts] == names:
                found.append(path.relative_to(ENGINE_SOURCE.parents[1]).as_posix())
    assert found == ["src/aosr/scoring/_six_category_constants.py"]
