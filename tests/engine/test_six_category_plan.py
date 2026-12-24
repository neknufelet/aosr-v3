"""非長方形房間的六類常數（#1403 第四刀 e2）：JAX（可微陣列）六類跟正式 numpy 單一方案管線對答案。

外框是長方體六類考卷那間小房、後兩角各切 0.8 m；幾何走房間殼那一路，兩面斜牆照固定材質。
正式 numpy 為答案，不從組裝器倒推；尺跟長方體那一份六類考卷同一組精度契約。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine._precision_contracts import contract_value
from tests.engine.test_six_category_jax import _tolerances
from tests.engine.test_stage_one_objective_jax import _within_contract
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL


@pytest.fixture(scope='module')
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, object]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('six-category-plan')
        output = directory/'measure.json'
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms='cpu', enable_x64=True, env=env)
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2])
        with heavy_probe_slot():
            run = subprocess.run([sys.executable, '-m', 'tests.engine._six_category_plan_probe', str(output)],
                cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        assert run.returncode == 0, run.stdout+run.stderr
        return output.read_text()
    return cast(dict[str, object], json.loads(shared_json(tmp_path_factory, worker_id, 'six-category-plan-measure', produce)))


def _record(measured: dict[str, object], name: str) -> dict[str, object]:
    return cast(dict[str, dict[str, object]], measured['cases'])[name]


@pytest.mark.parametrize('name', ('whole', 'zoned', 'furniture', 'corner'))
def test_each_category_and_total_match_the_plan_numpy_pipeline(measured: dict[str, object], name: str) -> None:
    """抓：房間殼的路徑、晚期分格、體積、反射窗補階、家具或斜牆材質任何一段接錯；逐頻與編譯兩條都比。"""
    record = _record(measured, name)
    expected = np.asarray(record['reference'], dtype=float)
    tolerances = _tolerances(expected)
    assert np.all(expected > 0), expected
    for key in ('double', 'compiled'):
        actual = np.asarray(record[key], dtype=float)
        assert np.all(np.isfinite(actual) & (np.abs(actual-expected) <= tolerances)), (name, key, actual-expected, tolerances)
    assert abs(float(cast(float, record['product_total']))-float(cast(float, record['reference_total']))) <= np.dot(
        np.asarray(record['weights']), tolerances)
    assert record['flags'] == [True]*6
    # 窗內路徑的最高階跟著產品窗走：15 ms 時 [4, 4]，#1468 起 20 ms 是 [5, 5]。
    assert record['reflection_orders'] == [5, 5]
    assert record['reflection_coverage'] == [True, True]


@pytest.mark.parametrize('name', ('whole', 'zoned', 'furniture', 'corner'))
def test_low_frequency_items_and_axes_match_the_formal_ruler_in_a_cut_corner_room(measured: dict[str, object], name: str) -> None:
    """#2142 抓：切角房的七細項或三軸有一項接錯，被加總或換算蓋過去；照登記的相對差比，不加下限。"""
    record = _record(measured, name)
    formal = np.asarray(record['low_formal'], dtype=float)
    assert formal.shape == (11,) and np.all(formal[7:] > 0)
    for key in ('double', 'compiled'):
        actual = np.asarray(record['low_'+key], dtype=float)
        assert _within_contract(actual, formal, contract_value('stage_one_objective_jax_vs_python')), (name, key, actual, formal)


@pytest.mark.parametrize('name', ('whole', 'corner'))
def test_slanted_walls_are_fixed_patches_with_their_own_material(measured: dict[str, object], name: str) -> None:
    """抓：斜牆被當成設計面片、早期還照斜入射取角，或斜牆的固定材質沒進算式（兩面互換結果要變）。"""
    record = _record(measured, name)
    assert record['fixed_patch_ids'] == ['back_left', 'back_right']
    assert record['patch_ids'] == ['floor', 'ceiling', 'x0', 'xL', 'y0', 'yL']
    assert record['angles'] == [0.0]*6 and record['angle_offsets'] == list(range(7))
    swapped, actual = np.asarray(record['swapped']), np.asarray(record['double'])
    assert np.any(np.abs(swapped-actual) > _tolerances(np.asarray(record['reference'], dtype=float)))


def test_gpu_wrapper_feeds_the_slanted_wall_arrays_as_dynamic_arguments(measured: dict[str, object]) -> None:
    """抓：照裝置包裝的規則（score_array_names）把斜牆兩欄當動態入參餵進去後算式變了，或兩欄沒進動態入參、悄悄嵌進編譯圖。"""
    record = _record(measured, 'whole')
    assert record['dynamic_names'] == ['fixed_normal', 'fixed_late_alpha']
    expected = np.asarray(record['compiled'], dtype=float)
    assert np.all(np.abs(np.asarray(record['dynamic'], dtype=float)-expected) <= _tolerances(expected))


def test_both_totals_gradient_matches_central_difference(measured: dict[str, object]) -> None:
    """抓：房間殼那一路任何一段斷梯度（分區、斜牆接在設計面片後面）；交接權重照設計不帶導數，所以這一題硬切。"""
    record = cast(dict[str, object], measured['gradients'])
    assert record['capped'] is True
    actual, expected = np.asarray(record['automatic']), np.asarray(record['central'])
    assert np.all(np.isfinite(actual) & (np.abs(actual-expected) <= GRADIENT_ABS+GRADIENT_REL*np.abs(expected))), (actual, expected)
    assert np.count_nonzero(np.abs(expected[:, 1:]) > GRADIENT_ABS) >= 6


def test_cut_corner_without_its_own_material_is_refused(measured: dict[str, object]) -> None:
    """抓：斜牆沒給材質就跟著側牆——側牆是設計面片，搜尋換了它，斜牆不能偷偷跟著換。"""
    message = cast(str, measured['refused'])
    assert '斜牆照固定材質' in message and 'back_right' in message and 'back_left' not in message


def test_box_fingerprint_ignores_the_empty_slanted_wall_fields() -> None:
    """抓：長方體的評分常數指紋因為加了斜牆幾欄就變（舊帳本續跑會被拒）；有斜牆時材質那三欄要進指紋，繼承散射那一欄不進。"""
    from aosr.gradient.material_gradient_ledger import FINGERPRINT_SKIPPED_FIELDS, objective_fingerprint
    from aosr.scoring.six_category_jax import PLAN_ONLY_FIELDS, SixCategoryConstants

    values = {name: np.asarray(0.) for name in SixCategoryConstants._fields}
    box = SixCategoryConstants(**values)._replace(fixed_patch_ids=np.zeros(0, dtype=np.str_),
        fixed_normal=np.zeros((0, 3), dtype=np.complex128), fixed_late_alpha=np.zeros((0, 4)),
        fixed_scattering_source=np.zeros(0, dtype=np.int64))
    # 空欄的形狀不同（頻點數不同）也不進指紋：空的那三欄整欄不餵。
    reshaped = box._replace(fixed_normal=np.zeros((0, 5), dtype=np.complex128), fixed_late_alpha=np.zeros((0, 7)))
    assert objective_fingerprint(box) == objective_fingerprint(reshaped)
    plan = box._replace(fixed_patch_ids=np.asarray(['back_left']), fixed_normal=np.full((1, 3), 1300.+0j),
                        fixed_late_alpha=np.full((1, 4), .2), fixed_scattering_source=np.asarray([4]))
    for name in PLAN_ONLY_FIELDS:
        if name in FINGERPRINT_SKIPPED_FIELDS:
            continue
        assert objective_fingerprint(plan) != objective_fingerprint(plan._replace(**{name: box._asdict()[name]})), name
    # 斜牆照哪一面繼承散射不進指紋（審查 M1）：沒有帶散射材料的切角房，舊帳本照收；帶了由 scattering_digests 擋。
    assert FINGERPRINT_SKIPPED_FIELDS == ("fixed_scattering_source",)
    assert objective_fingerprint(plan) == objective_fingerprint(plan._replace(fixed_scattering_source=np.asarray([-1])))
