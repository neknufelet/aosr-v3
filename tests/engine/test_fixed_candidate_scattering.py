"""准用清單的固定材料自己帶散射係數（Astra 補審 #1103 r2-N2＝#1121 r2-N4）：換上去那一片的搜尋評分與匯出都用它。

修前固定候選只帶表面阻抗材料：搜尋的評分常數整場共用方案原本那一區的散射，終點匯出也只換材料、散射留舊值
（材料散射 0.84／0.85、原區 0.12，匯出後讀回 0.12）。探針 ``_fixed_scattering_probe`` 冷行程雙精度實量；
搜尋那套對匯出方案的正式 numpy 管線用六類 JAX 對 numpy 那一把尺（``_tolerances``），不放寬。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from aosr.gradient.six_category_chain import patched_scattering
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import fixed_candidates
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fixed_scattering_cases import CARRIED, _fixed_entry
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine.test_six_category_jax import _tolerances


@pytest.fixture(scope='module')
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, dict[str, object]]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('fixed-scattering')
        output = directory / 'measure.json'
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))).copy()
        configure_jax(platforms='cpu', enable_x64=True, env=env)
        env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
        with heavy_probe_slot():
            run = subprocess.run([sys.executable, '-m', 'tests.engine._fixed_scattering_probe', str(output)],
                                 cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        if run.returncode != 0:
            return json.dumps({'probe_error': run.stdout + run.stderr})
        return output.read_text()
    result = cast(dict[str, dict[str, object]], json.loads(shared_json(tmp_path_factory, worker_id, 'fixed-scattering', produce)))
    assert 'probe_error' not in result, result.get('probe_error')
    return result


def test_a_user_fixed_material_brings_its_own_scattering_into_the_candidate() -> None:
    """抓固定候選只帶材料、把材料庫那一筆的散射丟掉；沒帶散射的照舊不寫（快照與資料夾名逐位不變）。"""
    [carried] = fixed_candidates(('fixed:panel_scatter',), (), (_fixed_entry(CARRIED),))
    [plain] = fixed_candidates(('fixed:panel_scatter',), (), (_fixed_entry(None),))
    assert carried.scattering == CARRIED
    assert plain.scattering is None and 'scattering' not in plain.model_dump()


def test_patched_scattering_keeps_one_number_per_patch_until_a_band_material_arrives() -> None:
    """抓換散射把整張表攤成二維（一維的評分常數逐位不同）、或逐頻帶的材料只取一個數。"""
    rows = np.asarray([0.1, 0.12, 0.3])
    report = (250.0, 1000.0, 4000.0)
    assert patched_scattering(rows, report, {}) is rows
    assert patched_scattering(rows, report, {1: CARRIED}).tolist() == [0.1, 0.85, 0.3]
    bands = MaterialScattering.model_validate({'source': '合成', 'bands': [
        {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 4000.0, 'value': 0.9}]})
    two = patched_scattering(rows, report, {2: bands})
    assert two.shape == (3, 3)
    assert two[:2].tolist() == [[0.1] * 3, [0.12] * 3]
    assert two[2].tolist() == list(bands.on_axis(report))


@pytest.mark.parametrize('form', ('value', 'bands'))
def test_search_and_export_use_the_fixed_materials_scattering(measured: dict[str, dict[str, object]], form: str) -> None:
    """抓搜尋評分與終點匯出仍用原方案那一區的散射 0.12：兩邊都要換成材料自己的，其他片不動。"""
    record = measured[form]
    assert record['exported'] is not None and record['exported'] != {'value': 0.12, 'source': '合成考卷：原方案這一區明填的散射'}
    np.testing.assert_array_equal(np.asarray(record['used_row']), np.asarray(record['expected_row']))
    assert record['other_rows_same'] is True


def test_a_fixed_material_without_scattering_falls_back_to_the_wall_or_product_default(measured: dict[str, dict[str, object]]) -> None:
    """同一組固定材料沒帶散射：匯出拿掉舊材料的數字，搜尋改用場景牆值，牆也沒填才用產品預設。"""
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
    from tests.engine._fixed_scattering_probe import ZONE, scheme_with_original_scattering

    record = measured['none']
    walls = scheme_with_original_scattering().scene.scattering_by_wall or {}
    expected = walls.get(ZONE.partition('@')[0], MATERIAL_SCATTERING_DEFAULT_S)
    assert record['exported'] is None
    assert record['used_row'] == [expected] * len(cast(list[float], record['used_row']))


@pytest.mark.parametrize('form', ('value', 'bands', 'none'))
def test_search_score_matches_the_exported_scheme(measured: dict[str, dict[str, object]], form: str) -> None:
    """抓搜尋那套跟匯出方案（終點寫的、結果頁讀的那一份）評的不是同一組散射：六類與總分對正式 numpy 管線。"""
    record = measured[form]
    expected = np.asarray(record['reference'])
    tolerance = _tolerances(expected)
    actual = np.asarray(record['chain'])
    assert np.all(np.isfinite(actual) & (np.abs(actual - expected) <= tolerance)), (form, actual - expected, tolerance)
    bound = float(np.dot(np.asarray(record['weights']), tolerance))
    assert abs(cast(float, record['chain_product']) - cast(float, record['reference_product'])) <= bound


def test_the_materials_scattering_moves_the_score(measured: dict[str, dict[str, object]]) -> None:
    """抓考卷自己沒考到：換成 0.85 跟留 0.12 的六類要真的不同（不然上面那幾題對不對都看不出來）。"""
    carried, kept = np.asarray(measured['value']['reference']), np.asarray(measured['none']['reference'])
    assert np.any(np.abs(carried - kept) > _tolerances(kept)), (carried, kept)


@pytest.mark.parametrize('form', ('value', 'bands', 'none'))
def test_endpoint_scores_use_the_same_scattering_as_the_exported_scheme(measured: dict[str, dict[str, object]], form: str) -> None:
    """抓終點評分（endpoint.json 的完整模型那一欄）仍用原區散射、numpy 那一欄用匯出方案：兩邊對同一把尺（審查）。"""
    record = measured[form]
    numpy_side = np.asarray(record['endpoint_numpy'], dtype=float)
    tolerance = _tolerances(numpy_side)
    jax_side = np.asarray(record['endpoint'], dtype=float)
    assert np.all(np.abs(jax_side - numpy_side) <= tolerance), (form, jax_side - numpy_side, tolerance)
    bound = float(np.dot(np.asarray(record['weights']), tolerance))
    assert abs(cast(float, record['endpoint_product']) - cast(float, record['endpoint_numpy_product'])) <= bound
    # 報告印的差：低頻兩邊的尺不同，記空值；總差只算其餘五類，容差也只有那五類的份。
    differences = cast(list[float | None], record['endpoint_differences'])
    assert differences[-1] is None and None not in differences[:-1]
    assert abs(cast(float, record['endpoint_difference'])) <= float(np.dot(np.asarray(record['weights'])[:-1], tolerance[:-1]))


@pytest.mark.parametrize('form', ('value', 'bands'))
def test_gpu_chain_with_shared_score_arrays_keeps_the_materials_scattering(measured: dict[str, dict[str, object]], form: str) -> None:
    """抓顯卡那條（單精度包裝）拿整場共用的雙精度評分陣列重綁時，把換過的散射蓋回原區的（審查：搜尋 0.12、匯出 0.85）。"""
    single = cast(dict[str, float], measured[form]['single'])
    assert single['shared'] == single['own'], single
    assert single['own'] != cast(dict[str, float], measured['none']['single'])['own']
