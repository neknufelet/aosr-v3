"""本機合併前驗收的搜尋與終點重考卷；考卷本體由原檔原樣搬移。"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
from typing import cast
import pytest
from aosr.gradient.endpoint_run import EndpointRecord, read_endpoint, run_endpoint
from aosr.gradient.report import _endpoint_section
from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON
from tests.engine._scheme_cache import shared_json
from tests.engine._probe_jax_cache import slow_jax_cache as slow_jax_cache
from tests.engine._gradient_probe_env import endpoint_probe_env
from tests.engine._heavy_probe import heavy_probe_slot

from tests.engine.test_six_category_endpoint import (
    measured as measured,
)


def test_search_endpoint_report_three_groups_and_independent_scores(measured: dict[str, object]) -> None:
    """抓完整聲壓偷換替身、產品混 J、20/30 軸交換，以及多解一次完整模型。"""
    assert measured['version'] == 'aosr.material_gradient_endpoint.v6'
    assert measured['solves'] == measured['expected_solves']
    assert measured['jax_bitwise'] == [True] * 4
    assert measured['numpy_bitwise'] == [True] * 2
    assert measured['totals_same'] is True
    assert measured['diagnostics'] is True
    assert measured['all_scores_finite'] is True
    assert measured['within_registered_sum_bound'] == [True] * 2
    assert measured['numpy_failure_recorded'] is True
    assert measured['numpy_missing_category_recorded'] is True
    assert measured['invalid_crossover_recorded'] is True
    assert measured['source_order_reversed'] is True
    assert measured['purpose_overridden'] is True
    assert measured['bad_energy_key_failed'] is True
    text = str(measured['report'])
    for label in ('替身誤差', '實作差', '逐類表', '原牆基準', '改善', 'f_s（', 'capped_by_upper_limit（'):
        assert label in text

def test_improvements_bitwise_baseline_minus_endpoint(measured: dict[str, object]) -> None:
    """抓改善漏掉一類、基準誤用終點、或把兩個不同總分交叉相減。"""
    assert measured['improvement_bitwise'] is True

def test_v4_rejects_new_fields_and_v6_requires_complete_groups_and_axes(measured: dict[str, object]) -> None:
    document = cast(dict[str, object], measured['record']).copy()
    document['format_version'] = 'aosr.material_gradient_endpoint.v4'
    with pytest.raises(ValueError, match='不准有'):
        EndpointRecord.model_validate(document)
    document = json.loads(json.dumps(measured['record']))
    for name in ('endpoint', 'baseline', 'improvement'):
        bad = json.loads(json.dumps(document))
        del bad['six_category'][name]
        with pytest.raises(ValueError, match='Field required'):
            EndpointRecord.model_validate(bad)
    # 三軸只有 v6 有、而且一定要有：拿掉就拒收，換成 v5（舊低頻尺）帶著也拒收。
    bad = json.loads(json.dumps(document))
    del bad['six_category']['endpoint']['full']['low_frequency_axes']
    for changed, why in ((bad, '新舊兩把低頻尺'), ({**document, 'format_version': 'aosr.material_gradient_endpoint.v5'}, '低頻三軸')):
        with pytest.raises(ValueError, match=why):
            EndpointRecord.model_validate(changed)

def test_implementation_differences_and_single_material_crossover(measured: dict[str, object]) -> None:
    record = EndpointRecord.model_validate(measured['record'])
    six = record.six_category
    assert six is not None
    for item in (six.endpoint, six.baseline):
        rows = tuple(zip(item.full.categories, item.numpy_categories, item.implementation_categories, strict=True))
        assert len(rows) == 6 and all(d == j - n for j, n, d in rows if j is not None and n is not None)
        assert rows[-1][2] is not None  # 低頻兩邊同一把尺（#2142），真的相減
        assert item.full.objective_total is not None and item.numpy_total is not None
        assert item.implementation_difference == item.full.objective_total - item.numpy_total
    text = str(measured['report'])
    assert 'Σ w·tol' not in text and '超界' not in text
    assert text.count('f_s（') == 2
    assert text.count('匯出方案：') == 1

def test_bare_measured_original_wall_reaches_endpoint_with_matching_scores(tmp_path: Path) -> None:
    """方案原牆有裸實測表（#1082 段 2-3d）：真搜尋到終點；JAX 分數逐位等於直算、對正式 numpy 在登記容差加權和內。"""
    with heavy_probe_slot():
        done = subprocess.run([sys.executable, '-m', 'tests.engine._six_category_endpoint_probe', str(tmp_path), 'measured'],
            cwd=tmp_path, env=endpoint_probe_env(tmp_path), capture_output=True, text=True, timeout=1800)
    (tmp_path / 'probe.stdout').write_text(done.stdout)
    (tmp_path / 'probe.stderr').write_text(done.stderr)
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads((tmp_path / 'measured.json').read_text())
    assert result['original_floor_kind'] == 'measured_impedance', result
    assert result['exported_floor_kind'] != 'measured_impedance', result
    assert result['solves'] == result['expected_solves'], result
    assert result['jax_bitwise'] == [True] * 4, result
    assert result['numpy_bitwise'] == [True] * 2, result
    assert result['within_registered_sum_bound'] == [True] * 2, result
    assert result['all_scores_finite'] is True, result
