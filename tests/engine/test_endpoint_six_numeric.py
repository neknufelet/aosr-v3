"""六類終點的數值接線控制，供六種植錯獨立重跑。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json


def _probe_env(directory: Path, cache_dir: Path) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=cache_dir))
    configure_jax(platforms='cpu', enable_x64=True, env=env)
    env['TMPDIR'], env['PYTHONDONTWRITEBYTECODE'] = str(directory), '1'
    env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
    return env


@pytest.fixture(scope='module')
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, dict[str, object]]:
    """兩場共用單一冷雙精度子行程與本次 pytest 的 JAX 編譯快取（#2060）；單案 CLI 介面留在探針檔。"""
    def produce() -> str:
        directory = tmp_path_factory.mktemp('endpoint-six-numeric')
        target = directory / 'values.json'
        env = _probe_env(directory, probe_jax_cache_dir(tmp_path_factory, worker_id))
        with heavy_probe_slot():
            result = subprocess.run([sys.executable, '-m', 'tests.engine._endpoint_six_numeric_probe', str(target), 'both'],
                cwd=directory, env=env, text=True, capture_output=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
        return target.read_text(encoding='utf-8')
    return cast(dict[str, dict[str, object]],
                json.loads(shared_json(tmp_path_factory, worker_id, 'endpoint-six-numeric', produce)))


@pytest.mark.parametrize('measured_case', (False, True), ids=('constant_and_assembly', 'measured_floor'))
def test_endpoint_scores_and_improvements_use_matching_inputs(
    measured: dict[str, dict[str, object]], measured_case: bool,
) -> None:
    """抓聲壓偷換、J 混產品、低頻軸互換、改善漏減、聲源錯位、原牆偷用終點阻抗；實測表那一場（#1082 段 2-3d）另抓
    終點六類吸音沒照產品入口表內／表外分流（JAX 分數對正式 numpy 排名總分超出登記容差加權和）。"""
    case = measured['measured_floor' if measured_case else 'constant_and_assembly']
    assert case['jax_bitwise'] == [True, True]
    assert case['numpy_bitwise'] is True
    assert case['improvement_bitwise'] is True
    assert case['within_registered_sum_bound'] == [True, True]
    assert case['measured_kept'] is measured_case
    assert case['floor_recorded'] is True  # #1795：沒超線記「零項」，不是「沒記」
    breach = cast(dict[str, object], case['breach'])  # 超線：正式評分淘汰，記得下哪一項、最差 9.5 dB、登記簿的線 4 dB
    assert breach['total'] is None and breach['reason'] == 'eliminated'
    assert breach['floors'] == [{'reason': 'channel_matching_level_worst_beyond_limit', 'worst': 9.5, 'limit': 4.0, 'unit': 'dB',
                                 'roles': ['left', 'right'], 'receiver_id': breach['worst_receiver']}]
