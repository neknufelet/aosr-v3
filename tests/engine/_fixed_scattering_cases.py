"""固定材料與換材料散射考卷共用的材料、前置與斷言。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.materials.library import FixedEntry
from aosr.materials.scattering import MaterialScattering
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json

CARRIED = MaterialScattering(value=0.85, source='合成考卷：材料庫那一筆帶的散射')
REPLACEMENT_KINDS = ('family', 'fixed_none', 'carried', 'bands', 'keep')
WALL_VALUES = (None, 0.23)


def _fixed_entry(scattering: MaterialScattering | None) -> FixedEntry:
    document: dict[str, object] = {
        'id': 'panel_scatter', 'label': '散射板', 'kind': 'fixed', 'provenance': 'model', 'source': '合成考卷',
        'material': {'kind': 'constant_impedance', 'impedance_pa_s_m': 1646.4}}
    if scattering is not None:
        document['scattering'] = scattering.model_dump(mode='json')
    return FixedEntry.model_validate(document)


@pytest.fixture(scope='module')
def replacements(tmp_path_factory: pytest.TempPathFactory, worker_id: str,
                 layout: str) -> dict[str, dict[str, object]]:
    cache_key = f'replacement-scattering-{layout}'

    def produce() -> str:
        directory = tmp_path_factory.mktemp(cache_key)
        output = directory / 'measure.json'
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms='cpu', enable_x64=True, env=env)
        env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
        with heavy_probe_slot():
            run = subprocess.run(
                [sys.executable, '-m', 'tests.engine._fixed_scattering_replacement_probe', layout, str(output)],
                cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        if run.returncode != 0:
            return json.dumps({'probe_error': run.stdout + run.stderr})
        return output.read_text(encoding='utf-8')
    result = cast(dict[str, dict[str, object]], json.loads(shared_json(tmp_path_factory, worker_id, cache_key, produce)))
    assert 'probe_error' not in result, result.get('probe_error')
    return result


def assert_replacement_scattering(
        replacements: dict[str, dict[str, object]], layout: str, kind: str, wall_value: float | None) -> None:
    """抓換玻璃棉或沒帶散射的固定材料仍留舊擴散板 0.7；四路同值，保留原牆與自帶散射作對照。"""
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S

    record = replacements[f'{layout}:{kind}:{wall_value}']
    report = tuple(cast(list[float], record['report']))
    expected = ([0.7] * len(report) if kind == 'keep' else list(CARRIED.on_axis(report)) if kind == 'carried'
                else list(MaterialScattering.model_validate({'source': '合成考卷的獨立預期', 'bands': [
                    {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 4000.0, 'value': 0.9}]}).on_axis(report))
                if kind == 'bands' else [MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value] * len(report))
    actual = {name: record[name] for name in ('search', 'endpoint', 'export', 'page')}
    assert all(value == expected for value in actual.values()), actual
    if kind in ('family', 'fixed_none'):
        assert all(0.7 not in cast(list[float], value) for value in actual.values()), actual
        assert record['removed'] is True
    assert all(row == [0.7] * len(report) for row in cast(list[list[float]], record['kept']))
