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
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from aosr.gradient.six_category_chain import patched_scattering
from aosr.materials.library import FixedEntry
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import fixed_candidates
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._scheme_cache import shared_json
from tests.engine.test_six_category_jax import _tolerances

CARRIED = MaterialScattering(value=0.85, source='合成考卷：材料庫那一筆帶的散射')

if TYPE_CHECKING:
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.physics.fem_reduced import ReducedModel
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.six_category_jax import SixCategoryConstants


@pytest.fixture(scope='module')
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, dict[str, object]]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('fixed-scattering')
        output = directory / 'measure.json'
        env = forward_cpu_pins(child_process_env(threads=1)).copy()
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


def _fixed_entry(scattering: MaterialScattering | None) -> FixedEntry:
    document: dict[str, object] = {
        'id': 'panel_scatter', 'label': '散射板', 'kind': 'fixed', 'provenance': 'model', 'source': '合成考卷',
        'material': {'kind': 'constant_impedance', 'impedance_pa_s_m': 1646.4}}
    if scattering is not None:
        document['scattering'] = scattering.model_dump(mode='json')
    return FixedEntry.model_validate(document)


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


@pytest.mark.parametrize('form', ('value', 'bands'))
def test_gpu_chain_with_shared_score_arrays_keeps_the_materials_scattering(measured: dict[str, dict[str, object]], form: str) -> None:
    """抓顯卡那條（單精度包裝）拿整場共用的雙精度評分陣列重綁時，把換過的散射蓋回原區的（審查：搜尋 0.12、匯出 0.85）。"""
    single = cast(dict[str, float], measured[form]['single'])
    assert single['shared'] == single['own'], single
    assert single['own'] != cast(dict[str, float], measured['none']['single'])['own']


def _replacement_scheme(layout: str, wall_value: float | None = None) -> tuple[Scheme, str]:
    from aosr.reporting.scheme import Scheme
    from tests.engine import _six_category_jax_cases as cases

    scheme = cases.scheme_case('zoned' if layout == 'rectangle' else 'changed_wall')
    original = MaterialScattering(value=0.7, source='合成考卷：換材料前的擴散板')
    zones = {wall: tuple(zone.model_copy(update={'scattering': original}) for zone in cells)
             for wall, cells in (scheme.scene.surface_zones_by_wall or {}).items()}
    walls = None if wall_value is None else dict.fromkeys(zones, wall_value)
    scene = scheme.scene.model_copy(update={'surface_zones_by_wall': zones, 'scattering_by_wall': walls})
    return Scheme.model_validate({**scheme.model_dump(), 'scene': scene.model_dump()}), 'x0@a' if layout == 'rectangle' else 'x0'


def _replacement_designs(scheme: Scheme, constants: SixCategoryConstants, target: str, kind: str) -> tuple[SurfaceDesign, ...]:
    from aosr.gradient import material_gradient as old
    from aosr.materials.search_library import FixedCandidate
    from tests.engine.test_material_gradient import _presets, _settings

    zones = scheme.scene.surface_zones_by_wall or {}
    kept = {str(name): next(zone.material for zone in zones[str(name).partition('@')[0]]
                           if getattr(zone, 'id', '') == str(name).partition('@')[2]) for name in constants.patch_ids}
    preset = 'glass_wool_48k_50mm_gap50' if kind == 'family' else None
    designs = old.designs_from_presets(tuple((str(name), preset if str(name) == target else None)
                                           for name in constants.patch_ids), _settings(), _presets(), kept=kept)
    if kind in ('carried', 'bands', 'fixed_none'):
        scattering = CARRIED if kind == 'carried' else MaterialScattering.model_validate({
            'source': '合成考卷：新材料逐頻帶散射', 'bands': [
                {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 4000.0, 'value': 0.9}]}) if kind == 'bands' else None
        candidate = FixedCandidate(id='fixed:replacement', material=_fixed_entry(None).material.model_dump(mode='json'),
                                   scattering=scattering)
        designs = tuple(old.fixed_candidate_design(target, candidate.id, {candidate.id: candidate}, 'rigid')
                        if design.surface_id == target else design for design in designs)
    return designs


def _measure_replacement(scheme: Scheme, model: ReducedModel, constants: SixCategoryConstants,
                         target: str, kind: str) -> dict[str, object]:
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp

    from aosr.config.construction_environment import construction_environment
    from aosr.gradient import endpoint, endpoint_six, material_gradient as old, six_category_chain as chain
    from aosr.gui.zone_result import derive_baseline
    from aosr.materials.scattering import scattering_row
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.six_category_jax import SixCategoryConstants, six_category_costs
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine.test_material_gradient import _settings

    designs = _replacement_designs(scheme, constants, target, kind)
    theta = jnp.asarray(old.baseline_theta(designs))
    seen: list[SixCategoryConstants] = []
    pressures: list[np.ndarray] = []

    def observe(c: SixCategoryConstants, *args: jax.Array) -> object:
        seen.append(c)
        pressures.append(np.asarray(args[4]).transpose(2, 0, 1))
        return six_category_costs(c, *args)

    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    objective = chain.six_category_chain_objective(model, designs, constants.objective(), constants,
        air=air, ranges=ranges, frequencies=model.frequencies_hz, scattering_by_wall=scheme.scene.scattering_by_wall)
    exported = Scheme.model_validate({**scheme.model_dump(),
        'scene': endpoint.exported_scene(scheme.scene, designs, np.asarray(theta), _settings()).model_dump()})
    with patch.object(chain, 'six_category_costs', observe):
        objective(theta)
    context = endpoint_six.ScoringContext(scheme, constants, CAPABILITIES, DIRECTIVITY,
                                         'calc-v1:' + '0' * 64, 'phys-v1:' + '0' * 64, 'test')
    with patch.object(endpoint_six, 'six_category_costs', observe):
        endpoint_six.score_comparison(context, model, designs, np.asarray(theta), pressures[0], pressures[0], exported)
    report = tuple(float(f) for f in np.asarray(constants.union_frequencies_hz)[constants.report_indices])
    index = list(constants.patch_ids).index(target)
    wall, _, zone_id = target.partition('@')
    zone = next(zone for zone in (exported.scene.surface_zones_by_wall or {})[wall] if getattr(zone, 'id', '') == zone_id)
    page = next(zone for zone in derive_baseline(exported).zones if zone.wall == wall and zone.zone_id == (zone_id or 'whole_wall'))
    wall_value = (exported.scene.scattering_by_wall or {}).get(wall)

    def row(c: SixCategoryConstants, position: int) -> list[float]:
        values = np.asarray(c.scattering_by_patch)[position]
        return [float(value) for value in np.broadcast_to(values, (len(report),))]

    return {'search': row(seen[0], index), 'endpoint': row(seen[1], index),
        'export': list(scattering_row(zone.scattering, wall_value, report)),
        'page': list(scattering_row(page.design_scattering, wall_value, report)),
        'removed': 'scattering' not in zone.model_dump(), 'report': list(report),
        'kept': [row(c, i) for c in (seen[0], seen[1]) for i in range(len(designs)) if i != index]}


def _write_replacement_measurement(output: Path) -> None:
    from tests.engine import _six_category_jax_cases as cases
    from tests.engine._six_category_chain_probe import model_for

    results = {}
    for layout in ('rectangle', 'whole'):
        scheme, target = _replacement_scheme(layout)
        model = model_for(scheme)
        for wall_value in (None, 0.23):
            scheme, target = _replacement_scheme(layout, wall_value)
            constants = cases.constants(scheme)
            for kind in ('family', 'fixed_none', 'carried', 'bands', 'keep'):
                results[f'{layout}:{kind}:{wall_value}'] = _measure_replacement(scheme, model, constants, target, kind)
    output.write_text(json.dumps(results, allow_nan=False), encoding='utf-8')


@pytest.fixture(scope='module')
def replacements(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, dict[str, object]]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('replacement-scattering')
        output = directory / 'measure.json'
        env = forward_cpu_pins(child_process_env(threads=1)).copy()
        configure_jax(platforms='cpu', enable_x64=True, env=env)
        env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
        script = ('from pathlib import Path; from tests.engine.test_fixed_candidate_scattering '
                  'import _write_replacement_measurement; import sys; _write_replacement_measurement(Path(sys.argv[1]))')
        with heavy_probe_slot():
            run = subprocess.run([sys.executable, '-c', script, str(output)], cwd=directory, env=env,
                                 capture_output=True, text=True, timeout=1800)
        if run.returncode != 0:
            return json.dumps({'probe_error': run.stdout + run.stderr})
        return output.read_text(encoding='utf-8')
    result = cast(dict[str, dict[str, object]], json.loads(shared_json(tmp_path_factory, worker_id, 'replacement-scattering', produce)))
    assert 'probe_error' not in result, result.get('probe_error')
    return result


@pytest.mark.parametrize('layout', ('rectangle', 'whole'))
@pytest.mark.parametrize('kind', ('family', 'fixed_none', 'carried', 'bands', 'keep'))
@pytest.mark.parametrize('wall_value', (None, 0.23))
def test_replacement_scattering_agrees_in_search_endpoint_export_and_result_page(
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
