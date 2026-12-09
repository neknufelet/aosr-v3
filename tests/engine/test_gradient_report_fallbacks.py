"""#1468 G丙：歷史報告退路與完成檔案的完整性；全部用合成帳本，不求解。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.gradient import endpoint_run, report, run
from aosr.gradient import material_gradient as search, material_gradient_ledger as ledger, template_rounds as rounds
from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON
from tests.engine._six_category_endpoint_probe import _small_scheme
from tests.engine._material_gradient_loop_probe import synthetic_header
from tests.engine._six_search_helpers import expand_components
from tests.engine.test_material_gradient_max_depth import (
    PRESET, _kept, _unequal_family_settings, _write_swapped_template_ledger,
)
from tests.engine.test_material_gradient_mount import _project


def completed_folder(folder: Path) -> endpoint_run.EndpointRecord:
    """真實可讀且收尾的兩本帳、結果與舊版終點；數字自編，沒有聲學驗證宣稱。"""
    settings, kept = _unequal_family_settings(), _kept()
    designs = run.designs_for((PRESET,) * 6, settings, kept=kept)
    header = synthetic_header(designs, settings)
    assert header.score_constants is not None
    header = header.model_copy(update={'score_constants': header.score_constants.model_copy(
        update={'component_weights': (1.0, 1.0), 'proxy_weight': 0.25, 'proxy_temperature_db': 0.25})})
    decision = ledger.RoundDecision(baseline_value=None, outcomes=(), threshold=settings.candidates.improvement_threshold,
                                   accepted=None, round_evaluations=1, total_evaluations=1, next_round_bound=None)
    row = ledger.decision_row(0, 0, tuple(float(x) for x in search.baseline_theta(designs)), 2.0, 2.0,
                             expand_components(2.0, 2.0, (1.0, 1.0, 0.0)), 0.0, decision, search.LOOP_STOP_NO_CANDIDATES)
    ledger.write_ledger(folder / run.LEDGER_FILE, header, (row,))
    context = rounds.TemplateContext(settings, run.presets_table(), {w.wall_name(): m for w, m in kept.items()},
                                     lambda designs: pytest.fail('不准求值'))
    _write_swapped_template_ledger(folder, header, designs, context)
    project = _project().model_copy(update={'presets': (PRESET,) * 6})
    run.write_json_atomic(folder / run.PROJECT_FILE, project)
    result = run.result_from_ledger(folder, settings, kept, expected_header=header)
    run.write_json_atomic(folder / run.RESULT_FILE, result)
    (folder / endpoint_run.EXPORTED_SCHEME_FILE).write_text(_small_scheme().model_dump_json() + '\n', encoding='utf-8')
    record = endpoint_run.EndpointRecord.model_validate(json.loads(SNAPSHOT_JSON)['record']).model_copy(update={
        'gradient_id': project.gradient_id, 'result_ledger_sha256': run.file_sha256(folder / run.LEDGER_FILE),
        'result_template_ledger_sha256': run.file_sha256(folder / run.TEMPLATES_FILE),
        'result_sha256': run.file_sha256(folder / run.RESULT_FILE),
        'exported_scheme': endpoint_run.EXPORTED_SCHEME_FILE,
        'exported_scheme_sha256': run.file_sha256(folder / endpoint_run.EXPORTED_SCHEME_FILE)})
    run.write_json_atomic(folder / endpoint_run.ENDPOINT_FILE, record)
    return record


def _point(names: tuple[str, ...], values: tuple[float, ...], preset: str) -> str:
    layout = cast(run.Layout, SimpleNamespace(surfaces=(('floor', preset),), variable_names=names))
    row = ledger.MaterialGradientRow.model_construct(step=0, phase='snap', theta_hex=tuple(x.hex() for x in values),
                                                     value=1.0, components=(0.5, 0.5, 0.0))
    return '\n'.join(report._point_lines(layout, row, {}, {}, None))


def test_missing_settings_do_not_call_a_vpr_plate_a_cavity() -> None:
    from tests.engine.test_vpr_search_family import _designs, _load, _materials
    from tests.engine.test_material_library_vpr import _vpr

    designs = _designs(_materials(_load(_vpr())))
    text = _point(search.design_names(designs), (0.08, 0.0015), designs[0].preset_id or '')
    assert '空腔 1.500 mm' not in text
    assert '板厚 1.500 mm' in text or '設定' in text


def test_missing_settings_can_report_five_slotted_variables() -> None:
    names = ('floor.layer2.thickness_m', 'floor.layer3.thickness_m', 'floor.layer1.thickness_m',
             'floor.layer1.slot_width_m', 'floor.layer1.slot_spacing_m')
    text = _point(names, (0.05, 0.04, 0.012, 0.005, 0.03), 'slot_wool_gap')
    assert '最後的可行點' in text
    assert '設定' in text or '縫寬 5.000 mm' in text


def test_broken_status_does_not_abort_the_rest_of_the_report(tmp_path: Path) -> None:
    completed_folder(tmp_path)
    (tmp_path / run.STATUS_FILE).write_text('{', encoding='utf-8')
    text = report.render_report(tmp_path)
    assert '讀不到狀態檔' in text and '最後的可行點' in text


@pytest.mark.parametrize('change', ('missing', 'replaced'))
def test_endpoint_is_stale_when_only_the_export_is_lost_or_replaced(tmp_path: Path, change: str) -> None:
    record = completed_folder(tmp_path)
    project = run.read_project(tmp_path)
    assert report.stale_reasons(tmp_path, project, record) == []
    exported = tmp_path / endpoint_run.EXPORTED_SCHEME_FILE
    if change == 'missing':
        exported.unlink()
    else:
        exported.write_text('{"fixture": "another scheme"}', encoding='utf-8')
    assert report.stale_reasons(tmp_path, project, record), '匯出方案不在或被換掉仍被報告當成有效終點'


@pytest.mark.parametrize('broken', ('endpoint', 'result', 'export', 'identity', 'ledger'))
def test_half_written_completion_files_do_not_unlock_actions(tmp_path: Path, broken: str) -> None:
    from aosr.gui.gradient_jobs import _completed_files

    completed_folder(tmp_path)
    assert _completed_files(tmp_path, endpoint=True)
    endpoint_path, result_path = tmp_path / endpoint_run.ENDPOINT_FILE, tmp_path / run.RESULT_FILE
    record, result = json.loads(endpoint_path.read_bytes()), json.loads(result_path.read_bytes())
    if broken == 'endpoint':
        for name in ('format_version', 'six_category', 'finished_at'):
            record.pop(name, None)
        record.update(report={}, baseline={}, improvement={}, seconds={})
    elif broken == 'result':
        result = {name: result[name] for name in ('gradient_id', 'ledger_sha256', 'template_ledger_sha256')}
    elif broken == 'export':
        (tmp_path / endpoint_run.EXPORTED_SCHEME_FILE).write_bytes(b'{broken json')
        record['exported_scheme_sha256'] = run.file_sha256(tmp_path / endpoint_run.EXPORTED_SCHEME_FILE)
    elif broken == 'identity':
        project = json.loads((tmp_path / run.PROJECT_FILE).read_bytes())
        project['gradient_id'] = record['gradient_id'] = result['gradient_id'] = None
        (tmp_path / run.PROJECT_FILE).write_text(json.dumps(project), encoding='utf-8')
    else:
        path = tmp_path / run.LEDGER_FILE
        lines = path.read_text(encoding='utf-8').splitlines()
        last = json.loads(lines[-1])
        last.update(phase='snap', stop_reason='', decision=0)
        path.write_text('\n'.join([*lines[:-1], json.dumps(last)]) + '\n', encoding='utf-8')
        result['ledger_sha256'] = record['result_ledger_sha256'] = run.file_sha256(path)
    result_path.write_text(json.dumps(result), encoding='utf-8')
    record['result_sha256'] = run.file_sha256(result_path)
    endpoint_path.write_text(json.dumps(record), encoding='utf-8')
    assert not _completed_files(tmp_path, endpoint=broken not in ('result', 'ledger'))


@pytest.mark.parametrize('changed', ('fingerprint', 'family_removed'))
@pytest.mark.parametrize('slotted', (False, True))
def test_readable_changed_settings_report_original_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            changed: str, slotted: bool) -> None:
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from tests.engine.test_material_library_vpr import _vpr
    from tests.engine.test_vpr_search_family import _designs, _load, _materials

    materials = _materials(_load(_vpr()))
    designs = _designs(materials)
    preset = 'slot_wool_gap' if slotted else designs[0].preset_id
    names = ('floor.layer2.thickness_m', 'floor.layer3.thickness_m', 'floor.layer1.thickness_m',
             'floor.layer1.slot_width_m', 'floor.layer1.slot_spacing_m') if slotted else search.design_names(designs)
    values = (0.05, 0.04, 0.012, 0.005, 0.03) if slotted else (0.08, 0.0015)
    settings_file = tmp_path / 'material_gradient.toml'
    content = config_path('material_gradient.toml').read_text(encoding='utf-8')
    original_fingerprint = load_material_gradient_settings(config_path('material_gradient.toml')).fingerprint
    if changed == 'fingerprint':
        family = materials.settings.family[-1].model_dump(exclude_none=True)
        extras = family.pop('extra')
        lines = ['[[family]]', *(f'{key} = {json.dumps(value)}' for key, value in family.items())]
        for extra in extras:
            lines.extend(['[[family.extra]]', *(f'{key} = {json.dumps(value)}' for key, value in extra.items())])
        content += '\n' + '\n'.join(lines) + '\n'
    settings_file.write_text(content, encoding='utf-8')
    settings = load_material_gradient_settings(settings_file)
    completed_folder(tmp_path)
    project = run.read_project(tmp_path).model_copy(update={
        'settings_path': str(settings_file),
        'settings_fingerprint': settings.fingerprint if changed == 'family_removed' else original_fingerprint})
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    header, rows = ledger.read_ledger(tmp_path / run.LEDGER_FILE, legacy=True)
    layout = header.model_copy(update={'surfaces': (('floor', preset),), 'variable_names': names})
    row = rows[-1].model_copy(update={'theta_hex': tuple(value.hex() for value in values), 'phase': 'snap'})
    assert run.project_settings(project) == settings  # 真讀仍在的設定檔，不把讀檔錯誤當成改版。
    monkeypatch.setattr(report, 'read_ledger', lambda *a, **kw: (layout, (row,)))
    monkeypatch.setattr(report, '_template_lines', lambda folder: ([], None))
    monkeypatch.setattr(report, '_endpoint_lines', lambda *a: [])
    monkeypatch.setattr(report, '_feasible', lambda rows: row)
    text = report.render_report(tmp_path)
    assert '不判棉板、空腔或板厚' in text
    for name, value in zip(names, values, strict=True):
        assert f'{name.split(".", 1)[1]} {value * 1000:.3f} mm' in text
    assert '空腔 1.500 mm' not in text
