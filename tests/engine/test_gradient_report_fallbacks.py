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
