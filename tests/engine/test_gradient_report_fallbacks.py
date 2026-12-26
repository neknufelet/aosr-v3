"""#1468 G丙：歷史報告退路與完成檔案的完整性；全部用合成帳本，不求解。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.gradient import endpoint_run, report, run
from aosr.gradient import material_gradient as search, material_gradient_ledger as ledger, template_ledger as templates, template_rounds as rounds
from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON
from tests.engine._six_category_endpoint_probe import _small_scheme
from tests.engine._material_gradient_legacy import before_early_stop_settings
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
        update={'low_frequency_axis_weights': (1.0, 1.0, 0.25)})})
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


def _rewrite_header(path: Path, **changes: object) -> None:
    first, *rows = path.read_text(encoding='utf-8').splitlines()
    path.write_text('\n'.join([json.dumps({**json.loads(first), **changes}, ensure_ascii=False), *rows]) + '\n', encoding='utf-8')


def old_ruler_folder(folder: Path) -> None:
    """同一份資料夾換成換尺之前的兩本帳（v6、v3）：分項三格改當舊尺讀，常數取讓同一個值成立的舊五格。"""
    completed_folder(folder)
    base = ledger.read_ledger(folder / run.LEDGER_FILE)[0].score_constants
    assert base is not None and base.category_weights is not None
    constants = ledger.ScoreConstants(component_weights=(1.0, 1.0), worse_references=(1.0, 1.0), proxy_weight=0.25,
                                      proxy_worse_reference=1.0, proxy_temperature_db=1.0, category_weights=base.category_weights)
    old = constants.model_dump(mode='json')
    _rewrite_header(folder / run.LEDGER_FILE, ledger_version=ledger.OLD_RULER_LEDGER_VERSION, score_constants=old)
    _rewrite_header(folder / run.TEMPLATES_FILE, ledger_version=templates.OLD_RULER_TEMPLATE_LEDGER_VERSION, score_constants=old,
                    base_ledger_sha256=run.file_sha256(folder / run.LEDGER_FILE))


def test_old_template_ledger_is_refused_by_default_and_read_only_for_the_report(tmp_path: Path) -> None:
    """#2142 抓：換尺之前的換樣板帳本（v3）被當成現在的收下，或報告讀它時沒講舊尺、拿三軸的名字印舊分項。"""
    old_ruler_folder(tmp_path)
    path = tmp_path / run.TEMPLATES_FILE
    with pytest.raises(ValueError, match='舊的低頻分數.*不能接著比.*重新開始搜尋'):
        templates.read_template_ledger(path)
    header, rows = templates.read_template_ledger(path, legacy=True)
    assert header.ledger_version == templates.OLD_RULER_TEMPLATE_LEDGER_VERSION and rows
    text = report.render_report(tmp_path)
    assert f'換樣板帳本 {header.ledger_version}：{report.OLD_RULER_NOTE}' in text
    assert '主位起伏' in text and '低頻三軸代價' not in text


@pytest.mark.parametrize('current', (True, False))
def test_unfinished_round_of_an_old_ledger_is_not_said_to_resume(tmp_path: Path, current: bool) -> None:
    """抓：舊版帳本上面才說不能接續，做到一半那一輪又說接續時會丟掉重跑。"""
    if current:
        completed_folder(tmp_path)
    else:
        old_ruler_folder(tmp_path)
    path = tmp_path / run.TEMPLATES_FILE
    path.write_text('\n'.join(path.read_text(encoding='utf-8').splitlines()[:3]) + '\n', encoding='utf-8')
    (line,) = [text for text in report.render_report(tmp_path).splitlines() if text.startswith('  換樣板第 0 輪')]
    assert ('接續時這半輪會丟掉重跑' in line) is current and ('舊版不能接續，要重新開始搜尋' in line) is not current


@pytest.mark.parametrize('case', ('new_book_old_templates', 'old_book_new_templates', 'another_book'))
def test_template_ledger_of_another_search_is_named_and_not_used(tmp_path: Path, case: str) -> None:
    """#2142 審查：兩本帳的版本不成對、或換樣板那本綁的不是這本主帳時，照主帳的版本去解另一本會把舊分項印成三軸；
    要直說對不上、那一節與它的可行點都不用，退回主帳自己的可行點。"""
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    old_ruler_folder(old)
    completed_folder(new)
    folder, other = (old, new) if case == 'old_book_new_templates' else (new, old)
    path = folder / run.TEMPLATES_FILE
    if case == 'another_book':
        _rewrite_header(path, base_ledger_sha256='0' * 64)
    else:
        path.write_bytes((other / run.TEMPLATES_FILE).read_bytes())
        # 摘要對得上，只有版本不成對：兩種對不上各自要擋得住。
        _rewrite_header(path, base_ledger_sha256=run.file_sha256(folder / run.LEDGER_FILE))
    text = report.render_report(folder)
    section = text[text.index(report.TEMPLATE_HEADING):]
    assert '換樣板帳本跟主帳本對不上' in section and '不能用' in section
    assert '最後的可行點（帳本第' in section and '最後的可行點（換樣板帳本' not in section
    assert '快速評分 ' not in section and '換樣板停止原因' not in section
    assert ('低頻三軸代價' in section) is (folder == new)


def _rebind(folder: Path) -> None:
    """帳本改過之後，把換樣板標頭、結果檔與終點紀錄綁的摘要照現在的檔補好：剩下的不一致只有標頭那兩格。"""
    _rewrite_header(folder / run.TEMPLATES_FILE, base_ledger_sha256=run.file_sha256(folder / run.LEDGER_FILE))
    sums = {'ledger_sha256': run.file_sha256(folder / run.LEDGER_FILE),
            'template_ledger_sha256': run.file_sha256(folder / run.TEMPLATES_FILE)}
    for name, prefix in ((run.RESULT_FILE, ''), (endpoint_run.ENDPOINT_FILE, 'result_')):
        path = folder / name
        found = json.loads(path.read_bytes()) | {prefix + key: value for key, value in sums.items()}
        if prefix:
            found['result_sha256'] = run.file_sha256(folder / run.RESULT_FILE)
        path.write_text(json.dumps(found, ensure_ascii=False), encoding='utf-8')


def _without_rule(path: Path) -> None:
    first, *rows = path.read_text(encoding='utf-8').splitlines()
    head = {key: value for key, value in json.loads(first).items() if not key.startswith('retune_')}
    path.write_text('\n'.join([json.dumps(head, ensure_ascii=False), *rows]) + '\n', encoding='utf-8')


@pytest.mark.parametrize('name', (run.LEDGER_FILE, run.TEMPLATES_FILE))
@pytest.mark.parametrize('change', ('相鄰的浮點門檻', '一本沒有這條規則', '步數上限不同'))
def test_books_of_one_search_must_record_the_same_retune_rule(tmp_path: Path, name: str, change: str) -> None:
    """#2176 第一輪審查抓：主帳本與換樣板帳本各記各的早停門檻或步數上限（摘要全部對得上），結果重建、完成判斷、終點過期、報告照樣
    當成同一場。改之前的同一份資料夾四處都收。"""
    completed_folder(tmp_path)
    _rebind(tmp_path)
    settings, kept = _unequal_family_settings(), _kept()
    project, record = run.read_project(tmp_path), endpoint_run.read_endpoint(tmp_path, legacy=True)
    run.result_from_ledger(tmp_path, settings, kept)
    assert endpoint_run.completed_files(tmp_path, endpoint=False) and endpoint_run.completed_files(tmp_path, endpoint=True)
    assert report.stale_reasons(tmp_path, project, record) == []
    if change == '一本沒有這條規則':
        _without_rule(tmp_path / name)
    elif change == '步數上限不同':
        assert ledger.read_ledger(tmp_path / run.LEDGER_FILE)[0].model_dump()['retune_max_steps'] == settings.retune.steps
        _rewrite_header(tmp_path / name, retune_max_steps=settings.retune.steps + 1)
    else:
        _rewrite_header(tmp_path / name, retune_improvement_stop=0.005000000000000001)
    _rebind(tmp_path)
    ledger.read_ledger(tmp_path / run.LEDGER_FILE)
    templates.read_template_ledger(tmp_path / run.TEMPLATES_FILE)
    with pytest.raises(ValueError, match='重調停止規則'):
        run.result_from_ledger(tmp_path, settings, kept)
    assert not endpoint_run.completed_files(tmp_path, endpoint=False)
    record = endpoint_run.read_endpoint(tmp_path, legacy=True)
    (stale,) = report.stale_reasons(tmp_path, project, record)
    assert '兩本帳記的重調停止規則不同' in stale
    text = report.render_report(tmp_path)
    assert '兩本帳記的重調停止規則不同' in text[text.index(report.TEMPLATE_HEADING):] and '換樣板停止原因' not in text


def test_books_from_before_the_rule_are_still_one_search(tmp_path: Path) -> None:
    """抓一致性核對把真舊檔也擋掉：兩本都沒有那兩格的照常當完成、報告照印、照當時的設定重建得出結果；拿現在的設定重建就拒收。"""
    completed_folder(tmp_path)
    for name in (run.LEDGER_FILE, run.TEMPLATES_FILE):
        _without_rule(tmp_path / name)
    _rebind(tmp_path)
    settings, kept = _unequal_family_settings(), _kept()
    assert endpoint_run.completed_files(tmp_path, endpoint=True)
    text = report.render_report(tmp_path)
    assert '換樣板停止原因' in text and '重調停止規則' not in text
    run.result_from_ledger(tmp_path, before_early_stop_settings(settings), kept)
    with pytest.raises(ValueError, match='重調停止規則.*設定是'):
        run.result_from_ledger(tmp_path, settings, kept)


@pytest.mark.parametrize('changes', ({'retune_improvement_stop': 0.004}, {'retune_max_steps': 4}), ids=('門檻', '步數上限'))
def test_template_ledger_rule_must_match_the_settings_it_is_read_with(tmp_path: Path, changes: dict[str, object]) -> None:
    """抓給了實際設定還照標頭自己寫的規則核：門檻或步數上限跟設定不同都拒收；主帳本同一件事由標頭逐格比對擋。"""
    completed_folder(tmp_path)
    settings = _unequal_family_settings()
    header, _ = ledger.read_ledger(tmp_path / run.LEDGER_FILE)
    templates.read_template_ledger(tmp_path / run.TEMPLATES_FILE, settings=settings)
    for name in (run.LEDGER_FILE, run.TEMPLATES_FILE):
        _rewrite_header(tmp_path / name, **changes)
    with pytest.raises(ValueError, match='重調停止規則.*設定是'):
        templates.read_template_ledger(tmp_path / run.TEMPLATES_FILE, settings=settings)
    with pytest.raises(ValueError, match=next(iter(changes))):
        ledger.read_ledger(tmp_path / run.LEDGER_FILE, expected_header=header)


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
    monkeypatch.setattr(report, '_template_lines', lambda folder, version: ([], None))
    monkeypatch.setattr(report, '_endpoint_lines', lambda *a: [])
    monkeypatch.setattr(report, '_feasible', lambda rows: row)
    text = report.render_report(tmp_path)
    assert '不判棉板、空腔或板厚' in text
    for name, value in zip(names, values, strict=True):
        assert f'{name.split(".", 1)[1]} {value * 1000:.3f} mm' in text
    assert '空腔 1.500 mm' not in text
