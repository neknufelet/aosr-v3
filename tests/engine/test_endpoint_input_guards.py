"""六類入口先核完整頻率軸；方案原牆是裸實測表照收（#1082 段 2-3d），一路走到求解或搜尋的邊界。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from typing import NoReturn

import numpy as np
import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, endpoint_run, endpoint_six, folder_files, run
from aosr.gradient.boundary import scheme_patch_keys
from aosr.materials.construction_models import Assembly, MeasuredImpedance, MountedOnWall
from aosr.physics import fem_reduced
from aosr.physics.fem_reduced import BuildLedger, ReducedMatrices, ReducedModel
from aosr.reporting import fem_reduced_scheme
from aosr.reporting.scheme import Scheme
from tests.engine._six_category_endpoint_probe import _small_scheme
from tests.engine.test_fem_reduced import _settings
from tests.engine.test_material_gradient_cli import _env, _start_args
from tests.engine.test_material_gradient_mount import _project

PRESETS = 'glass_wool_48k_50mm_gap50,none,glass_wool_48k_50mm_gap50,none,none,none'


def _model(scheme: Scheme) -> ReducedModel:
    """一階小矩陣，只供入口查身分與軸，不冒充驗過的替身、不跑完整解。"""
    sources = tuple(channel.speaker_id for channel in scheme.channel_group.channels)
    receivers = tuple(point.receiver_id for point in scheme.receiver_set.points)
    keys = scheme_patch_keys(scheme)
    matrices = ReducedMatrices(np.eye(1), np.eye(1), np.zeros((len(keys), 1, 1)),
        np.ones((len(sources), 1), dtype=np.complex128), np.ones((len(receivers), 1)))
    ledger = BuildLedger(0, 0, 1, (), 'synthetic', {}, _settings())
    return ReducedModel(matrices, sources, receivers, FEM_LANE_FREQUENCIES_HZ,
        scheme.scene.density_kg_m3, scheme.scene.sound_speed_m_s, '0' * 64, 'phys-v1:' + '0' * 64,
        '0' * 64, ledger, keys)


def _context(scheme: Scheme, model: ReducedModel) -> endpoint_six.ScoringContext:
    return endpoint_six.scoring_context(scheme, model, _project().purpose,
        capabilities=load_capabilities(config_path('capabilities.toml')),
        directivity=load_directivity_defaults(config_path('directivity_defaults.toml')),
        capabilities_path=config_path('capabilities.toml'), engine_commit='test')


def _unexpected_work(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError('拒收前不准完整求解或進搜尋迴圈')


def _axis_check(changed: bool) -> None:
    """雙精度冷行程的真常數與一階替身；只改計分範圍外的一點。"""
    scheme = _small_scheme()
    model = _model(scheme)
    if changed:
        axis = (*model.frequencies_hz[:-1], model.frequencies_hz[-1] + 1.)
        with pytest.raises(ValueError, match='頻率軸'):
            _context(scheme, replace(model, frequencies_hz=axis))
    else:
        context = _context(scheme, model)
        assert np.array_equal(context.constants.fem_frequencies_hz, model.frequencies_hz)


def _axis_probe(tmp_path: Path, changed: bool) -> None:
    source = f'from tests.engine.test_endpoint_input_guards import _axis_check; _axis_check({changed!r})'
    done = subprocess.run([sys.executable, '-c', source], cwd=tmp_path, env=_env(tmp_path),
        capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


def test_scoring_context_rejects_same_length_axis_with_one_changed_frequency(tmp_path: Path) -> None:
    """抓舊搜尋軸在計分範圍外偏一點，卻被終點當成六類軸配對。"""
    _axis_probe(tmp_path, True)


def test_scoring_context_accepts_matching_frequency_axis(tmp_path: Path) -> None:
    _axis_probe(tmp_path, False)


def _start_inputs(tmp_path: Path, scheme: Scheme) -> list[str]:
    (tmp_path / 'scheme.json').write_text(scheme.model_dump_json())
    (tmp_path / 'settings.toml').write_bytes(config_path('material_gradient.toml').read_bytes())
    return _start_args(tmp_path, tmp_path / 'root', presets=PRESETS)[3:]


class _ReachedOperators(Exception):
    """合法材料已通過入口檢查，到達本題不跑的完整算子（或搜尋迴圈）邊界。"""


def _reached(*args: object, **kwargs: object) -> NoReturn:
    raise _ReachedOperators


@pytest.mark.parametrize('mount', ('rigid', 'on_wall'))
def test_start_accepts_bare_measured_original_wall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mount: str) -> None:
    """抓開跑仍拒收方案原本的裸實測牆（2-3d 起六類評分照產品入口表內／表外分流）：要一路走到匯出完整算子。"""
    args = cli._parser().parse_args([*_start_inputs(tmp_path, _small_scheme(True)), '--mount', mount])
    monkeypatch.setattr(fem_reduced_scheme, 'export_operators', _reached)
    monkeypatch.setattr(fem_reduced.FullSolver, 'solve', _unexpected_work)
    with pytest.raises(_ReachedOperators):
        cli._start(args)


def _saved_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scheme = _small_scheme(True)
    model = _model(scheme)
    settings = load_material_gradient_settings(config_path('material_gradient.toml'))
    project = _project().model_copy(update={'capabilities_path': str(config_path('capabilities.toml')),
        'presets': tuple(None if p == 'none' else p for p in PRESETS.split(','))})
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    # 替身准用與檔案摘要不屬本題；材料解析與入口重建仍跑真程式。
    monkeypatch.setattr(run, 'check_inputs', lambda *a, **kw: (scheme, model, settings))
    monkeypatch.setattr(endpoint_run, 'check_inputs', lambda *a, **kw: (scheme, model, settings))


def test_resume_accepts_bare_measured_original_wall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """接續讀回方案原本的裸實測牆，設計建得起來、走到建六類常數（以前的守衛就在這一步前面）。"""
    _saved_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(run, 'build_constants', _reached)
    monkeypatch.setattr(run, '_resume', _unexpected_work)
    monkeypatch.setattr(fem_reduced.FullSolver, 'solve', _unexpected_work)
    with pytest.raises(_ReachedOperators):
        run.resume_search(tmp_path, should_stop=None)


def test_endpoint_accepts_bare_measured_original_wall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """終點讀回方案原本的裸實測牆，走到匯出完整算子（終點兩套完整解與六類分數由慢考卷 slow_six_category_endpoint 真跑）。"""
    _saved_inputs(tmp_path, monkeypatch)
    (tmp_path / run.RESULT_FILE).write_text('{}')
    monkeypatch.setattr(endpoint_run, 'read_result', lambda folder: run.GradientResult.model_construct(
        format_version=run.RESULT_VERSION))
    monkeypatch.setattr(endpoint_run, 'export_operators', _reached)
    monkeypatch.setattr(endpoint_run, 'endpoint_check', _unexpected_work)
    monkeypatch.setattr(endpoint_run, 'full_model_pressures', _unexpected_work)
    monkeypatch.setattr(fem_reduced.FullSolver, 'solve', _unexpected_work)
    with pytest.raises(_ReachedOperators):
        endpoint_run.run_endpoint(tmp_path)


def test_endpoint_phase_file_starts_fresh_and_names_the_running_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """#1384：上一次終點留下的段落檔開跑就清掉；走到匯出完整算子時段落檔寫「export」，輸出印這一段開始。"""
    _saved_inputs(tmp_path, monkeypatch)
    (tmp_path / run.RESULT_FILE).write_text('{}')
    stale = folder_files.EndpointPhase(phase='six_category', started_at='2026-11-29T18:11:57+08:00')
    (tmp_path / folder_files.ENDPOINT_PHASE_FILE).write_text(stale.model_dump_json())
    seen: list[str] = []
    stale_at_read: list[bool] = []
    read_project = run.read_project

    def reading(folder: Path) -> object:
        stale_at_read.append((folder / folder_files.ENDPOINT_PHASE_FILE).exists())
        return read_project(folder)

    def reached(*args: object, **kwargs: object) -> object:
        seen.append(folder_files.EndpointPhase.model_validate_json(
            (tmp_path / folder_files.ENDPOINT_PHASE_FILE).read_text()).phase)
        raise _ReachedOperators
    monkeypatch.setattr(endpoint_run, 'read_project', reading)
    monkeypatch.setattr(endpoint_run, 'read_result', lambda folder: run.GradientResult.model_construct(
        format_version=run.RESULT_VERSION))
    monkeypatch.setattr(endpoint_run, 'export_operators', reached)
    with pytest.raises(_ReachedOperators):
        endpoint_run.run_endpoint(tmp_path)
    assert stale_at_read == [False], '上一次的段落檔要在讀專案之前就清掉'
    assert seen == ['export'] and '終點：開始匯出完整模型' in capsys.readouterr().err


def test_endpoint_phase_log_prints_the_same_seconds_it_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#1384 審查中 1：紀錄印的「做完 N 秒」就是存進 endpoint.json 的那個數，不包兩段之間的準備工作。"""
    start = endpoint_run._enter_phase(tmp_path, 'six_category')
    assert folder_files.EndpointPhase.model_validate_json(
        (tmp_path / folder_files.ENDPOINT_PHASE_FILE).read_text()).phase == 'six_category'
    seconds = endpoint_run._leave_phase('six_category', start)
    lines = capsys.readouterr().err.splitlines()
    assert lines == ['終點：開始六類評分對照：改後、原牆各算一次高頻報告',
                     f'終點：六類評分對照：改後、原牆各算一次高頻報告做完，{seconds:.1f} 秒']


def test_endpoint_seconds_six_category_is_optional_and_reported() -> None:
    """#1384：舊終點檔沒有六類評分對照那一格，讀成 None、報告那行不變；新檔有就印出來。"""
    old = endpoint_run.EndpointSeconds.model_validate({'export_operators': 0.9, 'endpoint': 9.5, 'baseline': 8.0})
    assert old.six_category is None
    new = endpoint_run.EndpointSeconds(export_operators=0.9, endpoint=9.5, baseline=8.0, six_category=2345.6)
    assert new.six_category == 2345.6
    with pytest.raises(ValueError):
        endpoint_run.EndpointSeconds(export_operators=0.9, endpoint=9.5, baseline=8.0, six_category=-1.0)


def test_start_accepts_original_mounted_on_measured_wall(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓把方案原本已貼好的構造，錯當成裸實測保留牆。"""
    scheme = _small_scheme(True)
    zones = scheme.scene.surface_zones_by_wall
    assert zones is not None
    measured = zones['floor'][0].material
    assembly = zones['x0'][0].material
    assert isinstance(measured, MeasuredImpedance) and isinstance(assembly, Assembly)
    mounted = MountedOnWall(layers=assembly.layers, wall=measured)
    changed = {**zones, 'floor': (zones['floor'][0].model_copy(update={'material': mounted}),)}
    scheme = Scheme.model_validate(scheme.model_copy(update={'scene': scheme.scene.model_copy(
        update={'surface_zones_by_wall': changed})}).model_dump())
    monkeypatch.setattr(fem_reduced_scheme, 'export_operators', _reached)
    args = cli._parser().parse_args(_start_inputs(tmp_path, scheme))
    with pytest.raises(_ReachedOperators):
        cli._start(args)


def _export_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scheme:
    """只把求解與輸入核對換成記憶體替身，保留終點的兩檔寫入順序與摘要。"""
    from types import SimpleNamespace
    from tests.engine.test_gradient_report_fallbacks import completed_folder

    record = completed_folder(tmp_path)
    (tmp_path / endpoint_run.ENDPOINT_FILE).unlink()
    (tmp_path / endpoint_run.EXPORTED_SCHEME_FILE).unlink()
    scheme = _small_scheme()
    model = _model(scheme)
    settings = load_material_gradient_settings(config_path('material_gradient.toml'))
    project = run.read_project(tmp_path).model_copy(update={'capabilities_path': str(config_path('capabilities.toml'))})
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    result = endpoint_run.read_result(tmp_path)
    operators = SimpleNamespace(mesh_hash=project.mesh_hash, physics_identity=project.physics_identity)
    scores = endpoint_six.SixScores(categories=(1.0,) * 6, objective_total=1.0, product_total=1.0,
                                    low_frequency_axes=(0.5, 0.25, 0.25))
    comparison = endpoint_six.SixComparison(reduced=scores, full=scores, surrogate_difference=0.0,
        numpy_categories=(1.0,) * 6, numpy_total=1.0, numpy_unavailable_reason=None, implementation_difference=0.0,
        implementation_categories=(0.0,) * 6, crossover=endpoint_six.CrossoverNotes(
            schroeder_frequency_hz=None, capped_by_upper_limit=False, reverberation_band_count=0))
    six = endpoint_six.EndpointSix(search_range_hz=(20.0, 200.0), product_range_hz=(20.0, 20000.0),
        endpoint=comparison, baseline=comparison, improvement=endpoint_six.SixImprovement(
            reduced=scores, full=scores, numpy_categories=(0.0,) * 6, numpy_total=0.0))
    for name, replacement in {
        'check_inputs': lambda *a, **kw: (scheme, model, settings),
        'export_operators': lambda *a, **kw: operators, 'check_operators_digest': lambda *a: None,
        '_ordered_operators': lambda *a: operators, 'scene_wall_materials': lambda *a, **kw: {},
        'scoring_context': lambda *a, **kw: SimpleNamespace(constants=None),
        'designs_for': lambda *a, **kw: (), 'header_for': lambda *a, **kw: None,
        'checked_result': lambda *a, **kw: result, 'final_designs': lambda *a, **kw: (),
        '_endpoint_for': lambda *a, **kw: SimpleNamespace(full_pressure=None, reduced_pressure=None),
        '_baseline_for': lambda *a, **kw: (np.array([]), record.baseline, None),
        '_annotate_endpoint': lambda *a: (record.report, record.baseline),
        '_improvement': lambda *a: record.improvement, 'exported_scene': lambda *a: scheme.scene,
        'score_endpoint': lambda *a: six,
    }.items():
        monkeypatch.setattr(endpoint_run, name, replacement)
    return scheme


def test_export_left_by_interruption_cannot_overwrite_a_users_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _export_ready(tmp_path, monkeypatch)
    from pydantic import BaseModel

    original_write = run.write_json_atomic
    def interrupt(path: Path, value: BaseModel) -> None:
        if path.name == endpoint_run.ENDPOINT_FILE:
            raise KeyboardInterrupt
        original_write(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(endpoint_run, 'write_json_atomic', interrupt)
        with pytest.raises(KeyboardInterrupt):
            endpoint_run.run_endpoint(tmp_path)
    exported = tmp_path / endpoint_run.EXPORTED_SCHEME_FILE
    edited = b'{"user": "keep my edits"}\n'
    exported.write_bytes(edited)
    try:
        endpoint_run.run_endpoint(tmp_path)
    except ValueError:
        pass
    assert exported.read_bytes() == edited, '重試蓋掉使用者在中斷後改過的匯出方案'


def test_export_digest_never_endorses_a_replacement_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    from pydantic import BaseModel

    _export_ready(tmp_path, monkeypatch)
    original_write = run.write_json_atomic
    computed: list[bytes] = []
    def replace_after_write(path: Path, value: BaseModel) -> None:
        original_write(path, value)
        if path.name == endpoint_run.EXPORTED_SCHEME_FILE:
            computed.append(path.read_bytes())
            path.write_bytes(b'{"swapped": "uncomputed scheme"}\n')
    monkeypatch.setattr(endpoint_run, 'write_json_atomic', replace_after_write)
    record = endpoint_run.run_endpoint(tmp_path)
    assert record.exported_scheme_sha256 == hashlib.sha256(computed[0]).hexdigest()
    assert record.exported_scheme_sha256 != run.file_sha256(tmp_path / endpoint_run.EXPORTED_SCHEME_FILE)


def test_endpoint_export_uses_the_scoring_purpose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _export_ready(tmp_path, monkeypatch)
    original = _small_scheme().model_copy(update={'purpose': 'home_theater'})
    scored_purpose = 'dedicated_two_channel_listening_room'
    model = _model(original)
    settings = load_material_gradient_settings(config_path('material_gradient.toml'))
    project = run.read_project(tmp_path).model_copy(update={'purpose': scored_purpose})
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    monkeypatch.setattr(endpoint_run, 'check_inputs', lambda *a, **kw: (original, model, settings))
    endpoint_run.run_endpoint(tmp_path)
    exported = Scheme.model_validate_json((tmp_path / endpoint_run.EXPORTED_SCHEME_FILE).read_bytes())
    assert exported.purpose == scored_purpose


def _interrupt_after_export(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import BaseModel

    original_write = run.write_json_atomic

    def interrupt(path: Path, value: BaseModel) -> None:
        if path.name == endpoint_run.ENDPOINT_FILE:
            raise KeyboardInterrupt
        original_write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(endpoint_run, 'write_json_atomic', interrupt)
        with pytest.raises(KeyboardInterrupt):
            endpoint_run.run_endpoint(folder)
    assert (folder / endpoint_run.EXPORTED_SCHEME_FILE).is_file()
    assert not (folder / endpoint_run.ENDPOINT_FILE).exists()


def test_unedited_export_after_interruption_can_finish_on_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _export_ready(tmp_path, monkeypatch)
    _interrupt_after_export(tmp_path, monkeypatch)
    original = (tmp_path / endpoint_run.EXPORTED_SCHEME_FILE).read_bytes()
    record = endpoint_run.run_endpoint(tmp_path)
    assert endpoint_run.read_endpoint(tmp_path) == record
    assert (tmp_path / endpoint_run.EXPORTED_SCHEME_FILE).read_bytes() == original


def test_edited_export_retry_explains_how_to_preserve_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _export_ready(tmp_path, monkeypatch)
    _interrupt_after_export(tmp_path, monkeypatch)
    exported = tmp_path / endpoint_run.EXPORTED_SCHEME_FILE
    edited = b'{"user": "keep my edits"}\n'
    exported.write_bytes(edited)
    with pytest.raises(ValueError, match='改名保留.*重試'):
        endpoint_run.run_endpoint(tmp_path)
    assert exported.read_bytes() == edited


@pytest.mark.parametrize('edited', (False, True))
def test_export_interruption_web_state_and_recovery_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: bool) -> None:
    from aosr.gui.gradient_plan import GradientRequest
    from tests.engine.test_gui_gradient_jobs import FakeLauncher, NAME, _data, _finish, _folder, _jobs

    data = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = _folder(data, view)
    _export_ready(folder, monkeypatch)
    _finish(data, launcher, view, 0)
    view = jobs.endpoint(str(view['job_id']))
    _interrupt_after_export(folder, monkeypatch)
    if edited:
        (folder / endpoint_run.EXPORTED_SCHEME_FILE).write_bytes(b'{"edited": true}\n')
    launcher.active.clear()
    reply = jobs.get(str(view['job_id']))
    assert reply['state'] == ('endpoint_blocked' if edited else 'endpoint_interrupted')
    actions = reply['actions']
    assert isinstance(actions, dict) and actions['endpoint'] is not edited
    if edited:
        assert 'scheme-endpoint.json' in str(reply['state_text'])
        assert '改名保留' in str(reply['state_text']) and '重試' in str(reply['state_text'])


def test_completion_validation_does_not_import_jax_into_the_web_process(tmp_path: Path) -> None:
    (tmp_path / run.RESULT_FILE).write_bytes(b'{}')
    source = ("import sys; from pathlib import Path; import aosr.gui.app; "
              "from aosr.gui.gradient_jobs import _completed_files; "
              "assert not _completed_files(Path(sys.argv[1]), endpoint=True); assert 'jax' not in sys.modules")
    done = subprocess.run([sys.executable, '-c', source, str(tmp_path)], cwd=tmp_path, env=_env(tmp_path),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
