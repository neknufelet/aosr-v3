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
    read_project = endpoint_run.read_project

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
