"""以真行程跑命令列身分，經網頁／搜尋的開行程邊界回讀設定。"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import astuple
from pathlib import Path
from unittest.mock import patch

import aosr
from aosr import runtime

_CPU_PIN_VARS = ('NPY_DISABLE_CPU_FEATURES', 'OPENBLAS_CORETYPE', runtime.XLA_FLAGS_VAR)


def snapshot() -> dict[str, object]:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.reporting.import_closure import environment_digest
    from aosr.reporting.physics_identity import physics_identity
    from aosr.reporting.modal_diagnosis import modal_identity
    return {
        'settings': runtime.jax_settings(), 'environment': environment_digest(),
        'physics': physics_identity(capabilities=load_capabilities(config_path('capabilities.toml')),
                                    directivity=load_directivity_defaults(config_path('directivity_defaults.toml'))),
        'modal': modal_identity(), 'package': str(Path(str(aosr.__file__)).resolve()),
        'pins': {name: os.environ[name] for name in _CPU_PIN_VARS if name in os.environ},
        # 低頻有限元素裝置（#1639）：這三條開行程的路沒交裝置，父子兩邊都要是「沒寫＝舊的單緒處理器」，子行程不准自己長出裝置。
        'fem': list(astuple(runtime.fem_compute())),
    }


def child(output: Path) -> None:
    from aosr.config.paths import config_path
    from aosr.reporting import scheme_cli
    assert 'jax' not in sys.modules
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exit_code = scheme_cli.main(['identity', '--capabilities', str(config_path('capabilities.toml'))])
        assert exit_code == 0
    cold = snapshot()
    assert 'jax' not in sys.modules
    import jax
    assert getattr(jax.config, 'jax_platforms') == 'cpu' and getattr(jax.config, 'jax_enable_x64') is True
    assert snapshot() == cold
    assert f"物理身分 {cold['physics']}" in printed.getvalue().splitlines()
    output.write_text(json.dumps(cold))


def parent(route: str, directory: Path) -> None:
    from aosr.config.paths import config_path
    runtime.configure_calculation_jax()
    cold = snapshot()
    import jax
    assert getattr(jax.config, 'jax_platforms') == 'cpu' and getattr(jax.config, 'jax_enable_x64') is True
    assert snapshot() == cold
    assert runtime.jax_settings(env={runtime.PLATFORMS_VAR: 'wrong', runtime.ENABLE_X64_VAR: 'false'}) == ('cpu', True)
    output = directory / 'child.json'
    runner = (sys.executable, '-B', str(Path(__file__).resolve()), 'child', str(output))
    pins = cold['pins']
    # 跟正式 child_process_env 同一組參數（#1639 多了 fem）：替身少收一格，開行程的那一行就先爆，考不到子行程。
    def pinned_env(*, threads: int | None = None, env: Mapping[str, str] | None = None,
                   fem: runtime.FemCompute | None = None, jax_cache_dir: Path | None = None) -> dict[str, str]:
        child = runtime.child_process_env(threads=threads, env=env, fem=fem, jax_cache_dir=jax_cache_dir)
        child.update({name: os.environ[name] for name in _CPU_PIN_VARS if name in os.environ})
        return child
    if route == 'job-manager-start':
        os.environ['XDG_CACHE_HOME'] = str(directory / 'xdg-cache')
        from aosr.gui.jobs import JobManager
        manager = JobManager(directory, runner, 'test', config_path('capabilities.toml'))
        with patch('aosr.gui.jobs.child_process_env', pinned_env):
            state = manager.start(directory / 'scheme.json')
        process = manager.processes[str(state['run_id'])]
        exit_code = process.wait(timeout=30)
        assert exit_code == 0
        manager.get(str(state['run_id']))
    elif route == 'subprocess-compute-spawn':
        from aosr.search.worker import SubprocessCompute
        compute = SubprocessCompute(capabilities_path=config_path('capabilities.toml'),
                                    engine_commit='test', search_id='test', fem_root=directory)
        with patch('aosr.search.worker.child_process_env', pinned_env):
            process = compute._spawn(runner, directory / 'child.stderr')
        exit_code = process.wait(timeout=30)
        assert exit_code == 0
    else:
        from aosr.search.modal_attach import _compute
        from aosr.search.modal_record import ModalRole, RoleInput
        item = RoleInput(ModalRole(role='baseline'), None, directory / 'scheme.json', directory / 'unused.json')
        with patch('aosr.search.modal_attach.child_process_env', pinned_env):
            exit_code = _compute(item, directory / 'unused.json', cache_dir=directory, lock_fd=None, runner=runner)
            assert exit_code == 0
    found = json.loads(output.read_text())
    assert found == json.loads(json.dumps(cold)), (cold, found)
    assert found['pins'] == pins
    sys.stdout.write(json.dumps(found) + '\n')


if __name__ == '__main__':
    child(Path(sys.argv[2])) if sys.argv[1] == 'child' else parent(sys.argv[1], Path(sys.argv[2]))
