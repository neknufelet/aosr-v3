"""完成核對回歸情境；入口留在 test_gui_gradient_jobs，既有題目原文不動。"""
from __future__ import annotations

import subprocess
import threading
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from aosr.gui.gpu_status import PROBE_TIMEOUT_S
from aosr.gui.gradient_jobs import ActionRefused, GradientJob, GradientJobs, JobStep
from aosr.gui.gradient_plan import GradientRequest, plan_search
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_jobs import SETTINGS, _design, _finish, _folder, _jobs, _scheme, SEARCH

# 沿用 test_gui_gradient_jobs.test_two_web_processes_cannot_both_start 的 thread.join(timeout=60)。
WAIT_TIMEOUT = 60


def _job(jobs: GradientJobs) -> GradientJob:
    step = JobStep(kind='endpoint', unit=uuid.uuid4().hex, launched_at=0., argv=())
    job = GradientJob(job_id=uuid.uuid4().hex, scheme_id='probe', created_at=0., surrogate='unused', steps=(step,),
                      plan=plan_search(_scheme(), _design(SEARCH), GradientRequest(), SETTINGS))
    directory = jobs.root / job.job_id
    (directory / 'root').mkdir(parents=True)
    (directory / 'steps').mkdir()
    jobs._save(job)
    return job


def _setup(tmp_path: Path) -> tuple[GradientJobs, FakeLauncher, GradientJob, Path]:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job = _job(jobs)
    view = jobs.view(job)
    folder = _folder(tmp_path, view)
    (folder / 'scheme-endpoint.json').write_text('{}', encoding='utf-8')
    (folder / 'endpoint.json').write_text('{}', encoding='utf-8')
    _finish(tmp_path, launcher, view, 1)
    return jobs, launcher, job, folder


def _cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs, _, job, folder = _setup(tmp_path)
    child = Mock(return_value=subprocess.CompletedProcess([], 0, stdout='[true, null]'))
    monkeypatch.setattr(subprocess, 'run', child)
    assert jobs.get(job.job_id)['state'] == 'done'
    assert jobs.get(job.job_id)['state'] == 'done'
    assert jobs.listing()['jobs']
    assert child.call_count == 1, '相同內容的成功核對不准重開子行程'
    assert child.call_args.kwargs.get('timeout') == PROBE_TIMEOUT_S, '核對必須沿用載入 JAX 的逾時上限'
    (folder / 'scheme-endpoint.json').write_text('{"changed": true}', encoding='utf-8')
    assert jobs.get(job.job_id)['state'] == 'done'
    assert child.call_count == 2, '內容改了必須重核'


def _unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    jobs, launcher, job, folder = _setup(tmp_path)
    error = (subprocess.TimeoutExpired('probe', PROBE_TIMEOUT_S) if case == 'timeout'
             else subprocess.CalledProcessError(1, 'probe'))
    child = Mock(side_effect=error)
    monkeypatch.setattr(subprocess, 'run', child)
    views = [jobs.get(job.job_id), jobs.get(job.job_id)]
    jobs.listing()
    assert child.call_count == 1, '失敗或逾時的同一份內容不准重開子行程'
    for view in views:
        assert view['state'] == 'endpoint_failed', view
        assert '完成狀態一時核不出來' in str(view['state_text'])
        assert '改名' not in str(view['state_text'])
    jobs._exit_path(job.job_id, len(job.steps) - 1).unlink()
    assert jobs.get(job.job_id)['state'] == 'endpoint_interrupted'
    (folder / 'scheme-endpoint.json').write_text('{"changed": true}', encoding='utf-8')
    assert jobs.get(job.job_id)['state'] == 'endpoint_interrupted'
    assert child.call_count == 2, '內容改了才重新核對'
    assert not launcher.stopped


def _stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs, launcher, job, _ = _setup(tmp_path)
    live = _job(jobs)
    launcher.active.add(live.steps[-1].unit)
    entered, release, stopped, listed = (threading.Event() for _ in ('entered', 'release', 'stopped', 'listed'))
    errors: list[BaseException] = []

    def probe(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        entered.set()
        release.wait()
        return subprocess.CompletedProcess([], 0, stdout='[true, null]')

    def read() -> None:
        try:
            jobs.get(job.job_id)
        except BaseException as error:
            errors.append(error)

    def stop() -> None:
        try:
            assert jobs.stop(live.job_id)['state'] == 'endpoint_stopping'
        except (ActionRefused, AssertionError) as error:
            errors.append(error)
        finally:
            stopped.set()

    def listing() -> None:
        try:
            jobs.listing()
        except BaseException as error:
            errors.append(error)
        finally:
            listed.set()

    child = Mock(side_effect=probe)
    monkeypatch.setattr(subprocess, 'run', child)
    reader, stopper, lister = (threading.Thread(target=target) for target in (read, stop, listing))
    reader.start()
    try:
        assert entered.wait(timeout=WAIT_TIMEOUT)
        stopper.start()
        lister.start()
        assert stopped.wait(timeout=WAIT_TIMEOUT), '核對中的子行程鎖住停止鈕'
        assert listed.wait(timeout=WAIT_TIMEOUT), '同內容核對進行中，清單不准等待或重開'
        assert child.call_count == 1, '同內容同時只准一個子行程'
    finally:
        release.set()
        for thread in (reader, stopper, lister):
            if thread.ident is not None:
                thread.join(timeout=WAIT_TIMEOUT)
                assert not thread.is_alive()
    assert not errors, errors
    assert launcher.stopped == [live.steps[-1].unit]


def completion_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    if case == 'cached':
        _cached(tmp_path, monkeypatch)
    elif case == 'stop':
        _stop(tmp_path, monkeypatch)
    else:
        _unavailable(tmp_path, monkeypatch, case)
