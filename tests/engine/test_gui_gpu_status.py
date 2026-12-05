"""#1591（老闆 12-03：「如果沒有使用顯卡，就提醒我們」）：網頁開機查顯卡，接不上就每一頁頂列都掛一句提醒。

考卷不碰跑考卷那台機器真的顯卡：查法換成假的，或把子行程換成假的回覆。
"""
from __future__ import annotations

import ast
import subprocess
import threading
import time
from pathlib import Path

import pytest
from playwright.sync_api import Browser, expect
from starlette.testclient import TestClient

from aosr import runtime
from aosr.gui.app import STATIC, GuiSettings, create_app
from aosr.gui.gpu_status import GpuStatus, GpuWatch, judged, probe_gpu
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser

__all__ = ["browser"]
WAIT_S = 10.0
PAGES = ("/", "/search-start", "/gradient", "/materials", "/searches", "/params")
WARNING = "顯卡沒接上：計算程式看不到顯卡（只看到 cpu），用顯卡的計算會報錯停下；要用處理器請改設定（低頻在「所有參數」頁）"


def _settled(watch: GpuWatch) -> dict[str, object]:
    deadline = time.monotonic() + WAIT_S
    while (view := watch.view())["state"] == "checking":
        assert time.monotonic() < deadline, view
        time.sleep(0.01)
    return view


@pytest.mark.parametrize(("backend", "nvmath", "ok", "words"), [
    ("gpu", True, True, "接上了"), ("cpu", True, False, "只看到 cpu"), ("gpu", False, False, "nvmath"),
    ("cpu", False, False, "看不到顯卡"),
])
def test_judged_warns_unless_jax_sees_the_gpu_and_the_solver_package_is_there(
        backend: str, nvmath: bool, ok: bool, words: str) -> None:
    status = judged(backend, nvmath)
    assert status.ok is ok and words in status.message


def _fake_run(monkeypatch: pytest.MonkeyPatch, *, stdout: str = "", stderr: str = "", code: int = 0,
              error: BaseException | None = None) -> list[dict[str, str]]:
    seen: list[dict[str, str]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs["env"]
        assert isinstance(env, dict)
        seen.append(env)
        if error is not None:
            raise error
        return subprocess.CompletedProcess(args=argv, returncode=code, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_probe_asks_a_child_with_the_gpu_worker_settings_and_no_preallocation(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_run(monkeypatch, stdout='{"backend": "gpu", "nvmath": true}\n')
    assert probe_gpu() == GpuStatus(True, "顯卡接上了")
    env = seen[0]
    assert env[runtime.PLATFORMS_VAR] == "cuda,cpu" and env[runtime.ENABLE_X64_VAR] == runtime.TRUE_TEXT
    assert env[runtime.XLA_PREALLOCATE_VAR] == runtime.FALSE_TEXT


@pytest.mark.parametrize(("stdout", "stderr", "code", "words"), [
    ('{"backend": "cpu", "nvmath": true}\n', "", 0, "只看到 cpu"),
    ("", "RuntimeError: Unable to initialize backend 'cuda'\n", 1, "Unable to initialize backend 'cuda'"),
    ("", "", 1, "沒有輸出"),
    ("不是 JSON\n", "", 0, "讀不懂"),
    ('{"backend": "gpu"}\n', "", 0, "讀不懂"),
])
def test_probe_turns_every_failure_into_a_warning(monkeypatch: pytest.MonkeyPatch, stdout: str, stderr: str, code: int,
                                                  words: str) -> None:
    _fake_run(monkeypatch, stdout=stdout, stderr=stderr, code=code)
    status = probe_gpu()
    assert not status.ok and words in status.message


@pytest.mark.parametrize(("error", "words"), [(subprocess.TimeoutExpired(cmd="python", timeout=1), "秒沒回"),
                                              (OSError("沒有這支程式"), "開不起來")])
def test_probe_that_cannot_run_is_a_warning(monkeypatch: pytest.MonkeyPatch, error: BaseException, words: str) -> None:
    _fake_run(monkeypatch, error=error)
    status = probe_gpu()
    assert not status.ok and words in status.message


def test_watch_without_a_check_stays_silent() -> None:
    assert GpuWatch(None).view() == {"state": "off", "warning": None}


def test_watch_reports_checking_then_the_verdict() -> None:
    gate = threading.Event()

    def slow() -> GpuStatus:
        gate.wait(WAIT_S)
        return judged("cpu", True)

    watch = GpuWatch(slow)
    assert watch.view() == {"state": "checking", "warning": None}
    gate.set()
    assert _settled(watch) == {"state": "warn", "warning": WARNING}
    assert _settled(GpuWatch(lambda: judged("gpu", True))) == {"state": "ok", "warning": None}


def test_a_check_that_crashes_still_warns() -> None:
    def broken() -> GpuStatus:
        raise ValueError("壞了")

    view = _settled(GpuWatch(broken))
    assert view["state"] == "warn" and "壞了" in str(view["warning"])


def test_api_serves_the_startup_check(tmp_path: Path) -> None:
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gpu_check=lambda: judged("cpu", True)))
    with TestClient(app, base_url="http://localhost") as client:
        deadline = time.monotonic() + WAIT_S
        while (reply := client.get("/api/gpu-status").json())["state"] == "checking":
            assert time.monotonic() < deadline
            time.sleep(0.01)
    assert reply == {"state": "warn", "warning": WARNING}


def test_the_real_entry_hands_the_real_check_to_the_app() -> None:
    """抓正式入口（python -m aosr.gui）忘了交查法：交了才會查，不交頂列永遠不提醒。"""
    tree = ast.parse((STATIC.parent / "__main__.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "GuiSettings"]
    assert len(calls) == 1
    given = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    check = given.get("gpu_check")
    assert isinstance(check, ast.Name) and check.id == probe_gpu.__name__


def test_every_page_shows_the_warning_in_the_top_bar(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path, gpu_check=lambda: judged("cpu", True)) as base, \
            _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        for path in PAGES:
            page.goto(base + path)
            warn = page.locator(".app-top .gpu-warn")
            expect(warn).to_have_text(WARNING)
            expect(warn).to_be_visible()
            assert warn.get_attribute("role") == "alert" and warn.get_attribute("title") == WARNING
        page.locator(".app-top").screenshot(path=str(tmp_path / "gpu-warning-top.png"))
        _assert_quiet(watched)


def test_no_warning_when_the_gpu_is_connected(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path, gpu_check=lambda: judged("gpu", True)) as base, \
            _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        with page.expect_response(lambda response: response.url.endswith("/api/gpu-status")):
            page.goto(base + "/materials")
        page.wait_for_timeout(200)
        expect(page.locator(".app-top .gpu-warn")).to_have_count(0)
        _assert_quiet(watched)
