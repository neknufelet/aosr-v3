"""畫面考卷提早離開時，等放行的假計算也要收掉。"""
from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest
from playwright.sync_api import Browser

from aosr.gui.jobs import _proc_stat
from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import open_example_scheme, set_room
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _copy_runner, _open, _serve, browser as browser, result as result


def test_copy_runner_is_reaped_when_save_exam_exits_early(
    tmp_path: Path, browser: Browser, result: SchemeResult,
) -> None:
    pid = None
    identity = None
    try:
        with pytest.raises(RuntimeError, match="考卷故意在放行前中斷"), \
                _serve(tmp_path, _copy_runner(tmp_path, result, wait=True)) as base, \
                _open(browser, f"{base}/") as watched:
            open_example_scheme(page := watched.page, base, tmp_path)
            with page.expect_response(lambda response: response.url == f"{base}/api/runs"
                                      and response.request.method == "POST") as started:
                in_step(page, "#calculate").click()
            run_id = started.value.json()["run_id"]
            state = page.request.get(f"{base}/api/runs/{run_id}").json()
            pid = int(state["pid"])
            identity = _proc_stat(pid)
            assert state["status"] == "running" and identity is not None
            assert identity[2] == state["proc_start_ticks"]
            script = os.fsencode(tmp_path / "copy-result.py")
            assert script in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            set_room(page, "Lx", "5.5")
            page.wait_for_function("openedId === 'example-2' && !formHasEdits()")
            raise RuntimeError("考卷故意在放行前中斷")
        assert not Path(f"/proc/{pid}").exists(), f"copy-result.py 子行程 {pid} 尚未回收"
    finally:
        # 必紅跑法也要收乾淨，只處理本題確認過身分的子行程。
        if pid is not None and identity is not None and (current := _proc_stat(pid)) is not None and current[1:] == identity[1:]:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
