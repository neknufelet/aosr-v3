"""建替身停止訊號落在外部驗證器裡的回歸測試（#1799）。"""
from __future__ import annotations

import signal
import sys
import time
from pathlib import Path


from tests.engine.test_gui_gradient_jobs import _exit, _wrapper


def test_wrapper_records_stop_when_child_keyboard_interrupt_escapes(tmp_path: Path) -> None:
    """建替身停止若在 Python 收尾時漏出 KeyboardInterrupt，仍要留下停止離開碼（#1810）。"""
    script = tmp_path / "child.py"
    script.write_text("""import pathlib
import signal
import sys
import time

def interrupt(signum, frame):
    raise KeyboardInterrupt

signal.signal(signal.SIGTERM, interrupt)
pathlib.Path(sys.argv[1]).write_text("ready")
time.sleep(60)
""", encoding="utf-8")
    process = _wrapper(tmp_path, [sys.executable, str(script), str(tmp_path / "ready")])
    deadline = time.monotonic() + 60
    while not (tmp_path / "ready").exists():
        assert time.monotonic() < deadline and process.poll() is None
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=60) == 0
    record = _exit(tmp_path)
    assert record.signals == (signal.SIGTERM,)
    assert record.exit_code == 3
