"""建替身停止訊號落在外部驗證器裡的回歸測試（#1799）。"""
from __future__ import annotations

import signal
from pathlib import Path

import pytest
from pydantic_core import SchemaError

from aosr.config.paths import config_path
from aosr.gradient import surrogate_build


def test_stop_swallowed_by_schema_builder_still_exits_as_stopped(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """停止在外部驗證器裡被包成 SchemaError 時，建模入口仍須回停止碼。"""
    def schema_build_after_stop(_args: object) -> int:
        try:
            surrogate_build.STOPS(signal.SIGTERM, None)
        except KeyboardInterrupt as error:
            raise SchemaError("停止落在驗證器建造中") from error
        raise AssertionError("停止訊號未打斷驗證器")

    monkeypatch.setattr(surrogate_build.STOPS, "requested", None)
    monkeypatch.setattr(surrogate_build.STOPS, "holding", False)
    monkeypatch.setattr(surrogate_build, "build", schema_build_after_stop)
    args = ["--scheme", str(tmp_path / "scheme.json"), "--work", str(tmp_path / "work"),
            "--slot", str(tmp_path / "slot"), "--capabilities", str(config_path("capabilities.toml"))]
    assert surrogate_build.main(args) == 3
    output = capsys.readouterr()
    assert "被停止" in output.err and "建替身失敗" not in output.err
