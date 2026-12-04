"""自訂房間低頻子行程（room_shell_run）不寫出不是有限數的結果檔（逐塊審主線第五步 agy R2-03）。

聲壓算出零（或不是有限數）時，修前照樣換成 -Infinity／NaN 寫進結果檔、離開碼 0：工作記成做完，網頁讀那一份時
回覆轉不成 JSON 變成 404，快取又一直重用那一份。這裡把解方程那一步換成回全零聲壓，房間與讀檔同
test_room_shell_run_inwall（考卷自編的 good_room）。"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr import runtime
from aosr.config.paths import config_path
from aosr.reporting import room_shell_run
from tests.engine.test_room_shell import good_room


def _silent(*_args: object, receivers: Sequence[object], frequencies_hz: Sequence[float], **_kwargs: object) -> NDArray[np.complex128]:
    return np.zeros((len(frequencies_hz), len(receivers)), dtype=np.complex128)


def _finite_json(text: str) -> bool:
    """讀得回來、而且沒有 NaN、Infinity 那幾個 JSON 本來沒有的字。"""
    found: list[str] = []
    json.loads(text, parse_constant=found.append)
    return not found


def test_a_silent_low_frequency_result_is_not_written_as_done(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    room = good_room()
    monkeypatch.setattr(room_shell_run, "read_rhino_room", lambda *_args: room)
    monkeypatch.setattr(room_shell_run, "solve_shell_responses", _silent)
    monkeypatch.setattr(runtime, "configure_calculation_jax", lambda: None)  # 不改這個考卷行程的 JAX 全域設定
    snapshot, out = tmp_path / "snapshot.json", tmp_path / "out" / "result.json"
    snapshot.write_text(json.dumps({"model_path": "unused.3dm", "material_by_layer": {}}), encoding="utf-8")
    try:
        code: int | None = room_shell_run.main([str(snapshot), "--out", str(out), "--engine-commit", "a" * 40,
                                                "--capabilities", str(config_path("capabilities.toml")),
                                                "--max-frequency-hz", "20"])
    except ValueError:
        code = None
    assert code != 0
    assert not out.exists() or _finite_json(out.read_text(encoding="utf-8"))
