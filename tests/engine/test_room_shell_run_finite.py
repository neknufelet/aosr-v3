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
from aosr.geometry.room_shell import RoomShell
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
    monkeypatch.setattr(room_shell_run, "read_room_file", lambda *_args: room)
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


def run_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, room: RoomShell) -> tuple[int | str, Path]:
    """照網頁起子行程那樣叫 main（讀檔換成直接給 ``room``、不改這個考卷行程的 JAX 全域設定）；回離開碼與結果檔路徑。
    main 自己把錯丟出來（子行程會帶著 Python 的追蹤訊息結束）時，回「丟出 <種類>」那一句。"""
    monkeypatch.setattr(room_shell_run, "read_room_file", lambda *_args: room)
    monkeypatch.setattr(runtime, "configure_calculation_jax", lambda: None)
    snapshot, out = tmp_path / "snapshot.json", tmp_path / "out" / "result.json"
    snapshot.write_text(json.dumps({"model_path": "unused.3dm", "material_by_layer": {}}), encoding="utf-8")
    try:
        return room_shell_run.main([str(snapshot), "--out", str(out), "--engine-commit", "a" * 40,
                                    "--capabilities", str(config_path("capabilities.toml")), "--max-frequency-hz", "20"]), out
    except ValueError as exc:
        return f"丟出 {type(exc).__name__}", out


def test_a_silent_result_tells_the_page_one_plain_sentence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                           capsys: pytest.CaptureFixture[str],
                                                           recwarn: pytest.WarningsRecorder) -> None:
    """協調方追加（R2-03 那一句上得了畫面）：網頁把子行程錯誤輸出的最後幾行原樣顯示（src/aosr/gui/room_model.py 的 job）。
    算不了的原因要只是那一句白話、非零離開、不寫結果檔；修前 main 不接 run 丟的錯，使用者看到的是 Python 追蹤訊息的尾巴。"""
    monkeypatch.setattr(room_shell_run, "solve_shell_responses", _silent)
    code, out = run_main(monkeypatch, tmp_path, good_room())
    err = capsys.readouterr().err.strip()
    assert isinstance(code, int) and code != 0, code
    assert err == "喇叭 1 到主聽位的聲壓有頻點算出零或不是有限的數，這一份不寫出結果", err
    assert "Traceback" not in err and "ValueError" not in err and not out.exists()
    # 子行程裡 numpy 取零的對數會往錯誤輸出多印兩行警告（考卷行程裡 pytest 把它收走，所以另外查）：那兩行也會上畫面。
    assert [str(item.message) for item in recwarn if issubclass(item.category, RuntimeWarning)] == []
