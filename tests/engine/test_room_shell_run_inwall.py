"""自訂房間低頻子行程（room_shell_run）收喇叭的兩個邊界：嵌牆喇叭差一點點穿到牆後、喇叭跟主聽位疊在一起。

房間是 test_room_shell 的 good_room（考卷自編的 5 × 4 × 3 公尺長方體加一片天雲），讀檔那一步換成直接給它；網格切到 20 Hz
（``max_frequency_hz`` 本來就是給考卷切小網格用的），只算一個頻點。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from aosr.geometry.room_shell import Placement, RoomShell
from aosr.reporting import room_shell_run
from aosr.reporting.room_shell_high_run import MIN_SPEAKER_SEAT_M
from tests.engine.test_room_shell import good_room
from tests.engine.test_room_shell_run_finite import run_main

_SMALL_MESH_HZ = 20.0


def _run(monkeypatch: pytest.MonkeyPatch, room: RoomShell) -> dict[str, object]:
    monkeypatch.setattr(room_shell_run, "read_rhino_room", lambda *_args: room)
    return room_shell_run.run({"model_path": "unused.3dm", "material_by_layer": {}},
                              max_frequency_hz=_SMALL_MESH_HZ, engine_commit="a" * 40)


def test_an_in_wall_speaker_just_behind_the_wall_still_gets_a_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5c 5-10：嵌牆喇叭的聲學中心因轉檔落在牆後 0.05 mm，匯入容差內照收（test_room_shell 有一題）；
    修前低頻拿原座標去網格取值，判在網格外丟「Point is outside of the mesh」，整份工作失敗。"""
    behind = Placement("SPK_INWALL", (-0.00005, 2.0, 1.2), (1.0, 0.0, 0.0))
    result = _run(monkeypatch, replace(good_room(), speakers=(behind,)))
    curves = result["curves"]
    assert isinstance(curves, list) and len(curves) == 1


def test_a_speaker_on_the_main_seat_is_refused_like_the_high_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 agy R2-04：喇叭跟主聽位放在同一點，匯入與低頻都不擋，低頻照算出一條隨網格漂的假曲線；
    高音那一支（room_shell_high_run）同一種模型會拒算、點名喇叭。"""
    room = good_room()
    on_seat = Placement("SPK_BOOKSHELF", room.seats[0].position, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="喇叭 1"):
        _run(monkeypatch, replace(room, speakers=(on_seat,)))


def test_a_speaker_on_the_main_seat_tells_the_page_how_to_fix_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """協調方追加（R2-04 那一句上得了畫面）：網頁把子行程錯誤輸出的最後幾行原樣顯示（gui/room_model.py 的 job）。
    拒算的原因要只是那一句白話（點名喇叭、講怎麼改）、非零離開、不寫結果檔；修前 main 不接 run 丟的錯，
    使用者看到的是 Python 追蹤訊息的尾巴（File …、ValueError: …）。"""
    room = good_room()
    on_seat = Placement("SPK_BOOKSHELF", room.seats[0].position, (1.0, 0.0, 0.0))
    code, out = run_main(monkeypatch, tmp_path, replace(room, speakers=(on_seat,)))
    err = capsys.readouterr().err.strip()
    assert isinstance(code, int) and code != 0, code
    assert err == f"喇叭 1 跟聽位幾乎在同一點（不到 {MIN_SPEAKER_SEAT_M * 100:.0f} 公分），請把其中一個移開", err
    assert "Traceback" not in err and "ValueError" not in err and not out.exists()


def test_a_library_error_is_shown_as_one_general_plain_sentence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    """協調方追加：不是我們寫給人看的那幾句（程式庫丟的英文，例如網格取值的「Point is outside of the mesh」）不原樣上畫面，
    一律改印一句通用的白話；英文原文不進錯誤輸出（網頁把它最後幾行原樣顯示）。非零離開、不寫結果檔。"""
    def outside(*_args: object, **_kwargs: object) -> object:
        raise ValueError("Point is outside of the mesh.")
    monkeypatch.setattr(room_shell_run, "solve_shell_responses", outside)
    code, out = run_main(monkeypatch, tmp_path, good_room())
    err = capsys.readouterr().err.strip()
    assert isinstance(code, int) and code != 0, code
    assert err == "低頻這一跑沒算成，房間模型可能有地方不對，請檢查後重新匯入", err
    assert "outside" not in err and "Traceback" not in err and not out.exists()
