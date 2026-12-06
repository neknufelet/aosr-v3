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
    monkeypatch.setattr(room_shell_run, "read_room_file", lambda *_args: room)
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
    """協調方追加（R2-04 那一句上得了畫面）：網頁把子行程錯誤輸出的最後幾行原樣顯示（src/aosr/gui/room_model.py 的 job）。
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


def test_a_failed_run_keeps_the_full_trace_beside_the_result_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    """協調方追加：錯誤輸出只剩一句白話之後，查錯要的英文原文與追蹤訊息改寫進結果檔旁的 ``<結果檔同名>.trace.log``
    （網頁給子行程的 --out 是 results/<代號>.json），不能就此不見；錯誤輸出裡照樣沒有。"""
    def outside(*_args: object, **_kwargs: object) -> object:
        raise ValueError("Point is outside of the mesh.")
    monkeypatch.setattr(room_shell_run, "solve_shell_responses", outside)
    code, out = run_main(monkeypatch, tmp_path, good_room())
    err = capsys.readouterr().err
    trace = out.with_suffix(".trace.log")
    assert isinstance(code, int) and code != 0, code
    assert trace.is_file(), sorted(path.name for path in tmp_path.rglob("*"))
    kept = trace.read_text(encoding="utf-8")
    assert "Point is outside of the mesh." in kept and "Traceback" in kept, kept
    assert "outside" not in err and "Traceback" not in err, err


def test_a_room_too_big_for_the_solver_says_so_and_what_to_do(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    """協調方追加：系統矩陣非零格數超過 PARDISO（解方程的函式庫）32 位元索引的上限時，修前印的是通用那一句（說模型可能
    有地方不對，其實是房間太大）。考卷把上限換成 0（小房間也超過），看錯誤輸出是「太大」那一句、講使用者做得到的改法。"""
    monkeypatch.setattr(room_shell_run, "_PARDISO_INDEX_LIMIT", 0, raising=False)
    code, out = run_main(monkeypatch, tmp_path, good_room())
    err = capsys.readouterr().err.strip()
    assert isinstance(code, int) and code != 0, code
    assert err == ("這個房間對低頻計算太大了（網格照房間大小與造型細節切，這一頁沒有可以調粗的設定）；"
                   "請在 Rhino 裡拿掉不需要的小造型、簡化模型後重新上傳"), err
    assert not out.exists()


def test_running_out_of_memory_says_so_and_what_to_do(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """協調方追加：記憶體不夠（MemoryError）時，修前印的是通用那一句（說模型可能有地方不對）。"""
    def no_memory(*_args: object, **_kwargs: object) -> object:
        raise MemoryError
    monkeypatch.setattr(room_shell_run, "solve_shell_responses", no_memory)
    code, out = run_main(monkeypatch, tmp_path, good_room())
    err = capsys.readouterr().err.strip()
    assert isinstance(code, int) and code != 0, code
    assert err == ("這台電腦記憶體不夠算這一跑：先等別頁正在跑的計算算完、或把它停掉，再按一次「算低頻」；"
                   "還是不夠就在 Rhino 裡拿掉不需要的小造型、簡化模型後重新上傳"), err
    assert not out.exists()
