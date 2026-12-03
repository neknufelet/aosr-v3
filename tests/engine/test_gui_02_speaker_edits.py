"""02 喇叭和座位頁兩條會卡住或算錯的路（逐塊審主線第一步，另一位審查者 agy 試審 02 找到、雲端重跑跑得出來）。

- A1：方案還沒設喇叭（範本建的新方案）就按「工作／聆聽模式」：頁面照例接著叫「喇叭高度跟擺法走」，伺服器丟
  「先勾選喇叭設定」，模式整件失敗。沒設喇叭時沒有擺法可跟，應該照常換模式。
- A3：窄長房、喇叭離前牆比離側牆遠：前牆預設照「喇叭中點最近的牆」猜成側牆，01 整場朝側牆搜、02 鎖死。
  主位面向哪面牆，那面就是前牆；面向定不出才退回最近的牆。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from aosr.gui.wall_words import front_wall_guess
from aosr.reporting.scheme import scheme_from_document
from tests.engine import _furniture_cases as cases
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_app import _app

Doc = dict[str, object]


def _edit(client: TestClient, document: Doc, action: str, value: object) -> Doc:
    response = client.post("/api/input-edit", json={"scheme": document, "action": action, "value": value})
    assert response.status_code == 200, response.text
    return cast(Doc, response.json()["scheme"])


def test_a_mode_on_a_scheme_without_speakers_just_changes_the_mode(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        document = cases.document()
        assert document.get("speaker_setup") is None
        moved = _edit(client, document, "shortcut", "working")
        followed = _edit(client, moved, "follow_mount_height", True)
        assert followed == moved


def test_a_narrow_room_takes_the_wall_the_seat_faces_as_the_front(tmp_path: Path) -> None:
    document = cases.document()
    document["scene"] = {**cast(Doc, document["scene"]), "room_m": {"Lx": 3.2, "Ly": 6.0, "Lz": 3.0}}
    document["speakers"] = {"left": {"x": 0.8, "y": 4.2, "z": 1.2}, "right": {"x": 2.4, "y": 4.2, "z": 1.2}}
    points = cast(list[Doc], cast(Doc, document["receiver_set"])["points"])
    points[0]["position_m"] = [1.6, 2.0, 1.2]
    points[1]["position_m"] = [1.7, 2.0, 1.2]
    scheme = scheme_from_document(document)
    # 喇叭中點 (1.6, 4.2)：離 x0 1.6 m、離 yL 1.8 m；主位在 y 2.0 面向 +y，前牆是 yL。
    assert front_wall_guess(scheme) == "yL"
