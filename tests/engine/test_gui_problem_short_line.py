"""底列那一行的短句由伺服器組好（problem_text.py 的 _short_line，每條問題的 short；審查 #1459 第 5 條複查）。

切點只認伺服器自己寫的字：代號（家具、座位）裡的「；」與括號不切；伺服器寫的「；」、句尾括號說明、欄名的填法說明照切。
瀏覽器那一半（check_state.js 照印 short）在 test_gui_furniture_input_browser.py。
"""
from __future__ import annotations

from typing import cast

from aosr.gui.problem_text import OUTSIDE_ROOM, plain_problems
from aosr.reporting.validation import SchemeProblem, validate_scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES, relative_item
from tests.engine.test_scheme_furniture import _validation_document


def _rows(document: dict[str, object]) -> list[dict[str, object]]:
    return plain_problems(validate_scheme(document, capabilities=CAPABILITIES, directivity=DIRECTIVITY), document)


def test_a_furniture_id_with_a_semicolon_inside_the_message_is_not_cut() -> None:
    document = _validation_document("main")
    cast(list[dict[str, object]], document["furniture"])[0]["furniture_id"] = "桌；左"
    rows = _rows(document)
    assert [row["text"] for row in rows] == ["左聲道喇叭 → 主位：不符合擺位要求：直達路徑被家具 桌；左 擋住"]
    assert [row["short"] for row in rows] == ["左聲道喇叭 → 主位：不符合擺位要求：直達路徑被家具 桌；左 擋住"]


def test_a_seat_id_with_a_semicolon_in_the_field_name_is_not_cut() -> None:
    document = _validation_document("side")
    for point in cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"]):
        if point["receiver_id"] == "side":
            point["receiver_id"] = "側；後"
    rows = _rows(document)
    assert [row["short"] for row in rows] == ["左聲道喇叭 → 座位 側；後：不符合擺位要求：直達路徑被家具 desk 擋住"]


def test_a_furniture_id_with_a_closing_bracket_keeps_its_bracket() -> None:
    document = _validation_document("outside")
    cast(list[dict[str, object]], document["furniture"])[0]["furniture_id"] = "沙；發）"
    assert [row["short"] for row in _rows(document)] == ["第 1 件家具（沙發，沙；發））：超出房間接觸界線"]


def test_the_servers_own_semicolons_and_notes_are_still_cut() -> None:
    """伺服器自己寫的字照舊縮短：白話切在第一個「；」、拿掉句尾括號；欄名的填法說明切在「；」，後面的白話不寫。"""
    document = _validation_document("valid")
    problems = (
        SchemeProblem("speakers.left", "喇叭 left 必須在房間閉區間內"),
        SchemeProblem("scheme", "source_model.aim_m 不可與 source_m 重合"),
        SchemeProblem("scene.surface_zones_by_wall.x0.0.material.points.1.frequency_hz", "Input should be greater than 0"),
    )
    rows = plain_problems(problems, document)
    assert rows[0]["message"] == OUTSIDE_ROOM
    assert [row["short"] for row in rows] == [
        "左聲道喇叭：座標超出房間", "跟主位放在同一點", "x 起點牆材料構造 › 實測表第 2 列 › 量測頻率，Hz"]


def test_the_row_with_only_technical_details_has_no_short_line() -> None:
    document = {"furniture": [relative_item(furniture_id="座席")]}
    rows = plain_problems((SchemeProblem("furniture.0.placement.RoomPlacement.bottom_center_m", "Field required"),),
                          document)
    assert [row["text"] for row in rows] == [""]
    assert "short" not in rows[0]
