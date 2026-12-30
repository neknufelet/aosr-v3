"""#2088：03 材料與最佳化材料頁每一區算哪一類、叫什麼號碼，兩頁要逐區一樣（四類：程式挑、指定、初始材質、門窗；判不出的標待確認）。

03 頁拿 ``/api/zone-limits`` 回的 ``zone_tally``，最佳化材料頁拿預覽的 ``zone_map``。兩邊都跟 ``_zone_tally_room`` 手寫的答案逐區比，
不只比總數。考卷房全是合成的。03 畫面本身的格子在 ``test_gui_zone_overview_browser`` 真瀏覽器比同一份答案。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_areas import draft_zone_areas
from tests.engine import _zone_tally_room as room
from tests.engine._plan_page import plan_page
from tests.engine._zone_tally_room import CASES, NAME, Case, Record, Tally
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _jobs

# 最佳化材料頁每一列自己的做法：門窗在那一頁的列裡是保留原牆（門窗另由 tally 講）。
ROW_MODE = {"search": "search", "fixed": "fixed", "keep": "keep", "opening": "keep", "unknown": "unknown"}


def _from_zone_page(folder: Path, case: Case, *, faces: bool = True) -> Record:
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=folder)), base_url="http://localhost")
    reply = client.post("/api/zone-limits", json={"scheme": case.document, "design": case.design(), "include_face_labels": faces})
    assert reply.status_code == 200, reply.text
    return cast(Record, reply.json())


def _from_material_page(folder: Path) -> Record:
    return cast(Record, plan_page(_jobs(folder, FakeLauncher()), NAME)["zone_map"])


@pytest.mark.parametrize("name", CASES)
def test_both_pages_put_every_zone_in_the_same_class_under_the_same_label(name: str, tmp_path: Path) -> None:
    """抓：斜牆漏掉、沒貼東西的原牆或門窗算成指定、判不出的默默歸到別類、兩區互換（總數不變）、面字母或區號對不上。"""
    case = CASES[name]()
    case.write(tmp_path)
    data = _from_material_page(tmp_path)
    rows = cast(dict[str, list[Record]], data["walls"])
    assert {(wall, row["key"]): row["mode"] for wall, items in rows.items() for row in items} == {
        (wall, key): ROW_MODE[item["kind"]] for wall, zones in case.tally.items() for key, item in zones.items()}, "最佳化材料頁每一列"
    assert data["tally"] == case.tally, "最佳化材料頁的號碼與分類"
    limits = _from_zone_page(tmp_path, case)
    assert limits.get("zone_tally") == case.tally, "03 頁的號碼與分類"
    # 兩頁的面照同一個字母順序排。
    assert [face["wall"] for face in cast(list[Record], data["faces"])] == list(case.tally)
    assert list(cast(Tally, limits["zone_tally"])) == list(case.tally)


def test_the_34_zone_room_adds_up_to_four_classes() -> None:
    """答案自己先站得住：34 區＝程式挑 14＋指定 1＋初始材質 17＋門窗 2，沒有待確認。"""
    assert room.counts(room.eight_faces().tally) == {"search": 14, "fixed": 1, "keep": 17, "opening": 2, "unknown": 0}


def test_swapping_two_zones_changes_the_answer_although_the_totals_do_not(tmp_path: Path) -> None:
    """A-1（程式挑）與 A-3（初始材質）的做法對調：四類總數一樣，逐區答案不一樣。只比總數的考卷抓不到。"""
    case = room.eight_faces()
    front = dict(case.zones["x0"])
    front["auto1"] = front.pop("z1")
    swapped = Case(case.document, case.zones | {"x0": front}, case.answer)
    swapped.write(tmp_path)
    found = cast(Tally, _from_material_page(tmp_path)["tally"])
    assert room.counts(found) == room.counts(case.tally) and found != case.tally
    assert (found["x0"]["z1"]["kind"], found["x0"]["auto1"]["kind"]) == ("keep", "search")
    assert _from_zone_page(tmp_path, swapped)["zone_tally"] == found


def test_an_old_scheme_with_six_numbers_is_classified_too(tmp_path: Path) -> None:
    """六面折成六個阻抗數字的舊方案，有沒有切角兩頁都要分得出來（斜牆跟著側牆、那裡沒有材料可拿）；換過的那一面寫它的阻抗。"""
    for chamfered in (False, True):
        case, folder = room.folded_numbers(chamfered=chamfered), tmp_path / str(chamfered)
        case.write(folder)
        data = _from_material_page(folder)
        assert data["tally"] == case.tally
        row, = cast(dict[str, list[Record]], data["walls"])["y0"]
        assert (row["mode"], row["words"]) == ("fixed", "固定阻抗 50,000 Pa·s/m")
        assert _from_zone_page(folder, case)["zone_tally"] == case.tally


@pytest.mark.parametrize("entries", [5, ["x"], [{"area": "rectangle", "id": ["a"], "u_m": [0, 1], "v_m": [0, 1]}],
                                     [{"area": "rectangle", "u_m": [0, 1], "v_m": [0, 1]}]])
def test_a_draft_with_a_broken_zone_list_still_gets_its_answer(entries: object, tmp_path: Path) -> None:
    """改到一半的草稿某一面的分區寫壞了：限制檢查照舊講是哪一面讀不出來，分類那一格不給，不准整個請求失敗。"""
    case = room.shoebox()
    case.write(tmp_path)
    assert "zone_tally" in _from_zone_page(tmp_path, case)
    cast(Record, cast(Record, case.document["scene"])["surface_zones_by_wall"])["x0"] = entries
    reply = _from_zone_page(tmp_path, case)
    assert "zone_tally" not in reply and "讀不出來" in cast(list[str], reply["refusals"])[0]
    assert "讀不出來" in cast(str, reply["zone_tally_problem"])


def _missing_id(zones: Record, corner: str) -> None:
    del cast(list[Record], zones[corner])[0]["id"]


@pytest.mark.parametrize("corner", ["front_right", "front_left"])
@pytest.mark.parametrize("broken", [5, ["x"], None], ids=["not-a-list", "not-a-record", "missing-id"])
def test_a_broken_corner_draft_withholds_the_whole_tally_and_says_why(corner: str, broken: object, tmp_path: Path) -> None:
    """#2088 R1：斜牆的分區寫壞了，面清單只剩六面：不准拿那六面當全房的答案。六面照樣編、請求照樣 200，另外講為什麼沒有；改好就回到 34 區。"""
    case = room.eight_faces()
    case.write(tmp_path)
    draft = deepcopy(case.document)
    zones = cast(Record, cast(Record, cast(Record, draft["scene"])["plan"])["corner_zones"])
    if broken is None:
        _missing_id(zones, corner)
    else:
        zones[corner] = broken
    reply = _from_zone_page(tmp_path, Case(draft, case.zones, case.answer))
    assert "zone_tally" not in reply
    assert "斜牆" in cast(str, reply["zone_tally_problem"])
    assert set(cast(Record, reply["face_labels"])) == {"x0", "xL", "y0", "yL", "floor", "ceiling"}
    assert (reply["status"], reply["refusals"]) == ("checked", [])
    again = _from_zone_page(tmp_path, case)
    assert again["zone_tally"] == case.tally and "zone_tally_problem" not in again
    assert room.counts(case.tally) == {"search": 14, "fixed": 1, "keep": 17, "opening": 2, "unknown": 0}


def test_a_draft_that_cannot_be_read_leaves_the_tally_out_and_other_callers_see_no_change(tmp_path: Path) -> None:
    """設計設定讀不懂時不猜（03 寫無法確認）；沒要面字母的呼叫端回覆不多一格。"""
    case = room.shoebox()
    case.write(tmp_path)
    assert "zone_tally" in _from_zone_page(tmp_path, case)
    broken = Case(case.document, {"x0": {"z1": {"mode": "no-such-mode"}}}, case.answer)
    assert "zone_tally" not in _from_zone_page(tmp_path, broken)
    assert "zone_tally" not in _from_zone_page(tmp_path, case, faces=False)


def test_the_strips_beside_the_chamfered_corners_have_no_real_area() -> None:
    """前牆兩側那兩條（A-3、A-7，0.45 公尺寬）整條在 0.9 公尺切角外面：伺服器算的實際面積是 0；它們照樣算兩區，這裡只記事實。"""
    areas = draft_zone_areas(room.eight_faces().document)
    assert [areas[wall][key] for wall, key in room.NARROW_STRIPS] == [0.0, 0.0]
    assert [key for key, area in areas["x0"].items() if not area] == [key for _, key in room.NARROW_STRIPS]
