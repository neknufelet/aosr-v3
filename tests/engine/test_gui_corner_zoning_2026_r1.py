"""#2063 R1 審查退回的七項（#2026 第三棒）：後端那幾題。每一題在 H1（3df369a00）紅在那一項的行為上、修補後綠。

審查報告：``/tmp/review-2063-r1/report.md``。示範房同 ``_corner_zoning_2026_room``（前牆 4 m、深 5.6 m、高 2.8 m，
兩角各切 0.9 m；房間與材料都是考卷自編，不是客戶資料）。沒切的、整面斜牆的舊方案與正常流程的對照放在每一題裡面當
額外的斷言（不另開在 H1 也綠的題目）。這一支只匯入 H1 就有的名字，H1 收集得到每一題。
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from tests.engine._corner_zoning_2026_room import Front, treated_document, write_demo, zoned_document

Doc = dict[str, object]
FRONTS: tuple[Front, ...] = ("x0", "xL", "y0", "yL")
CORNERS = ("front_left", "front_right", "back_left", "back_right")
# 給人看的字裡不能出現的角名代號。
CORNER_CODES = CORNERS


def _scene(doc: Doc) -> dict[str, object]:
    return cast(dict[str, object], doc["scene"])


def _plan(doc: Doc) -> dict[str, object]:
    return cast(dict[str, object], _scene(doc)["plan"])


def _zones(doc: Doc) -> dict[str, list[dict[str, object]]]:
    return cast(dict[str, list[dict[str, object]]], _plan(doc)["corner_zones"])


def _client(folder: Path) -> TestClient:
    write_demo(folder)
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=folder)), base_url="http://127.0.0.1",
                      raise_server_exceptions=False)


def _post(client: TestClient, path: str, body: object) -> tuple[int, dict[str, object]]:
    reply = client.post(path, json=body)
    return reply.status_code, cast(dict[str, object], reply.json())


def four_corners(front: Front, scheme_id: str = "demo-r1-four") -> Doc:
    """前後四角各切 0.9 m、每一角分上下兩區、下面那一區貼棉（同審查 ``allcorners.py``）。"""
    doc = treated_document(front, "front", scheme_id=scheme_id)
    back = _plan(treated_document(front, "back"))
    _zones(doc).update(cast(dict[str, list[dict[str, object]]], back["corner_zones"]))
    for side in ("left", "right"):
        _plan(doc)[f"back_{side}"] = back[f"back_{side}"]
    return doc


# ---- 第 1 項：01 暫時改成不合法的平面或房間，分區與做法不能被當成取消斜牆清掉 ----

def _short(doc: Doc, wall: str) -> Doc:
    """把 ``wall`` 那一面牆用切角吃到只剩 0.2 m（前牆、後牆寬 4 m；側牆深 5.6 m），平面不合法。"""
    draft = copy.deepcopy(doc)
    plan = _plan(draft)
    if wall in ("front", "back"):
        for side in ("left", "right"):
            plan[f"{wall}_{side}"] = {"along_end_m": 1.9, "along_side_m": 0.9}
    else:
        plan[f"front_{wall}"] = {"along_end_m": 0.9, "along_side_m": 2.6}
        plan[f"back_{wall}"] = {"along_end_m": 0.9, "along_side_m": 2.8}
    return draft


@pytest.mark.parametrize("front", FRONTS)
def test_an_invalid_plan_on_the_way_keeps_every_corner_zone(tmp_path: Path, front: Front) -> None:
    """四角都切、都分區：前牆、後牆、左右側牆任一面暫時被切角吃到太短（或房高填到範圍外），縮放那一支一角都不拿掉、
    一區都不動（修前四角全列進 ``dropped``，01 跟著把分區與 03 做法清掉）。合法的單角歸零照舊只拿掉那一角；
    斜邊改得比最短牆長短、兩條腿都還在的那一角不算歸零，分區留著。"""
    doc = four_corners(front)
    with _client(tmp_path) as client:
        assert client.post("/api/plan", json=doc).status_code == 200
        for wall in ("front", "back", "left", "right"):
            draft = _short(doc, wall)
            assert client.post("/api/plan", json=draft).status_code == 422, wall
            assert _post(client, "/api/corner-zone-resize", draft) == (200, {"zones": {}, "dropped": []}), (front, wall)
        tall = copy.deepcopy(doc)
        cast(dict[str, float], _scene(tall)["room_m"])["Lz"] = 0.5
        assert _post(client, "/api/corner-zone-resize", tall) == (200, {"zones": {}, "dropped": []}), front
        for corner in CORNERS:
            gone = copy.deepcopy(doc)
            _plan(gone)[corner] = {"along_end_m": 0.0, "along_side_m": 0.0}
            status, reply = _post(client, "/api/corner-zone-resize", gone)
            assert status == 200 and reply["dropped"] == [corner] and reply["zones"] == {}, (front, corner, reply)
        tiny = copy.deepcopy(doc)
        _plan(tiny)["front_left"] = {"along_end_m": 0.3, "along_side_m": 0.3}  # 斜邊 0.42 m，短於最短牆長 0.5 m
        assert _post(client, "/api/corner-zone-resize", tiny) == (200, {"zones": {}, "dropped": []}), front
        assert _post(client, "/api/corner-zone-resize", doc) == (200, {"zones": {}, "dropped": []})
