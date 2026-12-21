"""#2063 R1 審查退回的七項（#2026 第三棒）：後端那幾題。每一題在 H1（3df369a00）紅在那一項的行為上、修補後綠。

審查報告：``/tmp/review-2063-r1/report.md``。示範房同 ``_corner_zoning_2026_room``（前牆 4 m、深 5.6 m、高 2.8 m，
兩角各切 0.9 m；房間與材料都是考卷自編，不是客戶資料）。沒切的、整面斜牆的舊方案與正常流程的對照放在每一題裡面當
額外的斷言（不另開在 H1 也綠的題目）。這一支只匯入 H1 就有的名字，H1 收集得到每一題。
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Literal, cast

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


# ---- 第 2 項：03 的切線跟原方案不同（或改回整面），限制檢查與開跑預覽不能回 500、給人看的字不露角名代號 ----

def _texts(value: object) -> list[str]:
    """回覆裡給人看的字（帶中文的字串值；字典的鍵是牆面代號、不算）。"""
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return [value] if isinstance(value, str) and any("\u4e00" <= char <= "\u9fff" for char in value) else []


def _cross_folder(folder: Path, front: Front, ends: str, side: str, variant: str) -> tuple[Doc, Doc]:
    """原方案兩角都切在 1.2 m（``shift`` 那一角改切在 1.0 m）；設計方案 ``side`` 那一角：``whole`` 改回整面一塊 auto1
    交給搜尋、``one`` 一個矩形蓋滿整面固定貼棉、``shift`` 照原來的 1.2 m 兩區（跟原方案的線不同）。"""
    from aosr.gui.zone_design import DesignSettings, write_design
    from aosr.reporting.scheme import Scheme
    from tests.engine._corner_zoning_2026_room import corner_design

    ends_ = cast("Literal['front', 'back']", ends)
    raw = treated_document(front, ends_, scheme_id="demo-r1-cross")
    old = zoned_document(front, ends_, scheme_id="demo-r1-original")
    corner = f"{ends}_{side}"
    setup = corner_design(ends_, scheme_id="demo-r1-cross")
    setup["original_scheme_id"] = "demo-r1-original"
    zones = cast(dict[str, dict[str, object]], setup["zones"])
    zones["ceiling"] = {"whole_wall": {"mode": "search"}}
    cells = _zones(raw)[corner]
    if variant == "shift":
        low, high = _zones(old)[corner]
        cast(list[float], low["v_m"])[1] = cast(list[float], high["v_m"])[0] = 1.0
    elif variant == "whole":
        cells[:] = [dict(cells[1], v_m=[0.0, 2.8])]
        zones[corner] = {"auto1": {"mode": "search", "max_depth_m": 0.15}}
    else:
        cells[:] = [dict(cells[0], v_m=[0.0, 2.8])]
        zones[corner] = {"z1": {"mode": "fixed"}}
    (folder / "schemes").mkdir(parents=True, exist_ok=True)
    for doc in (raw, old):
        scheme = Scheme.model_validate(doc)
        (folder / "schemes" / f"{scheme.scheme_id}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(folder, DesignSettings.model_validate(setup), Scheme.model_validate(raw))
    return raw, setup


CROSS_CASES = [(FRONTS[index % 4], ends, side, variant) for index, (ends, side, variant) in enumerate(
    (ends, side, variant) for variant in ("whole", "shift", "one") for ends in ("front", "back") for side in ("left", "right"))]


@pytest.mark.parametrize(("front", "ends", "side", "variant"), CROSS_CASES)
def test_a_cut_across_the_original_line_answers_without_corner_codes(tmp_path: Path, front: Front, ends: str, side: str,
                                                                     variant: str) -> None:
    """原方案斜牆切在 1.2 m，03 把一角改回整面、改成一整塊固定、或原方案那一角切在別的高度：``/api/zone-limits`` 與
    ``/api/gradient/schemes/.../plan`` 都要答（修前兩支 500 ``KeyError: 'front_left'``），給人看的字不露角名代號。"""
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    raw, setup = _cross_folder(tmp_path, front, ends, side, variant)
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        limits = client.post("/api/zone-limits", json={"scheme": raw, "design": setup, "include_candidate_rows": True,
                                                       "include_face_labels": True})
        plan = client.post("/api/gradient/schemes/demo-r1-cross/plan", json={"device": "cpu"})
    for reply in (limits, plan):
        assert reply.status_code in (200, 400, 409, 422), (variant, reply.status_code, reply.text[:300])
        leaked = [text for text in _texts(reply.json()) if any(code in text for code in CORNER_CODES)]
        assert not leaked, (variant, leaked)
    assert limits.status_code == 200, limits.text[:300]
