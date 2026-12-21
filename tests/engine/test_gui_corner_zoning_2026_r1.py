"""#2063 R1 審查退回的七項（#2026 第三棒）：後端那幾題。每一題在 H1（3df369a00）紅在那一項的行為上、修補後綠。

依據 PR #2063 的 R1 審查意見。示範房同 ``_corner_zoning_2026_room``（前牆 4 m、深 5.6 m、高 2.8 m，
兩角各切 0.9 m；房間與材料都是考卷自編，不是客戶資料）。沒切的、整面斜牆的舊方案與正常流程的對照放在每一題裡面當
額外的斷言（不另開在 H1 也綠的題目）。這一支只匯入 H1 就有的名字，H1 收集得到每一題。
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import cache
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


# ---- 第 3 項：原方案那一角分了區、設計那一角沒分區，04 原牆基準不能把原方案貼的東西弄丟、誤報「一樣」 ----

PAIRS: tuple[tuple[Front, str, str], ...] = tuple(
    (front, ends, side) for front in FRONTS for ends in ("front", "back") for side in ("left", "right"))


def _original_of(original: Doc, design: Doc) -> object:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.gui.zone_result import original_walls
    from aosr.reporting.scheme import Scheme

    return original_walls(Scheme.model_validate(original), Scheme.model_validate(design),
                          capabilities=load_capabilities(config_path("capabilities.toml")),
                          directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


@pytest.mark.parametrize(("front", "ends", "side"), PAIRS)
def test_an_original_zoned_corner_left_whole_in_the_design_is_refused_or_kept(front: Front, ends: str, side: str) -> None:
    """原方案兩角都切在 1.2 m、下面那一區貼棉；設計那一角沒分區（跟著側牆）。原方案沒有一區蓋滿整面，基準照六面
    「切線劃過設計的整面這一區」那一句拒收（修前那一角被略過、改跟側牆，``corner_changed`` 假、04 誤報一樣）。
    原方案那一角是蓋滿整面的一塊貼棉時，基準那一角就是那一塊棉、算動過（同原方案整面給一種材質）。同一處切法的對照照舊推得出來、照舊算動過。"""
    from aosr.gui.wall_words import CORNER_WORDS
    from aosr.gui.zone_design import DesignSettings
    from aosr.gui.zone_result import BaselineRefused, OriginalWalls, derive_baseline
    from aosr.reporting.scheme import Scheme

    ends_ = cast("Literal['front', 'back']", ends)
    corner = f"{ends}_{side}"
    original = treated_document(front, ends_, scheme_id="demo-r1-original")
    setup = DesignSettings.model_validate({"scheme_id": "demo-r1-design", "original_scheme_id": "demo-r1-original",
                                           "zones": {}})
    same = zoned_document(front, ends_, scheme_id="demo-r1-design")
    kept = derive_baseline(Scheme.model_validate(same), cast(OriginalWalls, _original_of(original, same)), settings=setup)
    assert kept.corner_changed and any(row.corner == corner and row.zone_id == "z1" and row.design != row.baseline
                                       for row in kept.corners)
    design = copy.deepcopy(same)
    del _zones(design)[corner]
    with pytest.raises(BaselineRefused) as refused:
        derive_baseline(Scheme.model_validate(design), cast(OriginalWalls, _original_of(original, design)), settings=setup)
    text = str(refused.value)
    assert CORNER_WORDS[corner] in text and "「整面」這一區" in text and not any(code in text for code in CORNER_CODES), text
    one = copy.deepcopy(original)
    low = _zones(one)[corner][0]
    _zones(one)[corner] = [dict(low, v_m=[0.0, 2.8])]
    based = derive_baseline(Scheme.model_validate(design), cast(OriginalWalls, _original_of(one, design)), settings=setup)
    plan = based.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None and corner in plan.corner_materials
    assert plan.corner_materials[cast("Literal['front_left']", corner)].material.model_dump(mode="json") == low["material"]
    # 跟著側牆走的斜牆面積算在側牆那一列（同原方案整面一種材質的舊規則），不另列；算不算動過照斜牆。
    assert based.corner_changed and based.changed


@cache
def _reverse_result() -> object:
    """原方案左前斜牆切在 1.2 m、下面貼棉；設計左前斜牆沒分區、右前斜牆照側牆分兩區（同審查 ``reverse_api.py``），
    設計那一份照產品管線算一次（低頻能量是假的）。"""
    from aosr import runtime
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.reporting.scheme import Scheme
    from tests.engine.test_stage_two_plan_room import _run

    with runtime.double_precision():
        return _run(Scheme.model_validate(_reverse_pair()[1]), load_capabilities(config_path("capabilities.toml")))


def _reverse_pair() -> tuple[Doc, Doc]:
    old = treated_document(scheme_id="demo-r1-original")
    new = zoned_document(scheme_id="demo-r1-design")
    _zones(old)["front_right"] = _zones(new)["front_right"]
    del _zones(new)["front_left"]
    for doc in (old, new):
        receivers = cast(dict[str, list[object]], doc["receiver_set"])
        receivers["points"] = receivers["points"][:2]
    return old, new


def test_the_result_page_says_the_original_cannot_be_laid_instead_of_same(tmp_path: Path) -> None:
    """04 逐區表那一支（``GET /api/results/<id>/zones``）照基準拒收講「原牆基準推不出來」、點名左前斜牆、不能開算；
    修前回 ``same``「每一區都跟原牆基準一樣」。給人看的字不露角名代號。"""
    from aosr.gui.zone_design import DesignSettings, write_design
    from aosr.reporting.result import SchemeResult
    from aosr.reporting.scheme import Scheme
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    old, new = _reverse_pair()
    result = cast(SchemeResult, _reverse_result())
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        for doc in (old, new):
            reply = client.put(f"/api/schemes/{doc['scheme_id']}", json=doc, headers={"If-None-Match": "*"})
            assert reply.status_code == 200, reply.text[:200]
        write_design(tmp_path, DesignSettings.model_validate({
            "scheme_id": "demo-r1-design", "original_scheme_id": "demo-r1-original", "zones": {}}), Scheme.model_validate(new))
        (tmp_path / "results").mkdir(exist_ok=True)
        (tmp_path / "results" / f"{'f' * 32}.json").write_text(result.model_dump_json(), encoding="utf-8")
        reply = client.get(f"/api/results/{'f' * 32}/zones")
    data = cast(dict[str, object], reply.json())
    assert reply.status_code == 200 and data["zoned"] is True
    assert data["state"] == "refused" and not data.get("can_start"), (data["state"], data.get("state_text"))
    assert "左前斜牆" in cast(str, data["state_text"]) and "原牆基準推不出來" in cast(str, data["state_text"])
    assert not [text for text in _texts(data) if any(code in text for code in CORNER_CODES)]


# ---- 第 6 項：六面存成六個數字的固定阻抗、又切了斜牆分區，04 逐區表要列得出斜牆每一區 ----

def _numeric() -> Doc:
    """兩角各切上下兩區、下面那一區貼棉；六面都是整面 36000 Pa·s/m 的固定阻抗，存成六個數字（同審查 ``numeric_head.py``）。"""
    doc = treated_document(scheme_id="demo-r1-numeric")
    scene = _scene(doc)
    walls = cast(dict[str, object], scene.pop("surface_zones_by_wall"))
    scene["impedance_pa_s_per_m_by_wall"] = {wall: 36000.0 for wall in walls}
    rigid = {"kind": "constant_impedance", "impedance_pa_s_m": 36000.0}
    for low, high in _zones(doc).values():
        cast(dict[str, object], low["material"])["wall"] = rigid
        high["material"] = rigid
    receivers = cast(dict[str, list[object]], doc["receiver_set"])
    receivers["points"] = receivers["points"][:2]
    return doc


@cache
def _numeric_result() -> object:
    from aosr import runtime
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.reporting.scheme import Scheme
    from tests.engine.test_stage_two_plan_room import _run

    with runtime.double_precision():
        return _run(Scheme.model_validate(_numeric()), load_capabilities(config_path("capabilities.toml")))


def test_numeric_six_walls_with_corner_zones_list_every_corner_zone(tmp_path: Path) -> None:
    """``GET /api/results/<id>/zones`` 回 200、列出兩面斜牆四區（尺寸、面積、材料），下面貼棉那兩區算動過、上面兩區沒動；
    六面各一列整面（修前回 400「這一份方案沒有分區」）。給人看的字不露角名代號。"""
    from aosr.reporting.result import SchemeResult
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    doc = _numeric()
    result = cast(SchemeResult, _numeric_result())
    assert result.scheme.scene.surface_zones_by_wall is None
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        stored = client.put("/api/schemes/demo-r1-numeric", json=doc, headers={"If-None-Match": "*"})
        assert stored.status_code == 200, stored.text[:200]
        (tmp_path / "results").mkdir(exist_ok=True)
        (tmp_path / "results" / f"{'e' * 32}.json").write_text(result.model_dump_json(), encoding="utf-8")
        reply = client.get(f"/api/results/{'e' * 32}/zones")
    assert reply.status_code == 200, reply.text[:300]
    data = cast(dict[str, object], reply.json())
    rows = cast(list[dict[str, object]], data["rows"])
    corner_rows = [(row["wall"], row["zone"], row["changed"]) for row in rows if str(row["wall"]).endswith("斜牆")]
    assert sorted(corner_rows) == sorted([("右前斜牆", "z1", True), ("右前斜牆", "auto1", False),
                                          ("左前斜牆", "z1", True), ("左前斜牆", "auto1", False)]), corner_rows
    for row in rows:
        assert row["size"] and row["area"] and str(row["area"]).endswith("m²") and row["design"], row
    assert len(rows) == 6 + 4 and data["state"] != "refused", data.get("state_text")
    assert not [text for text in _texts(data) if any(code in text for code in CORNER_CODES)]


# ---- 第 7 項：01 把切角或房高減半，斜牆窄區縮到造殼會併掉：縮放那一支照引擎門檻拒收、白話不露角名代號 ----

def _narrow(front: Front, axis: str, width: float) -> Doc:
    """前面兩角各切 0.6 × 0.8 m（斜牆寬 1.0 m），每一角兩區：``axis`` 是 u 時切成寬 ``width`` 與其餘、v 時切成高
    ``width`` 與其餘（同審查 ``edge.py``）。這一份本身合法。"""
    doc = zoned_document(front, scheme_id="demo-r1-narrow")
    plan = _plan(doc)
    plan["front_left"] = plan["front_right"] = {"along_end_m": 0.6, "along_side_m": 0.8}
    for cells in _zones(doc).values():
        for index, cell in enumerate(cells):
            cell["u_m"] = [0.0, 1.0] if axis == "v" else [[0.0, width], [width, 1.0]][index]
            cell["v_m"] = [0.0, 2.8] if axis == "u" else [[0.0, width], [width, 2.8]][index]
    return doc


def _halved(doc: Doc, axis: str) -> Doc:
    draft = copy.deepcopy(doc)
    if axis == "u":
        _plan(draft)["front_left"] = _plan(draft)["front_right"] = {"along_end_m": 0.3, "along_side_m": 0.4}
    else:
        cast(dict[str, float], _scene(draft)["room_m"])["Lz"] = 1.4
    return draft


def _shown(problems: object) -> list[str]:
    """01 頁印出來的那幾格（``text``、``message``、``short``）；``details`` 是原文技術明細，頁面不印。"""
    return [cast(str, item[key]) for item in cast(list[dict[str, object]], problems)
            for key in ("text", "message", "short") if isinstance(item.get(key), str)]


@pytest.mark.parametrize("front", FRONTS)
@pytest.mark.parametrize("axis", ["u", "v"])
def test_halving_the_chamfer_or_height_refuses_zones_the_shell_would_weld(tmp_path: Path, front: Front, axis: str) -> None:
    """窄區 0.000400 m 減半成 0.000200 m（不到焊接距離兩倍）：縮放那一支回 ``refused`` 一句白話、一區都不改、一角都不拿掉
    （修前照縮回 200，存檔才 422 露出 ``front_left``）。0.000402 m 減半成 0.000201 m 照縮、縮完的平面合法（門檻不放寬）。"""
    from aosr.gui.wall_words import CORNER_WORDS

    with _client(tmp_path) as client:
        for width in (0.000400, 0.000402):
            doc = _narrow(front, axis, width)
            assert client.post("/api/plan", json=doc).status_code == 200, (axis, width)
            status, reply = _post(client, "/api/corner-zone-resize", _halved(doc, axis))
            assert status == 200, reply
            if width == 0.000400:
                text = cast(str, reply.get("refused"))
                assert reply["zones"] == {} and reply["dropped"] == [] and text, (axis, reply)
                assert any(name in text for name in CORNER_WORDS.values()) and "03" in text, text
                assert not any(code in text for code in CORNER_CODES), text
                continue
            assert "refused" not in reply and set(cast(dict[str, object], reply["zones"])) == {"front_left", "front_right"}
            scaled = _halved(doc, axis)
            for corner, cells in cast(dict[str, dict[str, dict[str, object]]], reply["zones"]).items():
                for cell in _zones(scaled)[corner]:
                    cell.update(cells[cast(str, cell["id"])])
            assert client.post("/api/plan", json=scaled).status_code == 200, (axis, reply)


def test_plan_check_words_for_corner_zones_name_the_face_not_the_code(tmp_path: Path) -> None:
    """01 的檢查（``/api/plan`` 422）講斜牆分區的錯：窄到造殼會併掉、這一角沒切出斜牆卻有分區、同一角同時給整面材質又分區，
    印出來的字都寫「左前斜牆」這種叫法，不露 ``front_left`` 也不露 ``corner_zones``（修前照引擎原文印）。"""
    narrow = _halved(_narrow("x0", "u", 0.000400), "u")
    for cells in _zones(narrow).values():
        cells[0]["u_m"], cells[1]["u_m"] = [0.0, 0.0002], [0.0002, 0.5]
    uncut = zoned_document(scheme_id="demo-r1-uncut")
    _zones(uncut)["back_left"] = copy.deepcopy(_zones(uncut)["front_left"])
    both = zoned_document(scheme_id="demo-r1-both")
    _plan(both)["corner_materials"] = {"front_left": {"material": _zones(both)["front_left"][0]["material"]}}
    with _client(tmp_path) as client:
        for name, doc, face in (("narrow", narrow, "左前斜牆"), ("uncut", uncut, "左後斜牆"), ("both", both, "左前斜牆")):
            reply = client.post("/api/plan", json=doc)
            assert reply.status_code == 422, (name, reply.text[:200])
            shown = _shown(cast(dict[str, object], reply.json())["problems"])
            assert any(face in text for text in shown), (name, shown)
            assert not [text for text in shown if any(code in text for code in (*CORNER_CODES, "corner_zones"))], (name, shown)


# ---- 第 4 項：03「兩邊一起畫」不能蓋掉對面那一角框外原本的材料或做法 ----

def _cut(client: TestClient, doc: Doc, corner: str, boxes: list[dict[str, object]],
         settings: Mapping[str, object]) -> dict[str, object]:
    status, reply = _post(client, "/api/corner-zone-cut", {"scheme": doc, "corner": corner, "boxes": boxes, "mirror": True,
                                                          "zone_settings": settings})
    assert status == 200, reply
    return reply


@pytest.mark.parametrize("kind", ["material", "practice"])
@pytest.mark.parametrize(("front", "ends", "side"), PAIRS)
def test_drawing_both_sides_never_overwrites_the_twin_outside_the_box(tmp_path: Path, front: Front, ends: str,
                                                                       side: str, kind: str) -> None:
    """這一角沒切過、對面那一角已切成上下兩區：在這一角畫一條直的框、開著兩邊一起畫。對面下面那一區貼棉（材料不同），
    或材料一樣只是做法不同（下面固定、上面交給搜尋），抄過去都會改到對面框外原本的 → 只切這一角、講一句白話（不露代號）；
    修前照中心點認材料，對面下面那一區被整塊換掉、照樣回成功。對照：對面沒切過照抄；兩邊本來同步，搬框、刪框照抄、
    對面的區照它自己的代號沿用做法。"""
    from aosr.gui.wall_words import CORNER_WORDS
    from tests.engine._corner_zoning_2026_room import LOW_BOX, SIDE_BOX, corner_design, document

    ends_ = cast("Literal['front', 'back']", ends)
    corner, twin = f"{ends}_{side}", f"{ends}_{'right' if side == 'left' else 'left'}"
    design = cast(dict[str, dict[str, object]], corner_design(ends_)["zones"])
    box = [SIDE_BOX.model_dump(mode="json")]
    with _client(tmp_path) as client:
        for source in ((treated_document if kind == "material" else zoned_document)(front, ends_),):
            del _zones(source)[corner]
            reply = _cut(client, source, corner, box, {twin: design[twin]})
            text = cast(str, reply.get("message", ""))
            assert list(cast(dict[str, object], reply["walls"])) == [corner], (front, corner, reply.get("walls"))
            assert CORNER_WORDS[twin] in text and CORNER_WORDS[corner] in text, text
            assert not any(code in text for code in CORNER_CODES), text
        plain = _cut(client, document(front, ends_), corner, box, {})
        assert set(cast(dict[str, object], plain["walls"])) == {corner, twin} and "message" not in plain
        synced = zoned_document(front, ends_)
        lower = [{**LOW_BOX.model_dump(mode="json"), "v_m": [0.0, 1.0]}]
        for boxes in (lower, []):
            reply = _cut(client, synced, corner, boxes, design)
            walls = cast(dict[str, dict[str, object]], reply["walls"])
            assert set(walls) == {corner, twin} and "message" not in reply, (boxes, reply.get("message"))
            source_cells = [(zone["id"], zone["v_m"]) for zone in cast(list[dict[str, object]], walls[corner]["zones"])]
            assert [(zone["id"], zone["v_m"]) for zone in cast(list[dict[str, object]], walls[twin]["zones"])] == source_cells
            if boxes:
                assert walls[twin]["inherited"] == {"z1": "z1", "auto1": "auto1"}, walls[twin]["inherited"]


def test_engine_corner_zone_sentences_are_retold_with_face_names() -> None:
    """引擎斜牆分區那幾句（窄到造殼會併掉、沒切出斜牆卻有分區）經 ``plain_plan_message`` 改寫後只寫「左前斜牆」這種叫法：
    04 原牆基準「斜牆鋪不上去」與採用房間那幾句都走它（修前原句照印，露出 ``front_left``、``corner_zones``）。"""
    from aosr.geometry.shoebox import Room
    from aosr.gui.problem_text import plain_plan_message
    from aosr.physics.report_plan import RoomPlan, corner_zone_text

    narrow = _halved(_narrow("x0", "u", 0.000400), "u")
    for cells in _zones(narrow).values():
        cells[0]["u_m"], cells[1]["u_m"] = [0.0, 0.0002], [0.0002, 0.5]
    uncut = zoned_document(scheme_id="demo-r1-uncut")
    _zones(uncut)["back_left"] = copy.deepcopy(_zones(uncut)["front_left"])
    for doc, face in ((narrow, "左前斜牆"), (uncut, "左後斜牆")):
        room = Room(**cast(dict[str, float], _scene(doc)["room_m"]))
        sentence = corner_zone_text(RoomPlan.model_validate(_plan(doc)), room)
        assert sentence is not None and any(code in sentence for code in CORNER_CODES), sentence
        told = plain_plan_message(sentence)
        assert face in told and not any(code in told for code in (*CORNER_CODES, "corner_zones")), told


# ---- R2 擋項 B：兩邊一起畫時，這一角原本就有、這一次沒動的舊框鏡過去也要比對面框外 ----

@pytest.mark.parametrize("kind", ["material", "practice"])
@pytest.mark.parametrize(("front", "ends", "side"), PAIRS)
def test_drawing_both_sides_checks_untouched_old_boxes_against_the_twin(tmp_path: Path, front: Front, ends: str,
                                                                        side: str, kind: str) -> None:
    """R2 審查擋項 B：這一角原本有一個蓋滿整面寬的下框；對面那一角改切成只有靠端那一小塊（u 0～0.38 m、v 0～1.2 m）一框，
    那一小塊貼棉（material）、或材料一樣只是固定做法（practice），其餘交給搜尋。開著兩邊一起畫、留著下框、在上面多畫一框
    → 只切這一角、講一句白話（不露代號），對面那一小塊原本的東西不動；新框正好貼著下框（從 1.2 m 起）也一樣（下框沒被吸動，
    照樣算沒動）。修前沒動的下框鏡過去整塊放過，兩面一起回、對面那一小塊被換成搜尋那一區。
    對照：兩邊本來配成一對再多畫一框、對面沒切過，照樣兩面一起抄。"""
    from aosr.gui.wall_words import CORNER_WORDS
    from tests.engine._corner_zoning_2026_room import corner_design, wool

    ends_ = cast("Literal['front', 'back']", ends)
    corner, twin = f"{ends}_{side}", f"{ends}_{'right' if side == 'left' else 'left'}"
    design = cast(dict[str, dict[str, object]], corner_design(ends_)["zones"])
    upper: dict[str, object] = {"id": "z2", "u_m": [0.6, 0.97], "v_m": [1.4, 2.8]}
    with _client(tmp_path) as client:
        doc = zoned_document(front, ends_)
        kept = {key: _zones(doc)[corner][0][key] for key in ("id", "u_m", "v_m")}
        status, small = _post(client, "/api/corner-zone-cut", {"scheme": doc, "corner": twin, "mirror": False,
                                                              "boxes": [{"id": "z1", "u_m": [0.0, 0.38], "v_m": [0.0, 1.2]}]})
        assert status == 200, small
        cells = cast(list[dict[str, object]], cast(dict[str, dict[str, object]], small["walls"])[twin]["zones"])
        _zones(doc)[twin] = cells
        for cell in cells:
            if cell["id"] == "z1" and kind == "material":
                cell["material"] = wool(doc)
        fixed = "z1" if kind == "practice" else None
        settings = {corner: design[corner], twin: {cell["id"]: {"mode": "fixed" if cell["id"] == fixed else "search"}
                                                   for cell in cells}}
        for drawn in (upper, {**upper, "v_m": [1.2, 2.8]}):
            reply = _cut(client, doc, corner, [kept, drawn], settings)
            text = cast(str, reply.get("message", ""))
            assert list(cast(dict[str, object], reply["walls"])) == [corner], (front, corner, drawn, reply.get("walls"))
            assert CORNER_WORDS[twin] in text and CORNER_WORDS[corner] in text, text
            assert not any(code in text for code in CORNER_CODES), text
            cut = cast(list[dict[str, object]], cast(dict[str, dict[str, object]], reply["walls"])[corner]["zones"])
            assert [(cell["u_m"], cell["v_m"]) for cell in cut if cell["id"] == "z1"] == [(kept["u_m"], kept["v_m"])], cut
        for name, source, sent in (("paired", zoned_document(front, ends_), design), ("uncut", zoned_document(front, ends_), {})):
            if name == "uncut":
                del _zones(source)[twin]
            both = _cut(client, source, corner, [kept, upper], {**sent, corner: design[corner]})
            walls = cast(dict[str, dict[str, object]], both["walls"])
            assert set(walls) == {corner, twin} and "message" not in both, (name, both.get("message"))
            if name == "paired":
                assert cast(dict[str, str], walls[twin]["inherited"])["z1"] == "z1", walls[twin]["inherited"]
