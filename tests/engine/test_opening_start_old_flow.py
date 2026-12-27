"""門窗後端補強（#1985）裡要真的走到舊流程開跑預覽的那幾題（#2208）：從 test_opening_hardening_1985.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.materials.library import ConstructionEntry
from tests.engine._opening_cases import (
    CURTAIN,
    DOOR,
    GLASS,
    PANEL,
    PLAIN,
    Doc,
    design,
    mounted,
    room,
    surface,
)
from tests.engine._zone_symmetry_room import NAME
from tests.engine.test_opening_hardening_1985 import (
    BEFORE,
    FACE_USES,
    OWN_DOOR,
    OWN_WINDOW,
    SOLID_BOARD,
    _block_title,
    _opening,
    _save,
    _save_before,
    _three_ways,
    _wall_as_opening,
    _whole,
)
from tests.engine.test_opening_hardening_1985 import client as client


def test_the_start_preview_is_plain_words_only(client: TestClient, tmp_path: Path) -> None:
    for text, word in ((json.dumps(_wall_as_opening(), ensure_ascii=False), "石膏板牆"), ("{", "讀不出來"),
                       (json.dumps(design({"mode": "fixed", "extra_field": 1})), "不認識")):
        _save(tmp_path, room(surface(GLASS)), text)
        response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
        error = cast(str, response.json()["error"])
        assert response.status_code == 400 and word in error, error
        assert "validation error" not in error and "pydantic" not in error and "\n" not in error, error


def test_the_saved_design_starts_with_the_door_face_as_a_candidate(client: TestClient, tmp_path: Path) -> None:
    settings = design({"mode": "search", "allowed": ["none", SOLID_BOARD.id], "opening": {"kind": "door", "door_faces": [SOLID_BOARD.id]}})
    _save(tmp_path, room(), json.dumps(settings, ensure_ascii=False))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 200, response.text
    assert f"fixed:{SOLID_BOARD.id}" in json.dumps(response.json(), ensure_ascii=False), response.text


@pytest.mark.parametrize(("entry", "word"), [(OWN_DOOR, "（門）"), (OWN_WINDOW, "（窗）")])
def test_control_an_opening_from_the_designer_can_be_written_into_the_scheme(
        client: TestClient, tmp_path: Path, entry: ConstructionEntry, word: str) -> None:
    """01 把設計器存的門窗放上去：方案收、分區頁認得是門是窗、上鎖、開得了跑。記著選了哪一筆時，判決才講得出是它
    （網頁靠這一格認自製門窗，沒記就認不出、再切牆會把它裁掉，#1631）。"""
    document = room(_whole(entry))
    for recorded, state in ((None, "unknown"), (entry.id, "picked")):
        a: Doc = {"mode": "fixed"} if recorded is None else {"mode": "fixed", "picked_entry": recorded}
        reply = client.post("/api/zone-limits", json={"scheme": document, "design": design(a)}).json()
        assert reply["refusals"] == [], reply
        assert reply["picked_constructions"]["x0"]["a"] == {"state": state, "id": entry.id, "label": entry.label}
    _save(tmp_path, document, json.dumps(design({"mode": "search"})))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 200, response.text
    assert _block_title(client, document, design(_opening(panels=["gone_panel"]))).endswith(word)


@pytest.mark.parametrize("now", [surface(GLASS), mounted(PANEL, surface(GLASS))], ids=["glass", "panel_on_glass"])
def test_the_start_preview_does_not_take_wool_for_a_window_said_to_be_a_door(client: TestClient, tmp_path: Path, now: Doc) -> None:
    settings = design({"mode": "search", "opening": {"original": surface(DOOR), "door_faces": [PANEL]}})
    _save(tmp_path, room(now), json.dumps(settings, ensure_ascii=False))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 400 and "單層玻璃窗" in response.json()["error"], response.text


@pytest.mark.parametrize("prior", [None, PLAIN, surface(CURTAIN), surface(DOOR), _whole(OWN_DOOR)],
                         ids=["no_original", "unknown", "curtain", "door", "own_door"])
def test_control_the_door_face_still_starts_when_the_original_scheme_shows_no_window(
        client: TestClient, tmp_path: Path, prior: Doc | None) -> None:
    """沒指原方案、原方案那一片認不出或掛著窗簾、原方案也是門：照舊放行。"""
    if prior is not None:
        _save_before(tmp_path, prior)
    for record in FACE_USES.values():
        settings = design({"mode": "search", "opening": record}, **({} if prior is None else {"original_scheme_id": BEFORE}))
        refused, (plan_status, plan), _ = _three_ways(client, tmp_path, surface(DOOR), settings)
        assert refused == [] and plan_status == 200 and f"fixed:{PANEL}" in plan, (refused, plan)
