"""每一區的做法跟著方案存，原方案（改造前那一份）被封存了也照存（老闆 12-01：01 選石膏板牆，左下跳「每一區的做法沒存成：
沒有方案「…」」，之後天花改不了）。原方案的代號留著（還原回來就接得上），01 本來就寫「不在方案清單裡」；只有指到自己才擋。"""
from __future__ import annotations

import json
from pathlib import Path

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import zone_document


def test_a_design_whose_original_scheme_was_archived_still_saves(tmp_path: Path) -> None:
    document = zone_document() | {"scheme_id": "room-after"}
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "room-after.json").write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        saved = client.put("/api/designs/room-after", json={"scheme_id": "room-after", "original_scheme_id": "room-before"})
        assert saved.status_code == 200, saved.text
        stored = json.loads((tmp_path / "designs" / "room-after.json").read_text(encoding="utf-8"))
        assert stored["original_scheme_id"] == "room-before"
        itself = client.put("/api/designs/room-after", json={"scheme_id": "room-after", "original_scheme_id": "room-after"})
        assert itself.status_code == 400 and "自己" in itself.json()["error"]
