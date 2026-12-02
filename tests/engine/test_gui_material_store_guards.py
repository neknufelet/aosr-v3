"""材料庫刪除的版本核對（Astra 補審 #1472 r1-4，12-02）：清單上的刪除只送代號；別的分頁刪了舊的、又用同一個代號
建了另一筆，舊清單按刪除就把那一筆新的刪掉。材料是考卷自己編的。"""
from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_editor import user_library_path
from aosr.materials.library import LibraryEntry, load_user_library

COMMIT = "a" * 40
CREATE = {"If-None-Match": "*"}


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit=COMMIT, data_dir=tmp_path)), base_url="http://localhost")


def _panel(label: str, thickness_m: float) -> dict[str, object]:
    return {"kind": "fixed", "id": "panel", "label": label, "provenance": "model", "source": "考卷自編",
            "material": {"kind": "assembly", "backing": "rigid", "layers": [
                {"kind": "porous", "thickness_m": thickness_m, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
                {"kind": "air", "thickness_m": 0.1}]}}


def _stored(tmp_path: Path) -> dict[str, LibraryEntry]:
    return {entry.id: entry for entry in load_user_library(user_library_path(tmp_path))}


def _version(client: TestClient, material_id: str) -> str:
    rows = client.get("/api/materials").json()["materials"]
    return str(next(row for row in rows if row["entry"]["id"] == material_id)["version"])


def test_deleting_from_a_stale_list_leaves_the_new_material_under_the_same_id(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.put("/api/materials/panel", json=_panel("甲板", 0.05), headers=CREATE).status_code == 200
        seen = _version(client, "panel")                                           # 甲分頁的清單
        assert client.post("/api/materials/panel/delete", json={}).status_code == 200  # 乙分頁刪掉
        assert client.put("/api/materials/panel", json=_panel("乙板", 0.07), headers=CREATE).status_code == 200
        refused = client.post("/api/materials/panel/delete", json={}, headers={"If-Match": seen})
        assert (refused.status_code, refused.json().get("conflict")) == (409, "changed"), refused.json()
        assert _stored(tmp_path)["panel"].label == "乙板", "舊清單按刪除，刪到別分頁用同一個代號新建的那一筆"
        fresh = _version(client, "panel")
        assert client.post("/api/materials/panel/delete", json={}, headers={"If-Match": fresh}).status_code == 200
    assert "panel" not in _stored(tmp_path)
