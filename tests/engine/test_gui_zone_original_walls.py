"""深度檢查、建立搜尋計畫與換料對同一份原牆的判決。"""
import json
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import OLD, room109_document
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_zone_limits import Doc, _cut, _design, _lines, _scheme, _zones


def test_invalid_original_scattering_is_refused_for_material_change_but_does_not_block_plan(tmp_path: Path) -> None:
    entry = construction("air", id="test_panel", label="試作面板")
    draft = _cut(None)
    next(zone for zone in _zones(draft)["x0"] if zone["id"] == "z1")["material"] = {
        "kind": "assembly", "layers": entry["layers"], "backing": "air"}
    design = _design(original_scheme_id="before", zones={"x0": {
        "z1": {"mode": "fixed", "max_depth_m": 0.05}, "auto1": {"mode": "search"}}})
    original = _scheme(room109_document("before")).model_dump(mode="json")
    scene = cast(Doc, original["scene"])
    scene["scattering_by_wall"] = dict.fromkeys(cast(dict[str, float], scene[OLD]), 0.2) | {"x0": 1.2}

    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "before.json").write_text(json.dumps(original))
        (tmp_path / "schemes" / "room109.json").write_text(_scheme(draft).model_dump_json())
        (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json())
        assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
        change = client.post("/api/zone-material", json={"scheme": draft, "wall": "x0", "zone": "z1",
                                                       "choice": "original", "original_scheme_id": "before"})
        page = client.post("/api/zone-limits", json={"scheme": draft, "design": design.model_dump(mode="json")}).json()
        plan = client.post("/api/gradient/schemes/room109/plan", json={})

    reason = change.json()["error"]
    assert change.status_code == 400 and "散射係數" in reason
    assert (page["picked_constructions"]["x0"]["z1"]["state"], page["refusals"], plan.status_code) == ("unknown", [], 200)
    line, = _lines(page, "x0", "z1")
    assert line["level"] == "note" and line["text"].endswith(reason)
