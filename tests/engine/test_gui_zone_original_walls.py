"""深度檢查、建立搜尋計畫與換料對同一份原牆的判決。"""
import json
from pathlib import Path
from typing import cast

from httpx import Response
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import OLD, room109_document
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_zone_limits import Doc, _cut, _design, _lines, _scheme, _zones


def _fixed_draft(entry: Doc) -> Doc:
    draft = _cut(None)
    next(zone for zone in _zones(draft)["x0"] if zone["id"] == "z1")["material"] = {
        "kind": "assembly", "layers": entry["layers"], "backing": "air"}
    return draft


def _change(client: TestClient, draft: Doc) -> Response:
    return cast(Response, client.post("/api/zone-material", json={"scheme": draft, "wall": "x0", "zone": "z1",
                                                                  "choice": "original", "original_scheme_id": "before"}))


def test_invalid_original_scattering_is_refused_for_material_change_but_does_not_block_plan(tmp_path: Path) -> None:
    entry = construction("air", id="test_panel", label="試作面板")
    draft = _fixed_draft(entry)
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
        change = _change(client, draft)
        page = client.post("/api/zone-limits", json={"scheme": draft, "design": design.model_dump(mode="json")}).json()
        plan = client.post("/api/gradient/schemes/room109/plan", json={})

    reason = change.json()["error"]
    assert change.status_code == 400 and reason == "原方案「before」讀不進來：前牆散射係數：要在 0 到 1 之間"
    assert (page["picked_constructions"]["x0"]["z1"]["state"], page["refusals"], plan.status_code) == ("unknown", [], 200)
    line, = _lines(page, "x0", "z1")
    assert line["level"] == "note" and line["text"] == (
        "看不出：跟材料庫「試作面板」一樣，總深 0.063 公尺，超過深度上限 0.05 公尺（這一塊的上限）；" + reason)


def test_original_reflection_order_does_not_affect_material_change_or_depth_check(tmp_path: Path) -> None:
    entry = construction("air", id="test_panel", label="試作面板")
    draft = _fixed_draft(entry)
    design = _design(original_scheme_id="before", zones={"x0": {"z1": {"mode": "fixed"}}})
    original = _scheme(room109_document("before")).model_dump(mode="json")
    scene = cast(Doc, original["scene"])
    scene["reflection_order_k"] = 9999
    original_impedance = cast(dict[str, float], scene[OLD])["x0"]

    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "before.json").write_text(json.dumps(original))
        assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
        page = client.post("/api/zone-limits", json={"scheme": draft, "design": design.model_dump(mode="json")}).json()
        change = _change(client, draft)

    assert page["picked_constructions"]["x0"]["z1"] == {"state": "picked", "id": "test_panel", "label": "試作面板"}
    assert change.status_code == 200, change.text
    assert (change.json()["origin"], change.json()["note"], change.json()["material"]) == (
        "original_scheme", "這一區放回原牆", {"kind": "constant_impedance", "impedance_pa_s_m": original_impedance})


def test_material_change_names_the_missing_original_wall_impedance_cell(tmp_path: Path) -> None:
    original = _scheme(room109_document("before")).model_dump(mode="json")
    del cast(dict[str, float], cast(Doc, original["scene"])[OLD])["x0"]

    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "before.json").write_text(json.dumps(original))
        change = _change(client, _cut(None))

    assert (change.status_code, change.json()["error"]) == (400, "原方案「before」讀不進來：前牆阻抗：缺這一格")


def test_an_original_file_whose_inner_name_differs_is_not_used_as_the_original() -> None:
    """逐塊審主線第五步 Astra 5b 5-17：原方案檔名跟檔內方案代號對不上（被換過或抄錯的檔），修前照樣拿檔內那一間房當原牆。"""
    from aosr.gui.zone_construction import OriginalProblem, read_original_document
    from aosr.gui.zone_result import OriginalWalls
    from aosr.reporting.scheme import Scheme

    def walls(scheme: Scheme) -> OriginalWalls:
        return OriginalWalls(scheme.scheme_id, scheme.scene.room_m, {})
    document = _scheme(room109_document("room109")).model_dump_json().encode()
    found = read_original_document(document, "some-other-room", walls)
    assert isinstance(found, OriginalProblem), found
    assert "some-other-room" in found.reason and "room109" in found.reason
    same = read_original_document(document, "room109", walls)
    assert isinstance(same, OriginalWalls) and same.scheme_id == "room109"


def test_a_construction_that_differs_only_in_the_flow_source_note_is_the_same_build() -> None:
    """逐塊審主線第五步 agy 5B-08：裸構造只差流阻出處註記（只記帳、不進計算）。修前認材料庫那一筆、比原牆都整份 ==，
    原牆註明「實測」、材料庫同一套沒註明，就認不出是同一筆、判成換過（分區頁的 zone_modes 早就略過這一格）。"""
    from aosr.geometry.shoebox import Room
    from aosr.gui.zone_construction import different_from_original, matching_construction
    from aosr.gui.zone_result import OriginalWalls
    from aosr.materials.construction_models import Assembly, PorousLayer
    from aosr.physics.report_surfaces import WholeWallZone

    noted = Assembly(backing="rigid", layers=(PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=10000.0,
                                                          material_class="fibrous", flow_resistivity_source="measured"),))
    plain = Assembly(backing="rigid", layers=(PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=10000.0,
                                                          material_class="fibrous"),))
    assert matching_construction(noted, {"m1": plain}) == "m1"
    room = Room(Lx=5.0, Ly=4.0, Lz=3.0)
    original = OriginalWalls("before", room, {"x0": (WholeWallZone(area="whole_wall", material=noted),)})
    assert different_from_original(original, room, "x0", "whole_wall", ((0.0, 4.0), (0.0, 3.0)), plain).state == "original"
