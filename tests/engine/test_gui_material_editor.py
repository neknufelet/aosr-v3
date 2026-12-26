"""材料編輯頁的後端（#1082 段 2-2a）：清單、存、刪都走材料庫的讀寫與檢查；失敗不動檔。"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import cast

import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_editor import MaterialStore, _ENTRY, plain_error, user_library_path
from aosr.materials.library import SCHEMA_VERSION, OptimizableEntry, builtin_entries, load_user_library
from aosr.materials.search_library import MaterialsRefused, with_user_materials
from tests.engine._construction_cases import construction

COMMIT = "a" * 40
CREATE = {"If-None-Match": "*"}
STATIC = "src/aosr/gui/static/"
# 寫完整的版控路徑：圖表庫搬家或改名時，路徑檢查會在這裡抓到死引用。
CHART_LIBRARY = ("src/aosr/gui/static/vendor/uplot/uPlot.iife.min.js", "src/aosr/gui/static/vendor/uplot/uPlot.min.css")


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit=COMMIT, data_dir=tmp_path)), base_url="http://localhost")


def _family() -> dict[str, object]:
    entry = next(entry for entry in builtin_entries() if entry.kind == "optimizable")
    document = entry.model_dump(mode="json")
    return document | {"id": "my_wool", "label": "我的棉", "preset_members": [], "template_preset": None}


def _assembly(thickness_m: float = 0.05) -> dict[str, object]:
    return {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "thickness_m": thickness_m, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
        {"kind": "air", "thickness_m": 0.1}]}


def _fixed(material: dict[str, object], material_id: str = "my_panel", label: str = "我的板") -> dict[str, object]:
    return {"kind": "fixed", "id": material_id, "label": label, "provenance": "model", "source": "自己估的", "material": material}


def _measured(imaginary: bool) -> dict[str, object]:
    rows = [{"frequency_hz": 100.0, "real_pa_s_m": 900.0}, {"frequency_hz": 400.0, "real_pa_s_m": 600.0}]
    if imaginary:
        rows = [row | {"imag_pa_s_m": -300.0} for row in rows]
    return {"kind": "measured_impedance", "points": rows, "base_assembly": _assembly(), "source_and_conditions": "阻抗管、垂直入射、50 mm 樣品"}


def test_listing_puts_every_builtin_first_read_only_with_the_form_spec(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        listing = client.get("/api/materials").json()
    rows = listing["materials"]
    assert [row["entry"]["id"] for row in rows] == [entry.id for entry in builtin_entries()]
    assert all(row["builtin"] for row in rows)
    assert listing["user_file_problem"] is None
    assert {"thickness_m", "flow_resistivity_pa_s_m2", "material_class"} <= set(listing["required_fields"]["porous"])
    assert listing["required_fields"]["air"] == ["thickness_m"]
    assert set(listing["material_form"]) >= {"porous", "air", "assembly", "measured_impedance"}
    assert not user_library_path(tmp_path).exists()


def test_2188_only_miki_is_marked_unlisted_and_its_name_stays_readable(tmp_path: Path) -> None:
    """#2188：表單規格只把多孔模型的 Miki 標成選單不列；名字照舊查得到（舊材料要顯示），後端照收、原樣存。"""
    porous = {"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 12000.0, "model": "miki", "material_class": "fibrous"}
    document = _fixed({"kind": "assembly", "backing": "rigid", "layers": [porous]})
    with _client(tmp_path) as client:
        for form in (client.get("/api/materials").json()["material_form"], client.get("/api/input-defaults").json()["material_form"]):
            marked = {(kind, name): field["unlisted"] for kind, spec in form.items()
                      for name, field in spec["fields"].items() if "unlisted" in field}
            assert marked == {("porous", "model"): ["miki"]}
            model = form["porous"]["fields"]["model"]
            assert model["default"] == "komatsu"
            assert list(model["options"]) == ["komatsu", "miki", "wilson_2015", "mechel_1976"]
            assert model["options"]["miki"] == "三木纖維經驗式"
        assert client.put("/api/materials/my_panel", json=document, headers=CREATE).is_success
        saved, = (row["entry"] for row in client.get("/api/materials").json()["materials"] if not row["builtin"])
    assert saved["material"]["layers"] == [porous]


def test_new_material_is_saved_then_listed_as_editable_and_reloads_unchanged(tmp_path: Path) -> None:
    document = _family()
    with _client(tmp_path) as client:
        saved = client.put("/api/materials/my_wool", json=document, headers=CREATE)
        assert saved.status_code == 200, saved.text
        rows = client.get("/api/materials").json()["materials"]
    mine = [row for row in rows if not row["builtin"]]
    assert [row["entry"]["id"] for row in mine] == ["my_wool"]
    assert mine[0]["basis"] == "模擬，之後要拿實測對照"
    assert load_user_library(user_library_path(tmp_path))[0].model_dump(mode="json") == mine[0]["entry"]
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_file()) == ["materials.json"]


def test_editing_an_existing_material_replaces_it_in_place(tmp_path: Path) -> None:
    first, second = _fixed(_assembly(), "panel_a", "板甲"), _fixed(_assembly(), "panel_b", "板乙")
    with _client(tmp_path) as client:
        for document in (first, second):
            assert client.put(f"/api/materials/{document['id']}", json=document, headers=CREATE).status_code == 200
        changed = _fixed(_assembly(0.08), "panel_a", "板甲改")
        assert client.put("/api/materials/panel_a", json=changed).status_code == 200
    entries = load_user_library(user_library_path(tmp_path))
    assert [entry.id for entry in entries] == ["panel_a", "panel_b"]
    assert entries[0].label == "板甲改"
    assert entries[0].model_dump(mode="json")["material"]["layers"][0]["thickness_m"] == 0.08


def _unchanged_after(tmp_path: Path, request: str, path: str, body: object, headers: dict[str, str] | None = None) -> tuple[int, str]:
    library = user_library_path(tmp_path)
    with _client(tmp_path) as client:
        assert client.put("/api/materials/keep", json=_fixed(_assembly(), "keep", "留著"), headers=CREATE).status_code == 200
        before = library.read_bytes()
        response = client.request(request, path, json=body, headers=headers)
    assert library.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir() if item.is_file()) == ["materials.json"]
    return response.status_code, response.json()["error"]


@pytest.mark.parametrize(("case", "request_kind", "path", "body", "headers", "status", "words"), [
    ("改內建", "PUT", f"/api/materials/{builtin_entries()[0].id}", _fixed(_assembly(), builtin_entries()[0].id, "改內建"), None, 403, "內建材料唯讀"),
    ("刪內建", "POST", f"/api/materials/{builtin_entries()[-1].id}/delete", {}, None, 403, "內建材料唯讀"),
    ("網址代號對不上", "PUT", "/api/materials/other", _fixed(_assembly(), "mine", "我的"), None, 400, "網址的代號 other"),
    ("新增撞到已有代號", "PUT", "/api/materials/keep", _fixed(_assembly(), "keep", "另一個"), CREATE, 409, "已經有代號 keep"),
    ("兩頁新增同名同代號", "PUT", "/api/materials/keep", _fixed(_assembly(), "keep", "留著"), CREATE, 409,
     "已有材料使用名稱「留著」，請重新打開或複製一份"),
    ("顯示名撞內建", "PUT", "/api/materials/mine", _fixed(_assembly(), "mine", builtin_entries()[0].label), None, 409, f"已有材料使用名稱「{builtin_entries()[0].label}」，請換一個名稱"),
    ("檢查不過", "PUT", "/api/materials/mine", _fixed(_assembly(-0.05), "mine", "我的"), None, 400, "多層構造›第 1 層›多孔層›層厚度：要大於 0"),
    ("刪不存在的", "POST", "/api/materials/nothing/delete", {}, None, 404, "沒有這筆使用者材料"),
])
def test_refused_saves_and_deletes_leave_the_file_byte_identical(
    tmp_path: Path, case: str, request_kind: str, path: str, body: object, headers: dict[str, str] | None,
    status: int, words: str,
) -> None:
    code, message = _unchanged_after(tmp_path, request_kind, path, body, headers)
    assert (code, words in message) == (status, True), (case, message)
    if case in ("顯示名撞內建", "兩頁新增同名同代號"):
        assert message == words


def test_deleting_a_user_material_removes_only_that_one(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        for document in (_fixed(_assembly(), "panel_a", "板甲"), _fixed(_assembly(), "panel_b", "板乙")):
            assert client.put(f"/api/materials/{document['id']}", json=document, headers=CREATE).status_code == 200
        assert client.post("/api/materials/panel_a/delete", json={}).status_code == 200
    assert [entry.id for entry in load_user_library(user_library_path(tmp_path))] == ["panel_b"]


@pytest.mark.parametrize(("case", "content"), [
    ("不是 JSON", "{ broken"),
    ("跟內建撞代號", json.dumps({"schema_version": "aosr.material_library.v1",
                              "materials": [_fixed(_assembly(), builtin_entries()[0].id, "別名")]})),
    # Astra 補審 #1090 r2（第十二批第 15 條）：同一層兩個 materials 鍵，照讀會只剩後一組，改一筆存回去前一組整批消失。
    ("兩個 materials 鍵", '{"schema_version": "aosr.material_library.v1", "materials": [%s], "materials": [%s]}'
     % (json.dumps(_fixed(_assembly(), "panel_a", "板甲")), json.dumps(_fixed(_assembly(), "panel_b", "板乙")))),
])
def test_an_unreadable_user_file_is_reported_and_never_overwritten(tmp_path: Path, case: str, content: str) -> None:
    library = user_library_path(tmp_path)
    library.write_text(content, encoding="utf-8")
    with _client(tmp_path) as client:
        listing = client.get("/api/materials").json()
        saved = client.put("/api/materials/mine", json=_fixed(_assembly(), "mine", "我的"), headers=CREATE)
        deleted = client.post("/api/materials/mine/delete", json={})
    assert all(row["builtin"] for row in listing["materials"]), case
    assert "讀不進來" in listing["user_file_problem"]
    assert (saved.status_code, deleted.status_code) == (409, 409)
    assert "讀不進來" in saved.json()["error"]
    assert library.read_text(encoding="utf-8") == content


def test_measured_tables_with_and_without_imaginary_parts_round_trip_with_their_label(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        for imaginary, material_id in ((True, "tube_full"), (False, "tube_real")):
            document = _fixed(_measured(imaginary), material_id, material_id)
            assert client.put(f"/api/materials/{material_id}", json=document, headers=CREATE).status_code == 200
        rows = {row["entry"]["id"]: row for row in client.get("/api/materials").json()["materials"] if not row["builtin"]}
    assert (rows["tube_full"]["basis"], rows["tube_real"]["basis"]) == ("實測", "近似")
    assert [point["imag_pa_s_m"] for point in rows["tube_real"]["entry"]["material"]["points"]] == [None, None]


def test_the_page_and_its_static_files_are_served(tmp_path: Path) -> None:
    chart_script, chart_style = (path.removeprefix(STATIC) for path in CHART_LIBRARY)
    # #1351 換新外框；#1899 材料庫與 03 共用收藏程式，先於材料清單載入。
    scripts = [
        "app_shell.js", chart_script, "material-cutaway.js", "material-ui.js", "material-kind.js",
        "material-preferences.js", "material-list.js", "material-elements.js", "materials.js",
    ]
    files = [*scripts, chart_style, "materials.css"]
    with _client(tmp_path) as client:
        page = client.get("/materials")
        assets = {name: client.get(f"/static/{name}") for name in files}
    assert page.status_code == 200
    assert re.findall(r'<script src="/static/([^"]+)"', page.text) == scripts
    assert {name: asset.status_code for name, asset in assets.items()} == dict.fromkeys(files, 200)
    assert '["/materials", "材料庫"' in assets["app_shell.js"].text


def _errors(document: object) -> str:
    with pytest.raises(ValidationError) as caught:
        _ENTRY.validate_python(document)
    return plain_error(caught.value)


def test_plain_errors_name_the_cell_in_the_form_words() -> None:
    family = _family()
    cavity = family | {"cavity": cast(dict[str, object], family["cavity"]) | {"range_m": [0.0, "x"]}}
    assert _errors(cavity) == "空腔深度›範圍›上限：要填數字"
    measured = _measured(False) | {
        "points": [{"frequency_hz": 100.0, "real_pa_s_m": 900.0}, {"frequency_hz": 200.0, "real_pa_s_m": -1.0}],
        "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [{"kind": "air", "thickness_m": 0.0}]}}
    assert _errors(_fixed(measured)) == "實測阻抗表›第 2 列›阻抗實部：要大於 0；實測阻抗表›底構造›第 1 層›空氣層›空腔厚度：要大於 0"
    board = _fixed({"kind": "assembly", "backing": "rigid", "layers": [{"kind": "board"}]})
    assert _errors(board) == "多層構造›第 1 層›薄板層›面密度：必填；多層構造›第 1 層›薄板層›面阻力：必填"
    assert _errors(_fixed({"kind": "assembly", "backing": "rigid", "layers": []})) == "多層構造›層：至少要 1 筆"
    assert _errors(_fixed({"kind": "what"})) == "材料：種類不認得"
    assert _errors(_fixed({"kind": "constant_impedance", "impedance_pa_s_m": None}) | {"provenance": None}) == (
        "數字從哪來：必填；固定阻抗›阻抗：必填")
    porosity = {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous",
                "model": "komatsu", "porosity": 0.9}
    message = _errors(_fixed({"kind": "assembly", "backing": "rigid", "layers": [porosity]}))
    assert message.startswith("多層構造›第 1 層›多孔層：小松纖維經驗式 多孔模型不讀孔隙率或曲折度")
    assert not re.search(r"komatsu|porosity", message)


def test_store_listing_reads_the_one_shared_path(tmp_path: Path) -> None:
    store = MaterialStore(tmp_path)
    assert store.path == tmp_path / "materials.json" == user_library_path(tmp_path)


def test_parallel_saves_both_land_and_a_failed_rename_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = MaterialStore(tmp_path)
    store.save("keep", _fixed(_assembly(), "keep", "留著"), create=True)
    barrier = Barrier(2)

    def save(material_id: str) -> None:
        barrier.wait(timeout=10)
        store.save(material_id, _fixed(_assembly(), material_id, material_id), create=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(save, ("panel_a", "panel_b")))
    assert {entry.id for entry in load_user_library(store.path)} == {"keep", "panel_a", "panel_b"}
    before = store.path.read_bytes()

    def broken(self: Path, target: object) -> Path:
        raise OSError("換名失敗")

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(OSError, match="換名失敗"):
        store.save("panel_c", _fixed(_assembly(), "panel_c", "panel_c"), create=True)
    assert store.path.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == ["materials.json"]


def test_a_body_that_is_not_json_is_a_plain_400(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        reply = client.put("/api/materials/mine", content=b"{ broken", headers={"Content-Type": "application/json"})
    assert (reply.status_code, reply.json()) == (400, {"error": "內文不是有效 JSON"})
    assert not user_library_path(tmp_path).exists()


@pytest.mark.parametrize(("material_id", "label", "error", "conflict"), [
    ("panel_a", "試片丙", "已經有代號 panel_a 的材料；換一個代號，或打開那一筆再改", "id"),
    ("panel_a", "試片甲", "已有材料使用名稱「試片甲」，請重新打開或複製一份", None),
    ("panel_a", "試片乙", "已有材料使用名稱「試片乙」，請換一個名稱", None),
    ("panel_c", "試片乙", "已有材料使用名稱「試片乙」，請換一個名稱", None),
])
def test_create_conflict_response(tmp_path: Path, material_id: str, label: str, error: str, conflict: str | None) -> None:
    with _client(tmp_path) as client:
        for key, name in (("panel_a", "試片甲"), ("panel_b", "試片乙")):
            assert client.put(f"/api/materials/{key}", json=_fixed(_assembly(), key, name), headers=CREATE).is_success
        reply = client.put(f"/api/materials/{material_id}", json=_fixed(_assembly(), material_id, label), headers=CREATE)
        assert reply.status_code == 409
        assert reply.json() == {"error": error, **({"conflict": conflict} if conflict else {})}


def test_existing_material_cannot_change_kind(tmp_path: Path) -> None:
    porous = {"kind": "porous", "material_class": "fibrous", "thickness_m": .036, "flow_resistivity_pa_s_m2": 14700}
    common = {"id": "sample", "label": "自編短棉", "provenance": "model", "source": "試片紀錄"}
    entries = {
        "構造": common | {"kind": "construction", "layers": [porous], "backing": "rigid", "product": False, "placement": "wall"},
        "固定材料": _fixed(_assembly(), "sample", "自編短棉"),
        "可最佳化材料": common | {"kind": "optimizable", "porous": porous, "porous_thickness": {
            "adjustable": True, "range_m": [.036, .072], "choices_m": [.036, .072], "initial_m": .036}},
    }
    with _client(tmp_path) as client:
        for kind, original in entries.items():
            assert client.put("/api/materials/sample", json=original, headers=CREATE).is_success
            before = user_library_path(tmp_path).read_bytes()
            for other, replacement in entries.items():
                if other == kind:
                    continue
                reply = client.put("/api/materials/sample", json=replacement)
                assert reply.status_code == 409
                assert reply.json()["error"] == f"這一筆已經存成{kind}，不能直接改成{other}；要換就複製一份"
                assert user_library_path(tmp_path).read_bytes() == before
            assert client.post("/api/materials/sample/delete", json={}).is_success


@pytest.mark.parametrize(("origin", "word"), [("literature", "文獻"), ("measured", "實測")])
def test_construction_model_put_round_trips_its_citation(tmp_path: Path, origin: str, word: str) -> None:
    original = construction(id="reed_cassette", label="編葦框", provenance=origin, source="編葦框試片簿")
    path = "/api/materials/reed_cassette"
    with _client(tmp_path) as client:
        assert client.put(path, json=original, headers=CREATE).is_success
        saved, = json.loads(user_library_path(tmp_path).read_bytes())["materials"]
        assert saved == original
        document = saved | {"provenance": "model", "notes": [
            f"原來源：{word}，出處：編葦框試片簿，網址：https://example.org/test", "自編條件"]}
        for _ in range(2):
            assert client.put(path, json=document).is_success
            assert json.loads(user_library_path(tmp_path).read_bytes())["materials"] == [document]


def test_user_product_can_be_updated_through_the_material_api(tmp_path: Path) -> None:
    original = construction(id="folded_felt", label="摺氈試片", product=True, provenance="measured")
    path = "/api/materials/folded_felt"
    with _client(tmp_path) as client:
        assert client.put(path, json=original, headers=CREATE).is_success
        assert client.put(path, json=original).is_success  # 已經寫成成品後重送同一筆。
        updated = original | {"label": "摺氈試片乙"}
        reply = client.put(path, json=updated)
        assert reply.status_code == 200, reply.text
        assert json.loads(user_library_path(tmp_path).read_bytes())["materials"] == [updated]


def test_creating_another_material_serializes_the_whole_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui import material_editor
    from aosr.materials.library import LibraryEntry, dump_user_library

    serialized = []

    def record_write(entries: tuple[LibraryEntry, ...]) -> str:
        serialized.append([entry.id for entry in entries])
        return dump_user_library(entries)

    monkeypatch.setattr(material_editor, "dump_user_library", record_write)
    with _client(tmp_path) as client:
        for key, label in [("panel_a", "第一片"), ("panel_b", "第二片")]:
            assert client.put(f"/api/materials/{key}", json=_fixed(_assembly(), key, label), headers=CREATE).is_success
    assert serialized == [["panel_a"], ["panel_a", "panel_b"]]


def test_fixed_air_with_blank_initial_depth_can_be_written(tmp_path: Path) -> None:
    document = {"kind": "optimizable", "id": "soft_sample", "label": "可調試片", "provenance": "model", "source": "樣片簿",
                "porous": {"kind": "porous", "material_class": "fibrous", "thickness_m": .034, "flow_resistivity_pa_s_m2": 14700},
                "porous_thickness": {"adjustable": True, "range_m": [.034, .068], "choices_m": [.034, .068], "initial_m": .034},
                "cavity": {"adjustable": False, "range_m": [0, 0], "initial_m": None}}
    with _client(tmp_path) as client:
        response = client.put("/api/materials/soft_sample", json=document, headers=CREATE)
    assert response.status_code == 200, response.text
    saved, = load_user_library(user_library_path(tmp_path))
    assert saved == _ENTRY.validate_python(document)


def test_create_with_id_of_another_kind_reports_id_conflict(tmp_path: Path) -> None:
    porous = {"kind": "porous", "material_class": "fibrous", "thickness_m": .043, "flow_resistivity_pa_s_m2": 15230}
    wool = {"kind": "optimizable", "id": "slab_k", "label": "試作棉丁", "provenance": "model", "source": "自編試片",
            "porous": porous, "porous_thickness": {"adjustable": True, "range_m": [.043, .086],
                                                   "choices_m": [.043, .086], "initial_m": .043}}
    with _client(tmp_path) as client:
        assert client.put("/api/materials/slab_k", json=_fixed(_assembly(), "slab_k", "試作板丙"), headers=CREATE).is_success
        reply = client.put("/api/materials/slab_k", json=wool, headers=CREATE)
    assert reply.status_code == 409
    assert reply.json() == {"error": "已經有代號 slab_k 的材料；換一個代號，或打開那一筆再改", "conflict": "id"}


def test_an_overwrite_carrying_a_stale_version_is_refused(tmp_path: Path) -> None:
    """Astra 補審 #1286-1、#1257-5、#1253-6：改回同一筆帶開頁時的版本（If-Match）；檔裡已經改過或刪掉就 409 changed、
    檔一個位元組都不動；版本對得上照存並回新版本；沒帶版本照舊不核。"""
    first = _fixed(_assembly(), "panel_a", "板甲")
    with _client(tmp_path) as client:
        assert client.put("/api/materials/panel_a", json=first, headers=CREATE).status_code == 200
        opened = next(row["version"] for row in client.get("/api/materials").json()["materials"] if not row["builtin"])
        newer = client.put("/api/materials/panel_a", json=_fixed(_assembly(0.08), "panel_a", "板甲"), headers={"If-Match": opened})
        assert newer.status_code == 200 and newer.json()["version"] != opened
        before = user_library_path(tmp_path).read_bytes()
        stale = client.put("/api/materials/panel_a", json=first, headers={"If-Match": opened})
        assert (stale.status_code, stale.json()["conflict"]) == (409, "changed")
        assert user_library_path(tmp_path).read_bytes() == before
        assert client.post("/api/materials/panel_a/delete", json={}).status_code == 200
        gone = client.put("/api/materials/panel_a", json=first, headers={"If-Match": newer.json()["version"]})
        assert (gone.status_code, gone.json()["conflict"]) == (409, "changed")
        assert [entry.id for entry in load_user_library(user_library_path(tmp_path))] == []
        assert client.put("/api/materials/panel_a", json=first).status_code == 200


# ---- 使用者可最佳化材料不准掛內建的構造預設對應（#1468 N-03） ----
# 修前：網頁存檔收下帶著 preset_members（屬於這組的構造預設）／template_preset（換樣板構造）的使用者可最佳化材料，開跑時
# with_user_materials 把整份材料庫逐筆接成家族、遇到這一筆就整件拒收——不管方案有沒有選它，所有方案的第三階段都開不了。

_LINKS = pytest.mark.parametrize("links", [
    {"preset_members": ["glass_wool_48k_50mm"]},
    {"preset_members": ["glass_wool_48k_50mm", "glass_wool_48k_100mm"], "template_preset": "glass_wool_48k_100mm"},
], ids=["members", "members_and_template"])


def _screen_fix(label: str) -> str:
    """拒收句教的修法：畫面上真的有的路（按鈕照畫面上的字），不提改檔（#1468 N-03 第三輪）。"""
    return f"請在材料頁打開「{label}」直接儲存一次就會修好（或在清單上按「複製去改」、在設計器按「複製一份」存成新的，再刪掉舊的）"


def _legacy_library(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    """修前存進去（或手改）的舊檔：一筆帶構造預設對應的使用者可最佳化材料（自編的代號與名字）。"""
    legacy = _family() | {"id": "old_wool", "label": "舊棉試片", "preset_members": ["glass_wool_48k_50mm"],
                          "template_preset": "glass_wool_48k_50mm"}
    path = user_library_path(tmp_path)
    path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "materials": [legacy]}, ensure_ascii=False), encoding="utf-8")
    return path, legacy


@_LINKS
def test_saving_a_user_optimizable_with_builtin_preset_links_is_refused(tmp_path: Path, links: dict[str, object]) -> None:
    """從內建可最佳化材料照抄、只改代號與名字送進存檔介面：當場拒收、點名哪一筆、講怎麼改，檔不建。"""
    with _client(tmp_path) as client:
        reply = client.put("/api/materials/my_wool", json=_family() | links, headers=CREATE)
    assert reply.status_code == 400, reply.text
    error = reply.json()["error"]
    assert "「我的棉」" in error and "my_wool" in error, error
    assert "構造預設" in error and "這次沒有存" in error, error
    assert "請在材料頁用「＋ 自己做一個」或「複製去改」做這一筆，做出來的不會帶這兩格" in error, error
    assert not user_library_path(tmp_path).exists()


@pytest.mark.parametrize("spelled", [True, False], ids=["empty_fields", "omitted_fields"])
def test_a_user_optimizable_without_preset_links_is_saved(tmp_path: Path, spelled: bool) -> None:
    """控制組：兩格寫成空的或根本不寫，照收；讀回來兩格都是空的，開跑也接得成家族。"""
    document = _family() if spelled else {key: value for key, value in _family().items()
                                          if key not in ("preset_members", "template_preset")}
    with _client(tmp_path) as client:
        assert client.put("/api/materials/my_wool", json=document, headers=CREATE).status_code == 200
    saved, = load_user_library(user_library_path(tmp_path))
    assert isinstance(saved, OptimizableEntry)
    assert (saved.preset_members, saved.template_preset) == ((), None)
    chosen = with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                 load_construction_presets(config_path("construction_presets.toml")), (saved,))
    assert chosen.settings.family[-1].id == "my_wool"


def test_a_legacy_entry_with_preset_links_blocks_only_itself(tmp_path: Path) -> None:
    """檔裡已經有一筆舊的：清單照列；原樣重存也拒收（不回「已儲存」、檔一個位元組都不動）；存別筆、刪掉它照常——
    擋的是送進來的那一筆，不擋整份檔。"""
    path, legacy = _legacy_library(tmp_path)
    before = path.read_bytes()
    with _client(tmp_path) as client:
        listing = client.get("/api/materials").json()
        assert listing["user_file_problem"] is None
        assert "old_wool" in [row["entry"]["id"] for row in listing["materials"]]
        again = client.put("/api/materials/old_wool", json=legacy)
        assert again.status_code == 400, again.text
        # 檔裡已經有的這一筆：拒收句教畫面上的路（設計器打開直接存一次會丟掉這兩格），不提改檔。
        assert _screen_fix("舊棉試片") in again.json()["error"] and "材料庫檔" not in again.json()["error"]
        assert path.read_bytes() == before
        assert client.put("/api/materials/my_wool", json=_family(), headers=CREATE).status_code == 200
        assert client.post("/api/materials/old_wool/delete", json={}).status_code == 200
    assert [entry.id for entry in load_user_library(path)] == ["my_wool"]


def test_a_legacy_entry_names_itself_and_the_fix_when_the_search_is_refused(tmp_path: Path) -> None:
    """舊檔開跑時那一句：點名哪一筆、講明不管方案有沒有選它都開不了、怎麼在材料頁修。"""
    path, _ = _legacy_library(tmp_path)
    with pytest.raises(MaterialsRefused) as refused:
        with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                            load_construction_presets(config_path("construction_presets.toml")), load_user_library(path))
    words = str(refused.value)
    assert "「舊棉試片」" in words and "old_wool" in words
    assert "不管這次方案有沒有選它" in words and _screen_fix("舊棉試片") in words and "材料庫檔" not in words, words


@pytest.mark.parametrize("fix", ["copy_then_delete", "clear_in_file", "clear_by_api"])
def test_a_legacy_entry_with_preset_links_can_be_fixed_and_the_search_then_opens(tmp_path: Path, fix: str) -> None:
    """舊檔不會讓人卡死：材料頁列得出那一筆；複製存成新的（複本不帶這兩格，同畫面上的複製）再刪舊的、手改檔清空這兩格，
    走完第三階段都接得成家族。``clear_by_api``：同代號送清空後的內容伺服器照收——設計器打開直接存一次送的就是這個
    （存回前丟掉這兩格，畫面那一段在 test_gui_material_legacy_preset_links_browser）。"""
    path, legacy = _legacy_library(tmp_path)
    plain = {key: value for key, value in legacy.items() if key not in ("preset_members", "template_preset")}
    search = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    with pytest.raises(MaterialsRefused):
        with_user_materials(search, presets, load_user_library(path))
    with _client(tmp_path) as client:
        rows = client.get("/api/materials").json()["materials"]
        assert [row["entry"]["label"] for row in rows if not row["builtin"]] == ["舊棉試片"]
        if fix == "copy_then_delete":
            copy = plain | {"id": "old_wool_copy", "label": "舊棉試片（複本）"}
            assert client.put("/api/materials/old_wool_copy", json=copy, headers=CREATE).status_code == 200
            assert client.post("/api/materials/old_wool/delete", json={}).status_code == 200
        elif fix == "clear_by_api":
            assert client.put("/api/materials/old_wool", json=plain).status_code == 200
        else:
            path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "materials": [plain]}, ensure_ascii=False), encoding="utf-8")
        listing = client.get("/api/materials").json()
    wanted = "old_wool_copy" if fix == "copy_then_delete" else "old_wool"
    assert listing["user_file_problem"] is None
    assert [row["entry"]["id"] for row in listing["materials"] if not row["builtin"]] == [wanted]
    chosen = with_user_materials(search, presets, load_user_library(path))
    assert chosen.settings.family[-1].id == wanted
