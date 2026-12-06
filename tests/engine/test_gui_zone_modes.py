"""每一區選做法時方案那一區換什麼（#1105，#1082 第 1-3 段）：固定的多層構造貼在原牆上、換一組時原牆不跟著變、
不貼與交給搜尋放回原牆、固定阻抗與實測表直接取代、看不出原牆照實說、指了原方案照原方案取；拒收的原因。

一律用 109 號房的長寬高；原牆是參考方案的固定阻抗（來自已驗輸入），不在考卷裡自己造阻抗數字當原牆。
"""
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.materials.construction_models import Assembly
from aosr.materials.library import FixedEntry, builtin_entries
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import NEW, room109_document

PRESET = "glass_wool_48k_50mm"
OTHER = "fabric_pet_a_gap100"
_TABLE: dict[str, object] = {
    "kind": "measured_impedance", "source_and_conditions": "阻抗管內徑 40 mm、垂直入射、樣品 50 mm",
    "points": [{"frequency_hz": f, "real_pa_s_m": r} for f, r in ((100.0, 900.0), (200.0, 700.0), (400.0, 500.0))],
    "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]}}
USER_LIBRARY = {"schema_version": "aosr.material_library.v1", "materials": [
    {"kind": "fixed", "id": "panel_measured", "label": "實測吸音板（只有實部）", "provenance": "measured",
     "source": "阻抗管", "material": _TABLE}]}


def _zones(document: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    return cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])


def _cut_document() -> dict[str, object]:
    """x0 牆畫一個框，其餘自動補滿；三區都是原牆（參考方案的固定阻抗）。"""
    document = room109_document()
    result = cut_wall(document, "x0", [CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])
    _zones(document)["x0"] = cast(list[dict[str, object]], result["zones"])
    return document


def _preset_layers(material_id: str) -> list[object]:
    entry = next(item for item in builtin_entries() if item.id == material_id)
    assert isinstance(entry, FixedEntry) and isinstance(entry.material, Assembly)
    return cast(list[object], entry.material.model_dump(mode="json")["layers"])


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _post(client: TestClient, document: dict[str, object], zone: str, **choice: object) -> tuple[int, dict[str, object]]:
    response = client.post("/api/zone-material", json={"scheme": document, "wall": "x0", "zone": zone, **choice})
    return response.status_code, cast(dict[str, object], response.json())


def _put(document: dict[str, object], zone: str, material: object) -> None:
    next(item for item in _zones(document)["x0"] if item.get("id") == zone)["material"] = material


def test_a_stale_material_version_is_refused_with_409(client: TestClient, tmp_path: Path) -> None:
    entry = construction("zone_wall", id="versioned_panel", label="版號測試棉", layers=_preset_layers(PRESET))
    saved = client.put("/api/materials/versioned_panel", json=entry)
    assert saved.status_code == 200, saved.json()
    version = saved.json()["version"]
    document = _cut_document()
    choice = {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": entry["id"]}
    code, applied = _batch(client, document, {**choice, "material_version": version})
    assert code == 200, applied
    _put(document, "z1", cast(list[dict[str, object]], applied["changes"])[0]["material"])
    path = tmp_path / "schemes" / "version-check.json"
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    before = path.read_bytes()
    layers = cast(list[dict[str, object]], entry["layers"])
    layers[0]["thickness_m"] = 0.1
    changed = client.put("/api/materials/versioned_panel", json=entry)
    assert changed.status_code == 200 and changed.json()["version"] != version, changed.json()
    code, stale = _batch(client, document, {**choice, "material_version": version})
    assert code == 409, stale
    assert "版號測試棉" in str(stale["error"]) and "改過" in str(stale["error"])
    assert "changes" not in stale and path.read_bytes() == before
    # 舊網頁沒有送版號，仍照現在材料庫的那一份收；內建材料的版號是 null，不必送。
    code, legacy = _batch(client, document, choice)
    assert code == 200, legacy
    material = cast(dict[str, object], cast(list[dict[str, object]], legacy["changes"])[0]["material"])
    assert material["layers"] == layers
    builtin = next(row for row in client.get("/api/materials").json()["materials"] if row["entry"]["id"] == PRESET)
    assert builtin["version"] is None
    code, accepted = _batch(client, document, {**choice, "material_id": PRESET})
    assert code == 200, accepted


def test_one_stale_zone_refuses_the_whole_batch_and_names_that_zone(client: TestClient) -> None:
    entry = construction("zone_wall", id="versioned_panel", label="版號測試棉")
    saved = client.put("/api/materials/versioned_panel", json=entry)
    assert saved.status_code == 200, saved.json()
    entry["notes"] = ["別的分頁改了說明，層序仍一樣"]
    assert client.put("/api/materials/versioned_panel", json=entry).status_code == 200
    document = _cut_document()
    before = deepcopy(document)
    code, stale = _batch(client, document,
                         {"wall": "x0", "zone": "auto1", "choice": "fixed", "material_id": PRESET},
                         {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": entry["id"],
                          "material_version": saved.json()["version"]})
    assert code == 409, stale
    assert (stale["index"], stale["wall"], stale["zone"]) == (1, "x0", "z1")
    assert all(word in str(stale["error"]) for word in ("前牆", "z1", "版號測試棉", "一區都沒改"))
    assert "changes" not in stale and document == before
    # 即使方案現在就是材料庫最新那一筆，舊預覽的版號仍須核，不能被 already_on 的重套捷徑放過。
    code, applied = _post(client, document, "z1", choice="fixed", material_id=entry["id"])
    assert code == 200, applied
    _put(document, "z1", applied["material"])
    code, refused = _post(client, document, "z1", choice="fixed", material_id=entry["id"], material_version=saved.json()["version"])
    assert code == 409, refused


def test_reselected_backing_checks_version_but_kept_backing_does_not(client: TestClient) -> None:
    entry = construction("rigid", id="versioned_backing", label="版號測試背牆")
    saved = client.put("/api/materials/versioned_backing", json=entry)
    assert saved.status_code == 200, saved.json()
    document = _cut_document()
    args = {"choice": "backing", "material_id": entry["id"], "material_version": saved.json()["version"]}
    code, applied = _post(client, document, "z1", **args)
    assert code == 200, applied
    _put(document, "z1", applied["material"])
    entry["notes"] = ["別的分頁改過"]
    assert client.put("/api/materials/versioned_backing", json=entry).status_code == 200
    code, stale = _post(client, document, "z1", **args, backing_wall=applied["backing_wall"], keep_backing=False)
    assert code == 409, stale
    code, kept = _post(client, document, "z1", **args, backing_wall=applied["backing_wall"], keep_backing=True)
    assert code == 200 and kept["material"] == applied["material"], kept
    assert client.post("/api/materials/versioned_backing/delete", json={}).status_code == 200
    code, kept = _post(client, document, "z1", **args, backing_wall=applied["backing_wall"], keep_backing=True)
    assert code == 200 and kept["material"] == applied["material"], kept
    code, missing = _post(client, document, "z1", **args, keep_backing=False)
    assert code == 404, missing


def test_versioned_missing_or_unreadable_materials_keep_their_original_errors(client: TestClient, tmp_path: Path) -> None:
    entry = construction("zone_wall", id="versioned_panel")
    saved = client.put("/api/materials/versioned_panel", json=entry)
    assert saved.status_code == 200, saved.json()
    args = {"choice": "fixed", "material_id": entry["id"], "material_version": saved.json()["version"]}
    assert client.post("/api/materials/versioned_panel/delete", json={}).status_code == 200
    code, missing = _post(client, _cut_document(), "z1", **args)
    assert code == 404 and "versioned_panel" in str(missing["error"]), missing
    (tmp_path / "materials.json").write_text("{broken", encoding="utf-8")
    code, broken = _post(client, _cut_document(), "z1", **args)
    assert code == 400 and "使用者材料庫讀不進來" in str(broken["error"]), broken


def test_a_65_character_zone_id_can_change_material(client: TestClient) -> None:
    document = _cut_document()
    identifier = "a" * 65
    next(item for item in _zones(document)["x0"] if item.get("id") == "z1")["id"] = identifier
    Scheme.model_validate(document)
    response = client.post("/api/zone-material/batch", json={"scheme": document, "changes": [
        {"wall": "x0", "zone": identifier, "choice": "fixed", "material_id": PRESET}]})
    assert response.status_code == 200, response.json()
    changed, = response.json()["changes"]
    assert changed["material"]["kind"] == "mounted_on_wall"
    assert changed["material"]["layers"] == _preset_layers(PRESET)


def test_same_build_has_one_home() -> None:
    from aosr.gui import zone_modes

    assert not hasattr(zone_modes, "_same_build")
    assert not hasattr(zone_modes, "_without_notes")


def test_fixed_assembly_mounts_on_the_original_wall_and_switching_keeps_that_wall(client: TestClient) -> None:
    document = _cut_document()
    wall = deepcopy(_zones(document)["x0"][0]["material"])
    status, data = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert status == 200, data
    mounted = cast(dict[str, object], data["material"])
    assert mounted == {"kind": "mounted_on_wall", "layers": _preset_layers(PRESET), "wall": wall}
    assert data["origin"] == "current" and "貼在原牆上" in str(data["note"]) and "看不出原牆" not in str(data["note"])
    # 換另一組：還是貼在同一面原牆上（不是貼在上一組外面）。
    _put(document, "z1", mounted)
    status, data = _post(client, document, "z1", choice="fixed", material_id=OTHER)
    assert status == 200 and data["origin"] == "unwrapped"
    assert data["material"] == {"kind": "mounted_on_wall", "layers": _preset_layers(OTHER), "wall": wall}
    # 不貼／交給搜尋：放回原牆。
    _put(document, "z1", data["material"])
    status, data = _post(client, document, "z1", choice="original")
    assert status == 200 and data["material"] == wall and data["origin"] == "unwrapped"
    Scheme.model_validate(document)
    # 剛切出來、沒貼過的區選「交給搜尋」：現在的材料就是原牆，不跳警告。
    status, data = _post(client, document, "auto1", choice="original")
    assert status == 200 and data["origin"] == "current" and data["note"] == "這一區放回原牆"


def test_measured_table_replaces_the_wall_and_cannot_be_unwrapped_without_an_original(client: TestClient,
                                                                                       tmp_path: Path) -> None:
    (tmp_path / "materials.json").write_text(json.dumps(USER_LIBRARY, ensure_ascii=False), encoding="utf-8")
    document = _cut_document()
    wall = deepcopy(_zones(document)["x0"][0]["material"])
    status, data = _post(client, document, "z1", choice="fixed", material_id="panel_measured")
    assert status == 200, data
    material = cast(dict[str, object], data["material"])
    assert material["kind"] == "measured_impedance" and "直接取代" in str(data["note"])
    assert [point["imag_pa_s_m"] for point in cast(list[dict[str, object]], material["points"])] == [0.0, 0.0, 0.0]
    # 沒指原方案：拆不出原牆，照現在的材料不動、照實說。
    _put(document, "z1", material)
    status, data = _post(client, document, "z1", choice="original")
    assert status == 200 and data["origin"] == "unknown" and data["material"] == material
    assert "看不出原牆" in str(data["note"])
    # 指了原方案：照原方案蓋住這一區的那一塊取原牆。
    original = room109_document("room109-original")
    (tmp_path / "schemes").mkdir(exist_ok=True)
    (tmp_path / "schemes" / "room109-original.json").write_text(Scheme.model_validate(original).model_dump_json())
    status, data = _post(client, document, "z1", choice="original", original_scheme_id="room109-original")
    assert status == 200 and data["origin"] == "original_scheme" and data["material"] == wall


@pytest.mark.parametrize(("choice", "status", "words"), [
    ({"choice": "fixed", "material_id": "glass_wool_48k"}, 400, "可最佳化材料"),
    ({"choice": "fixed", "material_id": "no_such_material"}, 404, "沒有「no_such_material」"),
    ({"choice": "fixed"}, 400, "要給材料代號"),
    ({"choice": "original", "original_scheme_id": "gone"}, 404, "不在了"),
])
def test_bad_choices_are_refused_in_plain_words(client: TestClient, choice: dict[str, object], status: int,
                                                words: str) -> None:
    code, data = _post(client, _cut_document(), "z1", **choice)
    assert code == status and words in str(data["error"])


def test_unknown_zone_unreadable_library_and_half_filled_form_are_refused(client: TestClient, tmp_path: Path) -> None:
    document = _cut_document()
    code, data = _post(client, document, "nope", choice="original")
    # 牆照表單上的名字叫（這間 x0 是前牆），不寫座標代號、也不寫「x 起點牆」那種座標名。
    assert code == 400 and "前牆沒有「nope」這一區" in str(data["error"]) and "x0" not in str(data["error"]), data
    (tmp_path / "materials.json").write_text("{not json", encoding="utf-8")
    code, data = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert code == 400 and "使用者材料庫讀不進來" in str(data["error"])
    broken = deepcopy(document)
    cast(dict[str, object], broken["scene"])["room_m"] = {"Lx": -1.0, "Ly": 1.0, "Lz": 1.0}
    code, data = _post(client, broken, "z1", choice="original")
    assert code == 400 and "方案表單還有格子沒填好" in str(data["error"])


def test_original_zone_that_is_itself_mounted_cannot_take_another_layer(client: TestClient, tmp_path: Path) -> None:
    original = room109_document("room109-treated")
    wall = deepcopy(_zones(original)["x0"][0]["material"])
    _zones(original)["x0"][0]["material"] = {"kind": "mounted_on_wall", "layers": _preset_layers(PRESET), "wall": wall}
    (tmp_path / "schemes").mkdir(exist_ok=True)
    (tmp_path / "schemes" / "room109-treated.json").write_text(Scheme.model_validate(original).model_dump_json())
    document = _cut_document()
    _put(document, "z1", {"kind": "measured_impedance", **{k: v for k, v in _TABLE.items() if k != "kind"},
                          "points": [{**point, "imag_pa_s_m": 0.0} for point in cast(list[dict[str, object]], _TABLE["points"])]})
    code, data = _post(client, document, "z1", choice="fixed", material_id=OTHER, original_scheme_id="room109-treated")
    assert code == 400 and "不能再貼一層" in str(data["error"])


def test_named_original_scheme_wins_over_unwrapping_like_the_improvement_baseline(client: TestClient,
                                                                                    tmp_path: Path) -> None:
    """已經貼過的區、又指了原方案：照原方案取原牆，跟 1-5 改善基準（derive_baseline）同一個先後，不拆貼上的層。"""
    original = room109_document("room109-carpeted")
    _zones(original)["x0"][0]["material"] = {"kind": "assembly", "layers": _preset_layers(OTHER), "backing": "rigid"}
    (tmp_path / "schemes").mkdir(exist_ok=True)
    (tmp_path / "schemes" / "room109-carpeted.json").write_text(Scheme.model_validate(original).model_dump_json())
    document = _cut_document()
    wall = deepcopy(_zones(document)["x0"][0]["material"])
    _put(document, "z1", {"kind": "mounted_on_wall", "layers": _preset_layers(PRESET), "wall": wall})
    code, data = _post(client, document, "z1", choice="original", original_scheme_id="room109-carpeted")
    assert code == 200 and data["origin"] == "original_scheme"
    assert data["material"] == _zones(original)["x0"][0]["material"]


def test_choosing_what_the_original_wall_already_is_keeps_the_wall_instead_of_doubling_it(client: TestClient) -> None:
    """#1175：原牆本身就是那一套多層構造（天花的吊頂），再選同一筆不准包成貼在原牆上（兩層疊在一起）：放原牆、回
    same_as_original 給網頁改成保留原牆；換別的照常貼上去；已經疊成兩層的那一區（老闆 11-15 存的：貼的層＝原牆的層）
    再選同一筆，也拆回原牆一份。"""
    document = _cut_document()
    built = {"kind": "assembly", "layers": _preset_layers(PRESET), "backing": "rigid"}
    _put(document, "z1", built)
    status, data = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert status == 200, data
    assert data["material"] == built and data["same_as_original"] is True and "一模一樣" in str(data["note"])
    status, data = _post(client, document, "z1", choice="fixed", material_id=OTHER)
    assert status == 200 and data["same_as_original"] is False
    assert data["material"] == {"kind": "mounted_on_wall", "layers": _preset_layers(OTHER), "wall": built}
    _put(document, "z1", {"kind": "mounted_on_wall", "layers": _preset_layers(PRESET), "wall": built})
    status, data = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert status == 200 and data["same_as_original"] is True and data["material"] == built


def test_whole_wall_of_a_six_number_scheme_is_found_through_the_validated_inputs(client: TestClient) -> None:
    """六面都是整面固定阻抗的方案驗證後折回六個數字：整面那一區照計算同一條驗證拿材料，照樣換得了。"""
    document = room109_document()
    wall = deepcopy(_zones(document)["y0"][0]["material"])
    response = client.post("/api/zone-material", json={"scheme": document, "wall": "y0", "zone": "whole_wall",
                                                       "choice": "fixed", "material_id": PRESET})
    data = cast(dict[str, object], response.json())
    assert response.status_code == 200, data
    assert data["material"] == {"kind": "mounted_on_wall", "layers": _preset_layers(PRESET), "wall": wall}


# 一次換好幾區（#1176 第 B 支，``/api/zone-material/batch``）：每一區照單筆同一套規則算、全有或全無、不寫檔。
def _batch(client: TestClient, document: dict[str, object], *changes: Mapping[str, object],
           **extra: object) -> tuple[int, dict[str, object]]:
    response = client.post("/api/zone-material/batch", json={"scheme": document, "changes": list(changes), **extra})
    return response.status_code, cast(dict[str, object], response.json())


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_original_missing_purpose_explains_the_problem_in_chinese(client: TestClient, tmp_path: Path, batch: bool) -> None:
    original = room109_document("before")
    del original["purpose"]
    folder = tmp_path / "schemes"
    folder.mkdir(exist_ok=True)
    (folder / "before.json").write_text(json.dumps(original))
    draft = _cut_document()
    if batch:
        status, result = _batch(client, draft, {"wall": "x0", "zone": "z1", "choice": "original"}, original_scheme_id="before")
    else:
        status, result = _post(client, draft, "z1", choice="original", original_scheme_id="before")
    expected = "原方案「before」讀不進來：方案用途：缺這一格" + ("；一區都沒改" if batch else "")
    assert (status, result["error"]) == (400, expected)


def _files(root: Path) -> list[tuple[str, bytes]]:
    return sorted((str(path.relative_to(root)), path.read_bytes()) for path in root.rglob("*") if path.is_file())


def test_missing_other_wall_refuses_even_a_batch_of_bare_constructions(client: TestClient, tmp_path: Path) -> None:
    original = room109_document("before")
    del _zones(original)["y0"]
    folder = tmp_path / "schemes"
    folder.mkdir(exist_ok=True)
    (folder / "before.json").write_text(json.dumps(original))
    current = _cut_document()
    choice = {"wall": "x0", "zone": "z1", "choice": "original"}
    other = {**choice, "zone": "auto1"}
    ordinary = _batch(client, current, choice, other, original_scheme_id="before")
    assert ordinary[0] == 400 and ordinary[1]["index"] is None
    doc = construction("air", id="test_panel")
    assert client.put("/api/materials/test_panel", json=doc).status_code == 200
    material = {"kind": "assembly", "layers": doc["layers"], "backing": "air"}
    _put(current, "z1", material)
    assert _batch(client, current, choice, other, original_scheme_id="before") == ordinary
    _put(current, "auto1", material)
    assert _batch(client, current, choice, other, original_scheme_id="before") == ordinary


def test_a_batch_gives_each_zone_what_the_one_zone_endpoint_gives_and_writes_nothing(client: TestClient, tmp_path: Path) -> None:
    document = _cut_document()
    changes = [{"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": PRESET},
               {"wall": "x0", "zone": "auto1", "choice": "original"},
               {"wall": "x0", "zone": "auto2", "choice": "fixed", "material_id": OTHER}]
    before = _files(tmp_path)
    status, data = _batch(client, document, *changes)
    assert status == 200, data
    singles = [_post(client, document, str(change["zone"]), **{key: value for key, value in change.items()
                                                               if key not in ("wall", "zone")})[1] for change in changes]
    assert data == {"changes": singles}
    assert [cast(dict[str, object], item["material"])["kind"] for item in singles] == ["mounted_on_wall", "constant_impedance",
                                                                                      "mounted_on_wall"]
    assert _files(tmp_path) == before


def test_one_bad_zone_in_the_middle_refuses_the_whole_batch_and_says_which(client: TestClient, tmp_path: Path) -> None:
    """中間那一筆不成：整批不成、一區的結果都不回，寫明是哪一區、為什麼、一區都沒改；第幾筆與那一區自己的原因另外回給網頁。"""
    document = _cut_document()
    good = {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": PRESET}
    status, data = _batch(client, document, good, {"wall": "x0", "zone": "auto1", "choice": "fixed", "material_id": "no_such_material"},
                          {"wall": "x0", "zone": "auto2", "choice": "original"})
    assert status == 404 and "changes" not in data
    assert data["index"] == 1 and data["wall"] == "x0" and data["zone"] == "auto1"
    assert data["reason"] == "材料庫裡沒有「no_such_material」這一筆"
    assert str(data["error"]).endswith("「自動 auto1」：材料庫裡沒有「no_such_material」這一筆；一區都沒改"), data
    # 畫面跟方案對不上的區、可最佳化材料當固定、指定材料卻沒給材料、同一區出現兩次：照樣整批不成、點名那一區；
    # 給人看的那一句牆照表單上的名字叫，不出現座標代號 x0。
    for bad, status_code, words in (({"wall": "x0", "zone": "nope", "choice": "original"}, 400, "沒有「nope」這一區"),
                                    ({"wall": "x0", "zone": "auto2", "choice": "fixed", "material_id": "glass_wool_48k"}, 400, "可最佳化材料"),
                                    ({"wall": "x0", "zone": "auto2", "choice": "fixed"}, 400, "選固定材料要給材料代號"),
                                    ({"wall": "x0", "zone": "z1", "choice": "original"}, 400, "同一區在這一批裡出現兩次")):
        status, data = _batch(client, document, good, bad)
        assert status == status_code and data["index"] == 1 and words in str(data["reason"]), data
        assert str(data["error"]).endswith("；一區都沒改") and "x0" not in str(data["error"]), data
        if bad["zone"] == "nope":  # 那一區自己的原因也照表單牆名（這間 x0 是前牆），整句只有一種叫法
            assert str(data["reason"]).startswith("前牆沒有「nope」"), data
    # 不是哪一區的問題（材料庫讀不進來、原方案不在了、請求沒有任何一區）：一樣一區都沒改，沒有第幾筆。
    status, data = _batch(client, document, good, original_scheme_id="gone")
    assert status == 404 and data["index"] is None and str(data["error"]).endswith("不在了；在上面「原方案」重選；一區都沒改")
    status, data = _batch(client, document)
    assert status == 400 and "至少一區" in str(data["error"])
    (tmp_path / "materials.json").write_text("{not json", encoding="utf-8")
    status, data = _batch(client, document, good)
    assert status == 400 and data["index"] is None and "使用者材料庫讀不進來" in str(data["error"])
    assert str(data["error"]).endswith("；一區都沒改")


def test_a_zone_picked_as_what_it_already_is_is_flagged_inside_a_batch_too(client: TestClient) -> None:
    """#1175 那一條在一批裡照樣成立：原牆本身就是那一套多層構造的區選同一筆，回原牆一份、旗標 same_as_original；同一批別區照常貼上去。"""
    document = _cut_document()
    built = {"kind": "assembly", "layers": _preset_layers(PRESET), "backing": "rigid"}
    _put(document, "z1", built)
    status, data = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "fixed", "material_id": PRESET},
                          {"wall": "x0", "zone": "auto1", "choice": "fixed", "material_id": PRESET})
    assert status == 200, data
    first, second = cast(list[dict[str, object]], data["changes"])
    assert first["same_as_original"] is True and first["material"] == built and "一模一樣" in str(first["note"])
    assert second["same_as_original"] is False and cast(dict[str, object], second["material"])["kind"] == "mounted_on_wall"


@pytest.mark.parametrize("backing", ["rigid", "air", "zone_wall"])
def test_assign_construction_obeys_backing_and_recognizes_an_uncertain_origin(client: TestClient, backing: str) -> None:
    doc = construction(backing)
    assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    scheme = _cut_document()
    original = _zones(scheme)["x0"][0]["material"]
    code, data = _post(client, scheme, "z1", choice="fixed", material_id=doc["id"])
    assert code == 200, data
    assert data["picked_entry"] == (None if backing == "zone_wall" else doc["id"])
    if backing == "zone_wall":
        assert data["material"] == {"kind": "mounted_on_wall", "layers": doc["layers"], "wall": original}
    else:
        assert data["material"] == {"kind": "assembly", "layers": doc["layers"], "backing": backing}
        assert "直接取代" in str(data["note"])
    _put(scheme, "z1", data["material"])
    code, restored = _post(client, scheme, "z1", choice="original")
    assert restored["picked_entry"] is None
    assert code == 200 and restored["origin"] == ("unwrapped" if backing == "zone_wall" else "unknown")


@pytest.mark.parametrize("backing", ["air", "rigid"])
def test_zone_wall_with_identical_original_layers_keeps_that_wall(client: TestClient, backing: str) -> None:
    doc = construction("zone_wall")
    assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    scheme = _cut_document()
    original = {"kind": "assembly", "layers": doc["layers"], "backing": backing}
    _put(scheme, "z1", original)
    code, data = _post(client, scheme, "z1", choice="fixed", material_id=doc["id"])
    assert code == 200 and data["same_as_original"] is True and data["material"] == original


def test_zone_wall_refuses_to_mount_over_an_already_mounted_original(client: TestClient, tmp_path: Path) -> None:
    doc = construction("zone_wall")
    assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    original = room109_document("built")
    zone = _zones(original)["x0"][0]
    zone["material"] = {"kind": "mounted_on_wall", "layers": doc["layers"], "wall": zone["material"]}
    (tmp_path / "schemes" / "built.json").write_text(Scheme.model_validate(original).model_dump_json())
    code, data = _post(client, _cut_document(), "z1", choice="fixed", material_id=doc["id"], original_scheme_id="built")
    assert code == 400 and "不能再貼一層" in str(data["error"])


def test_unknown_original_cannot_match_a_zone_wall_stack(client: TestClient) -> None:
    base = construction("rigid", id="base_panel", label="整塊面板")
    facing = construction("zone_wall")
    for doc in (base, facing):
        assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    scheme = _cut_document()
    code, replaced = _post(client, scheme, "z1", choice="fixed", material_id=base["id"])
    assert code == 200
    _put(scheme, "z1", replaced["material"])
    code, mounted = _post(client, scheme, "z1", choice="fixed", material_id=facing["id"])
    assert code == 200 and mounted["origin"] == "unknown"
    assert mounted["same_as_original"] is False and "看不出原牆" in str(mounted["note"])
    assert mounted["material"] == {"kind": "mounted_on_wall", "layers": facing["layers"], "wall": replaced["material"]}


def test_reselecting_a_bare_copy_is_recorded_and_over_depth_without_an_original(client: TestClient) -> None:
    doc = construction("air")
    scheme = _cut_document()
    surface = {"kind": "assembly", "backing": "air", "layers": doc["layers"]}
    _put(scheme, "z1", surface)
    assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    code, original = _post(client, scheme, "z1", choice="original")
    assert code == 200 and original["origin"] == "unknown" and "看不出" in str(original["note"])
    code, picked = _post(client, scheme, "z1", choice="fixed", material_id=doc["id"])
    assert code == 200 and picked["material"] == surface and picked["same_as_original"] is False
    assert picked["picked_entry"] == doc["id"]
    design = {"scheme_id": scheme["scheme_id"], "zones": {"x0": {"z1": {
        "mode": "fixed", "max_depth_m": 0.01, "picked_entry": picked["picked_entry"]}}}}
    page = client.post("/api/zone-limits", json={"scheme": scheme, "design": design}).json()
    assert page["picked_constructions"]["x0"]["z1"]["state"] == "picked" and page["red"] == 1
    note = str(picked["note"])
    assert f"記成選上去的「{doc['label']}」" in note and "看不出" not in note
    assert "如果這一區本來就是它，改選「沒圈，用初始材質」或在上面指定原方案" in note
    assert "picked_construction" not in picked


def test_reselecting_a_bare_copy_with_a_different_original_only_explains_the_pick(client: TestClient, tmp_path: Path) -> None:
    doc = construction("air")
    assert client.put(f"/api/materials/{doc['id']}", json=doc).status_code == 200
    (tmp_path / "schemes" / "before.json").write_text(json.dumps(room109_document("before")))
    scheme = _cut_document()
    _put(scheme, "z1", {"kind": "assembly", "backing": "air", "layers": doc["layers"]})
    code, picked = _post(client, scheme, "z1", choice="fixed", material_id=doc["id"], original_scheme_id="before")
    assert code == 200 and picked["origin"] == "original_scheme" and picked["same_as_original"] is False
    assert picked["note"] == f"記成選上去的「{doc['label']}」，整塊構造直接取代這一區的牆面。"


def test_legacy_only_library_keeps_the_single_and_batch_response_bytes(client: TestClient) -> None:
    scheme = _cut_document()
    choice = {"choice": "original", "wall": "x0", "zone": "z1"}
    expected = {"material": _zones(scheme)["x0"][0]["material"], "note": "這一區放回原牆",
                "origin": "current", "same_as_original": False}
    for path, arguments, response in (("", choice, expected), ("/batch", {"changes": [choice]}, {"changes": [expected]})):
        received = client.post("/api/zone-material" + path, json={"scheme": scheme, **arguments})
        assert received.status_code == 200
        assert received.content == json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode()
    _, modern = _post(client, scheme, "z1", choice="original", picked_entry=None)
    assert modern == {**expected, "picked_entry": None}


def test_recorded_pick_preserves_the_reason_restoring_a_crossed_original_fails(client: TestClient, tmp_path: Path) -> None:
    doc = construction("air", id="crossed_sample")
    assert client.put("/api/materials/crossed_sample", json=doc).status_code == 200
    scheme = _cut_document()
    material = {"kind": "assembly", "backing": "air", "layers": doc["layers"]}
    _put(scheme, "z1", material)
    original = room109_document("before")
    pieces = cut_wall(original, "x0", [CutBox(id="small", u_m=(0.0, 0.5), v_m=(0.0, 0.6))])
    _zones(original)["x0"] = cast(list[dict[str, object]], pieces["zones"])
    (tmp_path / "schemes" / "before.json").write_text(json.dumps(original))
    args = {"choice": "original", "original_scheme_id": "before"}
    expected = _post(client, scheme, "z1", **args)
    assert expected[0] == 400 and "沿原方案的切線切開" in str(expected[1]["error"])
    assert _post(client, scheme, "z1", **args, picked_entry=doc["id"]) == expected


def test_recorded_id_only_affects_the_material_mismatch_note(client: TestClient) -> None:
    scheme = _cut_document()
    choice = {"choice": "fixed", "material_id": PRESET}
    code, expected = _post(client, scheme, "z1", **choice, picked_entry=None)
    assert code == 200
    code, stale = _post(client, scheme, "z1", **choice, picked_entry="missing_sample")
    assert code == 200 and stale == {**expected, "note": f"{expected['note']}；設計設定記的那一筆「missing_sample」跟這一區現在的材料對不上",
                                     "picked_mismatch": True}


def test_a_record_that_no_longer_matches_is_flagged_in_the_reply_and_a_matching_one_is_not(client: TestClient) -> None:
    """#1468 分區 P3 L1：選料紀錄對不上這一區現在的材料時，回覆多一格 picked_mismatch（網頁看這一格講那一句，不靠字串推）；
    沒有紀錄、紀錄對得上（記的就是現在那一塊裸構造）都沒有這一格，回覆跟之前逐位相同。"""
    entry = construction("rigid", id="rigid_sample")
    assert client.put("/api/materials/rigid_sample", json=entry).status_code == 200
    scheme = _cut_document()
    choice = {"choice": "fixed", "material_id": PRESET}
    code, stale = _post(client, scheme, "z1", **choice, picked_entry="missing_sample")
    assert code == 200 and stale.get("picked_mismatch") is True, stale
    code, plain = _post(client, scheme, "z1", **choice, picked_entry=None)
    assert code == 200 and "picked_mismatch" not in plain, plain
    _put(scheme, "z1", {"kind": "assembly", "backing": "rigid", "layers": entry["layers"]})
    code, kept = _post(client, scheme, "z1", **choice, picked_entry="rigid_sample")
    assert code == 200 and "picked_mismatch" not in kept and "對不上" not in cast(str, kept["note"]), kept


@pytest.mark.parametrize("bare", [False, True])
@pytest.mark.parametrize("original", [None, "before"])
@pytest.mark.parametrize("choice", ["original", "rigid_sample", PRESET])
def test_recorded_id_preserves_the_four_material_reply_fields(client: TestClient, tmp_path: Path,
                                                             bare: bool, original: str | None, choice: str) -> None:
    entry = construction("rigid", id="rigid_sample")
    assert client.put("/api/materials/rigid_sample", json=entry).status_code == 200
    scheme = _cut_document()
    if bare:
        _put(scheme, "z1", {"kind": "assembly", "backing": "rigid", "layers": entry["layers"]})
    args = {"choice": "original"} if choice == "original" else {"choice": "fixed", "material_id": choice}
    if original is not None:
        (tmp_path / "schemes" / "before.json").write_text(json.dumps(room109_document(original)))
        args["original_scheme_id"] = original
    code, plain = _post(client, scheme, "z1", **args)
    assert code == 200, plain
    fields = ("material", "origin", "same_as_original", "picked_entry")
    for recorded in (None, entry["id"], "missing_sample"):
        status, data = _post(client, scheme, "z1", **args, picked_entry=recorded)
        assert status == code, recorded
        expected = [plain[key] for key in fields]
        if bare and original is None and recorded == entry["id"] and choice != entry["id"]:
            # 第 4 包複審 H1：看不出原牆、這一塊是記著選上去的那一筆：紀錄跟著回，下一次拆貼層或交給搜尋才認得出它不是原牆。
            expected[3] = recorded
        assert [data[key] for key in fields] == expected, recorded


def test_original_wall_resolution_reports_value_errors(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui import zone_modes

    def refuse(*args: object, **kwargs: object) -> None:
        raise ValueError("自編原牆換算失敗\n後續細節")

    (tmp_path / "schemes" / "before.json").write_text(json.dumps(room109_document("before")))
    monkeypatch.setattr(zone_modes, "original_walls", refuse)
    code, data = _post(client, _cut_document(), "z1", choice="original", original_scheme_id="before")
    assert (code, data["error"]) == (400, "自編原牆換算失敗")


def test_a_library_material_with_scattering_hands_it_to_the_zone_and_one_without_does_not(client: TestClient,
                                                                                         tmp_path: Path) -> None:
    """材料庫那一筆帶了散射係數（#1400），選它的回覆多一格 ``scattering`` 原樣給網頁寫進這一區；
    沒帶的（內建材料都沒帶）回覆不多這一格；放回原牆也不帶。"""
    scattering = {"bands": [{"frequency_hz": 500.0, "value": 0.2}, {"frequency_hz": 2000.0, "value": 0.6}],
                  "source": "考卷自填，不是真材料的數字"}
    library = deepcopy(USER_LIBRARY)
    cast(list[dict[str, object]], library["materials"])[0]["scattering"] = scattering
    (tmp_path / "materials.json").write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
    document = _cut_document()
    status, data = _post(client, document, "z1", choice="fixed", material_id="panel_measured")
    assert status == 200 and data["scattering"] == scattering, data
    status, data = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert status == 200 and "scattering" not in data, data
    status, data = _post(client, document, "z1", choice="original")
    assert status == 200 and "scattering" not in data, data


def test_putting_the_original_wall_back_brings_back_the_scattering_that_wall_carried(client: TestClient,
                                                                                    tmp_path: Path) -> None:
    """放回原牆時散射係數跟著原牆走（#1400）：指了原方案，取原方案那一區帶的；沒指、照現在的材料不動，留這一區自己帶的。"""
    scattering = {"value": 0.4, "source": "考卷自填，不是真材料的數字"}
    original = _cut_document()
    original["scheme_id"] = "before-scattering"
    next(item for item in _zones(original)["x0"] if item.get("id") == "z1")["scattering"] = scattering
    (tmp_path / "schemes").mkdir(exist_ok=True)
    (tmp_path / "schemes" / "before-scattering.json").write_text(Scheme.model_validate(original).model_dump_json())
    document = _cut_document()
    status, data = _post(client, document, "z1", choice="original", original_scheme_id="before-scattering")
    assert status == 200 and data["origin"] == "original_scheme" and data["scattering"] == scattering, data
    status, data = _post(client, original, "z1", choice="original")
    assert status == 200 and data["origin"] == "current" and data["scattering"] == scattering, data
    status, data = _post(client, document, "z1", choice="original")
    assert status == 200 and "scattering" not in data, data


def test_a_bare_construction_whose_pick_left_the_library_is_not_taken_for_the_wall(client: TestClient) -> None:
    """Astra 補審 #1285 第 1 條：這一區是選上去的裸構造（設計設定記著選了哪一筆），那一筆後來從材料庫刪了、也沒指原方案；
    再選一筆層序相同、貼在原牆上的構造，修前把現有裸構造當成原牆：回「跟原牆一模一樣」，網頁改成「沒圈，用初始材質」，
    超深的方案就過關。現在有選料紀錄、又還原不出原牆，就照「看不出原牆」講，不自動當成原牆。"""
    facing = construction("zone_wall")
    assert client.put(f"/api/materials/{facing['id']}", json=facing).status_code == 200
    scheme = _cut_document()
    bare = {"kind": "assembly", "backing": "air", "layers": facing["layers"]}
    _put(scheme, "z1", bare)
    code, data = _post(client, scheme, "z1", choice="fixed", material_id=facing["id"], picked_entry="gone_sample")
    assert code == 200, data
    assert data["same_as_original"] is False and data["origin"] == "unknown"
    assert data["material"] == {"kind": "mounted_on_wall", "layers": facing["layers"], "wall": bare}
    # 沒有選料紀錄（舊檔、剛切出來的區）照舊：現在的材料就是原牆。
    code, plain = _post(client, scheme, "z1", choice="fixed", material_id=facing["id"], picked_entry=None)
    assert code == 200 and plain["same_as_original"] is True and plain["origin"] == "current"


def _library_with(tmp_path: Path, *entries: dict[str, object]) -> None:
    library = {"schema_version": "aosr.material_library.v1", "materials": list(entries)}
    (tmp_path / "materials.json").write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")


def test_a_pick_that_differs_from_the_wall_only_in_scattering_keeps_its_scattering(client: TestClient,
                                                                                   tmp_path: Path) -> None:
    """Astra 往前補審 #1179 r2-N1、#1192 r2-N2、#1185 r2-N3（同一個洞）：這一區是一套多層構造、散射 0.15；選一筆層一模
    一樣、散射 0.8 的成品，修前判成「跟原牆一模一樣」、散射照原牆 0.15，計算拿不到使用者選的 0.8。層一樣就不再疊一層，
    但散射要換成選的那一筆，也不准當成「沒圈，用初始材質」。"""
    built = {"kind": "assembly", "layers": _preset_layers(PRESET), "backing": "rigid"}
    rough = {"value": 0.8, "source": "考卷自填，不是真材料的數字"}
    _library_with(tmp_path, {"kind": "fixed", "id": "rough_finish", "label": "粗面成品", "provenance": "measured",
                             "source": "考卷自填", "material": built, "scattering": rough})
    document = _cut_document()
    _put(document, "z1", built)
    next(item for item in _zones(document)["x0"] if item.get("id") == "z1")["scattering"] = {
        "value": 0.15, "source": "考卷自填，不是真材料的數字"}
    status, data = _post(client, document, "z1", choice="fixed", material_id="rough_finish")
    assert status == 200, data
    assert data["material"] == built and data["same_as_original"] is False
    assert data["scattering"] == rough


def test_a_pick_that_differs_from_the_wall_only_in_a_provenance_note_is_not_stacked(client: TestClient,
                                                                                    tmp_path: Path) -> None:
    """Astra 往前補審 #1179 r1-1：原牆的多孔層註明流阻是實測（measured），材料庫裡同一套構造沒註明；出處只是記帳、不進
    計算，修前卻因此判成不一樣，把同一套構造再貼一層（50 mm 變 100 mm）。只差出處註記也算一模一樣。"""
    layers = _preset_layers(PRESET)
    noted = [dict(cast(dict[str, object], layer)) for layer in layers]
    porous = next(layer for layer in noted if layer.get("kind") == "porous")
    porous["flow_resistivity_source"] = "measured"
    built = {"kind": "assembly", "layers": noted, "backing": "rigid"}
    _library_with(tmp_path, {"kind": "fixed", "id": "plain_copy", "label": "同一套構造", "provenance": "measured",
                             "source": "考卷自填", "material": {"kind": "assembly", "layers": layers,
                                                               "backing": "rigid"}})
    document = _cut_document()
    _put(document, "z1", built)
    status, data = _post(client, document, "z1", choice="fixed", material_id="plain_copy")
    assert status == 200, data
    assert data["same_as_original"] is True and data["material"] == built



def test_swapping_the_backing_and_back_keeps_the_zone_scattering(client: TestClient, tmp_path: Path) -> None:
    """Astra 往前補審 #1185 r2-N2：這一區使用者填了散射 0.27（整面預設 0.42）；背後換成材料庫一筆（散射 0.83）再換回原牆。
    修前第一次回覆沒帶新那一筆的散射、網頁把 0.27 清掉，設計設定只記得換之前的材料，換回來只剩整面預設 0.42。
    現在換上時帶那一筆的散射、另回換之前的那一份給設計設定記著，換回原牆時連散射一起放回。"""
    from aosr.gui.zone_design import DesignSettings

    built = {"kind": "assembly", "layers": _preset_layers(PRESET), "backing": "rigid"}
    _library_with(tmp_path, {"kind": "fixed", "id": "rough_board", "label": "粗面背板", "provenance": "measured",
                             "source": "考卷自填", "material": built,
                             "scattering": {"value": 0.83, "source": "考卷自填，不是真材料的數字"}})
    document = _cut_document()
    cast(dict[str, object], document["scene"])["scattering_by_wall"] = {"x0": 0.42}
    z1 = next(item for item in _zones(document)["x0"] if item.get("id") == "z1")
    wall, own = deepcopy(z1["material"]), {"value": 0.27, "source": "使用者自填"}
    z1["scattering"] = own
    code, body = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "backing", "material_id": "rough_board"})
    assert code == 200, body
    swapped = cast(list[dict[str, object]], body["changes"])[0]
    assert cast(dict[str, object], swapped["scattering"])["value"] == 0.83
    assert swapped["backing_scattering"] == own
    z1["material"], z1["scattering"] = swapped["material"], swapped["scattering"]
    design = DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"z1": {
        "mode": "search", "backing_entry": swapped["backing_entry"], "backing_wall": swapped["backing_wall"],
        "backing_scattering": swapped["backing_scattering"]}}}})
    saved = DesignSettings.model_validate_json(design.model_dump_json()).zones["x0"]["z1"]
    assert saved.backing_scattering is not None
    code, body = _batch(client, document, {"wall": "x0", "zone": "z1", "choice": "original",
                                           "backing_wall": saved.backing_wall.model_dump(mode="json") if saved.backing_wall else None,
                                           "backing_scattering": saved.backing_scattering.model_dump(mode="json")})
    assert code == 200, body
    restored = cast(list[dict[str, object]], body["changes"])[0]
    assert restored["material"] == wall
    assert restored["scattering"] == own


def test_a_batch_that_would_leave_the_scheme_invalid_is_refused_and_names_the_zone(
        client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 往前補審 #1185 r2-N5：一批換完整份方案過不了檢查，修前批次照回成功，網頁套上去整份方案卡住，連換回原牆也被拒。
    現在換完先驗一次，不過就整批不成，指出是哪一區、為什麼。當初的無效例子（非長方形房間的分區放實測表）H1 起收了，
    批次換材料一時造不出真的無效方案，所以改由考卷把驗方案那一關換成「這一區換上實測板就不過」，守的仍是先驗整份那一步。
    F-M 之後原樣本材料不能貼地板，改用能貼地板的內建 concrete_floor（混凝土地板），守的仍是先驗整份那一步。"""
    from aosr.gui import zone_modes
    from tests.engine._surface_zone_cases import room109_quarters

    from aosr.gui.problem_text import SchemeProblemsError
    from aosr.gui.problem_text import checked_scheme as real
    from aosr.reporting.validation import SchemeProblem
    (tmp_path / "materials.json").write_text(json.dumps(USER_LIBRARY, ensure_ascii=False), encoding="utf-8")
    document = room109_document("review")
    room109_quarters(document, "floor", (2400.0, 2700.0, 3100.0, 3400.0))
    Scheme.model_validate(document)

    def floor_cell(doc: object, zone: str) -> dict[str, object]:
        cells = cast(dict[str, dict[str, dict[str, list[dict[str, object]]]]], doc)["scene"][NEW]["floor"]
        return next(cell for cell in cells if cell["id"] == zone)

    original = deepcopy(floor_cell(document, "u0v0")["material"])

    def refuse_changed_u0v0(doc: object) -> Scheme:
        if isinstance(doc, dict) and floor_cell(doc, "u0v0")["material"] != original:
            # 丟跟真的驗方案一樣的錯型別：回應要從 problems 取第一條的白話，不帶欄位路徑。
            raise SchemeProblemsError((SchemeProblem("scene.surface_zones_by_wall", "考卷造的：這一區換掉就不合法"),), doc)
        return real(doc)

    monkeypatch.setattr(zone_modes, "checked_scheme", refuse_changed_u0v0)
    code, body = _batch(client, document, {"wall": "floor", "zone": "u1v1", "choice": "original"},
                        {"wall": "floor", "zone": "u0v0", "choice": "fixed", "material_id": "concrete_floor"})
    assert code == 400, body
    assert (body["index"], body["wall"], body["zone"]) == (1, "floor", "u0v0")
    assert body["reason"] == "換上去之後方案過不了檢查：考卷造的：這一區換掉就不合法", body
    assert "一區都沒改" in str(body["error"])
