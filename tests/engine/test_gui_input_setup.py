"""伺服器填值與保留考卷；逐欄答案手寫，存檔走正式端點。"""
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import httpx
import pytest
from starlette.testclient import TestClient

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gui.app import STATIC, GuiSettings, create_app
from aosr.gui.input_setup import InputEdit, InputShapeError, edit_input, mode_ranges
from aosr.gui.room_search_spans import search_spans
from aosr.reporting.scheme import Scheme
from tests.engine import _furniture_cases as cases
from tests.engine._gui_input_answers import CABINETS, FURNITURE
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_app import _app


def edit(client: TestClient, document: dict[str, object], action: str, value: object) -> dict[str, object]:
    response = client.post("/api/input-edit", json={"scheme": document, "action": action, "value": value})
    assert response.status_code == 200, response.text
    return cast(dict[str, object], response.json()["scheme"])


@pytest.mark.parametrize("kind", FURNITURE)
def test_each_furniture_default_every_field(tmp_path: Path, kind: str) -> None:
    with _app(tmp_path) as client:
        document = edit(client, cases.document(), "furniture", kind)
        assert document["furniture"] == [FURNITURE[kind]]
        defaults = client.get("/api/input-defaults").json()
        note = defaults["furniture"][kind]["description"]
        assert "老闆 2026-10-10" in note and "主對話估" in note
        example = client.get("/api/example").json()["scheme"]
        assert {key: point["z"] for key, point in example["speakers"].items()} == {"left": 1.2, "right": 1.2}


@pytest.mark.parametrize("facing,center,yaw", [
    ("north", [3.0, 4.0, 3.85], 0), ("west", [2.0, 3.0, 3.85], 90),
    ("south", [3.0, 2.0, 3.85], 0), ("east", [4.0, 3.0, 3.85], 90),
])
def test_cloud_center_and_depth_axis_then_stays_fixed(tmp_path: Path, facing: str,
                                                     center: list[float], yaw: int) -> None:
    with _app(tmp_path) as client:
        document = edit(client, cases.document(facing=facing), "furniture", "ceiling_cloud")
        items = cast(list[dict[str, object]], document["furniture"])
        assert items[0]["placement"] == {"bottom_center_m": center, "yaw_deg": yaw}
        before = deepcopy(items)
        document = edit(client, document, "shortcut", "listening")
        assert next(item for item in cast(list[dict[str, object]], document["furniture"])
                    if item["furniture_id"] == "cloud") == before[0]


def test_cloud_centers_api_returns_both_layout_centers(tmp_path: Path) -> None:
    before = cases.document(cases.cloud_item())
    after = cases.document(cases.cloud_item(), facing="east", primary=(2.0, 4.0, 1.3))
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path,
        startup_fingerprint="calc-v1:" + "0" * 64, startup_physics_identity="phys-v1:" + "0" * 64))
    async def request() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost") as client:
            return await client.post("/api/cloud-centers", json={"before": before, "after": after})

    response = asyncio.run(request())
    assert response.status_code == 200, response.text
    assert response.json() == {"before": [3.0, 4.0], "after": [3.5, 3.5]}


@pytest.mark.parametrize("kind", CABINETS)
def test_representative_two_types_every_cabinet_field(tmp_path: Path, kind: str) -> None:
    with _app(tmp_path) as client:
        document = edit(client, cases.document(), "setup", True)
        document = edit(client, document, "speaker_kind", kind)
        setup = cast(dict[str, object], document["speaker_setup"])
        assert setup == {"kind": kind, "mount": "stand" if kind == "bookshelf" else "floor",
                         "representative": True, "cabinet": CABINETS[kind]}
        document = edit(client, document, "representative", False)
        assert cast(dict[str, object], document["speaker_setup"])["representative"] is False


def test_readonly_items_survive_edit_and_save(tmp_path: Path) -> None:
    extras = [cases.relative_item(furniture_id="chair-one", kind="chair"),
              cases.cloud_item(furniture_id="second-cloud"),
              cases.relative_item(furniture_id="other-sofa", placement={
                  "forward_m": -1, "left_m": 1, "bottom_height_m": 0, "yaw_deg": 90})]
    # 三件原樣保留：位置彼此分開，存檔不依靠假驗證。
    cast(dict[str, object], extras[0]["placement"])["forward_m"] = -1
    cast(dict[str, object], extras[0]["placement"])["left_m"] = -1
    with _app(tmp_path) as client:
        document = edit(client, cases.document(*extras), "furniture", "desk")
        assert cast(list[dict[str, object]], document["furniture"])[:3] == extras
        preview = client.post("/api/input-preview", json=document).json()
        assert [item["item"] for item in preview["readonly"]] == extras
        assert all("這一頁不能改" in item["text"] for item in preview["readonly"])
        document["scheme_id"] = "preserved"
        response = client.put("/api/schemes/preserved", json=document)
        assert response.status_code == 200, response.text
        saved = client.get("/api/schemes/preserved").json()["scheme"]
        # 方案模型本來按代號排序；以代號配對，逐欄核原件，不把清單順序當物理欄位。
        saved_items = {item["furniture_id"]: item for item in saved["furniture"]}
        assert {item["furniture_id"]: saved_items[item["furniture_id"]] for item in extras} == {
            item["furniture_id"]: item for item in extras}


def test_mount_options_and_switch_preserve_height(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        document = edit(client, cases.document(), "setup", True)
        assert client.post("/api/input-preview", json=document).json()["mounts"] == ["stand"]
        refused = client.post("/api/input-edit", json={"scheme": document, "action": "mount", "value": "desk"})
        assert refused.status_code == 400 and "前方桌面" in refused.json()["error"]
        document = edit(client, document, "furniture", "desk")
        assert client.post("/api/input-preview", json=document).json()["mounts"] == ["stand", "desk"]
        document = edit(client, document, "mount", "desk")
        assert document["speakers"] == cases.document()["speakers"]
        document = edit(client, document, "speaker_kind", "floorstanding")
        assert client.post("/api/input-preview", json=document).json()["mounts"] == ["floor"]
        assert document["speakers"] == cases.document()["speakers"]


def test_fixed_role_collision_and_nonzero_relative_angle_remain_readonly(tmp_path: Path) -> None:
    item = cases.relative_item(furniture_id="sofa", placement={
        "forward_m": 1, "left_m": 0.5, "bottom_height_m": 0, "yaw_deg": 90})
    with _app(tmp_path) as client:
        document = cases.document(item)
        readonly = client.post("/api/input-preview", json=document).json()["readonly"]
        assert [record["item"] for record in readonly] == [item]
        response = client.post("/api/input-edit", json={"scheme": document, "action": "furniture", "value": "sofa"})
        assert response.status_code == 400 and "這一頁不能改" in response.json()["error"]
        changed = edit(client, document, "furniture", "desk")
        assert cast(list[dict[str, object]], changed["furniture"])[0] == item


def test_coordinates_height_sentence_and_stand_hint(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        document = edit(client, cases.document(), "furniture", "desk")
        document = edit(client, document, "setup", True)
        preview = client.post("/api/input-preview", json=document).json()
        assert preview["coordinates"]["table"] == [3, 3.825, 0.72]
        document = edit(client, document, "mount", "desk")
        preview = client.post("/api/input-preview", json=document).json()
        assert preview["height_problems"] == {
            "left": "左聲道喇叭 z 座標：高度 1.2 m 跟擺法推出值不同：桌面頂 0.75 m＋聲學中心離箱底 0.205 m＝0.955 m",
            "right": "右聲道喇叭 z 座標：高度 1.2 m 跟擺法推出值不同：桌面頂 0.75 m＋聲學中心離箱底 0.205 m＝0.955 m"}
        document = edit(client, document, "mount", "stand")
        cast(dict[str, dict[str, object]], document["speakers"])["left"]["z"] = 1.21
        assert client.post("/api/input-preview", json=document).json()["stand_hint"] == "搜尋只用一個高度，兩支要一樣"


@pytest.mark.parametrize("shortcut,kinds,heights", [
    ("working", ["desk"], {"main": 1.2, "front": 1.2, "back": 1.2, "left": 1.2,
                           "right": 1.2, "up": 1.3, "down": 1.1}),
    ("listening", ["sofa", "coffee_table"], {"main": 1.05, "front": 1.05, "back": 1.05,
                                           "left": 1.05, "right": 1.05, "up": 1.15, "down": 0.95}),
])
def test_shortcut_handwritten_heights_roundtrip_without_new_fields(tmp_path: Path, shortcut: str,
                                                                kinds: list[str], heights: dict[str, float]) -> None:
    with _app(tmp_path) as client:
        original = client.get("/api/example").json()["scheme"]
        original = edit(client, original, "setup", True)
        original = edit(client, original, "furniture", "ceiling_cloud")
        original_cloud = deepcopy(original["furniture"])
        document = edit(client, original, "shortcut", shortcut)
        items = cast(list[dict[str, object]], document["furniture"])
        assert [item for item in items if item["kind"] != "ceiling_cloud"] == [FURNITURE[kind] for kind in kinds]
        assert [item for item in items if item["kind"] == "ceiling_cloud"] == original_cloud
        points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
        assert {point["receiver_id"]: cast(list[float], point["position_m"])[2]
                for point in points} == pytest.approx(heights)
        assert document["speakers"] == original["speakers"] and document["speaker_setup"] == original["speaker_setup"]
        assert document.keys() == original.keys()
        document["scheme_id"] = shortcut
        response = client.put(f"/api/schemes/{shortcut}", json=document)
        assert response.status_code == 200, response.text
        assert client.get(f"/api/schemes/{shortcut}").json()["scheme"] == document


@pytest.mark.parametrize("identifier,yaw", [("table", 90), ("old-table", 0)])
@pytest.mark.parametrize("action,value", [
    ("furniture", "sofa"), ("furniture", "ceiling_cloud"),
    ("shortcut", "working"), ("shortcut", "listening"),
])
def test_readonly_table_mount_survives_unrelated_edits(tmp_path: Path, identifier: str,
                                                     yaw: int, action: str, value: str) -> None:
    table = deepcopy(FURNITURE["desk"])
    table["furniture_id"] = identifier
    cast(dict[str, object], table["placement"])["yaw_deg"] = yaw
    with _app(tmp_path) as client:
        original = cases.document(table)
        original["speaker_setup"] = {"kind": "bookshelf", "mount": "desk", "representative": True,
                                     "cabinet": CABINETS["bookshelf"]}
        document = edit(client, original, action, value)
        assert document["speaker_setup"] == original["speaker_setup"]
        assert next(item for item in cast(list[dict[str, object]], document["furniture"])
                    if item["furniture_id"] == identifier) == table
        assert client.post("/api/input-preview", json=document).json()["mounts"] == ["stand", "desk"]


def test_mount_changes_only_when_this_action_removes_last_table(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        original = edit(client, cases.document(), "setup", True)
        # 即使原方案沒有桌子而擺法不合法，勾沙發也不得偷偷修原設定。
        cast(dict[str, object], original["speaker_setup"])["mount"] = "desk"
        assert edit(client, original, "furniture", "sofa")["speaker_setup"] == original["speaker_setup"]
        document = edit(client, original, "furniture", "desk")
        removed = edit(client, document, "remove_furniture", "table")
        assert cast(dict[str, object], removed["speaker_setup"])["mount"] == "stand"
        readonly = deepcopy(FURNITURE["desk"]) | {"furniture_id": "old-table"}
        cast(list[dict[str, object]], document["furniture"]).append(readonly)
        retained = edit(client, document, "remove_furniture", "table")
        assert retained["speaker_setup"] == original["speaker_setup"]


@pytest.mark.parametrize("point_index", [0, 1], ids=["primary", "surrounding"])
@pytest.mark.parametrize("shortcut", ["working", "listening"])
def test_shortcut_empty_height_is_chinese_400_and_preserves_scheme(tmp_path: Path, point_index: int,
                                                                 shortcut: str) -> None:
    document = cases.document()
    points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
    points[point_index]["position_m"] = [3.0, 3.0, None]
    original = deepcopy(document)
    with _app(tmp_path) as client:
        response = client.post("/api/input-edit", json={"scheme": document, "action": "shortcut", "value": shortcut})
    assert response.status_code == 400
    assert response.json() == {"error": "請先填好主位與周圍點的高度，再按快捷"}
    assert document == original


@pytest.mark.parametrize("endpoint", ["input-preview", "input-edit"])
@pytest.mark.parametrize("malformed", ["scene", "mount", "speakers", "points", "primary"])
def test_malformed_input_scheme_is_chinese_400(tmp_path: Path, endpoint: str, malformed: str) -> None:
    document = cases.document()
    if malformed == "scene":
        document = {"scene": None}
    elif malformed == "mount":
        document["speaker_setup"] = {"kind": "bookshelf", "representative": True, "cabinet": CABINETS["bookshelf"]}
    elif malformed == "speakers":
        document["speakers"] = []
    elif malformed == "points":
        cast(dict[str, object], document["receiver_set"])["points"] = {}
    else:
        points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
        points[0]["role"] = "surrounding"
    body = document if endpoint == "input-preview" else {"scheme": document, "action": "furniture", "value": "sofa"}
    with _app(tmp_path) as client:
        response = client.post(f"/api/{endpoint}", json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "方案格式不完整，請先填好房間、喇叭與座位"}


@pytest.mark.parametrize("endpoint", ["input-preview", "input-edit"])
def test_input_endpoints_bad_json_is_chinese_400(tmp_path: Path, endpoint: str) -> None:
    with _app(tmp_path) as client:
        response = client.post(f"/api/{endpoint}", content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "內文不是有效 JSON"}


@pytest.mark.parametrize("endpoint,function", [("input-edit", "edit_input"), ("input-preview", "input_preview")])
def test_input_endpoints_product_type_error_is_500(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 endpoint: str, function: str) -> None:
    def broken(*args: object, **kwargs: object) -> dict[str, object]:
        raise TypeError("產品函式的型別錯誤")

    monkeypatch.setattr(f"aosr.gui.app.{function}", broken)
    document = cases.document()
    body = document if endpoint == "input-preview" else {"scheme": document, "action": "furniture", "value": "sofa"}
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as client:
        response = client.post(f"/api/{endpoint}", json=body)
    assert response.status_code == 500
    assert response.json() == {"error": "TypeError: 產品函式的型別錯誤"}
    assert "方案格式不完整" not in response.text


def test_preview_owns_furniture_editability_and_mount_choices(tmp_path: Path) -> None:
    table = deepcopy(FURNITURE["desk"])
    cast(dict[str, object], table["placement"])["yaw_deg"] = 90
    with _app(tmp_path) as client:
        document = cases.document(FURNITURE["sofa"], table)
        document["speaker_setup"] = {"kind": "bookshelf", "mount": "desk", "representative": True,
                                     "cabinet": CABINETS["bookshelf"]}
        preview = client.post("/api/input-preview", json=document).json()
        source = (STATIC / "app.js").read_text(encoding="utf-8")
    assert preview["furniture_items"] == [
        {"furniture_id": "sofa", "role": "sofa", "editable": True},
        {"furniture_id": "table", "role": None, "editable": False}]
    assert preview["furniture_controls"] == {"sofa": True, "table": False, "cloud": True}
    assert preview["mounts"] == ["stand", "desk"]
    assert "editableRole" not in source
    assert "relative_yaw" not in source
    assert "inputDefaults.mounts" not in source


@pytest.mark.parametrize("endpoint", ["preview", "edit"])
def test_non_finite_numbers_are_chinese_400(tmp_path: Path, endpoint: str) -> None:
    # 複查二：Lx 送無限大，正式驗證會列原因，但預覽把原值帶回時 JSON 寫不出來，變成英文 500。
    document = cases.document()
    cast(dict[str, dict[str, object]], document["scene"])["room_m"]["Lx"] = float("inf")
    body: object = document if endpoint == "preview" else {"scheme": document, "action": "furniture", "value": "sofa"}
    with _app(tmp_path) as client:
        # 測試客戶端的 json= 不肯送無限大；自己寫成 JSON 的 Infinity（Python json 預設會寫、也會讀）。
        response = client.post(f"/api/input-{endpoint}", content=json.dumps(body),
                               headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "方案裡有不是有限的數字（無限大或非數），請改成一般數字"}


@pytest.mark.parametrize("mount,forward,center,line", [
    ("desk", 0.7, 0.2, "箱體超出桌面（書桌，table），差 0.16 公尺"),
    ("floor", 0.7, 0.9, "箱體穿入家具（書桌，table），差 0.16 公尺"),
    ("stand", 0.6, 0.2, "腳架下方有家具（書桌，table），差 0.06 公尺"),
])
def test_placement_warnings_name_each_speaker_and_do_not_block_save(
        tmp_path: Path, mount: str, forward: float, center: float, line: str) -> None:
    # #753：建搜尋才查的三條擺放問題，輸入頁先提醒、不擋存檔。量照搜尋考卷手算：
    # 桌緣 0.9−0.74、落地箱頂 1.06−0.9、腳架柱頂 1.06−(2.0−0.6−0.4)，兩支對稱各一條。
    from tests.engine._search_speaker_setup_cases import geometric

    project, _ = geometric(mount, forward=forward, center=center)
    document = project.model_dump(mode="json")
    tail = "。存檔與計算照常；建搜尋時這個擺法會被拒收。"
    with _app(tmp_path) as client:
        preview = client.post("/api/input-preview", json=document).json()
        assert preview["placement_warnings"] == [f"提醒：左聲道喇叭的{line}{tail}", f"提醒：右聲道喇叭的{line}{tail}"]
        saved = client.put(f"/api/schemes/{document['scheme_id']}", json=document)
        assert saved.status_code == 200, saved.text


def test_placement_warnings_empty_when_cabinet_fits(tmp_path: Path) -> None:
    # 對照：腳架、桌子退到 0.3 m 前方，柱子底下沒有家具，箱體也沒碰到（搜尋考卷同一組）。
    from tests.engine._search_speaker_setup_cases import geometric

    project, _ = geometric("stand", forward=0.3)
    with _app(tmp_path) as client:
        preview = client.post("/api/input-preview", json=project.model_dump(mode="json")).json()
    assert preview["placement_warnings"] == []


def test_unfaceable_speaker_does_not_hide_the_other_speakers_warning(tmp_path: Path) -> None:
    # #753 審查：左喇叭搬到主位正上方（水平位置相同，定不出箱體朝向；正式檢查不擋這種），
    # 只左邊寫查不了，右邊腳架柱底下那張桌子照樣提醒（腳架柱頂 1.06−(2.0−0.6−0.4)＝0.06）。
    from tests.engine._search_speaker_setup_cases import geometric

    project, _ = geometric("stand", forward=0.6)
    document = project.model_dump(mode="json")
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    speakers["left"].update(x=2.0, y=2.0, z=1.5)
    speakers["right"]["z"] = 1.5
    with _app(tmp_path) as client:
        preview = client.post("/api/input-preview", json=document).json()
    assert preview["placement_warnings"] == [
        "提醒：左聲道喇叭跟主位在同一個水平位置，定不出箱體朝向，這一支的擺放這一頁先查不了。",
        "提醒：右聲道喇叭的腳架下方有家具（書桌，table），差 0.06 公尺。存檔與計算照常；建搜尋時這個擺法會被拒收。"]



def test_scheme_level_furniture_error_gives_no_placement_warning(tmp_path: Path) -> None:
    # #753 複查：左喇叭搬到 x=3.0，兩喇叭中點跟主位重合，定不出前牆；正式檢查會列原因，
    # 提醒不另寫一行（也不准說「建搜尋時才會查」，建搜尋會先被這個擋下）。
    from tests.engine._search_speaker_setup_cases import geometric

    project, _ = geometric("stand", forward=0.6)
    document = project.model_dump(mode="json")
    cast(dict[str, dict[str, float]], document["speakers"])["left"]["x"] = 3.0
    with _app(tmp_path) as client:
        preview = client.post("/api/input-preview", json=document).json()
        checked = client.post("/api/validate", json=document).json()
    assert preview["placement_warnings"] == []
    assert any("定不出前牆" in str(item["text"]) for item in checked["problems"])


@pytest.mark.parametrize(("turned", "coordinate", "shift"), [(False, "y", -0.2), (True, "x", 0.15)])
def test_centre_axis_moves_each_listening_point(tmp_path: Path, turned: bool, coordinate: str, shift: float) -> None:
    document = symmetry_document(across_shift_m=-shift, turned=turned)
    speakers = cast(dict[str, dict[str, object]], document["speakers"])
    speakers["left"][coordinate] = str(speakers["left"][coordinate])
    points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
    points.append({"receiver_id": "guest", "role": "other_seat", "importance": 0.1, "position_m": [1.0, 1.3, 1.2]})
    index = "xyz".index(coordinate)
    main = cast(list[object], points[0]["position_m"])
    main[index] = str(main[index])
    expected = symmetry_document(turned=turned)
    cast(dict[str, list[object]], expected["receiver_set"])["points"].append(points[-1])
    with _app(tmp_path) as client:
        centred = edit(client, document, "centre_axis", True)
    assert centred["scene"] == document["scene"]
    actual_speakers = cast(dict[str, dict[str, float]], centred["speakers"])
    expected_speakers = cast(dict[str, dict[str, float]], expected["speakers"])
    for name in ("left", "right"):
        assert actual_speakers[name] == pytest.approx(expected_speakers[name])
    actual_points = cast(dict[str, list[dict[str, object]]], centred["receiver_set"])["points"]
    for actual, target in zip(actual_points, cast(dict[str, list[dict[str, object]]], expected["receiver_set"])["points"], strict=True):
        assert actual == {**target, "position_m": pytest.approx(cast(list[float], target["position_m"]))}
    assert actual_points[-1] == points[-1]


def test_centre_axis_rejects_entire_edit_if_a_surrounding_point_crosses_the_wall(tmp_path: Path) -> None:
    document = symmetry_document(across_shift_m=-0.18)
    points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
    right = next(point for point in points if point["receiver_id"] == "right")
    cast(list[float], right["position_m"])[1] = 3.91
    request = InputEdit(scheme=document, action="centre_axis", value=True)
    original = deepcopy(request.scheme)
    with pytest.raises(InputShapeError, match="無法一起置中.*主位右方"):
        edit_input(request, load_capabilities(config_path("capabilities.toml")),
                   load_directivity_defaults(config_path("directivity_defaults.toml")))
    assert request.scheme == original
    with _app(tmp_path) as client:
        rejected = client.post("/api/input-edit", json=request.model_dump())
    assert rejected.status_code == 400
    assert set(rejected.json()) == {"error"} and "主位右方" in rejected.json()["error"]


def test_a_mode_moves_the_listening_points_but_not_a_seat_of_its_own(tmp_path: Path) -> None:
    """Astra 審 #1557 第 5 條：工作／聆聽模式只動主位與周圍點的耳高（02 搬座位同一條），另外加的獨立座位高度是人定的。"""
    with _app(tmp_path) as client:
        document = client.get("/api/example").json()["scheme"]
        points = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
        primary = next(point for point in points if point["role"] == "primary")
        x, y, _ = cast(list[float], primary["position_m"])
        points.append({"receiver_id": "guest", "role": "other_seat", "position_m": [x + 1.0, y, 0.85]})
        moved = edit(client, document, "shortcut", "listening")
        heights = {point["receiver_id"]: cast(list[float], point["position_m"])[2]
                   for point in cast(dict[str, list[dict[str, object]]], moved["receiver_set"])["points"]}
        assert heights["guest"] == 0.85
        assert heights[str(primary["receiver_id"])] == pytest.approx(1.05)


def test_a_mode_carries_desk_speakers_to_the_new_table_top(tmp_path: Path) -> None:
    """Astra 審 #1557 第 6 條：喇叭放桌面時換模式，喇叭高度跟著換成的桌子走（書桌換茶几就降下來），整份存得進去；
    01、02 同一條（伺服器的快捷自己跟，不靠頁面另外再叫一次）。"""
    with _app(tmp_path) as client:
        document = client.get("/api/example").json()["scheme"]
        document = edit(client, document, "shortcut", "working")
        document = edit(client, document, "setup", True)
        document = edit(client, document, "mount", "desk")
        document = edit(client, document, "follow_mount_height", True)
        desk_z = {point["z"] for point in cast(dict[str, dict[str, float]], document["speakers"]).values()}
        moved = edit(client, document, "shortcut", "listening")
        table = next(item for item in cast(list[dict[str, object]], moved["furniture"]) if item["kind"] == "coffee_table")
        centre = cast(dict[str, dict[str, float]], moved["speaker_setup"])["cabinet"]["acoustic_center_above_bottom_m"]
        top = cast(dict[str, float], table["placement"])["bottom_height_m"] + cast(float, table["height_m"])
        wanted = top + centre
        assert [point["z"] for point in cast(dict[str, dict[str, float]], moved["speakers"]).values()] == pytest.approx([wanted] * 2)
        assert all(abs(z - wanted) > 0.01 for z in desk_z)
        moved["scheme_id"] = "desk-speakers"
        assert client.put("/api/schemes/desk-speakers", json=moved).status_code == 200


def _desk(document: dict[str, object]) -> dict[str, object]:
    return next(item for item in cast(list[dict[str, object]], document["furniture"]) if item["kind"] == "desk")


def test_pressing_the_mode_the_scheme_already_is_keeps_the_desk_another_tab_saved(tmp_path: Path) -> None:
    """Astra 審第二步第 3 組 2-09：A 分頁停在聆聽，B 分頁換成工作、把桌寬改成 1.93 公尺存好；A 按「工作」先取回 B 存的
    那一份，修前照樣把桌子重建成預設的 1.4 公尺。已經是這個模式要的那一種桌子就不重建。"""
    with _app(tmp_path) as client:
        document = edit(client, cases.reference_document(), "shortcut", "working")
        _desk(document)["width_m"] = 1.93
        again = edit(client, document, "shortcut", "working")
    assert _desk(again)["width_m"] == 1.93


def test_a_turned_desk_still_counts_as_the_working_mode(tmp_path: Path) -> None:
    """2-10：轉 90° 的工作桌這一頁改不了（唯讀），但它還是工作桌；修前認姿勢時把它排除，「工作」看起來按下了，
    搜房型卻一直照沒選模式的整間房範圍找。"""
    with _app(tmp_path) as client:
        document = edit(client, cases.reference_document(), "shortcut", "working")
        cast(dict[str, object], _desk(document)["placement"])["yaw_deg"] = 90
        document = edit(client, document, "shortcut", "working")
        facts = client.post("/api/input-preview", json=document).json()["room_facts"]
    assert facts["posture"] == "working"
    working = cast(dict[str, object], mode_ranges("working"))
    assert search_spans(Scheme.model_validate(document), 6.0, 4.0)["spacing_m"] == working["spacing_m"]


def test_a_mode_does_not_add_a_second_table_beside_the_desk_holding_the_speakers(tmp_path: Path) -> None:
    """2-11：只有一張自訂代號的書桌 my_desk、喇叭放在它上面（存得進去）；按「聆聽」修前照代號 table 找不到它，
    又加一張茶几，喇叭底下變兩張桌子，整份存不進去。承托的桌子不是這一頁建的就照唯讀原件留著。"""
    with _app(tmp_path) as client:
        document = edit(client, cases.reference_document(), "shortcut", "working")
        for action, value in (("setup", True), ("mount", "desk"), ("follow_mount_height", True)):
            document = edit(client, document, action, value)
        _desk(document)["furniture_id"] = "my_desk"
        moved = edit(client, document, "shortcut", "listening")
        assert [item["furniture_id"] for item in cast(list[dict[str, object]], moved["furniture"])] == ["my_desk", "sofa"]
        moved["scheme_id"] = "my-desk"
        saved = client.put("/api/schemes/my-desk", json=moved)
    assert saved.status_code == 200, saved.text


@pytest.mark.parametrize("blank", ["centre", "top", "bottom"])
def test_a_blank_cabinet_or_table_height_is_a_chinese_400_not_a_500(tmp_path: Path, blank: str) -> None:
    """agy 第二輪 N-02（未驗）：箱體「聲學中心離底高」或桌子板厚／底面高清空（null），按模式或跟著擺法改高度時
    修前 float(None) 丟型別錯誤，網頁回 500「伺服器的回覆讀不懂」。缺值要回 400 與中文原因。"""
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as client:
        document = edit(client, cases.reference_document(), "shortcut", "working")
        for action, value in (("setup", True), ("mount", "desk")):
            document = edit(client, document, action, value)
        if blank == "centre":
            cast(dict[str, dict[str, object]], document["speaker_setup"])["cabinet"]["acoustic_center_above_bottom_m"] = None
        elif blank == "top":
            _desk(document)["height_m"] = None
        else:
            cast(dict[str, object], _desk(document)["placement"])["bottom_height_m"] = None
        response = client.post("/api/input-edit", json={"scheme": document, "action": "follow_mount_height", "value": True})
    assert response.status_code == 400, response.text
    assert set(response.json()) == {"error"} and "還沒填" in response.json()["error"]
