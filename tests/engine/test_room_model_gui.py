"""網頁「自訂房間」那一頁（票 #1315）：上傳、檢查、選吸音、起背景計算、讀結果。

背景計算那支子行程在這裡換成一支假的（只把收到的快照抄進結果），真的計算另一題在行程內
用小網格跑：喇叭數、頻率軸、模態與網格圖都要接得上網頁要讀的欄位。
"""
from __future__ import annotations

import base64
import contextlib
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.gui.app import GuiSettings, create_app
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.room_shell import LayerTriangle, RoomShell, Solid
from aosr.gui.material_editor import user_library_path
from aosr.gui.material_surfaces import GROUP_SHORT_WORDS, placement
from aosr.gui import room_model
from aosr.gui.room_model import HARD_KEY, RoomModels, _layer_areas, _layer_faces, room_model_routes
from aosr.materials.library import builtin_entries, dump_user_library
from aosr.config.product_air import product_air_environment
from aosr.reporting.room_shell_run import run
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_room_shell import box, good_room

TEST_ROOM = Path(__file__).parent / "data" / "room_shell_test_room.3dm"
FAKE_RUNNER = """
import json, sys
snapshot, out = sys.argv[1], sys.argv[sys.argv.index("--out") + 1]
data = json.loads(open(snapshot, encoding="utf-8").read())
open(out, "w", encoding="utf-8").write(json.dumps({"snapshot": data}))
"""


def _client(tmp_path: Path) -> TestClient:
    script = tmp_path / "fake-runner.py"
    script.write_text(FAKE_RUNNER, encoding="utf-8")
    data = tmp_path / "data"
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data,
                                             room_model_runner=(sys.executable, str(script)))),
                      base_url="http://localhost")


def _upload(client: TestClient) -> dict[str, object]:
    response = client.post("/api/room-models",
                           json={"file_name": "room.3dm", "data_base64": base64.b64encode(TEST_ROOM.read_bytes()).decode()})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def _layer_names(model: dict[str, object]) -> list[str]:
    layers = model["layers"]
    assert isinstance(layers, list)
    return [str(layer["name"]) for layer in layers]


def test_upload_lists_checks_layers_and_a_picture(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        page = client.get("/room-model")
        assert page.status_code == 200
        # 頁面自己引用的每一支腳本與樣式表都要拿得到（白名單漏登記就 404）。
        assets = re.findall(r'(?:src|href)="([^"]+\.(?:js|css))"', page.text)
        assert any(asset.endswith("room_model.js") for asset in assets)
        assert all(client.get(asset).status_code == 200 for asset in assets)
        first = _upload(client)
        assert first["ok"] is True
        layers = first["layers"]
        assert isinstance(layers, list)
        names = [layer["name"] for layer in layers]
        assert names == sorted(names) and len(names) == 10 and "Cloud_木板" in names
        assert all(layer["area_m2"] > 0 for layer in layers)
        assert str(first["preview_svg"]).count("<polygon") > 50
        # 01「自訂」的平面、側面（老闆 12-05）：牆在平面、地板天花在側面都是邊對著看，不畫，所以比剖視圖少；外框長寬高是測試房外殼的外框。
        assert 0 < str(first["plan_svg"]).count("<polygon") < str(first["preview_svg"]).count("<polygon")
        assert 0 < str(first["side_svg"]).count("<polygon") < str(first["preview_svg"]).count("<polygon")
        assert first["size_m"] == [5.0, 6.2, 2.8]
        choices = first["choices"]
        assert isinstance(choices, list)
        # 硬牆在最前，其餘是整個材料庫（內建，含門、窗、木地板），照「能用在哪」分組、組的順序同材料庫那一頁。
        assert choices[0] == {"key": HARD_KEY, "label": "硬牆", "group": "", "faces": ["floor", "ceiling", "wall"]}
        builtin = {entry.id: entry for entry in builtin_entries()}
        assert sorted(c["key"] for c in choices[1:]) == sorted(builtin)
        assert {"door_wood_solid", "glass_double_gap30", "wood_floor_on_joists", "glass_wool_48k_50mm"} <= set(builtin)
        order = list(GROUP_SHORT_WORDS.values())
        groups = [c["group"] for c in choices[1:]]
        assert groups == sorted(groups, key=order.index)
        assert all(c["label"] == builtin[c["key"]].label and c["group"] == GROUP_SHORT_WORDS[placement(builtin[c["key"]]).group]
                   for c in choices[1:])
        assert _upload(client)["id"] == first["id"]
        bad = client.post("/api/room-models", json={"data_base64": "不是base64"})
        assert bad.status_code == 400
        # 讀不了的檔回 400，而且不留在磁碟上
        junk = client.post("/api/room-models", json={"data_base64": base64.b64encode(b"not a rhino file").decode()})
        assert junk.status_code == 400
        assert sorted(p.name for p in (tmp_path / "data" / "room-models").iterdir()) == [str(first["id"])]


def test_an_upload_over_the_limit_is_refused_while_reading(tmp_path: Path) -> None:
    models = RoomModels(tmp_path, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    models.body_limit = 1000
    app = Starlette(routes=room_model_routes(models, tmp_path))
    with TestClient(app, base_url="http://localhost") as client:
        big = client.post("/api/room-models", content=b'{"data_base64": "' + b"A" * 2000 + b'"}',
                          headers={"Content-Type": "application/json"})
        assert big.status_code == 400 and "太大" in big.json()["error"]
        # 沒帶長度（分段送）也要在讀到超過上限時就停
        chunked = client.post("/api/room-models", content=iter([b'{"data_base64": "', b"A" * 2000, b'"}']),
                              headers={"Content-Type": "application/json"})
        assert chunked.status_code == 400 and "太大" in chunked.json()["error"]
        small = client.post("/api/room-models", content=b"[", headers={"Content-Type": "application/json"})
        assert small.status_code == 400 and "JSON" in small.json()["error"]


def test_run_freezes_each_layers_library_material_and_returns_the_result(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        model = _upload(client)
        names = _layer_names(model)
        url = f"/api/room-models/{model['id']}/runs"
        assert client.post(url, json={"materials": {names[0]: HARD_KEY}}).status_code == 400
        assert client.post(url, json={"materials": {name: "no_such_material" for name in names}}).status_code == 400
        assert client.post(url, json={"materials": {name: [HARD_KEY] for name in names}}).status_code == 400
        assert client.post("/api/room-models/" + "0" * 64 + "/runs", json={"materials": {}}).status_code == 404
        choice = {name: ("glass_wool_48k_50mm" if name.startswith("Panel") else
                         "door_wood_solid" if name.startswith("Door") else HARD_KEY) for name in names}
        job = client.post(url, json={"materials": choice}).json()
        assert client.post(url, json={"materials": choice}).json()["run_id"] == job["run_id"]  # 重按不重算
        for _ in range(100):
            state = client.get(f"/api/room-model-jobs/{job['run_id']}").json()
            if state["status"] != "running":
                break
            time.sleep(0.1)
        assert state["status"] == "done", state
        # 快照封的是那一筆材料的整份內容（之後材料庫改了，這一跑算的還是當時那一筆）。
        builtin = {entry.id: entry.model_dump(mode="json") for entry in builtin_entries()}
        frozen = state["result"]["snapshot"]["material_by_layer"]
        assert frozen == {name: None if choice[name] == HARD_KEY else builtin[choice[name]] for name in names}
        assert client.get("/api/room-model-jobs/" + "z" * 32).status_code == 404


def test_user_materials_join_the_dropdown_and_a_broken_user_file_leaves_the_builtins(tmp_path: Path) -> None:
    models = RoomModels(tmp_path, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    template = next(entry for entry in builtin_entries() if entry.id == "glass_wool_48k_50mm")
    mine = template.model_copy(update={"id": "my_panel", "label": "我的吸音板"})
    user_library_path(tmp_path).write_text(dump_user_library((mine,)), encoding="utf-8")
    shown = next(choice for choice in models.choices() if choice["key"] == "my_panel")
    assert isinstance(shown["version"], str) and shown["version"]  # 5c 5-05：選單每一筆材料帶版本（值從產品算版本的那一支來，不寫死）
    assert {key: shown[key] for key in ("key", "label", "group", "faces")} == {
        "key": "my_panel", "label": "我的吸音板", "group": GROUP_SHORT_WORDS["wall"], "faces": ["ceiling", "wall"]}
    user_library_path(tmp_path).write_text("{", encoding="utf-8")
    keys = [c["key"] for c in models.choices()]
    assert "my_panel" not in keys and len(keys) == len(builtin_entries()) + 1


def test_background_run_gives_one_curve_per_speaker_on_the_official_axis(tmp_path: Path) -> None:
    """真的子行程（冷開機、雙精度）：一層多孔構造（逐頻算複數阻抗）、一層文獻硬面（阻抗表），其餘硬牆；
    同一份模型全部硬牆的結果在這個行程裡算（硬牆不碰算數函式庫），兩份要差得出來。"""
    builtin = {entry.id: entry.model_dump(mode="json") for entry in builtin_entries()}
    snapshot: dict[str, object] = {"model_path": str(TEST_ROOM), "material_by_layer": {
        "Panel_吸音棉": builtin["glass_wool_48k_50mm"], "Cloud_木板": builtin["wood_floor_on_joists"]}}
    source, out = tmp_path / "snapshot.json", tmp_path / "result.json"
    source.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    child = subprocess.run([sys.executable, "-m", "aosr.reporting.room_shell_run", str(source), "--out", str(out),
                            "--engine-commit", "a" * 40, "--capabilities", str(config_path("capabilities.toml")),
                            "--max-frequency-hz", "60"],
                           env=forward_cpu_pins(child_process_env(threads=1)), capture_output=True, text=True, timeout=600)
    assert child.returncode == 0, child.stderr[-2000:]
    result = json.loads(out.read_text(encoding="utf-8"))
    axis = [round(f, 3) for f in FEM_LANE_FREQUENCIES_HZ if f <= 60.0]
    assert result["frequencies_hz"] == axis
    curves = result["curves"]
    shell_settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    speakers = read_rhino_room(TEST_ROOM, shell_settings.max_file_bytes, shell_settings.coplanar_angle_deg, shell_settings.weld_m).speakers
    assert isinstance(curves, list) and len(speakers) >= 1 and len(curves) == len(speakers)
    assert all(len(curve["spl_db"]) == len(axis) for curve in curves)
    modes = result["modes_hz"]
    assert isinstance(modes, list) and modes[0] > 20.0
    assert str(result["mesh_svg"]).count("<polygon") > 50
    hard = run({"model_path": str(TEST_ROOM), "material_by_layer": {}}, max_frequency_hz=60.0, engine_commit="a" * 40)
    assert hard["modes_hz"] == modes
    hard_curves = hard["curves"]
    assert isinstance(hard_curves, list)
    gaps = [abs(a - b) for curve, rigid in zip(curves, hard_curves, strict=True)
            for a, b in zip(curve["spl_db"], rigid["spl_db"], strict=True)]
    assert max(gaps) > 1.0  # 吸音棉那一層真的有吃到阻抗（全部硬牆時模態峰更尖）


def test_a_construction_that_needs_the_original_wall_is_not_offered_or_taken(tmp_path: Path) -> None:
    """逐塊審主線第二步「構造與實測輸入」高 2-06（Astra）：要貼在原牆上的構造（背後接那一區的原牆），自訂房間一個圖層只有
    一個材料欄、給不了原牆；修前選單列得出、快照收得進，實算默默照剛背算。修後選單不列，直接送也擋，講清楚為什麼。"""
    from aosr.materials.library import ConstructionEntry
    coat = ConstructionEntry.model_validate({
        "kind": "construction", "id": "lab_coat", "label": "自編牆貼", "provenance": "literature", "source": "考卷自編",
        "placement": "wall", "backing": "zone_wall", "product": False,
        "layers": [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}]})
    user_library_path(tmp_path / "data").parent.mkdir(parents=True, exist_ok=True)
    user_library_path(tmp_path / "data").write_text(dump_user_library((coat,)), encoding="utf-8")
    with _client(tmp_path) as client:
        model = _upload(client)
        choices = model["choices"]
        assert isinstance(choices, list) and "lab_coat" not in [c["key"] for c in choices]
        names = _layer_names(model)
        refused = client.post(f"/api/room-models/{model['id']}/runs", json={"materials": {name: "lab_coat" for name in names}})
        assert refused.status_code == 400 and "要貼在原牆上" in refused.text, refused.text


def test_a_floor_only_material_is_refused_on_a_ceiling_layer(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5-04：材料庫明寫只鋪在地板的那一筆，不准整層套到天花送去算。每一層照外殼裡有哪幾種面
    （地板、天花、牆面，佔那一層四分之一以上的）判，上傳回覆把它帶給選單（只列每一種面都用得上的）；伺服器同一把擋。
    造型（雲板那種）不限。"""
    floor_only = next(entry for entry in builtin_entries() if entry.id == "wood_floor_on_joists")
    assert placement(floor_only).surfaces == ("floor",)
    with _client(tmp_path) as client:
        model = _upload(client)
        faces = {str(layer["name"]): layer.get("faces") for layer in cast(list[dict[str, object]], model["layers"])}
        assert faces["Ceiling_石膏板"] == ["ceiling"] and faces["Floor_木地板"] == ["floor"] and faces["Wall_乳膠漆"] == ["wall"]
        assert faces["Cloud_木板"] is None
        choices = {str(choice["key"]): choice for choice in cast(list[dict[str, object]], model["choices"])}
        assert choices["wood_floor_on_joists"]["faces"] == ["floor"]
        names = _layer_names(model)
        url = f"/api/room-models/{model['id']}/runs"
        bad = {name: "wood_floor_on_joists" if name == "Ceiling_石膏板" else HARD_KEY for name in names}
        refused = client.post(url, json={"materials": bad})
        assert refused.status_code == 400 and "天花" in refused.json()["error"], refused.text
        good = {name: "wood_floor_on_joists" if name == "Floor_木地板" else HARD_KEY for name in names}
        assert client.post(url, json={"materials": good}).status_code == 200


def test_a_layer_holding_floor_and_ceiling_needs_a_material_for_both() -> None:
    """第五步複審 M5：地板與天花畫在同一層（面積差不多）兩種面都算，選單與伺服器都要那一筆兩種面都能用；修前只照面積最大的
    那一種，只鋪地板的那一筆照樣套到同一層的天花。牆上吸音板上下兩小條邊（不到四分之一）不算地板、天花。"""
    def triangle(layer: str, z: float, up: bool, size: float) -> SimpleNamespace:
        a, b, c = (0.0, 0.0, z), (size, 0.0, z), (0.0, size, z)
        return SimpleNamespace(a=a, b=b, c=c, layer=layer) if up else SimpleNamespace(a=a, b=c, c=b, layer=layer)

    def wall(layer: str, size: float) -> SimpleNamespace:
        return SimpleNamespace(a=(0.0, 0.0, 0.0), b=(size, 0.0, 0.0), c=(0.0, 0.0, size), layer=layer)

    shell = [triangle("Mixed", 0.0, True, 1.0), triangle("Mixed", 3.0, False, 0.95),
             wall("Panel", 1.0), triangle("Panel", 1.0, True, 0.3), triangle("Panel", 0.0, False, 0.3),
             # 整間房畫在一層：地板、天花各不到四分之一，但都是整面（大過一平方公尺）照樣算（複審第二輪 M1）。
             triangle("All", 0.0, True, 4.0), triangle("All", 2.7, False, 4.0), wall("All", 6.0), wall("All", 6.0)]
    faces = _layer_faces(cast(RoomShell, SimpleNamespace(shell=shell, solids=())))
    assert faces == {"Mixed": ["floor", "ceiling"], "Panel": ["wall"], "All": ["floor", "ceiling", "wall"]}, faces


def _panel_room() -> RoomShell:
    """5 × 4 × 3 的盒子裡放一塊板子：背面貼齊 x = 0 的外殼，厚 0.1、寬 2、高 1.5，圖層 Panel。"""
    panel = Solid("panel", box(0, 1, 0.5, 0.1, 3, 2, "Panel", False))
    return replace(good_room(), solids=(panel,))


def _client_with_high(tmp_path: Path) -> TestClient:
    """低頻與高音的子行程都換成假的（只把收到的快照抄進結果）。"""
    script = tmp_path / "fake-runner.py"
    script.write_text(FAKE_RUNNER, encoding="utf-8")
    fake = (sys.executable, str(script))
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "data",
                                             room_model_runner=fake, room_model_high_runner=fake)),
                      base_url="http://localhost")


def _post_room(client: TestClient) -> dict[str, object]:
    response = client.post("/api/room-models",
                           json={"file_name": "room.3dm", "data_base64": base64.b64encode(TEST_ROOM.read_bytes()).decode()})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def _wait_done(client: TestClient, run_id: str) -> dict[str, object]:
    for _ in range(100):
        state: dict[str, object] = client.get(f"/api/room-model-jobs/{run_id}").json()
        if state["status"] != "running":
            return state
        time.sleep(0.1)
    raise AssertionError(f"{run_id} 一直在算")


def test_a_material_saved_in_another_tab_is_refused_when_the_run_starts(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5-05：另一個分頁把同一個代號的材料改了（改名），原頁開算只送代號，伺服器重讀材料庫就把
    新版封進快照。修後選單的每一筆要帶版本、開算帶回來核；對不上就 400，點名哪一層哪一筆。"""
    data = tmp_path / "data"
    template = next(entry for entry in builtin_entries() if entry.id == "glass_wool_48k_50mm")
    mine = template.model_copy(update={"id": "my_panel", "label": "我的吸音板"})
    user_library_path(data).parent.mkdir(parents=True, exist_ok=True)
    user_library_path(data).write_text(dump_user_library((mine,)), encoding="utf-8")
    with _client(tmp_path) as client:
        model = _upload(client)
        names = _layer_names(model)
        choices = {str(choice["key"]): choice for choice in cast(list[dict[str, object]], model["choices"])}
        version = choices["my_panel"].get("version")
        assert isinstance(version, str) and version, "選單的每一筆材料要帶版本，開算時才核得出別的分頁改過"
        user_library_path(data).write_text(
            dump_user_library((mine.model_copy(update={"label": "另一個分頁改過的名字"}),)), encoding="utf-8")
        materials = {name: ("my_panel" if name.startswith("Panel") else HARD_KEY) for name in names}
        refused = client.post(f"/api/room-models/{model['id']}/runs",
                              json={"materials": materials, "versions": {"Panel_吸音棉": version}})
        assert refused.status_code == 400, refused.text
        assert "Panel_吸音棉" in refused.text and "my_panel" in refused.text, refused.text


def test_a_model_file_left_half_written_is_repaired_by_uploading_the_whole_file_again(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5-06：首次寫 model.3dm 中斷留下半個檔，之後重傳同一個完整原檔永遠命中殘檔、救不回來。
    修後重傳完整原檔要救得回來：回 200，磁碟上就是原檔。"""
    content = TEST_ROOM.read_bytes()
    with _client(tmp_path) as client:
        first = _upload(client)
        folder = tmp_path / "data" / "room-models" / str(first["id"])
        (folder / "model.3dm").write_bytes(content[:10])
        response = client.post("/api/room-models",
                               json={"file_name": "room.3dm", "data_base64": base64.b64encode(content).decode()})
        assert response.status_code == 200, response.text
        assert (folder / "model.3dm").read_bytes() == content


def test_a_summary_write_that_breaks_does_not_stop_a_tab_that_already_uploaded(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5-07：重傳同模型每次都截斷重寫 summary.json，寫到一半中斷就讓先前已可用的分頁也不能開算。
    修後先前那一份的摘要要留得住：原來那個分頁照樣開得了算。"""
    with _client(tmp_path) as client:
        model = _upload(client)
        names = _layer_names(model)
        real = Path.write_text

        def half(self: Path, data: str, encoding: str | None = None, errors: str | None = None,
                 newline: str | None = None) -> int:
            if self.name == "summary.json":
                real(self, data[:2], encoding=encoding, errors=errors, newline=newline)
                raise OSError("考卷故意：寫到一半磁碟滿")
            return real(self, data, encoding=encoding, errors=errors, newline=newline)

        monkeypatch.setattr(Path, "write_text", half)
        with contextlib.suppress(Exception):  # 修前這一次會把例外丟出來；修後（先寫暫存檔再換名）不一定寫到 summary.json
            client.post("/api/room-models",
                        json={"file_name": "room.3dm", "data_base64": base64.b64encode(TEST_ROOM.read_bytes()).decode()})
        monkeypatch.undo()
        again = client.post(f"/api/room-models/{model['id']}/runs", json={"materials": dict.fromkeys(names, HARD_KEY)})
        assert again.status_code == 200, again.text


def test_a_panel_flush_against_the_shell_locks_only_the_low_frequency_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5-11：背面貼齊外殼的造型板通過匯入檢查、低頻鈕打開，實際切網格失敗。照協調方決定走不動
    物理身分那條：偵測寫在這一層，低頻拒算並講白話原因（點名那塊板），高音照收。"""
    room = _panel_room()
    monkeypatch.setattr(room_model, "read_room_file", lambda *_: room)
    with _client_with_high(tmp_path) as client:
        model = _post_room(client)
        materials = dict.fromkeys(_layer_names(model), HARD_KEY)
        low = client.post(f"/api/room-models/{model['id']}/runs", json={"materials": materials})
        assert low.status_code == 400, low.text
        assert "低頻" in low.text and "Panel" in low.text, low.text
        high = client.post(f"/api/room-models/{model['id']}/high-runs", json={"materials": materials})
        assert high.status_code == 200, high.text


def test_a_millimetre_model_does_not_show_square_millimetres_as_square_metres(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5-12：毫米檔已被擋，檢查頁的面積表仍把平方毫米標成平方公尺（94000000.00 m²）。
    修後面積換算成平方公尺（94.0）或留空（None）。"""
    room = replace(good_room(), shell=box(0, 0, 0, 5000, 4000, 3000, "Wall", True), solids=(), units="Millimeters")
    monkeypatch.setattr(room_model, "read_room_file", lambda *_: room)
    with _client(tmp_path) as client:
        body = _post_room(client)
        assert body["ok"] is False
        areas = {str(layer["name"]): layer["area_m2"] for layer in cast(list[dict[str, object]], body["layers"])}
        assert areas["Wall"] in (94.0, None), areas


def test_a_finished_low_run_whose_result_file_is_gone_is_computed_again(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5-13：低頻完成紀錄還在、結果檔已不在時，重按永遠拿回同一筆壞工作、不重算。
    修後要回新的工作代號。"""
    with _client(tmp_path) as client:
        model = _upload(client)
        materials = dict.fromkeys(_layer_names(model), HARD_KEY)
        url = f"/api/room-models/{model['id']}/runs"
        first = client.post(url, json={"materials": materials}).json()
        assert _wait_done(client, str(first["run_id"]))["status"] == "done"
        results = sorted((tmp_path / "data" / "room-model-jobs" / "results").glob("*.json"))
        assert results
        for path in results:
            path.unlink()
        again = client.post(url, json={"materials": materials}).json()
        assert again["run_id"] != first["run_id"]


def test_changing_the_product_air_settings_does_not_reuse_the_finished_low_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5-14（審查者自標未驗、推測）：重用鍵只有模型路徑與每層材料，服務不重開時改了產品空氣等
    計算設定，仍回舊數字。修後換了設定要重算：回新的工作代號。"""
    with _client(tmp_path) as client:
        model = _upload(client)
        materials = dict.fromkeys(_layer_names(model), HARD_KEY)
        url = f"/api/room-models/{model['id']}/runs"
        first = client.post(url, json={"materials": materials}).json()
        assert _wait_done(client, str(first["run_id"]))["status"] == "done"
        air, ranges = product_air_environment()
        changed = air.model_copy(update={"sound_speed_m_s": air.sound_speed_m_s + 5.0})
        monkeypatch.setattr(room_model, "product_air_environment", lambda: (changed, ranges))
        again = client.post(url, json={"materials": materials}).json()
        assert again["run_id"] != first["run_id"]


def test_a_model_with_a_nan_vertex_still_names_the_layer_that_has_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 Astra 5-15：模型頂點有 NaN 時，原本會點名圖層的檢查訊息被丟掉，整頁只回 400 的那句英文。
    修後回 200、problems 留著、那一層的面積是 null。"""
    room = good_room()
    broken = replace(room, shell=(LayerTriangle("Wall", (0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (float("nan"), 4.0, 3.0)), *room.shell))
    monkeypatch.setattr(room_model, "read_room_file", lambda *_: broken)
    with _client(tmp_path) as client:
        body = _post_room(client)
        assert any("Wall" in str(problem["text"]) for problem in cast(list[dict[str, object]], body["problems"]))
        areas = {str(layer["name"]): layer["area_m2"] for layer in cast(list[dict[str, object]], body["layers"])}
        assert areas["Wall"] is None, areas


def test_the_area_shown_for_a_panel_flush_against_the_shell_leaves_out_the_contact_face() -> None:
    """逐塊審主線第五步 Astra 5-16：貼牆造型的選材面積把彼此接觸、不朝空氣的面也算進去（顯示口徑，不影響求解）。
    修後面積扣掉接觸面（Wall 91、Panel 3.7），或表頭明寫這是含接觸面的幾何總面積。"""
    areas = _layer_areas(_panel_room())
    header = (Path(__file__).parents[2] / "src" / "aosr" / "gui" / "static" / "room_model.html").read_text(encoding="utf-8")
    assert (areas["Wall"] == pytest.approx(91.0) and areas["Panel"] == pytest.approx(3.7)) or "含接觸面" in header, areas


@pytest.mark.parametrize("contact", ["edge", "angle"])
def test_shell_contact_uses_the_registered_import_distances_and_angle(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contact: str) -> None:
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    weld = settings.weld_m
    shell = (LayerTriangle("Wall", (0, 0, 0), (1, 0, 0), (0, 1, 0)),)
    if contact == "edge":
        # 重心在邊外半個焊點距離，仍是匯入設定認定的同一個邊界。
        face = LayerTriangle("Panel", (0, -weld, 0), (1, -weld, 0), (0.5, weld / 2, 0))
    else:
        # 法線夾角是已登記共平面角度的一半，三個角到外殼的距離也都小於焊點距離。
        span = weld / math.tan(math.radians(settings.coplanar_angle_deg / 2))
        face = LayerTriangle("Panel", (0, 0, -weld / 2), (span, 0, weld / 2), (0, span, -weld / 2))
    room = replace(good_room(), shell=shell, solids=(Solid("panel", (face,)),))
    monkeypatch.setattr(room_model, "read_room_file", lambda *_: room)
    with _client(tmp_path) as client:
        model = _upload(client)
        assert "Panel" in str(model["low_problem"]), model["low_problem"]


def test_a_summary_cut_in_the_middle_of_a_character_is_repaired_by_uploading_again(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        model = _upload(client)
        summary = tmp_path / "data" / "room-models" / str(model["id"]) / "summary.json"
        complete = summary.read_bytes()
        cut = complete.index("木".encode("utf-8")) + 1
        summary.write_bytes(complete[:cut])
        response = client.post("/api/room-models", json={"data_base64": base64.b64encode(TEST_ROOM.read_bytes()).decode()})
        assert response.status_code == 200, response.text
        assert summary.read_bytes() == complete
        started = client.post(f"/api/room-models/{model['id']}/runs",
                              json={"materials": dict.fromkeys(_layer_names(model), HARD_KEY)})
        assert started.status_code == 200, started.text


def test_changing_only_the_prandtl_number_does_not_reuse_the_finished_low_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path) as client:
        model = _upload(client)
        document = {"materials": dict.fromkeys(_layer_names(model), HARD_KEY)}
        url = f"/api/room-models/{model['id']}/runs"
        first = client.post(url, json=document).json()
        assert _wait_done(client, str(first["run_id"]))["status"] == "done"
        air, ranges = product_air_environment()
        assert air.prandtl_number is not None
        changed = air.model_copy(update={"prandtl_number": air.prandtl_number * 2})
        monkeypatch.setattr(room_model, "product_air_environment", lambda: (changed, ranges))
        again = client.post(url, json=document).json()
        assert again["run_id"] != first["run_id"]
        assert client.post(url, json=document).json()["run_id"] == again["run_id"]


def test_changing_only_the_porous_model_range_does_not_reuse_the_finished_low_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path) as client:
        model = _upload(client)
        document = {"materials": dict.fromkeys(_layer_names(model), HARD_KEY)}
        url = f"/api/room-models/{model['id']}/runs"
        first = client.post(url, json=document).json()
        assert _wait_done(client, str(first["run_id"]))["status"] == "done"
        air, ranges = product_air_environment()
        komatsu = ranges.komatsu.model_copy(update={"measured_frequency_max_hz": ranges.komatsu.measured_frequency_max_hz * 2})
        changed = ranges.model_copy(update={"komatsu": komatsu})
        monkeypatch.setattr(room_model, "product_air_environment", lambda: (air, changed))
        again = client.post(url, json=document).json()
        assert again["run_id"] != first["run_id"]
        assert client.post(url, json=document).json()["run_id"] == again["run_id"]
