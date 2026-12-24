"""網頁「自訂房間」那一頁的高音那一段：起算、查工作、背景計算的欄位。

背景計算那支子行程在網頁那幾題換成一支假的（只把收到的快照抄進結果）；真的計算另一題在行程內
用粗一點的分格跑測試房：路徑數要對得上路徑表考卷釘住的數、每張圖要的欄位都在。
"""
from __future__ import annotations

import base64
import dataclasses
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter
from starlette.testclient import TestClient

from aosr import runtime
from aosr.gui.app import GuiSettings, create_app
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M, SHELL_HARD_WALL_IMPEDANCE_RATIO
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.room_shell import (
    IN_WALL_SPEAKER, MAIN_SEAT, LayerTriangle, Placement, RoomShell, Solid, check_room_shell,
)
from aosr.geometry.shell_faces import ShellFaces, shell_faces
from aosr.gui.room_model import HARD_KEY
from aosr.materials.construction import surface_impedance_at_angles
from aosr.materials.library import LibraryEntry, builtin_entries, preview_material, scattering_on_axis
from aosr.physics.shell_paths import shell_path_table
from aosr.reporting import room_shell_high_run
from aosr.reporting.room_shell_high_run import SPEAKER_WALL_NUDGE_M, _off_the_wall, high_frequencies, run
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_shell_lane import _l_shaped_room

TEST_ROOM = Path(__file__).parent / "data" / "room_shell_test_room.3dm"
WELD_M = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m  # 匯入的焊點距離
FAKE_RUNNER = """
import json, sys
snapshot, out = sys.argv[1], sys.argv[sys.argv.index("--out") + 1]
data = json.loads(open(snapshot, encoding="utf-8").read())
open(out, "w", encoding="utf-8").write(json.dumps({"snapshot": data}))
"""


def _client(tmp_path: Path) -> TestClient:
    script = tmp_path / "fake-runner.py"
    script.write_text(FAKE_RUNNER, encoding="utf-8")
    fake = (sys.executable, str(script))
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "data",
                                             room_model_runner=fake, room_model_high_runner=fake)),
                      base_url="http://localhost")


def _wait(client: TestClient, url: str) -> dict[str, object]:
    for _ in range(100):
        state: dict[str, object] = client.get(url).json()
        if state["status"] != "running":
            return state
        time.sleep(0.1)
    raise AssertionError(f"{url} 一直在算")


def test_page_has_the_high_button_and_its_script(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        page = client.get("/room-model").text
        assert 'id="run-high"' in page and 'id="high"' in page
        assets = re.findall(r'(?:src|href)="([^"]+\.(?:js|css))"', page)
        assert any(asset.endswith("room_model_high.js") for asset in assets)
        assert all(client.get(asset).status_code == 200 for asset in assets)


def test_high_run_uses_the_same_snapshot_as_the_low_run(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        model = client.post("/api/room-models", json={
            "file_name": "room.3dm", "data_base64": base64.b64encode(TEST_ROOM.read_bytes()).decode()}).json()
        names = [str(layer["name"]) for layer in model["layers"]]
        url = f"/api/room-models/{model['id']}/high-runs"
        assert client.post(url, json={"materials": {names[0]: HARD_KEY}}).status_code == 400
        assert client.post("/api/room-models/" + "0" * 64 + "/high-runs", json={"materials": {}}).status_code == 404
        choice = {name: ("glass_wool_48k_50mm" if name.startswith("Panel") else HARD_KEY) for name in names}
        job = client.post(url, json={"materials": choice}).json()
        assert client.post(url, json={"materials": choice}).json()["run_id"] == job["run_id"]  # 重按不重算
        low = client.post(f"/api/room-models/{model['id']}/runs", json={"materials": choice}).json()
        assert low["run_id"] != job["run_id"]  # 低頻、高音各一個工作
        high_state = _wait(client, f"/api/room-model-high-jobs/{job['run_id']}")
        low_state = _wait(client, f"/api/room-model-jobs/{low['run_id']}")
        assert high_state["status"] == low_state["status"] == "done", (high_state, low_state)
        high_result, low_result = high_state["result"], low_state["result"]
        assert isinstance(high_result, dict) and isinstance(low_result, dict)
        assert high_result["snapshot"] == low_result["snapshot"]
        builtin = {entry.id: entry.model_dump(mode="json") for entry in builtin_entries()}
        frozen = high_result["snapshot"]["material_by_layer"]
        assert frozen == {name: None if choice[name] == HARD_KEY else builtin[choice[name]] for name in names}
        assert client.get("/api/room-model-high-jobs/" + "z" * 32).status_code == 404


def test_background_high_run_has_every_chart_field(tmp_path: Path) -> None:
    """真的子行程（冷開機、雙精度、粗分格省時間），四層用材料庫的材料、其餘硬牆：兩支喇叭的有效路徑逐階數目
    等於路徑表考卷釘住的數，被擋掉的路徑裡有天花板那條一階。"""
    names = ["Ceiling_石膏板", "Cloud_木板", "Door_金屬門", "Floor_木地板", "Panel_吸音棉", "Wall_乳膠漆",
             "Wall_吸音區A", "Wall_吸音區_B", "Wall_吸音區_C", "Window_玻璃窗"]
    builtin = {entry.id: entry.model_dump(mode="json") for entry in builtin_entries()}
    picked = {"Panel_吸音棉": "glass_wool_48k_50mm", "Floor_木地板": "wood_floor_on_joists",
              "Door_金屬門": "door_wood_solid", "Window_玻璃窗": "glass_single_3mm"}
    materials = {name: builtin[picked[name]] if name in picked else None for name in names}
    source, out = tmp_path / "snapshot.json", tmp_path / "result.json"
    source.write_text(json.dumps({"model_path": str(TEST_ROOM), "material_by_layer": materials}, ensure_ascii=False),
                      encoding="utf-8")
    child = subprocess.run([sys.executable, "-m", "aosr.reporting.room_shell_high_run", str(source), "--out", str(out),
                            "--engine-commit", "a" * 40, "--capabilities", str(config_path("capabilities.toml")),
                            "--patch-edge-m", "2.0"],
                           env=forward_cpu_pins(child_process_env(threads=1)), capture_output=True, text=True, timeout=600)
    assert child.returncode == 0, child.stderr[-2000:]
    result = json.loads(out.read_text(encoding="utf-8"))
    axis = [round(f, 3) for f in high_frequencies()]
    assert result["frequencies_hz"] == axis and axis[0] >= 300.0
    speakers = result["speakers"]
    assert isinstance(speakers, list) and len(speakers) == 2
    counts = []
    for speaker in speakers:
        paths, blocked = speaker["paths"], speaker["blocked"]
        counts.append([sum(1 for p in paths if p["order"] == k) for k in range(4)])
        assert paths[0]["order"] == 0 and paths[0]["db"] == 0.0
        assert all(p["t_ms"] > paths[0]["t_ms"] and len(p["points"]) == p["order"] + 2 for p in paths[1:])
        assert blocked and all(len(p["points"]) == p["order"] + 2 for p in blocked)
        for key in ("direct", "early", "late", "total"):
            values = speaker["energy_db"][key]
            assert len(values) == len(axis) and all(math.isfinite(v) for v in values)
        late = speaker["energy_db"]["late"]
        assert max(late) - min(late) > 1.0  # 材料庫的材料吸音隨頻率變，晚期不再是一條平線
    assert counts == [[1, 6, 18, 34], [1, 6, 17, 32]]
    assert any(p["order"] == 1 and p["via"] == ["Ceiling_石膏板"] for p in speakers[0]["blocked"])
    _check_room_fields(result, names)
    _check_echo_uses_each_bounce_angle(speakers, materials)


def _check_echo_uses_each_bounce_angle(speakers: list[dict[str, list[dict[str, object]]]], materials: Mapping[str, object]) -> None:
    """#2077：回聲圖每條反射的大小，每一次反彈都照自己的入射角取 Z(f,θ)。獨立答案只向幾何路徑表要沒截位的反彈點，入射角由
    進出方向的夾角算（不拿路徑表的餘弦），阻抗向逐角材料入口要，numpy 逐次相乘再取 500–2000 Hz 平均，照輸出的兩位取完要
    一模一樣；也算一份拿 0° 的 Z 乘餘弦的，至少有一條跟輸出不同，這一題才有考到東西。"""
    air, ranges = product_air_environment()
    rho_c = air.air_density_kg_m3 * air.sound_speed_m_s
    axis = np.asarray(high_frequencies())
    axis = axis[(axis >= room_shell_high_run.ECHO_BAND_HZ[0]) & (axis <= room_shell_high_run.ECHO_BAND_HZ[1])]
    entry: TypeAdapter[LibraryEntry] = TypeAdapter(LibraryEntry)
    entries = {name: None if document is None else entry.validate_python(document) for name, document in materials.items()}
    scattering = {name: np.asarray(scattering_on_axis(item, tuple(axis))) for name, item in entries.items()}
    room, faces = _test_room()
    seat = next(item.position for item in room.seats if item.kind == MAIN_SEAT)
    differs = []
    with runtime.double_precision():
        import jax.numpy as jnp

        def impedance(name: str, angle_deg: float) -> NDArray[np.complex128]:
            item = entries[name]
            if item is None:
                return np.full(len(axis), SHELL_HARD_WALL_IMPEDANCE_RATIO * rho_c, dtype=np.complex128)
            values, _ = surface_impedance_at_angles(preview_material(item), jnp.asarray(axis), jnp.asarray([angle_deg]),
                                                    air=air, ranges=ranges)
            return np.asarray(values)[:, 0]

        for speaker, placed in zip(speakers, room.speakers, strict=True):
            table = shell_path_table(faces, _off_the_wall(placed.position, faces, WELD_M), seat, max_order=REFLECTION_ORDER_K,
                                     tol_m=SHELL_GEOMETRY_TOL_M)
            assert table.path_count == len(speaker["paths"])
            direct = float(np.linalg.norm(np.subtract(table.receiver, table.source)))
            for index, path in enumerate(speaker["paths"][1:], start=1):
                points = np.asarray([table.source, *table.bounce_points[index, :int(table.order[index])], table.receiver])
                assert [[round(float(v), 4) for v in point] for point in points[1:-1]] == cast(list[object], path["points"])[1:-1]
                steps = np.diff(points, axis=0)
                length = np.linalg.norm(steps, axis=1)
                units = steps / length[:, None]
                own, normal = np.ones(len(axis), dtype=np.complex128), np.ones(len(axis), dtype=np.complex128)
                kept = np.ones(len(axis))
                for name, before, after in zip(cast(list[str], path["via"]), units[:-1], units[1:], strict=True):
                    cos = float(np.linalg.norm(after - before)) / 2.0
                    for product, z in ((own, impedance(name, math.degrees(math.acos(min(cos, 1.0))))), (normal, impedance(name, 0.0))):
                        product *= (z * cos - rho_c) / (z * cos + rho_c)
                    kept *= 1.0 - scattering[name]
                spread = (direct / float(length.sum())) ** 2
                expected, old = (10.0 * math.log10(float(np.mean(np.abs(p) ** 2 * kept)) * spread) for p in (own, normal))
                assert path["db"] == round(expected, 2), (path["via"], path["db"], expected, old)
                differs.append(path["db"] != round(old, 2))
    assert any(differs)


def _check_room_fields(result: dict[str, object], names: list[str]) -> None:
    """只看房間、不分喇叭的那幾格：衰減到降 60 dB、殘響時間、每個圖層的三角形與顏色、哪幾層是造型。"""
    decay = result["decay"]
    assert isinstance(decay, dict)
    points = decay["points"]
    assert points[0]["db"] == 0.0 and -61.0 < points[-1]["db"] <= -60.0  # 算到降 60 dB 為止
    assert all(later["db"] < earlier["db"] and later["t_ms"] > earlier["t_ms"] for earlier, later in zip(points, points[1:]))
    assert isinstance(decay["t60_s"], float) and decay["t60_s"] > 0.0
    triangles, layers = result["triangles"], result["layers"]
    assert isinstance(triangles, dict) and isinstance(layers, list)
    assert sorted(triangles) == names and [layer["name"] for layer in layers] == names
    assert result["solid_layers"] == ["Cloud_木板"]  # 測試房的吸音板是外殼凸出來的，天雲是單獨的造型


def _test_room() -> tuple[RoomShell, ShellFaces]:
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    room = read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    return room, shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)


def _on_back_wall(room: RoomShell, faces: ShellFaces) -> tuple[tuple[float, float, float], int]:
    """把喇叭 1 往它背後那面牆推到正好貼在牆上（嵌牆喇叭），回位置與那一面。"""
    point = np.asarray(room.speakers[0].position)
    planes = np.unique(faces.plane_of[:faces.shell_triangles])
    planes = planes[faces.supporting[planes]]
    heights = point @ faces.plane_normals[planes].T - faces.plane_offsets[planes]
    plane = int(planes[int(np.argmin(heights))])
    on_wall = point - float(np.min(heights)) * faces.plane_normals[plane]
    return (float(on_wall[0]), float(on_wall[1]), float(on_wall[2])), plane


def test_in_wall_speaker_is_moved_off_the_wall() -> None:
    """貼在牆上的喇叭原本被拒（不在房間裡面），往房內挪 5 毫米就算得出路徑表。"""
    room, faces = _test_room()
    on_wall, plane = _on_back_wall(room, faces)
    seat = room.seats[0].position
    with pytest.raises(ValueError, match="不在房間裡面"):
        shell_path_table(faces, on_wall, seat, max_order=1, tol_m=SHELL_GEOMETRY_TOL_M)
    moved = _off_the_wall(on_wall, faces, WELD_M)
    height = float(np.asarray(moved) @ faces.plane_normals[plane] - faces.plane_offsets[plane])
    assert math.isclose(height, SPEAKER_WALL_NUDGE_M, abs_tol=1e-9)
    assert shell_path_table(faces, moved, seat, max_order=1, tol_m=SHELL_GEOMETRY_TOL_M).path_count > 1
    inside = room.speakers[1].position
    assert _off_the_wall(inside, faces, WELD_M) == inside  # 不貼牆的不動


def test_in_wall_speaker_on_concave_wall_is_moved_into_the_room() -> None:
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    faces = shell_faces(_l_shaped_room(), settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)
    on_wall, seat = (3.0, 3.0, 1.0), (1.0, 3.0, 1.0)
    moved = _off_the_wall(on_wall, faces, settings.weld_m)
    assert shell_path_table(faces, moved, seat, max_order=1, tol_m=SHELL_GEOMETRY_TOL_M).path_count > 1
    assert moved[0] == 3.0 - SPEAKER_WALL_NUDGE_M  # 凹牆在 x = 3、法線朝 −x：挪到牆前正好一個內移距離
    assert moved[1:] == on_wall[1:]


def test_in_wall_speaker_just_behind_a_concave_wall_is_moved_into_the_room() -> None:
    """#1468 M2：嵌牆喇叭在凹牆後面 2 µm，匯入照過（貼牆帶寬是焊點距離），挪牆那一步卻只認 1 µm 以內，留在牆後，
    跑的時候報「聲源不在房間裡面」。要跟支撐平面那一支同一條帶寬，挪到牆前正好一個內移距離。"""
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    on_wall, seat = (3.0 + 2e-6, 3.0, 1.0), (1.0, 3.0, 1.0)
    room = dataclasses.replace(_l_shaped_room(), speakers=(Placement(IN_WALL_SPEAKER, on_wall, (-1.0, 0.0, 0.0)),),
                               seats=(Placement(MAIN_SEAT, seat, (1.0, 0.0, 0.0)),))
    assert check_room_shell(room, settings).ok
    faces = shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)
    moved = _off_the_wall(on_wall, faces, settings.weld_m)
    assert moved[0] == 3.0 - SPEAKER_WALL_NUDGE_M
    assert moved[1:] == on_wall[1:]
    assert shell_path_table(faces, moved, seat, max_order=1, tol_m=SHELL_GEOMETRY_TOL_M).path_count > 1


def _block(low: tuple[float, float, float], high: tuple[float, float, float]) -> Solid:
    """房內一塊長方體造型，法線朝外（朝空氣）；每面兩個三角形。"""
    corner = [(x, y, z) for z in (low[2], high[2]) for y in (low[1], high[1]) for x in (low[0], high[0])]
    sides = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    return Solid("塊", tuple(LayerTriangle("Block", corner[a], corner[b], corner[c])
                             for p, q, r, t in sides for a, b, c in ((p, q, r), (p, r, t))))


def test_in_wall_speaker_on_a_solid_surface_runs_like_one_on_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1468 M3：匯入准嵌牆喇叭貼在造型表面上（跟貼外殼牆一樣），挪牆那一步卻只從外殼平面往內挪，留在造型表面上，
    跑的時候死在「喇叭到聽位的直線被擋住了」。要跟外殼牆同一個做法：沿造型那一面朝空氣的法線挪一個內移距離，
    從匯入一路跑完高音那一跑。"""
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    on_block, seat = (1.5, 1.0, 1.0), (2.5, 1.0, 1.0)
    room = dataclasses.replace(_l_shaped_room(), solids=(_block((0.5, 0.5, 0.5), (1.5, 1.5, 1.5)),),
                               speakers=(Placement(IN_WALL_SPEAKER, on_block, (1.0, 0.0, 0.0)),),
                               seats=(Placement(MAIN_SEAT, seat, (-1.0, 0.0, 0.0)),))
    assert check_room_shell(room, settings).ok
    faces = shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)
    monkeypatch.setattr(room_shell_high_run, "read_room_file", lambda *_: room)
    names = sorted({t.layer for t in (*room.shell, *room.solids[0].triangles)})
    result = run({"model_path": "考卷沒有真的檔.3dm", "material_by_layer": dict.fromkeys(names)},
                 engine_commit="a" * 40, patch_edge_m=2.0)
    speakers = result["speakers"]
    assert isinstance(speakers, list) and speakers[0]["position"] == [1.5 + SPEAKER_WALL_NUDGE_M, 1.0, 1.0]
    assert speakers[0]["label"] == "喇叭 1（x 1.50、y 1.00、z 1.00 公尺）"  # 不露 SPK_INWALL 那類英文代號（Fable 複查 3）
    assert _off_the_wall(on_block, faces, settings.weld_m) == (1.5 + SPEAKER_WALL_NUDGE_M, 1.0, 1.0)


@pytest.mark.parametrize(("kind", "speaker", "seat"), [
    (IN_WALL_SPEAKER, (1.5, 1.0, 1.0), (2.5, 1.0, 1.0)),
    (IN_WALL_SPEAKER, (1.497, 1.0, 1.0), (0.5, 1.0, 1.0)),
    ("SPK_FLOOR", (1.501, 1.0, 1.0), (2.5, 1.0, 1.0)),
], ids=["inwall-on-front-face", "inwall-on-back-face", "floor-1mm-before-front-face"])
def test_speaker_near_a_plate_thinner_than_the_nudge_stays_on_its_own_side(
        monkeypatch: pytest.MonkeyPatch, kind: str, speaker: tuple[float, float, float],
        seat: tuple[float, float, float]) -> None:
    """#1468 Fable 複查第 1 條：3 mm 的獨立板（比內移距離 5 mm 還薄）。挪開的帶子對造型兩邊都用 ±(plane_front + 5 mm)，
    背面（x = 1.497）也抓到貼在正面（x = 1.5）的喇叭，推到板子另一側，開跑死在「喇叭到聽位的直線被擋住了」；
    正面前 1 mm 的落地喇叭（a9d7be66 能跑）也一樣。帶子靠造型那一側只認匯入的焊點距離，喇叭留在自己那一側。
    貼背面那一格是對照（看面的順序，修前就沒事）。"""
    room = dataclasses.replace(_l_shaped_room(), solids=(_block((1.497, 0.5, 0.5), (1.5, 1.5, 1.5)),),
                               speakers=(Placement(kind, speaker, (1.0, 0.0, 0.0)),),
                               seats=(Placement(MAIN_SEAT, seat, (-1.0, 0.0, 0.0)),))
    monkeypatch.setattr(room_shell_high_run, "read_room_file", lambda *_: room)
    names = sorted({t.layer for t in (*room.shell, *room.solids[0].triangles)})
    result = run({"model_path": "考卷沒有真的檔.3dm", "material_by_layer": dict.fromkeys(names)},
                 engine_commit="a" * 40, patch_edge_m=2.0)
    speakers = result["speakers"]
    assert isinstance(speakers, list)
    position = speakers[0]["position"]
    if speaker[0] == 1.5:
        assert position == [1.5 + SPEAKER_WALL_NUDGE_M, 1.0, 1.0]  # 嵌在正面：挪到正面前一個內移距離
    elif speaker[0] > 1.5:
        assert position[0] > 1.5 and position[1:] == [1.0, 1.0]  # 正面前的落地喇叭：還在正面那一側
    else:
        assert position[0] < 1.497 and position[1:] == [1.0, 1.0]  # 嵌在背面：在背面那一側


def test_speaker_on_the_seat_is_refused_in_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """喇叭跟聽位同一點原本算出 NaN、結果檔寫不出來；現在一開始就說人話。"""
    room, _ = _test_room()
    on_seat = dataclasses.replace(room.speakers[1], position=room.seats[0].position)
    moved = dataclasses.replace(room, speakers=(room.speakers[0], on_seat))
    monkeypatch.setattr(room_shell_high_run, "read_room_file", lambda *_: moved)
    names = sorted({t.layer for t in (*room.shell, *(t for s in room.solids for t in s.triangles))})
    with pytest.raises(ValueError, match="喇叭 2 跟聽位幾乎在同一點"):
        run({"model_path": str(TEST_ROOM), "material_by_layer": dict.fromkeys(names)},
            engine_commit="a" * 40, patch_edge_m=2.0)


def test_scattering_follows_each_layer_material(monkeypatch: pytest.MonkeyPatch) -> None:
    """散射係數跟著圖層的材料走：牆那一層的材料沒帶散射係數時，結果跟改之前（每層都用預設值）逐位相同；
    帶了 0.6（考卷自填，不是真牆的數字）以後，每條路徑每撞一次這面牆就少 10·log10((1−0.6)/(1−0.1)) dB，
    沒撞這面牆的路徑、直達聲都不動，晚期那一份因為房間合成的散射變大而只多不少。"""
    room, _ = _test_room()
    names = sorted({t.layer for t in (*room.shell, *(t for s in room.solids for t in s.triangles))})
    wall = {"kind": "fixed", "id": "wall_test", "label": "考卷的牆", "provenance": "model", "source": "考卷自填",
            "material": {"kind": "constant_impedance", "impedance_pa_s_m": 8000.0}}  # 固定實數阻抗不走算數函式庫
    plain = {**dict.fromkeys(names), "Wall_乳膠漆": wall}
    scattered = {**plain, "Wall_乳膠漆": {**wall, "scattering": {"value": 0.6, "source": "考卷自填"}}}
    after = run({"model_path": str(TEST_ROOM), "material_by_layer": plain}, engine_commit="a" * 40, patch_edge_m=2.0)
    changed = run({"model_path": str(TEST_ROOM), "material_by_layer": scattered}, engine_commit="a" * 40, patch_edge_m=2.0)
    monkeypatch.setattr(room_shell_high_run, "_scatterings", lambda *_: {})  # 改之前：一層都不給，散射全用預設值
    before = run({"model_path": str(TEST_ROOM), "material_by_layer": plain}, engine_commit="a" * 40, patch_edge_m=2.0)
    assert {key: value for key, value in after.items() if key != "seconds"} == {
        key: value for key, value in before.items() if key != "seconds"}
    step = 10.0 * math.log10((1.0 - 0.6) / (1.0 - 0.1))
    hits, plain_speakers, scattered_speakers = 0, after["speakers"], changed["speakers"]
    assert isinstance(plain_speakers, list) and isinstance(scattered_speakers, list)
    for plain_speaker, scattered_speaker in zip(plain_speakers, scattered_speakers, strict=True):
        for one, two in zip(plain_speaker["paths"], scattered_speaker["paths"], strict=True):
            assert one["via"] == two["via"]
            bounces = one["via"].count("Wall_乳膠漆")
            hits += bounces
            assert two["db"] - one["db"] == pytest.approx(bounces * step, abs=0.011), one["via"]
        energy, more = plain_speaker["energy_db"], scattered_speaker["energy_db"]
        assert more["direct"] == energy["direct"]
        rise = [b - a for a, b in zip(energy["late"], more["late"], strict=True)]
        assert min(rise) >= 0.0 and max(rise) > 0.0, rise  # 兩位小數裡看得出來的頻點不一定每一點都有
    assert hits > 0


def _high_argv(tmp_path: Path, names: list[str]) -> list[str]:
    """高音子行程的命令列：快照（模型路徑、每層硬牆）與輸出檔。"""
    source, out = tmp_path / "snapshot.json", tmp_path / "result.json"
    source.write_text(json.dumps({"model_path": str(TEST_ROOM), "material_by_layer": dict.fromkeys(names)}), encoding="utf-8")
    return [str(source), "--out", str(out), "--engine-commit", "a" * 40,
            "--capabilities", str(config_path("capabilities.toml"))]


def _room_layer_names(room: RoomShell) -> list[str]:
    return sorted({t.layer for t in (*room.shell, *(t for solid in room.solids for t in solid.triangles))})


def test_the_high_run_command_prints_one_plain_sentence_when_it_refuses(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """協-高音main（協調方 12-04 07:29）：高音子行程 main 不接 run() 丟的錯，拒算時（喇叭貼著聽位）畫面是追蹤訊息尾巴。
    照低頻 room_shell_run.main 的分法：自家白話錯照印、非零離開、不寫結果檔、不帶追蹤訊息。"""
    room, _ = _test_room()
    on_seat = dataclasses.replace(room.speakers[1], position=room.seats[0].position)
    moved = dataclasses.replace(room, speakers=(room.speakers[0], on_seat))
    monkeypatch.setattr(room_shell_high_run, "read_room_file", lambda *_: moved)
    try:
        code = room_shell_high_run.main(_high_argv(tmp_path, _room_layer_names(room)))
    except Exception as exc:
        pytest.fail(f"main 沒有接住 run() 丟的錯，整支帶追蹤訊息結束：{exc!r}")
    err = capsys.readouterr().err
    assert code != 0
    assert "喇叭" in err and "移開" in err and "Traceback" not in err, err
    assert not (tmp_path / "result.json").exists()


def test_the_high_run_command_prints_a_plain_sentence_for_a_library_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """協-高音main 的另一半：程式庫丟的英文錯改印一句通用白話，英文原文與追蹤訊息都不進錯誤輸出。"""
    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise np.linalg.LinAlgError("English message from the library")

    room, _ = _test_room()
    monkeypatch.setattr(room_shell_high_run, "run", boom)
    try:
        code = room_shell_high_run.main(_high_argv(tmp_path, _room_layer_names(room)))
    except Exception as exc:
        pytest.fail(f"main 沒有接住程式庫丟的錯，整支帶追蹤訊息結束：{exc!r}")
    err = capsys.readouterr().err
    assert code != 0
    assert "沒算成" in err and "Traceback" not in err and "English message from the library" not in err, err


def test_a_blocked_line_of_sight_is_reported_in_plain_words_from_main(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """真的路徑表被造型擋住直達聲，main 要保留使用者挪得開的原因。"""
    room = dataclasses.replace(_l_shaped_room(), solids=(_block((1.0, 0.5, 0.5), (1.5, 1.5, 1.5)),),
                               speakers=(Placement("SPK_FLOOR", (0.5, 1.0, 1.0), (1.0, 0.0, 0.0)),),
                               seats=(Placement(MAIN_SEAT, (2.5, 1.0, 1.0), (-1.0, 0.0, 0.0)),))
    assert check_room_shell(room, load_room_shell_import_settings(config_path("room_shell_import.toml"))).ok
    monkeypatch.setattr(room_shell_high_run, "read_room_file", lambda *_: room)
    code = room_shell_high_run.main([*_high_argv(tmp_path, _room_layer_names(room)), "--patch-edge-m", "2.0"])
    err = capsys.readouterr().err
    assert "直線被擋住" in err, err
    assert code != 0
    assert re.search(r"[A-Za-z]", err) is None, err
    assert not (tmp_path / "result.json").exists()


def _high_material_argv(tmp_path: Path) -> list[str]:
    room, _ = _test_room()
    argv = _high_argv(tmp_path, _room_layer_names(room))
    source = Path(argv[0])
    snapshot = json.loads(source.read_text(encoding="utf-8"))
    material = next(entry for entry in builtin_entries() if entry.id == "glass_wool_48k_50mm")
    snapshot["material_by_layer"]["Panel_吸音棉"] = material.model_dump(mode="json")
    source.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    return argv


def test_a_value_error_from_the_material_calculation_names_the_layer_like_the_low_run(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def broken_material(*_args: object, **_kwargs: object) -> None:
        raise ValueError("材料算不出阻抗，請檢查構造")

    monkeypatch.setattr(room_shell_high_run, "normal_impedance", broken_material)
    code = room_shell_high_run.main(_high_material_argv(tmp_path))
    err = capsys.readouterr().err
    assert code == 1
    assert err == "圖層 Panel_吸音棉：材料算不出阻抗，請檢查構造\n", err
    assert "Traceback" not in err
    assert not (tmp_path / "result.json").exists()


def test_an_unexpected_material_error_keeps_its_original_trace_beside_the_result(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def broken_material(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Original English failure in the material calculation")

    monkeypatch.setattr(room_shell_high_run, "normal_impedance", broken_material)
    code = room_shell_high_run.main(_high_material_argv(tmp_path))
    assert code == 1
    assert capsys.readouterr().err == room_shell_high_run.GENERAL_REFUSAL + "\n"
    trace = tmp_path / "result.trace.log"
    assert trace.is_file(), "結果檔旁應留下完整追蹤記錄"
    text = trace.read_text(encoding="utf-8")
    assert "Traceback (most recent call last):" in text
    assert "RuntimeError: Original English failure in the material calculation" in text
    assert "broken_material" in text and "normal_impedance" in text
    assert not (tmp_path / "result.json").exists()
