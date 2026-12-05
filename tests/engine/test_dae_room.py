"""SketchUp 匯出的 COLLADA（.dae）直接讀成房間殼、從網頁上傳（老闆 12-05：「然後不能傳 dae 嗎」）。

考卷自己寫一份 SketchUp 樣子的 .dae：單位英吋、最外面多包一層「SketchUp」、外殼一個 ROOM 群組（後牆切出一塊吸音區、
有一面故意翻反、用多邊形清單存）、天雲一個 TREAT 群組、喇叭與主位是元件、參考物放 REF 群組、還有一個沒取名的
群組。房間 5 × 4 × 2.8 公尺，是考卷編的，不是哪一間真的房間。"""
from __future__ import annotations

import base64
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from aosr.config.room_shell_import import RoomShellImportSettings
from aosr.geometry.dae_room import DaeRoomError, read_dae_room
from aosr.geometry.room_files import looks_like_dae, read_room_file
from aosr.geometry.room_shell import check_room_shell, signed_volume
from aosr.gui.app import GuiSettings, create_app
from tests.engine.test_room_shell import settings as settings

INCH = 0.0254
Point = tuple[float, float, float]


def _box_faces(low: Point, high: Point) -> list[tuple[Point, ...]]:
    """方盒六面，頂點照右手定則朝外。"""
    (x0, y0, z0), (x1, y1, z1) = low, high
    return [((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)),
            ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
            ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
            ((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)),
            ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
            ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))]


def _geometry(name: str, faces: list[tuple[tuple[Point, ...], str]]) -> str:
    """一個 geometry：每一個材質一份多邊形清單（座標換成英吋）。"""
    points = [point for face, _ in faces for point in face]
    floats = " ".join(f"{value / INCH:.10g}" for point in points for value in point)
    parts = []
    for symbol in dict.fromkeys(symbol for _, symbol in faces):
        mine = [(face, start) for (face, own), start in zip(faces, np.cumsum([0] + [len(f) for f, _ in faces])) if own == symbol]
        vcount = " ".join(str(len(face)) for face, _ in mine)
        indices = " ".join(str(start + k) for face, start in mine for k in range(len(face)))
        parts.append(f'<polylist count="{len(mine)}" material="{symbol}"><input offset="0" semantic="VERTEX" source="#{name}-v"/>'
                     f"<vcount>{vcount}</vcount><p>{indices}</p></polylist>")
    return (f'<geometry id="{name}"><mesh><source id="{name}-p"><float_array id="{name}-a" count="{len(points) * 3}">{floats}'
            f'</float_array></source><vertices id="{name}-v"><input semantic="POSITION" source="#{name}-p"/></vertices>'
            f"{''.join(parts)}</mesh></geometry>")


def _bind(url: str, symbols: dict[str, str]) -> str:
    bound = "".join(f'<instance_material symbol="{symbol}" target="#{target}"/>' for symbol, target in symbols.items())
    return f'<instance_geometry url="#{url}"><bind_material><technique_common>{bound}</technique_common></bind_material></instance_geometry>'


def _placed(name: str, definition: str, at: Point, facing_deg: float) -> str:
    """元件放在 at（公尺）、綠軸轉到從 +Y 逆時針 facing_deg 度；矩陣的位移是英吋。"""
    c, s = math.cos(math.radians(facing_deg)), math.sin(math.radians(facing_deg))
    x, y, z = (value / INCH for value in at)
    return (f'<node name="{name}"><matrix>{c} {-s} 0 {x} {s} {c} 0 {y} 0 0 1 {z} 0 0 0 1</matrix>'
            f'<instance_node url="#{definition}"/></node>')


def _sketchup_dae(path: Path, *, two_sided: bool = False, twin_cloud: bool = False) -> Path:
    lx, ly, lz = 5.0, 4.0, 2.8
    walls = _box_faces((0.0, 0.0, 0.0), (lx, ly, lz))
    # 後牆（y = ly）中間切一塊 2 × 1.2 公尺的吸音區：後牆那一面換成吸音區＋外圍一圈（同一個多邊形清單裡的四塊）。
    zone = ((1.5, ly, 0.6), (1.5, ly, 1.8), (3.5, ly, 1.8), (3.5, ly, 0.6))
    frame = [((0.0, ly, 0.0), (0.0, ly, 0.6), (5.0, ly, 0.6), (5.0, ly, 0.0)),
             ((0.0, ly, 1.8), (0.0, ly, 2.8), (5.0, ly, 2.8), (5.0, ly, 1.8)),
             ((0.0, ly, 0.6), (0.0, ly, 1.8), (1.5, ly, 1.8), (1.5, ly, 0.6)),
             ((3.5, ly, 0.6), (3.5, ly, 1.8), (5.0, ly, 1.8), (5.0, ly, 0.6))]
    # 外殼朝內：盒子朝外的面整個反過來；左牆（x = 0）故意留著朝外（SketchUp 常見的翻面）。
    inward = [tuple(reversed(face)) if index != 4 else face for index, face in enumerate(walls) if index != 3]
    shell = [(face, "mf" if index == 0 else "mc" if index == 1 else "mw") for index, face in enumerate(inward)]
    shell += [(tuple(reversed(face)), "mw") for face in frame] + [(tuple(reversed(zone)), "mz")]
    if two_sided:  # SketchUp 勾了「匯出雙面」：每一個面正反各一份，背面那一份沒塗材質
        shell += [(tuple(reversed(face)), "none") for face, _ in shell]
    cloud = [(face, "mk") for face in _box_faces((1.9, 1.4, 2.45), (3.1, 2.6, 2.5))]
    stray = [(face, "mw") for face in _box_faces((0.2, 0.2, 0.0), (0.4, 0.4, 0.2))]
    marker = _geometry("mark", [(face, "mg") for face in _box_faces((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))])
    materials = {"Wall_乳膠漆": "w", "Floor_木地板": "f", "Ceiling_石膏板": "c", "Wall_吸音區A": "z", "Cloud_木板": "k", "REF_灰": "g"}
    text = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="inch" meter="{INCH}"/><up_axis>Z_UP</up_axis></asset>
<library_materials>{''.join(f'<material id="{key}-id" name="{name}"/>' for name, key in materials.items())}</library_materials>
<library_geometries>{_geometry("room", shell)}{_geometry("cloud", cloud)}{_geometry("stray", stray)}{marker}</library_geometries>
<library_nodes>
{''.join(f'<node id="{kind}" name="{kind}">{_bind("mark", {"mg": "g-id"})}</node>'
         for kind in ("SPK_BOOKSHELF", "SEAT_MAIN", "SPK_GENELEC"))}
</library_nodes>
<library_visual_scenes><visual_scene id="scene"><node name="SketchUp">
<node name="ROOM">{_bind("room", {"mw": "w-id", "mf": "f-id", "mc": "c-id", "mz": "z-id"})}</node>
<node name="TREAT_天雲1">{_bind("cloud", {"mk": "k-id"})}</node>
{'<node name="TREAT_天雲1"><translate>0 0 -20</translate>' + _bind("cloud", {"mk": "k-id"}) + "</node>" if twin_cloud else ""}
{_placed("speaker L", "SPK_BOOKSHELF", (1.6, 0.6, 1.1), -24.0)}
{_placed("speaker R", "SPK_BOOKSHELF", (3.4, 0.6, 1.1), 24.0)}
{_placed("seat", "SEAT_MAIN", (2.5, 2.6, 1.2), 180.0)}
<node name="REF_參考">{_placed("sample", "SPK_GENELEC", (6.0, 0.5, 1.0), 0.0)}</node>
<node name="">{_bind("stray", {"mw": "w-id"})}</node>
</node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>"""
    path.write_text(text, encoding="utf-8")
    return path


def test_a_sketchup_dae_reads_into_a_room_that_passes(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """英吋換公尺、外面多包一層也找得到 ROOM、翻反的那一面翻回來、T 字接縫接上、元件照名字當喇叭與座位、
    REF 群組裡的東西不讀、沒放進 ROOM／TREAT 的面列進「略過」。"""
    room = read_room_file(_sketchup_dae(tmp_path / "room.dae"), settings.max_file_bytes, settings.coplanar_angle_deg,
                          settings.weld_m)
    report = check_room_shell(room, settings)
    assert report.ok, report.problems
    assert math.isclose(signed_volume(room.shell), -5.0 * 4.0 * 2.8, rel_tol=1e-9)
    assert {t.layer for t in room.shell} == {"Wall_乳膠漆", "Floor_木地板", "Ceiling_石膏板", "Wall_吸音區A"}
    cloud, = room.solids
    assert cloud.name == "TREAT_天雲1" and math.isclose(signed_volume(cloud.triangles), 1.2 * 1.2 * 0.05, rel_tol=1e-6)
    assert [(item.kind, tuple(round(v, 6) for v in item.position)) for item in room.speakers] == [
        ("SPK_BOOKSHELF", (1.6, 0.6, 1.1)), ("SPK_BOOKSHELF", (3.4, 0.6, 1.1))]
    seat, = room.seats
    assert seat.kind == "SEAT_MAIN" and np.allclose(seat.facing, (0.0, -1.0, 0.0), atol=1e-9)
    assert np.allclose(room.speakers[0].facing, (math.sin(math.radians(24.0)), math.cos(math.radians(24.0)), 0.0))
    assert room.unreadable == ()
    assert len(room.skipped) == 1 and "ROOM／TREAT" in room.skipped[0]


def test_a_file_that_is_not_collada_is_refused_in_plain_words(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    broken = tmp_path / "broken.dae"
    broken.write_text("<COLLADA", encoding="utf-8")
    other = tmp_path / "other.dae"
    other.write_text("<?xml version='1.0'?><svg/>", encoding="utf-8")
    for path in (broken, other):
        with pytest.raises(DaeRoomError, match="SketchUp 匯出的 COLLADA"):
            read_dae_room(path, settings.max_file_bytes, settings.weld_m)
    assert looks_like_dae(b'\xef\xbb\xbf<?xml version="1.0"?>\n<COLLADA xmlns="x">')
    assert not looks_like_dae(b"3D Geometry File Format \x00\x01")


def test_uploading_a_dae_on_the_room_model_page_checks_it_like_a_rhino_file(tmp_path: Path) -> None:
    """網頁上傳 .dae：照內容認出來、存成 model.dae、照樣列圖層與檢查；選檔格也收 .dae。"""
    dae = _sketchup_dae(tmp_path / "room.dae")
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "data", room_model_runner=(sys.executable, "-c", "pass")))
    with TestClient(app, base_url="http://localhost") as client:
        assert 'accept=".3dm,.dae"' in client.get("/room-model").text
        response = client.post("/api/room-models", json={"file_name": "room.dae", "data_base64": base64.b64encode(dae.read_bytes()).decode()})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["ok"] is True
        assert [layer["name"] for layer in body["layers"]] == ["Ceiling_石膏板", "Cloud_木板", "Floor_木地板", "Wall_乳膠漆", "Wall_吸音區A"]
        assert body["speakers"] == 2
        assert (tmp_path / "data" / "room-models" / str(body["id"]) / "model.dae").is_file()


def test_two_sided_export_and_copied_groups_still_read_right(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """Fable 審：勾了「匯出雙面」（每一面正反各一份、背面沒材質）只留有材質的那一份，外殼照樣封閉、體積不加倍；
    複製一份同名的 TREAT 群組（往下 20 英吋）是兩塊造型，不併成一塊。"""
    room = read_dae_room(_sketchup_dae(tmp_path / "room.dae", two_sided=True, twin_cloud=True), settings.max_file_bytes,
                         settings.weld_m)
    report = check_room_shell(room, settings)
    assert report.ok, report.problems
    assert math.isclose(signed_volume(room.shell), -5.0 * 4.0 * 2.8, rel_tol=1e-9)
    assert "" not in {t.layer for t in room.shell}
    assert [solid.name for solid in room.solids] == ["TREAT_天雲1", "TREAT_天雲1"]
    assert all(math.isclose(signed_volume(solid.triangles), 0.072, rel_tol=1e-6) for solid in room.solids)


def test_broken_face_data_is_refused_in_plain_words(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """面指到不存在的頂點、數字欄寫了字：講白話擋下（修前是英文錯誤或伺服器出錯）。"""
    good = _sketchup_dae(tmp_path / "room.dae").read_text(encoding="utf-8")
    broken = {"index.dae": good.replace("<p>0 ", "<p>99999 ", 1), "word.dae": good.replace("<vcount>4 ", "<vcount>四 ", 1),
              "huge.dae": good.replace("<p>0 ", "<p>1e999 ", 1), "minus.dae": good.replace("<p>0 ", "<p>-1 ", 1),
              "offset.dae": good.replace('offset="0"', 'offset="-1"', 1)}
    for name, text in broken.items():
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(DaeRoomError, match="面資料壞了"):
            read_dae_room(path, settings.max_file_bytes, settings.weld_m)
