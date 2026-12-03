"""分區限制檢查（``/api/zone-limits``）遇到極端數字與數字寫法（#1468 補審 #1285 第 5、7、8 條）。

材料、方案、阻抗值都是考卷自己編的；房間用 109 號房的長寬高（``_cut``）。"""
from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from tests.engine._construction_cases import construction
from tests.engine.test_gui_zone_limits import Doc, _cut, _lines, _zones

HUGE_AIR = [{"kind": "air", "thickness_m": 1e308}, {"kind": "air", "thickness_m": 1e308}]


def _with_z1(material: Doc) -> Doc:
    document = _cut(None)
    next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")["material"] = material
    return document


def _limits(tmp_path: Path, document: Doc, design: Doc, *entries: Doc) -> Doc:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        for entry in entries:
            assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
        response = client.post("/api/zone-limits", json={"scheme": document, "design": design})
    assert response.status_code == 200, response.text
    return response.json()


def test_layer_total_that_overflows_is_refused_as_too_deep_not_a_server_error(tmp_path: Path) -> None:
    """抓加總溢位回 500（補審 #1285 第 7 條）：每一層都是有限的 1e308 公尺，加起來超過浮點能表示的範圍。
    有舊選料紀錄的裸構造（紀錄那一筆已不在材料庫）、與貼在原牆上的同兩層，都要回一般的「超過深度上限」紅字，句子不露英文字。"""
    design = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": "gone_panel"}}}}
    bare = _with_z1({"kind": "assembly", "layers": HUGE_AIR, "backing": "rigid"})
    mounted = _cut(None)
    z1 = next(zone for zone in _zones(mounted)["x0"] if zone["id"] == "z1")
    z1["material"] = {"kind": "mounted_on_wall", "layers": HUGE_AIR, "wall": z1["material"]}
    plain = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}}}
    for document, settings in ((bare, design), (mounted, plain)):
        page = _limits(tmp_path, document, settings, construction("rigid", id="other_panel"))
        red = [line for line in _lines(page, "x0", "z1") if line["level"] == "red"]
        assert [line["code"] for line in red] == ["depth_over"], page
        assert "inf" not in red[0]["text"] and "nan" not in red[0]["text"]
