"""分區限制檢查（``/api/zone-limits``）遇到極端數字與數字寫法（#1468 補審 #1285 第 5、7、8 條），與比出換過、卻沒有選料代號的
固定阻抗、實測表那一區（#1468 分區線審查 L2）。

材料、方案、阻抗值都是考卷自己編的；房間用 109 號房的長寬高（``_cut``）。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_zone_limits import Doc, _cut, _lines, _scheme, _zones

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
    return cast(Doc, response.json())


def test_layer_total_that_overflows_is_refused_as_too_deep_not_a_server_error(tmp_path: Path) -> None:
    """抓加總溢位回 500（補審 #1285 第 7 條）：每一層都是有限的 1e308 公尺，加起來超過浮點能表示的範圍。
    有舊選料紀錄的裸構造（紀錄那一筆已不在材料庫）、與貼在原牆上的同兩層，都要回一般的「超過深度上限」紅字，句子不露英文字。"""
    design: Doc = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": "gone_panel"}}}}
    bare = _with_z1({"kind": "assembly", "layers": HUGE_AIR, "backing": "rigid"})
    mounted = _cut(None)
    z1 = next(zone for zone in _zones(mounted)["x0"] if zone["id"] == "z1")
    z1["material"] = {"kind": "mounted_on_wall", "layers": HUGE_AIR, "wall": z1["material"]}
    plain: Doc = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}}}
    for document, settings in ((bare, design), (mounted, plain)):
        page = _limits(tmp_path, document, settings, construction("rigid", id="other_panel"))
        red = [line for line in _lines(page, "x0", "z1") if line["level"] == "red"]
        assert [line["code"] for line in red] == ["depth_over"], page
        assert "inf" not in red[0]["text"] and "nan" not in red[0]["text"]


def test_six_number_impedance_written_as_text_is_read_like_the_saved_scheme(tmp_path: Path) -> None:
    """抓草稿與存檔判準不一（補審 #1285 第 5 條）：六面阻抗那一格寫成 JSON 字串 ``"2451"``，正式方案驗證收成 2451.0；
    分區限制檢查也要照同一把讀，跟寫數字 ``2451.0`` 的那一份回同一個判決（原牆就是 2451.0、有舊選料紀錄）。"""
    original = json.loads(_scheme(room109_document("original")).model_dump_json())
    original["scene"]["impedance_pa_s_per_m_by_wall"]["x0"] = 2451.0
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "original.json").write_text(json.dumps(original))
    design: Doc = {"scheme_id": "room109", "original_scheme_id": "original",
              "zones": {"x0": {"whole_wall": {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": "old_panel"}}}}
    replies = []
    for written in (2451.0, "2451"):
        current = deepcopy(original) | {"scheme_id": "room109"}
        current["scene"]["impedance_pa_s_per_m_by_wall"]["x0"] = written
        assert Scheme.model_validate(current).scene.impedance_pa_s_per_m_by_wall == original["scene"]["impedance_pa_s_per_m_by_wall"]
        replies.append(_limits(tmp_path, current, design))
    number, text = replies
    assert number["red"] == 0, number
    assert text == number


def test_too_deep_sentence_never_shows_the_depth_and_the_cap_as_the_same_number(tmp_path: Path) -> None:
    """抓顯示位數不足（補審 #1285 第 8 條）：已存總深 1.000002 公尺、上限 1 公尺，判決是超過，句子卻寫「總深 1 公尺，
    超過深度上限 1 公尺」。兩個數字照 ``:g`` 寫出來一樣時，總深要多寫幾位，看得出差多少。"""
    layers = [{"kind": "air", "thickness_m": 0.5}, {"kind": "air", "thickness_m": 0.500002}]
    design: Doc = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 1.0, "picked_entry": "gone_panel"}}}}
    bare = _with_z1({"kind": "assembly", "layers": layers, "backing": "rigid"})
    mounted = _cut(None)
    z1 = next(zone for zone in _zones(mounted)["x0"] if zone["id"] == "z1")
    z1["material"] = {"kind": "mounted_on_wall", "layers": layers, "wall": z1["material"]}
    plain: Doc = {"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 1.0}}}}
    for document, settings in ((bare, design), (mounted, plain)):
        page = _limits(tmp_path, document, settings, construction("rigid", id="other_panel"))
        red = [line for line in _lines(page, "x0", "z1") if line["level"] == "red"]
        assert [line["code"] for line in red] == ["depth_over"], page
        assert "總深 1.000002 公尺" in red[0]["text"] and "上限 1 公尺" in red[0]["text"], red[0]["text"]


def test_fixed_impedance_refusal_names_the_unreadable_original_first(tmp_path: Path) -> None:
    """抓第一步做不到（補審 #1285 第 6 條）：固定阻抗區有舊選料紀錄、指的原方案 ``before`` 已經不在，拒收句只叫人「重選一筆材料」；
    照做時換材料那一支先讀原方案、回 404，才說要先處理原方案。拒收句要帶原方案讀不進來的原因，並先叫人處理「原方案」。"""
    from aosr.gui.zone_construction import OriginalProblem
    from tests.engine._fake_launcher import FakeLauncher
    from tests.engine._gradient_gui_cases import _jobs

    document = _with_z1({"kind": "constant_impedance", "impedance_pa_s_m": 2451.0})
    design: Doc = {"scheme_id": "room109", "original_scheme_id": "before",
              "zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": "old_panel"}}}}
    page = _limits(tmp_path, document, design)
    problem = _jobs(tmp_path, FakeLauncher())._read_original("before")
    assert isinstance(problem, OriginalProblem)
    reason = problem.reason
    red = [line for line in _lines(page, "x0", "z1") if line["level"] == "red"]
    assert [line["code"] for line in red] == ["depth_unknown"], page
    assert reason in red[0]["text"] and "「原方案」" in red[0]["text"], red[0]["text"]
    assert red[0]["text"].index("「原方案」") < red[0]["text"].index("重選一筆材料")


@pytest.mark.parametrize("kind", ["constant_impedance", "measured_impedance"])
def test_a_changed_zone_that_is_not_an_assembly_still_reports_its_change(kind: str) -> None:
    """抓只修一半（#1468 分區線審查 L2）：固定區換成固定阻抗或實測表（正常選不記選料代號），材料庫那一筆已刪，靠原方案比出
    換過。修前這條提早回的路不記判決，畫面沒有判決、又不是貼在原牆上，就寫「沒貼東西（…原樣）」。要跟組合件那條路一樣回
    「換過、代號留空」。"""
    from dataclasses import replace

    from aosr.gui.zone_construction import comparison_walls
    from aosr.gui.zone_limits import zone_limits
    from tests.engine.test_gui_zone_limits import _design, _library_targets, _picked
    from tests.engine._library_entry_cases import _measured
    from tests.engine._library_entry_cases import _fixed

    current = _picked(_fixed() if kind == "constant_impedance" else _measured(imaginary=False))
    walls = comparison_walls(_scheme(_cut(None)))
    targets = replace(_library_targets(), read_original=lambda _: walls)
    design = _design(zones={"x0": {"z1": {"mode": "fixed"}}}, original_scheme_id="original")
    assert cast(Doc, next(zone for zone in _zones(current)["x0"] if zone["id"] == "z1")["material"])["kind"] == kind
    result = zone_limits(current, design.model_dump(), depth_targets=lambda: targets)
    picked = cast(dict[str, dict[str, object]], result.get("picked_constructions", {}))
    assert picked.get("x0", {}).get("z1") == {"state": "picked", "id": None, "label": None}, result
