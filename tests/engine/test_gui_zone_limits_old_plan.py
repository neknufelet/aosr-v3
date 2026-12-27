"""分區上限在舊流程的開跑預覽與建替身入口（#1111）：考的是舊的回應格式與舊網址，整支跑在舊程式樹（#2208）。新預覽的同一組拒收在 test_gui_zone_limits.py。"""
import json
from pathlib import Path
from typing import cast

import httpx
import pytest
from starlette.testclient import TestClient

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.gui.app import GuiSettings, create_app
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import real_server
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_zone_limits import (
    PRESET,
    Doc,
    _cut,
    _design,
    _picked,
    _scheme,
    _zones,
)


def test_the_search_page_preview_refuses_a_saved_design_with_red_zones(tmp_path: Path) -> None:
    """存好的方案裡固定區貼太深：搜尋頁要開跑參數那一步就被擋（400、原文照講），不必等按開跑。"""
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    (tmp_path / "schemes" / "room109.json").write_text(_scheme(_cut()).model_dump_json(), encoding="utf-8")
    design = _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    client = TestClient(create_app(settings), base_url="http://127.0.0.1")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 400 and "有超過限制的區" in response.json()["error"]
    (tmp_path / "designs" / "room109.json").write_text(_design(wall_max_depth_m={"x0": 0.2}, zones={"x0": {"auto1": {"mode": "search"}}})
                                                     .model_dump_json(), encoding="utf-8")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 200, response.text
    assert response.json()["plan"]["max_depths"] == {"x0@auto1": 0.2}
    assert response.json()["plan"]["depth_sources"] == {"x0@auto1": "wall"}


def test_building_a_surrogate_refuses_red_designs_too(tmp_path: Path) -> None:
    """建替身也走開跑同一份計畫：有紅照講、400，不是 500。"""
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    scheme = _scheme(_cut())
    scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    design = _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/gradient/schemes/room109/surrogate/plan", json={})
    assert response.status_code == 400 and "有超過限制的區" in response.json()["error"]


def test_the_real_entry_refuses_to_plan_a_search_over_an_uncomputable_fixed_material(tmp_path: Path) -> None:
    """頁面上物理拒算是紅：伺服器開跑那一步也擋（同一把，帶可信範圍）；在範圍內的照常回計畫。"""
    document = _cut(PRESET)
    z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
    cast(list[dict[str, object]], cast(Doc, z1["material"])["layers"])[0]["flow_resistivity_pa_s_m2"] = 3000.0
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    scheme = _scheme(document)    # 建替身要方案有低頻軸
    scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    design = _design(zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    with real_server(tmp_path) as base, httpx.Client(trust_env=False, timeout=60) as client:
        for path in ("plan", "surrogate/plan"):
            response = client.post(f"{base}/api/gradient/schemes/room109/{path}", json={})
            assert response.status_code == 400, (path, response.text)
            assert "前牆「z1」" in response.json()["error"] and "算不出吸音曲線" in response.json()["error"], path
        (tmp_path / "schemes" / "room109.json").write_text(_scheme(_cut(PRESET)).model_dump_json(), encoding="utf-8")
        # 在範圍內就過了限制這一關（考卷行程連不上使用者的服務匯流排，下一步查「現在有沒有一跑在算」會回 503，那不是這一段的事）
        again = client.post(f"{base}/api/gradient/schemes/room109/plan", json={})
        assert "有超過限制的區" not in again.text and "算不出吸音曲線" not in again.text, again.text


def test_the_page_and_the_search_preview_judge_picks_from_the_web_library(tmp_path: Path) -> None:
    """抓網頁的限制檢查與開跑預覽沒拿網頁那份材料庫認固定區選了什麼（頁面不紅、存好的方案照樣開得了搜尋）。"""
    from tests.engine.test_material_gradient_allowed import _measured

    table = _measured(imaginary=False)
    (tmp_path / "materials.json").write_text(library.dump_user_library((table,)), encoding="utf-8")
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    document = _picked(table)
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}, "auto1": {"mode": "search"}}})
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    body = client.post("/api/zone-limits", json={"scheme": document, "design": design.model_dump(mode="json")}).json()
    assert body["red"] == 1 and body["refusals"][0].startswith("A-1：實測吸音板（自填）：不可用——總深 0.05 公尺")
    (tmp_path / "schemes" / "room109.json").write_text(_scheme(document).model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 400 and "前牆「z1」：實測吸音板（自填）：不可用" in response.json()["error"]


def test_preview_refuses_an_unexpected_original_wall_conversion_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui import gradient_jobs
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    def refuse(scheme: Scheme, **_: object) -> None:
        raise ValueError("自編原牆換算失敗\n後續細節")

    monkeypatch.setattr(gradient_jobs, "comparison_walls", refuse)
    entry = construction("rigid")
    current = _cut(None)
    zone = next(item for item in _zones(current)["x0"] if item["id"] == "z1")
    zone["material"] = {"kind": "assembly", "backing": "rigid", "layers": entry["layers"]}
    design = _design(original_scheme_id="before", zones={"x0": {
        "z1": {"mode": "fixed", "max_depth_m": 0.05}, "auto1": {"mode": "search"}}})
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        schemes = tmp_path / "schemes"
        (schemes / "before.json").write_text(json.dumps(room109_document("before")))
        (schemes / "room109.json").write_text(_scheme(current).model_dump_json())
        (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json())
        assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
        response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert (response.status_code, response.json().get("error")) == (400, "自編原牆換算失敗\n後續細節")
