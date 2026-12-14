"""03 的圖和拒絕句用同一組面字母與分塊號。"""
from copy import deepcopy
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_limits import zone_limit_routes
from aosr.reporting.scheme import Scheme
from tests.engine._input_step import in_step, show_step
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_3d_browser import _cut_floor_schemes
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_limits import _zones
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_range_browser import WOOL, _design, _prepare


def test_rectangular_elevation_and_size_table_identify_every_face_and_block(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        for wall, letter in {"yL": "A", "xL": "B", "y0": "C", "x0": "D", "floor": "E", "ceiling": "F"}.items():
            tab = in_step(page, f"#elevation-wall-{wall}")
            expect(tab).to_contain_text(letter, timeout=2000)
            tab.click()
            badges = page.locator("#elevation .zone-number")
            assert any(text.partition("（")[0] == f"{letter}-1" for text in badges.all_text_contents())
            table = page.locator(f"#zoned-list-{wall}")
            assert f"{letter}-1" in (table.text_content() or "")
            assert not any(word in (table.text_content() or "") for word in ("那塊", "（第 ", "z1", " cm"))
        in_step(page, "#elevation-wall-xL").click()
        expect(page.locator("#wall-zone-name-xL-door")).to_have_text("B-2（門）")


def test_cut_corner_has_its_own_letter_in_3d_and_elevation(tmp_path: Path, browser: Browser) -> None:
    treated, _ = _cut_floor_schemes()
    assert isinstance(treated, Scheme)
    _write(tmp_path, treated.model_dump(mode="json"))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, treated.scheme_id)
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()
        page.locator("#zone-3d-near").click()
        page.locator("#zone-3d-ceiling").click()
        picture = page.locator("#zone-3d")
        for wall, letter in {"x0": "A", "yL": "B", "xL": "C", "back_left": "D", "y0": "E", "floor": "F", "ceiling": "G"}.items():
            expect(picture.locator(f"g[data-wall={wall}] .zv3-block").first).to_have_text(f"{letter}-1", timeout=2000)
        page.locator("#zone-3d-plan").click()
        expect(picture.locator("text[data-face=back_left]")).to_have_text("D左後斜牆")
        expect(picture.locator("g[data-wall=floor] .zv3-block").first).to_have_text("F-1")
        page.locator("#zone-3d-side").click()
        expect(page.locator("#zone-face-map [data-wall=yL] .zv-badge").first).to_have_text("B-1")
        tab = in_step(page, "#elevation-wall-back_left")
        tab.click()
        expect(page.locator("#elevation .zone-number")).to_have_text("D-1")


def test_zone_limits_reply_names_the_block_without_exposing_its_id(tmp_path: Path, browser: Browser) -> None:
    design = _design({"z3": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.08, 0.15]}}})
    cast(dict[str, dict[str, dict[str, object]]], design["zones"])["yL"]["z3"]["max_depth_m"] = 0.12
    _prepare(tmp_path, design)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        reply = watched.page.request.post(f"{base}/api/zone-limits", data={"scheme": ZONE_NAMING_SCHEME, "design": design})
        assert reply.ok
        refusal = next(text for text in reply.json()["refusals"] if "最淺排法 130 mm" in text)
        assert refusal.startswith("A-3："), refusal
        assert "z3" not in refusal and " cm" not in refusal


def test_declared_front_controls_the_side_view_and_its_accessible_name(tmp_path: Path, browser: Browser) -> None:
    cut, _ = _cut_floor_schemes()
    assert isinstance(cut, Scheme)
    document = deepcopy(ZONE_NAMING_SCHEME)
    assert cut.scene.plan is not None
    plan = cut.scene.plan.model_dump(mode="json")
    plan["corner_materials"] = {"back_left": {"material": _zones(document)["x0"][0]["material"]}}
    cast(dict[str, object], document["scene"])["plan"] = plan
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        show_step(page, "03", zones=True)
        expect(page.locator("#zone-tab-x0")).to_have_text("A 前牆")
        expect(page.locator("#zone-tab-yL")).to_have_text("B 右牆")
        page.locator("#zone-tab-all").click()
        page.locator("#zone-3d-side").click()
        face = page.locator("#zone-face-map")
        expect(face).to_have_attribute("aria-label", "右牆正視")
        expect(face.locator("[data-face=yL] .zv-badge").first).to_have_text("B-1")
        expect(page.locator("#zone-tab-yL")).to_have_attribute("aria-pressed", "true")


def test_moved_design_settings_use_the_current_block_name(tmp_path: Path, browser: Browser) -> None:
    document = deepcopy(ZONE_NAMING_SCHEME)
    settings = DesignSettings.model_validate({"scheme_id": SAMPLE, "zones": {"yL": {"z1": {"mode": "search"}}}})
    write_design(tmp_path, settings, Scheme.model_validate(document))
    wall = _zones(document)["yL"]
    first, second = (next(item for item in wall if item["id"] == key) for key in ("z1", "z2"))
    first["id"], second["id"] = second["id"], first["id"]
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        show_step(page, "03", zones=True)
        notice = page.locator("#zone-page .notice").filter(has_text="是在牆上另一個位置存的")
        expect(notice).to_contain_text("設計設定的 A-2 是在牆上另一個位置存的")
        expect(notice).not_to_contain_text("z1")


def test_limits_names_both_overlapping_blocks_in_the_refusal_and_the_tooltip_data() -> None:
    document = deepcopy(ZONE_NAMING_SCHEME)
    scene = cast(dict[str, object], document["scene"])
    front = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])["yL"]
    first, second = (next(item for item in front if item.get("id") == name) for name in ("z1", "z3"))
    second.update(u_m=first["u_m"], v_m=first["v_m"])
    with TestClient(Starlette(routes=zone_limit_routes(None))) as client:
        response = client.post("/api/zone-limits", json={"scheme": document})
    assert response.status_code == 200
    reply = response.json()
    assert [line for line in reply["refusals"] if "重疊" in line] == ["A-1：跟 A-2 重疊", "A-2：跟 A-1 重疊"]
    assert [line["text"] for line in reply["zones"]["yL"]["z1"] if line["code"] == "overlap"] == ["跟 A-2 重疊"]
