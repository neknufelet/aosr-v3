"""01 的空房斜牆材質與 03 的固定斜牆輸入、側牆候選。"""
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._input_step import in_step, show_setup_tab, show_step
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_gradient_jobs import _jobs
from tests.engine.test_gui_initial_materials_corners_browser import HARD_SURFACE_LABEL, _mount, _row, _zero_plan
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone

Doc = dict[str, object]
SAVED_TREATMENT = _mount({"kind": "constant_impedance", "impedance_pa_s_m": 12000.0})


def _cut_room_with_saved_treatment() -> Doc:
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    cut = {"along_end_m": 1.0, "along_side_m": 1.0}
    plan = _zero_plan({"front_left": {"material": SAVED_TREATMENT}})
    scene["plan"] = plan | {"front_left": cut, "front_right": cut}
    return document


def test_slanted_original_material_choices_match_side_wall(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        side = _row(page, "y0")
        corner = _row(page, "front_left")
        expect(corner.locator(".initial-now")).to_have_text(side.locator(".initial-now").inner_text())
        expect(corner).to_contain_text("同側牆")

        choices = in_step(page, "#initial-materials .initial-pick button")
        side.click()
        side_labels = choices.all_text_contents()
        assert HARD_SURFACE_LABEL in side_labels
        assert "固定阻抗" in side_labels
        corner.click()
        corner_labels = choices.all_text_contents()
        assert "48K 玻璃棉 50 mm 貼牆" not in corner_labels
        assert corner_labels == side_labels
        _assert_quiet(watched)


def test_03_side_wall_picker_keeps_absorption_candidates_in_a_cut_room(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _cut_room_with_saved_treatment())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_step(page, "03", zones=True)
        _click_zone(page, "y0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        expect(page.locator("#zone-panel-row-glass_wool_48k")).to_be_visible()
        page.locator("#zone-panel-picker-search").fill("Typ 9")
        panel = page.locator("#zone-material-fixed #zone-panel-pick-slotted_wood_typ9_absorber40_gap98")
        expect(panel).to_be_visible()
        expect(panel).to_be_enabled()
        _assert_quiet(watched)


def test_03_start_freezes_the_saved_slanted_wall_treatment(tmp_path: Path) -> None:
    document = _cut_room_with_saved_treatment()
    path = _write(tmp_path, document)
    design = DesignSettings(scheme_id=ROOM, zones={"y0": {"whole_wall": ZoneDesign(mode="search")}})
    write_design(tmp_path, design, Scheme.model_validate(document))
    # 開跑凍結的快照就是這一份字（``gradient_direct`` 原樣寫進 scheme.json）。直解這一版還不收斜牆的房，從讀方案那一支考；
    # 舊流程真的開跑再讀快照的原題在 test_gui_gradient_start_slanted.py。
    frozen = Scheme.model_validate_json(_jobs(tmp_path, FakeLauncher()).inputs(ROOM)[0])
    assert frozen.scene.plan is not None and frozen.scene.plan.corner_materials is not None
    assert frozen.scene.plan.corner_materials["front_left"].material.model_dump(mode="json") == SAVED_TREATMENT
    assert Scheme.model_validate_json(path.read_text(encoding="utf-8")) == Scheme.model_validate(document)
