"""舊流程開跑時凍結方案快照：斜牆存著的做法照原樣留在快照裡（#2208 前在 test_gui_slanted_original_materials_browser，題目原文不動）。"""
from __future__ import annotations

from pathlib import Path

from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_jobs import _jobs, _place_surrogate
from tests.engine.test_gui_input_room_section_browser import ROOM, _write
from tests.engine.test_gui_slanted_original_materials_browser import SAVED_TREATMENT, _cut_room_with_saved_treatment


def test_03_start_freezes_the_saved_slanted_wall_treatment(tmp_path: Path) -> None:
    document = _cut_room_with_saved_treatment()
    path = _write(tmp_path, document)
    design = DesignSettings(scheme_id=ROOM, zones={"y0": {"whole_wall": ZoneDesign(mode="search")}})
    write_design(tmp_path, design, Scheme.model_validate(document))
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    _, snapshot, _ = jobs.inputs(ROOM)
    _place_surrogate(tmp_path, snapshot)

    view = jobs.start(ROOM, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    frozen = Scheme.model_validate_json(
        (tmp_path / "gradient" / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert frozen.scene.plan is not None and frozen.scene.plan.corner_materials is not None
    assert frozen.scene.plan.corner_materials["front_left"].material.model_dump(mode="json") == SAVED_TREATMENT
    assert Scheme.model_validate_json(path.read_text(encoding="utf-8")) == Scheme.model_validate(document)
