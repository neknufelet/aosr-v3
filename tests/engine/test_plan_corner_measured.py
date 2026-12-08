"""斜牆收實測阻抗表（#1446 第 1 條）：模型、接縫報告、結果頁實測段與命令列實測文字都收角名。

斜牆自己給的材料本來就借用六面的求值函式（``plan_corner_impedances``），實測表在那一路算得出來；#1445 先擋下是因為
接縫報告、結果頁實測段與命令列實測文字都只認六面牆名。這一支考卷守「拿掉擋之後三處都收得到角名」，以及
「沒挑時同側牆」在接縫報告裡不另外報一個角名。

材料求值走 JAX：同程式考卷照夾具的設定是單精度，這裡用 ``runtime.double_precision()`` 那一段開雙精度（不改全域）。
"""
from __future__ import annotations

import pytest

from aosr import runtime
from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.materials.construction_models import MeasuredImpedance
from aosr.physics import report_io, report_measured_text
from aosr.physics.report_plan import PlanCornerMaterial, RoomPlan
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES, pair
from tests.engine.test_measured_impedance import measured
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan

MOUNTED = {
    "kind": "mounted_on_wall",
    "layers": [{"kind": "porous", "material_class": "fibrous", "model": "komatsu",
                "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}],
    "wall": measured(),
}


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _cut(**corners: dict[str, object]) -> RoomPlan:
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT)
    if not corners:
        return plan
    return RoomPlan.model_validate(plan.model_dump(mode="json") | {"corner_materials": corners})


def _measured_corner_scheme() -> Scheme:
    return _with_plan(_scheme("wall-1"), _cut(back_left={"material": measured()}))


def _measured_side_wall_scheme() -> Scheme:
    """左側牆整面一區是實測表、後兩角都切了，斜牆沒自己給材質（照側牆）。"""
    data = _scheme("wall-1").model_dump(mode="json")
    walls = data["scene"].pop("impedance_pa_s_per_m_by_wall")
    data["scene"]["surface_zones_by_wall"] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in walls.items()}
    data["scene"]["surface_zones_by_wall"]["y0"] = [{"area": "whole_wall", "material": measured()}]
    data["scene"]["plan"] = _cut().model_dump(mode="json")
    return Scheme.model_validate(data)


def test_corner_material_accepts_a_measured_table_and_a_construction_on_one() -> None:
    """斜牆自己給的材料收實測表，也收貼在實測原牆上的構造。"""
    own = PlanCornerMaterial.model_validate({"material": measured()})
    assert isinstance(own.material, MeasuredImpedance)
    mounted = PlanCornerMaterial.model_validate({"material": MOUNTED})
    assert mounted.material.kind == "mounted_on_wall"
    assert PlanCornerMaterial.model_validate_json(own.model_dump_json()) == own


def test_report_output_carries_the_corner_seams(capabilities: CapabilityTable) -> None:
    """接縫報告收角名：整份結果的每一對都存著後左斜牆表格兩端的實測與底構造值。"""
    with runtime.double_precision():
        result = _run(_measured_corner_scheme(), capabilities)
    assert result.pairs
    for item in result.pairs:
        seams = item.report.measured_seams_by_wall
        assert seams is not None and set(seams) == {"back_left"}
        low, high = seams["back_left"]
        assert (low.frequency_hz, high.frequency_hz) == (100.0, 1000.0)
        assert low.measured.real_pa_s_m == 400.0 and high.measured.real_pa_s_m == 800.0
        assert low.base_assembly.real_pa_s_m != low.measured.real_pa_s_m


def test_unpicked_corner_on_a_measured_side_wall_reports_the_side_wall_only(
    capabilities: CapabilityTable,
) -> None:
    """沒挑時同側牆：斜牆照側牆那一面算，接縫報告只報側牆那一面，不另外報一個角名。"""
    with runtime.double_precision():
        result = _run(_measured_side_wall_scheme(), capabilities)
    for item in result.pairs:
        seams = item.report.measured_seams_by_wall
        assert seams is not None and set(seams) == {"y0"}


def test_result_page_shows_the_corner_measured_section(capabilities: CapabilityTable) -> None:
    """結果頁的實測段收角名：後左斜牆那一段有表頭與接縫列。"""
    from aosr.gui.measured_view import build_measured_view

    with runtime.double_precision():
        result = _run(_measured_corner_scheme(), capabilities)
    views = build_measured_view(result)
    assert views is not None and len(views) == 1
    view = views[0]
    assert view.wall_name == "左後斜牆"
    assert any("涵蓋 100–1000 Hz" in line for line in view.header_lines)
    assert {row[0] for row in view.rows} == {"100 Hz", "1000 Hz"}


def test_cli_measured_text_names_the_corner() -> None:
    """命令列的實測文字收角名：表頭與接縫小表都寫後左斜牆。"""
    inputs = report_io.load_input_document(pair(_measured_corner_scheme()), CAPABILITIES, DIRECTIVITY)
    with runtime.double_precision():
        sections = report_measured_text.measured_text(inputs)
    text = "\n".join(sections)
    assert "back_left：實測表涵蓋 100–1000 Hz" in text
    assert "back_left 接縫報告（差＝底構造減實測）" in text
    assert "100｜阻抗實部 Pa·s/m｜400｜" in text


def test_seam_helper_reports_every_named_table() -> None:
    """接縫求值這一支直接收「名字 → 實測表」，角名與牆名同一套算法。"""
    from aosr.physics.report_measured import table_seams

    with runtime.double_precision():
        seams = table_seams({"back_left": MeasuredImpedance.model_validate(measured())},
                            density_kg_m3=1.2, sound_speed_m_s=343.0)
    assert seams is not None and set(seams) == {"back_left"} and len(seams["back_left"]) == 2


def test_result_page_and_cli_stay_quiet_without_a_measured_corner(capabilities: CapabilityTable) -> None:
    """沒有實測斜牆時，結果頁與命令列不多出一段。"""
    from aosr.gui.measured_view import build_measured_view

    plain = _with_plan(_scheme("wall-1"), _cut())
    with runtime.double_precision():
        result = _run(plain, capabilities)
        assert build_measured_view(result) is None
        inputs = report_io.load_input_document(pair(plain), CAPABILITIES, DIRECTIVITY)
        assert report_measured_text.measured_text(inputs) == []


def test_stage_three_pins_a_measured_side_wall_onto_its_corner() -> None:
    """第三階段開跑前把側牆此刻的材質寫進斜牆：側牆是實測表也照寫（不再拒收）。"""
    from aosr.reporting.stage_three_plan import pinned_corner_materials

    with runtime.double_precision():
        pinned = pinned_corner_materials(_measured_side_wall_scheme(), capabilities=CAPABILITIES,
                                         directivity=DIRECTIVITY)
    assert pinned.scene.plan is not None and pinned.scene.plan.corner_materials is not None
    corners = pinned.scene.plan.corner_materials
    assert sorted(corners) == ["back_left", "back_right"]
    assert isinstance(corners["back_left"].material, MeasuredImpedance)
    fixed = _scheme("wall-1").scene.impedance_pa_s_per_m_by_wall
    assert fixed is not None
    assert corners["back_right"].material.model_dump(mode="json") == {
        "kind": "constant_impedance", "impedance_pa_s_m": fixed["yL"]}
