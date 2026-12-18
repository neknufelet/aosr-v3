"""#2000：有限元素分片身分 fem-v1 的閉包不收家具、板邊反射與路徑表一族。

以前 ``fem_slices → validation → furniture_layout → furniture_paths`` 與 ``report_io → report_path_output／room_paths``
兩條匯入鏈把家具反射與幾何路徑表拉進 fem-v1：只改家具反射、板邊或路徑表，存下的低頻分片就全部作廢。
家具擺放關（直達被擋、喇叭高度）仍在求解前擋，只是由呼叫端把檢查交進分片入口，順序與訊息照舊。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.reporting.fem_identity import FEM_ENTRY_MODULE
from aosr.reporting.import_closure import scan_import_closure
from aosr.reporting.scheme import Scheme, SpeakerCabinet, SpeakerSetup
from aosr.reporting.validation import SchemeValidationError, furniture_problems
from tests.engine.test_physics_identity import _copy, _module_path, _parts, _root

# 只屬於家具反射、板邊、幾何路徑與路徑表輸出的模組；任何一支回到閉包，改它就會連累已存的低頻分片。
LEFT_OUT = (
    "aosr.geometry.furniture",
    "aosr.physics.amplitude",
    "aosr.physics.compare",
    "aosr.physics.finite_reflector",
    "aosr.physics.fresnel_edge",
    "aosr.physics.furniture_paths",
    "aosr.physics.receivers",
    "aosr.physics.report_io",
    "aosr.physics.report_path_output",
    "aosr.physics.room_path_output",
    "aosr.physics.room_paths",
    "aosr.physics.source_directivity",
    "aosr.physics.totals",
    "aosr.physics.wall_reflections",
    "aosr.reporting.furniture_layout",
)

# 求解、網格、阻抗與輸入關：少了任何一支，改它就不會換 fem-v1，舊分片會被誤用。
KEPT = (
    "aosr.config.fem_lane",
    "aosr.geometry.room_shell_mesh",
    "aosr.geometry.shoebox_mesh",
    "aosr.materials.construction",
    "aosr.materials.transfer_matrix",
    "aosr.physics.fem_batch",
    "aosr.physics.fem_helmholtz",
    "aosr.physics.fem_shell",
    "aosr.physics.fem_sweep",
    "aosr.physics.plan_corner_impedances",
    "aosr.physics.report_plan",
    "aosr.physics.report_surfaces",
    "aosr.physics.wall_surfaces",
    "aosr.reporting.scheme",
)


def test_fem_closure_keeps_the_input_gate_it_solves_from() -> None:
    """分片求解吃的逐對輸入由輸入關攤出（固定阻抗唯一的出生地）：輸入關與方案關的程式改了要換 fem-v1。"""
    modules = set(scan_import_closure(_root(), FEM_ENTRY_MODULE)[0].modules)
    assert {"aosr.physics.report_input", "aosr.reporting.scheme_inputs"} <= modules


def test_fem_closure_leaves_out_furniture_and_path_tables() -> None:
    modules = set(scan_import_closure(_root(), FEM_ENTRY_MODULE)[0].modules)
    assert sorted(modules.intersection(LEFT_OUT)) == []
    assert sorted(set(KEPT) - modules) == []


@pytest.mark.parametrize("module", (
    "aosr.geometry.furniture", "aosr.physics.finite_reflector", "aosr.physics.fresnel_edge",
    "aosr.physics.furniture_paths", "aosr.physics.report_path_output", "aosr.reporting.furniture_layout",
    "aosr.physics.room_paths",
))
def test_furniture_or_path_table_change_flips_physics_but_not_fem_identity(tmp_path: Path, module: str) -> None:
    """改家具、板邊或路徑表的程式：物理身分換（證明改動真的被看見），有限元素身分不換，存下的分片照樣沿用。"""
    from aosr.reporting.fem_identity import fem_identity
    root = _copy(tmp_path)
    physics, fem = _parts(root).identity, fem_identity(package_root=root)
    path = _module_path(root, module)
    path.write_text(path.read_text(encoding="utf-8") + "\n_PROBE = 0\n", encoding="utf-8")
    assert _parts(root).identity != physics
    assert fem_identity(package_root=root) == fem


def test_stage_one_still_refuses_wrong_speaker_height_before_solving(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一階段（直接叫分片入口）照舊在求解前擋落地喇叭高度不符；問題與方案關逐條相同。"""
    from aosr.reporting import fem_slices
    from aosr.reporting.stage_one_result import run_stage_one
    from tests.engine import _stage_one_cases as cases

    def no_solve(*args: object, **kwargs: object) -> object:
        pytest.fail("喇叭高度不符應在有限元素求解前擋下")

    monkeypatch.setattr(fem_slices, "solve_fem_energies_many", no_solve)
    item = cases.scheme()
    height = next(iter(item.speakers.values())).z
    setup = SpeakerSetup(kind="floorstanding", mount="floor", representative=False, cabinet=SpeakerCabinet(
        width_m=.2, depth_m=.3, height_m=height + .5, acoustic_center_behind_front_m=.1,
        acoustic_center_above_bottom_m=height + .25))
    item = item.model_copy(update={"speaker_setup": setup})
    expected = furniture_problems(item)
    assert expected and all(problem.path.endswith(".z") for problem in expected)
    with pytest.raises(SchemeValidationError) as caught:
        run_stage_one(item, **cases.run_kwargs())
    assert caught.value.problems == expected


@pytest.mark.parametrize("case", ("main", "side", "both", "two_block", "outside", "facing"))
def test_fem_entry_with_the_scheme_gate_matches_scheme_validation(case: str) -> None:
    """分片入口拿到方案關的家具檢查，擋下的問題與 ``checked_inputs`` 逐條相同（手寫答案表）。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.reporting.fem_slices import _checked_fem_inputs
    from aosr.reporting.validation import furniture_gate
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine.test_scheme_furniture import VALIDATION_CASES, _validation_document

    expected = next(answer for name, answer in VALIDATION_CASES if name == case)
    with pytest.raises(SchemeValidationError) as caught:
        _checked_fem_inputs(Scheme.model_validate(_validation_document(case)),
                            capabilities=load_capabilities(config_path("capabilities.toml")),
                            directivity=DIRECTIVITY, furniture_gate=furniture_gate)
    assert tuple((problem.path, problem.message) for problem in caught.value.problems) == expected
