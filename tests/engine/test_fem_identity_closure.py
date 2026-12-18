"""#2000：有限元素分片身分 fem-v1 的閉包不收家具、板邊反射與路徑表一族；公開分片入口的家具關換不掉。

以前 ``fem_slices → validation → furniture_layout → furniture_paths`` 與 ``report_io → report_path_output／room_paths``
兩條匯入鏈把家具反射與幾何路徑表拉進 fem-v1：只改家具反射、板邊或路徑表，存下的低頻分片就全部作廢。
現在 fem-v1 從低頻核心 ``_fem_slices_core`` 算起；公開入口 ``fem_slices`` 只是門面，固定先跑方案的家具關
（``validation.furniture_gate``），簽名跟以前一樣，呼叫端換不掉也省不了（PR #2006 第 1 輪審查的反例）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.reporting import _fem_slices_core, fem_slices
from aosr.reporting.fem_identity import FEM_ENTRY_MODULE
from aosr.reporting.import_closure import scan_import_closure
from aosr.reporting.scheme import Scheme, SpeakerCabinet, SpeakerSetup
from aosr.reporting.validation import SchemeValidationError, checked_inputs, furniture_problems
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_physics_identity import _copy, _module_path, _parts, _root

# 只屬於家具反射、板邊、幾何路徑與路徑表輸出的模組，加上帶家具關的公開門面與方案關；任何一支回到閉包，
# 改它就會連累已存的低頻分片。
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
    "aosr.reporting.fem_slices",
    "aosr.reporting.furniture_layout",
    "aosr.reporting.validation",
)

# 求解、網格、阻抗、鑰匙與輸入關：少了任何一支，改它就不會換 fem-v1，舊分片會被誤用。
KEPT = (
    "aosr.config.fem_lane",
    "aosr.geometry.room_shell_mesh",
    "aosr.geometry.shoebox_mesh",
    "aosr.materials.construction",
    "aosr.materials.transfer_matrix",
    "aosr.physics.fem_batch",
    "aosr.physics.fem_full_pattern",
    "aosr.physics.fem_helmholtz",
    "aosr.physics.fem_shell",
    "aosr.physics.fem_sweep",
    "aosr.physics.fem_sweep_systems",
    "aosr.physics.plan_corner_impedances",
    "aosr.physics.report_input",
    "aosr.physics.report_plan",
    "aosr.physics.report_surfaces",
    "aosr.physics.wall_surfaces",
    "aosr.reporting._fem_slices_core",
    "aosr.reporting.scheme",
    "aosr.reporting.scheme_inputs",
)


def _closure() -> tuple[str, ...]:
    return scan_import_closure(_root(), FEM_ENTRY_MODULE)[0].modules


def test_fem_closure_leaves_out_furniture_and_path_tables() -> None:
    modules = set(_closure())
    assert sorted(modules.intersection(LEFT_OUT)) == []
    assert sorted(set(KEPT) - modules) == []


@pytest.mark.parametrize("module", (
    "aosr.geometry.furniture", "aosr.physics.finite_reflector", "aosr.physics.fresnel_edge",
    "aosr.physics.furniture_paths", "aosr.physics.report_path_output", "aosr.reporting.furniture_layout",
    "aosr.physics.room_paths", "aosr.reporting.fem_slices", "aosr.reporting.validation",
))
def test_furniture_or_path_table_change_flips_physics_but_not_fem_identity(tmp_path: Path, module: str) -> None:
    """改家具、板邊、路徑表、方案的家具關或分片門面：物理身分換（證明改動真的被看見），有限元素身分不換。"""
    from aosr.reporting.fem_identity import fem_identity
    root = _copy(tmp_path)
    physics, fem = _parts(root).identity, fem_identity(package_root=root)
    path = _module_path(root, module)
    path.write_text(path.read_text(encoding="utf-8") + "\n_PROBE = 0\n", encoding="utf-8")
    assert _parts(root).identity != physics
    assert fem_identity(package_root=root) == fem


def test_every_module_in_the_fem_closure_flips_fem_identity(tmp_path: Path) -> None:
    """閉包裡每一支（求解、網格、阻抗、鑰匙、輸入關）改一行都要換 fem-v1，沒有哪一支被收了卻量不到。"""
    from aosr.reporting.fem_identity import fem_identity
    root = _copy(tmp_path)
    fem = fem_identity(package_root=root)
    unchanged = []
    for module in _closure():
        path = _module_path(root, module)
        if not path.is_file():
            path = path.with_suffix("") / "__init__.py"
        original = path.read_bytes()
        path.write_bytes(original + b"\n_PROBE = 0\n")
        if fem_identity(package_root=root) == fem:
            unchanged.append(module)
        path.write_bytes(original)
    assert fem_identity(package_root=root) == fem
    assert unchanged == []


def _floor_height_mismatch() -> Scheme:
    """第一階段樣本改成落地喇叭、聲學中心比喇叭座標高 0.25 m：家具關擋「喇叭高度跟擺法推出值不同」。"""
    from tests.engine import _stage_one_cases as cases
    item = cases.scheme()
    height = next(iter(item.speakers.values())).z
    setup = SpeakerSetup(kind="floorstanding", mount="floor", representative=False, cabinet=SpeakerCabinet(
        width_m=.2, depth_m=.3, height_m=height + .5, acoustic_center_behind_front_m=.1,
        acoustic_center_above_bottom_m=height + .25))
    return item.model_copy(update={"speaker_setup": setup})


def _invalid(case: str) -> Scheme:
    from tests.engine.test_scheme_furniture import _validation_document
    if case == "height":
        return _floor_height_mismatch()
    return Scheme.model_validate(_validation_document({"outside": "outside", "blocked": "main"}[case]))


def _no_solve(*args: object, **kwargs: object) -> object:
    pytest.fail("家具關應在有限元素求解前擋下")


def test_stage_one_still_refuses_wrong_speaker_height_before_solving(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一階段（直接叫分片入口）照舊在求解前擋落地喇叭高度不符；問題與方案關逐條相同。"""
    from aosr.reporting.stage_one_result import run_stage_one
    from tests.engine import _stage_one_cases as cases

    monkeypatch.setattr(_fem_slices_core, "solve_fem_energies_many", _no_solve)
    item = _floor_height_mismatch()
    expected = furniture_problems(item)
    assert expected and all(problem.path.endswith(".z") for problem in expected)
    with pytest.raises(SchemeValidationError) as caught:
        run_stage_one(item, **cases.run_kwargs())
    assert caught.value.problems == expected


@pytest.mark.parametrize("entry", ("solve_slice", "energies_from_shards", "_checked_fem_inputs"))
def test_public_fem_entries_take_no_furniture_gate(entry: str) -> None:
    """公開入口不收 ``furniture_gate``：傳了一律 TypeError，換不掉也關不掉家具關（第 1 輪審查反例）。"""
    from tests.engine import _stage_one_cases as cases

    table = load_capabilities(config_path("capabilities.toml"))
    item = cases.scheme()
    with pytest.raises(TypeError, match="furniture_gate"):
        if entry == "solve_slice":
            getattr(fem_slices, entry)([item], capabilities=table, directivity=DIRECTIVITY, slices=1, slice_index=0,
                                       physics_identity="phys-v1:" + "0" * 64, furniture_gate=lambda scheme: None)
        elif entry == "energies_from_shards":
            getattr(fem_slices, entry)([], scheme=item, capabilities=table, directivity=DIRECTIVITY,
                                       physics_identity="phys-v1:" + "0" * 64, furniture_gate=lambda scheme: None)
        else:
            getattr(fem_slices, entry)(item, capabilities=table, directivity=DIRECTIVITY,
                                       furniture_gate=lambda scheme: None)


@pytest.mark.parametrize("case", ("height", "outside", "blocked"))
def test_public_fem_entries_refuse_furniture_problems_before_solving(
        monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """三種家具關問題直接叫公開求解與讀回入口：進求解器前就丟 SchemeValidationError，問題逐條等於方案關。"""
    from tests.engine import _stage_one_cases as cases

    table = load_capabilities(config_path("capabilities.toml"))
    shards = cases.shards(monkeypatch, cases.scheme(), slices=1)
    monkeypatch.setattr(_fem_slices_core, "solve_fem_energies_many", _no_solve)
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _no_solve)
    item = _invalid(case)
    with pytest.raises(SchemeValidationError) as expected:
        checked_inputs(item, capabilities=table, directivity=DIRECTIVITY, allow_plan=True)
    assert expected.value.problems and expected.value.problems == furniture_problems(item)
    with pytest.raises(SchemeValidationError) as solved:
        fem_slices.solve_slice([item], capabilities=table, directivity=DIRECTIVITY, slices=1, slice_index=0,
                               physics_identity=shards[0].physics_identity)
    with pytest.raises(SchemeValidationError) as merged:
        fem_slices.energies_from_shards(shards, scheme=item, capabilities=table, directivity=DIRECTIVITY,
                                        physics_identity=shards[0].physics_identity)
    assert solved.value.problems == merged.value.problems == expected.value.problems
    assert str(solved.value) == str(merged.value) == str(expected.value)


@pytest.mark.parametrize("case", ("main", "side", "both", "two_block", "outside", "facing"))
def test_public_fem_check_matches_handwritten_scheme_answers(case: str) -> None:
    """公開分片入口擋下的問題與手寫答案表逐條相同（直達被擋、越界、定不出前牆）。"""
    from tests.engine.test_scheme_furniture import VALIDATION_CASES, _validation_document

    expected = next(answer for name, answer in VALIDATION_CASES if name == case)
    with pytest.raises(SchemeValidationError) as caught:
        fem_slices._checked_fem_inputs(Scheme.model_validate(_validation_document(case)),
                                       capabilities=load_capabilities(config_path("capabilities.toml")),
                                       directivity=DIRECTIVITY)
    assert tuple((problem.path, problem.message) for problem in caught.value.problems) == expected


def test_public_fem_entry_is_only_a_facade() -> None:
    """``fem_slices`` 只准匯入、轉出同名與三個固定交家具關的轉手函式；影響低頻數值的程式一行都不准留在這裡。"""
    path = _module_path(_root(), "aosr.reporting.fem_slices")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        assert isinstance(node, ast.FunctionDef), ast.dump(node)[:120]
        body = [item for item in node.body
                if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))]
        assert len(body) == 1 and isinstance(body[0], ast.Return), node.name
        call = body[0].value
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute), node.name
        assert isinstance(call.func.value, ast.Name) and call.func.value.id == "_core" and call.func.attr == node.name
        gates = [item.value for item in call.keywords if item.arg == "furniture_gate"]
        assert len(gates) == 1 and isinstance(gates[0], ast.Name) and gates[0].id == "furniture_gate", node.name
        assert "furniture_gate" not in {arg.arg for arg in node.args.args + node.args.kwonlyargs}, node.name
        functions.append(node.name)
    assert sorted(functions) == ["_checked_fem_inputs", "energies_from_shards", "solve_slice"]


def test_only_the_public_entry_imports_the_fem_core() -> None:
    """產品程式只有門面直接匯入低頻核心；別支直接叫核心就能繞過家具關。"""
    root = _root()
    importers = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [f"{node.module}.{alias.name}" for alias in node.names] + [str(node.module)]
                     if isinstance(node, ast.ImportFrom) else [])
            if any(name.startswith("aosr.reporting._fem_slices_core") for name in names):
                importers.append(".".join(("aosr", *path.relative_to(root).with_suffix("").parts)))
    assert sorted(set(importers)) == ["aosr.reporting.fem_slices"]
