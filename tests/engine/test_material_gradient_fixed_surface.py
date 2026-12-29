"""#990 固定面：合成整場、換樣板與接續、身分、命令列拒收、主線控制組。

移除候選過濾會破壞逐列固定材料；移除身分鍵會撞搜尋；忽略 project 設定會破壞重建與終點核對。
控制組在改 src 前於 814d471a121b60d99ad93c04612636bb21d86522 擷取；扣除秒數與由秒數衍生的帳本摘要，
其餘列與結果逐位比，另沿用 mount 考卷的實際寫入端位元組控制組。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
import numpy as np

from aosr.runtime import child_process_env, configure_jax
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli, run
from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.endpoint import design_digest, materials_from_surfaces
from aosr.gradient.endpoint_run import checked_result
from aosr.gradient.fixed_surfaces import SCHEME_MATERIAL, fixed_materials, parse_fixed_surfaces
from aosr.gradient.report import _fixed_text, _kept_texts, material_text
from aosr.physics.report_surfaces import WholeWallZone
from aosr.scoring.gradient_objective_jax import GradientObjectiveConstants, gradient_objective_constants
from tests.engine._material_gradient_templates_probe import SYNTHETIC_SCORES, synthetic_factory
from tests.engine.test_material_gradient import _presets, _settings
from tests.engine._material_gradient_legacy import legacy_descent_settings
from tests.engine._six_search_helpers import old_low_components
from tests.engine.test_material_gradient_mount import (
    _control_kept, _header, _project, test_rigid_identities_equal_mainline_bit_for_bit as _mount_control,
)

FIXED = {"floor": "glass_wool_24k_50mm"}
PRESETS = ("glass_wool_48k_50mm_gap50",) * 6
# 改動前主線（814d471a）的合成整場；#1032 只重釘兩本帳的目標常數指紋，結果不變。擷取紀錄留在本票工作區，不進版控。
CONTROL: dict[str, str] = {'ledger.jsonl': 'bfaf2131f221dd55b9c39a2ea3e70e8ead7bd1915f8d464e14de0e2b2fb2dd31', 'templates.jsonl': '94a6c91a55318650e8bd3bc743242ed82aac6f6db23181a8057b882bac6b3e41', 'result.json': '3a7dcefbc6ee19ba59c301e5c50773772b4b0b48acd6461161420c3620cb7de3'}


def _problem(fixed: dict[str, str] | None = None) -> run.GradientProblem:
    settings = _settings() if fixed else legacy_descent_settings(_settings())
    kept = _control_kept()
    designs = run.designs_for(PRESETS, settings, kept={wall: kept[wall.wall_name()] for wall in Wall.all()}, fixed_surfaces=fixed)
    factory = synthetic_factory(settings, {}, [0])
    context = rounds.TemplateContext(settings, _presets(), kept, factory, fixed_surfaces=fixed)
    header = _header(designs, settings).model_copy(update={"score_constants": SYNTHETIC_SCORES})
    return run.GradientProblem(designs, settings, factory(designs), header,
                               {wall: kept[wall.wall_name()] for wall in Wall.all()}, context, rebuilt_id=_project().gradient_id)



# 換尺（#2142）之前這份合成目標的分數常數：兩個低頻分項、代理；只用來把新帳本換回舊寫法比對 CONTROL。
OLD_SYNTHETIC_SCORES = ledger.ScoreConstants(component_weights=(0.125, 0.25), worse_references=(1.0, 1.0),
                                             proxy_weight=6.0, proxy_worse_reference=1.0, proxy_temperature_db=0.5)


def _low_constants() -> GradientObjectiveConstants:
    from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
    from tests.engine.test_material_gradient import _gradient_settings, _receivers
    return gradient_objective_constants(np.asarray(FEM_LANE_FREQUENCIES_HZ), _gradient_settings(), _receivers(), 2)


def _old_schema(value: object) -> object:
    """只剔除本次換版欄位，保留歷史數值控制；不重錄舊答案。"""
    if isinstance(value, list):
        return [_old_schema(item) for item in cast(list[object], value)]
    if not isinstance(value, dict):
        return value
    source = cast(dict[str, object], value)
    result = {key:_old_schema(item) for key,item in source.items()
              if key not in ('category_weights','unestimable_trials','rejected_quick','rejected_candidates',
                             'rejection','rejected_evaluations',
                             'matching_floor_breached','baseline_floor_breached')}
    components = result.get('components')
    if isinstance(components, (list, dict)) and len(components) != 3:
        result['components'] = old_low_components(components)
        if 'screening_total' in result:
            low = [components[key] for key in search.COMPONENT_NAMES[:3]] if isinstance(components, dict) else components
            result['screening_total'] = OLD_SYNTHETIC_SCORES.screening(cast(list[float], low))
    if 'score_constants' in result:
        result['score_constants'] = OLD_SYNTHETIC_SCORES.model_dump(mode='json')
    if result.get('ledger_version') == ledger.LEDGER_VERSION:
        result['ledger_version'] = ledger.LEGACY_LEDGER_VERSION
    elif result.get('ledger_version') == templates.TEMPLATE_LEDGER_VERSION:
        result['ledger_version'] = templates.LEGACY_TEMPLATE_LEDGER_VERSION
    if result.get('format_version') == run.RESULT_VERSION:
        result['format_version'] = run.LOW_FREQUENCY_RESULT_VERSION
    if 'objective_fingerprint' in result:
        result['objective_fingerprint'] = ledger.objective_fingerprint(_low_constants())
    return result

def _snapshot(folder: Path) -> dict[str, str]:
    """秒數是量測值；結果中的帳本摘要也受秒數影響，其餘全部進逐位控制。"""
    result = {}
    for name in (run.LEDGER_FILE, run.TEMPLATES_FILE, run.RESULT_FILE):
        lines = [json.loads(line) for line in (folder / name).read_text().splitlines()]
        for item in lines:
            item.pop("seconds", None)
            for key in ("base_ledger_sha256", "ledger_sha256", "template_ledger_sha256"):
                if key in item:
                    item[key] = "measured-seconds-dependent"
        result[name] = hashlib.sha256(json.dumps(_old_schema(lines), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return result


def _run(folder: Path, monkeypatch: pytest.MonkeyPatch, fixed: dict[str, str] | None = None) -> run.GradientProblem:
    folder.mkdir()
    project = _project() if fixed is None else _project().model_copy(update={"fixed_surfaces": fixed})
    run.write_json_atomic(folder / run.PROJECT_FILE, project)
    problem = _problem(fixed)
    monkeypatch.setattr(run, "load_problem", lambda project: problem)
    run.run_search(folder, should_stop=None)
    return problem


def test_no_fixed_matches_mainline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓預設路徑的任何帳本數值、配置、欄位或結果改變；只剔除實測秒數。"""
    _invoke(tmp_path, "control")
    assert json.loads((tmp_path / "snapshot.json").read_text()) == CONTROL
    _mount_control(tmp_path)


def _check_fixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed: dict[str, str] = FIXED) -> None:
    """抓固定面被帶變數、換樣板、讀回還原成原牆，並經真正的終點結果核對與材料匯出。

    ``fixed`` 是保留字那一份（#1093）時，預期材料就是方案那一面自己的（``_control_kept`` 的 floor）、報告印那份材料。
    """
    folder = tmp_path / "fixed"
    problem = _run(folder, monkeypatch, fixed)
    # 預期材料由既有資料與方案解析器取得，不呼叫本次新增的材料解析函式。
    if fixed["floor"] == SCHEME_MATERIAL:
        material = _control_kept()["floor"]
    else:
        raw = next(p.material for p in _presets() if p.id == fixed["floor"])
        material = WholeWallZone.model_validate({"area": "whole_wall", "material": raw}).material
    floor = problem.designs[0]
    assert floor.material is None and floor.kept_material == material and not floor.variables
    header, rows = ledger.read_ledger(folder / run.LEDGER_FILE)
    assert header.fixed_surfaces == fixed
    assert all(not name.startswith("floor.") for name in header.variable_names)
    assert all(run.surface_specs(header, row.theta())[0].preset_id is None for row in rows)
    th, tr = templates.read_template_ledger(folder / run.TEMPLATES_FILE, settings=problem.settings)
    assert th.fixed_surfaces == fixed
    assert any(row.phase == "quick_score" for row in tr)
    for row in tr:
        assert row.surfaces[0] == ("floor", None)
        assert row.candidate is None or not row.candidate.startswith("floor->")
        designs = rounds.designs_for_surfaces(row.surfaces, problem.templates)
        assert designs[0].kept_material == material and not designs[0].variables
        assert design_digest(designs[0]) == design_digest(floor)
    before = run.parse_result((folder / run.RESULT_FILE).read_bytes())
    assert before.surfaces[0].fixed_material_id == fixed["floor"]
    assert run.resume_search(folder, should_stop=None) == before
    assert checked_result(folder, before, header, problem.settings, problem.kept) == before
    designs = run.final_designs([(s.surface_id, s.preset_id) for s in before.surfaces], problem.settings, problem.kept,
                                fixed_surfaces=fixed)
    assert materials_from_surfaces(designs, np.asarray([float.fromhex(v) for v in before.theta_hex]), problem.settings)[Wall.all()[0]] == material
    project = run.read_project(folder)
    assert project.fixed_surfaces == fixed
    text = _kept_texts(project)["floor"]  # 合成整場的方案檔路徑不存在：保留字那一句照講讀不到
    assert "固定" in text and ("方案這一面自己的材料" if fixed["floor"] == SCHEME_MATERIAL else fixed["floor"]) in text
    changed = _problem({"floor": "glass_wool_96k_50mm"})
    monkeypatch.setattr(run, "load_problem", lambda project: changed)
    with pytest.raises(ValueError, match="標頭.*對不上"):
        run.resume_search(folder, should_stop=None)


def _identity(fixed: dict[str, str]) -> str:
    return run.gradient_id(scheme_sha256="a" * 64, surrogate_manifest_sha256="b" * 64, presets=PRESETS,
                           purpose="music", settings_fingerprint="c" * 64, physics_identity="p",
                           objective_settings_fingerprint="d" * 64, fixed_surfaces=fixed)


def test_fixed_identity_binds_face_material_and_sorted_mapping() -> None:
    """抓固定設定沒進身分，或輸入順序造成不同身分。"""
    assert len({_identity({}), _identity(FIXED), _identity({"floor": "glass_wool_96k_50mm"}),
                _identity({"ceiling": FIXED["floor"]})}) == 4
    assert _identity({**FIXED, "x0": "glass_wool_96k_50mm"}) == _identity({"x0": "glass_wool_96k_50mm", **FIXED})


def test_carpet_fixed_floor_uses_catalog_material_and_distinct_identity() -> None:
    """抓地毯 id 被拒收、固定材料被換掉，或與玻璃棉撞搜尋身分。"""
    fixed = parse_fixed_surfaces(["floor=carpet_on_concrete"])
    assert fixed == {"floor": "carpet_on_concrete"}
    raw = next(p.material for p in _presets() if p.id == "carpet_on_concrete")
    expected = WholeWallZone.model_validate({"area": "whole_wall", "material": raw}).material
    assert fixed_materials(fixed) == {"floor": expected}
    assert _identity(fixed) != _identity(FIXED)


def test_carpet_random_absorption_stays_below_padded_carpet(tmp_path: Path) -> None:
    """抓直接鋪地毯的吸音跑出擬合窗（例如被減半、誤用垂直入射）或比加墊更吸音；冷子行程開雙精度，不跑搜尋。"""
    env = child_process_env(threads=1)
    env["TMPDIR"] = str(tmp_path)
    child = subprocess.run([sys.executable, "-B", "-m", "tests.engine._carpet_absorption_probe"],
        cwd=Path(__file__).resolve().parents[2], env=env, text=True, capture_output=True, timeout=120)
    assert child.returncode == 0, child.stderr


@pytest.mark.parametrize(("values", "message"), [
    (["roof=glass_wool_24k_50mm"], "roof"),
    (["floor=missing"], "missing"),
    (["floor=glass_wool_24k_50mm"] * 2, "floor"),
    ([f"{wall.wall_name()}=glass_wool_24k_50mm" for wall in Wall.all()], "六面"),
    (["floor"], "面=材料"), (["floor="], "材料"),
])
def test_cli_rejects_invalid_fixed_before_calculation(values: list[str], message: str, tmp_path: Path,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """抓不合法選項跑到方案載入或建搜尋目錄；故意給不存在的方案與替身。"""
    args = ["start", "--scheme", str(tmp_path / "absent"), "--surrogate", "absent", "--presets", ",".join(PRESETS),
            "--purpose", "music", "--root", str(tmp_path / "out")]
    for value in values:
        args.extend(("--fixed-surface", value))
    try:
        code = cli.main(args)
    except SystemExit as exited:
        assert isinstance(exited.code, int)
        code = exited.code
    assert code == cli.EXIT_FAILED
    error = capsys.readouterr().err
    assert message in error and "FileNotFoundError" not in error
    assert not (tmp_path / "out").exists()


def _invoke(directory: Path, part: str) -> None:
    env = child_process_env(threads=1)
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    from tests.engine.test_wall_surfaces import _CPU_PIN_VARS
    env.update({name: os.environ[name] for name in _CPU_PIN_VARS if name in os.environ})
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    probe = Path(__file__).with_name("_material_gradient_fixed_probe.py")
    process = subprocess.run([sys.executable, str(probe), str(directory), part], env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr


def test_fixed_material_survives_every_row_resume_and_endpoint(tmp_path: Path) -> None:
    """合成整場在雙精度子行程，超過 60 秒直接失敗。"""
    _invoke(tmp_path, "fixed")


def test_scheme_material_fixed_face_runs_whole_search_with_its_own_material(tmp_path: Path) -> None:
    """#1093 保留字：固定面用方案那一面自己的材料，整場、換樣板、接續、終點核對都不帶變數也不被換；雙精度子行程。"""
    _invoke(tmp_path, "scheme")


def test_scheme_material_is_accepted_kept_out_of_catalog_and_reported_with_material() -> None:
    """抓保留字被當成材料庫 id 拒收、被拿去材料庫查表、撞到真的 id，或報告沒印出方案那一面的材料。"""
    assert parse_fixed_surfaces([f"x0@r1={SCHEME_MATERIAL}", "floor=carpet_on_concrete"]) == {
        "floor": "carpet_on_concrete", "x0@r1": SCHEME_MATERIAL}
    assert set(fixed_materials({"floor": SCHEME_MATERIAL, "ceiling": "carpet_on_concrete"})) == {"ceiling"}
    assert SCHEME_MATERIAL not in {preset.id for preset in _presets()}
    assert re.fullmatch(r"[a-z][a-z0-9_]*", SCHEME_MATERIAL) is None  # 構造預設與使用者材料庫 id 的字集
    material = _control_kept()["floor"]
    assert material_text(material) in _fixed_text(SCHEME_MATERIAL, material)
    assert "讀不到" in _fixed_text(SCHEME_MATERIAL, None)
    assert _fixed_text("carpet_on_concrete", material) == "固定（材料 id：carpet_on_concrete）"
    assert _identity({"floor": SCHEME_MATERIAL}) not in {_identity({}), _identity(FIXED)}


def test_scheme_material_face_is_frozen_and_never_a_template_alternative() -> None:
    """抓保留字那一面帶了變數、材料不是方案那一面，或還出現在換樣板候選裡。"""
    settings, kept = _settings(), _control_kept()
    fixed = {"floor": SCHEME_MATERIAL}
    designs = run.designs_for(PRESETS, settings, kept={wall: kept[wall.wall_name()] for wall in Wall.all()},
                              fixed_surfaces=fixed)
    floor = designs[0]
    assert floor.surface_id == "floor" and floor.fixed_material_id == SCHEME_MATERIAL
    assert floor.material is None and floor.kept_material == kept["floor"] and not floor.variables
    assert all(design.variables for design in designs[1:])
    candidates = rounds.alternatives(tuple((d.surface_id, d.preset_id) for d in designs), settings, fixed)
    assert candidates and all(surface != "floor" for surface, _ in candidates)


def test_cli_help_names_the_scheme_material_word(capsys: pytest.CaptureFixture[str]) -> None:
    """抓命令列說明寫的保留字跟程式的常數對不上（說明是字面字，命令列不先 import 搜尋模組）。"""
    with pytest.raises(SystemExit) as exited:
        cli.main(["start", "--help"])
    assert exited.value.code == 0
    assert SCHEME_MATERIAL in " ".join(capsys.readouterr().out.split())
