"""#990 固定面真命令列：小房間、僅一面帶搜尋變數；開始與終點拆成獨立段落，命令沿命令列考卷的既有時間上限。"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from aosr.gradient import run
from aosr.gradient.endpoint_run import read_endpoint
from aosr.gradient.report import render_report
from aosr.reporting.scheme import load_scheme
from aosr.physics.report_surfaces import WholeWallZone
from tests.engine.test_material_gradient import _presets
from tests.engine._probe_jax_cache import slow_jax_cache as slow_jax_cache
from tests.engine._scheme_cache import shared_json
from tests.engine._legacy_gradient_search_probe import legacy_endpoint_copy
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import WAIT_S, _command, _env, _start_args
from tests.engine.test_material_gradient_endpoint_cli import _inputs, _surrogate
from tests.engine._surrogate_coverage import trained_on

FIXED = {"floor": "glass_wool_24k_50mm", "ceiling": "slotted_wood_typ9_absorber40_gap98"}


def _command_run(directory: Path, args: list[str]) -> None:
    process = subprocess.run(args, cwd=directory, env=_env(directory), capture_output=True, text=True, timeout=WAIT_S)
    assert process.returncode == 0, process.stdout + process.stderr


def _ceiling_trained(directory: Path) -> None:
    """替身樁旁補一份訓練說明：天花板那幾片放過固定的槽木板（#1922）。

    145bb8ab3（#1113 r2-A）起，不屬任何家族的固定面材料要替身在那幾片訓練過才准開跑，沒有訓練說明的舊替身一律拒收。
    這份替身樁是隨機阻抗建的，沒真的放過這份材料；這幾題考的是固定設定一路傳到子行程、接續與終點，不考涵蓋閘門
    （閘門由 ``test_surrogate_fixed_surface_coverage`` 考），所以照 ``slow_material_gradient_allowed_cli`` 的寫法補說明，
    材料與面片照命令列開跑那一條組（``fixed_candidates``、``expanded_fixed_surfaces``）。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.boundary import scheme_patch_keys, surface_ids
    from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces
    from aosr.gradient.surrogate_coverage import fixed_targets
    from aosr.materials.search_library import SearchMaterials, fixed_candidates

    target = f"fixed:{FIXED['ceiling']}"
    patches = expanded_fixed_surfaces(FIXED, surface_ids(scheme_patch_keys(load_scheme(directory / "scheme.json"))))
    allowed = {patch: (target,) for patch, material in patches.items() if material == FIXED["ceiling"]}
    table = run.presets_table()
    materials = SearchMaterials(load_material_gradient_settings(directory / "settings.toml"), table, ())
    trained_on(directory / "good" / "rom.npz", materials, fixed_targets(allowed, fixed_candidates([target], table, ())))


def _start(directory: Path, request: pytest.FixtureRequest) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    _inputs(directory)
    _surrogate(directory, request)
    _ceiling_trained(directory)
    args = _start_args(directory, directory / "out", presets="none,none,glass_wool_24k_50mm,none,none,none")
    args.extend(("--mount", "on_wall"))
    for face, material in FIXED.items():
        args.extend(("--fixed-surface", f"{face}={material}"))
    _command_run(directory, args)
    folder, = (directory / "out").iterdir()
    return json.dumps(str(folder))


@pytest.fixture(scope="module")
def live_search(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Path:
    """替身與開始只建一次，平行工人共用；終點另放一題。"""
    directory = (tmp_path_factory.mktemp("fixed-surface-cli") if worker_id == "master"
                 else tmp_path_factory.getbasetemp().parent / "fixed-surface-cli-shared")
    text = shared_json(tmp_path_factory, worker_id, "fixed-surface-cli-start", lambda: _start(directory, request))
    return Path(json.loads(text))


def test_real_start_and_resume_keep_fixed_materials(live_search: Path, tmp_path: Path) -> None:
    """抓 worker（子行程）讀回固定設定後跑錯材料，以及 resume（接續）遺失設定。"""
    live_search = shutil.copytree(live_search, tmp_path / "resume")
    project = run.read_project(live_search)
    result = run.parse_result((live_search / run.RESULT_FILE).read_bytes())
    assert project.fixed_surfaces == FIXED
    assert {s.surface_id: s.fixed_material_id for s in result.surfaces if s.fixed_material_id is not None} == FIXED
    assert all(not name.startswith(("floor.", "ceiling.")) for name in result.variable_names)
    before = (live_search / run.LEDGER_FILE).read_bytes()
    _command_run(live_search.parent.parent, _command("resume", str(live_search)))
    assert (live_search / run.LEDGER_FILE).read_bytes() == before
    assert run.parse_result((live_search / run.RESULT_FILE).read_bytes()) == result


def test_real_endpoint_exports_and_records_fixed_materials(live_search: Path, tmp_path: Path) -> None:
    """抓 endpoint（終點）重建配置用回原牆，或紀錄與人看的報告遺失固定面。"""
    live_search = shutil.copytree(live_search, tmp_path / "endpoint")
    live_search = legacy_endpoint_copy(tmp_path, live_search)
    _command_run(tmp_path, _command("endpoint", str(live_search)))
    record = read_endpoint(live_search)
    assert record.fixed_surfaces == FIXED
    zones = load_scheme(live_search / record.exported_scheme).scene.surface_zones_by_wall
    assert zones is not None
    for face, material_id in FIXED.items():
        raw = next(p.material for p in _presets() if p.id == material_id)
        expected = WholeWallZone.model_validate({"area": "whole_wall", "material": raw}).material
        assert zones[face][0].material == expected
    report = render_report(live_search)
    for face, material_id in FIXED.items():
        assert any(face in line and material_id in line and "固定" in line for line in report.splitlines())


@pytest.mark.parametrize("fixed", [{"floor": "glass_wool_96k_50mm", "ceiling": FIXED["ceiling"]},
                                  {"xL": FIXED["floor"], "ceiling": FIXED["ceiling"]}])
def test_real_resume_rejects_changed_fixed_settings(live_search: Path, tmp_path: Path, fixed: dict[str, str]) -> None:
    """抓 project（方案搜尋設定）改材料或改面後，子行程仍接上舊帳；拒收時兩本帳與結果不動。"""
    folder = shutil.copytree(live_search, tmp_path / "changed")
    project = run.read_project(folder).model_copy(update={"fixed_surfaces": fixed})
    run.write_json_atomic(folder / run.PROJECT_FILE, project)
    names = (run.LEDGER_FILE, run.TEMPLATES_FILE, run.RESULT_FILE)
    before = {name: (folder / name).read_bytes() for name in names}
    process = subprocess.run(_command("resume", str(folder)), cwd=tmp_path, env=_env(tmp_path),
                             capture_output=True, text=True, timeout=WAIT_S)
    assert process.returncode == 1 and "標頭跟這一次對不上" in process.stderr
    assert {name: (folder / name).read_bytes() for name in names} == before
