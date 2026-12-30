"""#990 固定面：材料解析、固定住的面不變也不進換樣板候選、命令列在算之前就拒收壞參數。"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from aosr.runtime import child_process_env
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli
from aosr.gradient import start_config
from aosr.gradient import template_rounds as rounds
from aosr.gradient.fixed_surfaces import SCHEME_MATERIAL, fixed_materials, parse_fixed_surfaces
from tests.engine.test_material_gradient import _presets, _settings
from tests.engine.test_material_gradient_mount import _control_kept

PRESETS = ("glass_wool_48k_50mm_gap50",) * 6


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
    """抓不合法選項跑到方案載入或建搜尋目錄；故意給不存在的方案。"""
    args = ["start", "--scheme", str(tmp_path / "absent"), "--input-version", "v", "--presets", ",".join(PRESETS),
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


def test_scheme_material_is_accepted_kept_out_of_catalog_and_reported_with_material() -> None:
    """抓保留字被當成材料庫 id 拒收、被拿去材料庫查表，或撞到真的 id。"""
    assert parse_fixed_surfaces([f"x0@r1={SCHEME_MATERIAL}", "floor=carpet_on_concrete"]) == {
        "floor": "carpet_on_concrete", "x0@r1": SCHEME_MATERIAL}
    assert set(fixed_materials({"floor": SCHEME_MATERIAL, "ceiling": "carpet_on_concrete"})) == {"ceiling"}
    assert SCHEME_MATERIAL not in {preset.id for preset in _presets()}
    assert re.fullmatch(r"[a-z][a-z0-9_]*", SCHEME_MATERIAL) is None  # 構造預設與使用者材料庫 id 的字集


def test_scheme_material_face_is_frozen_and_never_a_template_alternative() -> None:
    """抓保留字那一面帶了變數、材料不是方案那一面，或還出現在換樣板候選裡。"""
    settings, kept = _settings(), _control_kept()
    fixed = {"floor": SCHEME_MATERIAL}
    designs = start_config.designs_for(PRESETS, settings, kept={wall: kept[wall.wall_name()] for wall in Wall.all()},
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
