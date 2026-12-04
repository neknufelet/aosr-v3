"""切角（非長方形）房間建替身的預設停止殘差（#1503）。

2026-12-02 florian-coder 實跑合成切角房（6×4×3 m、後兩角切 0.8 m、前牆 2×2 區）：照長方體那一格 0.001 建，
留出主位逐頻最大差 0.326 dB，超過尺 0.224 dB，網頁建替身一定說沒過；1e-4 建才過（0.030 dB）。
所以切角房間沒填這一次的停止殘差時，改用 ``fem_reduced.toml`` 的 ``[plan_room]`` 那一格；長方體逐位不變。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.paths import config_path
from aosr.gradient.surrogate_build import build_settings
from aosr.reporting.scheme import Scheme
from tests.engine._material_gradient_zones_case import scheme
from tests.engine._six_category_plan_probe import plan_case

SETTINGS = config_path("fem_reduced.toml")


def _plan() -> Scheme:
    return plan_case("whole")


def test_plan_room_default_stop_is_tighter_and_nothing_else_moves() -> None:
    """抓：切角房間照長方體那一格停（e4 實跑留出沒過），或換停止值時連別的建模設定也跟著換。"""
    box = load_reduced_model_settings(SETTINGS)
    plan = load_reduced_model_settings(SETTINGS, plan_room=True)
    assert box.stop_residual == 1e-3 and plan.stop_residual == 1e-4
    assert plan == box.model_copy(update={"stop_residual": plan.stop_residual})


def test_plan_room_stop_may_only_be_tighter(tmp_path: Path) -> None:
    """抓：切角房間那一格比長方體還鬆（那是放寬，要老闆拍板），或那一節缺了還照長方體那一格靜靜地建。"""
    text = SETTINGS.read_text(encoding="utf-8")
    looser = tmp_path / "looser.toml"
    head, tail = text.split("[plan_room]")
    looser.write_text(head + "[plan_room]" + tail.replace("stop_residual = 1.0e-4", "stop_residual = 0.01"), encoding="utf-8")
    with pytest.raises(ValueError, match="不能比"):
        load_reduced_model_settings(looser, plan_room=True)
    missing = tmp_path / "missing.toml"
    missing.write_text(text.split("[plan_room]")[0], encoding="utf-8")
    assert load_reduced_model_settings(missing).stop_residual == 1e-3
    with pytest.raises(ValueError, match="plan_room"):
        load_reduced_model_settings(missing, plan_room=True)


def test_command_line_build_takes_the_room_default_unless_told() -> None:
    """抓：建替身命令列沒照方案是不是切角房間挑預設，或使用者這一次填的值被切角房間的預設蓋掉。"""
    plan, box = _plan(), scheme()
    assert plan.scene.plan is not None and box.scene.plan is None
    assert build_settings(plan, max_full_solves=None, stop_residual=None).stop_residual == 1e-4
    assert build_settings(box, max_full_solves=None, stop_residual=None).stop_residual == 1e-3
    told = build_settings(plan, max_full_solves=700, stop_residual=3e-4)
    assert (told.stop_residual, told.max_full_solves) == (3e-4, 700)
    assert build_settings(box, max_full_solves=None, stop_residual=1e-4).stop_residual == 1e-4


@pytest.mark.parametrize("plan_room", [False, True])
def test_web_preview_shows_the_default_the_build_will_use(tmp_path: Path, plan_room: bool) -> None:
    """抓：網頁建替身那一頁對切角房間還寫長方體那一格停止殘差（實際命令列用的是切角房間那一格）。"""
    from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
    from aosr.gui.surrogate_builds import SurrogateRequest
    from tests.engine.test_gui_gradient_jobs import FakeLauncher
    from tests.engine.test_gui_surrogate_builds import NAME, _data, _managers

    case = _plan() if plan_room else scheme()
    data_dir = _data(tmp_path, case, search=not plan_room)
    if plan_room:
        write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"y0": {"whole_wall": ZoneDesign(mode="search")}}), case)
    _, builds = _managers(data_dir, FakeLauncher())
    defaults = builds.preview(NAME, SurrogateRequest())["defaults"]
    assert isinstance(defaults, dict)
    assert defaults["stop_residual"] == build_settings(case, max_full_solves=None, stop_residual=None).stop_residual
    assert defaults["stop_residual"] == (1e-4 if plan_room else 1e-3)


@pytest.mark.parametrize("plan_room", [False, True])
def test_build_opening_writes_the_room_default_into_progress_and_settings(tmp_path: Path, plan_room: bool) -> None:
    """抓：命令列開建那一步沒走 ``build_settings``（切角房間照長方體那一格建），或進度檔記的不是實際用的那一格
    （網頁照進度檔印這一份用的停止殘差）。只開建、不算。"""
    from aosr.gradient import surrogate_build
    from aosr.gradient.surrogate_files import PROGRESS_FILE, SurrogateProgress

    case = _plan() if plan_room else scheme()
    path = tmp_path / "scheme.json"
    path.write_text(case.model_dump_json(), encoding="utf-8")
    args = surrogate_build._parser().parse_args([
        "--scheme", str(path), "--work", str(tmp_path / "work"), "--slot", str(tmp_path / "slot"),
        "--capabilities", str(config_path("capabilities.toml")), "--device", "cpu"])  # 不去問這台真的顯卡
    job = surrogate_build._open(args)
    expected = 1e-4 if plan_room else 1e-3
    assert job.settings.stop_residual == expected
    written = SurrogateProgress.model_validate_json((tmp_path / "work" / PROGRESS_FILE).read_text(encoding="utf-8"))
    assert written.stop_residual == expected
