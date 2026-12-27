"""#2081 本機重考卷（雲端不收）：網頁按一次「自動」排出來的兩份命令列，拿處理器真的跑一次。

網頁那一層用正式的 ``GradientJobs.start(auto=True)`` 排（開服務換成假的，只記下命令列），小房間與小替身的夾具同
``test_material_gradient_cli``。兩份同時跑，核：都跑完、搜尋身分（資料夾名）不同、起點就是網頁說的那一組、
用的是同一份替身（摘要相同、替身檔逐位不變），跑完再按一次網頁認得出兩份都跑過（它算的三個指紋要等於命令列真的寫下的）。起點含「不貼」；這間小房間的喇叭不在正中，左右不會配成對，
成對的面怎麼換起點由 ``test_gui_second_start`` 考。

命令列只換掉跟卡有關的三格（``--device``、``--gpu-index``、``--compute-check``），其餘照網頁給的；
真的兩張卡留給 #2083。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_start import RepeatFound, SeenRun
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, ZoneDesign, write_design
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.scheme import Scheme
from governance.exit_codes import note
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_outcomes import digest, only_folder
from tests.engine._probe_jax_cache import slow_jax_cache as slow_jax_cache
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import WAIT_S, _env, _inputs, _surrogates

NAME = "two-starts"


def _web(tmp_path: Path) -> tuple[Path, Path]:
    """網頁的資料夾：一份方案、每面的做法、放進格子的小替身；回資料夾與那一格。"""
    data = tmp_path / "data"
    for folder in ("schemes", "designs"):
        (data / folder).mkdir(parents=True)
    scheme = Scheme.model_validate_json((tmp_path / "scheme.json").read_text(encoding="utf-8"))
    (data / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    zones = {"ceiling": ZoneDesign(mode="search", allowed=("glass_wool_48k", "none")),
             "y0": ZoneDesign(mode="search"), "yL": ZoneDesign(mode="search")}
    write_design(data, DesignSettings(scheme_id=NAME, zones={wall: {WHOLE_WALL_KEY: zone} for wall, zone in zones.items()}), scheme)
    path, built = surrogate_path(data, scheme), tmp_path / "good" / "rom.npz"
    path.parent.mkdir(parents=True)
    for beside in (None, manifest_path, receipt_path):  # 模型、說明檔、驗證收據，照格子的檔名放
        shutil.copyfile(built if beside is None else beside(built), path if beside is None else beside(path))
    return data, path.parent


def _on_cpu(argv: list[str]) -> list[str]:
    """網頁給的那一行，包一層拿掉、用哪張卡換成處理器。"""
    command = [word for word in argv[argv.index("--") + 1:] if word != "--compute-check"]
    at = command.index("--gpu-index")
    del command[at:at + 2]
    command[command.index("--device") + 1] = "cpu"
    return command


def test_the_two_commands_the_page_makes_run_as_two_searches_on_one_surrogate(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓兩份其實是同一個搜尋（身分一樣、寫進同名資料夾）、第 2 份的起點命令列不收，或各要各的替身。"""
    _inputs(tmp_path)
    _surrogates(tmp_path, request, "base")
    data, slot = _web(tmp_path)
    launcher = FakeLauncher()
    jobs = GradientJobs(data, launcher=launcher, engine_commit="test", capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), settings_path=tmp_path / "settings.toml", gpu_cards=lambda: 2)
    listed = [SeenRun.model_validate(run) for run in cast(dict[str, list[object]], jobs.preview(NAME, GradientRequest())["auto"])["runs"]]  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    jobs.start(NAME, GradientRequest(), auto=True, seen=listed)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    commands = [_on_cpu(argv) for _, argv, _, _ in launcher.launched]
    assert len(commands) == 2
    presets = [command[command.index("--presets") + 1].split(",") for command in commands]
    note(f"第 1 份 {presets[0]}\n第 2 份 {presets[1]}")
    ceiling = json.loads(jobs._jobs()[0].plan.model_dump_json())["surfaces"].index("ceiling")
    assert presets[0][ceiling] != "none" and presets[1][ceiling] == "none"
    before = digest(slot)
    processes = [subprocess.Popen(command, cwd=tmp_path, env=_env(tmp_path), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 for command in commands]
    for process in processes:
        _, stderr = process.communicate(timeout=WAIT_S)
        assert process.returncode == 0, stderr
    folders = [only_folder(Path(command[command.index("--root") + 1])) for command in commands]
    projects = [cast(dict[str, object], json.loads((folder / "project.json").read_text(encoding="utf-8"))) for folder in folders]
    note(f"搜尋身分 {[folder.name for folder in folders]}；替身摘要 {[project['surrogate_manifest_sha256'] for project in projects]}")
    assert folders[0].name != folders[1].name
    assert projects[0]["surrogate_manifest_sha256"] == projects[1]["surrogate_manifest_sha256"] and digest(slot) == before
    assert all((folder / "result.json").is_file() for folder in folders)
    launcher.active.clear()
    for command in commands:  # 真的服務由包一層的那支寫離開碼
        write_exit(Path(command[command.index("--root") + 1]).parent / "steps" / "0.exit.json", StepExit(exit_code=0, finished_at=1.0))
    with pytest.raises(RepeatFound, match="兩份都跑過了"):
        jobs.start(NAME, GradientRequest(), auto=True, repeat="ask", seen=listed)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
