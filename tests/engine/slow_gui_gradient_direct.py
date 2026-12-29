"""#2216 本機重考卷（雲端不收）：網頁按下去，直接求解真的從頭跑到尾一次。

真的方案、真的分區設定、真的搜尋命令列與完整重算，經網頁的工作管理員開；只有開服務那一層換成本機行程。房間是考卷自己的小房
（:mod:`_direct_case`），搜尋只走一步、一律用處理器，看的是「網頁轉的參數到了真的命令列有沒有被改掉」，不是分數。
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, cast

import pytest

from aosr.config.material_gradient import SCHEME_MATERIAL
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.result_documents import DirectProject
from aosr.gui import gradient_direct
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme, load_scheme
from governance.exit_codes import note
from tests.engine import _direct_case as case
from tests.engine._direct_gui_cases import _direct_open, _direct_press
from tests.engine._gradient_gui_cases import Record
from tests.engine._local_launcher import LocalLauncher

NAME, SEARCHED = "slow-direct", "x0@a"
FROZEN = {name: SCHEME_MATERIAL for name in case.NAMES if name != SEARCHED}
WAIT_S = 3600.0
# 搜尋設定只縮短輪數，其餘照產品：看的是參數有沒有轉對，不是找得好不好。
SHORTER = (("steps = 5", "steps = 1"), ("max_rounds = 10", "max_rounds = 1"), ("max_rounds = 6", "max_rounds = 1"), ("max_per_round = 3", "max_per_round = 1"))
RUNNING = ("checking", "searching", "stopping", "endpoint_running", "endpoint_stopping")


class _OnCpu(LocalLauncher):
    """網頁給的那一行照跑，只有「用哪張卡」換成處理器：考卷不碰顯卡。包一層的那支、准跑記號、離開碼都是真的。"""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp, hide_gpu=True)
        self.launched: list[tuple[str, list[str]]] = []

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.launched.append((unit, list(argv)))
        command = [word for word in argv if word != "--compute-check"]
        if "--gpu-index" in command:
            at = command.index("--gpu-index")
            del command[at:at + 2]
            command[command.index("--device") + 1] = "cpu"
        super().launch(unit, command, env=env, cwd=cwd)


def _site(tmp_path: Path, design: ZoneDesign) -> tuple[GradientJobs, _OnCpu]:
    """網頁資料夾：一間小房、``x0@a`` 那一片交給搜尋；這台當作有兩張卡。"""
    data_dir, launcher = tmp_path / "data", _OnCpu(tmp_path)
    for folder in ("schemes", "designs"):
        (data_dir / folder).mkdir(parents=True)
    document = case.scheme_document(scheme_id=NAME, bare=True)
    document["scene"] = cast(Record, document["scene"]) | {"low_frequency_axis": "search_octave_24", "reflection_order_k": 1}
    scheme = Scheme.model_validate(document)
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": {"a": design}}), scheme)
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    for old, new in SHORTER:
        assert old in text
        text = text.replace(old, new)
    settings = tmp_path / "settings.toml"
    settings.write_text(text, encoding="utf-8")
    return GradientJobs(data_dir, launcher=launcher, settings_path=settings, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=lambda: 2), launcher


def _ended(jobs: GradientJobs, job_id: str, state: str) -> Path:
    """等這一步真的做完、停在 ``state``；回搜尋資料夾。"""
    deadline = time.monotonic() + WAIT_S
    while (view := jobs.get(job_id))["state"] in RUNNING:
        assert time.monotonic() < deadline, view
        time.sleep(0.5)
    logs = [line for step in cast(list[Record], view["steps"]) for line in cast(list[str], step["log_tail"])]
    assert view["state"] == state, "\n".join(logs)
    return Path(str(view["folder"]))


def _project(folder: Path) -> DirectProject:
    return DirectProject.model_validate_json((folder / folder_files.PROJECT_FILE).read_bytes())


def _walls(path: Path) -> dict[str, object]:
    """方案檔裡每一片貼的是什麼：整面的用牆名，切過的是牆名＠區。"""
    zones = load_scheme(path).model_dump(mode="json")["scene"]["surface_zones_by_wall"]
    return {f"{wall}@{zone['id']}" if zone["area"] != "whole_wall" else wall: zone["material"] for wall, found in zones.items() for zone in found}


class _Searched(NamedTuple):
    jobs: GradientJobs
    job_id: str
    folder: Path


@pytest.fixture(scope="module")
def searched(tmp_path_factory: pytest.TempPathFactory) -> _Searched:
    """網頁按一次、真的搜尋完的那一份。"""
    jobs, _ = _site(tmp_path_factory.mktemp("slow-direct"), ZoneDesign(mode="search"))
    job_id = _direct_press(jobs, NAME, device="cpu", max_steps=1)
    return _Searched(jobs, job_id, _ended(jobs, job_id, "searched"))


def test_the_search_changes_only_the_zone_it_was_given(searched: _Searched) -> None:
    """抓網頁轉的參數到了真的命令列被改掉：沒交給搜尋的六片固定成方案自己的材料、只有那一片帶變數、貼在原牆上、步數照填的。"""
    project = _project(searched.folder)
    assert project.fixed_surfaces == FROZEN and project.mount == "on_wall" and project.max_steps == 1 and project.device == "cpu"
    assert [name for name, preset in zip(case.NAMES, project.presets, strict=True) if preset is not None] == [SEARCHED]
    result = cast(Record, json.loads((searched.folder / folder_files.RESULT_FILE).read_bytes()))
    fixed = {spec["surface_id"]: spec["fixed_material_id"] for spec in cast(list[Record], result["surfaces"]) if spec.get("fixed_material_id")}
    names = cast(list[str], result["variable_names"])
    note(f"搜尋身分 {searched.folder.name}；變數 {names}；分數 {result['value']}")
    assert fixed == FROZEN and names and all(name.startswith(f"{SEARCHED}.") for name in names)
    assert cast(Record, searched.jobs.get(searched.job_id)["progress"])["state"] == "finished"


def test_the_exported_scheme_keeps_every_wall_it_was_not_given(searched: _Searched) -> None:
    """抓完整重算匯出的方案把固定的牆換掉：六片材料要逐一等於方案原本那一片，交給搜尋的那一片真的換了。"""
    jobs, job_id, _ = searched
    jobs.endpoint(job_id)
    folder = _ended(jobs, job_id, "done")
    before, after = _walls(jobs.data_dir / "schemes" / f"{NAME}.json"), _walls(folder / folder_files.EXPORTED_SCHEME_FILE)
    assert set(before) == set(after) == set(case.NAMES)
    assert {name for name in before if before[name] != after[name]} == {SEARCHED}


def test_one_press_runs_two_different_searches_and_the_page_knows_both(tmp_path: Path) -> None:
    """抓兩份其實是同一個搜尋（身分一樣）、第 2 份的起點命令列不收，或跑完之後網頁認不出這兩份都跑過、又原樣再開一次。"""
    jobs, launcher = _site(tmp_path, ZoneDesign(mode="search", allowed=("glass_wool_48k", "none")))
    pair = _direct_open(jobs, NAME, max_steps=1)
    assert len(pair) == 2 and [unit[-5:] for unit, _ in launcher.launched] == ["-gpu0", "-gpu1"]
    folders = [_ended(jobs, job_id, "searched") for job_id in pair]
    projects = [_project(folder) for folder in folders]
    starts = [project.presets[case.NAMES.index(SEARCHED)] for project in projects]
    note(f"搜尋身分 {[folder.name for folder in folders]}；起點 {starts}")
    assert folders[0].name != folders[1].name and starts[0] is not None and starts[1] is None
    assert projects[0].direct_model_digest == projects[1].direct_model_digest  # 同一間房、同一個模型，只差起點
    again = gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters.model_validate({"max_steps": 1}))
    note(f"再按一次：{again['actions']}")
    assert "start" not in [action["id"] for action in cast(list[Record], again["actions"])]
    assert len(launcher.launched) == 2
