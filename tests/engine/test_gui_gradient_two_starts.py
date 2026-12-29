"""按一次「開始挑材料」，照空著的卡開一份或兩份起點不同的搜尋（#2081），伺服器端。

開服務那一層與卡數都是假的（``FakeLauncher``、:class:`Cards`），不碰顯卡；方案是考卷自編的房間。
「跑過同樣的」那幾題自己寫合法的替身說明檔與 ``project.json``（摘要、計算程式指紋），不真的跑搜尋。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, folder_files
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_jobs
from aosr.gui.gradient_cards import ActionRefused, CardRefused
from aosr.gui.gradient_jobs import GradientJob, GradientJobs, JobBusy, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PendingPrepare
from aosr.gui.gradient_start import Repeat, RepeatFound, SeenRun
from aosr.gui.material_editor import user_library_path
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.materials.library import dump_user_library
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _files, _jobs
from tests.engine.test_gui_gradient_jobs import NAME, STATUS, _data, _finish, _place_surrogate, _scheme
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until
from tests.engine.test_material_gradient_cli import _settings_text
from tests.engine.test_material_gradient_library import _optimizable

Record = dict[str, object]
SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
FAMILIES = [family.id for family in SETTINGS.family]
FIRST, SECOND = (family.template_preset for family in SETTINGS.family[:2])
AUTO = GradientRequest()
DIGEST = "d" * 64


class PickyLauncher(FakeLauncher):
    """只有指定的那幾張卡開不起來；``late`` 是叫了沒回應（逾時）、那個服務在不在也查不到：不知道開了沒有。"""

    def __init__(self, refuse: Sequence[int] = (), late: Sequence[int] = ()) -> None:
        super().__init__()
        self.refuse, self.late = set(refuse), set(late)
        self.why = "考卷"
        self.asked: list[str] = []
        self.down = False  # 整個服務管理都查不到（已經開著的照跑）

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.asked.append(unit)
        card = int(unit[-1])
        if card in self.refuse:
            raise LaunchFailed(f"第 {card} 號卡的服務開不起來：{self.why}")
        if card in self.late:
            raise subprocess.TimeoutExpired("systemd-run", 90)
        super().launch(unit, argv, env=env, cwd=cwd)

    def is_active(self, unit: str) -> bool:
        if self.down or int(unit[-1]) in self.late:
            raise LaunchFailed("服務管理沒有回應")
        return super().is_active(unit)

    def active_units(self) -> set[str]:
        if self.down:
            raise LaunchFailed("服務管理沒有回應")
        return super().active_units()


def _presets(launcher: FakeLauncher, index: int) -> set[str]:
    """第幾個開出去的服務，命令列交給搜尋的面從哪幾種樣板開始。"""
    argv = launcher.launched[index][1]
    return set(argv[argv.index("--presets") + 1].split(",")) - {"none"}


def _cards_used(launcher: FakeLauncher) -> list[int]:
    return [int(argv[argv.index("--gpu-index") + 1]) for _, argv, _, _ in launcher.launched]


def _saved(data_dir: Path) -> dict[str, GradientJob]:
    return {folder.name: GradientJob.model_validate_json((folder / "job.json").read_text(encoding="utf-8"))
            for folder in (data_dir / "gradient").iterdir() if (folder / "job.json").is_file()}


def _folders(data_dir: Path) -> int:
    return sum(path.is_dir() for path in (data_dir / "gradient").iterdir())


def _known_surrogate(data_dir: Path) -> None:
    """替身說明檔寫成合法的（有摘要），跑過沒有才比得出來。"""
    manifest_path(surrogate_path(data_dir, _scheme())).write_text(json.dumps({"manifest_sha256": DIGEST}), encoding="utf-8")


def _done(data_dir: Path, launcher: FakeLauncher, view: Record, value: float = 3.0, settings: str = SETTINGS.full_fingerprint) -> None:
    """把一跑演成搜尋做完了：資料夾、結果檔（分數 ``value``）、狀態檔、記了替身摘要、計算程式與設定（``settings``）指紋的
    ``project.json``、離開碼 0。

    狀態檔那一格是換材料之前的分數，故意寫成高低相反的（真的搜尋也會這樣）：拿錯格的就標錯邊。"""
    folder = data_dir / "gradient" / str(view["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text(json.dumps({
        "surrogate_manifest_sha256": DIGEST, "template_settings_fingerprint": settings,
        "program_fingerprint": calculation_fingerprint(capabilities_path=config_path("capabilities.toml"))}), encoding="utf-8")
    (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"state": "finished", "last_value": 9.0 - value}), encoding="utf-8")
    (folder / folder_files.RESULT_FILE).write_text(json.dumps({"value": value}), encoding="utf-8")
    _finish(data_dir, launcher, view, 0)


def _views(jobs: GradientJobs) -> list[Record]:
    return cast(list[Record], jobs.listing()["jobs"])


def _listed_now(jobs: GradientJobs, repeat: Repeat = "all", request: GradientRequest = AUTO) -> tuple[SeenRun, ...]:
    """按那一顆時畫面現在列的：上面那一行，「只跑沒跑過的」是提醒那一格；畫面列不出來就是空的。"""
    jobs.cards.now()  # 剛更新過的畫面
    auto = cast(Record, jobs.preview(NAME, request).get("auto", {"runs": []}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    line = tuple(SeenRun.model_validate(run) for run in cast(list[Record], auto["runs"]))
    if repeat != "new":
        return line
    with pytest.raises(RepeatFound) as asked:
        jobs.start(NAME, request, auto=True, repeat="ask", seen=line)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    offered = cast(dict[str, list[Record]], cast(Record, asked.value.extra()["repeat"])["runs"])
    return tuple(SeenRun.model_validate(run) for run in offered["new"])


def _auto(jobs: GradientJobs, repeat: Repeat = "all", request: GradientRequest = AUTO) -> Record:
    """看著畫面現在列的按「自動」。"""
    return jobs.start(NAME, request, auto=True, repeat=repeat, seen=_listed_now(jobs, repeat, request))  # type: ignore[attr-defined, no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


# ---- 分卡 ----

def test_two_free_cards_open_two_different_starts(tmp_path: Path) -> None:
    """抓兩張空卡時只開一份、兩份起點一樣、落在同一張卡，或各拿各的替身。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = _auto(jobs)
    assert _cards_used(launcher) == [0, 1]
    assert (_presets(launcher, 0), _presets(launcher, 1)) == ({FIRST}, {SECOND})
    saved = _saved(data_dir)
    assert len(saved) == 2 and {job.group for job in saved.values()} == {view["group"]}
    one, two = (saved[unit.split("-")[2]] for unit, _, _, _ in launcher.launched)
    assert one.surrogate == two.surrogate and one.plan.fixed_surfaces == two.plan.fixed_surfaces
    assert one.plan.allowed == two.plan.allowed and one.plan.max_depths == two.plan.max_depths
    assert one.start_from is not None and two.start_from is not None
    assert set(one.start_from) == set(two.start_from) == {"x0@r0_c0", "x0@r1_c1"} and one.start_from != two.start_from
    for job_id in saved:
        assert (data_dir / "gradient" / job_id / "scheme.json").read_bytes() == (data_dir / "schemes" / f"{NAME}.json").read_bytes()


def test_the_preview_says_what_auto_will_open(tmp_path: Path) -> None:
    """抓畫面寫的「哪張卡從哪種材料開始」跟真的開出去的不一樣。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    said = [(run["card"], {family for family in cast(list[str | None], run["start"]) if family is not None})
            for run in cast(list[Record], auto["runs"])]
    assert said == [(0, {FAMILIES[0]}), (1, {FAMILIES[1]})] and auto["why"] is None


@pytest.mark.parametrize("taken", [0, 1])
def test_one_free_card_is_really_used(tmp_path: Path, taken: int) -> None:
    """抓只剩一張空卡時「自動」照整機忙碌擋住，或跑去忙的那張；忙的是別的方案，這份照設定的起點。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    launcher.active.add(f"aosr-gradient-{'a' * 32}-0-gpu{taken}")  # 別的資料夾開的搜尋
    jobs = _jobs(data_dir, launcher, Cards(2))
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert auto["why"] == f"卡 {taken + 1} 在用" and [run["card"] for run in cast(list[Record], auto["runs"])] == [1 - taken]
    _auto(jobs)
    assert _cards_used(launcher) == [1 - taken] and _presets(launcher, 0) == {FIRST}


@pytest.mark.parametrize("running", [1, 2])
@pytest.mark.parametrize("taken", [0, 1])
def test_the_free_card_takes_the_start_that_is_not_running(tmp_path: Path, taken: int, running: int) -> None:
    """抓忙的那張正在跑同一份的某一種起點，空的這張又開一份一樣的。兩種先後、兩張卡都考；兩份算同一次。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    second = GradientRequest(family=FAMILIES[1]) if running == 2 else AUTO
    held = jobs.start(NAME, second.model_copy(update={"gpu_index": taken}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    if running == 2:  # 第 2 種起點單獨在跑：把另一份停掉的樣子，直接把紀錄的起點家族換成使用者設定的那種
        path = data_dir / "gradient" / str(held["job_id"]) / "job.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["plan"]["request"]["family"], document["plan"]["family"] = None, FAMILIES[0]
        path.write_text(json.dumps(document), encoding="utf-8")
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert auto["why"] == f"卡 {taken + 1} 正在跑另一個起點"
    _auto(jobs)
    assert _cards_used(launcher) == [taken, 1 - taken]
    assert _presets(launcher, 1) == ({SECOND} if running == 1 else {FIRST})
    assert len({view["group"] for view in _views(jobs)}) == 1


@pytest.mark.parametrize("card", [0, 1])
def test_a_chosen_card_runs_one_with_the_users_start(tmp_path: Path, card: int) -> None:
    """抓選了「卡 1」「卡 2」還開兩份，或改掉使用者設定的起點。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    view = _jobs(data_dir, launcher, Cards(2)).start(NAME, GradientRequest(gpu_index=card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _cards_used(launcher) == [card] and _presets(launcher, 0) == {FIRST}
    assert "not_opened" not in view and _folders(data_dir) == 1


def test_no_card_free_opens_nothing_and_says_which(tmp_path: Path) -> None:
    """抓兩張都忙還開、留下資料夾，或把兩份搜尋講成「整台只跑一件」。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    launcher.active.update({f"aosr-gradient-{'a' * 32}-0-gpu0", f"aosr-gradient-{'b' * 32}-0-gpu1"})
    before = _files(data_dir)
    with pytest.raises(JobBusy, match="每張卡都有搜尋在跑"):
        _auto(jobs)
    launcher.active = {f"aosr-gradient-{'a' * 32}-1"}  # 終點佔整台
    with pytest.raises(JobBusy, match="整台機器同時只跑一跑"):
        _auto(jobs)
    assert launcher.launched == [] and _files(data_dir) == before


def test_an_uncounted_machine_is_refused_not_quietly_given_one_run(tmp_path: Path) -> None:
    """抓按下去那一刻數不到卡，「自動」默默改成佔整台的一份；數得到了再按就開兩份。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(None)
    jobs = _jobs(data_dir, launcher, cards)
    with pytest.raises(CardRefused, match="數不出這台有幾張顯卡"):
        _auto(jobs)
    assert launcher.launched == [] and _folders(data_dir) == 0
    cards.answer = 2
    _auto(jobs)
    assert _cards_used(launcher) == [0, 1]


def test_one_card_machine_is_unchanged(tmp_path: Path) -> None:
    """控制組：一張卡時預覽沒有多的格子，開跑不帶卡號、紀錄檔不多一格。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(1))
    assert "auto" not in jobs.preview(NAME, AUTO)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    view = jobs.start(NAME, AUTO)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    (unit, argv, _, _), = launcher.launched
    assert unit == f"aosr-gradient-{view['job_id']}-0" and "--gpu-index" not in argv
    document = json.loads((data_dir / "gradient" / str(view["job_id"]) / "job.json").read_text(encoding="utf-8"))
    assert set(document) == {"schema_version", "job_id", "scheme_id", "created_at", "plan", "surrogate", "steps"}
    assert not {"group", "start_from", "not_opened"} & set(view)


# ---- 沒有第 2 份 ----

def _allow(data_dir: Path, *allowed: str) -> None:
    zones = {"x0": {"r0_c0": ZoneDesign(mode="search", allowed=allowed)}}
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), _scheme())


def test_a_ticked_finished_product_means_one_run_and_a_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """可用清單勾了指定成品：替身是用第 1 份的起點核指定成品的，第 2 份會被說要重建，所以只跑一份、畫面講原因（協調者 12-22 定）。"""
    monkeypatch.setattr(gradient_jobs, "_not_trained", lambda *args: None)
    monkeypatch.setattr(gradient_jobs, "_unchecked", lambda *args: None)
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _allow(data_dir, FAMILIES[1], FAMILIES[2], FIRST)  # 第一種材料沒勾，它的那一款才算指定成品（勾了就併進那一種）
    jobs = _jobs(data_dir, launcher, Cards(2))
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert auto["why"] == "可用清單有指定成品" and len(cast(list[Record], auto["runs"])) == 1
    _auto(jobs)
    assert _cards_used(launcher) == [0] and _presets(launcher, 0) == {SECOND}
    with pytest.raises(JobBusy, match="正在跑同樣的搜尋，可用清單有指定成品"):  # 連按不會在另一張卡再開一份一樣的
        _auto(jobs)
    assert len(launcher.launched) == 1 and _folders(data_dir) == 1
    assert cast(Record, jobs.preview(NAME, AUTO)["auto"])["runs"] == []  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_adjustable_materials_only_still_open_two(tmp_path: Path) -> None:
    """控制組：只勾可調材料的方案照樣兩份，第 2 份只用勾了的。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _allow(data_dir, FAMILIES[0], FAMILIES[2])
    _auto(_jobs(data_dir, launcher, Cards(2)))
    assert _cards_used(launcher) == [0, 1]
    assert (_presets(launcher, 0), _presets(launcher, 1)) == ({FIRST}, {SETTINGS.family[2].template_preset})


def test_mirrored_zones_keep_one_start_in_both_runs(tmp_path: Path) -> None:
    """左右成對的兩區：兩份的命令列都帶著那一對，而且兩區從同一種材料開始（起點不同命令列會拒收）。"""
    document = _scheme().model_dump(mode="json")
    for speaker in document["speakers"].values():
        speaker["y"] += 0.1
    for point in document["receiver_set"]["points"]:
        point["position_m"][1] += 0.1  # 喇叭與座位往旁邊挪 10 公分：對稱軸剛好在房間正中
    scheme = type(_scheme()).model_validate(document)
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": {
        "r0_c0": ZoneDesign(mode="search"), "r0_c1": ZoneDesign(mode="search")}}), scheme)
    _place_surrogate(data_dir, scheme)
    _auto(_jobs(data_dir, launcher, Cards(2)))
    assert _cards_used(launcher) == [0, 1]
    for index, expected in enumerate((FIRST, SECOND)):
        argv, plan = launcher.launched[index][1], next(job.plan for job in _saved(data_dir).values() if job.plan.request.gpu_index == index)
        assert plan.ties and argv[argv.index("--tie") + 1] == "=".join(plan.ties[0])
        assert {plan.presets[plan.surfaces.index(face)] for face in plan.ties[0]} == {expected}


def test_nothing_to_swap_means_one_run(tmp_path: Path) -> None:
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _allow(data_dir, FAMILIES[0])
    jobs = _jobs(data_dir, launcher, Cards(2))
    assert cast(Record, jobs.preview(NAME, AUTO)["auto"])["why"] == "沒有別的材料可換"  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _auto(jobs)
    assert _cards_used(launcher) == [0]


# ---- 一份開不起來、連按 ----

@pytest.mark.parametrize("bad", [0, 1])
def test_one_that_cannot_open_does_not_stop_the_other(tmp_path: Path, bad: int) -> None:
    """抓一份開不起來就整個報錯、已開的被停、留半套資料夾，或沒講原因。再按一次只補開那一份，兩份仍算同一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[bad])
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = _auto(jobs)
    assert [int(unit[-1]) for unit in launcher.active] == [1 - bad] and launcher.stopped == []
    assert len(_views(jobs)) == 1 and _folders(data_dir) == len(_saved(data_dir)) == 2 == len(launcher.asked)  # 送過的留著，清單不列
    lost = cast(Record, view["not_opened"])
    assert lost["card"] == bad and f"第 {bad} 號卡的服務開不起來" in str(lost["detail"])
    assert lost["start_from"] and lost["start_from"] != view["start_from"]
    assert _views(jobs)[0]["not_opened"] == lost  # 重開網頁、別的分頁都看得到
    launcher.refuse.clear()
    _auto(jobs)
    assert sorted(_cards_used(launcher)) == [0, 1] and len({view["group"] for view in _views(jobs)}) == 1
    assert _presets(launcher, 0) != _presets(launcher, 1)


def test_both_failing_does_not_block_the_next_try(tmp_path: Path) -> None:
    """抓兩份都沒開始的紀錄擋住下一次、混進新的那一次，或失敗幾次清單就多幾列。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[0, 1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    for _ in range(2):
        with pytest.raises(LaunchFailed, match="開不起來"):
            _auto(jobs, "ask")
        assert len({view["group"] for view in _views(jobs)}) == 1 and launcher.active == set()
        assert jobs.listing()["busy"] is None and jobs.listing()["busy_problem"] is None
    launcher.refuse.clear()
    _auto(jobs, "ask")
    _one_group(jobs, launcher)
    assert len(_saved(data_dir)) == 6  # 送過的一份都沒刪


def test_an_unanswered_launch_is_kept_and_not_opened_again(tmp_path: Path) -> None:
    """抓開服務沒回應（可能真的在跑）就把資料夾刪掉、或自己再開一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    view = _auto(_jobs(data_dir, launcher, Cards(2)))
    assert _folders(data_dir) == 2 and len(launcher.asked) == 2 and "not_opened" not in view


def test_a_disk_error_before_opening_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓第 2 份的快照寫不進去時第 1 份已經開了、或留下沒有紀錄檔的資料夾。"""
    from aosr.gui import gradient_records, gradient_start

    data_dir, launcher = _data(tmp_path), FakeLauncher()
    written: list[Path] = []
    real = gradient_records.write_snapshot_atomic

    def full(path: Path, text: str) -> None:
        if written:
            raise OSError("磁碟滿了")
        written.append(path)
        real(path, text)

    monkeypatch.setattr(gradient_start, "write_snapshot_atomic", full)
    with pytest.raises(OSError, match="磁碟滿了"):
        _auto(_jobs(data_dir, launcher, Cards(2)))
    assert written and launcher.launched == [] and _folders(data_dir) == 0


def test_pressing_twice_at_once_opens_two_in_total(tmp_path: Path) -> None:
    """抓連按兩次（兩個請求同時到）開出三、四份。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs, refused = _jobs(data_dir, launcher, Cards(2)), []
    listed = _listed_now(jobs)

    def press() -> None:
        try:
            jobs.start(NAME, AUTO, auto=True, repeat="ask", seen=listed)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        except JobBusy as error:
            refused.append(error)

    threads = [threading.Thread(target=press) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert _cards_used(launcher) == [0, 1] and len(refused) == 3 and _folders(data_dir) == 2


# ---- 同樣的跑過了 ----

def _two_done(tmp_path: Path, *, only: int | None = None) -> tuple[Path, FakeLauncher, GradientJobs, list[Record]]:
    """兩種起點都跑完（或只跑完第 ``only`` 種）的資料夾。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(2))
    _auto(jobs)
    views = sorted(_views(jobs), key=lambda view: str(cast(list[Record], view["steps"])[0]["unit"])[-1])
    for which, view in enumerate(views, start=1):
        if only in (None, which):
            _done(data_dir, launcher, view, value=float(which))
        else:
            launcher.active.discard(str(cast(list[Record], view["steps"])[0]["unit"]))  # 沒跑完就不見了：不算跑過
    return data_dir, launcher, jobs, views


def test_both_done_asks_first_and_opens_nothing(tmp_path: Path) -> None:
    """抓同樣的搜尋跑完了，再按一次默默再跑幾小時、得到一樣的結果。照樣再跑仍開兩份，算新的一次。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path)
    before = _files(data_dir)
    with pytest.raises(RepeatFound, match="兩份都跑過了，再跑會得到一樣的結果") as asked:
        _auto(jobs, "ask")
    modes = cast(dict[str, list[str]], views[0]["plan"])["modes"]  # 沒在挑的面是空的
    both = [{"card": card, "start": [family if mode == "search" else None for mode in modes]} for card, family in enumerate(FAMILIES[:2])]
    assert asked.value.extra() == {"repeat": {
        "done": [{"which": 1, "job_id": views[0]["job_id"]}, {"which": 2, "job_id": views[1]["job_id"]}], "fresh": [],
        "runs": {"all": both, "new": []}}}
    with pytest.raises(ActionRefused, match="沒有還沒跑過的起點"):
        _auto(jobs, "new")
    assert len(launcher.launched) == 2 and _files(data_dir) == before
    again = _auto(jobs, "all")
    assert len(launcher.launched) == 4 and again["group"] != views[0]["group"]


@pytest.mark.parametrize("done", [1, 2])
def test_one_done_can_run_only_the_other(tmp_path: Path, done: int) -> None:
    """抓兩份裡只有一份跑過時：沒提醒、或「只跑沒跑過的」又開了跑過的那份。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path, only=done)
    with pytest.raises(RepeatFound, match="其中一份跑過了") as asked:
        _auto(jobs, "ask")
    assert (list(asked.value.found), asked.value.fresh) == ([done], (3 - done,)) and len(launcher.launched) == 2
    _auto(jobs, "new")
    assert len(launcher.launched) == 3 and _presets(launcher, 2) == ({SECOND} if done == 1 else {FIRST})


@pytest.mark.parametrize("cards", [1, 2])
def test_a_single_run_is_asked_about_too(tmp_path: Path, cards: int) -> None:
    """一張卡的電腦、或指定了卡：同一份跑完再按也先問；照樣再跑就開。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(cards))
    request = AUTO if cards == 1 else GradientRequest(gpu_index=1)
    _done(data_dir, launcher, jobs.start(NAME, request, repeat="ask"))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(RepeatFound, match="這一份跑過了，再跑會得到一樣的結果"):
        jobs.start(NAME, request, repeat="ask")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    if cards == 2:  # 換一張卡也是同一份
        with pytest.raises(RepeatFound):
            jobs.start(NAME, GradientRequest(gpu_index=0), repeat="ask")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    jobs.start(NAME, request, repeat="all")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert len(launcher.launched) == 2


@pytest.mark.parametrize("changed", ["surrogate", "program", "settings", "no_settings", "steps", "scheme", "design", "unfinished", "old_record"])
def test_only_the_very_same_search_counts(tmp_path: Path, changed: str) -> None:
    """抓輸入其實不同（替身重建、程式換過、步數、方案或做法改過）、沒跑完、或舊紀錄比不出來時，也說「會得到一樣的結果」。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(1))
    view = jobs.start(NAME, AUTO)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    request = AUTO
    if changed == "unfinished":
        launcher.active.clear()
    else:
        _done(data_dir, launcher, view)
    project = data_dir / "gradient" / str(view["job_id"]) / "root" / ("f" * 32) / folder_files.PROJECT_FILE
    if changed == "surrogate":
        manifest_path(surrogate_path(data_dir, _scheme())).write_text(json.dumps({"manifest_sha256": "e" * 64}), encoding="utf-8")
    elif changed == "program":
        project.write_text(json.dumps(json.loads(project.read_text(encoding="utf-8")) | {"program_fingerprint": "0" * 64}), encoding="utf-8")
    elif changed in ("settings", "no_settings"):  # 設定換過，或沒記設定指紋的舊紀錄（#2081 審查 R7）
        document = json.loads(project.read_text(encoding="utf-8"))
        del document["template_settings_fingerprint"]
        other = {"template_settings_fingerprint": "0" * 64} if changed == "settings" else {}
        project.write_text(json.dumps(document | other), encoding="utf-8")
    elif changed == "old_record":
        project.write_text("{}", encoding="utf-8")
    elif changed == "steps":
        request = GradientRequest(max_steps=7)
    elif changed == "scheme":
        path = data_dir / "schemes" / f"{NAME}.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif changed == "design":
        _allow(data_dir, FAMILIES[0], FAMILIES[1])
    jobs.start(NAME, request, repeat="ask")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert len(launcher.launched) == 2


def test_writing_the_default_step_count_is_still_the_same_search(tmp_path: Path) -> None:
    """抓把預設步數明寫出來就當成不同的搜尋（結果一樣，要提醒）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(1))
    _done(data_dir, launcher, jobs.start(NAME, AUTO))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(RepeatFound):
        jobs.start(NAME, GradientRequest(max_steps=SETTINGS.descent.max_steps), repeat="ask")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


# ---- 先建替身、建好自動開 ----

def test_after_a_build_both_open_by_themselves_once(tmp_path: Path) -> None:
    """抓缺替身時按「自動」，建好只開一份、或開兩輪；網頁重開也不再開。"""
    data_dir, launcher = _bare_data(tmp_path, surrogate=False), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)

    def view() -> Record:
        return cast(Record, prepare.status()["prepare"])
    try:
        build = cast(Record, prepare.start(NAME, AUTO, auto=True, repeat="ask", seen=_listed_now(jobs))["build"])
        assert len(launcher.launched) == 1 and "gpu" not in launcher.launched[0][0]  # 建替身只做一次、佔整台
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, str(build["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: view()["state"] != "preparing")
        assert view()["state"] == "started" and [unit[-5:] for unit, _, _, _ in launcher.launched[1:]] == ["-gpu0", "-gpu1"]
        saved = _saved(data_dir)
        assert len(saved) == 2 and view()["job_id"] in saved and len({job.group for job in saved.values()}) == 1
        for _ in range(3):
            prepare.status()
    finally:
        prepare.close()
    reopened = GradientPrepare(_jobs(data_dir, launcher, Cards(2)), SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        reopened.status()
        assert len(launcher.launched) == 3
    finally:
        reopened.close()


def test_a_build_without_auto_opens_one_and_writes_no_new_field(tmp_path: Path) -> None:
    """控制組：沒按「自動」的準備，建好只開一份，準備紀錄檔不多一格。"""
    data_dir, launcher = _bare_data(tmp_path, surrogate=False), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        build = cast(Record, prepare.start(NAME, AUTO)["build"])
        assert "auto_cards" not in json.loads((data_dir / "gradient" / "prepare.json").read_text(encoding="utf-8"))
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, str(build["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: cast(Record, prepare.status()["prepare"])["state"] == "started")
        assert len(launcher.launched) == 2 and "gpu" not in launcher.launched[1][0]
    finally:
        prepare.close()


@pytest.mark.parametrize("when", ["before", "inside"])
@pytest.mark.parametrize("choice", ["all", "new"])
def test_a_confirmed_choice_never_turns_into_a_build(tmp_path: Path, choice: Literal["all", "new"], when: str,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """第 2 輪 R2：提醒列了要開哪幾份，按下去時替身已經不能用：抓默默改成重建、建好兩份都開。沒帶確認的那一按照舊先建。"""
    data_dir, launcher, jobs, _views_done = _two_done(tmp_path, only=1)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        with pytest.raises(RepeatFound) as asked:
            prepare.start(NAME, AUTO, auto=True, repeat="ask", seen=_listed_now(jobs))
        listed = cast(dict[str, list[Record]], cast(Record, asked.value.extra()["repeat"])["runs"])[choice]
        if when == "before":  # 別份工作剛被開跑閘門拒收：這一格替身要重建
            monkeypatch.setattr(prepare, "slot_refused", lambda slot: True)
        else:  # 替身檔不見了
            surrogate_path(data_dir, _scheme()).unlink()
        before = _files(data_dir)
        with pytest.raises(ActionRefused, match="替身要重建，這次沒有開跑"):
            prepare.start(NAME, AUTO, auto=True, repeat=choice, seen=tuple(SeenRun.model_validate(run) for run in listed))
        assert len(launcher.launched) == 2 and _files(data_dir) == before
        assert prepare.start(NAME, AUTO, auto=True, repeat="ask", seen=_listed_now(jobs))["preparing"] is True
        assert len(launcher.launched) == 3 and "surrogate" in launcher.launched[2][0]
    finally:
        prepare.close()


# ---- 舊紀錄、接續被擋 ----

def test_old_records_still_read(tmp_path: Path) -> None:
    """抓舊的工作紀錄、準備紀錄（沒有這次加的幾格）讀不進來。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    path = data_dir / "gradient" / str(view["job_id"]) / "job.json"
    old = {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key not in ("batch", "start_from")}
    path.write_text(json.dumps(old), encoding="utf-8")
    (item,) = _views(jobs)
    assert item["job_id"] == view["job_id"] and "start_from" not in item
    pending = PendingPrepare(scheme_id=NAME, request=AUTO, input_version="v", build_id="b" * 32, created_at=1.0)
    assert "auto_cards" not in pending.model_dump_json()
    assert PendingPrepare.model_validate_json(pending.model_dump_json()).auto_cards is False


def test_a_blocked_resume_names_its_own_card(tmp_path: Path) -> None:
    """#2081 留言第 1 點：舊的一跑在 0 號卡，接續被擋時要講是那張卡上有別的在跑，不是整台、也不是現在選的那張。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    old = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = data_dir / "gradient" / str(old["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    launcher.active.clear()
    jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(JobBusy, match="卡 1 正在跑別的搜尋") as busy:
        jobs.resume(str(old["job_id"]))
    assert busy.value.extra()["busy_card"] == 0
    launcher.active = {f"aosr-gradient-{'a' * 32}-1"}  # 佔整台的（終點）：不能說成某一張卡
    with pytest.raises(JobBusy, match="整台機器同時只跑一跑") as whole:
        jobs.resume(str(old["job_id"]))
    assert "busy_card" not in whole.value.extra()


# ---- 審查第 1 輪：比分數（R1、N1） ----

@pytest.mark.parametrize("card", [None, 0])
def test_an_old_run_in_the_pair_shows_its_own_result(tmp_path: Path, card: int | None) -> None:
    """R1：抓沒有卡號、沒記起點的舊紀錄併進同一次之後，交不出起點與最終分數（畫面就拿進度裡的分數比、標錯邊）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(2))
    old = jobs.start(NAME, GradientRequest(gpu_index=card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _done(data_dir, launcher, old, value=3.1)
    path = data_dir / "gradient" / str(old["job_id"]) / "job.json"
    kept = {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key not in ("start_from", "started_with")}
    path.write_text(json.dumps(kept), encoding="utf-8")
    fresh = _auto(jobs, "new")
    _done(data_dir, launcher, fresh, value=3.25)
    shown = {str(view["job_id"]): view for view in _views(jobs)}
    first, second = shown[str(old["job_id"])], shown[str(fresh["job_id"])]
    assert first["group"] == second["group"]
    assert [view["score"] for view in (first, second)] == [{"value": value, "final": True, "unreadable": False} for value in (3.1, 3.25)]
    starts = cast(dict[str, str], first["start_from"])
    assert starts and set(starts) == set(cast(dict[str, str], second["start_from"])) and starts != second["start_from"]
    assert jobs.get(str(old["job_id"]))["score"] == first["score"]  # 下面細節那一塊讀的是同一個
    kept["plan"]["presets"] = ["沒這一款"] * len(kept["plan"]["presets"])
    path.write_text(json.dumps(kept), encoding="utf-8")
    assert jobs.get(str(old["job_id"]))["start_from"] == {}  # 算不出來：空的，畫面寫「起點未記錄」


@pytest.mark.parametrize("content", ["{", "{}", '{"value": NaN}', None])
def test_a_run_whose_result_cannot_be_read_has_no_score(tmp_path: Path, content: str | None) -> None:
    """N1：抓結果檔壞了、沒有分數或不見了，就退回進度裡的分數（6.0）來比。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path)
    result = next((data_dir / "gradient" / str(views[0]["job_id"])).rglob(folder_files.RESULT_FILE))
    if content is None:
        result.unlink()
    else:
        result.write_text(content, encoding="utf-8")
    shown = {view["job_id"]: view["score"] for view in _views(jobs)}
    assert shown[views[0]["job_id"]] == {"value": None, "final": False, "unreadable": True}
    assert shown[views[1]["job_id"]] == {"value": 2.0, "final": True, "unreadable": False}


# ---- 審查第 1 輪：確認了什麼、什麼叫一樣（R2、R7） ----

def _confirm(jobs: GradientJobs, choice: Literal["all", "new"], asked: RepeatFound) -> Record:
    """按提醒裡的一顆，帶著提醒當時列出來的那幾份。"""
    listed = cast(Record, asked.extra()["repeat"])["runs"]
    seen = [SeenRun.model_validate(run) for run in cast(dict[str, list[Record]], listed)[choice]]
    return jobs.start(NAME, AUTO, auto=True, repeat=choice, seen=seen)  # type: ignore[attr-defined, no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def _ask(jobs: GradientJobs) -> RepeatFound:
    with pytest.raises(RepeatFound) as asked:
        _auto(jobs, "ask")
    return asked.value


def test_a_card_that_frees_up_after_the_question_opens_nothing_extra(tmp_path: Path) -> None:
    """R2：提醒列的是一份（另一張卡在跑），按下去之前那張剛好空出來：抓看到一份、開出兩份。列出新的再問，再按才開。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path, only=2)
    launcher.active.add(str(cast(list[Record], views[0]["steps"])[0]["unit"]))  # 第 1 份還在跑
    asked = _ask(jobs)
    _done(data_dir, launcher, views[0], value=1.0)
    before = _files(data_dir)
    with pytest.raises(RepeatFound, match="能用的卡剛變了，還沒開跑；兩份都跑過了") as again:
        _confirm(jobs, "all", asked)
    assert len(launcher.launched) == 2 and _files(data_dir) == before
    runs = cast(dict[str, list[Record]], cast(Record, again.value.extra()["repeat"])["runs"])
    assert [run["card"] for run in runs["all"]] == [0, 1] and runs["new"] == []
    _confirm(jobs, "all", again.value)
    assert len(launcher.launched) == 4 and _cards_used(launcher)[2:] == [0, 1]


@pytest.mark.parametrize("choice", ["all", "new"])
def test_a_card_that_gets_busy_after_the_question_opens_nothing_else(tmp_path: Path, choice: Literal["all", "new"]) -> None:
    """R2 的另一個方向：提醒時兩張都空，按下去之前卡 1 被別人用了：抓改開別的、開在別張卡，或只開一半。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path, only=1)
    asked = _ask(jobs)
    launcher.active.add(f"aosr-gradient-{'a' * 32}-0-gpu0")
    before = _files(data_dir)
    with pytest.raises(RepeatFound, match="能用的卡剛變了") as again:
        _confirm(jobs, choice, asked)
    assert len(launcher.launched) == 2 and _files(data_dir) == before
    _confirm(jobs, choice, again.value)
    assert _cards_used(launcher)[2:] == [1] and _presets(launcher, 2) == ({FIRST} if choice == "all" else {SECOND})


def test_a_start_taken_after_the_question_is_not_swapped_for_the_one_already_run(tmp_path: Path) -> None:
    """R2：選了「只跑沒跑過的」，別的分頁先把它開走了：抓改成重跑跑過的那份。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path, only=1)
    asked = _ask(jobs)
    _confirm(jobs, "new", asked)
    with pytest.raises(ActionRefused):
        _confirm(jobs, "new", asked)
    assert len(launcher.launched) == 3


def _with_settings(data_dir: Path, launcher: FakeLauncher, steps: int) -> tuple[GradientJobs, str]:
    """用另一份搜尋設定（換樣板步數 ``steps``）的網頁，與那份設定的指紋。"""
    path = data_dir / f"settings-{steps}.toml"
    path.write_text(_settings_text({"retune.steps": steps}), encoding="utf-8")
    jobs = GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=lambda: 2, settings_path=path)
    return jobs, load_material_gradient_settings(path).full_fingerprint


@pytest.mark.parametrize("state", ["done", "running"])
def test_a_run_with_other_settings_is_another_search(tmp_path: Path, state: str) -> None:
    """R7：抓設定不同的搜尋被說成「會得到一樣的結果」、當成已經在跑的那一份，或併成同一次比高低。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    old_page, fingerprint = _with_settings(data_dir, launcher, SETTINGS.retune.steps + 1)
    assert fingerprint != SETTINGS.full_fingerprint
    old = old_page.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    if state == "done":
        _done(data_dir, launcher, old, settings=fingerprint)
    jobs = _jobs(data_dir, launcher, Cards(2))
    _auto(jobs, "ask")
    assert _presets(launcher, 1) == {FIRST} and len(launcher.launched) == (3 if state == "done" else 2)
    assert [view["group"] for view in _views(jobs)].count(old["group"]) == 1


@pytest.mark.parametrize("allowed", [(), (FAMILIES[0], FAMILIES[1]), (FAMILIES[0], "my_rock")])
@pytest.mark.parametrize("steps", [None, 7])
def test_the_page_computes_the_same_settings_fingerprint_as_the_search(tmp_path: Path, allowed: tuple[str, ...], steps: int | None) -> None:
    """R7：網頁算的設定指紋要跟命令列記的同一個：有使用者材料（用得到、用不到）、改過步數都一樣，不然同樣的搜尋永遠不提醒。"""
    from aosr.gui.gradient_same import engine_settings  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    data_dir, launcher = _data(tmp_path), FakeLauncher()
    entry = _optimizable(id="my_rock")
    user_library_path(data_dir).write_text(dump_user_library((entry,)), encoding="utf-8")
    if allowed:
        zones = {"x0": {key: ZoneDesign(mode="search", allowed=allowed) for key in ("r0_c0", "r0_c1", "r1_c0", "r1_c1")}}
        write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), _scheme())
    jobs = _jobs(data_dir, launcher, Cards(2))
    _text, scheme, design = jobs.inputs(NAME)
    plan, _materials, entries = jobs.plan(scheme, design, GradientRequest(max_steps=steps))
    args = argparse.Namespace(materials=user_library_path(data_dir), presets=list(plan.presets), max_steps=steps, settings_fingerprint=None)
    _found, settings, _snapshot, _digest = cli._start_materials(args, config_path("material_gradient.toml"), dict(plan.allowed),  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                                                names=plan.surfaces, fixed=plan.fixed_surfaces)
    assert engine_settings(jobs.search_settings(), plan, plan.presets, entries).full_fingerprint == settings.full_fingerprint


# ---- 審查第 1 輪：沒真的開始的那一份（R3、R4、R5） ----

def _one_group(jobs: GradientJobs, launcher: FakeLauncher) -> None:
    """補開之後該有的樣子：清單上就兩份、兩張卡、兩種起點都在跑，同一次，也不再講沒開起來。"""
    views = _views(jobs)
    assert len(views) == 2 and len({view["group"] for view in views}) == 1
    assert {str(cast(list[Record], view["steps"])[0]["unit"]) for view in views} == launcher.active
    assert sorted(unit[-1] for unit in launcher.active) == ["0", "1"]
    first, second = (cast(dict[str, str], view["start_from"]) for view in views)
    assert first != second and not any("not_opened" in view for view in views)


def test_refused_twice_then_opened_is_still_one_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R3：抓補開又失敗時多留一筆失敗的工作，佔走第二個位置，真的開成的那一份另成一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    first = _auto(jobs)
    for reason in ("記憶體不夠", "第二次換一個原因"):  # 畫面講最近一次的
        monkeypatch.setattr(launcher, "why", reason)
        with pytest.raises(LaunchFailed, match=reason):
            _auto(jobs, "ask")
        (view,) = _views(jobs)
        assert view["job_id"] == first["job_id"] and cast(Record, view["not_opened"])["detail"] == f"第 1 號卡的服務開不起來：{reason}"
    launcher.refuse.clear()
    _auto(jobs, "ask")
    _one_group(jobs, launcher)


@pytest.mark.parametrize(("error", "told"), [(OSError("磁碟滿了"), "磁碟滿了"), (KeyboardInterrupt(), "網頁中斷了，這一份還沒送出。")])
def test_a_retry_that_never_got_out_is_the_latest_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, told: str) -> None:
    """第 2 輪 R5：第一次被拒的紀錄留著；抓再補開時紀錄檔寫不進去或中斷，畫面還在講第一次的原因，或半份資料夾沒人收。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    first = _auto(jobs)
    launcher.refuse.clear()
    save = jobs._save

    def broken(job: GradientJob) -> None:
        if job.job_id not in _saved(data_dir):
            raise error
        save(job)
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_save", broken)
        with pytest.raises(type(error)):
            _auto(jobs, "ask")
    (view,) = _views(jobs)
    assert view["job_id"] == first["job_id"] and cast(Record, view["not_opened"])["detail"] == told
    _auto(jobs, "ask")
    _one_group(jobs, launcher)
    assert _folders(data_dir) == len(_saved(data_dir)) == 3


OUTCOMES = ("ok", "refused", "late")


@pytest.mark.parametrize("second", OUTCOMES)
@pytest.mark.parametrize("first", OUTCOMES)
def test_every_mix_of_outcomes_ends_as_one_pair(tmp_path: Path, first: str, second: str) -> None:
    """R5：兩份各為開成、開不起來、逾時不明，共九種。不明的時候清單照樣讀得到、不准再開；查明沒開始之後再按一次，
    清單只剩一次兩份，也不說「可以接續」。"""
    outcome = {0: first, 1: second}
    data_dir = _data(tmp_path)
    launcher = PickyLauncher(refuse=[card for card, what in outcome.items() if what == "refused"],
                             late=[card for card, what in outcome.items() if what == "late"])
    jobs = _jobs(data_dir, launcher, Cards(2))
    if "ok" in outcome.values():
        _auto(jobs)
    else:
        with pytest.raises(LaunchFailed):
            _auto(jobs)
    if "late" in outcome.values():
        shown = {cast(Record, cast(Record, view["plan"])["request"])["gpu_index"]: view for view in _views(jobs)}
        assert [shown[card]["state"] for card, what in outcome.items() if what == "late"] == ["unknown"] * list(outcome.values()).count("late")
        assert jobs.listing()["busy_problem"]
        for card, what in outcome.items():
            if what == "late":
                assert shown[card]["actions"] == {"stop": False, "resume": False, "endpoint": False}
        before = _files(data_dir)
        with pytest.raises(LaunchFailed):
            _auto(jobs, "ask")
        assert _files(data_dir) == before
    launcher.late.clear()  # 服務那一層好了：查明逾時的都沒開始
    launcher.refuse.clear()
    views = _views(jobs)
    assert not any("可以接續" in str(view["state_text"]) for view in views)
    if "ok" in outcome.values() and (first, second) != ("ok", "ok"):
        (view,) = views  # 沒開始的不單獨列，原因在另一份上
        assert view["state"] == "checking" and cast(Record, view["not_opened"])["card"] == (1 if first == "ok" else 0)
    if (first, second) != ("ok", "ok"):
        _auto(jobs, "ask")
    _one_group(jobs, launcher)


def test_a_late_launch_that_did_start_is_the_second_run(tmp_path: Path) -> None:
    """R5 的另一個結局：逾時的那份其實在跑：抓說成沒開起來、把它清掉，或又開一份。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    _auto(jobs)
    launcher.late.clear()
    launcher.active.add(launcher.asked[1])
    _one_group(jobs, launcher)
    with pytest.raises(JobBusy):
        _auto(jobs, "ask")
    assert len(launcher.asked) == 2


def _work(data_dir: Path, launcher: FakeLauncher, unit: str) -> list[Path]:
    """那個服務這一刻才起來：開輸出檔、寫下搜尋資料（跟真的一樣，不拿網頁的鎖）。回寫了哪些檔。"""
    launcher.active.add(unit)
    folder = data_dir / "gradient" / unit.split("-")[2]
    files = [folder / "steps" / "0.log", folder / "root" / ("f" * 32) / folder_files.PROJECT_FILE]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    return files


def test_a_launch_that_wakes_after_the_last_check_loses_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第 2 輪 R5：逾時的那份在最後一次檢查之後才起來、寫下輸出與搜尋資料：抓補開時把它的資料夾刪掉，或清單上看不到、停不掉。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    _auto(jobs)
    launcher.late.clear()
    late, remove, launch = launcher.asked[1], shutil.rmtree, launcher.launch
    wrote: list[Path] = []

    def wake() -> None:
        if not wrote:
            wrote.extend(_work(data_dir, launcher, late))

    def removing(path: Path, *, ignore_errors: bool = False) -> None:  # 刪之前那一瞬間
        wake()
        remove(path, ignore_errors=ignore_errors)

    def launching(unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:  # 不刪的話，補開之前那一瞬間
        wake()
        launch(unit, argv, env=env, cwd=cwd)
    monkeypatch.setattr(shutil, "rmtree", removing)
    monkeypatch.setattr(launcher, "launch", launching)
    _auto(jobs, "ask")
    assert wrote and all(path.is_file() for path in wrote)
    _seen_and_stopped(jobs, launcher, late)


def _seen_and_stopped(jobs: GradientJobs, launcher: FakeLauncher, unit: str) -> None:
    """晚到的那份在清單上、算同一次、停得掉。"""
    views = _views(jobs)
    (view,) = [view for view in views if view["job_id"] == unit.split("-")[2]]
    assert cast(Record, view["actions"])["stop"] is True and len({view["group"] for view in views}) == 1
    jobs.stop(str(view["job_id"]))
    assert unit in launcher.stopped or list((jobs._dir(str(view["job_id"])) / "root").rglob(folder_files.STOP_FILE))


def test_a_launch_counted_as_failed_that_wakes_later_is_shown_and_can_be_stopped(tmp_path: Path) -> None:
    """第 2 輪 R5：逾時、查到不在，記了「沒開起來」，之後服務才起來：抓它的資料夾已經刪了、清單上看不到、停不掉，或又開一份。"""
    class Slow(PickyLauncher):
        def is_active(self, unit: str) -> bool:
            return unit in self.active

    data_dir, launcher = _data(tmp_path), Slow(late=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = _auto(jobs)
    assert cast(Record, view["not_opened"])["detail"] == "啟動服務逾時，沒有回應" and len(_views(jobs)) == 1
    launcher.late.clear()
    launcher.active.add(launcher.asked[1])  # 還沒打開輸出檔
    with pytest.raises(JobBusy):
        _auto(jobs, "ask")
    assert len(launcher.asked) == 2 and "not_opened" not in _views(jobs)[0]
    _seen_and_stopped(jobs, launcher, launcher.asked[1])


@pytest.mark.parametrize("left", ["root", "log"])
def test_a_second_run_that_left_anything_is_never_cleared(tmp_path: Path, left: str) -> None:
    """抓清「沒開始的」時清掉真的跑過的：搜尋資料夾有東西、或服務寫過輸出檔的，查不到服務也留著、照樣列出來。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    jobs = _jobs(data_dir, launcher, Cards(2))
    _auto(jobs)
    launcher.late.clear()
    second = data_dir / "gradient" / launcher.asked[1].split("-")[2]
    kept = second / "root" / ("f" * 32) / folder_files.PROJECT_FILE if left == "root" else second / "steps" / "0.log"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("{}", encoding="utf-8")
    (view,) = [view for view in _views(jobs) if view["job_id"] == second.name]
    assert view["state"] == "interrupted" and cast(Record, view["actions"])["resume"] is (left == "root")
    assert ("可以接續" in str(view["state_text"])) is (left == "root")
    _auto(jobs, "ask")
    assert kept.is_file() and (second / "job.json").is_file()


def _crash(data_dir: str, when: str) -> None:
    """子行程裡跑：第一份的服務已經開了，第二份還沒送出（``between``）或剛記下、還沒開（``second``）就整個行程不見。"""
    class Interrupted(FakeLauncher):
        def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
            if self.launched:
                os._exit(73)
            super().launch(unit, argv, env=env, cwd=cwd)
            (Path(data_dir) / "first-unit").write_text(unit, encoding="utf-8")
            if when == "between":
                os._exit(73)

    _auto(_jobs(Path(data_dir), Interrupted(), Cards(2)))


@pytest.mark.parametrize("when", ["between", "second"])
def test_a_page_that_dies_between_the_two_says_so_and_adds_only_the_second(tmp_path: Path, when: str) -> None:
    """R4：抓兩份之間站台被中斷後，重開看不出還有一份沒送出、把第一份重開，或留下沒人管的資料夾。"""
    data_dir = _data(tmp_path)
    source = "import sys; from tests.engine.test_gui_gradient_two_starts import _crash; _crash(*sys.argv[1:])"
    died = subprocess.run([sys.executable, "-c", source, str(data_dir), when], cwd=Path(__file__).resolve().parents[2],
                          env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True, timeout=120)
    assert died.returncode == 73, died.stderr
    launcher, unit = FakeLauncher(), (data_dir / "first-unit").read_text(encoding="utf-8")
    launcher.active.add(unit)
    jobs = _jobs(data_dir, launcher, Cards(2))
    (view,) = _views(jobs)
    lost = cast(Record, view["not_opened"])
    assert lost["card"] == 1 and lost["start_from"] and lost["start_from"] != view["start_from"]
    assert lost["detail"] == ("網頁中斷了，這一份還沒送出。" if when == "between" else "開服務沒有回應，後來查明沒有開始。")
    _auto(jobs, "ask")
    assert _cards_used(launcher) == [1] and _presets(launcher, 0) == {SECOND}  # 只補第二份
    _one_group(jobs, launcher)
    assert _folders(data_dir) == len(_saved(data_dir)) == (2 if when == "between" else 3)  # 沒送出的半份清掉，送過的留著
