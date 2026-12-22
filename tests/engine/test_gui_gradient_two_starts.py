"""按一次「開始挑材料」，照空著的卡開一份或兩份起點不同的搜尋（#2081），伺服器端。

開服務那一層與卡數都是假的（``FakeLauncher``、:class:`Cards`），不碰顯卡；方案是考卷自編的房間。
「跑過同樣的」那幾題自己寫合法的替身說明檔與 ``project.json``（摘要、計算程式指紋），不真的跑搜尋。
"""
from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_jobs
from aosr.gui.gradient_cards import ActionRefused, CardRefused
from aosr.gui.gradient_jobs import GradientJob, GradientJobs, JobBusy, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PendingPrepare
from aosr.gui.gradient_start import RepeatFound
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _files, _jobs
from tests.engine.test_gui_gradient_jobs import NAME, STATUS, _data, _finish, _place_surrogate, _scheme
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until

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
        self.asked: list[str] = []

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.asked.append(unit)
        card = int(unit[-1])
        if card in self.refuse:
            raise LaunchFailed(f"第 {card} 號卡的服務開不起來")
        if card in self.late:
            raise subprocess.TimeoutExpired("systemd-run", 90)
        super().launch(unit, argv, env=env, cwd=cwd)

    def is_active(self, unit: str) -> bool:
        if int(unit[-1]) in self.late:
            raise LaunchFailed("服務管理沒有回應")
        return super().is_active(unit)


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


def _done(data_dir: Path, launcher: FakeLauncher, view: Record, value: float = 3.0) -> None:
    """把一跑演成搜尋做完了：資料夾、結果檔（分數 ``value``）、狀態檔、記了替身摘要與計算程式指紋的 ``project.json``、離開碼 0。

    狀態檔那一格是換材料之前的分數，故意寫成高低相反的（真的搜尋也會這樣）：拿錯格的就標錯邊。"""
    folder = data_dir / "gradient" / str(view["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text(json.dumps({
        "surrogate_manifest_sha256": DIGEST,
        "program_fingerprint": calculation_fingerprint(capabilities_path=config_path("capabilities.toml"))}), encoding="utf-8")
    (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"state": "finished", "last_value": 9.0 - value}), encoding="utf-8")
    (folder / folder_files.RESULT_FILE).write_text(json.dumps({"value": value}), encoding="utf-8")
    _finish(data_dir, launcher, view, 0)


def _views(jobs: GradientJobs) -> list[Record]:
    return cast(list[Record], jobs.listing()["jobs"])


# ---- 分卡 ----

def test_two_free_cards_open_two_different_starts(tmp_path: Path) -> None:
    """抓兩張空卡時只開一份、兩份起點一樣、落在同一張卡，或各拿各的替身。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = jobs.start(NAME, AUTO, auto=True)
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
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])
    said = [(run["card"], {family for family in cast(list[str | None], run["start"]) if family is not None})
            for run in cast(list[Record], auto["runs"])]
    assert said == [(0, {FAMILIES[0]}), (1, {FAMILIES[1]})] and auto["why"] is None


@pytest.mark.parametrize("taken", [0, 1])
def test_one_free_card_is_really_used(tmp_path: Path, taken: int) -> None:
    """抓只剩一張空卡時「自動」照整機忙碌擋住，或跑去忙的那張；忙的是別的方案，這份照設定的起點。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    launcher.active.add(f"aosr-gradient-{'a' * 32}-0-gpu{taken}")  # 別的資料夾開的搜尋
    jobs = _jobs(data_dir, launcher, Cards(2))
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])
    assert auto["why"] == f"卡 {taken + 1} 在用" and [run["card"] for run in cast(list[Record], auto["runs"])] == [1 - taken]
    jobs.start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [1 - taken] and _presets(launcher, 0) == {FIRST}


@pytest.mark.parametrize("running", [1, 2])
@pytest.mark.parametrize("taken", [0, 1])
def test_the_free_card_takes_the_start_that_is_not_running(tmp_path: Path, taken: int, running: int) -> None:
    """抓忙的那張正在跑同一份的某一種起點，空的這張又開一份一樣的。兩種先後、兩張卡都考；兩份算同一次。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    second = GradientRequest(family=FAMILIES[1]) if running == 2 else AUTO
    held = jobs.start(NAME, second.model_copy(update={"gpu_index": taken}))
    if running == 2:  # 第 2 種起點單獨在跑：把另一份停掉的樣子，直接把紀錄的起點家族換成使用者設定的那種
        path = data_dir / "gradient" / str(held["job_id"]) / "job.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["plan"]["request"]["family"], document["plan"]["family"] = None, FAMILIES[0]
        path.write_text(json.dumps(document), encoding="utf-8")
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])
    assert auto["why"] == f"卡 {taken + 1} 正在跑另一個起點"
    jobs.start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [taken, 1 - taken]
    assert _presets(launcher, 1) == ({SECOND} if running == 1 else {FIRST})
    assert len({view["group"] for view in _views(jobs)}) == 1


@pytest.mark.parametrize("card", [0, 1])
def test_a_chosen_card_runs_one_with_the_users_start(tmp_path: Path, card: int) -> None:
    """抓選了「卡 1」「卡 2」還開兩份，或改掉使用者設定的起點。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    view = _jobs(data_dir, launcher, Cards(2)).start(NAME, GradientRequest(gpu_index=card))
    assert _cards_used(launcher) == [card] and _presets(launcher, 0) == {FIRST}
    assert "not_opened" not in view and _folders(data_dir) == 1


def test_no_card_free_opens_nothing_and_says_which(tmp_path: Path) -> None:
    """抓兩張都忙還開、留下資料夾，或把兩份搜尋講成「整台只跑一件」。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    launcher.active.update({f"aosr-gradient-{'a' * 32}-0-gpu0", f"aosr-gradient-{'b' * 32}-0-gpu1"})
    before = _files(data_dir)
    with pytest.raises(JobBusy, match="每張卡都有搜尋在跑"):
        jobs.start(NAME, AUTO, auto=True)
    launcher.active = {f"aosr-gradient-{'a' * 32}-1"}  # 終點佔整台
    with pytest.raises(JobBusy, match="整台機器同時只跑一跑"):
        jobs.start(NAME, AUTO, auto=True)
    assert launcher.launched == [] and _files(data_dir) == before


def test_an_uncounted_machine_is_refused_not_quietly_given_one_run(tmp_path: Path) -> None:
    """抓按下去那一刻數不到卡，「自動」默默改成佔整台的一份；數得到了再按就開兩份。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(None)
    jobs = _jobs(data_dir, launcher, cards)
    with pytest.raises(CardRefused, match="數不出這台有幾張顯卡"):
        jobs.start(NAME, AUTO, auto=True)
    assert launcher.launched == [] and _folders(data_dir) == 0
    cards.answer = 2
    jobs.start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [0, 1]


def test_one_card_machine_is_unchanged(tmp_path: Path) -> None:
    """控制組：一張卡時預覽沒有多的格子，開跑不帶卡號、紀錄檔不多一格。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(1))
    assert "auto" not in jobs.preview(NAME, AUTO)
    view = jobs.start(NAME, AUTO)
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
    auto = cast(Record, jobs.preview(NAME, AUTO)["auto"])
    assert auto["why"] == "可用清單有指定成品" and len(cast(list[Record], auto["runs"])) == 1
    jobs.start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [0] and _presets(launcher, 0) == {SECOND}
    with pytest.raises(JobBusy, match="正在跑同樣的搜尋，可用清單有指定成品"):  # 連按不會在另一張卡再開一份一樣的
        jobs.start(NAME, AUTO, auto=True)
    assert len(launcher.launched) == 1 and _folders(data_dir) == 1
    assert cast(Record, jobs.preview(NAME, AUTO)["auto"])["runs"] == []


def test_adjustable_materials_only_still_open_two(tmp_path: Path) -> None:
    """控制組：只勾可調材料的方案照樣兩份，第 2 份只用勾了的。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _allow(data_dir, FAMILIES[0], FAMILIES[2])
    _jobs(data_dir, launcher, Cards(2)).start(NAME, AUTO, auto=True)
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
    _jobs(data_dir, launcher, Cards(2)).start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [0, 1]
    for index, expected in enumerate((FIRST, SECOND)):
        argv, plan = launcher.launched[index][1], next(job.plan for job in _saved(data_dir).values() if job.plan.request.gpu_index == index)
        assert plan.ties and argv[argv.index("--tie") + 1] == "=".join(plan.ties[0])
        assert {plan.presets[plan.surfaces.index(face)] for face in plan.ties[0]} == {expected}


def test_nothing_to_swap_means_one_run(tmp_path: Path) -> None:
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _allow(data_dir, FAMILIES[0])
    jobs = _jobs(data_dir, launcher, Cards(2))
    assert cast(Record, jobs.preview(NAME, AUTO)["auto"])["why"] == "沒有別的材料可換"
    jobs.start(NAME, AUTO, auto=True)
    assert _cards_used(launcher) == [0]


# ---- 一份開不起來、連按 ----

@pytest.mark.parametrize("bad", [0, 1])
def test_one_that_cannot_open_does_not_stop_the_other(tmp_path: Path, bad: int) -> None:
    """抓一份開不起來就整個報錯、已開的被停、留半套資料夾，或沒講原因。再按一次只補開那一份，兩份仍算同一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[bad])
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = jobs.start(NAME, AUTO, auto=True)
    assert [int(unit[-1]) for unit in launcher.active] == [1 - bad] and launcher.stopped == []
    assert _folders(data_dir) == 1 and len(launcher.asked) == 2
    lost = cast(Record, view["not_opened"])
    assert lost["card"] == bad and f"第 {bad} 號卡的服務開不起來" in str(lost["detail"])
    assert lost["start_from"] and lost["start_from"] != view["start_from"]
    assert _views(jobs)[0]["not_opened"] == lost  # 重開網頁、別的分頁都看得到
    launcher.refuse.clear()
    jobs.start(NAME, AUTO, auto=True)
    assert sorted(_cards_used(launcher)) == [0, 1] and len({view["group"] for view in _views(jobs)}) == 1
    assert _presets(launcher, 0) != _presets(launcher, 1)


def test_both_failing_leaves_nothing(tmp_path: Path) -> None:
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[0, 1])
    with pytest.raises(LaunchFailed, match="開不起來"):
        _jobs(data_dir, launcher, Cards(2)).start(NAME, AUTO, auto=True)
    assert _folders(data_dir) == 0 and launcher.active == set()


def test_an_unanswered_launch_is_kept_and_not_opened_again(tmp_path: Path) -> None:
    """抓開服務沒回應（可能真的在跑）就把資料夾刪掉、或自己再開一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    view = _jobs(data_dir, launcher, Cards(2)).start(NAME, AUTO, auto=True)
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
        _jobs(data_dir, launcher, Cards(2)).start(NAME, AUTO, auto=True)
    assert written and launcher.launched == [] and _folders(data_dir) == 0


def test_pressing_twice_at_once_opens_two_in_total(tmp_path: Path) -> None:
    """抓連按兩次（兩個請求同時到）開出三、四份。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs, refused = _jobs(data_dir, launcher, Cards(2)), []

    def press() -> None:
        try:
            jobs.start(NAME, AUTO, auto=True, repeat="ask")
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
    jobs.start(NAME, AUTO, auto=True)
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
        jobs.start(NAME, AUTO, auto=True, repeat="ask")
    assert asked.value.extra() == {"repeat": {"done": [{"which": 1, "job_id": views[0]["job_id"]},
                                                       {"which": 2, "job_id": views[1]["job_id"]}], "fresh": []}}
    with pytest.raises(ActionRefused, match="沒有還沒跑過的起點"):
        jobs.start(NAME, AUTO, auto=True, repeat="new")
    assert len(launcher.launched) == 2 and _files(data_dir) == before
    again = jobs.start(NAME, AUTO, auto=True, repeat="all")
    assert len(launcher.launched) == 4 and again["group"] != views[0]["group"]


@pytest.mark.parametrize("done", [1, 2])
def test_one_done_can_run_only_the_other(tmp_path: Path, done: int) -> None:
    """抓兩份裡只有一份跑過時：沒提醒、或「只跑沒跑過的」又開了跑過的那份。"""
    data_dir, launcher, jobs, views = _two_done(tmp_path, only=done)
    with pytest.raises(RepeatFound, match="其中一份跑過了") as asked:
        jobs.start(NAME, AUTO, auto=True, repeat="ask")
    assert (list(asked.value.found), asked.value.fresh) == ([done], (3 - done,)) and len(launcher.launched) == 2
    jobs.start(NAME, AUTO, auto=True, repeat="new")
    assert len(launcher.launched) == 3 and _presets(launcher, 2) == ({SECOND} if done == 1 else {FIRST})


@pytest.mark.parametrize("cards", [1, 2])
def test_a_single_run_is_asked_about_too(tmp_path: Path, cards: int) -> None:
    """一張卡的電腦、或指定了卡：同一份跑完再按也先問；照樣再跑就開。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(cards))
    request = AUTO if cards == 1 else GradientRequest(gpu_index=1)
    _done(data_dir, launcher, jobs.start(NAME, request, repeat="ask"))
    with pytest.raises(RepeatFound, match="這一份跑過了，再跑會得到一樣的結果"):
        jobs.start(NAME, request, repeat="ask")
    if cards == 2:  # 換一張卡也是同一份
        with pytest.raises(RepeatFound):
            jobs.start(NAME, GradientRequest(gpu_index=0), repeat="ask")
    jobs.start(NAME, request, repeat="all")
    assert len(launcher.launched) == 2


@pytest.mark.parametrize("changed", ["surrogate", "program", "steps", "scheme", "design", "unfinished", "old_record"])
def test_only_the_very_same_search_counts(tmp_path: Path, changed: str) -> None:
    """抓輸入其實不同（替身重建、程式換過、步數、方案或做法改過）、沒跑完、或舊紀錄比不出來時，也說「會得到一樣的結果」。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(1))
    view = jobs.start(NAME, AUTO)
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
    elif changed == "old_record":
        project.write_text("{}", encoding="utf-8")
    elif changed == "steps":
        request = GradientRequest(max_steps=7)
    elif changed == "scheme":
        path = data_dir / "schemes" / f"{NAME}.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif changed == "design":
        _allow(data_dir, FAMILIES[0], FAMILIES[1])
    jobs.start(NAME, request, repeat="ask")
    assert len(launcher.launched) == 2


def test_writing_the_default_step_count_is_still_the_same_search(tmp_path: Path) -> None:
    """抓把預設步數明寫出來就當成不同的搜尋（結果一樣，要提醒）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _jobs(data_dir, launcher, Cards(1))
    _done(data_dir, launcher, jobs.start(NAME, AUTO))
    with pytest.raises(RepeatFound):
        jobs.start(NAME, GradientRequest(max_steps=SETTINGS.descent.max_steps), repeat="ask")


# ---- 先建替身、建好自動開 ----

def test_after_a_build_both_open_by_themselves_once(tmp_path: Path) -> None:
    """抓缺替身時按「自動」，建好只開一份、或開兩輪；網頁重開也不再開。"""
    data_dir, launcher = _bare_data(tmp_path, surrogate=False), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)

    def view() -> Record:
        return cast(Record, prepare.status()["prepare"])
    try:
        build = cast(Record, prepare.start(NAME, AUTO, auto=True, repeat="ask")["build"])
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


# ---- 舊紀錄、接續被擋 ----

def test_old_records_still_read(tmp_path: Path) -> None:
    """抓舊的工作紀錄、準備紀錄（沒有這次加的幾格）讀不進來。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards(2))
    view = jobs.start(NAME, GradientRequest(gpu_index=0))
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
    old = jobs.start(NAME, GradientRequest(gpu_index=0))
    folder = data_dir / "gradient" / str(old["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    launcher.active.clear()
    jobs.start(NAME, GradientRequest(gpu_index=0))
    with pytest.raises(JobBusy, match="卡 1 正在跑別的搜尋") as busy:
        jobs.resume(str(old["job_id"]))
    assert busy.value.extra()["busy_card"] == 0
    launcher.active = {f"aosr-gradient-{'a' * 32}-1"}  # 佔整台的（終點）：不能說成某一張卡
    with pytest.raises(JobBusy, match="整台機器同時只跑一跑") as whole:
        jobs.resume(str(old["job_id"]))
    assert "busy_card" not in whole.value.extra()
