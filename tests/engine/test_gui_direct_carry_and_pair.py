"""做完自動接著做、兩張卡各跑一份（直解，#2114、#1382、#2127、#2216）：做完的那一步才往下接，停了、壞了、接不下去就停在那裡講原因。

開服務是假的（:class:`DirectChain`）：考卷說某一步做完，它就照命令列裡那一段真的叫接續那一支，跟真的服務一樣先寫離開碼、接續跑完
服務才不見。正式 04 的判定自己的題在 ``test_gui_formal_judge``，這裡用考卷給的結論，只考接下來開什麼、放哪一份。
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import httpx
import pytest

from aosr.config.construction_presets import load_construction_presets
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import DIRECT_RESULT_VERSION
from aosr.gui import gradient_carry, gradient_carry_run
from aosr.gui.app import STATIC, GuiHandlers, GuiSettings, repo_root
from aosr.gui.gradient_carry import ADOPTED_FILE, UNDECIDED_TEXT, Contender
from aosr.gui.gradient_direct import REPEAT_TEXT, SAME_GOING_TEXT
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.gradient_follow import ADOPTED_FROM, adopted_name
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs, LaunchFailed
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import (
    JOBS, NOTHING, DirectChain, DirectPage, _direct_data, _direct_exported, _direct_folder, _direct_follow, _direct_jobs, _direct_open, _direct_press,
    _direct_room, _direct_searched, _direct_serve, _direct_zone, _flags,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, SEARCH, SETTINGS, Record, _design, _scheme
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as PAIR_NAME, searching, symmetry_document

FAMILIES = [family.id for family in SETTINGS.family]
OTHER = f"aosr-gradient-{'e' * 32}-0"  # 別的資料夾開的、佔整台的搜尋
NO_ANSWER = "查詢服務狀態逾時"


@pytest.fixture
def chain(monkeypatch: pytest.MonkeyPatch) -> DirectChain:
    return DirectChain(monkeypatch)


def _alone(tmp_path: Path, chain: DirectChain) -> tuple[GradientJobs, str]:
    """只開一份、做完自動接著做。"""
    jobs = _direct_jobs(_direct_data(tmp_path), chain)
    return jobs, _direct_press(jobs, carry_on=True)


def _two(tmp_path: Path, chain: DirectChain) -> tuple[GradientJobs, tuple[str, str]]:
    """兩張卡各一份、做完自動接著做；照卡的順序。"""
    jobs = _direct_jobs(_direct_data(tmp_path), chain, 2)
    first, second = _direct_open(jobs, carry_on=True)
    return jobs, (first, second)


def _answers(jobs: GradientJobs, job_id: str) -> Path:
    """搜尋算出結果了，命令列還沒結束。"""
    folder = _direct_folder(jobs.data_dir, job_id)
    (folder / folder_files.RESULT_FILE).write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION, "value": 2.0}), encoding="utf-8")
    return folder


def _recalculates(jobs: GradientJobs, job_id: str, **changes: object) -> None:
    """完整重算寫好了匯出的方案，命令列還沒結束。"""
    _direct_exported(jobs.folder(jobs._job(job_id)) or Path(), None, **changes)


def _to_04(jobs: GradientJobs, chain: DirectChain, job_id: str) -> None:
    """正在跑的完整重算做完，自己接著放進 04。"""
    _recalculates(jobs, job_id)
    chain.ends(job_id)


def _carry(view: Record) -> tuple[str, str]:
    carry = cast(Record, view["carry"])
    return str(carry["state"]), str(carry["text"] or "")


def _placed(jobs: GradientJobs, job_id: str) -> str | None:
    """放進 04 時開的那一筆計算；一定剛好一筆，還沒放是 None、也不准有半筆。"""
    runs = [json.loads(path.read_bytes()) for path in (jobs.data_dir / "runs").glob("*.json")]
    mine = [str(run["run_id"]) for run in runs if run.get(ADOPTED_FROM) == job_id]
    record = jobs.root / job_id / ADOPTED_FILE
    found = str(json.loads(record.read_bytes())["run_id"]) if record.is_file() else None
    assert mine == ([] if found is None else [found])
    return found


def _judged(monkeypatch: pytest.MonkeyPatch, state: str, winner: str | None) -> None:
    """正式 04 的判定由考卷說；只有兩份都算完了才會來問。"""
    def judge(contenders: Sequence[Contender]) -> Mapping[str, object]:
        return {"state": state, "winner": winner} if all(one.folder for one in contenders) else {"state": "incomplete"}

    monkeypatch.setattr(gradient_carry, "formal_judge", judge)


# ---- 一份：往下接 ----

@pytest.mark.parametrize("card", [None, 1])
def test_the_next_step_is_exactly_what_pressing_the_button_opens(tmp_path: Path, chain: DirectChain, card: int | None) -> None:
    """自動開的完整重算跟人按的一模一樣：服務名（不佔單張卡）、命令列、環境、工作資料夾；做完再自己放進 04，只有一筆計算。"""
    opened = []
    for how, launcher in (("auto", chain), ("hand", FakeLauncher())):
        jobs = _direct_jobs(_direct_data(tmp_path / how), launcher, 2)
        job_id = _direct_press(jobs, carry_on=how == "auto", **({"execution": "local"} if card is None else {"card": card}))
        if how == "auto":
            _answers(jobs, job_id)
            chain.ends(job_id)
        else:
            _direct_searched(jobs, launcher, job_id)
            jobs.endpoint(job_id)
        unit, argv, env, cwd = launcher.launched[1]
        command = [word.replace(str(jobs.data_dir), "<資料>").replace(job_id, "<工作>") for word in argv[argv.index("--"):]]
        opened.append((unit.replace(job_id, "<工作>"), command, env, cwd))
        assert launcher.active == {unit}
        if how == "auto":
            _to_04(jobs, chain, job_id)
            assert _placed(jobs, job_id) is not None and chain.active == set() and len(chain.launched) == 2
    assert opened[0] == opened[1] and opened[0][0] == "aosr-gradient-<工作>-1"


@pytest.mark.parametrize("step", ["search", "recalculate"])
def test_a_step_that_ends_badly_stops_right_there(tmp_path: Path, chain: DirectChain, step: str) -> None:
    """上一步不是成功結束：停在那一步，不開下一步、不自己再跑一次；前面做好的不動，畫面給人接。"""
    jobs, job_id = _alone(tmp_path, chain)
    result = _answers(jobs, job_id) / folder_files.RESULT_FILE
    if step == "recalculate":
        chain.ends(job_id)
    kept, before = result.read_bytes(), len(chain.launched)
    chain.ends(job_id, 1)
    view = jobs.get(job_id)
    assert view["state"] == ("failed" if step == "search" else "endpoint_failed")
    assert cast(Record, view["actions"])["resume" if step == "search" else "endpoint"] is True
    assert len(chain.launched) == before and chain.active == set() and _placed(jobs, job_id) is None and result.read_bytes() == kept


@pytest.mark.parametrize("why", ["busy", "refused"])
def test_a_recalculation_that_cannot_open_says_why_and_the_button_still_works(tmp_path: Path, chain: DirectChain, why: str) -> None:
    """別的計算剛好在跑、或服務開不起來：寫原因、不排隊也不重試；人按「完整重算」才開，開了又會自己接下去。"""
    jobs, job_id = _alone(tmp_path, chain)
    _answers(jobs, job_id)
    if why == "busy":
        chain.active.add(OTHER)
    else:
        chain.fail = "考卷說開不起來"
    chain.ends(job_id)
    chain.active.discard(OTHER)
    chain.fail = None
    view = jobs.get(job_id)
    if why == "busy":
        assert view["state"] == "searched" and _carry(view) == ("held", gradient_carry_run.BUSY_TEXT)
    else:
        assert view["state"] == "endpoint_failed" and "考卷說開不起來" in json.dumps(view, ensure_ascii=False)
    assert len(chain.launched) == 1 and cast(Record, view["actions"])["endpoint"] is True
    jobs.endpoint(job_id)
    _to_04(jobs, chain, job_id)
    assert _placed(jobs, job_id) is not None


def test_not_accepted_into_04_says_why_and_waits(tmp_path: Path, chain: DirectChain) -> None:
    """重算好了、卻放不進 04：停在那一步、寫原因，不留半份方案、不自己再試。"""
    jobs, job_id = _alone(tmp_path, chain)
    _answers(jobs, job_id)
    chain.ends(job_id)
    _recalculates(jobs, job_id, scene=_scheme().scene.model_dump(mode="json") | {"room_m": "不是房間"})
    chain.ends(job_id)
    view = jobs.get(job_id)
    state, text = _carry(view)
    assert view["state"] == "done" and state == "held" and "過不了網頁的方案檢查" in text
    assert _placed(jobs, job_id) is None and list((jobs.data_dir / "runs").glob("*.json")) == [] and len(chain.launched) == 2
    assert not (jobs.data_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").exists()


@pytest.mark.parametrize("when", ["running", "too late", "between"])
@pytest.mark.parametrize("step", ["search", "recalculate"])
def test_stop_never_opens_the_next_step_and_pressing_again_carries_on(tmp_path: Path, chain: DirectChain, step: str, when: str) -> None:
    """按停止：正在跑（命令列回已停止）、來不及停（那一步還是做完了）、剛好在兩步之間，都不准自己開下一步；人按了才再接。"""
    jobs, job_id = _alone(tmp_path, chain)
    _answers(jobs, job_id)
    if step == "recalculate":
        chain.ends(job_id)
        if when != "running":  # 真的停在半路的沒有做完的檔
            _recalculates(jobs, job_id)
    before = len(chain.launched)
    if when == "between":
        chain.ends(job_id, between=lambda: jobs.stop(job_id))
    else:
        jobs.stop(job_id)
        chain.ends(job_id, EXIT_STOPPED if when == "running" else 0)
    view = jobs.get(job_id)
    assert len(chain.launched) == before and _placed(jobs, job_id) is None
    if when == "running":
        assert view["state"] == ("stopped" if step == "search" else "endpoint_stopped") and _carry(view) == ("ahead", "")
    else:
        assert view["state"] == ("searched" if step == "search" else "done") and _carry(view) == ("held", gradient_carry.STOPPED_TEXT)
        if step == "recalculate":  # 剩下的就是人按「放進 04 結果」
            _direct_follow(jobs).adopt(job_id)
            assert _placed(jobs, job_id) is not None
            return
    if when == "running" and step == "search":
        jobs.resume(job_id)
        chain.ends(job_id)  # 接著跑做完，又自己接下去
    else:
        jobs.endpoint(job_id)
    assert jobs.get(job_id)["state"] == "endpoint_running"
    _to_04(jobs, chain, job_id)
    assert _placed(jobs, job_id) is not None


# ---- 自動接的那一刻人也按了、機器重開 ----

def test_pressing_recalculate_while_it_is_being_opened_opens_only_one(tmp_path: Path, chain: DirectChain) -> None:
    """正在自動接的那一刻人也按了完整重算：只開一次，人拿到看得懂的一句話；那一刻畫面寫正在接、停得掉。"""
    replies: list[httpx.Response] = []
    with _direct_serve(_direct_data(tmp_path), chain) as page:
        job_id = _direct_press(page.jobs, carry_on=True)
        _answers(page.jobs, job_id)

        def press() -> None:
            view = page.view(job_id)
            assert _carry(view)[0] == "going" and view["actions"] == {"stop": True, "resume": False, "endpoint": False}
            replies.append(page.client.post(f"{JOBS}/{job_id}/endpoint", json={}))

        chain.ends(job_id, between=press)
        assert replies[0].status_code == 409 and "正在自動接著做" in replies[0].json()["error"]
        assert page.view(job_id)["state"] == "endpoint_running"
        assert page.act(job_id, "endpoint").status_code == 409  # 接續已經開好了：再按也不會多一個
        assert len(chain.launched) == 2


def test_putting_it_in_04_by_hand_at_the_same_time_makes_one_run(tmp_path: Path, chain: DirectChain) -> None:
    """正在自動放進 04 時人也按了放進 04：同一份方案、同一筆計算，人那一邊照樣拿到成功的回覆。"""
    replies: list[httpx.Response] = []
    with _direct_serve(_direct_data(tmp_path), chain) as page:
        job_id = _direct_press(page.jobs, carry_on=True)
        _answers(page.jobs, job_id)
        chain.ends(job_id)
        _recalculates(page.jobs, job_id)
        by_hand = threading.Thread(target=lambda: replies.append(page.adopt(job_id)))
        chain.ends(job_id, between=by_hand.start)
        by_hand.join(timeout=60)
        assert replies[0].status_code == 200, replies[0].text
        assert replies[0].json()["adopted"]["run_id"] == _placed(page.jobs, job_id) is not None


def test_a_machine_that_went_down_between_steps_is_not_shown_as_running(tmp_path: Path, chain: DirectChain) -> None:
    """兩步中間機器重開（紀錄寫好了、服務不見了、接續沒跑到）：照實寫停在哪、不卡在正在做，人按了照樣接到底。"""
    jobs, job_id = _alone(tmp_path, chain)
    _direct_searched(jobs, chain, job_id)
    after = _direct_jobs(jobs.data_dir, chain)  # 網頁也重開了
    view = after.get(job_id)
    assert view["state"] == "searched" and _carry(view) == ("held", gradient_carry.LOST_TEXT)
    assert view["actions"] == {"stop": False, "resume": False, "endpoint": True}
    after.endpoint(job_id)
    _to_04(after, chain, job_id)
    assert _placed(after, job_id) is not None


# ---- 接續那一支的接線 ----

# 接續那一支自己一個行程；它開的一般計算換成等放行、寫好結果檔就結束的一小段。
_CARRY_PROCESS = """
import json, sys
from aosr.gui import gradient_carry_run
from tests.engine._fake_launcher import FakeLauncher
runner = tuple(json.loads(sys.argv.pop(1)))
gradient_carry_run.SystemdLauncher = FakeLauncher
gradient_carry_run.own_scope = lambda command: runner
raise SystemExit(gradient_carry_run.main(sys.argv[1:]))
"""
_CALCULATION = """
import pathlib, sys, time
late = time.monotonic() + 60
while not pathlib.Path(sys.argv[1]).exists() and time.monotonic() < late:
    time.sleep(0.02)
pathlib.Path(sys.argv[sys.argv.index("--out") + 1]).write_text("{}")
"""


def test_the_run_in_04_is_still_followed_after_the_one_that_opened_it_is_gone(tmp_path: Path, chain: DirectChain) -> None:
    """接續那一支開好一般計算自己就結束了：網頁照樣看得到它還在算，算完了就是完成，不當成死掉。"""
    jobs, job_id = _alone(tmp_path, chain)
    _answers(jobs, job_id)
    chain.ends(job_id)
    _recalculates(jobs, job_id)
    unit, argv, *_ = chain.launched[1]
    write_exit(Path(argv[3]), StepExit(exit_code=0, finished_at=time.time()))
    chain.active.discard(unit)
    runner = [sys.executable, "-c", _CALCULATION, str(tmp_path / "release")]
    subprocess.run([sys.executable, "-c", _CARRY_PROCESS, json.dumps(runner), *argv[argv.index("--then") + 4:argv.index("--")]], check=True,
                   timeout=60, env=forward_cpu_pins(child_process_env()), cwd=repo_root())
    run_id = _placed(jobs, job_id)
    page = JobManager(jobs.data_dir, NOTHING, "c" * 40, config_path("capabilities.toml"))
    assert run_id is not None and page.get(run_id)["status"] == "running"
    (tmp_path / "release").touch()
    deadline = time.monotonic() + 60
    while page.get(run_id)["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert page.get(run_id)["status"] == "done"


def test_what_runs_behind_the_page_is_wired_like_the_page(tmp_path: Path) -> None:
    """接續那一支不經過網頁自己接線：它開的一般計算跟網頁開的是同一支、存方案同一把鎖，也不把算聲音的大套件載進來。"""
    page = GuiHandlers(GuiSettings(engine_commit="c" * 40, data_dir=tmp_path / "data", gradient_launcher=FakeLauncher()))
    follow = gradient_carry_run.build_follow(page.data_dir, engine_commit="c" * 40, capabilities=page.capabilities_path, settings=None)
    runner = gradient_carry_run.RUN_SCHEME
    assert tuple(page.jobs.runner) == runner and tuple(follow.jobs.runner) == gradient_carry_run.own_scope(runner)
    assert tuple(follow.jobs.runner)[-len(runner):] == runner and "--scope" in follow.jobs.runner
    assert follow.gradient.scheme_lock is follow.jobs._lock
    loaded = subprocess.run([sys.executable, "-c", "import sys, aosr.gui.gradient_carry_run; print('jax' in sys.modules)"],
                            capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=True)
    assert loaded.stdout.strip() == "False"


# ---- 兩份：都算完 04，只放較好的那一份 ----

@pytest.mark.parametrize("last", [0, 1])
@pytest.mark.parametrize(("verdict", "goes_on"), [
    ("first wins", 0), ("second wins", 1), ("tied", 1), ("same_spec", 1), ("unranked", None), ("first failed", 1), ("second failed", 0)])
def test_both_are_recalculated_and_only_the_better_one_goes_into_04(tmp_path: Path, chain: DirectChain, monkeypatch: pytest.MonkeyPatch,
                                                                    verdict: str, goes_on: int | None, last: int) -> None:
    """兩份搜尋都結束才接：照卡的順序一份一份算完整重算，都好了只放判定較好的那一份；一樣就放後開的；分不出來兩份都留給人挑。
    有一份沒算成就只接算成的那一份。誰先做完都一樣；沒放的那一份人還是能自己放。"""
    jobs, ids = _two(tmp_path, chain)
    _judged(monkeypatch, "decided" if verdict.endswith("wins") else verdict, ids[goes_on] if verdict.endswith("wins") and goes_on is not None else None)
    broken = {"first failed": 0, "second failed": 1}.get(verdict)
    for which in (1 - last, last):
        if which == broken:
            chain.ends(ids[which], 1)
        else:
            _answers(jobs, ids[which])
            chain.ends(ids[which])
        if which != last:
            assert len(chain.launched) == 2  # 另一份還在跑：先等
            if which != broken:
                assert _carry(jobs.get(ids[which]))[0] == "waiting"
    good = [one for index, one in enumerate(ids) if index != broken]
    for one in good:
        assert chain.active == {f"aosr-gradient-{one}-1"} and all(_placed(jobs, each) is None for each in ids)
        _to_04(jobs, chain, one)
    assert chain.opened() == [f"{ids[0]}-0", f"{ids[1]}-0", *(f"{one}-1" for one in good)] and chain.active == set()
    assert [_placed(jobs, one) is not None for one in ids] == [index == goes_on for index in range(2)]
    if goes_on is None:
        assert [_carry(jobs.get(one)) for one in ids] == [("held", UNDECIDED_TEXT)] * 2
    for one in good:
        _direct_follow(jobs).adopt(one)
        assert _placed(jobs, one) is not None


@pytest.mark.parametrize("pressed", ["the one on screen", "the one that just ended"])
def test_a_stop_the_screen_offers_is_taken_while_the_other_one_carries(tmp_path: Path, chain: DirectChain, pressed: str) -> None:
    """先做完的那一份正由後做完那一份的服務替它接：畫面寫停得掉就真的停得掉，不准回「不用停」又開算。
    畫面慢一步、按的是剛做完的那一份也一樣算數。"""
    jobs, (first, last) = _two(tmp_path, chain)
    for one in (first, last):
        _answers(jobs, one)
    chain.ends(first)

    def press() -> None:
        view = jobs.get(first)
        assert _carry(view)[0] == "going" and cast(Record, view["actions"])["stop"] is True
        jobs.stop(first if pressed == "the one on screen" else last)

    chain.ends(last, between=press)
    view = jobs.get(first)
    assert len(chain.launched) == 2 and _carry(view) == ("held", gradient_carry.STOPPED_TEXT)
    assert view["actions"] == {"stop": False, "resume": False, "endpoint": True}
    with pytest.raises(ActionRefused):
        jobs.stop(first)  # 已經停下來了：沒有東西可以再停
    jobs.endpoint(first)
    assert chain.launched[-1][0] == f"aosr-gradient-{first}-1"


def test_stopping_the_first_of_two_lets_the_other_go_on(tmp_path: Path, chain: DirectChain) -> None:
    """只停掉一張卡：另一張自己好好做完就照樣接下去，兩步之間畫面也寫正在接，不寫停掉了。"""
    jobs, (first, second) = _two(tmp_path, chain)
    for one in (first, second):
        _answers(jobs, one)
    jobs.stop(first)
    chain.ends(first, EXIT_STOPPED)
    seen: list[tuple[str, str]] = []
    chain.ends(second, between=lambda: seen.append(_carry(jobs.get(second))))
    assert seen == [("going", "")] and chain.opened()[2:] == [f"{second}-1"]


@pytest.mark.parametrize("when", ["after the other settled down to wait", "before the other one's service moved"])
def test_stopping_the_last_one_also_holds_the_one_already_waiting(tmp_path: Path, chain: DirectChain, when: str) -> None:
    """人停掉還在跑的那一份：已經做完在等的那一份也不准隨後自己開算。人按接著跑、兩份都好了才又自己接。"""
    jobs, (first, second) = _two(tmp_path, chain)
    _answers(jobs, first)

    def stop_the_other() -> None:
        assert _carry(jobs.get(first))[0] == "waiting"
        _direct_folder(jobs.data_dir, second)
        jobs.stop(second)
        chain.ends(second, EXIT_STOPPED)

    if when.startswith("before"):
        chain.ends(first, between=stop_the_other)
    else:
        chain.ends(first)
        stop_the_other()
    view = jobs.get(first)
    assert len(chain.launched) == 2 and _carry(view) == ("held", gradient_carry.PARTNER_STOPPED_TEXT)
    assert cast(Record, view["actions"])["endpoint"] is True
    _answers(jobs, second)
    jobs.resume(second)
    chain.ends(second)
    assert [unit for unit, *_ in chain.launched[2:]] == [f"aosr-gradient-{second}-1-gpu1", f"aosr-gradient-{first}-1"]


@pytest.mark.parametrize("why", ["busy", "no answer", "no answer, both at once", "cannot tell whether the other still runs"])
def test_once_it_could_not_go_on_the_other_service_does_not_try_again(tmp_path: Path, chain: DirectChain, monkeypatch: pytest.MonkeyPatch,
                                                                      why: str) -> None:
    """第一支接續接不下去、原因寫好了（忙碌、服務清單沒回應、問不到另一份還在不在）：第二支隨後或同時動手，都不准替它再開一次。
    兩份都看得到原因，人按才開。"""
    jobs, (first, last) = _two(tmp_path, chain)
    for one in (first, last):
        _answers(jobs, one)
    record, seen, asked = jobs.root / first / "carry.json", list[str](), list[threading.Thread]()
    units = chain.active_units

    def silent(unit: str | None = None) -> set[str]:
        monkeypatch.setattr(chain, "active_units", units)  # 只有這一次問不到
        if why.endswith("at once"):
            asked.append(threading.Thread(target=lambda: chain.ends(last)))
            asked[0].start()
            asked[0].join(timeout=1.0)  # 第二支這時已經動手（該在鎖外等）
        raise LaunchFailed(NO_ANSWER)

    def first_try() -> None:
        if why == "busy":
            chain.active.add(OTHER)
        elif why.startswith("no answer"):
            monkeypatch.setattr(chain, "active_units", silent)
        chain.ends(first)
        chain.active.discard(OTHER)
        seen.append(record.read_text(encoding="utf-8"))

    if why.startswith("cannot tell"):
        with monkeypatch.context() as patch:
            patch.setattr(chain, "is_active", silent)
            first_try()
        chain.ends(last)
    elif why.endswith("at once"):
        write_exit(Path(chain.launched[1][1][3]), StepExit(exit_code=0, finished_at=time.time()))
        first_try()
        asked[0].join(timeout=30)
    else:
        chain.ends(last, between=first_try)
    reason = gradient_carry_run.BUSY_TEXT if why == "busy" else NO_ANSWER
    assert reason in seen[0] and len(chain.launched) == 2
    assert [_carry(jobs.get(one)) for one in (first, last)] == [("held", reason)] * 2
    jobs.endpoint(first)
    assert chain.opened()[2:] == [f"{first}-1"]


# ---- 畫面的三步收尾照伺服器給的那一份講 ----

# 把頁面那一支腳本載進 node：清單交給它，問 04 頁底跟著哪一份；再照那一份（或指定的那一份）判句子、三步與按鈕。
_STEPS = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
vm.runInThisContext(fs.readFileSync(process.argv[1], "utf8"));
const told = JSON.parse(fs.readFileSync(0, "utf8")).map(({listing, about, detail}, index) => {
  finishSteps.listed(listing, index + 1);
  const follow = finishSteps.view("zoned").job, job = listing.jobs.find(item => item.job_id === (about || follow));
  const seen = finishSteps.judge({listing: "ok", job, detail, detailState: detail ? "ok" : "wait", busy: Boolean(listing.busy && listing.busy !== job.job_id)});
  return {follow, head: seen.head, note: seen.note, words: seen.steps?.map(step => step.word) ?? null, stop: seen.stop,
    button: seen.button ? [seen.button.act, seen.button.disabled] : null};
});
process.stdout.write(JSON.stringify(told));
process.exit(0);
"""


def _moment(page: DirectPage, about: str = "", detail: Record | None = None) -> Record:
    return {"listing": page.client.get(JOBS).json(), "about": about, "detail": detail}


def _told(moments: list[Record]) -> list[Record]:
    done = subprocess.run(["node", "-e", _STEPS, str(STATIC / "finish_steps.js")], input=json.dumps(moments), capture_output=True, text=True,
                          encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
    return cast(list[Record], json.loads(done.stdout))


def test_the_finish_steps_follow_the_one_that_goes_on(tmp_path: Path, chain: DirectChain, monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份一路自己做到 04：每一刻頁底與房間選單都跟著正在做的那一份，寫正在做、不寫等你按；兩步之間也停得掉。"""
    moments: list[Record] = []
    with _direct_serve(_direct_data(tmp_path), chain, cards=2) as page:
        first, second = _direct_open(page.jobs, carry_on=True)
        _judged(monkeypatch, "decided", first)
        for one in (first, second):
            _answers(page.jobs, one)

        def seen(about: str = "", detail: Record | None = None) -> None:
            moments.append(_moment(page, about, detail))

        seen()
        chain.ends(first)
        seen()
        seen(first)
        chain.ends(second, between=seen)
        seen()
        _to_04(page.jobs, chain, first)
        seen()
        _recalculates(page.jobs, second)
        chain.ends(second, between=seen)
        detail = page.detail(first)
        adopted = cast(Record, detail["adopted"])
        for status in ("running", "done"):
            seen(first, {**detail, "adopted": adopted | {"run_status": status}})
    todo, run, done = "還沒", "正在做", "好了"
    told = _told(moments)
    assert [(item["follow"], item["head"], item["words"], item["button"]) for item in told] == [
        (first, "正在最佳化材料", [run, todo, todo], ["none", True]),
        (second, "正在最佳化材料", [run, todo, todo], ["none", True]),
        (second, "最佳化好了，等另一張卡做完", [done, todo, todo], ["none", True]),
        (first, "正在計算完整數據", [done, run, todo], ["none", True]),
        (first, "正在計算完整數據", [done, run, todo], ["none", True]),
        (second, "正在計算完整數據", [done, run, todo], ["none", True]),
        (first, "正在放進 04 結果", [done, done, run], ["none", True]),
        (first, "正在整理結果", [done, done, run], ["none", True]),
        (first, "都做完了", [done, done, done], ["result", False])]
    assert [item["stop"] for item in told[3:5]] == [True, True]
    assert all("關掉網頁也會自己做完" in str(told[index]["note"]) for index in (0, 4))


def test_a_step_that_did_not_go_on_waits_for_you_and_says_why(tmp_path: Path, chain: DirectChain) -> None:
    """沒有自動接下去的那一步：三步寫等你按、按鈕按得下去，句子照伺服器記的原因講。"""
    with _direct_serve(_direct_data(tmp_path), chain) as page:
        job_id = _direct_press(page.jobs, carry_on=True)
        _answers(page.jobs, job_id)
        chain.active.add(OTHER)
        chain.ends(job_id)
        chain.active.discard(OTHER)
        moments = [_moment(page)]
        page.jobs.endpoint(job_id)
        _recalculates(page.jobs, job_id, scene={})
        chain.ends(job_id)
        moments.append(_moment(page, detail=page.detail(job_id)))
    searched, recalculated = _told(moments)
    assert (searched["head"], searched["words"], searched["button"]) == ("最佳化好了，還差 2 步", ["好了", "等你按", "還沒"], ["endpoint", False])
    assert searched["note"] == f"沒有自動接下去：{gradient_carry_run.BUSY_TEXT}。"
    assert (recalculated["head"], recalculated["words"], recalculated["button"]) == ("完整數據算好了，還差 1 步", ["好了", "好了", "等你按"], ["adopt", False])
    assert str(recalculated["note"]).startswith("沒有自動接下去：")


# ---- 兩份的起點 ----

def _presets(page: DirectPage, index: int) -> dict[str, str]:
    """第幾個服務的命令列：每一片從哪一種樣板開始（片的順序照那一份存的計畫）。"""
    presets, = _flags(page.command(index), "--presets")
    plan = page.jobs._job(page.launcher.launched[index][0].split("-")[2]).plan
    return dict(zip(plan.surfaces, presets.split(","), strict=True))


def test_a_ticked_finished_product_means_one_run_and_a_reason(tmp_path: Path) -> None:
    """可用清單勾了指定成品：兩張卡都空也只開一份，畫面講原因；開了之後再看就是正在跑、沒有東西可按，連按也不會在另一張卡再開一份。"""
    data_dir = _direct_data(tmp_path)
    product = load_construction_presets(config_path("construction_presets.toml"))[0].id
    zones = {"r0_c0": ZoneDesign(mode="search", allowed=(FAMILIES[1], FAMILIES[2], product)), "r1_c1": ZoneDesign(mode="search")}
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": zones}), _scheme())
    with _direct_serve(data_dir, cards=2) as page:
        shown = page.shown()
        assert shown["fewer_reason"] == "可用清單有指定成品" and [run["card"] for run in cast(list[Record], shown["runs"])] == ["卡 1"]
        job_id = page.start(shown).json()["job_id"]
        assert page.start(shown).json()["job_id"] == job_id
        again = page.shown()
        assert (again["runs"], again["actions"], again["fewer_reason"]) == ([], [], SAME_GOING_TEXT)
        assert len(page.launcher.launched) == 1 and page.job_ids() == [job_id]


def test_mirrored_zones_keep_one_start_in_both_runs(tmp_path: Path) -> None:
    """左右成對的兩區：兩份的命令列都帶著同一對，那兩區從同一種材料開始（起點不同命令列會拒收）；兩份之間起點不同。"""
    scheme = Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR}))
    design = DesignSettings.model_validate(searching({"x0": ["b", "a"]}))
    with _direct_serve(_direct_room(tmp_path / "data", scheme, design), cards=2) as page:
        assert page.start(page.shown(PAIR_NAME)).status_code == 200 and len(page.launcher.launched) == 2
        starts = []
        for index in range(2):
            assert _flags(page.command(index), "--tie") == ["x0@b=x0@a"]
            presets = _presets(page, index)
            assert presets["x0@b"] == presets["x0@a"]
            starts.append(presets["x0@b"])
        assert starts[0] != starts[1]


def test_pressing_twice_at_once_opens_two_in_total(tmp_path: Path) -> None:
    """四個請求同時到：總共還是兩張卡各一份，每一個都拿到同一份的代號。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        shown, answers = page.shown(), list[httpx.Response]()
        threads = [threading.Thread(target=lambda: answers.append(page.start(shown))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert [answer.status_code for answer in answers] == [200] * 4 and len({answer.json()["job_id"] for answer in answers}) == 1
        assert [_flags(argv, "--gpu-index") for _, argv, _, _ in page.launcher.launched] == [["0"], ["1"]] and len(page.job_ids()) == 2


# ---- 只有一模一樣的才算跑過、才算同一次 ----

def _older(record: Path, change: Callable[[Record], object]) -> None:
    document = json.loads(record.read_bytes())
    change(document)
    record.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("state", ["done", "running"])
@pytest.mark.parametrize("changed", ["nothing", "program", "settings", "no record", "steps", "scheme", "design"])
def test_only_the_very_same_search_counts(tmp_path: Path, changed: str, state: str) -> None:
    """程式、搜尋設定、步數、方案或做法換過，或舊紀錄比不出來：不說「會得到一樣的結果」、不當成已經在跑的那一份，也不併成同一次比高低。"""
    settings = tmp_path / "settings.toml"
    settings.write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    with _direct_serve(_direct_data(tmp_path), cards=2, settings=settings) as page:
        old = page.opened(card=0)
        if state == "done":
            _direct_searched(page.jobs, page.launcher, old)
        record = page.data_dir / "gradient" / old / "job.json"
        if changed == "program":
            _older(record, lambda job: cast(Record, job["started_with"]).update(program="0" * 64))
        elif changed == "no record":
            _older(record, lambda job: job.pop("started_with"))
        elif changed == "settings":
            text = settings.read_text(encoding="utf-8")
            settings.write_text(text.replace("cavity_range_m = [0.0, 0.250]", "cavity_range_m = [0.0, 0.200]", 1), encoding="utf-8")
            assert settings.read_text(encoding="utf-8") != text
        elif changed == "scheme":
            _direct_zone(page.data_dir / "schemes" / f"{NAME}.json", "xL", "r0_c0", material={"kind": "constant_impedance", "impedance_pa_s_m": 7000.0})
        elif changed == "design":
            write_design(page.data_dir, _design({"x0": {**SEARCH["x0"], "r0_c1": "search"}}), _scheme())
        shown = page.shown(**({"max_steps": 7} if changed == "steps" else {}))
        actions = {str(one["id"]): one for one in cast(list[Record], shown["actions"])}
        if changed != "nothing":
            assert list(actions) == ["start"] and actions["start"]["confirm"] is None
            assert page.start(shown).status_code == 200 and len(page.launcher.launched) == (3 if state == "done" else 2)
        elif state == "done":
            assert list(actions) == ["fresh", "rerun"] and str(actions["rerun"]["confirm"]).startswith("其中一份已經跑完")
            assert page.start(shown, "fresh").status_code == 200
        else:
            assert list(actions) == ["start"] and page.start(shown).status_code == 200
        groups = [page.view(one)["group"] for one in page.job_ids()]
        assert groups.count(page.view(old)["group"]) == (2 if changed == "nothing" else 1)


def test_a_search_that_never_finished_is_not_called_run_already(tmp_path: Path) -> None:
    """跑完過的再按要先問；沒跑完就不見的那一份不算跑過，直接開。"""
    for finished in (True, False):
        with _direct_serve(_direct_data(tmp_path / str(finished))) as page:
            old = page.opened()
            if finished:
                _direct_searched(page.jobs, page.launcher, old)
            page.launcher.active.clear()
            action, = cast(list[Record], page.shown()["actions"])
            assert (action["id"], str(action["confirm"] or "").startswith(REPEAT_TEXT)) == (("rerun", True) if finished else ("start", False))
