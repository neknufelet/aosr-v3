"""最佳化材料做完自動接著做：完整重算、放進 04 結果（#2114、#1382），伺服器端。

開服務那一層是假的（:class:`Chain`）：考卷說某一步做完，它就照命令列裡 ``--then`` 那一段真的叫接續那一支（``gradient_carry_run.main``），
跟真的服務一樣——紀錄先寫好、服務還在、接續跑完服務才不見。整段沒有網頁在跑；要看畫面會拿到什麼才另外開一個網頁來問。
房間全是考卷自己編的，不開瀏覽器、不碰顯卡、不真的跑搜尋。真的執行入口（``gradient_exec --then``）用幾支一行的 Python 考。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import httpx
import pytest

from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_exec
from aosr.gui.app import STATIC, GuiHandlers, GuiSettings, create_app, repo_root
from aosr.gui.gradient_cards import ActionRefused
from aosr.gui.gradient_follow import ADOPTED_FILE, adopted_name
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare
from aosr.gui.jobs import JobManager
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.reporting.result import SchemeResult
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import named_result
from tests.engine.test_gui_browser import _copy_runner, result as result
from tests.engine.test_gui_finish_steps_browser import (
    DONE, JOB, PUT, RECALC, RUN, TODO, WAIT, Case, Logic, _adopted as _detail, _button, _job, _judge, _steps, page as page,
)
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_follow import _exported
from tests.engine.test_gui_gradient_frame_browser import _ARRANGE, _found, _one
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _jobs as _jobs_with_cards
from tests.engine.test_gui_gradient_jobs import NAME, Record, _data, _finish, _place_surrogate
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until
from tests.engine.test_gui_gradient_two_starts import _known_surrogate, _listed_now

NOTHING = (sys.executable, "-c", "pass")
# 起點提交 7c8cfc849 的 prepare.json 有哪些格、照什麼順序。
PREPARE_FIELDS = ["schema_version", "scheme_id", "request", "input_version", "build_id", "created_at", "state", "stop_requested",
                  "start_attempted", "job_id", "message", "build_state", "log_tail", "max_full_solves", "stop_residual"]


class Chain(FakeLauncher):
    """會接續的假服務層：:meth:`ends` 是「這一步的命令列結束了」。"""

    def ends(self, job_id: str, code: int = 0, *, between: Callable[[], None] | None = None) -> None:
        """``between``：紀錄寫好、接續那一支還沒動手的那一刻，別人（按按鈕的人）插進來做的事。"""
        from aosr.gui import gradient_carry_run

        unit, argv = next((unit, argv) for unit, argv, _, _ in reversed(self.launched) if unit.startswith(f"aosr-gradient-{job_id}-"))
        gradient_exec.write_exit(Path(argv[3]), gradient_exec.StepExit(exit_code=code, finished_at=time.time()))
        if between is not None:
            between()
        if "--then" in argv and code != EXIT_STOPPED:
            then = argv[argv.index("--then") + 1:argv.index("--")]
            assert then[1:3] == ["-m", "aosr.gui.gradient_carry_run"]
            gradient_carry_run.main(then[3:])
        self.active.discard(unit)


@pytest.fixture
def chain(monkeypatch: pytest.MonkeyPatch) -> Chain:
    """接續那一支拿到的開服務層換成同一個假的；它開的一般計算換成什麼都不做的一支。"""
    try:
        from aosr.gui import gradient_carry_run
    except ImportError:
        pytest.fail("還沒有做完自動接著做的那一支")
    found = Chain()
    monkeypatch.setattr(gradient_carry_run, "SystemdLauncher", lambda: found)
    monkeypatch.setattr(gradient_carry_run, "own_scope", lambda command: NOTHING)
    return found


def _manager(data_dir: Path, launcher: FakeLauncher, cards: int = 1) -> GradientJobs:
    return _jobs_with_cards(data_dir, launcher, Cards(cards))


def _ask(data_dir: Path, launcher: FakeLauncher, scenario: Callable[[httpx.AsyncClient], Awaitable[None]]) -> None:
    """開一個網頁、問完就關。"""
    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="c" * 40, data_dir=data_dir, gradient_launcher=launcher, runner=NOTHING))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            await scenario(client)
    asyncio.run(go())


def _searched(data_dir: Path, job_id: str, value: float | None = 3.0) -> Path:
    """搜尋命令列留下的檔；``value`` 是 None 就是結果檔讀不到分數。"""
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    (folder / folder_files.RESULT_FILE).write_text("{}" if value is None else json.dumps({"value": value}), encoding="utf-8")
    return folder


def _recalculated(data_dir: Path, job_id: str, exported: Record | None = None) -> None:
    """完整重算那一步留下的檔。"""
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    text = json.dumps(_exported() if exported is None else exported)
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")


def _started(data_dir: Path, chain: Chain) -> tuple[GradientJobs, str]:
    jobs = _manager(data_dir, chain)
    return jobs, str(jobs.start(NAME, GradientRequest(), carry_on=True)["job_id"])


def _adopted(data_dir: Path, job_id: str) -> Record | None:
    path = data_dir / "gradient" / job_id / ADOPTED_FILE
    return cast(Record, json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None


def _runs(data_dir: Path) -> list[str]:
    return [path.stem for path in (data_dir / "runs").glob("*.json")]


def _carry(view: Record) -> tuple[object, object]:
    carry = cast(Record, view["carry"])
    return carry["state"], carry["text"]


# ---- 一路做完 ----

def test_pressed_once_and_the_page_closed_it_still_ends_up_in_04(tmp_path: Path, chain: Chain, monkeypatch: pytest.MonkeyPatch,
                                                                  result: SchemeResult) -> None:
    """按一次開始、網頁就關了：抓後兩步要等人回來按、或做完了 04 的清單還是沒有那一份。"""
    from aosr.gui import gradient_carry_run

    data_dir, seen = _data(tmp_path), list[Record]()

    async def press(client: httpx.AsyncClient) -> None:
        reply = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"carry_on": True})
        assert reply.status_code in (200, 201), reply.text
        seen.append(reply.json())

    _ask(data_dir, chain, press)
    job_id = str(seen[0]["job_id"])
    name = adopted_name(NAME, job_id)
    runner = _copy_runner(tmp_path, named_result(result, name))
    monkeypatch.setattr(gradient_carry_run, "own_scope", lambda command: runner)
    # 從這裡起沒有網頁。
    _searched(data_dir, job_id)
    chain.ends(job_id)
    assert [unit for unit, *_ in chain.launched] == [f"aosr-gradient-{job_id}-0", f"aosr-gradient-{job_id}-1"]
    _recalculated(data_dir, job_id)
    chain.ends(job_id)
    adopted = _adopted(data_dir, job_id)
    assert adopted is not None and adopted["scheme_id"] == name and (data_dir / "schemes" / f"{name}.json").is_file()
    assert len(chain.launched) == 2 and chain.active == set()
    written = data_dir / "results" / f"{adopted['run_id']}.json"
    _wait_until(lambda: written.is_file() and written.stat().st_size == (tmp_path / "fixture-result.json").stat().st_size)

    async def next_day(client: httpx.AsyncClient) -> None:
        listed = (await client.get("/api/results")).json()["results"]
        assert [(row["run_id"], row["scheme_id"]) for row in listed] == [(adopted["run_id"], name)]
        job, = (await client.get("/api/gradient/jobs")).json()["jobs"]
        assert job["state"] == "done" and job["carry"] == {"state": "adopted", "text": None, "follow": job_id}

    _ask(data_dir, chain, next_day)


# 真的另一個行程當接續那一支：開服務層是假的，一般計算是考卷給的那一支。
_CARRY_PROCESS = """
import json, sys
from aosr.gui import gradient_carry_run
from tests.engine._fake_launcher import FakeLauncher
runner = tuple(json.loads(sys.argv.pop(1)))
gradient_carry_run.SystemdLauncher = FakeLauncher
gradient_carry_run.own_scope = lambda command: runner
raise SystemExit(gradient_carry_run.main(sys.argv[1:]))
"""


def test_the_run_in_04_is_still_followed_after_the_one_that_opened_it_is_gone(tmp_path: Path, chain: Chain, result: SchemeResult) -> None:
    """接續那一支開好一般計算自己就結束了：抓網頁把還在算的當成死掉、或算完了還卡在「正在算」。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    chain.ends(job_id)
    _recalculated(data_dir, job_id)
    _finish(data_dir, chain, jobs.get(job_id), 0)
    runner = _copy_runner(tmp_path, named_result(result, adopted_name(NAME, job_id)), wait=True)
    argv = chain.launched[1][1]
    then = argv[argv.index("--then") + 1:argv.index("--")]
    subprocess.run([sys.executable, "-c", _CARRY_PROCESS, json.dumps(runner), *then[3:]], check=True, timeout=60,
                   env=forward_cpu_pins(child_process_env()), cwd=repo_root())
    run_id = str(cast(Record, _adopted(data_dir, job_id))["run_id"])
    page = JobManager(data_dir, NOTHING, "c" * 40, config_path("capabilities.toml"))
    assert page.get(run_id)["status"] == "running"
    (tmp_path / "release").touch()
    _wait_until(lambda: page.get(run_id)["status"] != "running")
    assert page.get(run_id)["status"] == "done"


@pytest.mark.parametrize("card", [None, 1])
def test_the_next_step_is_exactly_what_pressing_the_button_opens(tmp_path: Path, chain: Chain, card: int | None) -> None:
    """自動開的完整重算跟手動按的比：服務名、佔哪張卡（完整重算不記卡號）、命令列、環境、工作資料夾都要一樣。"""
    opened = []
    for how in ("auto", "hand"):
        data_dir, launcher = _data(tmp_path / how), chain if how == "auto" else FakeLauncher()
        jobs = _manager(data_dir, launcher, 2)
        view = jobs.start(NAME, GradientRequest(gpu_index=card), carry_on=how == "auto")
        job_id = str(view["job_id"])
        _searched(data_dir, job_id)
        if how == "auto":
            chain.ends(job_id)
        else:
            _finish(data_dir, launcher, view, 0)
            jobs.endpoint(job_id)
        unit, argv, env, cwd = launcher.launched[1]
        command = [word.replace(str(data_dir), "<資料>").replace(job_id, "<工作>") for word in argv[argv.index("--"):]]
        opened.append((unit.replace(job_id, "<工作>"), command, env, cwd))
        assert launcher.active == {unit}
    assert opened[0] == opened[1] and opened[0][0] == "aosr-gradient-<工作>-1"


# ---- 停止 ----

@pytest.mark.parametrize("when", ["running", "too late", "between"])
@pytest.mark.parametrize("step", ["search", "recalculate"])
def test_stop_never_opens_the_next_step_and_pressing_again_carries_on(tmp_path: Path, chain: Chain, step: str, when: str) -> None:
    """按停止：正在跑（命令列回已停止）、來不及停（那一步還是做完了）、剛好在兩步之間，都不准自己開下一步；人按了才再接。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    if step == "recalculate":
        chain.ends(job_id)
        if when != "running":  # 真的停在半路的沒有做完的檔
            _recalculated(data_dir, job_id)
    before = len(chain.launched)
    if when == "between":
        chain.ends(job_id, between=lambda: cast(None, jobs.stop(job_id)))
    else:
        jobs.stop(job_id)
        chain.ends(job_id, EXIT_STOPPED if when == "running" else 0)
    assert len(chain.launched) == before and _adopted(data_dir, job_id) is None and _runs(data_dir) == []
    view = jobs.get(job_id)
    if when == "running":
        assert view["state"] == ("stopped" if step == "search" else "endpoint_stopped") and _carry(view) == ("ahead", None)
        if step == "search":
            jobs.resume(job_id)
            chain.ends(job_id)  # 人按了接著跑：做完又自己接下去
        else:
            jobs.endpoint(job_id)
    else:
        assert view["state"] == ("searched" if step == "search" else "done") and _carry(view) == ("held", "你按了停止")
        if step == "recalculate":
            return  # 剩下的就是人按「放進 04 結果」，跟以前同一顆
        jobs.endpoint(job_id)
    assert jobs.get(job_id)["state"] == "endpoint_running"
    _recalculated(data_dir, job_id)
    chain.ends(job_id)
    assert _adopted(data_dir, job_id) is not None and len(_runs(data_dir)) == 1


# ---- 沒做成 ----

@pytest.mark.parametrize("step", ["search", "recalculate"])
def test_a_step_that_ends_badly_stops_right_there(tmp_path: Path, chain: Chain, step: str) -> None:
    """上一步不是成功結束：停在那一步，不開下一步、不自己再跑一次、前面做好的不重做。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    folder = _searched(data_dir, job_id)
    if step == "recalculate":
        chain.ends(job_id)
    kept, before = (folder / folder_files.RESULT_FILE).read_bytes(), len(chain.launched)
    chain.ends(job_id, 1)
    assert len(chain.launched) == before and chain.active == set() and _adopted(data_dir, job_id) is None
    view = jobs.get(job_id)
    assert view["state"] == ("failed" if step == "search" else "endpoint_failed")
    assert (folder / folder_files.RESULT_FILE).read_bytes() == kept
    assert cast(Record, view["actions"])["resume" if step == "search" else "endpoint"] is True


def test_not_accepted_into_04_says_why_and_waits(tmp_path: Path, chain: Chain) -> None:
    """重算好了、卻放不進 04：停在那一步、寫原因，不留半份方案、不自己再試。"""
    data_dir, bad = _data(tmp_path), _exported()
    cast(Record, bad["scene"])["room_m"] = "不是房間"
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    chain.ends(job_id)
    _recalculated(data_dir, job_id, bad)
    chain.ends(job_id)
    view = jobs.get(job_id)
    state, text = _carry(view)
    assert view["state"] == "done" and state == "held" and "過不了網頁的方案檢查" in str(text)
    assert _adopted(data_dir, job_id) is None and _runs(data_dir) == [] and len(chain.launched) == 2
    assert not (data_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").exists()


@pytest.mark.parametrize("why", ["busy", "refused"])
def test_a_recalculation_that_cannot_open_says_why_and_the_button_still_works(tmp_path: Path, chain: Chain, why: str) -> None:
    """別的計算剛好在跑、或服務開不起來：寫原因、不排隊也不重試；人按「完整重算」才開，開了又會自己接下去。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    other = "aosr-gradient-" + "e" * 32 + "-0"
    if why == "busy":
        chain.active.add(other)
    else:
        chain.fail = "考卷說開不起來"
    chain.ends(job_id)
    chain.active.discard(other)
    chain.fail = None
    assert len(chain.launched) == 1
    view = jobs.get(job_id)
    if why == "busy":
        state, text = _carry(view)
        assert view["state"] == "searched" and state == "held" and "別的計算正在跑" in str(text)
    else:
        assert view["state"] in ("searched", "endpoint_failed") and "考卷說開不起來" in json.dumps(view, ensure_ascii=False)
    assert cast(Record, view["actions"])["endpoint"] is True
    jobs.endpoint(job_id)
    _recalculated(data_dir, job_id)
    chain.ends(job_id)
    assert _adopted(data_dir, job_id) is not None


def test_a_machine_that_went_down_between_steps_is_not_shown_as_running(tmp_path: Path, chain: Chain) -> None:
    """兩步中間機器重開（紀錄寫好了、服務不見了、接續沒跑到）：照實寫停在哪、不卡在正在做，人可以按。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    _finish(data_dir, chain, jobs.get(job_id), 0)
    after = _manager(data_dir, chain)  # 網頁也重開了
    view = after.get(job_id)
    state, text = _carry(view)
    assert view["state"] == "searched" and state == "held" and "中斷了" in str(text)
    assert cast(Record, view["actions"]) == {"stop": False, "resume": False, "endpoint": True}
    after.endpoint(job_id)
    _recalculated(data_dir, job_id)
    chain.ends(job_id)
    assert _adopted(data_dir, job_id) is not None


# ---- 人也同時按 ----

def test_pressing_recalculate_while_it_is_being_opened_opens_only_one(tmp_path: Path, chain: Chain) -> None:
    """正在自動接的那一刻人也按了完整重算：只開一次，人拿到看得懂的一句話，不是錯誤頁；畫面那一刻寫正在接。"""
    data_dir = _data(tmp_path)
    jobs, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    replies: list[httpx.Response] = []

    async def press(client: httpx.AsyncClient) -> None:
        listed, = (await client.get("/api/gradient/jobs")).json()["jobs"]
        assert listed["carry"]["state"] == "going" and listed["actions"] == {"stop": True, "resume": False, "endpoint": False}
        replies.append(await client.post(f"/api/gradient/jobs/{job_id}/endpoint", json={}))

    chain.ends(job_id, between=lambda: _ask(data_dir, chain, press))
    assert replies[0].status_code == 409 and "正在自動接著做" in replies[0].json()["error"]
    assert len(chain.launched) == 2 and jobs.get(job_id)["state"] == "endpoint_running"
    with pytest.raises(ActionRefused):
        jobs.endpoint(job_id)  # 接續已經開好了：再按也不會多一個
    assert len(chain.launched) == 2


def test_putting_it_in_04_by_hand_at_the_same_time_makes_one_run(tmp_path: Path, chain: Chain) -> None:
    """正在自動放進 04 時人也按了放進 04：同一份方案、同一筆計算，人那一邊照樣拿到成功的回覆。"""
    data_dir = _data(tmp_path)
    _, job_id = _started(data_dir, chain)
    _searched(data_dir, job_id)
    chain.ends(job_id)
    _recalculated(data_dir, job_id)
    replies: list[httpx.Response] = []

    async def press(client: httpx.AsyncClient) -> None:
        replies.append(await client.post(f"/api/gradient/runs/{job_id}/adopt", json={}))

    by_hand = threading.Thread(target=lambda: _ask(data_dir, chain, press))
    chain.ends(job_id, between=by_hand.start)
    by_hand.join(timeout=60)
    adopted = _adopted(data_dir, job_id)
    assert adopted is not None and replies[0].status_code == 200, replies[0].text
    assert replies[0].json()["adopted"]["run_id"] == adopted["run_id"] and _runs(data_dir) == [adopted["run_id"]]


# ---- 開關關著 ----

def test_switched_off_nothing_changes(tmp_path: Path, chain: Chain) -> None:
    """沒開：命令列沒有接續那一段、資料夾沒有記號、畫面拿到的沒有多一格；做完就停著等人按。"""
    data_dir = _data(tmp_path)
    jobs = _manager(data_dir, chain)
    view = jobs.start(NAME, GradientRequest())
    job_id = str(view["job_id"])
    _searched(data_dir, job_id)
    chain.ends(job_id)
    argv = chain.launched[0][1]
    assert "--then" not in argv and argv[5] == "--" and not (data_dir / "gradient" / job_id / "carry.json").exists()
    now = jobs.get(job_id)
    assert now["state"] == "searched"
    assert not {"carry", "better"} & now.keys() and len(chain.launched) == 1
    jobs.endpoint(job_id)
    _recalculated(data_dir, job_id)
    chain.ends(job_id)
    assert jobs.get(job_id)["state"] == "done" and _adopted(data_dir, job_id) is None and _runs(data_dir) == []


@pytest.mark.parametrize("on", [False, True])
def test_the_switch_goes_through_the_preparing_step_untouched(tmp_path: Path, chain: Chain, on: bool) -> None:
    """要先準備資料的那條路：開關原樣交給開跑；沒開時存檔逐字跟以前一樣，不多一格。"""
    data_dir = _bare_data(tmp_path, surrogate=False)
    jobs = _manager(data_dir, chain)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        started = prepare.start(NAME, GradientRequest(), carry_on=on)
        build = cast(Record, started["build"])
        text = (data_dir / "gradient" / "prepare.json").read_text(encoding="utf-8")
        kept = json.loads(text)
        assert kept.pop("carry_on", None) == (True if on else None)
        if not on:
            # 主線（7c8cfc849）那時寫出來的格子與順序。
            assert list(kept) == PREPARE_FIELDS and text == json.dumps(kept, ensure_ascii=False, separators=(",", ":"))
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, chain, str(build["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: cast(Record, prepare.status()["prepare"])["state"] == "started")
    finally:
        prepare.close()
    assert ("--then" in chain.launched[-1][1]) is on


# ---- 兩張卡各一份 ----

def _two(tmp_path: Path, chain: Chain) -> tuple[Path, GradientJobs, list[str]]:
    """一次開兩份，照卡的順序。"""
    data_dir = _data(tmp_path)
    _known_surrogate(data_dir)
    jobs = _manager(data_dir, chain, 2)
    jobs.start(NAME, GradientRequest(), auto=True, seen=_listed_now(jobs), carry_on=True)
    return data_dir, jobs, [unit.split("-")[2] for unit, *_ in sorted(chain.launched, key=lambda item: item[0][-1])]


@pytest.mark.parametrize("last", [0, 1])
@pytest.mark.parametrize(("ended", "goes_on"), [
    ((3.0, 2.0), 1), ((2.0, 3.0), 0), ((None, 2.0), 1), ((3.0, None), 0), (("failed", 2.0), 1), ((2.0, "failed"), 0), ((2.0, 2.0), None),
])
def test_two_runs_only_the_better_one_goes_on(tmp_path: Path, chain: Chain, ended: tuple[object, object], goes_on: int | None,
                                               last: int) -> None:
    """兩份都結束才接，只接較好的那一份；一份沒算成、或讀不到分數，就接算成的那一份；一樣時接一份就好。誰先做完都一樣。"""
    data_dir, jobs, ids = _two(tmp_path, chain)
    for which in (1 - last, last):
        value = ended[which]
        if value == "failed":
            chain.ends(ids[which], 1)
        else:
            _searched(data_dir, ids[which], cast(float | None, value))
            chain.ends(ids[which])
        if which != last:
            assert len(chain.launched) == 2  # 另一份還在跑：先等
            if value != "failed":
                first = jobs.get(ids[which])
                assert _carry(first)[0] == "waiting" and cast(Record, first["carry"])["follow"] == ids[last]
    assert len(chain.launched) == 3
    chosen = chain.launched[2][0].split("-")[2]
    assert chosen in ids and (goes_on is None or chosen == ids[goes_on]) and chain.launched[2][0] == f"aosr-gradient-{chosen}-1"
    other = next(one for one in ids if one != chosen)
    _recalculated(data_dir, chosen)
    chain.ends(chosen)
    assert _adopted(data_dir, chosen) is not None and _adopted(data_dir, other) is None and len(chain.launched) == 3
    view = jobs.get(other)
    if view["state"] == "searched":  # 另一份留著，人要收尾還是可以
        assert _carry(view)[0] == "passed" and cast(Record, view["carry"])["follow"] == chosen
        jobs.endpoint(other)
        _recalculated(data_dir, other)
        chain.ends(other)
        assert _adopted(data_dir, other) is not None


def test_stopping_the_last_of_two_does_not_open_anything(tmp_path: Path, chain: Chain) -> None:
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one in (first, second):
        _searched(data_dir, one)
    chain.ends(first)
    jobs.stop(second)
    chain.ends(second, EXIT_STOPPED)
    assert len(chain.launched) == 2
    state, text = _carry(jobs.get(first))
    assert state == "held" and "另一份被停掉" in str(text)


def test_stopping_the_first_of_two_lets_the_other_go_on(tmp_path: Path, chain: Chain) -> None:
    """只停掉一張卡：另一張自己好好做完就照樣接下去，兩步之間畫面也寫正在接，不寫停掉了。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one in (first, second):
        _searched(data_dir, one)
    jobs.stop(first)
    chain.ends(first, EXIT_STOPPED)
    seen: list[object] = []
    chain.ends(second, between=lambda: seen.append(_carry(jobs.get(second))))
    assert seen == [("going", None)] and [unit for unit, *_ in chain.launched[2:]] == [f"aosr-gradient-{second}-1"]


# ---- 兩張卡各一份的時間差（獨立審查 r1 三條）：紀錄先寫好、接續那一支晚一點才動手 ----

def _refused_or_ok(press: Callable[[], object]) -> str:
    """按下去的回覆：受理是空字串，被擋就是那句話。"""
    try:
        press()
    except ActionRefused as error:
        return str(error)
    return ""


def test_stopping_the_last_one_also_holds_the_one_already_waiting(tmp_path: Path, chain: Chain) -> None:
    """第一份做完、它的接續還沒動手，人停掉還在跑的第二份：抓第一份隨後照樣自己開算。人再按接著跑，兩份都好了才又自己接。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    _searched(data_dir, first, 1.0)

    def stop_the_other() -> None:
        assert _carry(jobs.get(first))[0] == "waiting"
        assert _refused_or_ok(lambda: jobs.stop(second)) == ""
        chain.ends(second, EXIT_STOPPED)

    chain.ends(first, between=stop_the_other)
    assert len(chain.launched) == 2
    view = jobs.get(first)
    state, text = _carry(view)
    assert state == "held" and "另一份被停掉" in str(text) and cast(Record, view["actions"])["endpoint"] is True
    _searched(data_dir, second, 7.0)
    jobs.resume(second)
    chain.ends(second)
    assert [unit for unit, *_ in chain.launched[2:]] == [f"aosr-gradient-{second}-1-gpu1", f"aosr-gradient-{first}-1"]


@pytest.mark.parametrize("pressed", ["the one on screen", "the one that just ended"])
def test_a_stop_the_screen_offers_is_taken_while_the_other_one_carries(tmp_path: Path, chain: Chain, pressed: str) -> None:
    """較好的那一份先做完，正由後做完那一份的服務替它接：畫面寫停得掉，抓按了被回「不用停」、隨後又開算。
    畫面慢一步、按的是剛做完的那一份也一樣算數。"""
    data_dir, jobs, (better, last) = _two(tmp_path, chain)
    _searched(data_dir, better, 1.0)
    _searched(data_dir, last, 7.0)
    chain.ends(better)
    replies: list[str] = []

    def press() -> None:
        view = jobs.get(better)
        assert _carry(view)[0] == "going" and cast(Record, view["actions"])["stop"] is True
        replies.append(_refused_or_ok(lambda: jobs.stop(better if pressed == "the one on screen" else last)))

    chain.ends(last, between=press)
    assert replies == [""] and len(chain.launched) == 2
    view = jobs.get(better)
    assert _carry(view) == ("held", "你按了停止")
    assert cast(Record, view["actions"]) == {"stop": False, "resume": False, "endpoint": True}
    with pytest.raises(ActionRefused):
        jobs.stop(better)  # 已經停下來了：沒有東西可以再停
    jobs.endpoint(better)
    assert chain.launched[-1][0] == f"aosr-gradient-{better}-1"


@pytest.mark.parametrize("why", ["busy", "no answer", "no answer, both at once"])
def test_once_it_could_not_go_on_the_other_service_does_not_try_again(tmp_path: Path, chain: Chain, monkeypatch: pytest.MonkeyPatch,
                                                                      why: str) -> None:
    """兩份都做完、兩支接續先後（或同時）動手：第一支接不下去、原因寫好了，抓第二支又替它開一次。人按才開。"""
    data_dir, jobs, (better, last) = _two(tmp_path, chain)
    _searched(data_dir, better, 1.0)
    _searched(data_dir, last, 7.0)
    other, asked, seen = "aosr-gradient-" + "e" * 32 + "-0", list[threading.Thread](), list[str]()
    answer = chain.active_units

    def no_answer() -> set[str]:
        monkeypatch.setattr(chain, "active_units", answer)  # 只有這一次問不到
        if why.endswith("at once"):
            asked.append(threading.Thread(target=lambda: chain.ends(last)))
            asked[0].start()
            asked[0].join(timeout=1.0)  # 第二支這時已經動手（該在鎖外等）
        raise LaunchFailed("查詢服務狀態逾時")

    def first_try() -> None:
        if why == "busy":
            chain.active.add(other)
        else:
            monkeypatch.setattr(chain, "active_units", no_answer)
        chain.ends(better)
        chain.active.discard(other)
        seen.append((data_dir / "gradient" / better / "carry.json").read_text(encoding="utf-8"))

    if why.endswith("at once"):
        gradient_exec.write_exit(Path(chain.launched[1][1][3]), gradient_exec.StepExit(exit_code=0, finished_at=time.time()))
        first_try()
        asked[0].join(timeout=30)
    else:
        chain.ends(last, between=first_try)
    reason = "別的計算正在跑" if why == "busy" else "查詢服務狀態逾時"
    assert reason in seen[0] and len(chain.launched) == 2
    view = jobs.get(better)
    state, text = _carry(view)
    assert state == "held" and reason in str(text) and cast(Record, view["actions"])["endpoint"] is True
    jobs.endpoint(better)
    _recalculated(data_dir, better)
    chain.ends(better)
    assert _adopted(data_dir, better) is not None and len(chain.launched) == 3


@pytest.mark.parametrize("scores", [(1.0, 7.0), (7.0, 1.0)])
def test_not_knowing_whether_the_other_one_still_runs_is_a_try_too(tmp_path: Path, chain: Chain, monkeypatch: pytest.MonkeyPatch,
                                                                   scores: tuple[float, float]) -> None:
    """第一份做完時問不到另一份還在不在：原因寫好了，另一份隨後做完也不替誰自動再試，不管哪一份較好；兩份都看得到原因。"""
    data_dir, jobs, (first, second) = _two(tmp_path, chain)
    for one, value in zip((first, second), scores, strict=True):
        _searched(data_dir, one, value)

    def no_answer(unit: str) -> bool:
        raise LaunchFailed("查詢服務狀態逾時")

    with monkeypatch.context() as patch:
        patch.setattr(chain, "is_active", no_answer)
        chain.ends(first)
    assert "查詢服務狀態逾時" in (data_dir / "gradient" / first / "carry.json").read_text(encoding="utf-8")
    chain.ends(second)
    assert len(chain.launched) == 2
    for one in (first, second):
        state, text = _carry(jobs.get(one))
        assert state == "held" and "查詢服務狀態逾時" in str(text)
    jobs.endpoint(second)
    assert len(chain.launched) == 3


# 搬到伺服器之前那一頁自己判的（gradient_pair.js，提交 7c8cfc849），照抄、不改。
_OLD_BETTER = r"""
const SEARCHED = new Set(["searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
  "endpoint_failed", "endpoint_blocked", "done"]);
function lastValue(job) {
  const value = job.score ? job.score.value : job.progress ? job.progress.last_value : null;
  return Number.isFinite(value) ? value : null;
}
function oldBetterOf(members) {
  if (members.length < 2 || !members.every((job) => SEARCHED.has(job.state) && job.score && job.score.final)) return null;
  const best = Math.min(...members.map(lastValue));
  const winners = members.filter((job) => lastValue(job) === best);
  return winners.length === 1 ? winners[0].job_id : "same";
}
"""
_COMPARE = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
globalThis.document = {getElementById: () => null, addEventListener() {}, body: null};
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const now = vm.createContext({window: {}, document: globalThis.document});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), now);
now.cases = cases;
const old = vm.createContext({cases});
vm.runInContext(process.argv[2], old);
process.stdout.write(JSON.stringify([vm.runInContext("cases.map(oldBetterOf)", old), vm.runInContext("cases.map(betterOf)", now)]));
"""


def test_the_better_one_is_the_same_as_before_it_moved_to_the_server(tmp_path: Path, chain: Chain) -> None:
    """「哪一份較好」搬到伺服器前後，同一組資料選的是同一份：高低兩種、一樣、一份沒算成、一份讀不到分數、一份還在跑、只有一份。"""
    ended: list[tuple[object, object]] = [(3.0, 2.0), (2.0, 3.0), (2.0, 2.0), (2.0, "failed"), (None, 2.0), (2.0, "running"), (None, None)]
    cases, wanted = [], []
    for index, pair in enumerate(ended):
        chain.launched.clear()
        chain.active.clear()
        data_dir = _data(tmp_path / str(index))
        _known_surrogate(data_dir)
        jobs = _manager(data_dir, chain, 2)
        jobs.start(NAME, GradientRequest(), auto=True, seen=_listed_now(jobs))  # 開關沒開也要標
        ids = [unit.split("-")[2] for unit, *_ in sorted(chain.launched, key=lambda item: item[0][-1])]
        for one, value in zip(ids, pair, strict=True):
            if value == "failed":
                chain.ends(one, 1)
            elif value != "running":
                _searched(data_dir, one, cast(float | None, value))
                chain.ends(one)
        views = {str(view["job_id"]): view for view in cast(list[Record], jobs.listing()["jobs"])}
        cases.append([views[one] for one in ids])
        wanted.append({0: ids[1], 1: ids[0], 2: "same"}.get(index))
    cases.append(cases[0][:1])
    wanted.append(None)
    done = subprocess.run(["node", "-e", _COMPARE, str(STATIC / "gradient_pair.js"), _OLD_BETTER], input=json.dumps(cases),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    before, now = json.loads(done.stdout)
    assert before == now == wanted


# ---- 畫面怎麼寫（不開瀏覽器） ----

def _on(state: str, now: str, text: str | None = None) -> Record:
    actions: Record = {"actions": {"stop": True, "resume": False, "endpoint": False}} if now == "going" else {}
    return {"job": _job(state, carry={"state": now, "text": text, "follow": JOB}, **actions)}


# 自動接著做的期間三步寫「正在做」，不寫「等你按」；右下角照收尾表那一格的樣子（這一步在做＝下一顆灰著）。
CARRIED: list[Case] = [
    ("還在最佳化", _on("searching", "ahead"), "正在最佳化材料", [RUN, TODO, TODO], ("none", RECALC, True), False),
    ("等另一張卡", _on("searched", "waiting"), "最佳化好了，等另一張卡做完", [DONE, TODO, TODO], ("none", RECALC, True), False),
    ("正在開完整重算", _on("searched", "going"), "正在計算完整數據", [DONE, RUN, TODO], ("none", PUT, True), False),
    ("正在重算", _on("endpoint_running", "ahead"), "正在計算完整數據", [DONE, RUN, TODO], ("none", PUT, True), False),
    ("正在放進 04", _on("done", "going"), "正在放進 04 結果", [DONE, DONE, RUN], ("none", "看結果", True), False),
    ("放好了、細節還沒跟上", _on("done", "adopted") | {"detail": {"adopted": None}, "detailState": "ok"},
     "正在放進 04 結果", [DONE, DONE, RUN], ("none", "看結果", True), False),
    ("放好了、細節還沒讀到", _on("done", "adopted"), "讀取中…", None, ("none", "", False), False),
    ("放好了", _on("done", "adopted") | {"detail": _detail("done"), "detailState": "ok"}, "都做完了", [DONE] * 3, ("result", "看結果", False), False),
    ("接的是另一份", _on("searched", "passed"), "最佳化好了，先留著", [DONE, WAIT, TODO], ("endpoint", RECALC, False), False),
    ("重算沒接下去", _on("searched", "held", "考卷說的"), "最佳化好了，還差 2 步", [DONE, WAIT, TODO], ("endpoint", RECALC, False), False),
    ("沒放進 04", _on("done", "held", "考卷說的") | {"detail": {"adopted": None}, "detailState": "ok"},
     "完整數據算好了，還差 1 步", [DONE, DONE, WAIT], ("adopt", PUT, False), False),
]


def test_while_it_goes_on_by_itself_the_steps_say_doing_not_your_turn(page: Logic) -> None:
    wrong, notes = [], {}
    for name, facts, *wanted in CARRIED:
        view = _judge(page, **facts)
        notes[name] = str(view["note"])
        if [view["head"], _steps(view), _button(view) if view["button"] else ("none", "", False), view["bad"]] != wanted:
            wrong.append((name, view, wanted))
    assert wrong == []
    assert "關掉網頁也會自己做完" in notes["還在最佳化"] and "關掉網頁也會自己做完" in notes["正在重算"]
    assert notes["重算沒接下去"] == notes["沒放進 04"] == "沒有自動接下去：考卷說的。"
    assert _judge(page, **_on("searched", "going"))["stop"] is True  # 兩步之間也停得掉


def test_04_and_the_room_menu_follow_the_one_that_goes_on(page: Logic) -> None:
    """兩份一起開、接下去的是比較早開的那一份：04 頁底與房間選單跟著它，不跟最近那份等人按。"""
    other = "b" * 32
    jobs = [_job("endpoint_running", carry={"state": "ahead", "text": None, "follow": JOB}),
            _job("searched", job_id=other, created_at=11.0, carry={"state": "passed", "text": None, "follow": JOB})]
    seen = cast(Record, page.evaluate("jobs => { window.finishSteps.listed({jobs, busy: null}, 1); return window.finishSteps.view('demo'); }", jobs))
    assert seen["job"] == JOB and seen["head"] == "正在計算完整數據" and seen["running"] is True


def test_a_pair_going_on_by_itself_is_not_listed_as_waiting_for_you() -> None:
    """紀錄分組：接下去的那一份在跑、放好了、沒算成，整次就照它分；沒接的另一份不把它拉進「等你收尾」。"""
    passed = (_one(8, "wait", "最佳化好了，先留著", 1)[0], {"kind": "wait", "head": "最佳化好了，先留著", "passed": True})
    groups = [_found(_one(8, kind, "考卷", 0), passed) for kind in ("running", "done", "bad", "wait")]
    done = subprocess.run(["node", "-e", _ARRANGE, str(STATIC / "gradient_pair.js")], input=json.dumps([[one] for one in groups]),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert [arranged[0][0] for arranged in json.loads(done.stdout)] == ["正在跑", "已進 04", "沒算成", "等你收尾"]


# ---- 接線與執行入口 ----

def test_what_runs_behind_the_page_is_wired_like_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """接續那一支不經過網頁自己接線：抓它開的一般計算跟網頁開的不是同一支、或為了接線把算聲音的大套件整包載進來。"""
    from aosr.gui import gradient_carry_run

    settings = GuiSettings(engine_commit="c" * 40, data_dir=tmp_path / "data", gradient_launcher=FakeLauncher())
    page = GuiHandlers(settings)
    follow = gradient_carry_run.build_follow(page.data_dir, engine_commit="c" * 40, capabilities=page.capabilities_path, settings=None)
    assert tuple(page.jobs.runner) == gradient_carry_run.RUN_SCHEME
    assert tuple(follow.jobs.runner) == gradient_carry_run.own_scope(gradient_carry_run.RUN_SCHEME)
    assert tuple(follow.jobs.runner)[-len(gradient_carry_run.RUN_SCHEME):] == gradient_carry_run.RUN_SCHEME
    assert follow.gradient.scheme_lock is follow.jobs._lock
    loaded = subprocess.run([sys.executable, "-c", "import sys, aosr.gui.gradient_carry_run; print('jax' in sys.modules)"],
                            capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=True)
    assert loaded.stdout.strip() == "False"


def _exec(tmp_path: Path, command: str) -> tuple[list[str], Path]:
    mark = tmp_path / "carried"
    return [sys.executable, "-m", "aosr.gui.gradient_exec", str(tmp_path / "0.exit.json"), str(tmp_path / "0.log"), "--then",
            sys.executable, "-c", f"import json,pathlib; pathlib.Path({str(mark)!r}).write_text(pathlib.Path({str(tmp_path / '0.exit.json')!r}).read_text())",
            "--", sys.executable, "-c", command], mark


@pytest.mark.parametrize("code", [0, EXIT_STOPPED])
def test_the_real_wrapper_calls_the_next_one_after_the_record_is_written(tmp_path: Path, code: int) -> None:
    """真的執行入口：這一步的離開碼先寫好才叫接續那一支；回「已停止」就不叫。這一步自己的紀錄跟沒接續時一樣。"""
    argv, mark = _exec(tmp_path, f"raise SystemExit({code})")
    subprocess.run(argv, check=True, env=forward_cpu_pins(child_process_env()), timeout=60)
    record = gradient_exec.StepExit.model_validate_json((tmp_path / "0.exit.json").read_text(encoding="utf-8"))
    assert record.exit_code == code and mark.is_file() is (code == 0)
    if code == 0:
        assert gradient_exec.StepExit.model_validate_json(mark.read_text(encoding="utf-8")) == record


def test_the_real_wrapper_told_to_stop_does_not_go_on(tmp_path: Path) -> None:
    """跑到一半收到停止、命令列卻剛好自己成功結束：還是不叫接續那一支。"""
    ready = tmp_path / "ready"
    argv, mark = _exec(tmp_path, "import pathlib,signal,sys,time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
                                 f"pathlib.Path({str(ready)!r}).touch(); time.sleep(60)")
    process = subprocess.Popen(argv, env=forward_cpu_pins(child_process_env()))
    _wait_until(ready.is_file)
    process.send_signal(signal.SIGTERM)
    process.wait(timeout=60)
    record = gradient_exec.StepExit.model_validate_json((tmp_path / "0.exit.json").read_text(encoding="utf-8"))
    assert record.exit_code == 0 and record.signals and not mark.exists()
