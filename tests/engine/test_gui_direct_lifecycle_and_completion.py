"""一份直解工作從開跑到做完（#1093、#2097、#2132、#2216）：每一步的狀態與按得到的鈕、停在半路接不接得起來、沒留離開碼時怎麼判做完。

開服務是假的（``DirectRaces``），搜尋資料夾的檔照產品的文件模型寫；判「真的做完了沒」走產品自己核摘要那一支，沒有一格是算出來的。
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import pytest

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_FAILED, EXIT_STOPPED
from aosr.gradient.result_documents import (
    DIRECT_ENDPOINT_VERSION, DIRECT_RESULT_VERSION, Components, DirectEndpointRecord, FormalRun, GradientResult, SurfaceSpec, file_sha256,
)
from aosr.gui import gradient_completion, gradient_resumable
from aosr.gui.gradient_completion import FolderCheck, FolderSnapshot
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs, JobBusy, LaunchFailed
from aosr.gui.gradient_resumable import INPUT_TEXT, OLD_TEXT, PROGRAM_TEXT, UNCHECKED_TEXT
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import (
    DirectPage, DirectRaces, _current_program, _direct_data, _direct_ended, _direct_exported, _direct_folder, _direct_jobs, _direct_open, _direct_press,
    _direct_room, _direct_searched, _direct_serve, _flags, _refused,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import STATUS, Record
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as PAIR_NAME, searching, symmetry_document

StepKind = Literal["start", "resume", "endpoint"]
KINDS: tuple[StepKind, ...] = ("start", "resume", "endpoint")
ENDINGS = ("refused", "gone", "late", "unreachable", "exited")
OLD_PHYSICS, OLD_PROGRAM = "phys-v1:" + "0" * 64, "calc-v1:" + "0" * 64
LONG_CODE = re.compile(r"[0-9a-f]{12}|phys-v1|calc-v1|sha256", re.IGNORECASE)
WAIT_S = 60


def _on(view: Record) -> list[str]:
    """現在按得到的鈕。"""
    return [name for name, on in cast(dict[str, bool], view["actions"]).items() if on]


def _halted(jobs: GradientJobs, launcher: FakeLauncher, code: int = EXIT_STOPPED, **changes: object) -> tuple[str, Path]:
    """最佳化到一半停了（``code`` 1 是沒算成）；``changes`` 換掉專案檔裡的幾格，資料夾名跟著重算。每次步數不同，開得了好幾份。"""
    job_id = _direct_press(jobs, max_steps=40 + len(launcher.launched))
    folder = _direct_folder(jobs.data_dir, job_id, None, **changes)
    _direct_ended(jobs, launcher, job_id, code)
    return job_id, folder


def _views(jobs: GradientJobs) -> list[Record]:
    return cast(list[Record], jobs.listing()["jobs"])


# ---- 整條路 ----

def test_every_step_from_stop_to_searched_shows_the_right_state_and_buttons(tmp_path: Path) -> None:
    """卡 2 上的一份：搜尋中按停止只放記號 → 已停止、還不能重算 → 另一張卡在跑也能接續，用同一張卡、同一個快取位置 → 搜完；
    那時另一張卡還在跑，完整重算照舊獨佔整台，要回忙。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        job_id = page.opened(card=1)
        cache, = _flags(page.command(), "--model-cache")
        folder = _direct_folder(page.data_dir, job_id, STATUS)
        view = page.view(job_id)
        assert view["state"] == "searching" and cast(Record, view["progress"])["evaluations"] == 7 and view["folder"] == str(folder)
        assert page.act(job_id, "stop").json()["state"] == "stopping"
        assert (folder / folder_files.STOP_FILE).is_file() and page.launcher.stopped == []
        _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED)
        view = page.view(job_id)
        assert view["state"] == "stopped" and _on(view) == ["resume"]
        _refused(page.act(job_id, "endpoint"), 409, "refused")
        other = page.opened(card=0)
        assert page.act(job_id, "resume").json()["state"] == "searching"
        assert page.launcher.launched[-1][0] == f"aosr-gradient-{job_id}-1-gpu1"
        assert page.command() == ["resume", str(folder), "--compute-check", "--gpu-index", "1", "--model-cache", cache, "--clean-model-cache"]
        _direct_ended(page.jobs, page.launcher, job_id)
        view = page.view(job_id)
        assert view["state"] == "searched" and _on(view) == ["endpoint"]
        _refused(page.act(job_id, "endpoint"), 409, "busy")
        with pytest.raises(JobBusy) as busy:
            page.jobs.endpoint(job_id)
        assert busy.value.job_id == other and len(page.launcher.launched) == 3


def test_the_recalculation_says_where_it_is_and_then_done(tmp_path: Path) -> None:
    """完整重算：上一跑的段落檔先清掉才開服務；照段落寫算到哪，段落檔換寫到一半就照舊那一句；做完沒有東西可按、不再讀段落檔。"""
    launcher, stale = DirectRaces(), list[bool]()
    with _direct_serve(_direct_data(tmp_path), launcher, cards=2) as page:
        job_id = page.opened(card=1)
        folder = _direct_searched(page.jobs, launcher, job_id)
        phase = folder_files.EndpointPhase(phase="six_category", started_at="2026-12-04T12:00:00+00:00").model_dump_json()
        kept = folder / folder_files.ENDPOINT_PHASE_FILE
        kept.write_text(phase, encoding="utf-8")
        launcher.opening = lambda: stale.append(kept.exists())
        assert page.act(job_id, "endpoint").status_code == 200
        assert stale == [False] and launcher.units[-1] == f"aosr-gradient-{job_id}-1"  # 名字不帶卡：佔整台
        command = page.command()
        assert command[:4] == ["endpoint", str(folder), "--device", "gpu"] and _flags(command, "--formal-store")[0].startswith(str(page.data_dir))
        plain = page.view(job_id)["state_text"]
        kept.write_text(phase, encoding="utf-8")
        assert page.view(job_id)["state_text"] == "終點計算中（六類評分對照：改後、原牆各算一次高頻報告）" != plain
        kept.write_text("{", encoding="utf-8")
        view = page.view(job_id)
        assert (view["state"], view["state_text"]) == ("endpoint_running", plain)
        kept.write_text(phase, encoding="utf-8")
        exported = _direct_exported(folder)
        _direct_ended(page.jobs, launcher, job_id)
        view = page.view(job_id)
        assert view["state"] == "done" and _on(view) == [] and view["state_text"] == "做完了：終點算好、方案已匯出"
        assert cast(Record, view["endpoint"])["exported_scheme"] == str(exported)


def test_stop_before_the_folder_exists_or_during_the_recalculation_stops_the_service(tmp_path: Path) -> None:
    """開跑前核對那一段（還沒有搜尋資料夾）、完整重算中按停止：停的是服務；核對中停掉的沒有東西可以接。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        assert page.act(job_id, "stop").json()["state"] == "stopping" and page.launcher.stopped == [f"aosr-gradient-{job_id}-0"]
        _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED)
        view = page.view(job_id)
        assert view["state"] == "stopped" and _on(view) == [] and "可以接續" not in str(view["state_text"])
        again = page.opened()
        folder = _direct_searched(page.jobs, page.launcher, again)
        page.act(again, "endpoint")
        assert page.act(again, "stop").json()["state"] == "endpoint_stopping"
        assert page.launcher.stopped[1:] == [f"aosr-gradient-{again}-1"] and not (folder / folder_files.STOP_FILE).exists()
        _direct_ended(page.jobs, page.launcher, again, EXIT_STOPPED)
        view = page.view(again)
        assert view["state"] == "endpoint_stopped" and _on(view) == ["endpoint"]


@pytest.mark.parametrize("worker_started", [False, True])
def test_stop_right_after_resume_stops_the_service_until_the_worker_is_up(tmp_path: Path, worker_started: bool) -> None:
    """接續剛開、工作行程還沒起來：放記號會被命令列一起清掉，所以直接停服務；起來了才放記號。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        folder = _direct_folder(page.data_dir, job_id, STATUS)  # 上一步的狀態檔：開始時間在接續之前
        _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED)
        assert page.act(job_id, "resume").status_code == 200
        if worker_started:
            later = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + 5))
            (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"started_at": later}), encoding="utf-8")
        assert page.act(job_id, "stop").json()["state"] == "stopping"
        assert (folder / folder_files.STOP_FILE).is_file() is worker_started
        assert page.launcher.stopped == ([] if worker_started else [f"aosr-gradient-{job_id}-1"])


def test_only_a_search_that_stopped_takes_a_follow_up(tmp_path: Path) -> None:
    """正在跑的不准接續，沒在跑的不准停，跑到一半失敗的可以接續；還沒正式發布的暫存資料夾不算搜尋資料夾。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        root = page.data_dir / "gradient" / job_id / "root"
        published = _direct_folder(page.data_dir, job_id)
        temporary = published.rename(root / ".abcd-xyz")
        assert page.jobs.folder(page.jobs._job(job_id)) is None and page.view(job_id)["state"] == "checking"
        temporary.rename(published)
        assert page.view(job_id)["state"] == "searching"
        assert "不能接續" in _refused(page.act(job_id, "resume"), 409, "refused")
        _direct_ended(page.jobs, page.launcher, job_id, 1)
        view = page.view(job_id)
        assert view["state"] == "failed" and _on(view) == ["resume"]
        assert "沒有在算" in _refused(page.act(job_id, "stop"), 409, "refused")
        assert len(page.launcher.launched) == 1 and page.launcher.stopped == []


@pytest.mark.parametrize(("stop_first", "state"), [(False, "interrupted"), (True, "stopped")])
def test_a_service_gone_without_an_exit_record_is_not_shown_as_running(tmp_path: Path, stop_first: bool, state: str) -> None:
    """服務被強殺、機器重開（沒有離開碼檔）：按過停止的是已停止，沒按的是中斷，都接得起來；不一直顯示在算、也不當成做完。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        _direct_folder(page.data_dir, job_id)
        if stop_first:
            page.act(job_id, "stop")
        page.launcher.active.clear()
        view = page.view(job_id)
        assert view["state"] == state and _on(view) == ["resume"]


@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize(("now", "said"), [(1, "沒有 1 號"), (None, "數不出這台有幾張顯卡")])
def test_resume_does_not_add_a_step_for_a_card_that_is_gone(tmp_path: Path, now: int | None, said: str, reopened: bool) -> None:
    """原卡不在了、或數不到卡：接續不多記一步、不開服務、一個檔都不多；網頁中途重開過也一樣。卡回來了照原卡接續。"""
    data_dir, launcher, count = _direct_data(tmp_path), FakeLauncher(), list[int | None]([2])
    jobs = _direct_jobs(data_dir, launcher, lambda: count[0])
    job_id = _direct_press(jobs, card=1)
    _direct_folder(data_dir, job_id)
    _direct_ended(jobs, launcher, job_id, EXIT_STOPPED)
    if reopened:
        jobs = _direct_jobs(data_dir, launcher, lambda: count[0])

    def files() -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in data_dir.rglob("*") if path.is_file()}

    before, count[0] = files(), now
    with pytest.raises(ActionRefused, match=said):
        jobs.resume(job_id)
    assert len(launcher.launched) == 1 and files() == before and jobs.get(job_id)["state"] == "stopped"
    count[0] = 2
    jobs.resume(job_id)
    assert launcher.launched[-1][0] == f"aosr-gradient-{job_id}-1-gpu1"


def test_resuming_a_search_started_without_ties_sends_no_tie(tmp_path: Path) -> None:
    """關著對稱開跑的搜尋停下之後，設計改成預設開（現在配得上一對）：接續照搜尋資料夾裡存的跑，不補 ``--tie``，存的計畫也沒被改寫。"""
    scheme, zones = Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR})), {"x0": ["b", "a"]}
    off, on = (DesignSettings.model_validate(searching(zones, **more)) for more in ({"left_right_symmetry": "off"}, {}))
    with _direct_serve(_direct_room(tmp_path / "data", scheme, off)) as page:
        job_id = str(page.start(page.shown(PAIR_NAME)).json()["job_id"])
        folder, record = _direct_folder(page.data_dir, job_id), page.data_dir / "gradient" / job_id / "job.json"
        plan = json.loads(record.read_bytes())["plan"]
        assert "ties" not in plan
        _direct_ended(page.jobs, page.launcher, job_id, EXIT_STOPPED)
        write_design(page.data_dir, on, scheme)
        assert len(cast(dict[str, list[object]], page.shown(PAIR_NAME)["plan"])["ties"]) == 1
        assert page.act(job_id, "resume").status_code == 200
        assert page.command()[:3] == ["resume", str(folder), "--compute-check"] and "--tie" not in page.command()
        assert json.loads(record.read_bytes())["plan"] == plan


# ---- 停在半路的那一次接不接得起來 ----

@pytest.mark.parametrize("code", [EXIT_STOPPED, 1])
@pytest.mark.parametrize(("changes", "refusal", "words"), [
    ({"physics_identity": OLD_PHYSICS}, "物理身分跟開始時不同", PROGRAM_TEXT), ({"program_fingerprint": OLD_PROGRAM}, "跟開始時不同", PROGRAM_TEXT),
    ({"scheme_sha256": "0" * 64}, "變了", INPUT_TEXT), ({"materials_path": __file__, "materials_sha256": "0" * 64}, "變了", INPUT_TEXT),
    ({"program_fingerprint": None}, "", OLD_TEXT), ({"template_settings_fingerprint": None}, "", OLD_TEXT)],
    ids=["physics", "program", "scheme snapshot", "material snapshot", "no program recorded", "no settings recorded"])
def test_a_run_that_cannot_go_on_says_so_and_never_launches(tmp_path: Path, changes: Record, refusal: str, words: str, code: int) -> None:
    """程式更新過、快照變了、或當時沒記全：不給「接著跑」，講白話原因、不露長代碼、不說可以接續；硬送也不開服務。
    同一個資料夾交給真的命令列，它也拒收，不是網頁自己多擋。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id, folder = _halted(page.jobs, page.launcher, code, **(changes if refusal else {}))
        if not refusal:  # 舊版缺格：現在的格式寫不出來，直接改檔
            path = folder / folder_files.PROJECT_FILE
            path.write_text(json.dumps(json.loads(path.read_bytes()) | changes), encoding="utf-8")
        view = page.view(job_id)
        assert _on(view) == [] and view["cannot_resume"] == words and not LONG_CODE.search(words)
        assert words in str(view["state_text"]) and "可以接續" not in str(view["state_text"])
        assert _refused(page.act(job_id, "resume"), 409, "cannot_resume") == words
        assert len(page.launcher.launched) == 1 and len(cast(list[object], page.view(job_id)["steps"])) == 1
        if refusal and code == EXIT_STOPPED:
            _, argv, _, cwd = page.launcher.launched[0]
            command = [*argv[argv.index("--") + 1:argv.index("aosr.gradient.cli") + 1], "resume", str(folder)]
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=cwd, timeout=120, check=False,
                                  env=forward_cpu_pins(child_process_env()) | {"CUDA_VISIBLE_DEVICES": ""})
            assert done.returncode == EXIT_FAILED and refusal in done.stderr, done.stderr[-800:]


@pytest.mark.parametrize("how", ["stopped", "failed", "vanished", "unchecked", "a field cannot be read", "refused before: settings",
                                 "refused before: file missing", "refused before: physics"])
def test_a_run_is_only_called_dead_when_that_is_known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """停止、失敗、服務不見、完成狀態一時核不出來、紀錄裡有一格讀不懂、以前被命令列拒過而檔案現在是好的：都照樣給「接著跑」，按了真的開。"""
    refusals = {"settings": "梯度搜尋接續失敗：ValueError：搜尋設定跟開始時不同（設定指紋變了），不接續",
                "file missing": "梯度搜尋接續失敗：FileNotFoundError：[Errno 2] No such file or directory: 'scheme.json'",
                "physics": f"物理身分跟開始時不同（現在 phys-v1:1，開始時 {OLD_PHYSICS}），不接續"}
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id, folder = _halted(page.jobs, page.launcher, 1 if how == "failed" else EXIT_STOPPED)
        steps = page.data_dir / "gradient" / job_id / "steps"
        if how == "vanished":
            (steps / "0.exit.json").unlink()
        elif how == "unchecked":
            monkeypatch.setattr(gradient_completion, "_checked_folder", lambda _snapshot: FolderCheck(unavailable=True))
            (folder / folder_files.RESULT_FILE).write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION}), encoding="utf-8")
        elif how == "a field cannot be read":
            path = folder / folder_files.PROJECT_FILE
            path.write_text(json.dumps(json.loads(path.read_bytes()) | {"physics_identity": 3}), encoding="utf-8")
        elif how.startswith("refused before"):
            assert page.act(job_id, "resume").status_code == 200
            (steps / "1.log").write_text(f"第三階段搜材料 用處理器\n{refusals[how.partition(': ')[2]]}\n", encoding="utf-8")
            _direct_ended(page.jobs, page.launcher, job_id, 1)
        view, launched = page.view(job_id), len(page.launcher.launched)
        assert view["state"] == ("interrupted" if how == "vanished" else "failed" if how == "failed" or how.startswith("refused") else "stopped")
        assert _on(view) == ["resume"] and "cannot_resume" not in view
        assert page.act(job_id, "resume").status_code == 200 and len(page.launcher.launched) == launched + 1


@pytest.mark.parametrize("text", ["", "[]", "{", '{"physics_identity": 3}', '{"scheme_sha256": "x"}'])
def test_a_record_of_an_unknown_version_is_looked_at_only(tmp_path: Path, text: str) -> None:
    """專案檔壞到認不出是哪一版：這一筆照列、講先不動它，每一個動作都關掉；硬送也不開服務、不改那個檔。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id, folder = _halted(page.jobs, page.launcher)
        (folder / folder_files.PROJECT_FILE).write_text(text, encoding="utf-8")
        item = page.items()[job_id]
        assert item["read_only"] is True and "先不動它" in str(item["state_text"]) and _on(item) == [] and "可以接續" not in str(item["state_text"])
        _refused(page.act(job_id, "resume"), 409, "read_only")
        assert len(page.launcher.launched) == 1 and (folder / folder_files.PROJECT_FILE).read_text(encoding="utf-8") == text


@pytest.mark.parametrize("code", [EXIT_STOPPED, 1])
def test_a_dead_run_that_may_be_finished_waits_for_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """程式更新過、結果檔卻已經在：算完了沒一時核不出來時，不給接續、也不叫人另開一次；核出沒算完才是另開一次，核出算完了照舊走下一步。"""
    answer = [FolderCheck(unavailable=True)]
    monkeypatch.setattr(gradient_completion, "_checked_folder", lambda _snapshot: answer[0])
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id, folder = _halted(page.jobs, page.launcher, code, physics_identity=OLD_PHYSICS)

        def seen(found: FolderCheck, spaces: int) -> Record:
            """換了內容才會重核。"""
            answer[0] = found
            (folder / folder_files.RESULT_FILE).write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION}) + " " * spaces, encoding="utf-8")
            return page.view(job_id)

        view = seen(FolderCheck(unavailable=True), 0)
        said, state_text = str(view["cannot_resume"]), str(view["state_text"])
        assert _on(view) == [] and view["completion_unknown"] is True
        assert UNCHECKED_TEXT in said and "程式更新過" in said and "另開一次" not in said and not LONG_CODE.search(said)
        assert said in state_text and state_text.count(UNCHECKED_TEXT) == 1 and "可以接續" not in state_text
        assert UNCHECKED_TEXT in _refused(page.act(job_id, "resume"), 409, "cannot_resume") and len(page.launcher.launched) == 1
        view = seen(FolderCheck(), 1)
        assert _on(view) == [] and view["cannot_resume"] == PROGRAM_TEXT and "completion_unknown" not in view
        view = seen(FolderCheck(completed=True), 2)
        assert view["state"] == "searched" and _on(view) == ["endpoint"] and "cannot_resume" not in view


# ---- 磁碟上這一份程式的身分 ----

class Weighed:
    """假的量身分：``answer`` 是現在的物理身分或要丟的錯，``files`` 變了才算程式檔變過；``count`` 記量了幾次，``now`` 是時鐘。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answer: str | Exception = _current_program()[0]
        self.count, self.files, self.now = 0, (("a.py", 1, 1),), 0.0
        monkeypatch.setattr(gradient_resumable, "physics_identity", self._weigh)
        monkeypatch.setattr(gradient_resumable, "_program_files", lambda: self.files)
        monkeypatch.setattr(gradient_resumable, "_clock", lambda: self.now)
        monkeypatch.setattr(gradient_resumable, "_SEEN", {})

    def _weigh(self, **_inputs: object) -> str:
        self.count += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize("error", [SyntaxError("'(' was never closed"), KeyError("source_directivity")], ids=["half-written", "missing entry"])
def test_a_program_that_cannot_be_weighed_keeps_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                                         error: Exception) -> None:
    """程式檔正寫到一半、能力表缺格：整張清單照樣讀得到，只量一次、只記一則；量不出來不猜，照舊給接續。修好了就重量、改口。"""
    launcher = FakeLauncher()
    jobs = _direct_jobs(_direct_data(tmp_path), launcher)
    alive = {_halted(jobs, launcher)[0] for _ in range(2)}
    dead, _ = _halted(jobs, launcher, physics_identity=OLD_PHYSICS)
    weighed = Weighed(monkeypatch)
    real, weighed.answer = weighed.answer, error
    with caplog.at_level("WARNING", logger=gradient_resumable.__name__):
        assert {str(view["job_id"]) for view in _views(jobs) if _on(view) == ["resume"]} == {*alive, dead}
        assert _on(jobs.get(dead)) == ["resume"] and weighed.count == 1 and len(caplog.records) == 1
    weighed.answer = real
    weighed.now += 5.0
    assert {str(view["job_id"]) for view in _views(jobs) if _on(view) == ["resume"]} == alive and weighed.count == 2


def test_polling_does_not_weigh_the_program_again_every_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """清單輪詢好幾次、每次好幾筆：程式檔沒變就只量一次；程式檔變了要重量，當場改口。"""
    launcher = FakeLauncher()
    jobs = _direct_jobs(_direct_data(tmp_path), launcher)
    for _ in range(3):
        _halted(jobs, launcher)
    weighed = Weighed(monkeypatch)
    for _ in range(4):
        assert [_on(view) for view in _views(jobs)] == [["resume"]] * 3
        weighed.now += 5.0
    assert weighed.count == 1
    weighed.answer, weighed.files = OLD_PHYSICS, (("a.py", 2, 1),)
    assert [_on(view) for view in _views(jobs)] == [[]] * 3 and weighed.count == 2


# ---- 服務查不到的時候，已經知道的照講 ----

def _step_ended(tmp_path: Path, kind: StepKind, ending: str) -> tuple[DirectRaces, GradientJobs, str]:
    """同一次的兩份：第一份跑完了，第二份的 ``kind`` 那一步照 ``ending`` 收場。回第二份的代號。"""
    tail = {"start": "0-gpu1", "resume": "1-gpu1", "endpoint": "1"}[kind]
    launcher = DirectRaces(**({} if ending == "exited" else {tail: "gone" if ending == "late" else ending}))
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    _direct_press(jobs)
    first, second = (unit.split("-")[2] for unit in launcher.units)
    _direct_searched(jobs, launcher, first)
    if kind == "resume":
        _direct_folder(jobs.data_dir, second)
        _direct_ended(jobs, launcher, second, EXIT_STOPPED)
    elif kind == "endpoint":
        _direct_searched(jobs, launcher, second)
    if kind != "start":
        try:
            (jobs.resume if kind == "resume" else jobs.endpoint)(second)
        except LaunchFailed:
            assert ending != "exited"  # 這一步開不起來就是要考的收場
    if ending == "late":
        launcher.active.add(launcher.units[-1])
    return launcher, jobs, second


def _shown(jobs: GradientJobs, job_id: str) -> tuple[object, list[str], list[object]]:
    """畫面拿到的：整份的狀態、按得到的鈕、每一步自己的狀態。"""
    view = jobs.get(job_id)
    return view["state"], _on(view), [step["state"] for step in cast(list[Record], view["steps"])]


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_last_step_says_what_is_known_when_the_service_cannot_be_asked(tmp_path: Path, kind: StepKind, ending: str) -> None:
    """明確被拒、已有離開碼的最後一步，服務失聯也照已知的講；逾時的才再問，查不到就說查不到，晚到的看得到、停得掉。"""
    launcher, jobs, job_id = _step_ended(tmp_path, kind, ending)
    if ending == "exited":
        if kind == "start":
            _direct_folder(jobs.data_dir, job_id)
        _direct_ended(jobs, launcher, job_id)
    running = {"start": "checking", "resume": "searching", "endpoint": "endpoint_running"}[kind]
    failed = {"start": ("failed", [], "finished"), "resume": ("failed", ["resume"], "finished"),
              "endpoint": ("endpoint_failed", ["endpoint"], "finished")}[kind]
    unknown: tuple[str, list[str], str] = ("unknown", [], "unknown")
    ended = ("done", [], "finished") if kind == "endpoint" else ("searched", ["endpoint"], "finished")
    now, lost = {"refused": (failed, failed), "gone": (failed, unknown), "late": ((running, ["stop"], "running"), unknown),
                 "unreachable": (unknown, unknown), "exited": (ended, ended)}[ending]
    before = [] if kind == "start" else ["finished"]
    assert _shown(jobs, job_id) == (now[0], now[1], [*before, now[2]])
    launcher.down = True
    assert _shown(jobs, job_id) == (lost[0], lost[1], [*before, lost[2]])
    launcher.down = False
    launcher.dark.clear()
    if ending == "unreachable":  # 查得到了：沒有離開碼、服務也不在
        assert _shown(jobs, job_id)[0] in ("interrupted", "endpoint_interrupted")
    else:
        assert _shown(jobs, job_id) == (now[0], now[1], [*before, now[2]])


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("kind", KINDS)
def test_an_earlier_step_that_cannot_be_asked_only_changes_its_own_line(tmp_path: Path, kind: StepKind, ending: str) -> None:
    """重試之後上一步的服務查不到：只有它自己那一行寫查不到；這次重試照樣停得掉，跑完了照樣能往下走。"""
    launcher, jobs, job_id = _step_ended(tmp_path, kind, ending)
    earlier = launcher.units[-1]
    launcher.dark.clear()
    launcher.active.discard(earlier)
    if kind == "start":  # 沒開成的沒有資料夾、重試不了：補上資料夾演它後來有寫
        _direct_folder(jobs.data_dir, job_id)
    if ending == "exited":
        _direct_ended(jobs, launcher, job_id, 1)
    (jobs.endpoint if kind == "endpoint" else jobs.resume)(job_id)
    before = [] if kind == "start" else ["finished"]
    line = "finished" if ending in ("refused", "exited") else "unknown"
    launcher.dark.add(earlier)  # 只有上一步那個服務查不到
    assert _shown(jobs, job_id) == ("endpoint_running" if kind == "endpoint" else "searching", ["stop"], [*before, line, "running"])
    listing = jobs.listing()
    assert listing["busy"] == job_id and listing["busy_problem"] is None and "gpu_cards" in listing
    _direct_ended(jobs, launcher, job_id)
    for down in (False, True):  # 跑完了：上一步查不到、整個服務管理都查不到，都還是跑完了
        launcher.down = down
        assert _shown(jobs, job_id) == (*(("done", []) if kind == "endpoint" else ("searched", ["endpoint"])), [*before, line, "finished"])


@pytest.mark.parametrize("bad", [("1",), ("0", "1")])
def test_a_lost_service_brings_no_refused_run_back(tmp_path: Path, bad: tuple[str, ...]) -> None:
    """被拒兩次、之後才開成功的：服務一失聯，之前收掉的那幾筆不准又列出來；跑完的照樣是跑完。"""
    launcher = DirectRaces(**{f"0-gpu{card}": "refused" for card in bad})
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    for attempt in range(2):
        if len(bad) == 1 and attempt == 0:
            _direct_press(jobs)  # 第一份開成了，第二份被拒
        else:
            with pytest.raises(LaunchFailed):
                _direct_press(jobs)
    launcher.settle()
    _direct_press(jobs)
    pair = [str(view["job_id"]) for view in _views(jobs)]
    assert len(pair) == 2 and {unit.split("-")[2] for unit in launcher.active} == set(pair)
    launcher.down = True
    assert [(view["job_id"], view["state"]) for view in _views(jobs)] == [(job_id, "unknown") for job_id in pair]
    launcher.down = False
    for job_id in pair:
        _direct_searched(jobs, launcher, job_id)

    def listed() -> list[list[object]]:
        return [[view[key] for key in ("job_id", "state", "group", "actions", "score")] for view in _views(jobs)]

    known = listed()
    assert [row[:2] for row in known] == [[job_id, "searched"] for job_id in pair]
    launcher.down = True
    assert listed() == known


# ---- 沒留離開碼、離開碼不正常：照檔案核做完沒 ----

def _whole_search(jobs: GradientJobs, job_id: str) -> Path:
    """搜尋真的寫完的那幾個檔：兩本帳與記著它們摘要的結果檔。數字是編的。"""
    folder = _direct_folder(jobs.data_dir, job_id)
    (folder / folder_files.LEDGER_FILE).write_text(json.dumps({"ledger_version": "aosr.material_gradient_ledger.v8"}) + "\n", encoding="utf-8")
    (folder / folder_files.TEMPLATES_FILE).write_text(json.dumps({"ledger_version": "aosr.material_gradient_templates.v5"}) + "\n", encoding="utf-8")
    costs = Components(low_frequency_axis_low=0.1, low_frequency_axis_mid=0.1, low_frequency_axis_seat=0.1, timbre_cost=0.1, listening_cost=0.1,
                       reflections_cost=0.1, reverberation_cost=0.1, matching_cost=0.1, low_frequency_cost=0.3, objective_total=2.0, product_total=2.0)
    surface = SurfaceSpec(surface_id="x0@r0_c0", preset_id=None, thickness_m=None, cavity_m=None, material_digest=None)
    result = GradientResult(format_version=DIRECT_RESULT_VERSION, gradient_id=folder.name, surfaces=(surface,), variable_names=(), theta_hex=(),
                            value=2.0, screening_total=0.3, components=costs, round_stop_reason="考卷", stop_reason="考卷", evaluations=1, rounds=1,
                            template_rounds=1, template_evaluations=0, ledger_sha256=file_sha256(folder / folder_files.LEDGER_FILE),
                            template_ledger_sha256=file_sha256(folder / folder_files.TEMPLATES_FILE), max_residual=1e-14, max_refinement_steps=1)
    (folder / folder_files.RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    return folder


def _whole_recalculation(folder: Path) -> Path:
    """完整重算真的寫完的那幾個檔：兩份方案、兩份 04 報告，與綁著它們摘要的終點檔。回匯出的方案。"""
    exported = _direct_exported(folder)
    for name, text in (("scheme-original.json", "{}"), ("stage-four-chosen.json", '{"which": "chosen"}'), ("stage-four-original.json", '{"which": "original"}')):
        (folder / name).write_text(text, encoding="utf-8")

    def run(scheme: str, report: str) -> FormalRun:
        return FormalRun(scheme_file=scheme, scheme_sha256=file_sha256(folder / scheme), report_file=report, report_sha256=file_sha256(folder / report))

    record = DirectEndpointRecord(
        format_version=DIRECT_ENDPOINT_VERSION, solver="direct", gradient_id=folder.name, engine_commit=None, finished_at="2026-12-27T10:00:00+08:00",
        result_ledger_sha256=file_sha256(folder / folder_files.LEDGER_FILE), result_template_ledger_sha256=file_sha256(folder / folder_files.TEMPLATES_FILE),
        result_sha256=file_sha256(folder / folder_files.RESULT_FILE), chosen=run(exported.name, "stage-four-chosen.json"),
        original=run("scheme-original.json", "stage-four-original.json"))
    (folder / folder_files.ENDPOINT_FILE).write_text(record.model_dump_json(), encoding="utf-8")
    return exported


@pytest.mark.parametrize("name", [folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE, folder_files.RESULT_FILE])
def test_a_whole_search_with_an_abnormal_exit_still_unlocks_the_recalculation(tmp_path: Path, name: str) -> None:
    """結果與兩本帳都寫好了、離開碼卻不正常：核得過就是搜完了，能往下算；其中一個檔改過就不算搜完，只能接著跑。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        folder = _whole_search(page.jobs, job_id)
        _direct_ended(page.jobs, page.launcher, job_id, 1)
        view = page.view(job_id)
        assert view["state"] == "searched" and _on(view) == ["endpoint"]
        path = folder / name
        path.write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION}) if name == folder_files.RESULT_FILE
                        else path.read_text(encoding="utf-8") + '{"phase": "descent"}\n', encoding="utf-8")
        view = page.view(job_id)
        assert view["state"] == "failed" and _on(view) == ["resume"]


def test_a_recalculation_that_lost_its_exit_record_is_judged_by_its_files(tmp_path: Path) -> None:
    """服務不見、沒留離開碼：方案匯出了、終點檔還沒寫，是中斷，能重試；檔案全落地而且核得過，就是做完，不叫人重算；
    匯出的方案事後被改過就不算做完、也不給重試，請人改名保留。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        folder = _whole_search(page.jobs, job_id)
        _direct_ended(page.jobs, page.launcher, job_id)
        page.act(job_id, "endpoint")
        exported = _whole_recalculation(folder)
        page.launcher.active.clear()
        record = (folder / folder_files.ENDPOINT_FILE).read_bytes()
        (folder / folder_files.ENDPOINT_FILE).unlink()
        view = page.view(job_id)
        assert view["state"] == "endpoint_interrupted" and _on(view) == ["endpoint"]
        (folder / folder_files.ENDPOINT_FILE).write_bytes(record)
        view = page.view(job_id)
        assert view["state"] == "done" and _on(view) == []
        exported.write_text('{"edited": true}\n', encoding="utf-8")
        view = page.view(job_id)
        assert view["state"] == "endpoint_blocked" and _on(view) == []
        assert all(word in str(view["state_text"]) for word in (folder_files.EXPORTED_SCHEME_FILE, "改名保留", "重試"))
        _refused(page.act(job_id, "endpoint"), 409, "refused")
        assert len(page.launcher.launched) == 2 and exported.read_text(encoding="utf-8") == '{"edited": true}\n'


def _checks(monkeypatch: pytest.MonkeyPatch, answer: Callable[[], FolderCheck]) -> list[FolderSnapshot]:
    """核一次記一次；核出什麼由考卷說。"""
    asked: list[FolderSnapshot] = []

    def checked(snapshot: FolderSnapshot) -> FolderCheck:
        if snapshot.folder is None:
            return FolderCheck()
        asked.append(snapshot)
        return answer()

    monkeypatch.setattr(gradient_completion, "_checked_folder", checked)
    return asked


def _to_be_checked(page: DirectPage) -> tuple[str, Path]:
    """完整重算不正常結束、檔案卻都在：要靠核檔案才知道做完沒。"""
    job_id = page.opened(max_steps=9)
    folder = _whole_search(page.jobs, job_id)
    _direct_ended(page.jobs, page.launcher, job_id)
    page.act(job_id, "endpoint")
    exported = _whole_recalculation(folder)
    _direct_ended(page.jobs, page.launcher, job_id, 1)
    return job_id, exported


@pytest.mark.parametrize("found", ["done", "cannot tell"])
def test_the_same_files_are_checked_once_whatever_came_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: str) -> None:
    """核過的同一份內容不重複核，成功與核不出來都一樣；內容改了才重核。核不出來就照講，不叫人改名、也不當成做完。"""
    answer = FolderCheck(completed=True) if found == "done" else FolderCheck(unavailable=True)
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id, exported = _to_be_checked(page)
        asked = _checks(monkeypatch, lambda: answer)
        for _ in range(2):
            view = page.view(job_id)
            assert view["state"] == ("done" if found == "done" else "endpoint_failed")
            assert (UNCHECKED_TEXT in str(view["state_text"])) is (found != "done") and "改名" not in str(view["state_text"])
        page.items()
        assert len(asked) == 1
        exported.write_text(exported.read_text(encoding="utf-8") + " ", encoding="utf-8")
        page.view(job_id)
        assert len(asked) == 2 and hashlib.sha256(exported.read_bytes()).hexdigest() in dict(asked[1].fingerprints or ()).values()


def test_checking_the_files_does_not_hold_up_the_list_or_the_stop_button(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一份正在核做完沒：別份的停止照樣按得到，清單不等它，同一份內容也不另外再核一次。"""
    entered, release, replies = threading.Event(), threading.Event(), list[object]()

    def slow() -> FolderCheck:
        entered.set()
        assert release.wait(timeout=WAIT_S)
        return FolderCheck(completed=True)

    with _direct_serve(_direct_data(tmp_path)) as page:
        checked, _ = _to_be_checked(page)
        asked = _checks(monkeypatch, slow)
        release.set()
        live, = _direct_open(page.jobs)
        release.clear()
        exported = page.jobs.folder(page.jobs._job(checked))
        assert exported is not None
        (exported / folder_files.EXPORTED_SCHEME_FILE).write_text("{ }", encoding="utf-8")  # 內容換過：要重核
        entered.clear()
        asked.clear()
        reader = threading.Thread(target=lambda: replies.append(page.jobs.get(checked)["state"]))
        others = [threading.Thread(target=lambda: replies.append(page.jobs.stop(live)["state"])),
                  threading.Thread(target=lambda: replies.append(len(_views(page.jobs))))]
        reader.start()
        try:
            assert entered.wait(timeout=WAIT_S)
            for thread in others:
                thread.start()
            for thread in others:
                thread.join(timeout=WAIT_S)
            assert sorted(map(str, replies)) == ["2", "stopping"] and len(asked) == 1
        finally:
            release.set()
            reader.join(timeout=WAIT_S)
        assert replies[-1] == "done" and page.launcher.stopped == [f"aosr-gradient-{live}-0"]
