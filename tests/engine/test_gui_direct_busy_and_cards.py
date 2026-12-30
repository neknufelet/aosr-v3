"""整台一次一件、兩張卡各一份，與「開的就是畫面列的那幾份」（直解，#2080、#2102、#2208、#2216）。

忙不忙、有幾張卡都由考卷說；排計畫、排隊、核對與寫檔是產品自己做的。只有一題真的叫搜尋命令列，它在用到顯卡之前就拒收。
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.config.paths import config_path
from aosr.gui import gradient_direct
from aosr.gui.gradient_cards import UNCOUNTED_TEXT, CardRefused
from aosr.gui.gradient_direct import ALL_TAKEN_TEXT
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs, JobBusy, LaunchFailed
from aosr.gui.gradient_plan import DirectRequest, endpoint_arguments
from aosr.gui.gradient_records import GradientJob, write_snapshot_atomic
from aosr.gui.material_editor import user_library_path
from aosr.materials import library
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import (
    JOBS, VIEW, DirectPage, DirectRaces, _direct_data, _direct_jobs, _direct_order, _direct_press, _direct_searched, _direct_serve, _direct_zone, _flags,
    _refused,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, Record
from tests.engine._library_entry_cases import _fixed
from aosr.gui import gradient_cards
from tests.engine._direct_gui_cases import _direct_stopped

OTHER, OTHER_TOO = (f"aosr-gradient-{letter * 32}-0-gpu{card}" for card, letter in enumerate("ab"))
CAVITY = "cavity_range_m = [0.0, 0.250]"
Answer = int | tuple[int, ...] | None


class Queue(FakeLauncher):
    """排隊等整台的開跑鎖時、與服務一送出去時，各另外發生一件事（各一次）。"""

    def __init__(self) -> None:
        super().__init__()
        self.waiting: Callable[[], object] | None = None
        self.sent: Callable[[], object] = lambda: None

    @contextmanager
    def starting(self) -> Iterator[None]:
        meanwhile, self.waiting = self.waiting, None
        if meanwhile is not None:
            meanwhile()
        with self.start_lock:
            yield

    def launch(self, unit: str, argv: object, **given: object) -> None:
        super().launch(unit, argv, **given)  # type: ignore[arg-type]  # expires=2027-06-26 reason=照原樣轉交產品給的那幾格
        self.sent()


class Cards:
    """這台現在有哪幾張卡，考卷隨時改。"""

    def __init__(self, answer: Answer) -> None:
        self.answer = answer

    def __call__(self) -> int | None:
        return cast(int | None, self.answer)


def _files(data_dir: Path) -> dict[str, bytes]:
    return {str(path.relative_to(data_dir)): path.read_bytes() for path in (data_dir / "gradient").rglob("*") if path.is_file()}


def _folders(data_dir: Path) -> set[str]:
    return {path.name for path in (data_dir / "gradient").iterdir()}


# ---- 哪張卡能用 ----

@pytest.mark.parametrize("fields", [{"gpu_index": 0, "device": "cpu"}, {"gpu_index": -1}, {"gpu_index": True}, {"gpu_index": "1"},
                                    {"max_steps": 0}, {"device": "tpu"}, {"frequency_batch": 8}, {"frequency_batch": None}])
def test_a_request_with_a_bad_card_or_an_old_key_is_refused(fields: Record) -> None:
    """卡號要是 0 以上的整數、選了處理器就不能指定卡；舊流程的格子只要出現就拒收。"""
    assert DirectRequest.model_validate({"gpu_index": 1, "device": "gpu"}).gpu_index == 1
    with pytest.raises(ValidationError):
        DirectRequest.model_validate(fields)


@pytest.mark.parametrize(("cards", "card", "message"), [
    (2, 2, "這台只有 2 張顯卡"), ((0, 2), 1, "沒有 1 號"), (None, 0, "不知道這台有幾張顯卡")], ids=["beyond", "missing in the middle", "unknown"])
def test_a_card_the_machine_does_not_have_is_refused(tmp_path: Path, cards: Answer, card: int, message: str) -> None:
    """指定了不存在的卡、或根本不知道有幾張：預覽就拒收、什麼都不留。只剩 0、2 號時 2 號照樣能開，畫面不出現照張數排的選卡那一格。"""
    with _direct_serve(_direct_data(tmp_path), cards=None if cards is None else Cards(cards)) as page:
        assert message in _refused(page.plan(card=card), 409, "refused")
        assert page.launcher.launched == [] and _folders(page.data_dir) == set()
        assert ("gpu_cards" in page.client.get(JOBS).json()) is (cards == 2)
        if cards == (0, 2):
            page.opened(card=2)
            assert page.launcher.launched[-1][0].endswith("-0-gpu2")


@pytest.mark.parametrize(("now", "said"), [(None, "數不出這台有幾張顯卡"), (1, "沒有 1 號"), ((0, 2), "沒有 1 號")], ids=["cannot be counted", "one left", "a gap"])
@pytest.mark.parametrize("when", ["after the preview", "while queued", "while someone holds the job lock"])
def test_the_chosen_card_is_counted_again_right_before_opening(tmp_path: Path, when: str, now: Answer, said: str) -> None:
    """畫面數的那一次不算數：預覽之後、排隊等開跑鎖、清單正拿著工作鎖，哪一刻卡不見都不派給它，一個檔都不多。卡回來了同一個網頁就能開。"""
    data_dir, launcher, cards = _direct_data(tmp_path), Queue(), Cards(2)
    jobs = _direct_jobs(data_dir, launcher, cards)
    shown = gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters(card=1))

    def lose() -> None:
        cards.answer = now

    def press() -> str:
        try:
            return gradient_direct.start(jobs, NAME, _direct_order(shown), str(shown["input_version"]))
        except CardRefused as error:
            return str(error)

    if when == "while someone holds the job lock":
        said_back = list[str]()
        presser = threading.Thread(target=lambda: said_back.append(press()))
        with jobs.lock:
            presser.start()
            deadline = time.monotonic() + 30
            while not launcher.start_lock.locked():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            lose()
        presser.join(30)
        answer, = said_back
    else:
        if when == "after the preview":
            lose()
        else:
            launcher.waiting = lose
        answer = press()
    assert said in answer and launcher.launched == [] and _folders(data_dir) == set()
    cards.answer = 2
    job_id = press()
    assert [unit for unit, *_ in launcher.launched] == [f"aosr-gradient-{job_id}-0-gpu1"]


@pytest.mark.parametrize(("running", "card", "busy"), [
    ("job:cpu", 1, True), ("job:gpu0", 0, True), ("job:gpu0", 1, False),
    ("unit:aosr-gradient-surrogate-" + "a" * 32, 0, True), (f"unit:aosr-gradient-{'b' * 32}-0", 1, True),
    (f"unit:aosr-gradient-{'b' * 32}-0-gpu1", 1, True), (f"unit:aosr-gradient-{'b' * 32}-0-gpu1", 0, False),
    ("unit:aosr-search-" + "a" * 32 + "-0", 0, True), ("unit:aosr-search-" + "a" * 32 + "-0", None, True)])
def test_only_two_searches_on_different_cards_run_together(tmp_path: Path, running: str, card: int | None, busy: bool) -> None:
    """兩份都指定了卡、而且不同張才能同時跑；處理器的、看不出卡號的、別的資料夾的同一張、第一二階段搜尋、舊的建替身服務，都照舊整台擋下。"""
    launcher = FakeLauncher()
    with _direct_serve(_direct_data(tmp_path), launcher, cards=2) as page:
        asked = {} if card is None else {"card": card}
        shown = page.shown(max_steps=9, **asked)
        kind, _, what = running.partition(":")
        holder = what
        if kind == "job":
            holder = page.opened(**({"execution": "local"} if what == "cpu" else {"card": 0}))
        else:
            launcher.active.add(what)
        before, kept = len(launcher.launched), _files(page.data_dir)
        if not busy:
            job_id = page.start(shown).json()["job_id"]
            assert launcher.launched[-1][0] == f"aosr-gradient-{job_id}-0-gpu{card}"
            return
        with pytest.raises(JobBusy) as refused:
            gradient_direct.start(page.jobs, NAME, _direct_order(shown), str(shown["input_version"]))
        assert refused.value.job_id == holder
        said = _refused(page.start(shown), 409, "busy")
        assert "aosr-" not in said and holder not in said
        assert len(launcher.launched) == before and _files(page.data_dir) == kept


# ---- 開的就是畫面列的 ----

def _swap_families(settings: Path) -> None:
    """設定檔裡第 2、第 3 種材料對調。"""
    head, first, second, third = settings.read_text(encoding="utf-8").split("[[family]]")
    settings.write_text("[[family]]".join([head, first, third + "\n", second]), encoding="utf-8")


def _opened(page: DirectPage, since: int) -> list[tuple[str, object]]:
    """第 ``since`` 個以後真的送出去的：哪張卡、每一面從哪種材料開始。"""
    items = page.items()
    return [(f"卡 {int(unit[-1]) + 1}", cast(Record, items[unit.split('-')[2]]["run"])["start_from"]) for unit, *_ in page.launcher.launched[since:]]


def _listed(shown: Record) -> list[tuple[str, object]]:
    return [(str(run["card"]), run["start_from"]) for run in cast(list[Record], shown["runs"])]


def _changes(page: DirectPage, cards: Cards, settings: Path, change: str) -> None:
    """畫面列好之後發生的那一件事。"""
    active = page.launcher.active
    if change == "a card freed":
        active.discard(OTHER)
    elif change in ("a card taken", "both taken", "busy and free again"):
        active |= {OTHER, OTHER_TOO} if change == "both taken" else {OTHER}
        if change == "busy and free again":
            active.discard(OTHER)
    elif change in ("one card left", "a gap", "cannot be counted"):
        cards.answer = 1 if change == "one card left" else (0, 2) if change == "a gap" else None
    elif change.startswith("another page"):
        job_id = _direct_press(page.jobs, card=0)
        if change.endswith("finished one"):
            _direct_searched(page.jobs, page.launcher, job_id)
    elif change == "the design":
        _direct_zone(page.data_dir / "schemes" / f"{NAME}.json", "xL", "r0_c0", material={"kind": "constant_impedance", "impedance_pa_s_m": 7000.0})
    elif change == "the search settings":
        _swap_families(settings)


def _press_again(page: DirectPage, pick: str | None) -> list[tuple[str, object]]:
    """看過新的那一份再按，一定開得起來；回那一個動作列的是哪幾份。"""
    pressed = page.shown()
    again = page.start(pressed, pick)
    if again.status_code != 200:  # 這個網頁 30 秒內沿用上一次數的卡：開始那一刻重數了，照它附的那一份再按
        pressed = cast(Record, again.json()["plan"])
        again = page.start(pressed, pick)
    assert again.status_code == 200, again.text
    offer, = (one for one in cast(list[Record], pressed["actions"]) if pick in (None, one["id"]))
    return _listed(offer)


@pytest.mark.parametrize(("change", "when", "code", "said"), [
    ("nothing", "listed", None, ""), ("only one was free", "listed", None, ""), ("busy and free again", "waiting", None, ""),
    ("a card freed", "waiting", "plan_changed", "能用的卡剛變了"), ("a card taken", "listed", "plan_changed", "能用的卡剛變了"),
    ("a card taken", "waiting", "plan_changed", "能用的卡剛變了"), ("both taken", "waiting", "busy", ALL_TAKEN_TEXT),
    ("one card left", "waiting", "plan_changed", "能用的卡剛變了"), ("a gap", "listed", "plan_changed", "能用的卡剛變了"),
    ("cannot be counted", "waiting", "refused", UNCOUNTED_TEXT), ("another page opened one", "waiting", "plan_changed", "能用的卡剛變了"),
    ("another page finished one", "listed", "plan_changed", "改過"), ("the design", "waiting", "plan_changed", "改過"),
    ("the search settings", "waiting", "plan_changed", "改過")])
def test_what_opens_is_what_the_page_listed(tmp_path: Path, change: str, when: str, code: str | None, said: str) -> None:
    """按下去之前、排隊的時候有事變了：跟畫面列的不同就一份都不開、一個檔都不多；看過新的再按，開的就是新列的那幾份。"""
    settings = tmp_path / "settings.toml"
    settings.write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    launcher, cards = Queue(), Cards(2)
    with _direct_serve(_direct_data(tmp_path), launcher, cards=cards, settings=settings) as page:
        if change in ("only one was free", "a card freed"):
            launcher.active.add(OTHER)
        shown = page.shown()
        assert len(_listed(shown)) == (1 if launcher.active else 2)
        kept, since = _files(page.data_dir), 0

        def happens() -> None:
            nonlocal kept, since
            _changes(page, cards, settings, change)
            kept, since = _files(page.data_dir), len(launcher.launched)

        if when == "listed":
            happens()
        else:
            launcher.waiting = happens
        answer = page.start(shown)
        assert launcher.waiting is None
        if code is None:
            assert answer.status_code == 200 and _opened(page, since) == _listed(shown)
            return
        message = _refused(answer, 409, code)
        assert said in message, message
        assert len(launcher.launched) == since and _files(page.data_dir) == kept
        launcher.active -= {OTHER, OTHER_TOO}
        cards.answer = 2
        page.jobs.cards.now()
        page.client.get(JOBS)
        listed = _press_again(page, "fresh" if change == "another page finished one" else None)
        assert _opened(page, since) == listed


# ---- 搜尋設定、材料庫在預覽之後改了 ----

@contextmanager
def _own_settings(tmp_path: Path, launcher: FakeLauncher) -> Iterator[tuple[DirectPage, Path]]:
    """搜尋設定檔是自己的一份，考卷改得了。"""
    path = tmp_path / "settings.toml"
    path.write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    with _direct_serve(_direct_data(tmp_path), launcher, settings=path) as page:
        yield page, path


def _narrow_cavity(path: Path) -> None:
    """只改第一種材料的空腔上限 25 → 20 公分；名稱與順序都不變。"""
    text = path.read_text(encoding="utf-8")
    assert CAVITY in text
    path.write_text(text.replace(CAVITY, "cavity_range_m = [0.0, 0.200]", 1), encoding="utf-8")


@pytest.mark.parametrize("when", ["after the preview", "while queued", "as the snapshots are written"])
def test_settings_changed_before_sending_open_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """預覽之後、排隊時、快照正在寫的時候改了搜尋設定檔：不開、不留半個資料夾，附上新的預覽；照新的按就開。"""
    launcher = Queue()
    with _own_settings(tmp_path, launcher) as (page, path):
        shown = page.shown(template_hours=2.0)
        if when == "after the preview":
            _narrow_cavity(path)
        elif when == "while queued":
            launcher.waiting = lambda: _narrow_cavity(path)
        else:
            real = write_snapshot_atomic

            def write(target: Path, text: str) -> None:
                monkeypatch.setattr(gradient_direct, "write_snapshot_atomic", real)
                real(target, text)
                _narrow_cavity(path)

            monkeypatch.setattr(gradient_direct, "write_snapshot_atomic", write)
        answer = page.start(shown)
        assert "改過" in _refused(answer, 409, "plan_changed")
        assert launcher.launched == [] and _folders(page.data_dir) == set()
        again = cast(Record, answer.json()["plan"])
        assert again["plan_id"] != shown["plan_id"] and page.start(again).status_code == 200 and len(launcher.launched) == 1


def test_a_library_changed_after_the_preview_opens_nothing(tmp_path: Path) -> None:
    """預覽之後別的分頁改了材料庫：畫面上的範圍已經舊了，不照舊的開，也不偷偷照新的開。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        path = user_library_path(page.data_dir)
        path.write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
        shown = page.shown()
        path.write_text(path.read_text(encoding="utf-8").replace("5000.0", "4000.0"), encoding="utf-8")
        answer = page.start(shown)
        assert "改過" in _refused(answer, 409, "plan_changed") and page.launcher.launched == [] and _folders(page.data_dir) == set()
        assert answer.json()["plan"]["input_version"] != shown["input_version"]


@pytest.mark.parametrize("change", ["nothing", "only a comment"])
def test_the_same_numbers_open_as_previewed(tmp_path: Path, change: str) -> None:
    """控制組：設定檔沒改、或只多一行註解照開，命令列帶著預覽那一份的指紋；以前沒帶指紋的工作紀錄照樣讀得回。"""
    with _own_settings(tmp_path, Queue()) as (page, path):
        shown, wanted = page.shown(), page.jobs.search_settings().full_fingerprint
        if change == "only a comment":
            path.write_text(path.read_text(encoding="utf-8") + "# 只多一行註解\n", encoding="utf-8")
        job_id = page.start(shown).json()["job_id"]
        command = page.command()
        assert _flags(command, "--settings-fingerprint") == [wanted] and _flags(command, "--settings") == [str(path)]
        saved = page.data_dir / "gradient" / job_id / "job.json"
        job = GradientJob.model_validate_json(saved.read_bytes())
        argv = list(job.steps[0].argv)
        at = argv.index("--settings-fingerprint")
        del argv[at:at + 2]
        saved.write_text(job.model_copy(update={"steps": (job.steps[0].model_copy(update={"argv": tuple(argv)}),)}).model_dump_json(), encoding="utf-8")
        assert page.view(job_id)["state"] == "checking"


def test_a_run_refused_by_the_engine_says_why(tmp_path: Path) -> None:
    """服務送出去之後、引擎還沒讀設定檔就被改了：真的命令列自己拒收，沒有開出搜尋資料夾，畫面讀得到那一句。"""
    launcher = Queue()
    with _own_settings(tmp_path, launcher) as (page, path):
        launcher.sent = lambda: _narrow_cavity(path)
        job_id = page.opened()
        unit, argv, _env, cwd = launcher.launched[0]
        command = [word for word in argv if word != "--compute-check"]  # 雲端沒有顯卡；拒收走在用卡之前
        subprocess.run(command, env=forward_cpu_pins(child_process_env()) | {"CUDA_VISIBLE_DEVICES": ""}, cwd=cwd, timeout=300, check=False)
        launcher.active.discard(unit)
        ended = page.view(job_id)
        lines = cast(list[str], cast(list[Record], ended["steps"])[0]["log_tail"])
        assert ended["state"] == "failed" and ended["folder"] is None
        assert "搜尋設定檔剛改過，這次沒有開跑；重新看過再按一次" in lines[-1], lines


# ---- 查忙、開跑鎖、網址 ----

def test_the_list_says_whether_the_machine_is_busy_and_survives_a_blind_service_list(tmp_path: Path) -> None:
    """清單帶著整台忙不忙；查不到服務時清單照回、講查不到，不當成有空，按開始回 503、零開跑。"""
    launcher = DirectRaces()
    with _direct_serve(_direct_data(tmp_path), launcher) as page:
        shown = page.shown()
        listed = page.client.get(JOBS).json()
        assert (listed["jobs"], listed["busy"], listed["busy_problem"]) == ([], None, None)
        launcher.active.add("aosr-gradient-elsewhere-0")
        assert page.client.get(JOBS).json()["busy"] == "aosr-gradient-elsewhere-0"
        launcher.active.clear()
        launcher.down = True
        for headers in ({}, VIEW):
            blind = page.client.get(JOBS, headers=headers)
            assert blind.status_code == 200 and "查不到整台機器現在忙不忙" in blind.json()["busy_problem"]
        assert "沒有回應" in _refused(page.start(shown), 503, "service_unavailable")
        assert launcher.sent == [] and _folders(page.data_dir) == set()


@pytest.mark.parametrize("folders", ["one", "two"])
def test_two_web_processes_cannot_both_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folders: str) -> None:
    """兩個網頁同一刻按開始（同一個或兩個不同的資料夾）：開跑鎖整台共用，只開一個服務，另一邊回忙、或回同一份。"""
    data_dirs = [_direct_data(tmp_path)] * 2 if folders == "one" else [_direct_data(tmp_path / label) for label in ("a", "b")]
    launcher, outcomes, real = FakeLauncher(), list[str](), GradientJobs.active_job

    def slowly(jobs: GradientJobs) -> str | None:
        answer = real(jobs)
        time.sleep(0.3)  # 把查忙到開服務的空檔撐大
        return answer

    managers = [_direct_jobs(data_dir, launcher) for data_dir in data_dirs]
    seen = [gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters()) for jobs in managers]
    monkeypatch.setattr(GradientJobs, "active_job", slowly)

    def press(jobs: GradientJobs, shown: Record) -> None:
        try:
            outcomes.append(gradient_direct.start(jobs, NAME, _direct_order(shown), str(shown["input_version"])))
        except (JobBusy, ActionRefused, LaunchFailed) as error:
            outcomes.append(type(error).__name__)

    threads = [threading.Thread(target=press, args=pair) for pair in zip(managers, seen, strict=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(launcher.launched) == 1 and len(outcomes) == 2
    started = launcher.launched[0][0].split("-")[2]
    assert sorted(outcomes) == sorted([started, started if folders == "one" else "JobBusy"])


def test_everything_handed_to_the_service_is_an_absolute_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """服務的工作目錄不是網頁的：用相對的資料夾、設定檔、能力表開網頁，交出去的路徑都要是絕對的。"""
    _direct_data(tmp_path)
    (tmp_path / "settings.toml").write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    launcher = FakeLauncher()
    jobs = GradientJobs(Path("data"), launcher=launcher, engine_commit="c" * 40, scheme_lock=threading.RLock(), settings_path=Path("settings.toml"),
                        capabilities=Path(os.path.relpath(config_path("capabilities.toml"), tmp_path)))
    _direct_press(jobs)
    argv = launcher.launched[0][1]
    for flag in ("--scheme", "--root", "--capabilities", "--settings", "--model-cache"):
        value, = _flags(argv, flag)
        assert Path(value).is_absolute(), flag
    assert Path(argv[3]).is_absolute() and Path(argv[4]).is_absolute()  # 離開碼檔與輸出檔


def test_an_unknown_action_and_an_unknown_scheme_are_not_found(tmp_path: Path) -> None:
    """不認得的動作、不存在的方案與工作都是找不到，不當成別的錯；什麼都沒停、沒開。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        job_id = page.opened()
        assert page.act(job_id, "explode").status_code == 404
        assert _refused(page.plan("nope"), 404, "not_found")
        assert page.client.get(f"{JOBS}/{'0' * 32}").status_code == 404 and page.act("0" * 32, "stop").status_code == 404
        assert page.launcher.stopped == [] and len(page.launcher.launched) == 1


def test_the_full_recalculation_uses_the_device_and_card_of_the_search(tmp_path: Path) -> None:
    """完整重算的命令列：同一種裝置、同一張卡、共用的正式結果夾，一定帶裝置比對；沒指定卡就不多那一格。"""
    store = tmp_path / "formal"
    plain = ["endpoint", str(tmp_path), "--device", "gpu", "--formal-store", str(store), "--compute-check"]
    assert endpoint_arguments(tmp_path, DirectRequest(device="gpu"), store) == plain
    assert endpoint_arguments(tmp_path, DirectRequest(device="gpu", gpu_index=1), store) == [*plain[:4], "--gpu-index", "1", *plain[4:]]
    assert _flags(endpoint_arguments(tmp_path, DirectRequest(device="cpu"), store), "--device") == ["cpu"]


# ---- 動手前重新數一次卡（#2080 返工；原 test_gui_gradient_gpu_recheck） ----




class CountedCards:
    """假的數卡：``answer`` 是現在的答案；``queue`` 有東西就先照順序回；``asked`` 記問了幾次。"""

    def __init__(self, answer: Answer, *queue: Answer) -> None:
        self.answer, self.queue, self.asked = answer, list(queue), 0

    def __call__(self) -> Answer:
        self.asked += 1
        return self.queue.pop(0) if self.queue else self.answer


def _counted_jobs(data_dir: Path, launcher: FakeLauncher, cards: CountedCards) -> GradientJobs:
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=cards)


@pytest.mark.parametrize("first", [2, None])
def test_polling_does_not_ask_every_time_but_does_not_keep_it_forever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     first: Answer) -> None:
    """抓兩頭：每次輪詢都叫一次 nvidia-smi，或（連問不到都）永遠沿用第一次的答案。"""
    data_dir, cards = _direct_data(tmp_path), CountedCards(first)
    jobs = _counted_jobs(data_dir, FakeLauncher(), cards)
    for _ in range(10):
        assert ("gpu_cards" in jobs.listing()) == (first == 2)
        gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters())
    assert cards.asked == 1
    cards.answer = 1 if first == 2 else 2
    monkeypatch.setattr(gradient_cards, "CARD_VIEW_S", 0.0, raising=False)  # 到期
    assert ("gpu_cards" in jobs.listing()) == (first is None)


def test_no_card_never_asks(tmp_path: Path) -> None:
    """控制組：沒指定卡時數不出來也照開；按開始只現數那一次（決定要不要拆兩份），接續一次都不問。"""
    data_dir, launcher, cards = _direct_data(tmp_path), FakeLauncher(), CountedCards(None)
    jobs = _counted_jobs(data_dir, launcher, cards)
    shown = gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters())
    asked = cards.asked
    job_id = gradient_direct.start(jobs, NAME, _direct_order(shown), str(shown["input_version"]))
    assert cards.asked == asked + 1
    _direct_stopped(jobs, launcher, job_id)
    jobs.resume(job_id)
    assert len(launcher.launched) == 2 and cards.asked == asked + 1
