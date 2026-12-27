"""#1751 G4 低（L1）：再核讀準備紀錄的重試——截斷 JSON 後恢復、持續空檔在上限後放棄、重試等待時不互卡。

只考「拿到工作鎖之後、真的開跑之前」那一次再核（``_read_for_recheck``）。
開服務那一層換成假的；方案與材料全是考卷自編，不讀真實房間資料。
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

import aosr.gui.gradient_prepare as prepare_module
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui.gradient_jobs import ActionRefused
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, RECHECK_READ_ATTEMPTS
from aosr.gui.gradient_start import SeenRun
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, Record, _place_surrogate
from tests.engine.test_gui_gradient_prepare import _finish_build, _prepare

RETRY_WINDOW_S: float = 2.0  # 第三題把兩次重試等待拉長到看得見，量另一緒有沒有被卡住
NO_BLOCK_S: float = 1.5  # 另一緒的呼叫要在這個時間內回來才算不互卡
GIVE_UP_S: float = 5.0  # 第二題：試到上限就放棄，不准無限重試


class _RetryWaitProbe:
    """換掉產品模組裡的 ``time``：每一次重試等待都記下來，並在等待開始時做指定的事。"""

    def __init__(self, on_wait: Callable[[int], None], *, really_sleep: bool = False) -> None:
        self._on_wait = on_wait
        self._really_sleep = really_sleep
        self.waits: list[float] = []

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self._on_wait(len(self.waits))
        if self._really_sleep:
            time.sleep(seconds)


def _hook_recheck(prep: GradientPrepare, monkeypatch: pytest.MonkeyPatch,
                  before_recheck: Callable[[], None]) -> None:
    """在真的開跑之前那一次再核動手前，先讓考卷把準備紀錄改成壞的。"""
    real_start = prep.jobs.start  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    def start_with_hook(
        scheme_id: str,
        request: GradientRequest,
        *,
        checked: str | None = None,
        before_launch: Callable[[], None] | None = None,
        after_job_lock: Callable[[], None] | None = None,
        auto: bool = False,
        seen: tuple[SeenRun, ...] | None = None,
    ) -> dict[str, object]:
        assert before_launch is not None and after_job_lock is not None

        def corrupt_then_recheck() -> None:
            before_recheck()
            after_job_lock()

        return real_start(scheme_id, request, checked=checked,  # type: ignore[no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                          before_launch=before_launch, after_job_lock=corrupt_then_recheck, auto=auto, seen=seen)

    monkeypatch.setattr(prep.jobs, "start", start_with_hook)


def _run_in_thread(call: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    box: list[object] = []

    def run() -> None:
        try:
            box.append(call())
        except BaseException as error:  # 考卷要的是「有沒有被卡住」，回什麼或丟什麼都算有回來
            box.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker, box


def _comes_back_within(call: Callable[[], object], timeout: float) -> tuple[bool, object]:
    worker, box = _run_in_thread(call)
    worker.join(timeout)
    return not worker.is_alive(), (box[0] if box else None)


def _build_installed(tmp_path: Path) -> tuple[GradientPrepare, FakeLauncher, str]:
    """起一個沒有替身的準備，建好並安裝完成，停在「可以接續開跑」的那一刻。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    started = prep.start(NAME, GradientRequest())
    build_id = str(cast(Record, started["build"])["build_id"])
    _place_surrogate(data_dir, _axis_scheme())
    _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
    return prep, launcher, build_id


def test_recheck_recovers_when_record_is_temporarily_truncated_json(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1751 G4-1：再核時準備紀錄暫時是截斷 JSON（ValueError），重試讀回正常內容就照常接續開跑。"""
    prep, launcher, _build_id = _build_installed(tmp_path)
    good: list[str] = []
    corrupted: list[bool] = []
    try:
        def before_recheck() -> None:
            text = prep.path.read_text(encoding="utf-8")
            good.append(text)
            prep.path.write_text(text[: len(text) // 2], encoding="utf-8")  # 截斷 JSON：讀起來是 ValueError
            corrupted.append(True)

        def on_wait(count: int) -> None:
            if count == 1:
                prep.path.write_text(good[0], encoding="utf-8")  # 暫時的壞檔在重試之間恢復

        probe = _RetryWaitProbe(on_wait)
        monkeypatch.setattr(prepare_module, "time", probe)
        _hook_recheck(prep, monkeypatch, before_recheck)

        prep.advance()

        assert corrupted == [True], "考卷沒把準備紀錄弄成截斷 JSON，這一題沒考到"
        assert len(probe.waits) >= 1, "截斷 JSON 沒有走重試等待"
        assert len(launcher.launched) == 2, "紀錄恢復後沒有接續開跑"
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "started"
    finally:
        prep.close()


def test_recheck_gives_up_after_retry_limit_when_record_stays_empty(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1751 G4-2：準備紀錄持續是 0 位元組空檔時，再核試到上限就放棄，不無限重試、也絕不接續開跑。"""
    prep, launcher, _build_id = _build_installed(tmp_path)
    try:
        def before_recheck() -> None:
            prep.path.write_text("", encoding="utf-8")  # 持續的 0 位元組空檔

        probe = _RetryWaitProbe(lambda _count: None)
        monkeypatch.setattr(prepare_module, "time", probe)
        _hook_recheck(prep, monkeypatch, before_recheck)

        worker, box = _run_in_thread(prep.advance)
        worker.join(GIVE_UP_S)
        assert not worker.is_alive(), f"空檔一直讀不到，再核超過 {GIVE_UP_S} 秒還沒放棄"
        assert len(probe.waits) == RECHECK_READ_ATTEMPTS - 1, f"重試次數 {len(probe.waits)} 不是上限"
        assert len(launcher.launched) == 1, "讀不到準備紀錄卻接續開跑了"
    finally:
        prep.close()


def test_retry_wait_does_not_block_status_stop_or_close(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1751 G4-3：再核在重試等待時，另一緒呼叫 status_view()／stop()／close() 都不互卡。"""
    prep, _launcher, build_id = _build_installed(tmp_path)
    first_wait = threading.Event()
    try:
        def before_recheck() -> None:
            prep.path.write_text("", encoding="utf-8")  # 讓再核停在重試等待裡

        probe = _RetryWaitProbe(lambda _count: first_wait.set(), really_sleep=True)
        monkeypatch.setattr(prepare_module, "RECHECK_READ_DELAY_S", RETRY_WINDOW_S)
        monkeypatch.setattr(prepare_module, "time", probe)
        _hook_recheck(prep, monkeypatch, before_recheck)

        worker, _box = _run_in_thread(prep.advance)
        assert first_wait.wait(timeout=GIVE_UP_S), "再核沒有進入重試等待，這一題沒考到"

        back, view = _comes_back_within(prep.status_view, NO_BLOCK_S)
        assert back, "重試等待時 status_view() 被卡住"
        assert view is None

        back, answer = _comes_back_within(lambda: prep.stop(build_id), NO_BLOCK_S)
        assert back, "重試等待時 stop() 被卡住"
        assert isinstance(answer, ActionRefused)

        back, _closed = _comes_back_within(prep.close, NO_BLOCK_S)
        assert back, "重試等待時 close() 被卡住"
        worker.join(RETRY_WINDOW_S * RECHECK_READ_ATTEMPTS)
    finally:
        prep.close()
