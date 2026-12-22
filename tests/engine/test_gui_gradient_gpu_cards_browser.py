"""#2080 真瀏覽器考第三階段搜尋頁的「用哪張卡」：兩張卡、0 號卡上已有一跑時，選卡 2（或按忙碌那一行的「改用卡 2」）
就能開，開出去的命令列帶 ``--gpu-index 1``；選卡 1 照舊被擋。畫面從 1 數、命令列從 0 數（#2081）。
一張卡時那一格不出現、請求不多一格。預設的「自動」在 ``test_gui_gradient_two_starts_browser``。

開服務那一層與卡數都是假的（``FakeLauncher``、``gpu_cards``），不碰顯卡。截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from playwright.sync_api import Browser, Request, expect

from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _data, _shot
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher


@contextmanager
def _serve(data_dir: Path, launcher: FakeLauncher, cards: int | Callable[[], int | None]) -> Iterator[str]:
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher,
                                 runner=(sys.executable, "-c", "pass"), gpu_cards=cards if callable(cards) else lambda: cards))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("本機網頁沒有起來")
        time.sleep(0.05)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def _busy_on_card_zero(data_dir: Path, launcher: FakeLauncher) -> str:
    jobs = GradientJobs(data_dir, launcher=launcher, engine_commit="a" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=lambda: 2)
    return str(jobs.start(NAME, GradientRequest(gpu_index=0))["job_id"])


def test_second_card_starts_while_the_first_is_busy(browser: Browser, tmp_path: Path) -> None:
    """抓兩張卡時畫面照舊整台一次一跑（1 號卡空著也不能開）、選了 0 號卡（在用）還能按、或開出去沒帶卡號。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    holder = _busy_on_card_zero(data_dir, launcher)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator("#form-block")).to_be_visible()
        page.locator("#run-options summary").click()
        expect(page.locator("#gpu-index-field")).to_be_visible()
        expect(page.locator("#gpu-index option")).to_have_text(["自動", "卡 1（在用）", "卡 2"])
        page.select_option("#gpu-index", "0")
        expect(page.locator("#start")).to_be_hidden()
        expect(page.locator("#busy-line")).to_be_visible()
        expect(page.locator("#busy-free-card")).to_have_text("改用卡 2")
        _shot(page, "gpu-card-zero-busy")
        page.locator("#run-options summary").click()
        page.locator("#busy-free-card").click()
        expect(page.locator("#gpu-index")).to_have_value("1")
        expect(page.locator("#busy-line")).to_be_hidden()
        expect(page.locator("#start")).to_be_enabled()
        _shot(page, "gpu-card-one-free")
        page.locator("#start").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)  # 0 號卡那一跑本來就在清單上
        unit, argv, _, _ = launcher.launched[-1]
        assert unit.endswith("-0-gpu1") and argv[argv.index("--gpu-index") + 1] == "1"
        assert len(launcher.launched) == 2 and holder in launcher.launched[0][0]
        _clean(page, watched.console_errors + watched.page_errors)


def test_one_card_page_is_unchanged(browser: Browser, tmp_path: Path) -> None:
    """控制組：一張卡時沒有選卡那一格、預覽與開跑的請求不多 gpu_index、命令列不帶卡號。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    sent: list[dict[str, object]] = []

    def record(request: Request) -> None:
        if request.method == "POST" and "/api/gradient/" in request.url and request.post_data:
            sent.append(json.loads(request.post_data))
    with _serve(data_dir, launcher, 1) as url, _open(browser, f"{url}/gradient?scheme={NAME}") as watched:
        page = watched.page
        page.on("request", record)
        expect(page.locator("#form-block")).to_be_visible()
        page.locator("#run-options summary").click()
        expect(page.locator("#gpu-index-field")).to_be_hidden()
        page.locator("#start").click()
        expect(page.locator("#job-list")).to_contain_text("開跑前核對中")
        (unit, argv, _, _), = launcher.launched
        assert not unit.endswith(("gpu0", "gpu1")) and "--gpu-index" not in argv
        assert sent and not any("gpu_index" in json.dumps(body) for body in sent)
        _clean(page, watched.console_errors + watched.page_errors)
