"""真瀏覽器考卷共用：開一台接假服務的本機網頁、轉假時鐘、截圖、收尾時核頁面乾淨（不載入 JAX、不碰舊替身）。

本體原樣來自 ``test_gui_gradient_browser.py``（#2216 B1）：那一支跑在考卷專用的舊程式樹、會跟舊替身一起退，
現行瀏覽器考卷改從這裡拿；它自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from playwright.sync_api import Page

from aosr.gui.app import GuiSettings, create_app
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_browser import RAW_VALUES

POLL_MS = 5000


@contextmanager
def _serve(data_dir: Path, launcher: FakeLauncher, *, settings: Path | None = None, cards: int | None = None) -> Iterator[str]:
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher,
                                 runner=(sys.executable, "-c", "pass"), gradient_settings=settings,
                                 gpu_cards=None if cards is None else lambda: cards))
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


def _shot(page: Page, name: str) -> None:
    folder = os.environ.get("AOSR_SHOTS")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


def _tick(page: Page) -> None:
    page.clock.run_for(POLL_MS)


def _clean(page: Page, errors: list[str]) -> None:
    assert errors == []
    # 換新外框（#1287）後頁面分左欄（設定）與中間（main）兩塊、連線狀態在頂列：整份 body 都要乾淨，不只 main。
    text = page.locator("body").inner_text()
    assert not RAW_VALUES.search(text), RAW_VALUES.search(text)
