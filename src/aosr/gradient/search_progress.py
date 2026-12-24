"""搜尋每算完一次就更新 ``search-progress.json``（#2137）：帳本整段算完才寫一次，真房間最久兩個多小時沒有新的一列。

接在停止檢查上：每次求值之前一定會叫一次 ``should_stop``（:func:`~aosr.gradient.material_gradient.check_stop`），
所以下一次檢查到了就是上一次算完了。:class:`SearchReporter` 包住原本那一支，照樣每次只問它一次、照它的回答；
計算那一邊只在進新的一段時叫 :func:`enter` 講一聲，沒有包（考卷、別的呼叫端）就什麼都不做。

進度只給人看：寫不進去（磁碟滿、沒有權限）只在標準錯誤講一次，連那一句都寫不出去就不講，計算照常。不 fsync——每次都等磁碟會拖慢計算，斷電丟掉的
只是這幾行字。
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from io import UnsupportedOperation
from pathlib import Path
from statistics import median
from typing import Final

from aosr.gradient.folder_files import SEARCH_PROGRESS_FILE, SearchPhase, SearchProgress
from aosr.gradient.search_documents import now_text

_USUAL_COUNT: Final = 20


def _warn(text: str) -> None:
    """寫一句到標準錯誤，寫不出去就算了。直接寫描述子、不經 ``sys.stderr`` 的緩衝：寫不出去的字會留在緩衝裡，行程收尾時
    再寫一次又失敗，算完的搜尋離開碼就變成 120、被當成沒算成。"""
    with suppress(OSError, ValueError, AttributeError):  # 後兩種是標準錯誤已經關掉、或一開始就沒有
        try:
            number = sys.stderr.fileno()
        except UnsupportedOperation:  # 被換成記憶體裡的一份，沒有描述子
            sys.stderr.write(text)
        else:
            os.write(number, text.encode("utf-8"))


class SearchReporter:
    """可以直接當 ``should_stop`` 傳的進度記錄。"""

    def __init__(self, folder: Path, started_at: str, should_stop: Callable[[], bool]) -> None:
        self._path = folder / SEARCH_PROGRESS_FILE
        self._temporary = folder / f".{SEARCH_PROGRESS_FILE}.tmp"  # 名字固定：被強制結束留下的下一次會蓋掉
        self._should_stop = should_stop
        self._clock: float | None = None
        self._recent: deque[float] = deque(maxlen=_USUAL_COUNT)
        self._told = False
        self._now = SearchProgress(started_at=started_at, phase="prepare", phase_started_at=now_text(), evaluations=0)
        self._write()

    def __call__(self) -> bool:
        if self._settle():
            self._write()
        stopping = self._should_stop()
        if not stopping and self._now.phase != "prepare":  # 開算前的核對也會查停止，那不是搜尋的一次
            self._clock = time.perf_counter()
        return stopping

    def enter(self, phase: SearchPhase, round_number: int | None = None) -> None:
        """進新的一段：次數歸零。收尾重調跟前面的往下走是同一個單位，停了要一起重做，所以沿用它的起點。"""
        self._settle()
        now = now_text()
        redo_from = self._now.redo_from if phase == "retune" and self._now.redo_from is not None else now
        self._now = self._now.model_copy(update={"phase": phase, "round_number": round_number, "phase_started_at": now,
                                                 "redo_from": redo_from, "evaluations": 0})
        self._write()

    def close(self) -> None:
        """工作行程要結束了：拿掉進度檔，資料夾裡留下的跟以前一樣。"""
        for path in (self._temporary, self._path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def _settle(self) -> bool:
        """上一次求值算完了就記上；沒有在算的那一次回 False。"""
        if self._clock is None:
            return False
        seconds = time.perf_counter() - self._clock
        self._clock = None
        self._recent.append(seconds)
        self._now = self._now.model_copy(update={
            "evaluations": self._now.evaluations + 1, "last_finished_at": now_text(), "last_seconds": round(seconds, 3),
            "usual_seconds": round(median(self._recent), 3)})
        return True

    def _write(self) -> None:
        try:
            self._temporary.write_text(self._now.model_dump_json() + "\n", encoding="utf-8")
            self._temporary.replace(self._path)
        except OSError as error:
            self.close()  # 舊的那一份留著會被當成現在的進度
            if not self._told:
                self._told = True
                _warn(f"進度寫不進去（{type(error).__name__}：{error}），計算照常繼續\n")


def enter(should_stop: Callable[[], bool] | None, phase: SearchPhase, round_number: int | None = None) -> None:
    """計算那一邊進新的一段時叫；``should_stop`` 不是進度記錄就什麼都不做。"""
    if isinstance(should_stop, SearchReporter):
        should_stop.enter(phase, round_number)
