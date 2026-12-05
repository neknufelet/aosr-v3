"""網頁開機時查一次這台的顯卡接不接得上（#1591，老闆 12-03：沒用顯卡要提醒，不然一直用處理器算也沒人發現）。

開一個子行程，用顯卡搜尋工人那一組平台與精度載入 JAX，看它預設用的是不是顯卡，再看顯卡分解器的套件（nvmath）在不在；
任何一件不對，每一頁頂列都掛一句白話提醒。查是在背景做的：開機不等它，查完之前頂列不寫字。
網頁自己的行程固定用處理器（:func:`aosr.runtime.configure_calculation_jax`），所以一定要另開子行程查。
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

from aosr import runtime

# 子行程載入 JAX 加接上顯卡最多等幾秒（florian-coder 冷開約 3–6 秒，未驗，推測；逾時當接不上、照樣提醒）。
PROBE_TIMEOUT_S: Final = 120
# 子行程只印一行 JSON：JAX 預設用哪個平台、顯卡分解器套件在不在。
_PROBE: Final = ("import importlib.util, json, jax; print(json.dumps({'backend': jax.default_backend(), "
                 "'nvmath': importlib.util.find_spec('nvmath') is not None}))")


@dataclass(frozen=True)
class GpuStatus:
    """查完的結果：``ok`` 為假時 ``message`` 是給頂列的一句白話。"""

    ok: bool
    message: str


GpuCheck = Callable[[], GpuStatus]


def judged(backend: str, nvmath: bool) -> GpuStatus:
    """把子行程看到的兩件事變成一句話：JAX 要用顯卡（第三階段搜尋）、nvmath 要在（建替身與終點的完整解）。"""
    if backend != "gpu":
        return GpuStatus(False, f"顯卡沒接上：計算程式看不到顯卡（只看到 {backend}），用顯卡的計算會報錯停下；要用處理器請改設定（低頻在「所有參數」頁）")
    if not nvmath:
        return GpuStatus(False, "顯卡分解器套件沒裝（nvmath），用顯卡的計算會報錯停下；要用處理器請改設定（低頻在「所有參數」頁）")
    return GpuStatus(True, "顯卡接上了")


def probe_gpu() -> GpuStatus:
    """正式的查法：開子行程照顯卡搜尋工人的設定載入 JAX（不預先佔顯卡記憶體）。"""
    env = runtime.child_process_env()
    runtime.configure_gpu_probe(env)
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True,
                              timeout=PROBE_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return GpuStatus(False, f"查顯卡超過 {PROBE_TIMEOUT_S} 秒沒回，用顯卡的計算可能會報錯停下")
    except OSError as error:
        return GpuStatus(False, f"查顯卡的子行程開不起來（{error}）")
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    if done.returncode != 0 or not lines:
        last = next((line for line in reversed(done.stderr.splitlines()) if line.strip()), "沒有輸出")
        return GpuStatus(False, f"顯卡沒接上：計算程式載入顯卡失敗（{last[:200]}），用顯卡的計算會報錯停下；要用處理器請改設定（低頻在「所有參數」頁）")
    try:
        seen = json.loads(lines[-1])
        backend, nvmath = str(seen["backend"]), bool(seen["nvmath"])
    except (ValueError, KeyError, TypeError):
        return GpuStatus(False, f"查顯卡的回覆讀不懂（{lines[-1][:200]}）")
    return judged(backend, nvmath)


class GpuWatch:
    """開機在背景查一次；``view`` 給 ``/api/gpu-status``。沒交查法（考卷與只看畫面的用法）就不查、頂列不寫字。"""

    def __init__(self, check: GpuCheck | None) -> None:
        self._lock = threading.Lock()
        self._status: GpuStatus | None = None
        self._state: Literal["off", "checking", "done"] = "off" if check is None else "checking"
        if check is not None:
            threading.Thread(target=self._run, args=(check,), name="gpu-status", daemon=True).start()

    def _run(self, check: GpuCheck) -> None:
        try:
            status = check()
        except Exception as error:  # 查法本身壞了也要提醒，不能讓頂列一直空著像是沒事
            status = GpuStatus(False, f"查顯卡時出錯（{type(error).__name__}: {error}）")
        with self._lock:
            self._status, self._state = status, "done"

    def view(self) -> dict[str, object]:
        with self._lock:
            status, state = self._status, self._state
        if state != "done" or status is None:
            return {"state": state, "warning": None}
        return {"state": "ok" if status.ok else "warn", "warning": None if status.ok else status.message}
