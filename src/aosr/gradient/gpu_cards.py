"""這台有幾張顯卡、指定的那一張用不用得了（#2080：兩張卡各跑一份第三階段搜尋）。

只叫 ``nvidia-smi -L``（一張一行，編號照插槽順序），不載入 JAX：網頁行程也用這一支，網頁不准載入 JAX。
指定卡時行程用 :func:`aosr.runtime.select_gpu` 遮成只看得見那一張，編號跟這裡數的一樣。
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Final

# 問 nvidia-smi 最多等幾秒；逾時當問不到（不猜有幾張）。
CARD_QUERY_TIMEOUT_S: Final = 10


def card_count() -> int | None:
    """``nvidia-smi -L`` 列出幾張卡；沒裝、離開碼非零、逾時或一張都沒列回 None（不猜 1）。"""
    command = shutil.which("nvidia-smi")
    if command is None:
        return None
    try:
        done = subprocess.run([command, "-L"], capture_output=True, text=True, timeout=CARD_QUERY_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    cards = sum(1 for line in done.stdout.splitlines() if line.startswith("GPU "))
    return cards if done.returncode == 0 and cards > 0 else None


def card_problem(index: int, count: int | None) -> str | None:
    """第 ``index`` 號卡用不用得了：用得了回 None，否則回白話原因（命令列與網頁共用同一句）。"""
    if count is None:
        return "數不出這台有幾張顯卡（nvidia-smi 問不到），不能指定用第幾張"
    if index >= count:
        return f"這台只有 {count} 張顯卡（0 到 {count - 1} 號），沒有 {index} 號"
    return None
