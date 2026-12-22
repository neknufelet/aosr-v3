"""這台有幾張顯卡、指定的那一張用不用得了（#2080：兩張卡各跑一份第三階段搜尋）。

只叫 ``nvidia-smi -L``（一張一行，編號照插槽順序），不載入 JAX：網頁行程也用這一支，網頁不准載入 JAX。
指定卡時行程用 :func:`select_gpu` 遮成只看得見那一張，編號跟這裡數的一樣。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import MutableMapping
from typing import Final, TypedDict

from aosr import runtime

# 問 nvidia-smi 最多等幾秒；逾時當問不到（不猜有幾張）。
CARD_QUERY_TIMEOUT_S: Final = 10
INDEX_HELP: Final = ("只用第幾張顯卡（nvidia-smi -L 的編號，0 起算）；兩張卡可以各跑一份搜尋。卡號不進搜尋身分，"
                     "接續要再給一次；不給照舊看得見每一張卡")

# CUDA 預設把最快的卡排第一，跟 nvidia-smi 的編號（照插槽順序）不一定相同；指定第幾張卡時改成照插槽順序。
# 這兩格不放 runtime.py：那支在物理身分的程式範圍裡，動它會讓舊搜尋與快取的身分全變。
CUDA_ORDER_VAR: Final = "CUDA_DEVICE_ORDER"
CUDA_PCI_ORDER: Final = "PCI_BUS_ID"


def select_gpu(index: int | None, *, env: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """只讓行程看得見第 ``index`` 張顯卡（編號跟 ``nvidia-smi -L`` 一樣），回這一次寫了哪幾格。

    看得見的那一張在行程裡就是第一張，JAX、顯卡分解器與自動分批讀的都是它。``index`` 是 None 就一格都不寫、回空的：
    跟沒有這一支之前一樣（看得見每一張卡）。``env`` 不交就寫這個行程自己的環境，要在載入 CUDA 之前寫才算數。
    """
    if index is None:
        return {}
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"顯卡編號要是 0 以上的整數，收到 {index!r}")
    target = os.environ if env is None else env
    written = {CUDA_ORDER_VAR: CUDA_PCI_ORDER, runtime.CUDA_DEVICES_VAR: str(index)}
    target.update(written)
    return written


class CardArgument(TypedDict, total=False):
    gpu_index: int


def card_argument(index: int | None) -> CardArgument:
    """沒指定卡就一格都不多帶：呼叫形狀跟沒有 ``--gpu-index`` 時一模一樣（舊考卷換掉的假函式照樣收得下）。"""
    return {} if index is None else {"gpu_index": index}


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


def parse_index(text: str) -> int:
    """命令列 ``--gpu-index``：只收 0 以上的整數，跟 ``nvidia-smi -L`` 的編號一樣。"""
    if not text.isascii() or not text.isdecimal():
        raise argparse.ArgumentTypeError("--gpu-index 必須是 0 以上的整數（nvidia-smi -L 列的編號）")
    return int(text)


def select_for(args: argparse.Namespace) -> None:
    """搜尋命令列的 ``--gpu-index``：卡在不在先核，再把這個行程自己遮成只看得見那一張——開跑前的試解與固定材料核對在
    這個行程裡上顯卡，要在任何顯卡動作之前寫好。``start`` 限 ``--device gpu``（``resume`` 的裝置讀了資料夾才知道，
    在那裡核）。沒給（或那個子命令沒有這一格）就什麼都不做、也不數卡。"""
    index = getattr(args, "gpu_index", None)
    if index is None:
        return
    if args.command == "start" and args.device != "gpu":
        raise ValueError(f"--gpu-index 只有 --device gpu 能用，這一跑是 --device {args.device}")
    problem = card_problem(index, card_count())
    if problem is not None:
        raise ValueError(problem)
    select_gpu(index)
    sys.stderr.write(f"只用第 {index} 號顯卡（{runtime.CUDA_DEVICES_VAR}={index}，照插槽順序）\n")
