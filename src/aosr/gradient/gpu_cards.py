"""這台有幾張顯卡、指定的那一張用不用得了（#2080：兩張卡各跑一份第三階段搜尋）。

只叫 ``nvidia-smi -L``（一張一行，讀它寫的編號，照插槽順序），不載入 JAX：網頁行程也用這一支，網頁不准載入 JAX。
指定卡時行程用 :func:`aosr.runtime.select_gpu` 遮成只看得見那一張，編號跟這裡讀的一樣。
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from typing import Final, TypedDict

from aosr import runtime

# ``nvidia-smi -L`` 一張卡一行：``GPU 0: NVIDIA … (UUID: …)``；編號最多九位數，更長的不是卡號。
_CARD_LINE: Final = re.compile(r"GPU ([0-9]{1,9}): \S.*\(UUID: \S+\)\s*")
# 同一張卡切成幾份（MIG）時底下縮排的細項：``  MIG 1g.5gb     Device  0: (UUID: MIG-…)``。
_MIG_LINE: Final = re.compile(r"\s+MIG\s+\S+\s+Device\s+[0-9]+:\s+\(UUID: MIG-\S+\)\s*")
# 問 nvidia-smi 最多等幾秒；逾時當問不到（不猜有幾張）。
CARD_QUERY_TIMEOUT_S: Final = 10
INDEX_HELP: Final = ("只用第幾張顯卡（nvidia-smi -L 的編號，0 起算）；兩張卡可以各跑一份搜尋。卡號不進搜尋身分，"
                     "接續要再給一次；不給照舊看得見每一張卡")


class CardArgument(TypedDict, total=False):
    gpu_index: int


def card_argument(index: int | None) -> CardArgument:
    """沒指定卡就一格都不多帶：呼叫形狀跟沒有 ``--gpu-index`` 時一模一樣（舊考卷換掉的假函式照樣收得下）。"""
    return {} if index is None else {"gpu_index": index}


def card_numbers() -> tuple[int, ...] | None:
    """``nvidia-smi -L`` 現在列出哪幾號卡（中間可以缺號，不拿行數當編號）；沒裝、離開碼非零、逾時、輸出解不開、
    一張都沒列、有一行認不得或編號重複都回 None（數不出來，不猜）。每叫一次就問一次。縮排的行只認 MIG 細項。"""
    command = shutil.which("nvidia-smi")
    if command is None:
        return None
    try:
        done = subprocess.run([command, "-L"], capture_output=True, text=True, encoding="utf-8",
                              timeout=CARD_QUERY_TIMEOUT_S, check=False)
    except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    found = [_CARD_LINE.fullmatch(line) for line in done.stdout.splitlines()
             if line.strip() and _MIG_LINE.fullmatch(line) is None]
    numbers = tuple(sorted(int(card.group(1)) for card in found if card is not None))
    return numbers if numbers and len(set(numbers)) == len(found) else None


def card_problem(index: int, cards: tuple[int, ...] | None) -> str | None:
    """第 ``index`` 號卡用不用得了：用得了回 None，否則回白話原因（命令列與網頁共用同一句）。"""
    if cards is None:
        return "數不出這台有幾張顯卡（nvidia-smi 問不到或看不懂），不能指定用第幾張"
    if index not in cards:
        listed = f"0 到 {len(cards) - 1}" if cards == tuple(range(len(cards))) else "、".join(map(str, cards))
        return f"這台只有 {len(cards)} 張顯卡（{listed} 號），沒有 {index} 號"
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
    problem = card_problem(index, card_numbers())
    if problem is not None:
        raise ValueError(problem)
    runtime.select_gpu(index)
    sys.stderr.write(f"只用第 {index} 號顯卡（{runtime.CUDA_DEVICES_VAR}={index}，照插槽順序）\n")
