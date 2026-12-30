"""這台有幾張顯卡、指定的那一張用不用得了（#2080：兩張卡各跑一份第三階段搜尋）。

只叫 ``nvidia-smi -L``（一張一行，讀它寫的編號，照插槽順序），不載入 JAX：網頁行程也用這一支，網頁不准載入 JAX。
指定卡時行程用 :func:`aosr.runtime.select_gpu` 遮成只看得見那一張，編號跟這裡讀的一樣。
"""
from __future__ import annotations

import argparse
from typing import Final

from aosr.reporting.gpu_lease import listed_cards

INDEX_HELP: Final = ("只用第幾張顯卡（nvidia-smi -L 的編號，0 起算）；兩張卡可以各跑一份搜尋。卡號不進搜尋身分，"
                     "接續要再給一次；不給照舊看得見每一張卡")


def card_numbers() -> tuple[int, ...] | None:
    """``nvidia-smi -L`` 現在列出哪幾號卡（中間可以缺號，不拿行數當編號）；數不出來回 None，不猜。
    怎麼問、怎麼認在 :func:`aosr.reporting.gpu_lease.listed_cards`（鎖顯卡也用同一份）。"""
    cards = listed_cards()
    return None if cards is None else tuple(cards)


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
