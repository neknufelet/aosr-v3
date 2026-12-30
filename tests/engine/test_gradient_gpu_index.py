"""#2080 第三階段搜尋指定顯卡（命令列那一側）：``start``／``resume`` 的 ``--gpu-index N``。

指定了：先核那張卡在不在，再把起出去的計算行程遮成只看得見第 N 張卡（``CUDA_DEVICE_ORDER=PCI_BUS_ID``＋
``CUDA_VISIBLE_DEVICES=N``，編號跟 ``nvidia-smi -L`` 一樣）。這一支不碰真的顯卡，``nvidia-smi`` 的輸出由考卷給。
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

from aosr import runtime
from aosr.gradient import cli

VISIBLE, ORDER = "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"


def _start_argv(*extra: str) -> list[str]:
    return ["start", "--scheme", "s.json", "--input-version", "v", "--presets", "a,a,a,a,a,a", "--purpose", "p",
            "--root", "root", *extra]


@pytest.mark.parametrize("text", ["-1", "x", "1.0"])
def test_card_number_must_be_a_plain_number(text: str) -> None:
    with pytest.raises(SystemExit) as refused:
        cli._parser().parse_args(_start_argv("--device", "gpu", "--gpu-index", text))
    assert refused.value.code == 2


MIG_LINES = ("  MIG 1g.5gb     Device  0: (UUID: MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f)\n"
             "  MIG 1g.10gb+me Device  1: (UUID: MIG-GPU-5d5ba0d6-d33d-2b2c-524d-9e3d8d2b8a77/7/0)\n")


def _nvidia_smi(monkeypatch: pytest.MonkeyPatch, *answers: object) -> None:
    """``nvidia-smi -L`` 依序回這幾個答案（字串＝成功列出的內容；其餘是整份結果或要丟的例外）；只有一個就一直回它。"""
    left = list(answers)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command == ["/usr/bin/nvidia-smi", "-L"]
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, str):
            return subprocess.CompletedProcess([], 0, answer, "")
        return cast(subprocess.CompletedProcess[str], answer)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", run)


def _listed(*cards: int) -> str:
    return "".join(f"GPU {card}: NVIDIA GeForce RTX 3060 (UUID: GPU-{card}{place})\n" for place, card in enumerate(cards))


@pytest.mark.parametrize("printed", [_listed(0, 1).encode() + b"\xff\n", _listed(0).encode() + b"GPU " + b"1" * 4350 + b": NVIDIA (UUID: x)\n"],
                         ids=["解不開的位元組", "編號長到轉不了整數"])
def test_unreadable_output_is_unknown_not_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, printed: bytes) -> None:
    """抓 nvidia-smi 印了壞掉的東西時丟出 Python 自己的錯，搜尋清單跟著整張讀不到：一律當數不出來。"""
    from aosr.gradient import gpu_cards

    (tmp_path / "printed").write_bytes(printed)
    fake = tmp_path / "nvidia-smi"
    fake.write_text(f"#!/bin/sh\ncat '{tmp_path / 'printed'}'\n", encoding="utf-8")
    fake.chmod(0o700)
    monkeypatch.setattr(shutil, "which", lambda name: str(fake))
    assert gpu_cards.card_numbers() is None


def test_card_numbers_read_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    """讀 ``nvidia-smi -L`` 每一行寫的編號；查不到（沒裝、離開碼非零、逾時）回 None，不猜 1；每叫一次就問一次。"""
    from aosr.gradient import gpu_cards

    _nvidia_smi(monkeypatch, _listed(0, 1), subprocess.CompletedProcess([], 9, _listed(0), "x"),
                subprocess.TimeoutExpired("nvidia-smi", 1), _listed(0, 2), _listed(0) + "  MIG 1g.5gb     Device  0: (UUID: MIG-a)\n")
    assert [gpu_cards.card_numbers() for _ in range(5)] == [(0, 1), None, None, (0, 2), (0,)]
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert gpu_cards.card_numbers() is None


@pytest.mark.parametrize(("listed", "card", "message"), [
    (_listed(0, 2), 1, "沒有 1 號"),                       # 中間缺一張：1 號不在（以前照行數算成 0、1）
    (_listed(0, 2), 2, None),                              # 2 號真的在
    (_listed(1), 0, "沒有 0 號"),
    ("GPU ERROR\n", 0, "數不出這台有幾張顯卡"),
    (_listed(0) + "Unable to determine the device handle for GPU0000:02:00.0: Unknown Error\n", 0, "數不出這台有幾張顯卡"),
    (_listed(0, 0), 0, "數不出這台有幾張顯卡"),            # 編號重複
    ("", 0, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "  GPU ERROR\n", 1, "數不出這台有幾張顯卡"),               # 錯誤行縮排了也是認不得
    (_listed(0, 1) + "  GPU 1: duplicate\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "\tUnable to determine the device handle\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "  MIG ERROR\n", 1, "數不出這台有幾張顯卡"),               # MIG 開頭但不是細項
    (_listed(0) + "GPU 1: \n", 1, "數不出這台有幾張顯卡"),                      # 只有編號、沒有裝置描述
    (_listed(0) + "GPU 1: Unknown Error\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + MIG_LINES, 1, None),                                       # 對照：合法的 MIG 細項照收
])
def test_cards_go_by_the_numbers_nvidia_smi_prints(monkeypatch: pytest.MonkeyPatch, listed: str, card: int, message: str | None) -> None:
    """抓拿「GPU 開頭的有幾行」當編號：缺號時收了不在的卡、拒了真的在的卡，錯誤訊息也被數成一張卡。"""
    _nvidia_smi(monkeypatch, listed)
    if message is None:
        env: dict[str, str] = {}
        runtime.select_gpu(cli._checked_card("gpu", card).number, env=env)
        assert env == {VISIBLE: str(card), ORDER: "PCI_BUS_ID"}
    else:
        with pytest.raises(ValueError, match=message):
            cli._checked_card("gpu", card)
