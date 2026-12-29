"""計算裝置設定的考卷共用：單緒那幾格的名字、一張假設定表、反射核對沒過就不准開子行程（不碰舊替身）。

本體原樣來自 ``test_compute_devices.py``（#2216 B1）：那一支跑在考卷專用的舊程式樹、會跟舊替身一起退，
現行考卷改從這裡拿；它自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import pytest

from aosr.config import compute_devices

THREAD_SETTINGS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC")
TABLE = """
[machine]
max_cpu_cores = 8
default_cpu_cores = 6

[[stage]]
key = "card"
name = "顯卡段"
device = "gpu"
downgrade_cpu_cores = 6

[[stage]]
key = "card_only"
name = "只准顯卡"
device = "gpu"

[[stage]]
key = "cores"
name = "處理器段"
device = "cpu"
cpu_cores = 6

[[stage]]
key = "pair"
name = "兩支上卡"
device = "gpu"
gpu_processes = 2
"""


def change_reflection_table(path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    path.write_text(TABLE + f'\n[[stage]]\nkey = "{stage}"\nname = "{stage}"\ndevice = "cpu"\ncpu_cores = 2\n',
                    encoding="utf-8")
    monkeypatch.setattr(compute_devices, "config_path", lambda name: path)


def forbid_child_spawn(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail("反射核對未通過就不准開子行程")
