"""選用的 pytest 外掛：整批考卷改用真顯卡解低頻有限元素（#1645 老闆要的物理核對）。

只有明講才載入：``AOSR_FEM_DEVICE=gpu AOSR_FEM_CPU_CORES=6 uv run --extra gpu pytest -p tests.engine._fem_gpu_plugin …``。
雲端與平常的考卷不載入它（雲端沒有顯卡），所以它不是考卷、不會讓任何一題被跳過；
它只做計算入口做的那一件事：照環境把真的顯卡分解器登記給 ``aosr.physics.fem_sweep``，並確認裝置真的是顯卡。
容差、尺、答案一格都不動；逐位比對處理器答案的考卷在顯卡上會紅，那是預期，照實回報最大差。
"""
from __future__ import annotations

import pytest

from aosr import runtime


def pytest_configure(config: pytest.Config) -> None:
    from aosr.reporting.fem_devices import prepare_fem_device

    compute = prepare_fem_device()
    if compute.device != "gpu":
        raise pytest.UsageError("載入了顯卡外掛，但環境沒寫 AOSR_FEM_DEVICE=gpu（兩格要一起給）")
    assert runtime.fem_compute().device == "gpu"
