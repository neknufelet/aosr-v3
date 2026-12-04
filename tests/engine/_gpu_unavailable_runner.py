"""網頁考卷用的計算入口：正式的 scheme_cli，只把顯卡分解器換成「這台沒有顯卡」（#1645 雲端 shard-d）。

雲端本來就沒有顯卡；本機有，所以換掉分解器才兩邊一樣。顯卡鎖檔改到資料夾裡，不碰這台機器真的那一把。
用法：python _gpu_unavailable_runner.py run <方案> --out … （其餘參數照 scheme_cli）。
"""
from __future__ import annotations

import sys
from pathlib import Path

from aosr.physics import fem_full_gpu
from aosr.reporting import fem_devices, scheme_cli


def _no_device(*_args: object) -> object:
    raise RuntimeError("CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected")


def main() -> int:
    setattr(fem_full_gpu, "nvmath_factor", _no_device)
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    setattr(fem_devices, "gpu_lock_path", lambda slots: out.parent / "gpu.lock")
    return scheme_cli.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
