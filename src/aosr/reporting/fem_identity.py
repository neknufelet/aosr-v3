"""#1066 有限元素分片自己的身分 fem-v1；不放進分片模組，免得物理身分的閉包多收身分工具。"""
from __future__ import annotations

import hashlib
from pathlib import Path

from aosr.reporting.closure_code import closure_code_digest
from aosr.reporting.import_closure import environment_digest, feed_segment

# 從低頻核心算起（#2000）：公開入口 fem_slices 固定多跑一道家具擺放關，那一關要用家具幾何，不進這個身分。
FEM_ENTRY_MODULE = "aosr.reporting._fem_slices_core"


def fem_identity(*, package_root: Path | None = None) -> str:
    """fem-v1＝分片模組靜態閉包的程式、閉包經 ``config_path`` 讀的資料檔與執行環境；收法照物理身分。

    閉包含求解、網格、阻抗與鑰匙的程式，不含晚期一族；資料檔照收（物理常數兩族都讀，改它照樣要重解）。
    """
    root = package_root if package_root is not None else Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    # 同一支行程裡原文沒變的檔不重掃（#1672）；摘要逐位等於 import_code_digest、資料清單等於 scan_import_closure 那一份。
    closure, code = closure_code_digest(root, FEM_ENTRY_MODULE)
    feed_segment(digest, b"code", code.encode())
    for name in closure.data_files:
        feed_segment(digest, b"data:" + name.encode(), (root / "config" / "data" / name).read_bytes())
    feed_segment(digest, b"environment", environment_digest().encode())
    return "fem-v1:" + digest.hexdigest()
