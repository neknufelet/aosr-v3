"""留出驗證的分貝訊息：沿用結果檔既有的不可估白話。"""
from __future__ import annotations

import math
from collections.abc import Mapping


def holdout_db_text(by_seat: Mapping[str, float]) -> str:
    # 函式內才匯入：surrogate_build 頂層匯入這支，不准在量核對程式身分之前就載入 surrogate_files（#1146 r1-1）。
    from aosr.gradient.surrogate_files import _db

    maximum = max(by_seat.values())
    return _db(maximum if math.isfinite(maximum) else None)
