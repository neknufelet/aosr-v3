"""留出驗證的分貝訊息：沿用結果檔既有的不可估白話。"""
from __future__ import annotations

import math
from collections.abc import Mapping

from aosr.gradient.surrogate_files import _db


def holdout_db_text(by_seat: Mapping[str, float]) -> str:
    maximum = max(by_seat.values())
    return _db(maximum if math.isfinite(maximum) else None)
