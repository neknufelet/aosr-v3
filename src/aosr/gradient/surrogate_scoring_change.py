"""替身被准用閘門拒收，是不是因為評分依據換了（#1628）：方案的用途、六類權重、這個用途的評分設定、評分程式。

閘門（``load_validated_reduced``）照收據逐項核，碰到第一個不同就停，那一句是講給查帳的人聽的；網頁要一眼看得出
「是用途換了」還是「設定改過」。這裡拿收據記的評分依據跟這次的整份比一次，把換了哪幾樣用白話排在原句前面，
例外名也換成自己的一種，網頁照例外名認。只讀收據、不重判：准不准用仍只由閘門決定。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated, ScoreBasis, receipt_path

PURPOSE_CHANGED: Final = "方案的用途換了"
WEIGHTS_CHANGED: Final = "六類權重改過"
SETTINGS_CHANGED: Final = "這個用途的評分設定改過，或收據是舊的記法"
PROGRAM_CHANGED: Final = "評分程式更新過"
_REASONS: Final = (PURPOSE_CHANGED, WEIGHTS_CHANGED, SETTINGS_CHANGED, PROGRAM_CHANGED)


class SurrogateScoringChanged(ReducedModelNotValidated):
    """替身驗證時的用途或評分設定跟這次不同，當時量的準確度不能沿用：是替身核不過的一種，要重建替身。"""


def scoring_changes(npz_path: Path, expected: ScoreBasis | None) -> tuple[str, ...]:
    """收據記的評分依據跟這次的差在哪幾樣；收據讀不開、沒記分數（分數尺之前的舊收據）或這次沒給依據就是空的。

    用途換了就不再列設定與權重：設定本來就跟著用途走，兩句一起講反而看不出主因。"""
    if expected is None:
        return ()
    try:
        basis = json.loads(receipt_path(npz_path).read_text(encoding="utf-8"))["score"]["basis"]
        recorded = (basis["purpose"], [item["hex"] for item in basis["category_weights"]],
                    basis.get("objective_fingerprint"), basis.get("formula_digest"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ()
    wanted = (expected.purpose, [value.hex() for value in expected.category_weights],
              expected.objective_fingerprint, expected.formula_digest)
    changed = tuple(reason for reason, old, new in zip(_REASONS, recorded, wanted, strict=True) if old != new)
    if PURPOSE_CHANGED in changed:
        return tuple(reason for reason in changed if reason in (PURPOSE_CHANGED, PROGRAM_CHANGED))
    return changed


def scoring_refusal(changes: tuple[str, ...], error: ReducedModelNotValidated) -> SurrogateScoringChanged:
    """把換了哪幾樣排在閘門原句前面；原句照抄不動。"""
    return SurrogateScoringChanged(f"替身驗證時的用途或評分設定跟這次不同（{'；'.join(changes)}），要重建替身。閘門原句：{error}")


def scoring_state_text(log: str) -> str:
    """網頁狀態那一句：從命令列紀錄裡挑出換了哪幾樣，不把代號與摘要帶到畫面上。"""
    line = next((row for row in reversed(log.splitlines()) if f"{SurrogateScoringChanged.__name__}：" in row), "")
    found = [reason for reason in _REASONS if reason in line]
    detail = f"：{'；'.join(found)}" if found else ""
    return f"替身核不過{detail}。替身的準確度是照當時的用途與評分設定驗的，現在不能沿用，要重建替身"
