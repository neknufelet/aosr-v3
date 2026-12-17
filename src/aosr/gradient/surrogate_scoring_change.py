"""替身被准用閘門拒收，是不是因為評分依據換了（#1628）：方案的用途、六類權重、這個用途的評分設定、評分程式。

閘門（``load_validated_reduced``）照收據逐項核，碰到第一個不同就停，那一句是講給查帳的人聽的；網頁要一眼看得出
「是用途換了」還是「設定改過」。這裡拿收據記的評分依據跟這次的整份比一次，把換了哪幾樣用白話排在原句前面，
例外名也換成自己的一種，網頁照例外名認。只讀收據、不重判：准不准用仍只由閘門決定。

網頁預覽與按開始之前也先比同一份（``receipt_scoring_problems``，#1992 第 1 輪返工），不等搜尋開跑才撞閘門：收據的讀法與格式檢查
直接用閘門那兩支，這裡說可以的、閘門在評分依據這一段也會說可以。
"""
from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from aosr.physics.fem_reduced_receipt import (
    RECEIPT_FORMAT_VERSION, ReducedModelNotValidated, ScoreBasis, _check_basis, _read_receipt, _section,
)

PURPOSE_CHANGED: Final = "方案的用途換了"
WEIGHTS_CHANGED: Final = "六類權重改過"
SETTINGS_CHANGED: Final = "這個用途的評分設定改過，或收據是舊的記法"
PROGRAM_CHANGED: Final = "評分程式更新過"
RECEIPT_UNREADABLE: Final = "驗證收據讀不出來或格式不符"
_REASONS: Final = (PURPOSE_CHANGED, WEIGHTS_CHANGED, SETTINGS_CHANGED, PROGRAM_CHANGED)
_GATE_WORDS: Final = "閘門原句："


class SurrogateScoringChanged(ReducedModelNotValidated):
    """替身驗證時的用途或評分設定跟這次不同，當時量的準確度不能沿用：是替身核不過的一種，要重建替身。"""


def recorded_basis(npz_path: Path) -> dict[str, object] | None:
    """收據記的評分依據（用途、六類權重、設定與評分程式的摘要）；分數尺之前的第 1、2 版沒記，回 None。
    收據不在、讀不開、版本不認識或這一節格式不符丟 ``ReducedModelNotValidated``（另可能是 ``OSError``、``ValueError``）。"""
    document = _read_receipt(npz_path)
    if document["format_version"] in (1, RECEIPT_FORMAT_VERSION):
        return None
    _check_basis(document, None)
    return _section(_section(document, "score"), "basis")


def _sources() -> tuple[tuple[str, int, int, int], ...]:
    """評分依據吃的檔：整包程式與品質登記簿，每支記路徑、兩個時間戳、大小；任一支動過（含新增、刪除）這一串就不同。"""
    from aosr.config.paths import config_path

    files = [*sorted(Path(__file__).resolve().parents[1].rglob("*.py")), config_path("quality_targets.toml")]
    stats = [(path, path.stat()) for path in files]
    return tuple((str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size) for path, stat in stats)


@functools.lru_cache(maxsize=4)
def _basis_now(purpose: str, sources: tuple[tuple[str, int, int, int], ...]) -> ScoreBasis:
    """這個用途現在的評分依據；``sources`` 沒變才沿用上一次的（重算要重掃兩百多支程式，約半秒，預覽每改一格就問一次）。"""
    from aosr.gradient.holdout_score import score_basis  # 這支帶 JAX，網頁行程載入期不准有；要比才載。

    return score_basis(purpose)


def receipt_scoring_problems(npz_path: Path, purpose: str) -> tuple[str, ...]:
    """照 ``purpose`` 用這份替身，評分依據這一段會被閘門拒的原因；空的就是沒有。只讀收據，不讀模型、不算分數。

    第 1、2 版收據不看用途，照舊放行。登記簿沒有這個用途時沒有東西可比，只比名字，其餘留給閘門照實拒。"""
    try:
        basis = recorded_basis(npz_path)
    except (OSError, ValueError):
        return (RECEIPT_UNREADABLE,)
    if basis is None:
        return ()
    try:
        expected = _basis_now(purpose, _sources())
    except KeyError:
        return () if basis["purpose"] == purpose else (PURPOSE_CHANGED,)
    return _differences(basis, expected)


def scoring_changes(npz_path: Path, expected: ScoreBasis | None) -> tuple[str, ...]:
    """收據記的評分依據跟這次的差在哪幾樣；收據讀不開、沒記分數（分數尺之前的舊收據）或這次沒給依據就是空的。"""
    if expected is None:
        return ()
    try:
        basis = recorded_basis(npz_path)
    except (OSError, ValueError):
        return ()
    return () if basis is None else _differences(basis, expected)


def _differences(basis: Mapping[str, object], expected: ScoreBasis) -> tuple[str, ...]:
    """用途換了就不再列設定與權重：設定本來就跟著用途走，兩句一起講反而看不出主因。"""
    weights = basis["category_weights"]
    assert isinstance(weights, list)  # _check_basis 核過
    recorded = (basis["purpose"], [float.fromhex(item["hex"]).hex() for item in weights],
                basis.get("objective_fingerprint"), basis.get("formula_digest"))
    wanted = (expected.purpose, [value.hex() for value in expected.category_weights],
              expected.objective_fingerprint, expected.formula_digest)
    changed = tuple(reason for reason, old, new in zip(_REASONS, recorded, wanted, strict=True) if old != new)
    if PURPOSE_CHANGED in changed:
        return tuple(reason for reason in changed if reason in (PURPOSE_CHANGED, PROGRAM_CHANGED))
    return changed


def scoring_refusal(changes: tuple[str, ...], error: ReducedModelNotValidated) -> SurrogateScoringChanged:
    """把換了哪幾樣排在閘門原句前面；原句照抄不動。"""
    return SurrogateScoringChanged(f"替身驗證時的用途或評分設定跟這次不同（{'；'.join(changes)}），要重建替身。{_GATE_WORDS}{error}")


def before_gate_words(log: str) -> str:
    """命令列紀錄裡「閘門原句」之前的那一段：原句照抄收據寫的用途，裡面的字（連換行偽造的整行）不准拿來認原因。"""
    return log.partition(_GATE_WORDS)[0]


def scoring_state_text(log: str) -> str:
    """網頁狀態那一句：從命令列紀錄裡挑出換了哪幾樣，不把代號與摘要帶到畫面上；只認程式自己寫的那一段。"""
    rows = before_gate_words(log).splitlines()
    line = next((row for row in reversed(rows) if f"{SurrogateScoringChanged.__name__}：" in row), "")
    found = [reason for reason in _REASONS if reason in line]
    detail = f"：{'；'.join(found)}" if found else ""
    return f"替身核不過{detail}。替身的準確度是照當時的用途與評分設定驗的，現在不能沿用，要重建替身"
