"""開始最佳化材料之前「要不要重建計算資料」那一行與「看原因」那張卡（#2010，接 #1628 的重建原因）。

03 材料頁底與最佳化材料頁都在開始鍵左邊固定寫一行；點「看原因」展開一張卡，分開寫已知原因、還不確定的、開始後會做什麼。
原因句照 :mod:`aosr.gui.surrogate_slots` 與 :mod:`aosr.gradient.surrogate_scoring_change` 那幾句後端白話原樣交出去，不在網頁拆句子；
格子代號、檔名、資料夾一律不交（畫面不准露內部代號）。

只講「不必開跑就知道」的那一段（:func:`aosr.gui.surrogate_slots.rebuild_reason` 同一份判法）；網格、物理身分、座標這幾項
要等命令列的准用閘門核，卡上寫在「還不確定」那一格，不先替閘門下結論。
"""
from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, TypedDict

from aosr.gradient.surrogate_scoring_change import SETTINGS_CHANGED, receipt_scoring_problems
from aosr.gui.surrogate_slots import missing_parts, rebuild_reason, surrogate_path
from aosr.reporting.scheme import Scheme

State = Literal["reuse", "first", "rebuild"]
LINES: Final[dict[State, str]] = {
    "reuse": "計算資料可以沿用，開始後直接最佳化材料",
    "first": "這份切法第一次最佳化，開始前要先建計算資料",
    "rebuild": "開始前要重建計算資料",
}
NEXT: Final[dict[State, str]] = {
    "reuse": "直接開始最佳化材料；開始時程式還會再核一次，核不過才重建。",
    "first": "先建這份切法的計算資料（要多花一些時間），建好接著最佳化材料；之後同一份切法就不用再建。",
    "rebuild": "先重建這份切法的計算資料（要多花一些時間），建好接著最佳化材料；舊的那一份不拿來硬用。",
}
GATE_UNSURE: Final = "房間網格、物理計算版本、喇叭與座位座標這幾樣，要等開始時程式再核一次；核不過一樣會重建，不拿舊的硬用"
SETTINGS_UNSURE: Final = "分不出是評分設定真的改過，還是舊的計算資料用舊記法存的；兩種都要重建"
FIRST_KNOWN: Final = "這份切法（房間大小、分區、喇叭與座位）還沒有建過計算資料"


class ReasonCard(TypedDict):
    state: State
    line: str
    known: list[str]
    unsure: list[str]
    next: str


def reason_card(data_dir: Path, scheme: Scheme) -> ReasonCard:
    """這份方案（可以是還沒存的草稿）開始最佳化材料之前要怎樣：可以沿用、第一次要建、或要重建，加上卡上那三格。"""
    path = surrogate_path(data_dir, scheme)
    missing = bool(missing_parts(path))
    reason = rebuild_reason(data_dir, scheme)
    if reason is None:
        state: State = "first" if missing else "reuse"
        return {"state": state, "line": LINES[state], "known": [FIRST_KNOWN] if missing else [],
                "unsure": [GATE_UNSURE], "next": NEXT[state]}
    # 這一格缺件、別的用途那一格有：後端那一句整句就是原因。這一格三件都在：照收據比出的每一樣（同 rebuild_reason 那一段）。
    known = [reason] if missing else list(receipt_scoring_problems(path, scheme.purpose)) or [reason]
    unsure = [*([SETTINGS_UNSURE] if SETTINGS_CHANGED in known else []), GATE_UNSURE]
    return {"state": "rebuild", "line": LINES["rebuild"], "known": known, "unsure": unsure, "next": NEXT["rebuild"]}
