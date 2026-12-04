"""搜尋跑了多久、約剩多久（01 搜房型、02 搜擺位頁底那一條共用）。

約剩多久照這一場自己的速度估：搜尋到上次存狀態為止實際花的牆鐘秒數（狀態檔記的，接續也算進去）÷ 已經算完的題數，
乘上還沒算完的題數。算完的題＝有分數的、不合法的、超時跳過的（一批派出去還沒交回的不算）。還沒算完任何一題、
或狀態檔不是從開搜尋起就記秒數（加計時之前的舊資料夾）就不估，回 None，不拿固定的每題幾分鐘頂。提早收斂會比這個早停，
第一階段最後還要細算前幾間，這兩段都不在這個數字裡（頁面上的說明照講）。
"""
from __future__ import annotations

from aosr.search.run import SearchStatus


def finished_trials(status: SearchStatus) -> int:
    """已經算完交回的題數（一批派出去還在算的不算）。"""
    return status.computed + status.illegal + len(status.timed_out)


def remaining_seconds(status: SearchStatus, budget: int) -> int | None:
    """搜到題數上限約還要幾秒；估不出來回 None。"""
    done = finished_trials(status)
    spent = sum(status.search_seconds.values())
    # 不是從開搜尋起就有計時（加計時之前開的、後來才接續的）：秒數只記了接續之後那段，題數卻是全部，估出來會太短。
    if done <= 0 or spent <= 0 or not status.timed_from_start:
        return None
    return round(spent / done * max(0, budget - done))


def search_clock(status: SearchStatus, budget: int) -> dict[str, object]:
    """頁底那一條要的：算完幾題、約剩幾秒（估不出來是 null）。"""
    return {"finished": finished_trials(status), "remaining_s": remaining_seconds(status, budget)}
