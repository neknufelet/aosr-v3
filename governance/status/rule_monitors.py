"""新規矩監控（#2279）的三項數字：慢考卷檔、審查後另開的追蹤票、同一張票重開合併請求。

盯的是 `docs/decisions/five-seats.md` 的「新考卷防膨脹紀律」「停止條件」與「幾輪就停」。
門檻（幾秒、幾天、幾次）由 `build_status.py` 的命令列參數給，這裡不寫數字。

三項的口徑都是粗的，頁面上照實寫；讀不到就說讀不到：

1. 慢考卷檔：沿用分片排程那一套（:mod:`governance.status.shard_history`），讀主線最近一次綠的 verify
   各片收據，逐題秒數照檔加總。收據會過期、主線也可能一直紅，所以讀不到只讓這一格寫「缺資料」附原因，
   不拖垮整頁——主線紅的時候最需要這一頁。
2. 追蹤票：只看標題字樣，沒有專用標籤可認。
3. 重開：同一張票有合併請求關掉沒合、後面又開了別支。併進合批車而關掉的長得一模一樣，也會算進來。

後兩項的資料缺格或看不懂一律 ToolBroken（整頁回 2）：那是 GitHub 回話的形狀變了，不是「沒有」。
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from governance.cloud_receipts import is_int, table
from governance.exit_codes import ToolBroken
from governance.status.model import (
    FollowUp,
    FollowUps,
    MonitorLimits,
    PullRef,
    Reopened,
    Reopens,
    SlowFile,
    SlowFiles,
    Ticket,
)
from governance.status.shard_history import locate, read_cloud
from governance.verify_shards import exam_files

# 追蹤票的標題字樣。前一組太常見，要同時提到 #號碼或「審查」才算；後一組自己就說得清楚。
# 頁面上印的就是這兩組，口徑改了頁面跟著變。
WORDS_WITH_SOURCE = ("後續", "另票", "留尾", "留下", "剩下", "查出")
WORDS_ALONE = ("減重", "舊債", "不擋項", "不擋合併")
SOURCE = re.compile(r"#\d+|審查|複查|複審")

NUMBER = re.compile(r"#(\d+)")
# 標題裡「（#n）」「（#n 重排）」是這一支在做的票；「（#n 後續）」「（#n 另票）」說的是來源，不是同一張。
TITLE_TICKETS = re.compile(r"[（(]\s*(#\d+[^()（）]*)[)）]")
ABOUT_SOURCE = ("後續", "另票")
# GitHub 認得的關票字樣（只認每個字樣後面緊接的那一個號碼，跟 GitHub 一樣）。
CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+#(\d+)", re.IGNORECASE)

OPEN = "open"
CLOSED = "closed"
MERGED = "merged"


@dataclass(frozen=True)
class Pull:
    """一支合併請求跟票的關係：標題寫的票、內文會關的票。"""

    ref: PullRef
    titled: frozenset[int]
    closes: frozenset[int]


def when(text: object, what: str) -> datetime:
    """GitHub 的時間。缺席、看不懂或沒帶時區就 ToolBroken——算不出天數不准當成 0 天。"""
    try:
        stamp = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        stamp = None
    if stamp is None or stamp.tzinfo is None:
        raise ToolBroken(f"{what} 的時間看不懂：{text!r}")
    return stamp


def read_slow_files(root: Path, slug: str, branch: str, head: str, limits: MonitorLimits) -> SlowFiles:
    """主線最近一次綠的 verify 裡，哪些考卷檔超過那兩條線。讀不到就把原因放進 `missing`。"""
    try:
        files = exam_files(root)
        sha = locate(head, slug, branch)
        run_id, times = read_cloud(sha, slug, branch, files)
        if not times:
            raise ToolBroken("那一跑沒有一支對得上現在的考卷檔")
    except (ToolBroken, OSError, ValueError, LookupError, TypeError) as exc:
        return SlowFiles(missing=f"{type(exc).__name__}：{exc}", head=head)
    ranked = [SlowFile(path, seconds) for path, seconds in sorted(times.items(), key=lambda item: (-item[1], item[0]))]
    return SlowFiles(
        over=tuple(file for file in ranked if file.seconds > limits.over_seconds),
        near=tuple(file for file in ranked if limits.near_seconds < file.seconds <= limits.over_seconds),
        measured=len(ranked),
        unmeasured=tuple(file for file in files if file not in times),
        run_id=run_id,
        run_url=f"https://github.com/{slug}/actions/runs/{run_id}",
        sha=sha,
        head=head,
    )


def is_follow_up(title: str) -> bool:
    """標題看起來像不像審查後另開的追蹤票。"""
    if any(word in title for word in WORDS_ALONE):
        return True
    return any(word in title for word in WORDS_WITH_SOURCE) and SOURCE.search(title) is not None


def find_follow_ups(tickets: Iterable[Ticket], now: datetime, window_days: int) -> FollowUps:
    """開著的追蹤票，最舊的在前；天數從開票那一刻算。"""
    issues = [ticket for ticket in tickets if not ticket.is_pr]
    rows = [
        FollowUp(
            number=ticket.number,
            title=ticket.title,
            url=ticket.url,
            days=max((now - when(ticket.created, f"#{ticket.number} 開票")).days, 0),
        )
        for ticket in issues
        if is_follow_up(ticket.title)
    ]
    rows.sort(key=lambda row: (-row.days, row.number))
    return FollowUps(
        looked=len(issues), recent=sum(row.days < window_days for row in rows), rows=tuple(rows)
    )


def opened_at(raw: object) -> datetime:
    """一支合併請求是什麼時候開的。"""
    return when(table(raw, "一支合併請求").get("created_at"), "合併請求")


def read_pull(raw: object) -> Pull:
    """把 GitHub 的一列收窄。`merged_at` 整格不見跟它是 null 是兩回事，不見就 ToolBroken。"""
    row = table(raw, "一支合併請求")
    number, title, state, url = row.get("number"), row.get("title"), row.get("state"), row.get("html_url")
    if not is_int(number) or not isinstance(title, str) or not isinstance(url, str) or "merged_at" not in row:
        raise ToolBroken(f"合併請求這一列缺必要欄位：{sorted(row)}")
    if state not in (OPEN, CLOSED):
        raise ToolBroken(f"合併請求 #{number} 的狀態看不懂：{state!r}")
    body = row.get("body")
    titled = {
        int(found)
        for group in TITLE_TICKETS.findall(title)
        if not any(word in group for word in ABOUT_SOURCE)
        for found in NUMBER.findall(group)
    }
    closes = {int(found) for found in CLOSES.findall(body if isinstance(body, str) else "")}
    return Pull(
        ref=PullRef(number=number, url=url, state=MERGED if row["merged_at"] else str(state)),
        titled=frozenset(titled),
        closes=frozenset(closes),
    )


def find_reopens(raw_pulls: Sequence[object], slug: str, since: datetime) -> Reopens:
    """`since` 之後開的合併請求裡，哪些票關掉沒合又另開，新的票在前。

    關掉沒合的那一支只認它標題上的票（標題沒寫才看內文）：一支合批的內文會列十幾張，全算就是誤報。
    接手的那一支兩邊都認：它常常是合批，票只寫在內文。
    """
    # 照號碼收一份：翻頁途中有人開新的，同一支會在前後兩頁各出現一次，不收會多算一次重開。
    by_number = {pull.ref.number: pull for pull in (read_pull(raw) for raw in raw_pulls if opened_at(raw) >= since)}
    pulls = [by_number[number] for number in sorted(by_number)]
    dropped: dict[int, list[PullRef]] = {}
    for pull in pulls:
        if pull.ref.state == CLOSED:
            for ticket in pull.titled or pull.closes:
                dropped.setdefault(ticket, []).append(pull.ref)
    rows: list[Reopened] = []
    for ticket, refs in sorted(dropped.items(), reverse=True):
        others = [pull.ref for pull in pulls if pull.ref.state != CLOSED and ticket in pull.titled | pull.closes]
        chain = sorted([*refs, *others], key=lambda ref: ref.number)
        reopened = sum(ref.number < chain[-1].number for ref in refs)
        if reopened:
            rows.append(
                Reopened(
                    ticket=ticket,
                    url=f"https://github.com/{slug}/issues/{ticket}",
                    reopened=reopened,
                    pulls=tuple(ref for ref in chain if ref.number >= refs[0].number),
                )
            )
    return Reopens(looked=len(pulls), rows=tuple(rows))
