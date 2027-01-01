"""新規矩監控（#2279）的三項數字：慢考卷檔、審查後另開的追蹤票、同一張票重開合併請求。

盯的是 `docs/decisions/five-seats.md` 的「新考卷防膨脹紀律」「停止條件」與「幾輪就停」。
門檻（幾秒、幾天、幾次）由 `build_status.py` 的命令列參數給，這裡不寫數字。

三項的口徑都是粗的，頁面上照實寫；讀不到就說讀不到：

1. 慢考卷檔：沿用分片排程那一套（:mod:`governance.status.shard_history`），讀主線最近一次綠的 verify
   各片收據，逐題秒數照檔加總。收據會過期、主線也可能一直紅，所以讀不到只讓這一格寫「缺資料」附原因，
   不拖垮整頁——主線紅的時候最需要這一頁。
2. 追蹤票：只看標題字樣，沒有專用標籤可認。
3. 重開：同一張票有合併請求關掉沒合，**關掉之後**才又開了別支；一支新的只接一次關掉。
   關掉之後才併進合批的長得一模一樣，也會算進來；先開好新的才關舊的不算。

後兩項的資料缺格或看不懂一律 ToolBroken（整頁回 2）：那是 GitHub 回話的形狀變了，不是「沒有」。
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import TypeGuard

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
from governance.status.shard_balance import _class_file
from governance.status.shard_history import locate, read_cloud
from governance.verify_shards import exam_files

# 追蹤票的標題字樣。前一組太常見，要同時提到 #號碼或「審查」才算；後一組自己就說得清楚。
# 頁面上印的就是這兩組，口徑改了頁面跟著變。
WORDS_WITH_SOURCE = ("後續", "另票", "留尾", "留下", "剩下", "查出")
WORDS_ALONE = ("減重", "舊債", "不擋項", "不擋合併")
SOURCE = re.compile(r"#\d+|審查|複查|複審")

# 一個票號：最多九位、不從 0 開始、後面不黏英數字。長到不像票號的不算（Python 也不肯把四千多位的字串轉成整數）。
NUMBER = re.compile(r"#([1-9][0-9]{0,8})(?![0-9A-Za-z_])")
# 標題括號裡用標點隔開的各算各的，空格連寫的一起看。一段要以 #號碼 開頭、後面沒說它是來源，才是這一支在做的票：
# 「（#7，#8 後續）」是 #7，「（#8，來源 #7）」是 #8，「（#7 #8 後續）」「（PR #7 後續）」都不是。
TITLE_GROUP = re.compile(r"[（(]([^()（）]*)[)）]")
TITLE_BREAK = re.compile(r"[，,、；;。/／＋+]")
LEADING = re.compile(rf"\s*((?:{NUMBER.pattern}\s*)+)([^#]*)")
ABOUT_SOURCE = re.compile(r"後續|另票|留尾|留下|剩下|查出|follow[- ]?up", re.IGNORECASE)
POINTS_AWAY = re.compile(r"來源|參考|參照")
# GitHub 認得的關票字樣（只認每個字樣後面緊接的那一個號碼，跟 GitHub 一樣）。中間最多換一次行，不跨空行。
CLOSES = re.compile(
    rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?(?:[^\S\n]+(?:\n[^\S\n]*)?|\n[^\S\n]*){NUMBER.pattern}", re.IGNORECASE
)
FENCE_MARK = r"`{3,}(?=[^`\n]*$)|~{3,}"
LIST_MARK = r"(?:[-*+]|[0-9]{1,9}[.)])[ \t]"
# 內文裡不算數的東西，由前往後只掃一遍，誰先開誰算。分幾輪各換各的會出錯：前一輪留下的記號會被下一輪拿去配對。
NOT_TEXT = re.compile(
    rf"""
    # 圍欄程式碼：開在引言裡的到那段引言為止，開在清單裡的到那一項為止，都沒關就一路算到最後。
    ^(?:[ \t]|(?P<quote>>)|(?P<item>{LIST_MARK}))*(?P<fence>{FENCE_MARK})(?s:.*?)
    (?:(?(quote)^(?![ \t]*>)|(?(item)^(?![ \t]|$)|(?!)))|^(?(quote)[ \t>]*|[ \t]*)(?P=fence)[`~]*[ \t]*$|\Z)
    # 註解
    | <!--(?s:.*?)(?:-->|\Z)
    # 行內程式碼：可以換行，但不跨空行、標題、清單的下一項與圍欄。
    | (?P<ticks>`++)(?:[^\n]|\n(?![ \t>]*(?:$|\#{{1,6}}[ \t]|{LIST_MARK}|{FENCE_MARK})))+?(?<!`)(?P=ticks)(?!`)
    # 跳脫的記號、配不成對的反引號：只是普通文字，整串跳過才不會被拆開當成行內程式碼的開頭。
    | \\[\\`<]|`+
    """,
    re.MULTILINE | re.VERBOSE,
)

OPEN = "open"
CLOSED = "closed"
MERGED = "merged"


@dataclass(frozen=True)
class Pull:
    """一支合併請求跟票的關係：標題寫的票、內文會關的票，以及什麼時候開、什麼時候關。"""

    ref: PullRef
    opened: datetime
    closed: datetime | None  # 還開著就是 None
    titled: frozenset[int]
    closes: frozenset[int]


def is_filled(value: object) -> TypeGuard[str]:
    """有內容的字串；空字串與只有空白的都不算。票與合併請求的標題、網址都用這一條。"""
    return isinstance(value, str) and bool(value.strip())


def when(text: object, what: str) -> datetime:
    """GitHub 的時間。缺席、看不懂或沒帶時區就 ToolBroken——算不出天數不准當成 0 天。"""
    try:
        stamp = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        stamp = None
    if stamp is None or stamp.tzinfo is None:
        raise ToolBroken(f"{what} 的時間看不懂：{text!r}")
    return stamp


def add_seconds(junit: Path, modules: dict[str, str], times: dict[str, Decimal]) -> None:
    """把一片收據的逐題秒數照原文的十進位加進 `times`。"""
    for case in ET.parse(junit).iter("testcase"):
        file = _class_file(case.get("classname", ""), modules)
        if file is not None:
            times[file] = times.get(file, Decimal(0)) + Decimal(case.attrib["time"])


def read_slow_files(root: Path, slug: str, branch: str, head: str, limits: MonitorLimits) -> SlowFiles:
    """主線最近一次綠的 verify 裡，哪些考卷檔超過那兩條線。讀不到就把原因放進 `missing`。

    判線用的是這裡自己照十進位加的秒數：分片排程那一份是二進位小數相加，剛好 60.000 的會變成 60.00000000000001。
    """
    times: dict[str, Decimal] = {}
    try:
        files = exam_files(root)
        modules = {file.removesuffix(".py").replace("/", "."): file for file in files}
        sha = locate(head, slug, branch)
        run_id, rough = read_cloud(sha, slug, branch, files, on_junit=lambda path: add_seconds(path, modules, times))
        if not times or times.keys() != rough.keys():
            raise ToolBroken("那一跑沒有一支對得上現在的考卷檔，或兩種加法對到的檔不一樣")
    except (ToolBroken, OSError, ValueError, LookupError, TypeError, ArithmeticError) as exc:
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
    """開著的追蹤票，最舊的在前；天數從開票那一刻算。每一張的開票時間都先驗過才分類。"""
    issues = [ticket for ticket in tickets if not ticket.is_pr]
    opened = {ticket.number: when(ticket.created, f"#{ticket.number} 開票") for ticket in issues}
    rows = [
        FollowUp(
            number=ticket.number,
            title=ticket.title,
            url=ticket.url,
            days=max((now - opened[ticket.number]).days, 0),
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


def title_tickets(title: str) -> frozenset[int]:
    """標題括號裡，這一支自己在做的那幾張票。"""
    found: set[int] = set()
    for group in TITLE_GROUP.findall(title):
        for part in TITLE_BREAK.split(group):
            match = LEADING.match(part)
            if match is None:
                continue
            rest = match[match.re.groups]
            # 後面還有別的 #號碼 時，「來源」「參考」說的是後面那一個，不是開頭這幾個。
            last = match.end() == len(part)
            if not ABOUT_SOURCE.search(rest) and not (last and POINTS_AWAY.search(rest)):
                found.update(int(number) for number in NUMBER.findall(match[1]))
    return frozenset(found)


def body_closes(body: str) -> frozenset[int]:
    """內文會關的票。程式碼與註解裡的只是範例，換成空行：前後文不會接成一句，也不會多出能配對的記號。"""
    lines = re.sub(r"\r\n?", "\n", body)  # GitHub 存的內文兩種換行都可能
    return frozenset(int(number) for number in CLOSES.findall(NOT_TEXT.sub("\n\n", lines)))


def read_pull(raw: object) -> Pull:
    """把 GitHub 的一列收窄。每一格都要在、而且是 GitHub 會給的樣子；null 只有該是 null 的才收。"""
    row = table(raw, "一支合併請求")
    missing = {"number", "title", "html_url", "state", "created_at", "closed_at", "merged_at", "body"} - row.keys()
    if missing:
        raise ToolBroken(f"合併請求這一列缺必要欄位：{sorted(missing)}")
    number, title, url, state, body = row["number"], row["title"], row["html_url"], row["state"], row["body"]
    if not is_int(number) or number < 1 or not is_filled(title) or not is_filled(url):
        raise ToolBroken(f"合併請求的號碼、標題或網址看不懂：{number!r}、{title!r}、{url!r}")
    what = f"合併請求 #{number}"
    if body is not None and not isinstance(body, str):
        raise ToolBroken(f"{what} 的內文看不懂：{type(body).__name__}")
    opened = opened_at(row)
    closed = None if row["closed_at"] is None else when(row["closed_at"], f"{what} 關掉")
    merged = None if row["merged_at"] is None else when(row["merged_at"], f"{what} 合併")
    if state not in (OPEN, CLOSED) or (state == CLOSED) != (closed is not None) or (merged and closed is None):
        raise ToolBroken(f"{what} 的狀態跟時間對不起來：{state!r}、關 {row['closed_at']!r}、合 {row['merged_at']!r}")
    if any(moment is not None and moment < opened for moment in (closed, merged)):
        raise ToolBroken(f"{what} 關掉或合併的時間比開的還早")
    return Pull(
        ref=PullRef(number=number, url=url, state=MERGED if merged else str(state)),
        opened=opened,
        closed=closed,
        titled=title_tickets(title),
        closes=body_closes(body or ""),
    )


def count_reopens(dropped: Sequence[Pull], linked: Sequence[Pull]) -> int:
    """先關後開的有幾對。照開的先後走，每一支新的最多接走一次在它開之前就關掉的；接過的不再算。"""
    waiting = sorted(pull.closed for pull in dropped if pull.closed is not None)
    pairs = 0
    for pull in linked:
        if pairs < len(waiting) and waiting[pairs] < pull.opened:
            pairs += 1
    return pairs


def find_reopens(raw_pulls: Sequence[object], slug: str, since: datetime) -> Reopens:
    """`since` 之後開的合併請求裡，哪些票關掉沒合又另開，新的票在前。

    關掉沒合的那一支只認它標題上的票（標題沒寫才看內文）：一支合批的內文會列十幾張，全算就是誤報。
    接手的那一支兩邊都認：它常常是合批，票只寫在內文。
    """
    # 照號碼收一份：翻頁途中有人開新的，同一支會在前後兩頁各出現一次，不收會多算一次重開。
    by_number = {pull.ref.number: pull for pull in map(read_pull, raw_pulls) if pull.opened >= since}
    pulls = sorted(by_number.values(), key=lambda pull: (pull.opened, pull.ref.number))
    dropped: dict[int, list[Pull]] = {}
    for pull in pulls:
        if pull.ref.state == CLOSED:
            for ticket in pull.titled or pull.closes:
                dropped.setdefault(ticket, []).append(pull)
    rows: list[Reopened] = []
    for ticket, left in sorted(dropped.items(), reverse=True):
        linked = [pull for pull in pulls if ticket in pull.titled | pull.closes]
        reopened = count_reopens(left, linked)
        if reopened:
            rows.append(
                Reopened(
                    ticket=ticket,
                    url=f"https://github.com/{slug}/issues/{ticket}",
                    reopened=reopened,
                    pulls=tuple(pull.ref for pull in linked if pull.opened >= left[0].opened),
                )
            )
    return Reopens(looked=len(pulls), rows=tuple(rows))
