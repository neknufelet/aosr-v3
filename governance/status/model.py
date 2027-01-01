"""狀態頁上那幾格資料的形狀。

全部凍結（`frozen=True`）：這一頁是「某一跑算出來的一張快照」，算完就不准再被改。
每一格都是已經算好的值，不放待解析的原始字典——`render.py` 只准排版，不准在排版的時候
再去解讀資料，那是 v2「文件抄了現況、原始資料改了文件沒改」的同一條路。
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RuleCard:
    """一張已經立在主線上的規矩卡。"""

    card_id: str
    human: str
    blood_debt: tuple[str, ...]
    merged_day: str  # 這張卡合進主線那天（ISO 日期），算不出來就是空字串
    job: str = ""  # 判決所在的必要檢查工作；空字串表示舊資料沒有記錄


@dataclass(frozen=True)
class Blueprint:
    """藍圖 38 張卡的分組（`blueprint/cards-38.json`，只讀不寫）。"""

    total: int
    groups: tuple[tuple[str, int], ...]  # (feasibility_v2 的值, 幾張)
    waiting: tuple[tuple[str, tuple[str, ...]], ...]  # (在等什麼 blocked_on, 哪幾張卡)


@dataclass(frozen=True)
class Milestone:
    """GitHub 里程碑一條。"""

    title: str
    state: str
    open_issues: int
    closed_issues: int
    url: str


@dataclass(frozen=True)
class Ticket:
    """開著的一張票：issue（待辦票）或 PR（合併請求）。"""

    number: int
    title: str
    labels: tuple[str, ...]
    is_pr: bool
    updated: str
    url: str
    created: str = ""  # 開票時間（GitHub 給的 ISO 原樣，算天數用）；空字串表示沒讀到


@dataclass(frozen=True)
class ClosedTicket:
    """一張最近關掉的 issue（待辦票），以及它落地的證據對不對得起來。

    三樣東西要串得起來：一個把它關掉的 PR（合併請求，GitHub 自己記的關票來源）、那個 PR
    併出來的那一顆 commit、以及那一顆 commit 的 verify（雲端檢查）在 status 分支上留下的一份
    綠收據。串不起來的那一句寫在 `problem` 裡——上一代出過的事（票關了、東西沒真的落地）
    就是這一格要照出來的。
    """

    number: int
    title: str
    closed: str  # 關掉的時間（台北時間，人看的字串）
    url: str
    pr_number: int  # 把它關掉、而且合進主線的那個 PR；沒有就 0（人手關的票就是 0）
    pr_url: str
    merge_sha: str  # 那個 PR 併出來的那一顆 commit（短的）；找不到就空字串
    receipt_run_id: int  # 那一顆 commit 的收據是哪一跑寫的；沒有收據就 0
    receipt_url: str
    receipt_green: bool
    problem: str  # 空字串＝三樣都對得上；有字＝要用紅字寫出來的那一句


@dataclass(frozen=True)
class ClosedReview:
    """「關掉的票對不對得到綠收據」那一格。這一格只給人看，不擋合併。"""

    source: str  # 收據是從哪裡讀的（哪一個 ref、幾份），這一頁自己要說得出來
    tickets: tuple[ClosedTicket, ...]


@dataclass(frozen=True)
class StepResult:
    """雲端那一跑裡的一步（一步就是一支檢查）。"""

    name: str
    conclusion: str
    seconds: int
    job: str


@dataclass(frozen=True)
class CloudRun:
    """主線最近一次 verify（雲端檢查）那一跑。"""

    run_id: int
    conclusion: str
    status: str
    started: str
    finished: str
    head_sha: str
    url: str
    job_seconds: int
    steps: tuple[StepResult, ...]


@dataclass(frozen=True)
class MissingReceipt:
    """主線上一跑 verify（雲端檢查），而收據分支上找不到它的收據。"""

    run_id: int
    conclusion: str
    started: str
    head_sha: str
    url: str


@dataclass(frozen=True)
class ReceiptGaps:
    """「主線最近那幾跑裡，哪幾跑沒有收據」那一格。

    收據會無聲消失過一次（2026-09-10，主線 verify run 34452456923：兩個 job 共用同一個
    併發組，後排的那一輪被下一個進來的取消掉），而當時頁面上沒有任何一格看得見。
    這一格就是那件事的眼睛：`missing` 不是空的就用紅字列出來。
    """

    looked: int  # 這一頁看了主線最近幾跑（只算已經跑完的）
    source: str  # 收據是從哪裡讀的（哪一個 ref、幾份）
    missing: tuple[MissingReceipt, ...]


@dataclass(frozen=True)
class RepoState:
    """版控那一邊：主線最新一筆、以及本機跟遠端差多少。"""

    branch: str
    head_sha: str
    head_subject: str
    head_when: str
    ahead: int
    behind: int


@dataclass(frozen=True)
class MonitorLimits:
    """新規矩監控的幾條線（數字由入口的命令列參數給）。"""

    near_seconds: int  # 超過這個秒數：新題可以另開檔
    over_seconds: int  # 超過這個秒數：待減重
    window_days: int  # 「近幾天」看多遠
    reopen_limit: int  # 同一張票重開幾次算踩到上限


@dataclass(frozen=True)
class SlowFile:
    """一支考卷檔在雲端那一跑的逐題秒數加總（照收據上的十進位數字加，剛好在線上的不會跨線）。"""

    path: str
    seconds: Decimal


@dataclass(frozen=True)
class SlowFiles:
    """主線最近一次綠的 verify 裡超過兩條線的考卷檔。`missing` 有字就是讀不到，其他格不算數。"""

    missing: str = ""
    over: tuple[SlowFile, ...] = ()
    near: tuple[SlowFile, ...] = ()
    measured: int = 0
    unmeasured: tuple[str, ...] = ()  # 現在有、那一跑沒有秒數的檔
    run_id: str = ""
    run_url: str = ""
    sha: str = ""  # 秒數是哪一顆提交量的
    head: str = ""  # 主線現在最新那顆；跟 sha 不同就是數字比較舊


@dataclass(frozen=True)
class FollowUp:
    """一張開著的、標題看起來是審查後另開的追蹤票。"""

    number: int
    title: str
    url: str
    days: int


@dataclass(frozen=True)
class FollowUps:
    """追蹤票那一格，最舊的在前。"""

    looked: int  # 看了幾張開著的票
    recent: int  # 其中幾張是近幾天才開的
    rows: tuple[FollowUp, ...]


@dataclass(frozen=True)
class PullRef:
    """一支合併請求：號碼、網址、狀態（open／closed 關掉沒合／merged）。"""

    number: int
    url: str
    state: str


@dataclass(frozen=True)
class Reopened:
    """一張票關掉合併請求沒合、又另開的經過。"""

    ticket: int
    url: str
    reopened: int  # 先關掉沒合、之後才又開別支的有幾次
    pulls: tuple[PullRef, ...]  # 從第一支關掉沒合的開始，先開的在前


@dataclass(frozen=True)
class Reopens:
    """重開那一格，票號大的在前。"""

    looked: int  # 看了幾支合併請求
    rows: tuple[Reopened, ...]


@dataclass(frozen=True)
class RuleMonitors:
    """「新規矩監控」整塊（#2279）。"""

    limits: MonitorLimits
    slow: SlowFiles
    follow_ups: FollowUps
    reopens: Reopens


@dataclass(frozen=True)
class PageData:
    """整頁的資料。`render.render_page` 只吃這一個東西。"""

    computed_at: str  # 算出這一頁的時間（台北時間，人看的字串）
    computed_by: str  # 是哪一跑算的：雲端就寫 run id，本機就說是本機
    reflects: str  # 這一頁反映的是哪一跑／哪一顆 commit
    repo: str  # owner/repo
    page_url: str
    cards: tuple[RuleCard, ...]
    lessons_total: int
    blueprint: Blueprint
    milestones: tuple[Milestone, ...]
    tickets: tuple[Ticket, ...]
    closed_review: ClosedReview
    cloud: CloudRun | None
    receipt_gaps: ReceiptGaps
    repo_state: RepoState
    monitors: RuleMonitors
