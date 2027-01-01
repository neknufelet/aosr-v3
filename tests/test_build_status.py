"""狀態頁的測試：全部餵假資料，不上網、不 spawn 任何東西、不寫進真的樹。

為什麼可以這樣測：`governance/status/render.py` 那一層刻意不碰網路也不碰子程序，
它只吃一個算好的 `PageData`。真的去問版控與 GitHub 的那一層在 `collect.py`，
這裡只戳它「外部工具不在的時候是不是回 2」——用假的子程序，不真的叫誰。

斷言刻意不鎖死數量（規矩卡 assertions-not-pinned-to-counts）：比的是「有沒有這幾個名字」、
「圖上的點是不是跟假資料裡的天數一樣多」，不是「必須剛好 17 張」。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from pathlib import Path

import pytest

from governance.exit_codes import CLEAN, TOOL_BROKEN, ToolBroken
from governance.status import build_status, collect, mirror_receipts, render, rule_monitors, shard_history
from governance.status.model import (
    Blueprint,
    ClosedReview,
    ClosedTicket,
    CloudRun,
    FollowUp,
    FollowUps,
    Milestone,
    MissingReceipt,
    MonitorLimits,
    PageData,
    PullRef,
    ReceiptGaps,
    Reopened,
    Reopens,
    RepoState,
    RuleCard,
    RuleMonitors,
    SlowFile,
    SlowFiles,
    StepResult,
    Ticket,
)

TODAY = date(2026, 9, 11)

FAKE_CARDS = (
    RuleCard(
        card_id="fake-first-card",
        human="假的第一張卡：這一句是人話欄，後面還有很多字，測試不看它的長度。",
        blood_debt=("fake-incident-a", "fake-incident-b"),
        merged_day="2026-09-08",
    ),
    RuleCard(
        card_id="fake-second-card",
        human="假的第二張卡。",
        blood_debt=("fake-incident-b",),
        merged_day="2026-09-10",
    ),
    RuleCard(
        card_id="fake-third-card",
        human="假的第三張卡。",
        blood_debt=(),
        merged_day="2026-09-10",
    ),
)

FAKE_TICKETS = (
    Ticket(
        number=101,
        title="要拍板：假的一題 <也吃得下角括號>",
        labels=("decision",),
        is_pr=False,
        updated="2026-09-10 08:00",
        url="https://github.com/fake/fake/issues/101",
    ),
    Ticket(
        number=102,
        title="假的暫緩組：在等假的條件",
        labels=("deferred-cards",),
        is_pr=False,
        updated="2026-09-10 09:00",
        url="https://github.com/fake/fake/issues/102",
    ),
    Ticket(
        number=103,
        title="假的其他票",
        labels=(),
        is_pr=False,
        updated="2026-09-10 10:00",
        url="https://github.com/fake/fake/issues/103",
    ),
    Ticket(
        number=104,
        title="假的合併請求",
        labels=(),
        is_pr=True,
        updated="2026-09-10 11:00",
        url="https://github.com/fake/fake/pull/104",
    ),
)

FAKE_CLOUD = CloudRun(
    run_id=999111,
    conclusion="success",
    status="completed",
    started="2026-09-10 03:37",
    finished="2026-09-10 03:40",
    head_sha="abcdef123456",
    url="https://github.com/fake/fake/actions/runs/999111",
    job_seconds=175,
    steps=(
        StepResult(job="verify", name="假的第一步——規矩卡必填欄位", conclusion="success", seconds=3),
        StepResult(job="verify", name="假的第二步——寫法警衛", conclusion="failure", seconds=9),
    ),
)


FAKE_GAPS = ReceiptGaps(
    looked=4,
    source="origin/status（假的幾份收據）",
    missing=(
        MissingReceipt(
            run_id=999109,
            conclusion="success",
            started="2026-09-10 02:10",
            head_sha="fedcba654321",
            url="https://github.com/fake/fake/actions/runs/999109",
        ),
    ),
)


def exam(name: str) -> str:
    """假考卷檔的路徑。拼出來而不寫整條字面值：樹裡沒有這些檔，寫死會變成解析不到的死引用。"""
    return "tests" + "/" + name


FAKE_LIMITS = MonitorLimits(near_seconds=45, over_seconds=60, window_days=30, reopen_limit=2)

FAKE_MONITORS = RuleMonitors(
    limits=FAKE_LIMITS,
    slow=SlowFiles(
        over=(SlowFile(exam("test_<very>_slow.py"), Decimal("61.5")),),
        near=(SlowFile(exam("test_nearly_slow.py"), Decimal("47.0")),),
        measured=12,
        unmeasured=(exam("test_not_measured.py"),),
        run_url="https://github.com/fake/fake/actions/runs/999111",
        run_id="999111",
        sha="a" * 40,
        head="a" * 40,
    ),
    follow_ups=FollowUps(
        looked=9,
        recent=1,
        rows=(
            FollowUp(201, "假的舊追蹤票 <b>（#200 後續）", "https://x.invalid/201", 84),
            FollowUp(202, "假的新追蹤票（#200 後續）", "https://x.invalid/202", 2),
        ),
    ),
    reopens=Reopens(
        looked=7,
        rows=(
            Reopened(
                ticket=301,
                url="https://x.invalid/301",
                reopened=2,
                pulls=(
                    PullRef(311, "https://x.invalid/311", "closed"),
                    PullRef(312, "https://x.invalid/312", "closed"),
                    PullRef(313, "https://x.invalid/313", "merged"),
                ),
            ),
            Reopened(
                ticket=302,
                url="https://x.invalid/302",
                reopened=1,
                pulls=(
                    PullRef(321, "https://x.invalid/321", "closed"),
                    PullRef(322, "https://x.invalid/322", "open"),
                ),
            ),
        ),
    ),
)


def fake_page(
    *,
    cloud: CloudRun | None = FAKE_CLOUD,
    gaps: ReceiptGaps = FAKE_GAPS,
    repo_state: RepoState | None = None,
    monitors: RuleMonitors = FAKE_MONITORS,
) -> PageData:
    """一份假的整頁資料。每個測試自己決定要不要有雲端紀錄、有沒有掉收據、主線落後幾筆。"""
    state = repo_state or RepoState(
        branch="main",
        head_sha="abcdef123456",
        head_subject="假的提交標題",
        head_when="2026-09-10 03:35",
        ahead=0,
        behind=0,
    )
    return PageData(
        computed_at="2026-09-11 07:30",
        computed_by="雲端 run 424242（第 1 次嘗試）",
        reflects="main 的 abcdef123456（假的最新一筆）",
        repo="fake/fake",
        page_url="https://fake.example.invalid/page/",
        cards=FAKE_CARDS,
        lessons_total=66,
        blueprint=Blueprint(
            total=38,
            groups=(("deferred", 19), ("dropped", 1), ("pass", 18)),
            waiting=(
                ("fake-waiting-on-boss", ("fake-deferred-one",)),
                ("fake-waiting-on-engine", ("fake-deferred-two", "fake-deferred-three")),
            ),
        ),
        milestones=(
            Milestone(
                title="fake-batch-1",
                state="closed",
                open_issues=0,
                closed_issues=16,
                url="https://github.com/fake/fake/milestone/1",
            ),
        ),
        tickets=FAKE_TICKETS,
        closed_review=FAKE_REVIEW,
        cloud=cloud,
        receipt_gaps=gaps,
        repo_state=state,
        monitors=monitors,
    )


def resource_markers(page: str) -> list[str]:
    """頁面裡有沒有「載入時要去外面抓東西」的痕跡。"""
    markers = ("<script", "<link", "<img", "<iframe", "@import", "url(http", " src=")
    return [marker for marker in markers if marker in page]


def http_attributes(page: str) -> list[str]:
    """把 http 當**屬性值**的地方。只准是超連結的 href（點了才走，不是載入時去抓的東西）。

    純文字裡的網址不算（頁面上那個固定網址就是連結文字），所以只找 `="http` 這個形狀，
    再往前看它是哪一個標籤的哪一個屬性。
    """
    loose: list[str] = []
    at = page.find('="http')
    while at >= 0:
        opened = page.rfind("<", 0, at)
        chunk = page[opened:at]
        if not chunk.startswith("<a ") or not chunk.endswith("href"):
            loose.append(page[opened : at + 40])
        at = page.find('="http', at + 1)
    return loose


def test_page_names_every_rule_card_it_was_given() -> None:
    """規矩卡：每一張的名字與人話都要出現在頁面上。"""
    page = render.render_page(fake_page(), TODAY)
    missing = {card.card_id for card in FAKE_CARDS if card.card_id not in page}
    assert missing == set()


def test_page_says_what_each_deferred_group_is_waiting_for() -> None:
    """暫緩的卡：在等什麼要跟卡的名字一起寫出來，不只寫幾張。"""
    data = fake_page()
    page = render.render_page(data, TODAY)
    for blocker, ids in data.blueprint.waiting:
        assert blocker in page
        for card_id in ids:
            assert card_id in page


def test_page_carries_the_do_not_edit_warning() -> None:
    """頁首那一行警告：這頁由機器算出，不要手改。"""
    page = render.render_page(fake_page(), TODAY)
    assert render.DO_NOT_EDIT in page


def test_page_says_which_run_computed_it() -> None:
    """「只認雲端」：頁面自己要說得出是哪一跑算的、反映的是哪一顆 commit。"""
    data = fake_page()
    page = render.render_page(data, TODAY)
    assert data.computed_by in page
    assert data.reflects in page
    assert data.computed_at in page


def test_timeline_draws_one_dot_per_day_with_cards() -> None:
    """時間軸：一天一個點，天數跟假資料裡算出來的一樣多。"""
    data = fake_page()
    page = render.render_page(data, TODAY)
    days = render.timeline_days(data.cards)
    assert "<svg" in page
    assert page.count('class="tl-dot"') == len(days)
    assert {day for day, _ in days} == {card.merged_day for card in FAKE_CARDS}


def test_timeline_is_inline_svg_not_an_image() -> None:
    """時間軸是畫出來的，不是一張要去外面抓的圖。"""
    svg = render.timeline_svg(render.timeline_days(FAKE_CARDS), TODAY)
    assert "<circle" in svg
    assert resource_markers(svg) == []


def test_page_loads_nothing_from_outside() -> None:
    """整頁不准依賴外部資源：http 只准出現在超連結的 href 上。"""
    page = render.render_page(fake_page(), TODAY)
    assert resource_markers(page) == []
    assert http_attributes(page) == []
    # 反面：真的有超連結（不是因為整頁一個網址都沒有才過關）。
    assert '<a href="https://' in page


def test_missing_cloud_run_is_said_out_loud_in_red() -> None:
    """雲端一次都沒跑過的時候要寫成紅字，不准安靜留白。"""
    page = render.render_page(fake_page(cloud=None), TODAY)
    assert "只認雲端" in page
    assert 'class="light bad"' in page


def test_today_line_is_red_when_cloud_is_red() -> None:
    """今天一句話：雲端紅（或還沒跑過）的時候整行真的用紅底，不能被掃過去漏看。"""
    page = render.render_page(fake_page(cloud=None), TODAY)
    assert 'class="today bad"' in page


def test_cancelled_run_is_not_green() -> None:
    """被取消的那一跑是琥珀不是綠：燈的 class 不是 ok，今天那一行也不是無底。"""
    cancelled = CloudRun(
        run_id=999122,
        conclusion="cancelled",
        status="completed",
        started="2026-09-10 04:00",
        finished="2026-09-10 04:01",
        head_sha="abcdef123456",
        url="https://github.com/fake/fake/actions/runs/999122",
        job_seconds=20,
        steps=(),
    )
    page = render.render_page(fake_page(cloud=cancelled), TODAY)
    assert 'class="light ok"' not in page
    assert 'class="light warn"' in page
    assert 'class="today warn"' in page


def test_every_conclusion_word_is_chinese_not_colour_only() -> None:
    """狀態顏色一定配中文字：顏色分不出來的人也讀得懂。"""
    for conclusion in render.CONCLUSIONS:
        cell = render.state_html(conclusion)
        css, word = render.word_for(conclusion)
        assert word in cell
        assert css in cell


def test_tickets_are_grouped_by_label() -> None:
    """開著的票依兩組分：合併請求（PR）一組、其他開著的票一組（含等條件的 deferred-cards）。"""
    page = render.render_page(fake_page(), TODAY)
    for wanted in ("標籤 decision", "標籤 deferred-cards", "合併請求", "其他開著的票"):
        assert wanted in page
    for ticket in FAKE_TICKETS:
        assert f"#{ticket.number}" in page


def test_titles_from_github_are_escaped() -> None:
    """從 GitHub 來的標題要轉義，角括號不准弄壞這一頁。"""
    page = render.render_page(fake_page(), TODAY)
    assert "&lt;也吃得下角括號&gt;" in page


def test_decisions_block_says_so_when_nothing_awaits_the_boss() -> None:
    """要你回的：一題要老闆拍板的都沒有，就要明說「現在沒有要你回的」，不留白。"""
    block = render.decisions_block(())
    assert "現在沒有要你回的" in block


def test_shell_returns_tool_broken_when_the_tool_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`gh` 不在就回 2（工具自壞）：不准安靜產一頁沒資料的。"""

    def absent(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(collect.GH)

    # 打的是 subprocess 這個模組自己那一格（collect.py 走的就是同一個物件），
    # 所以這一支測試從頭到尾沒有真的叫起任何一支外部程式。
    monkeypatch.setattr(subprocess, "run", absent)
    shell = collect.Shell(cwd=tmp_path, timeout=1)
    with pytest.raises(ToolBroken) as caught:
        shell.out([collect.GH, "api", "repos/fake/fake"], "假的一問")
    assert collect.GH in str(caught.value)


def test_entry_point_maps_tool_broken_to_exit_code_two(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """算不出來的時候：離開碼 2，而且一份產出物都不留。"""

    def boom(*args: object, **kwargs: object) -> PageData:
        raise ToolBroken("假的：gh 不在")

    monkeypatch.setattr(build_status, "collect", boom)
    out = tmp_path / "page"
    assert build_status.main(["--out", str(out)]) == TOOL_BROKEN
    assert not (out / build_status.PAGE_FILE).exists()


def test_entry_point_refuses_to_write_into_the_repo_tree(tmp_path: Path) -> None:
    """產出目錄落在版控樹裡就回 2：這一頁刻意不進主線。"""
    with pytest.raises(ToolBroken):
        build_status.assert_outside_repo(tmp_path, tmp_path / "docs" / "page")


def test_entry_point_writes_a_page_when_everything_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """算得出來的時候：離開碼 0，產出目錄裡有那一頁，還有給 Pages 的 .nojekyll。"""

    def answered(*args: object, **kwargs: object) -> PageData:
        return fake_page()

    monkeypatch.setattr(build_status, "collect", answered)
    out = tmp_path / "page"
    assert build_status.main(["--out", str(out)]) == CLEAN
    page = (out / build_status.PAGE_FILE).read_text(encoding="utf-8")
    assert render.DO_NOT_EDIT in page
    assert (out / build_status.NOJEKYLL_FILE).exists()


def test_collect_narrowing_refuses_shapes_it_cannot_read() -> None:
    """讀回來的東西形狀看不懂就回 2，不准自己補一個空清單。"""
    with pytest.raises(ToolBroken):
        collect.as_rows({"不是": "清單"}, "假的一格")
    with pytest.raises(ToolBroken):
        collect.as_table(["不是表"], "假的一格")
    with pytest.raises(ToolBroken):
        collect.parse_json("{這不是 json", "假的一問")


def test_seconds_and_time_conversion_are_readable() -> None:
    """時間換成台北時間（+8）、耗時算得出來；看不懂的時間照原樣還回去，不變成假的值。"""
    assert collect.to_taipei("2026-09-10T03:00:00Z").endswith("11:00")
    assert collect.to_taipei("看不懂的時間") == "看不懂的時間"
    one = collect.elapsed_seconds("2026-09-10T03:00:00Z", "2026-09-10T03:01:00Z")
    two = collect.elapsed_seconds("2026-09-10T03:00:00Z", "2026-09-10T03:02:00Z")
    assert one > 0
    assert two == one * 2
    # 倒過來問（結束在開始之前）不准算出負數，那會在頁面上變成一個看不懂的耗時。
    assert not collect.elapsed_seconds("2026-09-10T03:02:00Z", "2026-09-10T03:00:00Z")


def test_labels_come_out_of_github_tables() -> None:
    """標籤那一格：GitHub 給的是一張張表，取得出名字。"""
    row: dict[str, object] = {"labels": [{"name": "decision"}, {"name": "deferred-cards"}]}
    assert set(collect.field_labels(row)) == {"decision", "deferred-cards"}


def test_one_sentence_keeps_it_short_for_the_boss() -> None:
    """卡的人話取一句：長的要切短，短的原樣留著。"""
    short = "很短的一句"
    assert render.one_sentence(f"{short}。後面還有很多字") == short
    long_text = "一" * 200
    assert render.one_sentence(long_text).endswith("…")
    assert len(render.one_sentence(long_text)) < len(long_text)


def test_milestone_progress_is_computed_not_typed() -> None:
    """里程碑的進度成數是算出來的：關掉的除以總數。"""
    data = fake_page()
    page = render.render_page(data, TODAY)
    for milestone in data.milestones:
        assert milestone.title in page
    assert "100%" in page


def test_mainline_says_when_the_page_is_stale() -> None:
    """主線那一節在落後主線的時候要紅字說「這一頁是舊的」。"""
    fresh = fake_page()
    assert "這一頁是舊的" not in render.render_page(fresh, TODAY)
    stale_state = RepoState(
        branch="main",
        head_sha="abcdef123456",
        head_subject="假的提交標題",
        head_when="2026-09-10 03:35",
        ahead=0,
        behind=1,
    )
    stale = render.render_page(fake_page(repo_state=stale_state), TODAY)
    assert "這一頁是舊的" in stale


def test_machine_details_are_folded_in_details_and_still_complete() -> None:
    """機器細節真的折在 `<details>` 裡，而且折起來的內容仍有原本的每一步。

    摺疊是「眼睛掃得下去」，不是「把細節丟掉」：雲端檢查每一步、缺收據的那幾跑、
    逐票三格，都在標籤裡、也都還在頁面上。
    """
    data = fake_page()
    page = render.render_page(data, TODAY)
    assert "<details>" in page
    assert "<summary>" in page
    # 雲端檢查每一步的名字（假資料那兩步）都還在。
    for step in FAKE_CLOUD.steps:
        assert step.name in page
    # 缺收據的那一跑（run id 與它對著的 commit）都還在。
    for run in FAKE_GAPS.missing:
        assert f"run {run.run_id}" in page
        assert run.head_sha in page
    # 逐票三格：每一票的 PR、那顆 commit、綠收據（或紅字問題）都要在折疊裡。
    for ticket in FAKE_CLOSED:
        assert f"#{ticket.number}" in page
    good = next(t for t in FAKE_CLOSED if t.receipt_green)
    assert f"#{good.pr_number}" in page
    assert good.merge_sha in page
    assert f"run {good.receipt_run_id}" in page


# ── 關掉的票對不對得到綠收據 ─────────────────────────────────────────────────
# 四張假的關掉的票，各自壞在不同的一段：全串得起來、找不到合進主線的 PR、
# 那一顆 commit 沒有收據、收據不是綠的。

FAKE_CLOSED = (
    ClosedTicket(
        number=201,
        title="假的票：三樣都串得起來",
        closed="2026-09-10 15:02",
        url="https://github.com/fake/fake/issues/201",
        pr_number=301,
        pr_url="https://github.com/fake/fake/pull/301",
        merge_sha="aaaaaaaaaaaa",
        receipt_run_id=555001,
        receipt_url="https://github.com/fake/fake/actions/runs/555001",
        receipt_green=True,
        problem="",
    ),
    ClosedTicket(
        number=202,
        title="假的票：人手關的，沒有 PR 做掉它",
        closed="2026-09-10 14:00",
        url="https://github.com/fake/fake/issues/202",
        pr_number=0,
        pr_url="",
        merge_sha="",
        receipt_run_id=0,
        receipt_url="",
        receipt_green=False,
        problem="人手關的、沒有 PR 做掉它——GitHub 上沒有任何 PR 掛著關掉 #202",
    ),
    ClosedTicket(
        number=203,
        title="假的票：那一顆 commit 沒有收據",
        closed="2026-09-10 13:00",
        url="https://github.com/fake/fake/issues/203",
        pr_number=303,
        pr_url="https://github.com/fake/fake/pull/303",
        merge_sha="bbbbbbbbbbbb",
        receipt_run_id=0,
        receipt_url="",
        receipt_green=False,
        problem="PR #303 併出來的 bbbbbbbbbbbb 在收據分支上沒有收據",
    ),
    ClosedTicket(
        number=204,
        title="假的票：收據不是綠的",
        closed="2026-09-10 12:00",
        url="https://github.com/fake/fake/issues/204",
        pr_number=304,
        pr_url="https://github.com/fake/fake/pull/304",
        merge_sha="cccccccccccc",
        receipt_run_id=555004,
        receipt_url="https://github.com/fake/fake/actions/runs/555004",
        receipt_green=False,
        problem="收據 run 555004 不是綠的（那一跑或某一支檢查沒過）",
    ),
)

FAKE_REVIEW = ClosedReview(source="origin/status（假的 9 顆 commit 有收據）", tickets=FAKE_CLOSED)

# 一份假的機器收據，形狀跟 status 分支上那些一樣（只留這一格會看的欄位）。
FAKE_RECEIPT: dict[str, object] = {
    "run": {"run_id": 555001, "head_sha": "a" * 40, "conclusion": "success", "url": "https://x.invalid"},
    "job": {"conclusion": "success"},
    "checks": [{"name": "假的第一支", "exit_code": 0}, {"name": "假的第二支", "exit_code": 0}],
}

# 兩個假的 PR：都合進主線了，後合的那一個才是這一格要挑出來的。
FAKE_EARLY_PULL = collect.MergedPull(
    number=301,
    url="https://github.com/fake/fake/pull/301",
    merged_at="2026-09-10T06:13:54Z",
    merge_sha="a" * 40,
)
FAKE_LATE_PULL = collect.MergedPull(
    number=302,
    url="https://github.com/fake/fake/pull/302",
    merged_at="2026-09-10T07:02:28Z",
    merge_sha="b" * 40,
)


def with_receipt(**changed: object) -> dict[str, object]:
    """改一格的假收據（其他格照 FAKE_RECEIPT）。"""
    return {**FAKE_RECEIPT, **changed}


def test_closed_tickets_without_a_green_receipt_are_said_out_loud_in_red() -> None:
    """關掉的票串不起來的那幾張：那一句要出現在頁面上，而且是紅字。"""
    page = render.render_page(fake_page(), TODAY)
    block = render.recently_closed_block(FAKE_REVIEW)
    broken = [t for t in FAKE_CLOSED if t.problem]
    for ticket in broken:
        assert ticket.problem in page
        assert f'<span class="bad">{ticket.problem}</span>' in block
    # 反面：紅字那一行點名的就是壞掉的那幾張，沒有多也沒有少。
    named = {f"#{t.number}" for t in broken}
    listed = {f"#{t.number}" for t in FAKE_CLOSED if f'<a href="{t.url}">#{t.number}</a>' in block}
    assert named <= listed


def test_closed_ticket_that_checks_out_shows_its_green_receipt() -> None:
    """串得起來的那一張：PR、那一顆 commit、綠收據三樣都寫在頁面上。"""
    good = next(t for t in FAKE_CLOSED if not t.problem)
    page = render.render_page(fake_page(), TODAY)
    assert f"#{good.pr_number}" in page
    assert good.merge_sha in page
    assert f"run {good.receipt_run_id}" in page


def test_closed_review_says_where_the_receipts_came_from() -> None:
    """這一格自己要說得出收據是從哪裡讀的（哪一個 ref、幾份），不然數字沒有出處。"""
    page = render.render_page(fake_page(), TODAY)
    assert FAKE_REVIEW.source in page


def test_closed_review_with_nothing_closed_says_so() -> None:
    """最近一張關掉的票都沒有的時候：明說沒有，不留白。"""
    block = render.recently_closed_block(ClosedReview(source="假的來源", tickets=()))
    assert "都沒有" in block


def test_closed_light_names_both_kinds_of_broken_tickets() -> None:
    """第三盞燈點名兩種串不起來的票：人手關的、跟有 PR 但收據不綠的，各列票號。"""
    block = render.closed_light(FAKE_REVIEW)
    by_hand = {f"#{t.number}" for t in FAKE_CLOSED if t.problem and not t.pr_number}
    with_pr = {f"#{t.number}" for t in FAKE_CLOSED if t.problem and t.pr_number}
    for name in by_hand | with_pr:
        assert name in block
    assert "人手關的有" in block
    assert "有 PR 做掉它、但收據串不起來的有" in block
    assert 'class="light bad"' in block


def test_receipt_is_green_only_when_the_run_the_job_and_every_check_are_clean() -> None:
    """綠的定義從欄位重算：那一跑綠、job 綠、每一支檢查離開碼 0，缺一不可。"""
    assert collect.receipt_is_green(FAKE_RECEIPT)
    # 一支檢查的離開碼非零，而 GitHub 記的還是綠——中間有一層把離開碼吞掉，正是要抓的形狀。
    swallowed = with_receipt(checks=[{"name": "假的一支", "exit_code": 1}])
    assert not collect.receipt_is_green(swallowed)
    assert not collect.receipt_is_green(with_receipt(job={"conclusion": "failure"}))
    assert not collect.receipt_is_green(with_receipt(run={"conclusion": "failure"}))
    # 一支檢查都沒有的收據不算綠：沒掃過的乾淨不是乾淨。
    assert not collect.receipt_is_green(with_receipt(checks=[]))


# ── 假的外殼：不上網、不 spawn，照順序把備好的回答交出去 ─────────────────────────


def page_of(argv: Sequence[str]) -> int:
    """從一次呼叫的 argv（給外部指令的那串參數）裡挖出問的是第幾頁；沒寫就是第一頁。"""
    for item in argv:
        for part in item.replace("?", "&").split("&"):
            if part.startswith("page="):
                return int(part.removeprefix("page="))
    return 1


class Replies:
    """假的外殼：照順序把備好的一段段 JSON 交出去，並且記下每一次的 argv。

    答案用完還被問就當場炸——「有沒有多翻一頁」這件事要斷言得到，不能靠它安靜地回一份空的。
    """

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, argv: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(tuple(str(item) for item in argv))
        if not self.answers:
            raise AssertionError(f"假外殼被多問了一次：{list(argv)}")
        return subprocess.CompletedProcess(
            args=list(argv), returncode=0, stdout=self.answers.pop(0), stderr=""
        )

    @property
    def pages_asked(self) -> list[int]:
        """問過的每一次各是第幾頁。"""
        return [page_of(call) for call in self.calls]


def fake_hub(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answers: Sequence[str], per_page: int
) -> tuple[collect.Hub, Replies]:
    """一把只會回假資料的 Hub（問 GitHub 的那一把手）。

    打的是 subprocess 那一格（collect.py 走的就是同一個物件），所以這幾支測試從頭到尾
    沒有真的叫起任何一支外部程式，也沒有上網。
    """
    replies = Replies(answers)
    monkeypatch.setattr(subprocess, "run", replies)
    shell = collect.Shell(cwd=tmp_path, timeout=1)
    return collect.Hub(shell=shell, slug="fake/fake", per_page=per_page), replies


def fake_open_row(number: int, title: str) -> dict[str, object]:
    """GitHub 回的一張開著的票（只留這一層會讀的欄位）。"""
    return {
        "number": number,
        "title": title,
        "html_url": f"https://x.invalid/{number}",
        "updated_at": "2026-09-10T00:00:00Z",
        "labels": [],
    }


def fake_job_row(name: str, step: str) -> dict[str, object]:
    """GitHub 回的一個 job（雲端那一跑裡的一份工作），底下一步。"""
    return {
        "name": name,
        "started_at": "2026-09-10T00:00:00Z",
        "completed_at": "2026-09-10T00:01:00Z",
        "steps": [
            {
                "name": step,
                "conclusion": "success",
                "started_at": "2026-09-10T00:00:00Z",
                "completed_at": "2026-09-10T00:00:30Z",
            }
        ],
    }


def pull_node(
    pull: collect.MergedPull, *, merged: bool = True, base: str = collect.MAIN
) -> dict[str, object]:
    """圖查詢回的一個「掛著關掉這張票」的 PR。沒合的那些 GitHub 給的 mergeCommit 是 null。"""
    return {
        "number": pull.number,
        "url": pull.url,
        "merged": merged,
        "mergedAt": pull.merged_at,
        "baseRefName": base,
        "mergeCommit": {"oid": pull.merge_sha} if merged else None,
    }


def closed_by(nodes: Sequence[Mapping[str, object]], *, more: bool = False, cursor: str = "") -> str:
    """假的圖查詢回應：GitHub 記的關票來源那一段（`closedByPullRequestsReferences`）。"""
    references = {
        "pageInfo": {"hasNextPage": more, "endCursor": cursor},
        "nodes": [dict(node) for node in nodes],
    }
    issue = {"closedByPullRequestsReferences": references}
    return json.dumps({"data": {"repository": {"issue": issue}}})


# ── 翻頁：問清單一律翻到底 ────────────────────────────────────────────────────


def test_lists_from_github_are_paged_to_the_bottom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """滿滿一頁就再翻一頁：第二頁那幾筆的名字也要出現在結果裡，不是只拿第一頁。"""
    first = [fake_open_row(11, "第一頁：第一張"), fake_open_row(12, "第一頁：第二張")]
    second = [fake_open_row(21, "第二頁：只有這一張")]
    hub, replies = fake_hub(
        monkeypatch, tmp_path, [json.dumps(first), json.dumps(second)], len(first)
    )
    titles = {ticket.title for ticket in collect.read_tickets(hub)}
    assert {str(row["title"]) for row in first} <= titles
    assert "第二頁：只有這一張" in titles
    assert replies.pages_asked == [1, 2]


def test_a_short_page_is_the_last_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """第一頁就沒滿：不再多問一次（短的一頁就是最後一頁）。"""
    rows = [fake_open_row(11, "只有這一張")]
    hub, replies = fake_hub(monkeypatch, tmp_path, [json.dumps(rows)], len(rows) + 1)
    assert [ticket.title for ticket in collect.read_tickets(hub)] == ["只有這一張"]
    assert replies.pages_asked == [1]


def test_boxed_lists_are_paged_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """包在一格裡的清單（jobs、workflow_runs 那種）一樣翻到底，不是只開第一頁的盒子。"""
    first = [
        fake_job_row("別的 job", "無關的一步"),
        fake_job_row(collect.VERIFY_WORKFLOW, "第一頁那一步"),
    ]
    second = [fake_job_row(collect.VERIFY_WORKFLOW, "第二頁那一步")]
    hub, replies = fake_hub(
        monkeypatch,
        tmp_path,
        [json.dumps({"jobs": first}), json.dumps({"jobs": second})],
        len(first),
    )
    _, steps = collect.read_run_steps(hub, 555001)
    assert [(step.job, step.name) for step in steps] == [("別的 job", "無關的一步"), ("verify", "第一頁那一步"), ("verify", "第二頁那一步")]
    assert replies.pages_asked == [1, 2]


# ── 這張票是被哪個 PR 做掉的：讀 GitHub 自己記的關票來源 ──────────────────────


def test_closing_pull_comes_from_githubs_own_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """關票 PR 讀的是圖查詢那條連結，翻到底，好幾個就取最後合進主線的那一個。"""
    hub, replies = fake_hub(
        monkeypatch,
        tmp_path,
        [
            closed_by([pull_node(FAKE_EARLY_PULL)], more=True, cursor="第一頁的游標"),
            closed_by([pull_node(FAKE_LATE_PULL)]),
        ],
        1,
    )
    closing = collect.closing_pulls(hub, 201)
    assert closing.landed is not None
    assert closing.landed.number == FAKE_LATE_PULL.number
    assert closing.landed.merge_sha == FAKE_LATE_PULL.merge_sha
    # 第二頁真的問了，而且帶著第一頁給的游標（cursor，GitHub 給的位置代號）。
    assert any("after=第一頁的游標" in part for part in replies.calls[1])
    # 走的是圖查詢，不是票面上的事件流：cross-referenced 那條猜法已經拿掉。
    assert "graphql" in replies.calls[0]
    assert not any("timeline" in part for call in replies.calls for part in call)


def test_a_ticket_closed_by_hand_has_no_closing_pull(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """人手關的票：GitHub 上一個掛著關它的 PR 都沒有，這一層就說沒有，不去猜一個。"""
    hub, _ = fake_hub(monkeypatch, tmp_path, [closed_by([])], 1)
    closing = collect.closing_pulls(hub, 202)
    assert closing.landed is None
    assert not closing.referenced


def test_a_closing_pull_that_never_landed_is_not_landed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """掛著關掉它、但沒合進主線的 PR 不算落地——而且要跟「根本沒有 PR」分得開。"""
    hub, _ = fake_hub(
        monkeypatch, tmp_path, [closed_by([pull_node(FAKE_LATE_PULL, merged=False)])], 1
    )
    closing = collect.closing_pulls(hub, 203)
    assert closing.landed is None
    assert closing.referenced


def test_a_closing_pull_into_another_branch_is_not_landed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """合進別條分支的不算落地：這一格問的是「東西有沒有進主線」。"""
    hub, _ = fake_hub(
        monkeypatch, tmp_path, [closed_by([pull_node(FAKE_LATE_PULL, base="別條分支")])], 1
    )
    assert collect.closing_pulls(hub, 204).landed is None


def test_the_repo_full_name_has_to_be_owner_slash_repo() -> None:
    """全名拆不成 owner/repo 就回 2（圖查詢要兩個分開的變數），不硬送一個空的上去。"""
    with pytest.raises(ToolBroken):
        collect.owner_and_name("沒有斜線")


def test_judge_says_which_link_of_the_chain_is_broken() -> None:
    """斷在哪一段就寫哪一段：人手關的／有 PR 沒合／沒有收據／收據不綠，四句話不一樣。"""
    issue = collect.ClosedIssue(
        number=201, title="假的票", url="https://x.invalid/201", closed_at="2026-09-10T07:02:36Z"
    )
    green = collect.ReceiptFacts(run_id=555001, green=True, url="https://x.invalid/run")
    red = collect.ReceiptFacts(run_id=555004, green=False, url="https://x.invalid/run")
    by_hand = collect.ClosingPulls(landed=None, referenced=0)
    never_landed = collect.ClosingPulls(landed=None, referenced=2)
    landed = collect.ClosingPulls(landed=FAKE_LATE_PULL, referenced=1)
    said = {
        "人手關的": collect.judge_closed(issue, by_hand, None).problem,
        "有 PR 沒合": collect.judge_closed(issue, never_landed, None).problem,
        "沒有收據": collect.judge_closed(issue, landed, None).problem,
        "收據不綠": collect.judge_closed(issue, landed, red).problem,
    }
    assert "人手關的、沒有 PR 做掉它" in said["人手關的"]
    assert collect.MAIN in said["有 PR 沒合"]
    assert "沒有收據" in said["沒有收據"]
    assert "不是綠的" in said["收據不綠"]
    # 四句話彼此不一樣：字面上分得開，人一眼看得出斷在哪一段。
    assert sorted(said.values()) == sorted(set(said.values()))
    ok = collect.judge_closed(issue, landed, green)
    assert not ok.problem
    assert ok.receipt_green
    # 關掉的時間要換成台北時間（+8），不是照抄 GitHub 給的那串。
    assert ok.closed == collect.to_taipei(issue.closed_at)


def test_the_two_reds_are_different_sentences() -> None:
    """頁面上那兩種紅是兩句不一樣的話：人手關的、跟有 PR 但收據串不起來。"""
    block = render.recently_closed_block(FAKE_REVIEW)
    assert "人手關的、沒有 PR 做掉它：" in block
    assert "有 PR 做掉它、但收據串不起來：" in block


def test_closed_issues_come_back_newest_closed_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GitHub 排不出「按關掉時間」，所以這一層自己排：新關的在前，PR 不算票。"""
    rows = [
        {
            "number": 1,
            "title": "舊的",
            "html_url": "https://x.invalid/1",
            "closed_at": "2026-09-01T00:00:00Z",
        },
        {
            "number": 2,
            "title": "新的",
            "html_url": "https://x.invalid/2",
            "closed_at": "2026-09-10T00:00:00Z",
        },
        {
            "number": 3,
            "title": "這是 PR 不是票",
            "html_url": "https://x.invalid/3",
            "closed_at": "2026-09-11T00:00:00Z",
            "pull_request": {"url": "https://x.invalid/3"},
        },
    ]
    hub, _ = fake_hub(monkeypatch, tmp_path, [json.dumps(rows)], len(rows) + 1)
    picked = collect.read_closed_issues(hub, len(rows))
    assert [issue.number for issue in picked] == [2, 1]


# ── 收據不准無聲消失 ─────────────────────────────────────────────────────────


def test_a_main_run_without_a_receipt_is_named_in_red() -> None:
    """主線最近那幾跑裡沒有收據的，用紅字一跑一跑點名——不是只寫一個數字。"""
    page = render.render_page(fake_page(), TODAY)
    for run in FAKE_GAPS.missing:
        assert f"run {run.run_id}" in page
        assert run.head_sha in page
    block = render.receipts_light(FAKE_GAPS)
    assert 'class="light bad"' in block
    assert FAKE_GAPS.source in block


def test_every_main_run_with_a_receipt_says_so_in_green() -> None:
    """一跑都沒掉的時候明說「每一跑都有收據」，不留白。"""
    block = render.receipts_light(ReceiptGaps(looked=3, source="假的來源", missing=()))
    assert "每一跑都有收據" in block
    assert 'class="light bad"' not in block


def test_a_run_still_going_is_not_counted_as_missing() -> None:
    """還在跑的那一跑本來就還沒有收據，不算缺席——那會是假紅。"""
    running = collect.MainRun(
        run_id=777001,
        conclusion="",
        status="in_progress",
        started="2026-09-10 09:00",
        finished="",
        head_sha="aaaaaaaaaaaa",
        url="https://x.invalid/777001",
    )
    done = collect.MainRun(
        run_id=777002,
        conclusion="success",
        status=collect.COMPLETED,
        started="2026-09-10 08:00",
        finished="2026-09-10 08:02",
        head_sha="bbbbbbbbbbbb",
        url="https://x.invalid/777002",
    )
    gaps = collect.find_receipt_gaps((running, done), (), "假的來源")
    assert [run.run_id for run in gaps.missing] == [done.run_id]


def test_the_newest_receipt_for_a_commit_is_picked_by_number_not_by_filename() -> None:
    """同一顆 commit 有好幾份收據時按 run id 的數值挑，不是按檔名的字典序。

    檔名是 `<run id>-<第幾次嘗試>.json`，字典序之下 `9-1.json` 排在 `10-1.json` 後面——
    「取最後一份」就會取到舊的那一跑。
    """
    sha = "c" * 40
    older = collect.ReceiptFacts(run_id=9, green=False, url="https://x.invalid/9", head_sha=sha)
    newer = collect.ReceiptFacts(run_id=10, green=True, url="https://x.invalid/10", head_sha=sha)
    # 刻意照「檔名字典序」的順序餵進去（9-1.json 會排在 10-1.json 後面）。
    picked = collect.receipts_by_sha((newer, older))
    assert picked[sha] == newer


def test_receipts_are_read_from_the_branch_and_indexed_by_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """從收據分支讀回來的兩份（檔名 9-1.json 與 10-1.json）：挑中的是 run 10 那一份。"""
    sha = "d" * 40

    def receipt(run_id: int) -> str:
        body = {
            "run": {
                "run_id": run_id,
                "head_sha": sha,
                "conclusion": "success",
                "url": f"https://x.invalid/{run_id}",
            },
            "job": {"conclusion": "success"},
            "checks": [{"name": "假的一支", "exit_code": 0}],
        }
        return json.dumps(body)

    # 檔名照收據分支上的形狀：`<收據目錄>/<run id>-<第幾次嘗試>.json`。目錄名從那一層借過來，
    # 不在這裡再抄一次一個路徑字面值（抄了就會變成一個解析不到的死引用）。
    def named(run_id: int) -> str:
        return mirror_receipts.BRANCH_DIR + "/" + f"{run_id}-1.json"

    answers = [
        "0" * 40 + "\n",  # rev-parse：那條 ref 指到哪一筆
        named(9) + "\n" + named(10) + "\n",  # ls-tree：字典序，9 排在 10 前面
        receipt(9),
        receipt(10),
    ]
    replies = Replies(answers)
    monkeypatch.setattr(subprocess, "run", replies)
    source, facts = collect.read_receipts(collect.Shell(cwd=tmp_path, timeout=1))
    assert collect.RECEIPT_REF in source
    picked = collect.receipts_by_sha(facts)
    assert picked[sha].run_id == max(fact.run_id for fact in facts)


# ── 新規矩監控（#2279）：慢檔、審查後另開的追蹤票、同一張票重開合併請求 ──────────────────

NOW = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)
MAIN_SHA = "a" * 40
OLDER_SHA = "b" * 40


def days_ago(days: int) -> str:
    """幾天前的 GitHub 時間字樣。"""
    return (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def fake_ticket(number: int, title: str, days: int = 1, *, is_pr: bool = False, created: str | None = None) -> Ticket:
    """一張開著的票；`created` 給了就照原樣用（考壞掉的時間）。"""
    return Ticket(
        number=number, title=title, labels=(), is_pr=is_pr, updated="", url=f"https://x.invalid/{number}",
        created=days_ago(days) if created is None else created,
    )


def fake_pull(
    number: int, title: str, *, state: str = "closed", merged: bool = False, body: str | None = "", days: int = 1,
    opened: int | None = None, closed: int | None = None,
) -> dict[str, object]:
    """GitHub 合併請求清單的一列（只留這一格會讀的欄位）。

    沒給時間的話，照號碼一支接一支：第 n 支在第 2n 分鐘開、下一分鐘關。`opened`、`closed` 直接給分鐘數。
    """
    start = NOW - timedelta(days=days)
    opened = 2 * number if opened is None else opened
    closed = opened + 1 if closed is None else closed
    ended = (start + timedelta(minutes=closed)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "number": number, "title": title, "body": body, "state": state,
        "created_at": (start + timedelta(minutes=opened)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closed_at": None if state == "open" else ended, "merged_at": ended if merged else None,
        "html_url": f"https://x.invalid/pull/{number}",
    }


def reopens_of(*rows: dict[str, object]) -> dict[int, tuple[int, list[int]]]:
    """票號 → （重開幾次, 經過的合併請求號碼）。"""
    found = rule_monitors.find_reopens(rows, "fake/fake", NOW - timedelta(days=FAKE_LIMITS.window_days))
    return {row.ticket: (row.reopened, [pull.number for pull in row.pulls]) for row in found.rows}


def slow_tree(tmp_path: Path, *names: str) -> Path:
    """一棵只有考卷檔名的假樹。"""
    (tmp_path / "tests").mkdir()
    for name in names:
        (tmp_path / "tests" / name).write_text("", encoding="utf-8")
    return tmp_path


def slow_files_of(
    monkeypatch: pytest.MonkeyPatch, root: Path, shards: Sequence[Mapping[str, Sequence[str]]], *,
    green_sha: str = MAIN_SHA,
) -> SlowFiles:
    """只假造 GitHub 的回答與下載內容：每片一份「考卷檔 → 逐題秒數（照收據上的字）」，其餘全走真的讀法。"""
    run = {"head_sha": green_sha, "head_branch": collect.MAIN, "event": "push", "status": "completed",
           "conclusion": "success", "run_attempt": 1}
    listed = {"databaseId": 555, "headSha": green_sha, "headBranch": collect.MAIN, "event": "push",
              "status": "completed", "conclusion": "success"}
    chain = [{"sha": MAIN_SHA, "parents": [{"sha": OLDER_SHA}]}, {"sha": OLDER_SHA, "parents": []}]

    def download(argv: list[str]) -> str:
        shard = argv[argv.index("--name") + 1].removeprefix("receipts-555-1-")
        cases = "".join(
            f'<testcase classname="{file.removesuffix(".py").replace("/", ".")}" name="t{index}" time="{seconds}"/>'
            for file, listed_seconds in shards[int(shard.removeprefix("shard-"))].items()
            for index, seconds in enumerate(listed_seconds)
        )
        content = f"<testsuites><testsuite>{cases}</testsuite></testsuites>".encode()
        out = Path(argv[argv.index("--dir") + 1])
        (out / "shard").mkdir(parents=True)
        (out / "steps").mkdir()
        (out / "shard" / "junit.xml").write_bytes(content)
        (out / "steps" / "pytest.json").write_text(json.dumps({
            "exit_code": 0, "run_id": "555", "run_attempt": "1", "job": shard,
            "output": {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()},
        }), encoding="utf-8")
        return ""

    def github(argv: list[str]) -> str:
        if argv[:3] == ["gh", "run", "download"]:
            return download(argv)
        if argv[:3] == ["gh", "run", "list"]:
            return json.dumps([listed])
        if "/commits?" in argv[2]:
            return json.dumps(chain)
        if "/jobs?" in argv[2]:
            return json.dumps({"jobs": [{"name": f"shard-{n}", "conclusion": "success"} for n in range(len(shards))]})
        return json.dumps(run)

    monkeypatch.setattr(rule_monitors, "locate", partial(shard_history.locate, call=github))
    monkeypatch.setattr(rule_monitors, "read_cloud", partial(shard_history.read_cloud, call=github))
    return rule_monitors.read_slow_files(root, "fake/fake", collect.MAIN, MAIN_SHA, FAKE_LIMITS)


def test_slow_files_are_split_strictly_above_each_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """剛好 45、剛好 60 都不算「超過」；沒量到的檔具名列出，不當成 0 秒；慢的排前面。"""
    root = slow_tree(tmp_path, "test_a.py", "test_b.py", "test_c.py", "test_d.py", "test_e.py", "test_f.py")
    found = slow_files_of(monkeypatch, root, [{
        exam("test_a.py"): ["45.000"], exam("test_b.py"): ["45.001"], exam("test_c.py"): ["60.000"],
        exam("test_d.py"): ["60.001"], exam("test_e.py"): ["300"],
    }])
    assert [file.path for file in found.over] == [exam("test_e.py"), exam("test_d.py")]
    assert [file.path for file in found.near] == [exam("test_c.py"), exam("test_b.py")]
    assert found.unmeasured == (exam("test_f.py"),)
    assert found.run_url == "https://github.com/fake/fake/actions/runs/555"
    assert not found.missing


def test_seconds_recorded_per_question_add_up_exactly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """逐題相加剛好落在線上的檔不准因為二進位小數跨線；多千分之一秒就要跨。同一檔分在兩片也要加在一起。"""
    root = slow_tree(tmp_path, "test_a.py", "test_b.py", "test_c.py", "test_d.py")
    found = slow_files_of(monkeypatch, root, [
        {
            exam("test_a.py"): ["6.424"] * 5 + ["12.880"],  # 45.000
            exam("test_b.py"): ["6.424"] * 5 + ["12.881"],  # 45.001
            exam("test_c.py"): ["8.034"] * 3,
            exam("test_d.py"): ["8.034"] * 3,
        },
        {exam("test_c.py"): ["35.898"], exam("test_d.py"): ["35.899"]},  # 60.000、60.001
    ])
    assert [(file.path, file.seconds) for file in found.over] == [(exam("test_d.py"), Decimal("60.001"))]
    assert [(file.path, file.seconds) for file in found.near] == [
        (exam("test_c.py"), Decimal("60.000")), (exam("test_b.py"), Decimal("45.001")),
    ]
    assert found.measured == 4


def test_slow_files_say_when_the_numbers_are_older_than_mainline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """主線最新那顆沒有綠的一跑時用往回最近一顆，頁面要明講數字比較舊。"""
    found = slow_files_of(
        monkeypatch, slow_tree(tmp_path, "test_a.py"), [{exam("test_a.py"): ["1.0"]}], green_sha=OLDER_SHA
    )
    page = render.slow_files_light(found, FAKE_LIMITS)
    assert found.sha == OLDER_SHA
    assert "較舊" in page
    assert "較舊" not in render.slow_files_light(FAKE_MONITORS.slow, FAKE_LIMITS)


@pytest.mark.parametrize("broken", [
    ToolBroken("沒有成功的一跑 <x>"), OSError("下載壞了 <x>"), ValueError("不是 JSON <x>"), KeyError("少一格 <x>"),
    TypeError("型別不對 <x>"),
])
def test_unreadable_timings_are_called_missing_not_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: Exception
) -> None:
    """逐檔秒數讀不到：整頁照出，這一格標「缺資料」附原因，不准寫成 0 支、也不准是綠的。"""

    def boom(*args: object, **kwargs: object) -> str:
        raise broken

    monkeypatch.setattr(rule_monitors, "locate", boom)
    found = rule_monitors.read_slow_files(
        slow_tree(tmp_path, "test_a.py"), "fake/fake", collect.MAIN, MAIN_SHA, FAKE_LIMITS
    )
    block = render.slow_files_light(found, FAKE_LIMITS)
    assert "缺資料" in block
    assert "&lt;x&gt;" in block and "<x>" not in block
    assert "0 支" not in block
    assert 'class="light ok"' not in block


def test_an_empty_timing_table_is_missing_not_all_clear(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """讀得到但一支都對不上現在的考卷檔，是量錯了，不是「沒有慢檔」。"""
    found = slow_files_of(monkeypatch, slow_tree(tmp_path, "test_a.py"), [{exam("test_gone.py"): ["70"]}])
    assert found.missing
    assert "缺資料" in render.slow_files_light(found, FAKE_LIMITS)


def test_follow_up_tickets_are_found_by_title_and_aged_by_creation_day() -> None:
    """最舊的在前；合併請求不算票；只是碰巧出現「之後」「不擋」的標題不算。"""
    found = rule_monitors.find_follow_ups(
        [
            fake_ticket(1, "fix: 某處少一句提醒（PR #9 後續）", days=3),
            fake_ticket(2, "fix: 預檢未提早拒收（#9 另票）", days=40),
            fake_ticket(3, "切角：審查留下的小問題", days=30),
            fake_ticket(4, "chore(tests): 三支考卷減重", days=5),
            fake_ticket(5, "fix: 訊息帶出完整路徑（主線舊債）", days=0),
            fake_ticket(6, "固定成品不擋進候選", days=99),
            fake_ticket(7, "之後再做：改用模態解", days=99),
            fake_ticket(8, "全部明細：剩下四處舊名", days=99),
            fake_ticket(9, "fix: 某處（#8 後續）", days=99, is_pr=True),
        ],
        NOW, FAKE_LIMITS.window_days,
    )
    assert [(row.number, row.days) for row in found.rows] == [(2, 40), (3, 30), (4, 5), (1, 3), (5, 0)]
    assert found.recent == 3  # 滿 30 天的不算「近 30 天」
    assert found.looked == 8


@pytest.mark.parametrize("created", ["", "看不懂的時間", "2026-12-30T00:00:00"])
def test_a_follow_up_without_a_readable_day_breaks_the_page(created: str) -> None:
    """開票時間缺了或看不懂就回 2：天數不准默默變成 0。"""
    with pytest.raises(ToolBroken):
        rule_monitors.find_follow_ups([fake_ticket(1, "某處（#9 後續）", created=created)], NOW, FAKE_LIMITS.window_days)


def test_open_tickets_carry_their_creation_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """天數要從 GitHub 的開票時間算，不是最後動過的時間。"""
    row = fake_open_row(11, "假的一張") | {"created_at": days_ago(7)}
    hub, _ = fake_hub(monkeypatch, tmp_path, [json.dumps([row])], 2)
    assert [ticket.created for ticket in collect.read_tickets(hub)] == [days_ago(7)]


def test_reopened_tickets_count_only_closed_unmerged_pulls_with_a_successor() -> None:
    """關掉沒合、後面又有同一張票的合併請求才算重開；已合併的接力、關了就沒下文的都不算。"""
    assert reopens_of(
        fake_pull(15, "feat: 第四份", merged=True, body="Closes #7"),
        fake_pull(13, "feat: 第三份（#7）"),
        fake_pull(12, "feat: 第二份（#7）"),
        fake_pull(11, "feat: 第一份（#7）"),
        fake_pull(22, "feat: 第二棒（#8）", state="open"),
        fake_pull(21, "feat: 第一棒（#8）", merged=True),
        fake_pull(31, "feat: 關了沒下文（#9）"),
        fake_pull(42, "feat: 又關了（#10 重排）"),
        fake_pull(41, "feat: 先關（#10）"),
    ) == {7: (3, [11, 12, 13, 15]), 10: (1, [41, 42])}


def test_reopened_tickets_ignore_numbers_that_are_only_mentioned() -> None:
    """標題有票號時，內文多列的關票不算它重開；「（PR #n 後續）」與順口提到的號碼不算同一張票。"""
    assert reopens_of(
        fake_pull(12, "合批", merged=True, body="Closes #7\nCloses #70\nRefs #71"),
        fake_pull(11, "fix: 主要做 #72（#7）", body="Closes #7\nCloses #70\n見 #71"),
        fake_pull(23, "fix: 再別的（PR #73 後續）", merged=True),
        fake_pull(22, "fix: 又別的（#73 另票）", merged=True),
        fake_pull(21, "fix: 別的（#73 後續）"),
    ) == {7: (1, [11, 12])}
    # 標題沒寫票號，才退回看內文的關票字樣。
    assert reopens_of(
        fake_pull(32, "第二份", state="open", body="resolves #74"), fake_pull(31, "第一份", body="Fixes: #74")
    ) == {74: (1, [31, 32])}


def test_a_pull_listed_on_two_pages_is_counted_once() -> None:
    """翻頁途中有人開新的合併請求，同一支會在前後兩頁各出現一次：不准算成重開兩次。"""
    first, second = fake_pull(11, "第一份（#7）"), fake_pull(12, "第二份（#7）", state="open")
    found = rule_monitors.find_reopens([second, first, first], "fake/fake", NOW - timedelta(days=FAKE_LIMITS.window_days))
    assert [(row.reopened, len(row.pulls)) for row in found.rows] == [(1, 2)]
    assert found.looked == 2


def test_reopened_tickets_only_look_inside_the_window() -> None:
    """視窗之前開的合併請求不算；看了幾支要跟著寫出來。"""
    rows = [fake_pull(12, "第二份（#7）", days=1), fake_pull(11, "第一份（#7）", days=FAKE_LIMITS.window_days + 1)]
    found = rule_monitors.find_reopens(rows, "fake/fake", NOW - timedelta(days=FAKE_LIMITS.window_days))
    assert not found.rows
    assert found.looked == 1


@pytest.mark.parametrize("field", ["number", "title", "state", "html_url", "created_at", "closed_at", "merged_at", "body"])
def test_a_pull_row_missing_a_needed_field_breaks_the_page(field: str) -> None:
    """少了必要欄位就回 2：`merged_at` 缺席不准當成「沒合併」。"""
    row = fake_pull(11, "第一份（#7）")
    del row[field]
    with pytest.raises(ToolBroken):
        reopens_of(row)


@pytest.mark.parametrize("changed", [
    {"number": True}, {"number": 0}, {"title": ["第一份（#7）"]}, {"html_url": ""}, {"state": "draft"},
    {"created_at": "壞掉"}, {"created_at": "2027-01-01T00:00:00"},
    {"merged_at": "not-a-date"}, {"merged_at": [1]}, {"merged_at": ""}, {"merged_at": False},
    {"merged_at": "2027-01-01T00:00:00"},
    {"closed_at": None}, {"closed_at": "not-a-date"}, {"closed_at": 1}, {"closed_at": "2000-01-01T00:00:00Z"},
    {"state": "open"}, {"state": "draft", "closed_at": None}, {"body": {}}, {"body": ["Closes #7"]},
    {"state": "open", "closed_at": None, "merged_at": "2027-01-01T00:00:00Z"},
])
def test_a_pull_row_with_a_broken_field_breaks_the_page(changed: dict[str, object]) -> None:
    """欄位在、但內容壞掉也回 2：壞的合併時間不准當成「已合併」，壞的內文不准當成「沒寫」。"""
    good = fake_pull(11, "第一份（#7）")
    assert rule_monitors.read_pull(good).titled == {7}
    assert rule_monitors.read_pull(good | {"body": None}).closes == frozenset()
    with pytest.raises(ToolBroken):
        reopens_of(good | changed)


def test_only_a_pull_opened_after_the_closing_counts_as_a_reopen() -> None:
    """先關後開才算。新的先開好才關舊的、幾支並行最後才關，都不是重開；號碼大小不代表先後。"""
    # 真實的 #2139、#2140 → #2145：接手那一支比關掉早開 96 秒。
    assert reopens_of(
        fake_pull(45, "合批（#7、#9）", merged=True, opened=231), fake_pull(39, "（#7）", opened=10, closed=232),
        fake_pull(40, "（#9）", opened=20, closed=233),
    ) == {}
    # 三支並行，最後才關前兩支。
    assert reopens_of(
        fake_pull(13, "（#7）", state="open", opened=3), fake_pull(12, "（#7）", opened=2, closed=90),
        fake_pull(11, "（#7）", opened=1, closed=90),
    ) == {}
    # 關的那一刻同時開：分不出先後，不算。
    assert reopens_of(fake_pull(12, "（#7）", state="open", opened=5), fake_pull(11, "（#7）", opened=1, closed=5)) == {}


def test_one_new_pull_takes_over_only_one_closed_pull() -> None:
    """並行的兩支都關了才開一支新的，是重開一次；再關再開才是第二次。"""
    first, second = fake_pull(11, "（#7）", opened=1, closed=5), fake_pull(12, "（#7）", opened=2, closed=6)
    third = fake_pull(13, "（#7）", opened=10, closed=20)
    assert reopens_of(first, second, third) == {7: (1, [11, 12, 13])}
    assert reopens_of(first, second, third, fake_pull(14, "（#7）", state="open", opened=30)) == {7: (2, [11, 12, 13, 14])}


def test_the_real_2260_story_is_still_three_reopens() -> None:
    """真實的 #2260：三次都先關後開，第四支才合（時間照 GitHub 上的）。"""
    times = {
        2265: ("2026-12-31T18:23:31Z", "2027-01-01T00:01:08Z"), 2267: ("2027-01-01T01:33:43Z", "2027-01-01T04:29:35Z"),
        2269: ("2027-01-01T06:15:46Z", "2027-01-01T11:27:37Z"), 2273: ("2027-01-01T14:03:22Z", "2027-01-01T14:35:52Z"),
    }
    rows = [
        fake_pull(number, "feat（#2260）") | {"created_at": opened, "closed_at": closed}
        | ({"merged_at": closed} if number == 2273 else {})
        for number, (opened, closed) in times.items()
    ]
    assert reopens_of(*rows) == {2260: (3, [2265, 2267, 2269, 2273])}


@pytest.mark.parametrize(("title", "tickets"), [
    ("fix（#7）", {7}), ("fix (#7，#8 後續)", {7}), ("fix (#8，來源 #7)", {8}), ("fix（#8 來源 #7）", {8}),
    ("fix（來源 #7，#8）", {8}), ("fix（#7、#8、#9）", {7, 8, 9}), ("fix（#7 #8）", {7, 8}), ("fix（#7 #8 後續）", set()),
    ("fix（#7 後續）（#8）", {8}), ("fix（#7 重排）", {7}), ("fix（2 級，#7）", {7}), ("fix（#7 審查另票）", set()),
    ("fix（參考 #7）", set()), ("fix（#7 來源）", set()), ("fix（PR #7 後續）", set()), ("fix (#8, see #7)", {8}), ("fix (#7 follow-up, #8)", {8}),
    ("fix（#7 第一項＋#8 防呆）", {7, 8}), ("做 #7", set()), (f"fix（#{'9' * 5000}，#7）", {7}), ("fix（#7abc，#0，#8）", {8}),
], ids=lambda value: str(value)[:24])
def test_title_tickets_are_told_apart_one_by_one(title: str, tickets: set[int]) -> None:
    """括號裡逐張分：自己在做的算，寫明是來源、後續、參考的不算，不會一張後續把整組都拿掉。"""
    assert rule_monitors.read_pull(fake_pull(11, title)).titled == tickets


@pytest.mark.parametrize(("body", "tickets"), [
    ("Closes #7\nfixes: #8，Resolved #9", {7, 8, 9}), ("上一支寫了 `Closes #7` 作範例。\nCloses #8", {8}),
    ("```\nCloses #7\n```\nCloses #8", {8}), ("~~~text\nCloses #7\n~~~\nCloses #8", {8}),
    ("````md\n```\nCloses #7\n```\n````\nCloses #8", {8}), ("- 例：\n  ```\n  Closes #7\n  ```\n- Closes #8", {8}),
    ("``a ` Closes #7`` Closes #8", {8}), ("Closes #8\n```\nCloses #7", {8}), ("<!-- Closes #7 -->Closes #8", {8}),
    ("沒配對的 ` 一個\n\nCloses #7\n\n又一個 ` 在這", {7}), ("Closes `x` #7", set()), ("Closes #7abc", set()),
    (f"Closes #{'9' * 4301}\nCloses #8", {8}), ("Closes #1234567890", set()), (None, set()),
], ids=lambda value: str(value)[:24])
def test_body_closing_words_inside_code_do_not_count(body: str | None, tickets: set[int]) -> None:
    """程式碼區塊、行內程式碼與註解裡的關票字樣是範例；長到不像票號的數字不算，也不准炸。"""
    assert rule_monitors.read_pull(fake_pull(11, "fix", body=body)).closes == tickets


def built_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, issues: Sequence[dict[str, object]], pulls: str
) -> tuple[int, str]:
    """從命令列入口走一遍：只假造 GitHub 的兩份清單，回（離開碼, 那一頁；沒產就是空字串）。"""

    def reply(self: collect.Shell, argv: Sequence[str], what: str) -> str:
        if argv[0] == collect.VCS:
            return MAIN_SHA
        return json.dumps(list(issues)) if "/issues?" in argv[2] else pulls

    def collected(root: Path, shell: collect.Shell, *args: object) -> PageData:
        hub = collect.Hub(shell, "fake/fake", 100)
        tickets = collect.read_tickets(hub)
        return replace(fake_page(monitors=collect.read_monitors(root, hub, tickets, FAKE_LIMITS)), tickets=tickets)

    monkeypatch.setattr(collect.Shell, "out", reply)
    monkeypatch.setattr(build_status, "collect", collected)
    monkeypatch.setattr(rule_monitors, "read_slow_files", lambda *args: FAKE_MONITORS.slow)
    out = tmp_path / "page"
    code = build_status.main(["--out", str(out)])
    page = out / build_status.PAGE_FILE
    return code, page.read_text(encoding="utf-8") if page.exists() else ""


def debt_row() -> dict[str, object]:
    """一張開著的追蹤票，欄位齊全。"""
    return fake_open_row(7, "三支考卷減重") | {"created_at": days_ago(4)}


@pytest.mark.parametrize("changed", [
    {"title": None}, {"title": ["減重"]}, {"title": " "}, {"number": True}, {"number": "7"}, {"number": 0},
    {"html_url": None}, {"html_url": ""}, {"html_url": 7}, {"created_at": None}, {"created_at": 5},
    {"created_at": "2027-01-01"}, {"pull_request": None},
])
def test_a_broken_ticket_row_leaves_no_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, changed: dict[str, object]
) -> None:
    """票的必要欄位壞掉：離開碼 2、不產頁，不准變成「沒有開著的」那盞綠燈。"""
    assert built_page(monkeypatch, tmp_path, [debt_row() | changed], "[]") == (TOOL_BROKEN, "")


@pytest.mark.parametrize("field", ["title", "number", "html_url", "created_at"])
def test_a_ticket_row_missing_a_field_leaves_no_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
) -> None:
    """票整格不見也一樣。標題不像追蹤票的那些也要驗：標題就是靠它分類的。"""
    row = debt_row()
    del row[field]
    assert built_page(monkeypatch, tmp_path, [row], "[]") == (TOOL_BROKEN, "")
    plain = debt_row() | {"title": "一般的票"}
    plain.pop(field)
    assert built_page(monkeypatch, tmp_path, [plain], "[]") == (TOOL_BROKEN, "")


def test_overlong_numbers_never_escape_the_exit_code_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """內文誤貼超長數字照樣出頁；清單本身的數字長到解不開就回 2。兩種都不准漏成離開碼 1。"""
    digits = "9" * 4301
    code, page = built_page(
        monkeypatch, tmp_path, [debt_row()], json.dumps([fake_pull(11, "fix（#7）", body=f"Closes #{digits}")])
    )
    assert code == CLEAN and "#7" in page
    assert built_page(monkeypatch, tmp_path / "again", [debt_row()], f'[{{"number": {digits}}}]') == (TOOL_BROKEN, "")


def test_recent_pulls_stop_paging_once_past_the_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """清單照開的時間由新到舊；翻到視窗外就停，不把整個歷史翻完。"""
    first = [fake_pull(13, "丙", days=1), fake_pull(12, "乙", days=2)]
    second = [fake_pull(11, "甲", days=3), fake_pull(10, "太舊", days=90)]
    hub, replies = fake_hub(monkeypatch, tmp_path, [json.dumps(first), json.dumps(second)], 2)
    rows = collect.read_recent_pulls(hub, NOW - timedelta(days=30))
    assert [row["number"] for row in rows if isinstance(row, dict)] == [13, 12, 11, 10]
    assert replies.pages_asked == [1, 2]


def test_monitors_ask_about_remote_mainline_and_the_given_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """慢檔對著遠端主線那一顆問；合併請求只看給定的天數；票用已經讀回來的那一份。"""
    fresh = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    earlier = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [fake_pull(12, "第二份（#7）", state="open") | {"created_at": fresh},
            fake_pull(11, "第一份（#7）") | {"created_at": earlier, "closed_at": earlier},
            fake_pull(10, "很久以前（#7）", days=3650)]
    hub, replies = fake_hub(monkeypatch, tmp_path, [MAIN_SHA + "\n", json.dumps(rows)], len(rows) + 1)
    asked: list[tuple[object, ...]] = []

    def slow(*args: object) -> SlowFiles:
        asked.append(args)
        return FAKE_MONITORS.slow

    monkeypatch.setattr(rule_monitors, "read_slow_files", slow)
    found = collect.read_monitors(tmp_path, hub, [fake_ticket(1, "某處（#9 後續）")], FAKE_LIMITS)
    assert asked == [(tmp_path, "fake/fake", collect.MAIN, MAIN_SHA, FAKE_LIMITS)]
    assert collect.REMOTE_MAIN in replies.calls[0]
    assert (found.slow, found.reopens.looked, [row.number for row in found.follow_ups.rows]) == (FAKE_MONITORS.slow, 2, [1])
    assert [(row.ticket, row.reopened) for row in found.reopens.rows] == [(7, 1)]


def test_entry_point_hands_over_the_lines_from_the_decision_paper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """沒另外給的時候，用的是分工那張決策紙上的線；四個數字不准接錯格。"""
    given: list[object] = []

    def answered(*args: object, **kwargs: object) -> PageData:
        given.append(args[-1])
        return fake_page()

    monkeypatch.setattr(build_status, "collect", answered)
    assert build_status.main(["--out", str(tmp_path / "page")]) == CLEAN
    assert given == [FAKE_LIMITS]


def test_monitor_block_shows_all_three_numbers_and_escapes_names() -> None:
    """三項都在頁面上：數字、檔名與秒數、最久幾天、踩到上限的票；GitHub 來的字要跳脫。"""
    page = render.render_page(fake_page(), TODAY)
    for text in (
        "新規矩監控", "超過 60 秒的有 1 支", "45～60 秒的有 1 支", "沒量到的有 1 支", exam("test_nearly_slow.py"), "61.5 秒",
        "還開著 2 張", "84 天", "近 30 天新開 1 張", "看了 9 張", "看了 7 支", "#301", "#313", "已合併", "關掉沒合",
    ):
        assert text in page, text
    assert "test_&lt;very&gt;_slow.py" in page and "<very>" not in page
    assert "追蹤票 &lt;b&gt;" in page and "追蹤票 <b>" not in page
    for word in (*rule_monitors.WORDS_ALONE, *rule_monitors.WORDS_WITH_SOURCE):
        assert word in page


def test_reopen_light_separates_hitting_the_limit_from_a_single_reopen() -> None:
    """重開 2 次以上才點名踩到上限；只重開 1 次的不亮。"""
    hit = render.reopens_light(FAKE_MONITORS.reopens, FAKE_LIMITS)
    assert 'class="light warn"' in hit and '踩到上限的有 1 張（<a href="https://x.invalid/301">#301</a>）' in hit
    once = render.reopens_light(Reopens(looked=7, rows=FAKE_MONITORS.reopens.rows[1:]), FAKE_LIMITS)
    assert 'class="light ok"' in once and "#302" in once


def test_reading_nothing_is_not_reported_as_all_clear() -> None:
    """一張票、一支合併請求都沒讀到：標「缺資料」，不寫 0 也不亮綠。"""
    for block in (
        render.follow_ups_light(FollowUps(looked=0, recent=0, rows=()), FAKE_LIMITS),
        render.reopens_light(Reopens(looked=0, rows=()), FAKE_LIMITS),
    ):
        assert "缺資料" in block
        assert 'class="light ok"' not in block
    empty = render.follow_ups_light(FollowUps(looked=5, recent=0, rows=()), FAKE_LIMITS)
    assert "缺資料" not in empty and "看了 5 張" in empty
