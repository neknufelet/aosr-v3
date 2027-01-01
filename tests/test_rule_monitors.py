"""新規矩監控（#2279）的相鄰邊界：內文裡哪些字算數、壞掉的合併請求與網址不准出頁。

另開這一支的理由（`docs/decisions/five-seats.md`「新考卷防膨脹紀律」第 1 條）：同功能的 `tests/test_build_status.py`
已經逼近寫法警衛的單檔行數上限。這裡只假造 GitHub 的回答，其餘走真的讀票、讀合併請求、算與畫。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from governance.exit_codes import CLEAN, TOOL_BROKEN
from governance.status import build_status, collect, rule_monitors
from governance.status.model import (
    Blueprint,
    ClosedReview,
    MonitorLimits,
    PageData,
    ReceiptGaps,
    RepoState,
    SlowFiles,
)

LIMITS = MonitorLimits(near_seconds=45, over_seconds=60, window_days=30, reopen_limit=2)


def minutes_ago(minutes: int) -> str:
    """幾分鐘前的 GitHub 時間字樣。"""
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def pull(number: int, title: str, body: str, opened: int, closed: int | None) -> dict[str, object]:
    """合併請求清單的一列；開、關給的是幾分鐘前，`closed` 是 None 就還開著。"""
    return {
        "number": number, "title": title, "body": body, "state": "open" if closed is None else "closed",
        "created_at": minutes_ago(opened), "closed_at": None if closed is None else minutes_ago(closed),
        "merged_at": None, "html_url": f"https://x.invalid/pull/{number}",
    }


def three_pulls(body: str) -> list[dict[str, object]]:
    """#7 開了又關兩次，第三支只有內文能說明它接不接手：接了是重開 2 次（踩到上限），沒接是 1 次。"""
    return [pull(12, "合批", body, 10, None), pull(11, "第二份（#7）", "", 30, 20), pull(10, "第一份（#7）", "", 50, 40)]


def ticket(**changed: object) -> dict[str, object]:
    """一張開著的追蹤票。"""
    return {
        "number": 7, "title": "三支考卷減重", "labels": [], "html_url": "https://x.invalid/7",
        "created_at": minutes_ago(9000), "updated_at": minutes_ago(60),
    } | changed


def run_page(
    monkeypatch: pytest.MonkeyPatch, out: Path, issues: Sequence[object], pulls: Sequence[object]
) -> tuple[int, str]:
    """從命令列入口走一遍，回（離開碼, 那一頁；沒產就是空字串）。別的格子都給空的。"""

    def reply(self: collect.Shell, argv: Sequence[str], what: str) -> str:
        if argv[0] == collect.VCS:
            return "a" * 40
        return json.dumps(list(issues if "/issues?" in argv[2] else pulls))

    def collected(root: Path, shell: collect.Shell, *args: object) -> PageData:
        hub = collect.Hub(shell, "fake/fake", 100)
        tickets = collect.read_tickets(hub)
        return PageData(
            computed_at="", computed_by="", reflects="", repo="fake/fake", page_url="", cards=(), lessons_total=0,
            blueprint=Blueprint(0, (), ()), milestones=(), tickets=tickets, closed_review=ClosedReview("", ()), cloud=None,
            receipt_gaps=ReceiptGaps(0, "", ()), repo_state=RepoState("", "", "", "", 0, 0),
            monitors=collect.read_monitors(root, hub, tickets, LIMITS),
        )

    monkeypatch.setattr(collect.Shell, "out", reply)
    monkeypatch.setattr(build_status, "collect", collected)
    monkeypatch.setattr(rule_monitors, "read_slow_files", lambda *args: SlowFiles(missing="這裡不量"))
    code = build_status.main(["--out", str(out)])
    page = out / build_status.PAGE_FILE
    return code, page.read_text(encoding="utf-8") if page.exists() else ""


FENCE = "```\nx\n```\n"


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"], ids=["LF", "CRLF", "CR"])
@pytest.mark.parametrize(("body", "tickets"), [
    # 圍欄不准留下能跟後面配對的反引號：範例照樣是範例，真的照樣是真的。
    pytest.param(f"{FENCE}範例 `Closes #7`\nCloses #8", {8}, id="fence-inline"),
    pytest.param(f"{FENCE}Closes #7\n{FENCE}", {7}, id="two-fences"),
    pytest.param(f"{FENCE}Closes #7\n{FENCE}Closes #8\n{FENCE}範例 `Closes #9`", {7, 8}, id="three-fences-inline"),
    pytest.param("~~~~py\nx\n~~~~\nCloses #7\n`````\ny\n`````", {7}, id="long-tilde-and-backtick"),
    pytest.param("> ```\n> Closes #8\n> ```\nCloses #7\n1. ```\n   Closes #9\n   ```", {7}, id="quoted-and-numbered"),
    pytest.param(f"落單 ` 一個\n{FENCE}Closes #7 ` 又一個", {7}, id="lone-backtick-around-fence"),
    pytest.param(f"範例 `Closes #7`\n{FENCE}Closes #8", {8}, id="inline-fence"),
    pytest.param("範例 `Closes #7`\nCloses #8", {8}, id="inline-only"),
    pytest.param("```\nCloses #8\n```\nCloses #7", {7}, id="text-after-fence"),
    # 兩種開頭都要能收、收不掉就一路算到最後；沒關的清單或引言圍欄只到那一項、那段引言為止。
    pytest.param(f"{FENCE}Closes #7\n```\nCloses #8\n範例 `Closes #9`", {7}, id="unclosed-fence"),
    pytest.param("````\n```\nCloses #8\n````\nCloses #7", {7}, id="shorter-run-does-not-close"),
    pytest.param("> ```\n> Closes #8\nCloses #7", {7}, id="unclosed-in-quote"),
    pytest.param("- ```\n  Closes #8\n- Closes #7", {7}, id="unclosed-in-list"),
    pytest.param("~~~~\n~~~\nCloses #8\n~~~~\nCloses #7", {7}, id="shorter-tildes-do-not-close"),
    pytest.param("> ```\n> Closes #8\n> ```\n> Closes #7", {7}, id="text-after-fence-in-quote"),
    pytest.param("```\n> ```\nCloses #8\n```\nCloses #7", {7}, id="quote-mark-inside-plain-fence"),
    pytest.param("```Closes #8``` Closes #7\n範例", {7}, id="three-backticks-inline"),
    # 行內：一行好幾組、雙反引號、落單的、跨到下一段或下一項的、跳脫的。
    pytest.param("`Closes #1` 與 ``a ` Closes #2`` 與 `b` Closes #7 `Closes #3`", {7}, id="many-spans-on-one-line"),
    pytest.param("``\nCloses #7 `", {7}, id="unequal-runs"),
    pytest.param("`a\nCloses #8 b`\nCloses #7", {7}, id="span-over-a-soft-line-break"),
    pytest.param("- 一 `\n- Closes #7\n- 二 `", {7}, id="span-never-crosses-list-items"),
    pytest.param("一 `\n## Closes #7\n二 `", {7}, id="span-never-crosses-a-heading"),
    pytest.param("`a``` Closes #8 ` Closes #7", {7}, id="longer-run-inside-span"),
    pytest.param("\\` Closes #7 \\`", {7}, id="escaped-backticks"),
    # 範例、註解與圍欄誰先開誰算；拿掉之後前後文不准接成一句。
    pytest.param("<!--\n```\n-->\nCloses #7", {7}, id="fence-mark-inside-comment"),
    pytest.param("`<!--` Closes #7 `-->`", {7}, id="comment-mark-inside-span"),
    pytest.param(f"Closes\n{FENCE}#8", set(), id="sentence-split-by-fence"),
    pytest.param("Closes\n#7", {7}, id="sentence-over-one-line-break"),
])
def test_examples_never_swallow_or_leak_a_closing_line(body: str, tickets: set[int], newline: str) -> None:
    """同一份內文不管哪一種換行，都只算程式碼與註解外面的關票字樣。"""
    assert rule_monitors.body_closes(body.replace("\n", newline)) == tickets


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["LF", "CRLF"])
@pytest.mark.parametrize(("body", "warned"), [
    pytest.param(f"{FENCE}範例 `Closes #7`\nCloses #8", False, id="fence-inline"),
    pytest.param(f"{FENCE}Closes #7\n{FENCE}", True, id="two-fences"),
    pytest.param("```\nCloses #8\n```\nCloses #7", True, id="text-after-fence"),
])
def test_body_examples_do_not_move_the_reopen_light(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str, warned: bool, newline: str
) -> None:
    """從入口看：真的接手才到 2 次、亮警示；只在範例裡寫過的維持 1 次。"""
    code, page = run_page(monkeypatch, tmp_path / "page", [ticket()], three_pulls(body.replace("\n", newline)))
    assert code == CLEAN
    assert ("以上、踩到上限的有 1 張" in page, "過、沒踩到上限的有 1 張" in page) == (warned, not warned)


@pytest.mark.parametrize("changed", [
    pytest.param({"merged_at": "2000-01-01T00:00:00Z"}, id="merged-long-before-created"),
    pytest.param({"merged_at": minutes_ago(51)}, id="merged-a-minute-before-created"),
    pytest.param({"title": ""}, id="empty-title"),
    pytest.param({"title": "   "}, id="blank-title"),
    pytest.param({"title": "\u3000\t\r\n"}, id="wide-blank-title"),
    pytest.param({"html_url": "   "}, id="blank-link"),
    pytest.param({"html_url": "\t\n"}, id="tab-link"),
])
def test_an_impossible_pull_row_leaves_no_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, changed: dict[str, object]
) -> None:
    """還沒開就合併、標題或網址只有空白：離開碼 2、不產頁，不准變成「只重開 1 次」。"""
    *rest, first = three_pulls("Closes #7")
    assert run_page(monkeypatch, tmp_path / "good", [ticket()], [*rest, first])[0] == CLEAN
    assert run_page(monkeypatch, tmp_path / "bad", [ticket()], [*rest, first | changed]) == (TOOL_BROKEN, "")


def test_a_pull_merged_the_second_it_opened_is_accepted() -> None:
    """開、關、合併同一秒是合法的，不准一起擋掉。"""
    moment = minutes_ago(5)
    row = pull(10, "第一份（#7）", "", 5, 5) | {"created_at": moment, "closed_at": moment, "merged_at": moment}
    assert rule_monitors.read_pull(row).ref.state == rule_monitors.MERGED


@pytest.mark.parametrize("url", ["   ", "\t", "\u3000", "\r\n"], ids=["spaces", "tab", "wide-space", "line-break"])
@pytest.mark.parametrize("title", ["三支考卷減重", "一般的票"])
def test_a_ticket_with_a_blank_link_leaves_no_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str, title: str
) -> None:
    """網址只有空白：連不到票，離開碼 2、不產頁。標題不像追蹤票的也要驗。"""
    rows = [ticket(html_url=url, title=title)]
    assert run_page(monkeypatch, tmp_path / "page", rows, three_pulls("")) == (TOOL_BROKEN, "")
