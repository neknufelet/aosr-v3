"""#1307：瀏覽器考卷扣住請求之後，要先放行、再解除攔截。

反過來寫（``page.unroute(...)`` 之後才 ``_release(...)``／``route.continue_()``）時，同一個請求會被處理兩次：
第二次報「already handled」被吞掉，Playwright（瀏覽器自動化工具）裡等它的工作卻沒收尾，之後被回收時替已關掉的分頁
送訊息，考卷工人的連線分派器當掉，收尾關分頁就永遠等——雲端整片卡到 30 分鐘被砍。本機同一題排 48 次：修前 6 份卡 5 份、修後 0 份。
這一題掃 ``tests/`` 底下每一支 .py：``page.unroute(`` 那一行之後三行內不准出現放行。"""
from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS = Path(__file__).resolve().parent
RELEASE = re.compile(r"\b_release\(|\.continue_\(")  # _let_go 自己就是先放行再解除
WINDOW = 3


def _late_releases(text: str) -> list[int]:
    lines = text.splitlines()
    return [number + 1 for number, line in enumerate(lines)
            if "page.unroute(" in line and any(RELEASE.search(after) for after in lines[number + 1:number + 1 + WINDOW])]


def test_no_browser_test_releases_held_requests_after_unrouting() -> None:
    found = {str(path.relative_to(TESTS)): hits for path in sorted(TESTS.rglob("*.py"))
             if path.resolve() != Path(__file__).resolve() and (hits := _late_releases(path.read_text(encoding="utf-8")))}
    assert found == {}


def test_the_scan_catches_the_old_order_and_lets_the_new_one_pass() -> None:
    old = 'page.unroute("**/api/zone-limits")\n_release(held)\n'
    new = '_release(held)\npage.unroute("**/api/zone-limits")\n'
    loop = 'page.unroute("**/x")\nfor route in held:\n    route.continue_()\n'
    assert _late_releases(old) == [1] and _late_releases(loop) == [1] and _late_releases(new) == []


# #1526 之後攔截一直開著（test_gui_browser._open），拿掉 route 不會再順手放行還扣著的請求：
# 扣進名單的，拿掉攔截之前要整份放掉（_release(held)、_let_go(..., held)，或先放第一個再 _release(held[1:])）。
# 只放 held[0] 就拿掉，後面又扣到的永遠回不來；一個都沒放就拿掉，更是（#1507 的選整面那題，整合批次一 shard-e 30 秒逾時）。
HOLD = re.compile(r'\.route\("([^"]+)",\s*lambda route: (\w+)\.append\(route\)\)')


def _unreleased_unroutes(text: str) -> list[int]:
    lines = text.splitlines()
    found: list[int] = []
    for function in ast.walk(ast.parse(text)):
        if not isinstance(function, ast.FunctionDef):
            continue
        body = range(function.lineno - 1, function.end_lineno or function.lineno)
        holds: dict[str, tuple[str, int]] = {}
        for number in body:
            line = lines[number]
            if match := HOLD.search(line):
                holds[match.group(1)] = (match.group(2), number)
            elif (unroute := re.search(r'page\.unroute\("([^"]+)"', line)) and unroute.group(1) in holds:
                name, since = holds.pop(unroute.group(1))
                between = "\n".join(lines[since + 1:number])
                if not re.search(rf'\b{name}\b(?!\[)|\b{name}\[1:\]', between):
                    found.append(number + 1)
    return found


def test_no_browser_test_unroutes_while_requests_are_still_held() -> None:
    found = {str(path.relative_to(TESTS)): hits for path in sorted(TESTS.rglob("*.py"))
             if path.resolve() != Path(__file__).resolve() and (hits := _unreleased_unroutes(path.read_text(encoding="utf-8")))}
    assert found == {}


def test_the_held_scan_wants_the_whole_list_released_before_unrouting() -> None:
    head = 'def test_x(page):\n    held = []\n    page.route("**/api/zone-limits", lambda route: held.append(route))\n    click()\n'
    none = head + '    page.unroute("**/api/zone-limits")\n'
    first_only = head + '    held[0].continue_()\n    page.unroute("**/api/zone-limits")\n'
    whole = head + '    _release(held)\n    page.unroute("**/api/zone-limits")\n'
    rest = head + '    held[0].continue_()\n    _release(held[1:])\n    page.unroute("**/api/zone-limits")\n'
    assert _unreleased_unroutes(none) == [5] and _unreleased_unroutes(first_only) == [6]
    assert _unreleased_unroutes(whole) == [] and _unreleased_unroutes(rest) == []
