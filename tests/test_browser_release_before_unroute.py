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
# 扣進名單的（lambda route: held.append(route) 或 held = _hold(page, pattern)），拿掉攔截之前要用 _release 整份放掉
# （_release(held)、_release(held[1:])、_let_go(..., held)、for route in held: 逐一放或斷；已放過的 _release 會略過）。只放 held[0]、held[1] 就拿掉，
# 後面又扣到的永遠回不來；一個都沒放更是（#1507 的選整面那題，整合批次一 shard-e 30 秒逾時）。
# 扣住不收的（lambda route: None）沒有名單可放，一律算沒放。比對以 route 與 unroute 的第一個引數原文為準（字串或變數名）。
HOLD = re.compile(r'\.route\(([^,]+?),\s*lambda \w+: (?:(\w+)\.append\(\w+\)|None)\)')
HELPER = re.compile(r'^\s*([\w, ]+?)(?:\s*:[^=]+)?\s*=\s*(.*\b_hold\(.*)$')   # held = _hold(...)；a, b = _hold(...), _hold(...)
UNROUTE = re.compile(r'\.unroute\(([^,)]+)')


def _released(name: str | None, text: str) -> bool:
    if name is None:
        return False
    whole = rf'_release\(\s*{name}\s*(\[\d+:\])?\s*\)|_let_go\([^)]*\b{name}\s*\)|\bfor \w+ in {name}\s*:'
    return re.search(whole, text) is not None


def _unreleased_unroutes(text: str) -> list[int]:
    lines = text.splitlines()
    found: set[int] = set()
    for function in ast.walk(ast.parse(text)):
        if not isinstance(function, ast.FunctionDef):
            continue
        holds: dict[str, tuple[str | None, int]] = {}
        for number in range(function.lineno - 1, function.end_lineno or function.lineno):
            line = lines[number]
            if match := HOLD.search(line):
                holds[match.group(1).strip()] = (match.group(2), number)
            elif match := HELPER.search(line):
                names = [name.strip() for name in match.group(1).split(",")]
                patterns = re.findall(r'\b_hold\(\w+,\s*([^,)]+)', match.group(2))
                holds.update({pattern.strip(): (name, number) for name, pattern in zip(names, patterns, strict=True)})
            elif (unroute := UNROUTE.search(line)) and unroute.group(1).strip() in holds:
                name, since = holds.pop(unroute.group(1).strip())
                if not _released(name, "\n".join(lines[since + 1:number])):
                    found.add(number + 1)
    return sorted(found)


def test_no_browser_test_unroutes_while_requests_are_still_held() -> None:
    found = {str(path.relative_to(TESTS)): hits for path in sorted(TESTS.rglob("*.py"))
             if path.resolve() != Path(__file__).resolve() and (hits := _unreleased_unroutes(path.read_text(encoding="utf-8")))}
    assert found == {}


def test_the_held_scan_wants_the_whole_list_released_before_unrouting() -> None:
    head = 'def test_x(page):\n    held = []\n    page.route("**/api/zone-limits", lambda route: held.append(route))\n    click()\n'
    none = head + '    page.unroute("**/api/zone-limits")\n'
    by_index = head + '    held[0].continue_()\n    assert len(held) == 1\n    page.unroute("**/api/zone-limits")\n'
    whole = head + '    _release(held)\n    page.unroute("**/api/zone-limits")\n'
    rest = head + '    held[0].continue_()\n    _release(held[1:])\n    page.unroute("**/api/zone-limits")\n'
    by_name = 'def test_x(page):\n    page.route(_HOLD, lambda route: held.append(route))\n    held[0].continue_()\n    page.unroute(_HOLD)\n'
    helper = 'def test_x(page):\n    plans: list[Route] = _hold(page, "**/api/plan")\n    plans[0].continue_()\n    page.unroute("**/api/plan")\n'
    dropped = 'def test_x(page):\n    page.route("**/plan", lambda route: None)\n    page.unroute("**/plan")\n'
    pair = ('def test_x(page):\n    resizes, plans = _hold(page, "**/api/zone-resize"), _hold(page, "**/api/plan")\n'
            '    _release(resizes[1:])\n    page.unroute("**/api/zone-resize")\n    page.unroute("**/api/plan")\n')
    loop = head + '    for route in held:\n        route.continue_()\n    page.unroute("**/api/zone-limits")\n'
    assert [_unreleased_unroutes(case) for case in (none, by_index, by_name, helper, dropped, pair)] == [[5], [7], [4], [4], [3], [5]]
    assert _unreleased_unroutes(whole) == _unreleased_unroutes(rest) == _unreleased_unroutes(loop) == []
