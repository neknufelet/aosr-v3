"""考卷開的頁攔截從頭開到尾（tests/engine/test_gui_browser.py 的 _open 掛一條永遠對不到的 route）。

最後一條 route 拿掉（``unroute``、``times=`` 用完）時，Playwright（瀏覽器自動化工具）會叫瀏覽器整個關掉攔截；
雲端那一版瀏覽器（Chromium 153）在那一刻剛發出的請求會永遠卡住，考卷等 30 秒逾時（#1510、#1491 兩題雲端紅）。
這一題掃 ``tests/``，三條：①``_open`` 在 ``goto`` 之前掛那一條；②沒有人拿掉它（``unroute_all``、``unroute(NEVER_MATCHES``）；
③不走 ``_open``、自己開頁（``new_page``／``new_context``／``flat_context``）的考卷函式不准拿掉 route，因為那種頁沒有那一條墊著。"""
from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
OPENER = TESTS / "engine" / "test_gui_browser.py"
OWN_PAGE = ("new_page", "new_context", "flat_context")


def _calls(node: ast.AST) -> list[ast.Call]:
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)]


def _name(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id if isinstance(call.func, ast.Name) else ""


def _drops_a_route(call: ast.Call) -> bool:
    """拿掉 route 的寫法：unroute、unroute_all，或帶 times= 的 route（用完自己拿掉）。"""
    name = _name(call)
    return name in ("unroute", "unroute_all") or (name == "route" and any(keyword.arg == "times" for keyword in call.keywords))


def _anchor_before_goto(text: str) -> bool:
    opener = next(node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.FunctionDef) and node.name == "_open")
    anchors = [call.lineno for call in _calls(opener) if _name(call) == "route" and call.args
               and isinstance(call.args[0], ast.Name) and call.args[0].id == "NEVER_MATCHES"]
    gotos = [call.lineno for call in _calls(opener) if _name(call) == "goto"]
    return bool(anchors and gotos) and min(anchors) < min(gotos)


def _is_anchor(argument: ast.expr) -> bool:
    """那一條的名字，或照抄它的字串。"""
    return (isinstance(argument, ast.Name) and argument.id == "NEVER_MATCHES") or (
        isinstance(argument, ast.Constant) and argument.value == "**/__aosr_keep_intercepting__")


def _anchor_dropped(text: str) -> list[int]:
    return [call.lineno for call in _calls(ast.parse(text)) if _name(call) == "unroute_all" or (
        _name(call) == "unroute" and call.args and _is_anchor(call.args[0]))]


def _own_pages_dropping_routes(text: str) -> list[int]:
    """自己開頁的函式裡拿掉 route 的那幾行；呼叫同一檔裡會拿掉 route 的小工具也算（拿掉寫在小工具裡一樣會卡）。"""
    functions = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.FunctionDef)]
    droppers = {node.name for node in functions if any(_drops_a_route(call) for call in _calls(node))}
    found = []
    for node in functions:
        calls = _calls(node)
        if node.name != "_open" and any(_name(call) in OWN_PAGE for call in calls):
            found += [call.lineno for call in calls if _drops_a_route(call) or _name(call) in droppers]
    return sorted(set(found))


def test_open_keeps_interception_on_from_before_the_first_navigation() -> None:
    assert _anchor_before_goto(OPENER.read_text(encoding="utf-8"))


def test_nothing_drops_the_anchor_and_pages_without_it_never_drop_routes() -> None:
    files = sorted(path for path in TESTS.rglob("*.py") if path.resolve() != Path(__file__).resolve())
    dropped = {str(path.relative_to(TESTS)): hits for path in files if (hits := _anchor_dropped(path.read_text(encoding="utf-8")))}
    bare = {str(path.relative_to(TESTS)): hits for path in files if (hits := _own_pages_dropping_routes(path.read_text(encoding="utf-8")))}
    assert (dropped, bare) == ({}, {})


def test_the_scans_catch_the_bad_shapes_and_let_the_good_ones_pass() -> None:
    good_open = 'def _open(page):\n    page.route(NEVER_MATCHES, f)\n    page.goto(url)\n'
    late_open = 'def _open(page):\n    page.goto(url)\n    page.route(NEVER_MATCHES, f)\n'
    no_anchor = 'def _open(page):\n    page.goto(url)\n'
    assert _anchor_before_goto(good_open) and not _anchor_before_goto(late_open) and not _anchor_before_goto(no_anchor)
    assert _anchor_dropped('page.unroute_all()\npage.unroute(NEVER_MATCHES)\npage.unroute("**/x")\n'
                           'page.unroute("**/__aosr_keep_intercepting__")\n') == [1, 2, 4]
    own = ('def test_a(browser):\n    page = browser.new_page()\n    page.route("**/a", f, times=1)\n    page.unroute("**/a")\n'
           'def test_b(browser):\n    with _open(browser, url) as watched:\n        watched.page.unroute("**/a")\n'
           'def test_c(browser):\n    page = browser.new_page()\n    page.route("**/a", f)\n')
    assert _own_pages_dropping_routes(own) == [3, 4]
    helper = ('def _let_go(page):\n    page.unroute("**/a")\n'
              'def test_d(browser):\n    page = browser.new_page()\n    _let_go(page)\n')
    assert _own_pages_dropping_routes(helper) == [5]
