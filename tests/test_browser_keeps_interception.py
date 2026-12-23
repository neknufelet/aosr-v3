"""考卷開的頁攔截從頭開到尾（tests/engine/test_gui_browser.py 的 _open 掛一條永遠對不到的 route）。

最後一條 route 拿掉（``unroute``、``times=`` 用完）時，Playwright（瀏覽器自動化工具）會叫瀏覽器整個關掉攔截；
雲端那一版瀏覽器（Chromium 153）在那一刻剛發出的請求會永遠卡住，考卷等 30 秒逾時（#1510、#1491 兩題雲端紅）。
這一題掃 ``tests/``，三條：①``_open`` 在 ``goto`` 之前掛那一條；②沒有人拿掉它（``unroute_all``、``unroute(NEVER_MATCHES``）；
③不走 ``_open``、自己開頁（``new_page``／``new_context``／``flat_context``）的考卷函式不准拿掉 route，因為那種頁沒有那一條墊著；
經小工具開頁的也算（#2128：同一檔的 ``_page`` 開頁、考題自己用 ``times=1``，雲端紅過）。小工具在 ``goto`` 之前自己掛了那一條就放過。
哪一支小工具照「這一檔定義的、或從哪一檔匯入的」認，不照名字：樹裡有另一支也叫 ``_open``、自己開頁沒掛那一條的。
看不到的：頁經 pytest 夾具交給考題（考題自己沒呼叫開頁的小工具）；拿掉 route 的小工具住在別的檔。"""
from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
OPENER = TESTS / "engine" / "test_gui_browser.py"
OWN_PAGE = ("new_page", "new_context", "flat_context")
Function = tuple[str, str]  # 哪一檔（模組名）、哪一支
ANCHORED_OPENER: Function = ("tests.engine.test_gui_browser", "_open")  # 只有這一支 _open 掛了那一條（第①條守著）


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


def _functions(tree: ast.AST) -> list[ast.FunctionDef]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


def _anchored(calls: list[ast.Call]) -> bool:
    """一支函式的這些呼叫裡，``goto`` 之前掛了那一條（沒有 ``goto`` 就是有沒有掛）。"""
    anchors = [call.lineno for call in calls if _name(call) == "route" and call.args and _is_anchor(call.args[0])]
    gotos = [call.lineno for call in calls if _name(call) == "goto"]
    return bool(anchors) and (not gotos or min(anchors) < min(gotos))


def _origins(tree: ast.AST, module: str) -> dict[str, Function]:
    """這一檔裡每個叫得到的函式名是哪一檔的哪一支：這一檔定義的，或 ``from 某檔 import 某支 as 別名``。"""
    found = {alias.asname or alias.name: (node.module or "", alias.name)
             for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    return found | {node.name: (module, node.name) for node in _functions(tree)}


def _origin(call: ast.Call, origins: dict[str, Function]) -> Function | None:
    """這一個呼叫叫的是哪一檔的哪一支；``模組.小工具(...)`` 照模組是從哪裡匯入的認。認不出來是 None。"""
    if isinstance(call.func, ast.Name):
        return origins.get(call.func.id)
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id in origins:
        package, name = origins[call.func.value.id]
        return f"{package}.{name}", call.func.attr
    return None


def _bare_openers(texts: dict[str, str]) -> set[Function]:
    """整棵樹裡開了頁、卻沒掛那一條的小工具（模組名、函式名）；叫了這種小工具、自己也沒掛的也是。``texts`` 是模組名對內容。"""
    asked: dict[Function, set[Function | None]] = {}
    bare, passed_on = set[Function](), dict[Function, Function]()
    for module, text in texts.items():
        tree = ast.parse(text)
        origins = _origins(tree, module)
        passed_on |= {(module, name): origin for name, origin in origins.items() if origin != (module, name)}
        for node in _functions(tree):
            calls = _calls(node)
            if _anchored(calls):
                continue
            asked.setdefault((module, node.name), set()).update(_origin(call, origins) for call in calls)
            if any(_name(call) in OWN_PAGE for call in calls):
                bare.add((module, node.name))
    while more := ({one for one, others in asked.items() if others & bare} | {one for one, origin in passed_on.items() if origin in bare}) - bare:
        bare |= more
    return bare


def _own_pages_dropping_routes(text: str, module: str = "", bare: set[Function] | None = None) -> list[int]:
    """自己開頁、或經沒掛那一條的小工具（``bare``，沒給就只看這一檔的）開頁的函式裡拿掉 route 的那幾行；
    呼叫同一檔裡會拿掉 route 的小工具也算（拿掉寫在小工具裡一樣會卡）。"""
    if "unroute" not in text and "times" not in text:
        return []  # 沒有一種拿掉的寫法（見 _drops_a_route），不必剖
    tree = ast.parse(text)
    functions, origins = _functions(tree), _origins(tree, module)
    openers = _bare_openers({module: text}) if bare is None else bare
    droppers = {node.name for node in functions if any(_drops_a_route(call) for call in _calls(node))}
    found = []
    for node in functions:
        calls = _calls(node)
        own = (module, node.name) != ANCHORED_OPENER and any(_name(call) in OWN_PAGE for call in calls)
        if own or any(_origin(call, origins) in openers for call in calls):
            found += [call.lineno for call in calls if _drops_a_route(call) or _name(call) in droppers]
    return sorted(set(found))


def test_open_keeps_interception_on_from_before_the_first_navigation() -> None:
    assert _anchor_before_goto(OPENER.read_text(encoding="utf-8"))


def test_nothing_drops_the_anchor_and_pages_without_it_never_drop_routes() -> None:
    files = sorted(path for path in TESTS.rglob("*.py") if path.resolve() != Path(__file__).resolve())
    dropped = {str(path.relative_to(TESTS)): hits for path in files if (hits := _anchor_dropped(path.read_text(encoding="utf-8")))}
    texts = {".".join(path.relative_to(TESTS.parent).with_suffix("").parts): path.read_text(encoding="utf-8") for path in files}
    openers = _bare_openers(texts)
    # 量錯了會變成「查了 0 支、0 個違規」：掃得到樹裡現有那幾支沒掛那一條的，也認得 _open 有掛。
    assert {("tests.engine._zone_view", "flat_context"), ("tests.engine.test_gui_corner_zoning_2026_browser", "_corner_page"),
            ("tests.engine.test_gui_result_stage_marks_browser", "_open")} <= openers and ANCHORED_OPENER not in openers
    bare = {module: hits for module, text in texts.items() if (hits := _own_pages_dropping_routes(text, module, openers))}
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


_R1_SHAPE = """from tests.engine._zone_view import flat_context
@contextmanager
def _page(browser):
    page = flat_context(browser, 1440, 900).new_page()
    page.goto(url)
    yield page
def test_a(browser):
    with _page(browser) as page:
        page.route("**/a", f, times=1)
        page.unroute("**/b")
"""


def test_a_page_opened_through_a_helper_is_followed_to_where_the_helper_comes_from() -> None:
    """經小工具開頁（#2128）：沒掛那一條的抓、``goto`` 之前掛了的放過；同名的小工具照從哪一檔來的分。"""
    anchored = _R1_SHAPE.replace("    page.goto(url)", "    page.route(NEVER_MATCHES, f)\n    page.goto(url)")
    late = _R1_SHAPE.replace("    page.goto(url)", "    page.goto(url)\n    page.route(NEVER_MATCHES, f)")
    assert _own_pages_dropping_routes(_R1_SHAPE) == [9, 10]
    assert _own_pages_dropping_routes(anchored) == []
    assert _own_pages_dropping_routes(late) == [10, 11]
    opener = "tests.engine.test_gui_browser"
    good = "def _open(browser):\n    page = browser.new_context().new_page()\n    page.route(NEVER_MATCHES, f)\n    page.goto(url)\n"
    bad = "def _open(browser):\n    page = browser.new_page()\n    page.goto(url)\n    return page\n"
    asks = "def test_b(browser):\n    page = _open(browser)\n    page.route('**/a', f, times=1)\n"
    texts = {opener: good, "tests.engine.test_marks": bad + asks,
             "tests.engine.test_from_good": f"from {opener} import _open\n" + asks,
             "tests.engine.test_from_bad": "from tests.engine.test_marks import _open\n" + asks,
             "tests.engine.test_alias": "from tests.engine.test_marks import _open as shown\n" + asks.replace("_open(", "shown("),
             "tests.engine.test_passed_on": "from tests.engine.test_alias import shown\n" + asks.replace("_open(", "shown("),
             "tests.engine.test_module": "from tests.engine import test_marks as marks\n" + asks.replace("_open(", "marks._open("),
             "tests.engine.test_wrapped": "from tests.engine.test_marks import _open\ndef _room(browser):\n    return _open(browser)\n"
                                          + asks.replace("_open(", "_room("),
             "tests.engine.test_only_the_name": "def _page(folder):\n    return folder\n" + asks.replace("_open(", "_page(")}
    openers = _bare_openers(texts)
    found = {module.rsplit(".", 1)[-1]: hits for module, text in texts.items() if (hits := _own_pages_dropping_routes(text, module, openers))}
    assert found == {"test_marks": [7], "test_from_bad": [4], "test_alias": [4], "test_passed_on": [4], "test_module": [4], "test_wrapped": [6]}
