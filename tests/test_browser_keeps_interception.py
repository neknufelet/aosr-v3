"""考卷開的頁攔截從頭開到尾（tests/engine/_gui_browser_base.py 的 _open 掛一條永遠對不到的 route；test_gui_browser 照原名再匯出，#2234）。

最後一條 route 拿掉（``unroute``、``times=`` 用完）時，Playwright（瀏覽器自動化工具）會叫瀏覽器整個關掉攔截；
雲端那一版瀏覽器（Chromium 153）在那一刻剛發出的請求會永遠卡住，考卷等 30 秒逾時（#1510、#1491 兩題雲端紅）。
這一題掃 ``tests/``，三條：①``_open`` 在 ``goto`` 之前掛那一條；②沒有人拿掉它（``unroute_all``、``unroute(NEVER_MATCHES``，
換模組別名、名稱別名、先存進變數或在引數裡邊存邊傳、從別檔轉手、全形寫法都認得）；
③不走 ``_open``、自己開頁（``new_page``／``new_context``／``flat_context``）的考卷函式不准拿掉 route，因為那種頁沒有那一條墊著；
經小工具開頁的也算（#2128：同一檔的 ``_page`` 開頁、考題自己用 ``times=1``，雲端紅過）。小工具在 ``goto`` 之前自己掛了那一條就放過。
哪一支小工具照「這一檔定義的、或從哪一檔匯入的」認，名字照 Python 的作用域找，不只看叫什麼：樹裡有另一支也叫 ``_open``、自己開頁沒掛那一條的。
看不到的：頁經 pytest 夾具交給考題（考題自己沒呼叫開頁的小工具）；拿掉 route 的小工具住在別的檔；小工具先存進變數、或當成物件的方法再叫；
那一條當參數、迴圈變數、物件屬性或容器裡的一格傳過去再拿掉，用條件式（``甲 if 乙 else 丙``、``甲 or 乙``）挑出來，
或用加號、格式字串現拼；照抄的字串拆成幾段或用跳脫字元寫、又先存進變數（直接給的抓得到）；``unroute`` 本身先存進變數再叫。"""
from __future__ import annotations

import ast
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

TESTS = Path(__file__).resolve().parent
OPENER = TESTS / "engine" / "_gui_browser_base.py"
OWN_PAGE = ("new_page", "new_context", "flat_context")
ANCHORED_OPENER = "tests.engine._gui_browser_base._open"  # 這一支 _open 掛了那一條（第①條守著）
REEXPORTED_OPENER = "tests.engine.test_gui_browser._open"  # 舊考卷匯入的名字：同一支，從考卷檔再匯出
Def = ast.FunctionDef | ast.AsyncFunctionDef
Stored = ast.Assign | ast.AnnAssign | ast.NamedExpr
Names = dict[str, set[str]]  # 一個作用域裡，名字對它是哪一檔的哪一支（全名；同一個名字綁了好幾次就全收）


def _mentions(text: str, words: Iterable[str]) -> bool:
    """字裡有沒有其中一個：沒有就不必剖。Python 認名字前先把全形、連字轉成一般寫法，這裡跟著轉；剖的時候照用原文。"""
    said = unicodedata.normalize("NFKC", text)
    return any(word in said for word in words)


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


def _anchored(calls: list[ast.Call]) -> bool:
    """一支函式的這些呼叫裡，``goto`` 之前掛了那一條（沒有 ``goto`` 就是有沒有掛）。"""
    anchors = [call.lineno for call in calls if _name(call) == "route" and call.args and _is_anchor(call.args[0])]
    gotos = [call.lineno for call in calls if _name(call) == "goto"]
    return bool(anchors) and (not gotos or min(anchors) < min(gotos))


def _own_scope(scope: ast.Module | ast.ClassDef | Def) -> list[ast.AST]:
    """這一層作用域自己的節點：碰到裡面的函式或類別只收它本身與它的裝飾器、預設值（那些在外層算），不進它的內容。"""
    found, waiting = list[ast.AST](), list[ast.AST](scope.body)
    while waiting:
        node = waiting.pop()
        found.append(node)
        if isinstance(node, ast.ClassDef):
            waiting += [*node.decorator_list, *node.bases, *node.keywords]
        elif isinstance(node, Def):
            waiting += [*node.decorator_list, node.args]
        else:
            waiting += ast.iter_child_nodes(node)
    return found


def _bound(nodes: list[ast.AST], module: str, path: str) -> Names:
    """這一層綁了哪些名字：這裡定義的、``from 某檔 import 某支 as 別名``、``import 某檔 as 別名``（沒有別名時綁的是最前面那一段）。"""
    found: Names = {}
    for node in nodes:
        if isinstance(node, Def | ast.ClassDef):
            found.setdefault(node.name, set()).add(f"{path}.{node.name}")
        elif isinstance(node, ast.ImportFrom):
            above = module.split(".")[:-node.level] if node.level else []
            for alias in node.names:
                found.setdefault(alias.asname or alias.name, set()).add(".".join([*above, *filter(None, [node.module]), alias.name]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                first = alias.name.split(".")[0]
                found.setdefault(alias.asname or first, set()).add(alias.name if alias.asname else first)
    return found


def _spelled(names: set[str]) -> set[str]:
    """全名加上從下層資料夾起算的寫法：pytest 把 ``tests/`` 與考卷所在的資料夾也放進搜尋路徑，``engine.某檔.某支`` 是同一支。"""
    return names | {name.split(".", skip)[-1] for name in names for skip in range(1, name.count("."))}


def _called(func: ast.expr, names: Names) -> set[str]:
    """叫的是哪一檔的哪一支（全名）；``模組.小工具``、``套件.模組.小工具`` 一路接下去。認不出來是空的。"""
    rest = ""
    while isinstance(func, ast.Attribute):
        rest = f".{func.attr}{rest}"
        func = func.value
    return {origin + rest for origin in names.get(func.id, set())} if isinstance(func, ast.Name) else set()


@dataclass
class _Read:
    """讀完一檔：每支函式（全名）、每個呼叫照它所在的作用域叫的是哪一支、每個呼叫與存變數那一刻看得到的名字、
    這一檔最外層綁的名字（別檔可以從這裡再匯入）。"""

    functions: list[tuple[str, Def]] = field(default_factory=list)
    calls: dict[ast.Call, set[str]] = field(default_factory=dict)
    seen: dict[ast.Call | Stored, Names] = field(default_factory=dict)
    top: Names = field(default_factory=dict)


def _read(text: str, module: str) -> _Read:
    """照 Python 的規則找名字：先找自己這一層，沒有才往外；別的函式裡綁的看不到，類別裡綁的它的方法也看不到。"""
    read = _Read()

    def enter(scope: ast.Module | ast.ClassDef | Def, path: str, outside: Names) -> Names:
        nodes = _own_scope(scope)
        own = _bound(nodes, module, path)
        names = outside | own
        for node in nodes:
            if isinstance(node, ast.Call | Stored):
                read.seen[node] = names
            if isinstance(node, ast.Call):
                read.calls[node] = _called(node.func, names)
            elif isinstance(node, Def | ast.ClassDef):
                if isinstance(node, Def):
                    read.functions.append((f"{path}.{node.name}", node))
                enter(node, f"{path}.{node.name}", outside if isinstance(scope, ast.ClassDef) else names)
        return own

    read.top = enter(ast.parse(text), module, {})
    return read


def _means_anchor(value: ast.expr | None, module: str, names: Names, aliases: set[str]) -> bool:
    """這個值就是那一條：原名、照抄的字串、``底座.NEVER_MATCHES``，或匯入時換了名字、存進別的變數的（``aliases``，全名）。"""
    if value is None:
        return False
    if isinstance(value, ast.NamedExpr):  # 邊存邊傳：傳出去的就是右邊那個值
        return _means_anchor(value.value, module, names, aliases)
    if _is_anchor(value) or (isinstance(value, ast.Attribute) and value.attr == "NEVER_MATCHES"):
        return True
    origins = _called(value, names) | ({f"{module}.{value.id}"} if isinstance(value, ast.Name) else set())
    return any(origin.endswith(".NEVER_MATCHES") for origin in origins) or bool(origins & _spelled(aliases))


def _anchor_aliases(texts: dict[str, str]) -> set[str]:
    """那一條在整棵樹裡的別名（全名）：存進變數的（不分作用域，同一檔同名就算）、換名字匯入的，一路追到沒有新的。"""
    aliases = set[str]()
    while True:
        words = {"NEVER_MATCHES", "__aosr_keep_intercepting__", *(name.rsplit(".", 1)[-1] for name in aliases)}
        more = set[str]()
        for module, text in texts.items():
            if not _mentions(text, words):
                continue
            read = _read(text, module)
            more |= {f"{module}.{name}" for name, origins in read.top.items()
                     if any(origin.endswith(".NEVER_MATCHES") for origin in origins) or origins & _spelled(aliases)}
            for node, names in read.seen.items():
                if isinstance(node, Stored) and _means_anchor(node.value, module, names, aliases):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    more |= {f"{module}.{target.id}" for target in targets if isinstance(target, ast.Name)}
        if more <= aliases:
            return aliases
        aliases |= more


def _anchor_dropped(text: str, module: str = "", aliases: set[str] | None = None) -> list[int]:
    """拿掉那一條的那幾行。``aliases`` 是整棵樹的別名（沒給就只看這一檔的）。"""
    if not _mentions(text, ["unroute"]):
        return []
    known = _anchor_aliases({module: text}) if aliases is None else aliases
    found = []
    for call, names in _read(text, module).seen.items():
        if isinstance(call, ast.Call) and _name(call) in ("unroute", "unroute_all"):
            said = [*call.args[:1], *(keyword.value for keyword in call.keywords if keyword.arg == "url")]
            if _name(call) == "unroute_all" or any(_means_anchor(value, module, names, known) for value in said):
                found.append(call.lineno)
    return sorted(found)


def _bare_openers(texts: dict[str, str]) -> set[str]:
    """整棵樹裡開了頁、卻沒掛那一條的小工具（全名）；叫了這種小工具、自己也沒掛的也是。``texts`` 是模組名對內容。"""
    asked: Names = {}
    bare = set[str]()
    for module, text in texts.items():
        read = _read(text, module)
        for name, origins in read.top.items():  # 從這一檔再匯入的，等於匯入原來那一支
            asked.setdefault(f"{module}.{name}", set()).update(origins - {f"{module}.{name}"})
        for path, node in read.functions:
            calls = _calls(node)
            if _anchored(calls):
                continue
            asked.setdefault(path, set()).update(*(read.calls[call] for call in calls))
            if any(_name(call) in OWN_PAGE for call in calls):
                bare.add(path)
    while more := {one for one, others in asked.items() if others & _spelled(bare)} - bare:
        bare |= more
    return bare


def _own_pages_dropping_routes(text: str, module: str = "", bare: set[str] | None = None) -> list[int]:
    """自己開頁、或經沒掛那一條的小工具（``bare``，沒給就只看這一檔的）開頁的函式裡拿掉 route 的那幾行；
    呼叫同一檔裡會拿掉 route 的小工具也算（拿掉寫在小工具裡一樣會卡）。"""
    if not _mentions(text, ["unroute", "times"]):
        return []  # 沒有一種拿掉的寫法（見 _drops_a_route），不必剖
    read = _read(text, module)
    openers = _spelled(_bare_openers({module: text}) if bare is None else bare)
    droppers = {node.name for _, node in read.functions if any(_drops_a_route(call) for call in _calls(node))}
    found = []
    for path, node in read.functions:
        calls = _calls(node)
        own = path != ANCHORED_OPENER and any(_name(call) in OWN_PAGE for call in calls)
        if own or any(read.calls[call] & openers for call in calls):
            found += [call.lineno for call in calls if _drops_a_route(call) or _name(call) in droppers]
    return sorted(set(found))


def test_open_keeps_interception_on_from_before_the_first_navigation() -> None:
    assert _anchor_before_goto(OPENER.read_text(encoding="utf-8"))


def test_nothing_drops_the_anchor_and_pages_without_it_never_drop_routes() -> None:
    files = sorted(path for path in TESTS.rglob("*.py") if path.resolve() != Path(__file__).resolve())
    texts = {".".join(path.relative_to(TESTS.parent).with_suffix("").parts): path.read_text(encoding="utf-8") for path in files}
    aliases = _anchor_aliases(texts)
    dropped = {module: hits for module, text in texts.items() if (hits := _anchor_dropped(text, module, aliases))}
    openers = _bare_openers(texts)
    # 量錯了會變成「查了 0 支、0 個違規」：掃得到樹裡現有那幾支沒掛那一條的，也認得 _open 有掛。
    assert {"tests.engine._zone_view.flat_context", "tests.engine.test_gui_corner_zoning_2026_browser._corner_page",
            "tests.engine.test_gui_result_stage_marks_browser._open"} <= openers
    assert not {ANCHORED_OPENER, REEXPORTED_OPENER} & openers
    assert {"tests.engine._gui_browser_base.NEVER_MATCHES", "tests.engine.test_gui_browser.NEVER_MATCHES"} <= aliases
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


def test_the_anchor_is_recognised_under_any_name() -> None:
    """拿掉那一條時換個叫法（#2234 審查）：底座或舊入口的模組別名、名稱別名、短模組名、先存進變數、用關鍵字給。"""
    base, kept, name = "tests.engine._gui_browser_base", "tests.engine.test_gui_browser", "NEVER_MATCHES"

    def dropped(first: str, said: str, local: str = "pass") -> list[str]:
        """抓到的那幾行原文。"""
        code = f"{first}\ndef test_drop(page):\n    {local}\n    page.unroute({said})\n    page.unroute('**/api/foo')\n"
        return [code.splitlines()[line - 1].strip() for line in _anchor_dropped(code)]

    caught = {(first, said, local): dropped(first, said, local) for first, said, local in (
        ("from tests.engine import _gui_browser_base as view", f"view.{name}", "pass"),
        (f"import {base} as view", f"view.{name}", "pass"),
        (f"import {base}", f"{base}.{name}", "pass"),
        ("from tests.engine import test_gui_browser", f"test_gui_browser.{name}", "pass"),
        (f"import {kept} as page_tests", f"page_tests.{name}", "pass"),
        ("from tests import engine", f"engine._gui_browser_base.{name}", "pass"),
        ("from engine import _gui_browser_base as view", f"view.{name}", "pass"),
        (f"from {base} import {name} as alias", "alias", "pass"),
        (f"from {kept} import {name} as alias", "alias, None", "pass"),
        (f"from ._gui_browser_base import {name} as alias", "url=alias", "pass"),
        ("", "alias", f"from {base} import {name} as alias"),
        ("from tests.engine import _gui_browser_base as view", "kept", f"kept = view.{name}"),
        ("", f"given.{name}", "given = page.context"),  # 認不出 given 是哪一檔也抓
        ('KEPT: str = "**/__aosr_keep_intercepting__"', "again", "again = KEPT"),
    )}
    assert caught == {case: [f"page.unroute({case[1]})"] for case in caught}
    let_go = [dropped("from tests.engine import _gui_browser_base as view", "view.OTHER"), dropped(f"from {base} import _open as alias", "alias"),
              dropped(f"from {base} import {name} as alias", "rooms", "rooms = '**/api/rooms'")]
    assert let_go == [[], [], []]


def test_an_anchor_stored_inside_the_call_itself_is_seen() -> None:
    """在 ``unroute`` 的引數裡邊存邊傳（``:=``），一層或好幾層、用位置或用關鍵字給，都是拿掉那一條；存別的東西不算。"""
    first = "from tests.engine import _gui_browser_base as view\nfrom tests.engine._gui_browser_base import NEVER_MATCHES as alias\n"
    said = ("url=(kept := view.NEVER_MATCHES)", "(kept := NEVER_MATCHES)", "(outer := (inner := view.NEVER_MATCHES))", "url=(outer := (inner := alias))",
            "(kept := '**/__aosr_keep_intercepting__'), None", "(rooms := '**/api/rooms')", "url=(outer := (inner := view.OTHER))")
    code = first + "def test_drop(page):\n" + "".join(f"    page.unroute({one})\n" for one in said)
    assert _anchor_dropped(code) == [4, 5, 6, 7, 8]
    stored = first + "def test_drop(page):\n    outer = (inner := alias)\n    page.unroute(outer)\n    page.unroute(inner)\n"
    assert _anchor_dropped(stored) == [5, 6]


def _wide(word: str) -> str:
    """同一個名字的全形寫法：Python 讀名字前會轉回一般寫法，跑起來是同一個東西。"""
    return "".join(chr(ord(letter) + 0xFEE0) if letter.isalpha() else letter for letter in word)


def test_full_width_spellings_are_the_same_names() -> None:
    """三處「字裡沒有就不必剖」的預篩都要先轉寫法再找，不然整檔被略過。"""
    name, unroute, times = _wide("NEVER_MATCHES"), _wide("unroute"), _wide("times")
    imported = f"from tests.engine._gui_browser_base import {name} as keep\ndef apply(page):\n    alias = keep\n    page.unroute(url=alias)\n"
    called = f"def apply(page):\n    page.{unroute}(NEVER_MATCHES)\n    page.{unroute}_all()\n    page.{unroute}('**/a')\n"
    assert (_anchor_dropped(imported), _anchor_dropped(called)) == ([4], [2, 3])
    handed = {"tests.engine._kept": f"from tests.engine._gui_browser_base import {name} as {_wide('KEPT')}\n",
              "tests.engine.test_one": "from tests.engine._kept import KEPT as gone\ndef apply(page):\n    page.unroute(gone)\n"}
    assert _anchor_dropped(handed["tests.engine.test_one"], "tests.engine.test_one", _anchor_aliases(handed)) == [3]
    own = "def test_a(browser):\n    page = browser.new_page()\n    page.{}\n"
    assert [_own_pages_dropping_routes(own.format(drop)) for drop in (f"route('**/a', f, {times}=1)", f"{unroute}('**/a')", "route('**/a', f)")] == [[3], [3], []]


def test_names_handed_on_by_another_file_are_followed() -> None:
    """那一條經輔助檔換名字轉手（存變數、再匯出、短模組名）；沒掛那一條的開頁小工具用短模組名叫，也是同一支。"""
    drop = "def test_drop(page):\n    page.unroute(gone)\n"
    texts = {"tests.engine._kept": "from tests.engine._gui_browser_base import NEVER_MATCHES\nKEPT = NEVER_MATCHES\n",
             "tests.engine._again": "from tests.engine._kept import KEPT as MINE\n",
             "tests.engine.test_one": "from tests.engine._again import MINE as gone\n" + drop,
             "tests.engine.test_two": "from engine._kept import KEPT as gone\n" + drop,
             "tests.engine.test_three": "from tests.engine._kept import OTHER as gone\n" + drop}
    aliases = _anchor_aliases(texts)
    assert {module: _anchor_dropped(text, module, aliases) for module, text in texts.items() if "unroute" in text} == {
        "tests.engine.test_one": [3], "tests.engine.test_two": [3], "tests.engine.test_three": []}
    opened = {"tests.engine._rooms": "def show(browser):\n    return browser.new_page()\n",
              "tests.engine._through": "from engine._rooms import show\n",
              "tests.engine.test_four": "from engine import _through\ndef test_d(browser):\n    _through.show(browser).unroute('**/a')\n"}
    assert _own_pages_dropping_routes(opened["tests.engine.test_four"], "tests.engine.test_four", _bare_openers(opened)) == [3]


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
    opener, kept = "tests.engine._gui_browser_base", "tests.engine.test_gui_browser"
    good = "def _open(browser):\n    page = browser.new_context().new_page()\n    page.route(NEVER_MATCHES, f)\n    page.goto(url)\n"
    bad = "def _open(browser):\n    page = browser.new_page()\n    page.goto(url)\n    return page\n"
    asks = "def test_b(browser):\n    page = _open(browser)\n    page.route('**/a', f, times=1)\n"
    texts = {opener: good, kept: f"from {opener} import _open as _open\n", "tests.engine.test_marks": bad + asks,
             "tests.engine.test_from_good": f"from {opener} import _open\n" + asks,
             "tests.engine.test_from_kept": f"from {kept} import _open\n" + asks,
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
    # 底座那一支要是沒掛，直接拿的與從考卷檔再匯出拿的都要抓到：放過不是因為認不得。
    unanchored = _bare_openers(texts | {opener: good.replace("    page.route(NEVER_MATCHES, f)\n", "")})
    assert {module.rsplit(".", 1)[-1] for module, text in texts.items() if _own_pages_dropping_routes(text, module, unanchored)
            } == found.keys() | {"test_from_good", "test_from_kept"}


def test_where_a_helper_comes_from_follows_python_names_and_scopes() -> None:
    """審查抓到的兩種漏抓（#2128）：``import 某檔 as 別名``；別的函式裡同名的匯入蓋掉全域那一個的來源。用樹裡真的那兩支同名 ``_open`` 考，
    並核反過來的：自己函式裡匯入掛了的那一支就放過。掛了的那一支從底座直接拿、從考卷檔再匯出拿都一樣（#2234）。"""
    bad, good, kept = "tests.engine.test_gui_result_stage_marks_browser", "tests.engine._gui_browser_base", "tests.engine.test_gui_browser"
    real = {module: TESTS.parent.joinpath(*module.split(".")).with_suffix(".py").read_text(encoding="utf-8") for module in (bad, good, kept)}

    def hits(first: str, call: str = "_open", local: str = "pass") -> list[int]:
        """拿掉 route 的那兩行抓到幾行（回離檔尾的行數）。"""
        code = (f"{first}\ndef test_drop(base, browser):\n    {local}\n    page = {call}(base, browser)\n"
                "    page.route('**/a', f, times=1)\n    page.unroute('**/b')\n")
        found = _own_pages_dropping_routes(code, "tests.engine.sample", _bare_openers(real | {"tests.engine.sample": code}))
        return [len(code.splitlines()) - line for line in found]

    unrelated = "\ndef unrelated():\n    from {} import _open"
    caught = {
        "模組別名": hits(f"import {bad} as marks", "marks._open"),
        "模組全名": hits(f"import {bad}", f"{bad}._open"),
        "套件": hits("from tests import engine", "engine.test_gui_result_stage_marks_browser._open"),
        "別的函式匯入掛了的那一支": hits(f"from {bad} import _open" + unrelated.format(good)),
        "別的函式定義同名的": hits(f"from {bad} import _open\ndef unrelated():\n    def _open():\n        pass"),
        "類別裡同名的": hits(f"from {bad} import _open\nclass Unrelated:\n    from {good} import _open"),
        "自己函式裡匯入沒掛的": hits(f"from {good} import _open", local=f"from {bad} import _open"),
    }
    assert caught == dict.fromkeys(caught, [1, 0])
    let_go = {
        "底座直接匯入": hits(f"from {good} import _open"),
        "從考卷檔再匯出": hits(f"from {kept} import _open"),
        "模組別名": hits(f"import {good} as opening", "opening._open"),
        "考卷檔的模組別名": hits(f"import {kept} as opening", "opening._open"),
        "別的函式匯入沒掛的那一支": hits(f"from {good} import _open" + unrelated.format(bad)),
        "自己函式裡匯入掛了的": hits(f"from {bad} import _open", local=f"from {good} import _open"),
    }
    assert let_go == dict.fromkeys(let_go, [])
    # 同一份程式改成裸開 new_page() 就抓：放過靠的是底座那一條，不是匯入了底座。
    assert hits(f"from {good} import NEVER_MATCHES, _open", "browser.new_page") == [1, 0]
