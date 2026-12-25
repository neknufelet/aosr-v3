"""寫檔守門用的靜態分析：一段 Python 程式會不會寫、換、刪檔，換了名字再叫也認得。只給 test_related_tests.py 用。"""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from functools import cache

WRITES = {"write", "writelines", "dump", "mkstemp", "mkdtemp", "NamedTemporaryFile", "unlink", "rename", "renames", "rmtree", "touch",
          "truncate", "copyfile", "copy2", "symlink_to", "hardlink_to", "save_diagnosis"}
# 名字太常見（字典也有 copy、字串也有 replace），要認出是這兩個模組的才算。
MODULE_WRITES = {"shutil.copy", "shutil.copyfileobj", "shutil.copytree", "shutil.move", "os.replace"}


def _opens_to_write(call: ast.Call, owner: str, word: str) -> bool:
    """開檔是不是寫入模式；模式不是寫死的就當會寫。叫的是 ``owner.word``（換過名字的已經還原）。"""
    if owner == "SearchStore":
        return False
    given = call.args[1 if owner in {"", "os", "io"} else 0:]
    if owner == "os" and word == "open":
        flags = set(re.findall(r"O_\w+", ast.unparse(given[0]))) if given else set()
        return not flags or not flags <= {"O_RDONLY", "O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"}
    modes = [*given[:1], *(item.value for item in call.keywords if item.arg in {"mode", None})]
    return any(not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)) or set(mode.value) & set("wax+") for mode in modes)


def word_of(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else node.name if isinstance(node, ast.alias) else ""


Meanings = frozenset[str]
Known = dict[str, Meanings]
OTHER: Meanings = frozenset({"?"})  # 確定綁到別的東西


def _merged(*states: Known) -> Known:
    """幾條路匯合：每個名字各條路上的意思都算；沒綁過的名字就是它自己。"""
    return {name: frozenset().union(*(state.get(name, {name}) for state in states)) for name in set().union(*states)}


class _Writes:
    """照執行順序走一支檔，記下每個名字當下可能是什麼，找出換了名字再叫的寫檔。

    順著走重綁就蓋掉；分支匯合、迴圈、例外才把可能的意思合起來。函式裡讀到外層的名字，外層綁過的都算（不知道何時被叫）。
    屬性、下標、``global``／``nonlocal`` 的名字別處也能改，綁過的都算；別的函式自己的同名區域變數不受影響。
    不追：當參數傳、``getattr``、迴圈一個個拿出來的。"""

    def __init__(self, tree: ast.Module) -> None:
        self.found: set[str] = set()
        self.known: Known = {}
        self.alive = True  # 這條路還走得到（沒有 return、raise、break、continue）
        self.logs: list[Known] = []  # 還沒走完的每一塊各綁過什麼；最外面那一格是整個作用域
        self.later: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = []
        self.shared: Known = {}
        self.own: frozenset[str] = frozenset()  # 這個函式自己的名字，別處改不到
        self.trial = False
        self.anywhere = self.outside(tree)
        before = -1
        while before != (before := sum(map(len, self.shared.values()))):
            self.found = set()
            self.scope(tree, {})

    @staticmethod
    def outside(tree: ast.AST) -> frozenset[str]:
        """這一段裡宣告成 ``global``／``nonlocal`` 的名字。"""
        return frozenset(name for node in ast.walk(tree) if isinstance(node, ast.Global | ast.Nonlocal) for name in node.names)

    def scope(self, node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, outer: Known) -> None:
        """走一個作用域，再走裡面的函式；函式先試走一次，才知道哪些名字是它自己的。"""
        mine: Known = {}
        for trial in [False] if isinstance(node, ast.Module) else [True, False]:
            found = set(self.found)
            self.trial, self.own = trial, frozenset() if isinstance(node, ast.Module) else frozenset(mine) - self.outside(node)
            self.known, self.alive, self.logs, self.later = outer | dict.fromkeys(mine, OTHER), True, [{}], []
            if not isinstance(node, ast.Module):
                given = node.args
                for arg in (*given.posonlyargs, *given.args, *given.kwonlyargs, given.vararg, given.kwarg):
                    self.name(arg.arg if arg else None, OTHER)
            self.run(*(node.body if isinstance(node.body, list) else [node.body]))
            mine, later = self.logs[0], self.later
            if trial:
                self.found = found
        for inner in later:
            self.scope(inner, outer | mine)

    def means(self, node: ast.expr) -> Meanings:
        """這個算式可能是什麼：``shutil.copy`` 這種寫法，看不出是誰的寫 ``?``。"""
        match node:
            case ast.Name():
                return self.known.get(node.id, frozenset({node.id})) | (frozenset() if node.id in self.own else self.share(node.id))
            case ast.NamedExpr():
                return self.means(node.target)
            case ast.IfExp():
                return self.means(node.body) | self.means(node.orelse)
            case ast.BoolOp():
                return frozenset().union(*map(self.means, node.values))
            case ast.Attribute():
                homes = {home if "." not in home else "?" for home in self.means(node.value)}
                return frozenset(f"{home}.{node.attr}" for home in homes) | self.share(ast.unparse(node))
        return OTHER | self.share(ast.unparse(node))

    def share(self, name: str, meaning: Meanings = frozenset()) -> Meanings:
        """別處也能改的那些名字，整支檔裡可能是什麼；給了 ``meaning`` 就加進去。"""
        if meaning and not self.trial:
            self.shared[name] = self.shared.get(name, frozenset()) | meaning
        return self.shared.get(name, frozenset())

    def name(self, name: str | None, meaning: Meanings) -> None:
        if name is None:
            return
        self.known[name] = meaning
        for log in self.logs:
            log[name] = log.get(name, frozenset()) | meaning
        if name in self.anywhere - self.own:
            self.share(name, meaning)

    def bind(self, value: ast.expr | None, *targets: ast.expr) -> None:
        """把 ``value`` 綁到每個目標；``a, b = x, y`` 逐個對，先看完右邊才綁。"""
        for part, meaning in [pair for target in targets for pair in self.pairs(target, value)]:
            if isinstance(part, ast.Name):
                self.name(part.id, meaning)
            else:
                self.share(ast.unparse(part), meaning)

    def pairs(self, target: ast.expr, value: ast.expr | None) -> Iterator[tuple[ast.expr, Meanings]]:
        if isinstance(target, ast.Tuple | ast.List):
            given = value.elts if isinstance(value, ast.Tuple | ast.List) else []
            even = len(given) == len(target.elts) and not any(isinstance(item, ast.Starred) for item in (*given, *target.elts))
            for index, part in enumerate(target.elts):
                yield from self.pairs(part, given[index] if even else None)
        elif isinstance(target, ast.Starred):
            yield from self.pairs(target.value, None)
        else:
            yield target, self.means(value) if value else OTHER

    def fork(self, *ways: Callable[[], None]) -> None:
        """幾條路各從現在走一次再匯合；中途離開的那條不算。"""
        start, alive, ends = self.known, self.alive, []
        for way in ways:
            self.known, self.alive = dict(start), alive
            way()
            if self.alive:
                ends.append(self.known)
        self.known, self.alive = _merged(*ends) if ends else self.known, bool(ends)

    def logged(self, way: Callable[[], None]) -> Known:
        """走一塊，回傳裡面綁過的每個名字、每個意思。"""
        self.logs.append({})
        way()
        return self.logs.pop()

    def after(self, start: Known, log: Known) -> Known:
        """從 ``start`` 走進一塊，在裡面任何一處離開時，每個名字可能是什麼。"""
        return start | {name: start.get(name, frozenset({name})) | meaning for name, meaning in log.items()}

    def loop(self, body: Callable[[], None]) -> None:
        """走零到很多圈：每圈開頭、跑完之後，裡面綁過的都可能。"""
        start, alive = dict(self.known), self.alive
        log: Known | None = None
        while log != (latest := self.logged(body)):
            log = latest
            self.known, self.alive = self.after(start, log), alive
        self.known, self.alive = self.after(start, latest), alive

    def run(self, *nodes: ast.AST | None) -> None:
        for node in nodes:
            if node is not None:
                self.step(node)

    def step(self, node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                if node not in self.later:
                    self.later.append(node)
                self.run(node.args)
                if not isinstance(node, ast.Lambda):
                    self.run(*node.decorator_list, node.returns)
                    self.name(node.name, OTHER)
            case ast.ClassDef():
                self.run(*node.decorator_list, *node.bases, *node.keywords)
                start, logs, self.logs = dict(self.known), self.logs, []
                self.run(*node.body)
                self.known, self.logs = start, logs
                self.name(node.name, OTHER)
            case ast.Import() | ast.ImportFrom():
                home = f"{node.module}." if isinstance(node, ast.ImportFrom) and node.module in {"os", "shutil"} else ""
                if any(home + item.name in MODULE_WRITES for item in node.names):
                    self.found.add(ast.unparse(node))
                for item in node.names:
                    whole = item.name if item.asname or home else item.name.split(".")[0]
                    self.name(item.asname or whole, frozenset({home + whole}))
            case ast.Assign():
                self.run(node.value, *node.targets)
                self.bind(node.value, *node.targets)
            case ast.AnnAssign() | ast.AugAssign() | ast.NamedExpr():
                self.run(node.value, node.target)
                if node.value:
                    self.bind(None if isinstance(node, ast.AugAssign) else node.value, node.target)
            case ast.Delete():
                self.run(*node.targets)
                self.bind(None, *node.targets)
            case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                self.run(*ast.iter_child_nodes(node))
                self.alive = False
            case ast.Call():
                self.run(node.func)
                called = self.means(node.func)
                self.run(*node.args, *node.keywords)
                if any(self.writes(node, meaning) for meaning in called):
                    self.found.add(ast.unparse(node))
            case ast.Attribute() | ast.Name():
                self.run(*ast.iter_child_nodes(node))
                if isinstance(node, ast.Attribute) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if self.means(node) & MODULE_WRITES:
                        self.found.add(ast.unparse(node))
            case _:
                self.branching(node)

    def branching(self, node: ast.AST) -> None:
        """不一定從頭走到尾的語句與算式；其他的照順序看裡面每一塊。"""
        match node:
            case ast.If():
                self.run(node.test)
                self.fork(lambda: self.run(*node.body), lambda: self.run(*node.orelse))
            case ast.IfExp():
                self.run(node.test)
                self.fork(lambda: self.run(node.body), lambda: self.run(node.orelse))
            case ast.BoolOp():
                self.either(node.values)
            case ast.For() | ast.AsyncFor():
                self.run(node.iter)
                self.loop(lambda: self.turn(node))
                self.fork(lambda: self.run(*node.orelse), lambda: None)
            case ast.While():
                self.loop(lambda: self.run(node.test, *node.body))
                self.fork(lambda: self.run(*node.orelse), lambda: None)
            case ast.With() | ast.AsyncWith():
                self.block(node)
            case ast.Try() | ast.TryStar():
                self.attempt(node)
            case ast.Match():
                self.run(node.subject)
                self.cases(node.subject, node.cases)
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                self.comprehension(node)
            case _:
                self.run(*ast.iter_child_nodes(node))

    def turn(self, node: ast.For | ast.AsyncFor) -> None:
        self.bind(None, node.target)
        self.run(node.target, *node.body)

    def either(self, values: list[ast.expr]) -> None:
        """``a and b``：後面的不一定會算到。"""
        self.run(values[0])
        if values[1:]:
            self.fork(lambda: self.either(values[1:]), lambda: None)

    def writes(self, call: ast.Call, meaning: str) -> bool:
        """叫的是 ``meaning``（換過名字的已經還原）時，這一次會不會寫檔。"""
        owner, _, word = meaning.rpartition(".")
        return word in {"open", "fdopen"} and _opens_to_write(call, owner, word) or word == "replace" and bool(owner) and (
            len(call.args) == 1 and not call.keywords or any(item.arg == "target" for item in call.keywords))

    def block(self, node: ast.With | ast.AsyncWith) -> None:
        """``with``：一般照順序走；``suppress`` 會吞例外，裡面任何一處都可能直接跳到後面。"""
        for item in node.items:
            self.run(item.context_expr)
            if item.optional_vars:
                self.run(item.optional_vars)
                self.bind(None, item.optional_vars)
        start, alive = dict(self.known), self.alive
        log = self.logged(lambda: self.run(*node.body))
        if any(isinstance(item.context_expr, ast.Call) and word_of(item.context_expr.func) == "suppress" for item in node.items):
            self.known, self.alive = self.after(start, log), alive

    def attempt(self, node: ast.Try | ast.TryStar) -> None:
        """``try``：接例外的那幾段從裡面任何一處開始；``finally`` 不管怎麼離開都會走。"""
        start, alive = dict(self.known), self.alive
        self.logs.append({})
        broken = self.after(start, self.logged(lambda: self.run(*node.body)))

        def handle(handler: ast.ExceptHandler) -> None:
            self.known, self.alive = dict(broken), alive
            self.run(handler.type)
            self.name(handler.name, OTHER)
            self.run(*handler.body)

        self.fork(lambda: self.run(*node.orelse), *(lambda handler=handler: handle(handler) for handler in node.handlers))
        log = self.logs.pop()
        end, ended = self.known, self.alive
        self.known, self.alive = self.after(start, log), alive
        self.run(*node.finalbody)
        self.known, self.alive = end, ended
        self.run(*node.finalbody)

    def cases(self, subject: ast.expr, cases: list[ast.match_case]) -> None:
        """``match``：一格一格試，中了走那一格，沒中試下一格；最後都沒中就直接往下。"""
        if not cases:
            return
        first, *rest = cases
        missed = dict(self.known)
        for part in ast.walk(first.pattern):
            if isinstance(part, ast.MatchAs | ast.MatchStar):
                self.name(part.name, OTHER | self.means(subject))
            elif isinstance(part, ast.MatchMapping):
                self.name(part.rest, OTHER)
        self.run(first.pattern, first.guard)
        always = first.guard is None and isinstance(first.pattern, ast.MatchAs) and first.pattern.pattern is None

        def onward() -> None:
            self.known = _merged(missed, self.known)
            self.cases(subject, rest)

        self.fork(lambda: self.run(*first.body), *([] if always else [onward]))

    def comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        """推導式的變數只在裡面有效，走完還原；裡面的海象賦值會留到外面。"""
        hidden = {part.id for each in node.generators for part in ast.walk(each.target) if isinstance(part, ast.Name)}
        before, logs = dict(self.known), self.logs
        self.logs = [{}]

        def once() -> None:
            for each in node.generators:
                self.run(each.iter)
                self.bind(None, each.target)
                self.run(*each.ifs)
            self.run(*([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]))

        self.loop(once)
        inner, self.logs, self.known = self.logs[0], logs, before
        for name in inner.keys() - hidden:
            self.name(name, before.get(name, frozenset({name})) | inner[name])


@cache
def writes_in(source: str) -> frozenset[str]:
    """會寫、換、刪檔的地方，各印出那一段程式；沒有直接呼叫、只把寫檔函式拿來用也算，換了名字再叫也算。"""
    tree = ast.parse(source)
    return frozenset(_Writes(tree).found) | {ast.unparse(node) for node in ast.walk(tree) if (word_of(node) in WRITES or word_of(node).startswith("write_"))
                                  and not ast.unparse(node).startswith("sys.std")}
