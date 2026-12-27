"""``layers-import-downward-only`` 用的設定來源追蹤：一次讀鍵，讀的到底是不是某一份設定檔的那一格。

只看鍵名不夠：別份設定也可以有同名的節與鍵。這裡照語句先後、逐個作用域記住每個變數**裝的是哪來的東西**，
跨函式與跨檔的一手傳遞（傳參數、回傳、匯出變數）先記成一條「誰流到誰」，最後整條鏈一起算。只讀語法樹，不載入產品。

一個值寫成 ``(來源, 走到的鍵)`` 的集合。空集合＝確定跟盯著的設定檔無關（字面值、別份檔、標準函式庫）；
``OPAQUE``＝看不出從哪來（沒人呼叫的函式的參數、走不進去的物件）。來源不明的由檢查程式從嚴判。
"""
from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field

from governance.layer_graph import DOT, absolute_module, escapes_root
from governance.loader import setting_text

type Value = frozenset[tuple[str, tuple[str, ...]]]
type Env = dict[str, Value]
type Body = list[ast.stmt] | ast.expr

CLEAN: Value = frozenset()
OPAQUE = "?"
UNKNOWN: Value = frozenset({(OPAQUE, ())})
FILE = "file:"
ANY_KEY = "*"
# 檢查程式不關心的鍵全部記成同一個：幾千個屬性名兩兩相配會把帳本撐爆。
OTHER_KEY = "-"
_KEY_METHODS = frozenset(("get", "pop", "setdefault", "__getitem__"))
# 只拿方法本身、沒當場呼叫的這幾支，也等於把整節倒走。
_WHOLE_WAYS = frozenset(("items", "values", "keys", "copy", "get", "pop", "setdefault", "__getitem__"))
_FUNCTION, _MODULE, _PARAM = "fn:", "mod:", "par:"
type _Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


@dataclass(frozen=True)
class Read:
    """一次取用：從 ``source`` 走 ``path`` 拿到的一格；``whole`` 是把走到的那一節整份交出去。"""

    line: int
    source: str
    path: tuple[str, ...]
    whole: bool = False


@dataclass
class Params:
    """一支函式收的參數：照位置的、只能具名的、``*``／``**`` 收尾的，以及預設值。"""

    plain: list[str]
    only: list[str]
    rest: list[str]
    defaults: dict[str, Value]

    def given(self, args: list[Value], named: Mapping[str, Value]) -> Iterator[tuple[str, Value | None]]:
        """這一次呼叫裡，每個參數拿到什麼；沒給也沒有預設值就是 ``None``。"""
        placed = dict(zip(self.plain, args, strict=False))
        for name in (*self.plain, *self.only):
            yield name, placed.get(name, named.get(name, named.get("**", self.defaults.get(name))))
        for name in self.rest:
            yield name, CLEAN.union(*args, *named.values())


@dataclass
class Facts:
    """一支檔（含短程式字串）看得到的流向。"""

    flows: set[tuple[str, str, tuple[str, ...]]] = field(default_factory=set)
    filled: set[str] = field(default_factory=set)
    reads: set[Read] = field(default_factory=set)
    calls: list[tuple[str, Value, list[Value], dict[str, Value]]] = field(default_factory=list)
    params: dict[str, Params] = field(default_factory=dict)

    def flow(self, target: str, value: Value) -> None:
        self.filled.add(target)
        self.flows |= {(target, source, path) for source, path in value}


@dataclass
class _Frame:
    """一個作用域：模組、類別或一支函式。"""

    name: str
    env: Env
    parent: _Frame | None = None
    is_class: bool = False
    shared: set[str] = field(default_factory=set)


def _key(node: ast.expr | None) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ANY_KEY


def _merge(*envs: Env) -> Env:
    out: Env = {}
    for env in envs:
        for name, value in env.items():
            out[name] = out.get(name, CLEAN) | value
    return out


class _Reader:
    """照執行順序走一支檔。迴圈走兩遍、分支兩邊合併；函式內容排在它外面那一層之後再走。"""

    def __init__(self, module: str, rel: str, settings: dict[str, object], known: Collection[str], marks: Mapping[str, Collection[str]]) -> None:
        self.module, self.rel, self.settings, self.known, self.marks = module, rel, settings, known, tuple(marks)
        self.keys = {ANY_KEY}.union(*marks.values())
        self.facts = Facts()
        self.top = _Frame(module, {})
        # 這支檔自己存過值的屬性名；``from 包 import *`` 的那幾支。
        self.attrs: set[str] = set()
        self.stars: list[str] = []
        self.queue: list[tuple[str, _Function, _Frame]] = []

    def run(self, tree: ast.Module) -> Facts:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                self.attrs.add(node.attr)
            elif isinstance(node, ast.ClassDef):
                self.attrs |= {name.id for item in node.body if isinstance(item, ast.Assign) or isinstance(item, ast.AnnAssign) and item.value
                               for name in ast.walk(item) if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)}
        self.block(tree.body, self.top)
        for name, node, parent in self.queue:
            self.function(name, node, parent)
        return self.facts

    # ── 名字與值 ──

    def lookup(self, name: str, frame: _Frame) -> Value:
        if name in frame.env and name not in frame.shared:
            return frame.env[name]
        up = frame.parent
        while up is not None:
            if name in up.env and not up.is_class:
                return frozenset({(f"var:{up.name}:{name}", ())})
            up = up.parent
        return CLEAN if hasattr(builtins, name) else frozenset((f"var:{star}:{name}", ()) for star in self.stars)

    def store(self, target: ast.expr, value: Value, frame: _Frame) -> None:
        if isinstance(target, ast.Name):
            frame.env[target.id] = value
            self.facts.flow(f"var:{frame.name}:{target.id}", value)
            if target.id in frame.shared:
                self.top.env.setdefault(target.id, UNKNOWN)
                self.facts.flow(f"var:{self.module}:{target.id}", value)
            if frame.is_class:
                self.facts.flow(f"attr:{self.module}:{target.id}", value)
        elif isinstance(target, ast.Attribute):
            self.value(target.value, frame)
            self.facts.flow(f"attr:{self.module}:{target.attr}", value)
        elif isinstance(target, ast.Starred):
            self.store(target.value, value, frame)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self.store(item, self.step(value, ANY_KEY, target.lineno), frame)
        elif isinstance(target, ast.Subscript):
            self.value(target, frame)
            self.whole(value, target.lineno)

    def assign(self, target: ast.expr, node: ast.expr, frame: _Frame) -> None:
        """``甲, 乙 = 丙, 丁`` 一格對一格；其餘整個值給過去。"""
        pairs = isinstance(target, (ast.Tuple, ast.List)) and isinstance(node, (ast.Tuple, ast.List))
        if pairs and isinstance(target, (ast.Tuple, ast.List)) and isinstance(node, (ast.Tuple, ast.List)) and (
                len(target.elts) == len(node.elts) and not any(isinstance(e, ast.Starred) for e in (*target.elts, *node.elts))):
            values = [self.value(item, frame) for item in node.elts]
            for item, value in zip(target.elts, values, strict=True):
                self.store(item, value, frame)
            return
        self.store(target, self.value(node, frame), frame)

    def step(self, value: Value, key: str, line: int) -> Value:
        """往下拿一格。只記最後兩段鍵：節與鍵就夠判了。"""
        kept = key if key in self.keys else OTHER_KEY
        out = frozenset((source, (*path, kept)[-2:]) for source, path in value)
        self.facts.reads |= {Read(line, source, path) for source, path in out}
        return out

    def whole(self, value: Value, line: int) -> None:
        """值被交到看不見的地方去：走到某一節的話，等於整節拿走。"""
        self.facts.reads |= {Read(line, source, path, True) for source, path in value if source != OPAQUE or path}

    def use(self, node: ast.AST, frame: _Frame) -> Value:
        """算一個式子，並且當它被拿去別的地方用。"""
        value = self.value(node, frame)
        self.whole(value, getattr(node, "lineno", 1))
        return value

    def value(self, node: ast.AST, frame: _Frame) -> Value:
        if isinstance(node, ast.Constant):
            return frozenset((FILE + mark, ()) for mark in self.marks if isinstance(node.value, str) and mark in node.value)
        if isinstance(node, ast.Name):
            return self.lookup(node.id, frame)
        if isinstance(node, ast.Attribute):
            return self.attribute(node, self.value(node.value, frame), frame)
        if isinstance(node, ast.Subscript):
            base = self.value(node.value, frame)
            self.use(node.slice, frame)
            return self.step(base, _key(node.slice), node.lineno)
        if isinstance(node, ast.Call):
            return self.call(node, frame)
        if isinstance(node, ast.NamedExpr):
            self.assign(node.target, node.value, frame)
            return self.lookup(node.target.id, frame)
        if isinstance(node, ast.Lambda):
            return self.define(node, f"{frame.name}.<{node.lineno}:{node.col_offset}>", frame)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node, frame)
        if isinstance(node, ast.IfExp):
            self.use(node.test, frame)
            return self.value(node.body, frame) | self.value(node.orelse, frame)
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.Starred, ast.Await, ast.JoinedStr, ast.FormattedValue)):
            return self.union(ast.iter_child_nodes(node), frame)
        if isinstance(node, ast.Dict):
            return self.contents([item for item in (*node.keys, *node.values) if item is not None], frame)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return self.contents(node.elts, frame)
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            got = self.use(node.value, frame) if node.value else CLEAN
            self.facts.flow(f"ret:{frame.name}", got)
            return UNKNOWN
        self.contents((child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)), frame)
        return CLEAN

    def union(self, nodes: Iterable[ast.AST], frame: _Frame) -> Value:
        return frozenset().union(*(self.value(node, frame) for node in nodes if isinstance(node, ast.expr)))

    def contents(self, nodes: Iterable[ast.expr], frame: _Frame) -> Value:
        """放進容器：某一節放進去就算交出去；整份檔放進去，拿出來還認得。"""
        return frozenset().union(*(self.use(node, frame) for node in nodes))

    def attribute(self, node: ast.Attribute, base: Value, frame: _Frame) -> Value:
        found: set[tuple[str, tuple[str, ...]]] = set()
        rest: set[tuple[str, tuple[str, ...]]] = set()
        for source, path in base:
            if source.startswith(_MODULE) and not path:
                inner = f"{source.removeprefix(_MODULE)}{DOT}{node.attr}"
                found.add((_MODULE + inner if inner in self.known else f"var:{source.removeprefix(_MODULE)}:{node.attr}", ()))
            else:
                rest.add((source, path))
        if node.attr in _WHOLE_WAYS:
            self.whole(frozenset(rest), node.lineno)
        if node.attr in self.attrs:
            found.add((f"attr:{self.module}:{node.attr}", ()))
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
                rest.clear()
        return frozenset(found) | self.step(frozenset(rest), node.attr, node.lineno)

    def comprehension(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp, frame: _Frame) -> Value:
        inner = _Frame(frame.name, dict(frame.env), frame.parent, frame.is_class, frame.shared)
        for part in node.generators:
            self.store(part.target, self.step(self.use(part.iter, inner), ANY_KEY, node.lineno), inner)
            self.contents(part.ifs, inner)
        return self.contents([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt], inner)

    # ── 呼叫與函式 ──

    def call(self, node: ast.Call, frame: _Frame) -> Value:
        func, args = node.func, node.args
        if isinstance(func, ast.Attribute) and func.attr in _KEY_METHODS and args:
            base = self.value(func.value, frame)
            spare = self.contents([*args, *(word.value for word in node.keywords)], frame)
            return self.step(base, _key(args[0]), node.lineno) | spare
        if isinstance(func, ast.Name) and func.id == "getattr" and len(args) > 1:
            return self.step(self.value(args[0], frame), _key(args[1]), node.lineno) | self.contents(args[1:], frame)
        given = [self.use(arg, frame) for arg in args]
        named = {word.arg or "**": self.use(word.value, frame) for word in node.keywords}
        if isinstance(func, ast.Attribute):
            owner = self.value(func.value, frame)
            if not any(source.startswith(_MODULE) and not path for source, path in owner):
                self.whole(owner, node.lineno)
                return owner.union(*given, *named.values())
            target = self.attribute(func, owner, frame)
        else:
            target = self.value(func, frame)
        if not target:
            return CLEAN.union(*given, *named.values())
        site = f"call:{self.module}:{node.lineno}:{node.col_offset}:{node.end_lineno}:{node.end_col_offset}"
        spread = any(isinstance(arg, ast.Starred) for arg in args)
        self.facts.calls.append((site, target, [CLEAN.union(*given)] * 16 if spread else given, named))
        return frozenset({(site, ())})

    def define(self, node: _Function, name: str, frame: _Frame) -> Value:
        spec = node.args
        plain = [arg.arg for arg in (*spec.posonlyargs, *spec.args)]
        defaults = [*zip(reversed(plain), reversed(spec.defaults), strict=False),
                    *((arg.arg, value) for arg, value in zip(spec.kwonlyargs, spec.kw_defaults, strict=True) if value)]
        self.facts.params[name] = Params(plain, [arg.arg for arg in spec.kwonlyargs], [arg.arg for arg in (spec.vararg, spec.kwarg) if arg],
                                         {arg: self.value(default, frame) for arg, default in defaults})
        self.queue.append((name, node, frame))
        return frozenset({(_FUNCTION + name, ())})

    def function(self, name: str, node: _Function, parent: _Frame) -> None:
        spec = node.args
        every = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs, *(arg for arg in (spec.vararg, spec.kwarg) if arg)]
        frame = _Frame(name, {arg.arg: frozenset({(f"var:{name}:{arg.arg}", ())}) for arg in every}, parent)
        if isinstance(node, ast.Lambda):
            self.facts.flow(f"ret:{name}", self.use(node.body, frame))
        else:
            self.facts.filled.add(f"ret:{name}")
            self.block(node.body, frame)

    # ── 語句 ──

    def block(self, body: Iterable[ast.stmt], frame: _Frame) -> None:
        for node in body:
            self.statement(node, frame)

    def branch(self, bodies: Iterable[Iterable[ast.stmt]], frame: _Frame, *, keep: bool = True) -> None:
        """幾條路各走一次再合併；``keep`` 是也可能一條都沒走。"""
        start = dict(frame.env)
        ends = [start] if keep else []
        for body in bodies:
            frame.env = dict(start)
            self.block(body, frame)
            ends.append(frame.env)
        frame.env = _merge(*ends)

    def statement(self, node: ast.stmt, frame: _Frame) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self.assign(target, node.value, frame)
        elif isinstance(node, ast.AnnAssign):
            if node.value:
                self.assign(node.target, node.value, frame)
        elif isinstance(node, ast.AugAssign):
            self.store(node.target, self.value(node.value, frame) | self.value(node.target, frame), frame)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self.imports(node, frame)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.contents(node.decorator_list, frame)
            self.store(ast.Name(node.name, ast.Store()), self.define(node, f"{frame.name}{DOT}{node.name}", frame), frame)
        elif isinstance(node, ast.ClassDef):
            self.contents([*node.decorator_list, *node.bases, *(word.value for word in node.keywords)], frame)
            inner = _Frame(f"{frame.name}{DOT}{node.name}", {}, frame, True)
            self.block(node.body, inner)
            self.store(ast.Name(node.name, ast.Store()), CLEAN, frame)
        elif isinstance(node, ast.Return):
            if node.value:
                self.facts.flow(f"ret:{frame.name}", self.use(node.value, frame))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            frame.shared |= set(node.names)
        elif isinstance(node, ast.Expr):
            self.value(node.value, frame)
        else:
            self.compound(node, frame)

    def compound(self, node: ast.stmt, frame: _Frame) -> None:
        if isinstance(node, ast.If):
            self.use(node.test, frame)
            self.branch((node.body, node.orelse), frame, keep=False)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            item = self.step(self.use(node.iter, frame), ANY_KEY, node.lineno)
            for _again in range(2):
                self.store(node.target, item, frame)
                self.branch((node.body,), frame)
            self.block(node.orelse, frame)
        elif isinstance(node, ast.While):
            for _again in range(2):
                self.use(node.test, frame)
                self.branch((node.body,), frame)
            self.block(node.orelse, frame)
        elif isinstance(node, (ast.Try, ast.TryStar)):
            self.branch((node.body,), frame)
            self.branch((node.orelse, *(handler.body for handler in node.handlers)), frame)
            self.block(node.finalbody, frame)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for held in node.items:
                got = self.value(held.context_expr, frame)
                if held.optional_vars:
                    self.store(held.optional_vars, got, frame)
            self.block(node.body, frame)
        elif isinstance(node, ast.Match):
            self.match(node, frame)
        else:
            self.contents((child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)), frame)

    def match(self, node: ast.Match, frame: _Frame) -> None:
        subject, start, ends = self.value(node.subject, frame), dict(frame.env), [dict(frame.env)]
        for case in node.cases:
            frame.env = dict(start)
            self.pattern(case.pattern, subject, frame)
            if case.guard:
                self.use(case.guard, frame)
            self.block(case.body, frame)
            ends.append(frame.env)
        frame.env = _merge(*ends)

    def pattern(self, node: ast.pattern, value: Value, frame: _Frame) -> None:
        """``case {"節": {"鍵": 名字}}`` 跟一格一格拿一樣算。"""
        named = node.rest if isinstance(node, ast.MatchMapping) else getattr(node, "name", None)
        if isinstance(node, ast.MatchMapping):
            for key, inner in zip(node.keys, node.patterns, strict=True):
                self.pattern(inner, self.step(value, _key(key), node.lineno), frame)
        elif isinstance(node, ast.MatchClass):
            for name, inner in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                self.pattern(inner, self.step(value, name, node.lineno), frame)
            for inner in node.patterns:
                self.pattern(inner, value, frame)
        elif isinstance(node, ast.MatchSequence):
            for inner in node.patterns:
                self.pattern(inner, self.step(value, ANY_KEY, node.lineno), frame)
        elif isinstance(node, ast.MatchOr):
            for inner in node.patterns:
                self.pattern(inner, value, frame)
        elif isinstance(node, ast.MatchAs) and node.pattern:
            self.pattern(node.pattern, value, frame)
        if isinstance(named, str):
            self.store(ast.Name(named, ast.Store()), value, frame)

    def imports(self, node: ast.Import | ast.ImportFrom, frame: _Frame) -> None:
        package = setting_text(self.settings, "package_name")
        if isinstance(node, ast.Import):
            for alias in node.names:
                ours = alias.name.split(DOT)[0] == package
                bound = alias.name if alias.asname else alias.name.split(DOT)[0]
                self.bind(alias.asname or bound, frozenset({(_MODULE + bound, ())}) if ours else CLEAN, frame)
            return
        base = "" if escapes_root(node, self.rel, self.settings) else (
            absolute_module(node, self.rel, self.settings) if node.level else node.module or "")
        ours = base.split(DOT)[0] == package
        for alias in node.names:
            if alias.name == "*":
                self.stars += [base] if ours else []
                continue
            inner = f"{base}{DOT}{alias.name}"
            source = _MODULE + inner if inner in self.known else f"var:{base}:{alias.name}"
            self.bind(alias.asname or alias.name, frozenset({(source, ())}) if ours else CLEAN, frame)

    def bind(self, name: str, value: Value, frame: _Frame) -> None:
        self.store(ast.Name(name, ast.Store()), value, frame)


def file_facts(trees: Iterable[ast.Module], module: str, rel: str, settings: dict[str, object],
               known: Collection[str], marks: Mapping[str, Collection[str]]) -> Iterator[Facts]:
    """一支檔的流向；它拿去 ``python -c`` 跑的短程式各算一份。``marks`` 是盯著的設定檔名 → 關心的節與鍵。"""
    for index, tree in enumerate(trees):
        yield _Reader(f"{module}#{index}" if index else module, rel, settings, known, marks).run(tree)


type _Held = defaultdict[str, set[tuple[str, tuple[str, ...]]]]


class _Spread:
    """整條鏈一起算：每個來源最後裝到什麼。

    參數先記成「這支函式的第幾個參數」（``par:``），回傳值到了呼叫的那一行才換成那一次真的給的東西：
    大家共用的讀檔函式，甲拿它開降階設定、乙拿它開別份，乙的結果不會沾到甲的。
    """

    def __init__(self, facts: Collection[Facts]) -> None:
        self.edges: _Held = defaultdict(set)
        self.held: _Held = defaultdict(set)
        self.params = {name: spec for fact in facts for name, spec in fact.params.items()}
        self.calls = [call for fact in facts for call in fact.calls]
        self.entered: set[tuple[int, str]] = set()
        self.queue: set[str] = set()
        filled = {name for fact in facts for name in fact.filled}
        seen = {source for fact in facts for _target, source, _path in fact.flows} | {
            read.source for fact in facts for read in fact.reads} | {
            source for _site, func, given, named in self.calls for value in (func, *given, *named.values()) for source, _path in value} | {
            source for spec in self.params.values() for value in spec.defaults.values() for source, _path in value}
        for fact in facts:
            for target, source, path in fact.flows:
                self.link(target, ((source, path),))
        for name, spec in self.params.items():
            for arg in (*spec.plain, *spec.only, *spec.rest):
                filled.add(f"var:{name}:{arg}")
                self.put(f"var:{name}:{arg}", (f"{_PARAM}{name}:{arg}", ()))
        for source in seen:
            if source.startswith((FILE, _FUNCTION)) or source == OPAQUE:
                self.put(source, (source, ()))
        self.settle()
        entered = {index for index, _name in self.entered}
        for index, (site, func, given, named) in enumerate(self.calls):
            if index not in entered:  # 走不進去的呼叫：給它什麼，當它原樣還回來
                self.link(site, (pair for value in (func, *given, *named.values()) for pair in value))
            filled.add(site)
        for source in seen - filled:
            if not source.startswith((FILE, _FUNCTION, _MODULE)):
                self.put(source, (OPAQUE, ()))
        self.settle()
        self.actual = self.arguments()

    def link(self, target: str, value: Iterable[tuple[str, tuple[str, ...]]]) -> None:
        for source, path in value:
            if (target, path) not in self.edges[source]:
                self.edges[source].add((target, path))
                self.queue.add(source)

    def put(self, target: str, pair: tuple[str, tuple[str, ...]]) -> None:
        if pair not in self.held[target]:
            self.held[target].add(pair)
            self.queue.add(target)

    def settle(self) -> None:
        while self.queue:
            while self.queue:
                source = self.queue.pop()
                for target, path in list(self.edges[source]):
                    for tag, walked in list(self.held[source]):
                        if not path or not tag.startswith(_FUNCTION):
                            self.put(target, (tag, (*walked, *path)[-2:]))
            for index, (site, func, given, named) in enumerate(self.calls):
                for name in self.functions(func):
                    self.entered.add((index, name))
                    self.returned(site, name, dict(self.params[name].given(given, named)))

    def functions(self, func: Value) -> set[str]:
        """這個呼叫叫得到哪幾支看得見的函式。"""
        found = {tag.removeprefix(_FUNCTION) for source, path in func if not path
                 for tag, walked in self.held.get(source, ()) if not walked and tag.startswith(_FUNCTION)}
        return found & self.params.keys()

    def returned(self, site: str, name: str, actual: Mapping[str, Value | None]) -> None:
        mine = f"{_PARAM}{name}:"
        for tag, walked in list(self.held.get(f"ret:{name}", ())):
            if not tag.startswith(mine):
                self.put(site, (tag, walked))
                continue
            value = actual.get(tag.removeprefix(mine))
            if value is None:
                self.put(site, (OPAQUE, walked))
            else:
                self.link(site, ((source, (*path, *walked)[-2:]) for source, path in value))

    def arguments(self) -> _Held:
        """每個參數，把看得到的呼叫全部加起來拿到什麼。沒有人叫的函式就是看不出來。"""
        out: _Held = defaultdict(set)
        lent: _Held = defaultdict(set)
        for index, name in self.entered:
            _site, _func, given, named = self.calls[index]
            for arg, value in self.params[name].given(given, named):
                for source, path in value if value is not None else UNKNOWN:
                    lent[f"{_PARAM}{name}:{arg}"] |= {
                        (tag, (*walked, *path)[-2:]) for tag, walked in (self.held.get(source, ()) if source != OPAQUE else {(OPAQUE, ())})}
        called = {name for _index, name in self.entered}
        for name, spec in self.params.items():
            if name not in called:
                for arg in (*spec.plain, *spec.only, *spec.rest):
                    lent[f"{_PARAM}{name}:{arg}"].add((OPAQUE, ()))
        waiting: defaultdict[str, set[str]] = defaultdict(set)
        for param, pairs in lent.items():
            for tag, _walked in pairs:
                waiting[tag].add(param)
        queue = set(lent)
        while queue:
            param = queue.pop()
            fresh = {pair for tag, walked in lent[param]
                     for pair in ([(t, (*w, *walked)[-2:]) for t, w in out[tag]] if tag.startswith(_PARAM) else [(tag, walked)])} - out[param]
            if fresh:
                out[param] |= fresh
                queue |= waiting[param]
        return out

    def sources(self, read: Read) -> Iterator[tuple[str, tuple[str, ...]]]:
        for tag, walked in self.held.get(read.source, ()):
            for origin, before in self.actual.get(tag, ()) if tag.startswith(_PARAM) else ((tag, ()),):
                if origin.startswith(FILE) or origin == OPAQUE:
                    yield origin, (*before, *walked, *read.path)[-2:]


def resolved_reads(facts: Mapping[str, Collection[Facts]]) -> dict[str, set[tuple[int, str, tuple[str, ...], bool]]]:
    """每支檔的每一次取用，換成真的來源：（行號, ``file:檔名`` 或 ``OPAQUE``, 最後兩段鍵, 是不是整份交出去）。"""
    spread = _Spread([fact for found in facts.values() for fact in found])
    return {name: {(read.line, tag, path, read.whole) for fact in found for read in fact.reads for tag, path in spread.sources(read)}
            for name, found in facts.items()}
