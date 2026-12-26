"""``layers-import-downward-only`` 用的檔對檔圖：把一支 ``.py`` 讀成「它往外拿哪些檔」，再從某一支往下追。

只讀語法樹，不載入產品。判準（哪一條線算違規）全部住在 ``governance.checks.layers_import_downward_only``；
這裡只回答「誰拿誰、走不走得到、起點那一版長怎樣」。

一支檔往外的線有三種：import、字串裡寫的模組名或 ``.py`` 路徑（子行程的啟動目的）、字串裡提到的網頁靜態檔。
啟動列的目的看不出來時不猜，記進 ``FileNode.hidden``，由檢查程式決定要不要紅。
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from governance import git_range, names
from governance.exit_codes import ToolBroken
from governance.loader import setting_text

PYTHON_SUFFIX = ".py"
INIT_NAME = "__init__.py"
DOT = "."
ARROW = " -> "
# 整支模組被拿走（``import a.b``、``from a import b``）時記的符號：看不出它後來用了裡面哪一個名字。
WHOLE_MODULE = "<整支>"
STATIC_SUFFIXES = (".js", ".mjs", ".html")
# 會開出另一個行程（或在行程裡跑另一支腳本）的標準函式庫入口。
LAUNCHERS = frozenset((
    *(f"subprocess.{name}" for name in ("run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput")),
    *(f"os.{name}" for name in ("system", "popen", "posix_spawn", "posix_spawnp", "startfile")),
    *(f"os.{way}{tail}" for way in ("exec", "spawn") for tail in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
    "runpy.run_module", "runpy.run_path", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell", "pty.spawn",
))
_LAUNCH_HOMES = frozenset(name.split(DOT)[0] for name in LAUNCHERS)
_LAUNCH_WAYS = frozenset(name.rsplit(DOT, 1)[-1] for name in LAUNCHERS)
# 這幾支外部程式自己又會去跑別的東西：後面每一格都要看得出來。
_WRAPPERS = frozenset(("env", "bash", "sh", "nohup", "nice", "timeout", "uv", "systemd-run", "taskset", "xargs"))
# 對一節設定呼叫這幾支，等於把整節倒走。
_WHOLE_WAYS = frozenset(("items", "values", "keys", "copy", "get", "pop"))
_SCRIPT = re.compile(r"[\w./-]+\.py\b")
_PAGE = re.compile(r"[\w.-]+\.(?:mjs|js|html)\b")
_BLOCK_COMMENT = re.compile(r"^[ \t]*/\*.*?\*/|<!--.*?-->", re.DOTALL | re.MULTILINE)


def package_path(rel: str, settings: dict[str, object]) -> list[str]:
    """這支檔所在的那個套件，拆成一段一段（``config`` 目錄裡的檔是 ``["aosr", "config"]``）。"""
    package = setting_text(settings, "package_name")
    prefix = setting_text(settings, "package_root").strip("/") + "/"
    return [package, *rel[len(prefix):].split("/")[:-1]]


def absolute_module(node: ast.ImportFrom, rel: str, settings: dict[str, object]) -> str:
    """把 ``from . import x``／``from ..physics import y`` 的模組名解析成絕對名。

    相對層級從這支檔所在的套件往上數：``physics`` 那個目錄裡的一支檔，一個點是
    ``aosr.physics``，兩個點是 ``aosr``。往上數超過套件根就回空字串，那一種由
    :func:`escapes_root` 單獨判成違規——**不是「看不到」，是「不准」**（見那支函式）。
    """
    here = package_path(rel, settings)
    up = (node.level or 1) - 1
    base = here[: len(here) - up] if up <= len(here) else []
    if not base:
        return ""
    return DOT.join([*base, node.module]) if node.module else DOT.join(base)


def escapes_root(node: ast.stmt, rel: str, settings: dict[str, object]) -> bool:
    """這一行相對 import 的點數有沒有爬出套件根。

    套件根底下 ``config`` 那個目錄裡的一支檔寫 ``from ...physics import solver`` 就是這一種：
    兩個點已經是套件根，第三個點爬到套件外面去了。Python 會把它解析回這棵樹裡的
    ``aosr.physics``（套件根再上一層就是模組搜尋路徑），所以它跟寫
    ``from aosr.physics import solver`` 是同一件事——**一條靜態、AST 看得一清二楚的往上邊**。

    上一版把它跟「引到套件外面的第三方套件」混為一談、兩種都靜默丟掉，於是這一條路
    整條繞過分層（找碴席實測 B1：同一條往上邊寫成三個點就回 0）。這一版判紅：
    這種寫法沒有任何正當用途，而它算出來的目標取決於套件被裝在哪裡——
    那正是「同一份程式在兩台機器上行為不同」的來源。
    """
    if not isinstance(node, ast.ImportFrom) or not node.level:
        return False
    return node.level - 1 >= len(package_path(rel, settings))


@dataclass
class FileNode:
    """一支檔往外拿的每一條線。模組一律寫完整名字（``aosr.gui.app``）。"""

    name: str
    rel: str
    is_package: bool
    # 直接拿的模組 → (第一次出現的行號, 拿了哪些符號)。分類用：一條線算「來源檔、目的檔」一次。
    imports: dict[str, tuple[int, set[str]]] = field(default_factory=dict)
    # 字串裡寫著的模組名（子行程、``-m`` 啟動）→ 行號。
    launches: dict[str, int] = field(default_factory=dict)
    # 這支檔自己定義的名字，加上它拿進來的名字（改了別名也記原名）→ 行號。
    symbols: dict[str, int] = field(default_factory=dict)
    # 說明文字以外的字串字面值。
    strings: list[tuple[int, str]] = field(default_factory=list)
    # 用到的名字：變數、屬性、參數、關鍵字、字典鍵與用字串取的鍵 → 第一次出現的行號。
    words: dict[str, int] = field(default_factory=dict)
    # 設定檔的一節：（行號, 節, 鍵）；整節拿走、看不出用了哪幾個鍵的，鍵是空字串。
    reads: list[tuple[int, str, str]] = field(default_factory=list)
    # 看不出目的的啟動列：（行號, 那一行程式）。
    hidden: list[tuple[int, str]] = field(default_factory=list)

    def take(self, target: str, line: int, symbol: str) -> None:
        self.imports.setdefault(target, (line, set()))[1].add(symbol)


type Graph = dict[str, FileNode]


@dataclass(frozen=True)
class Known:
    """認得出來的模組，以及「檔名 → 哪幾支模組」（腳本路徑要對回模組）。"""

    modules: frozenset[str]
    by_file: Mapping[str, tuple[tuple[str, str], ...]]
    # 設定檔裡要逐鍵盯的那幾節。
    sections: frozenset[str] = frozenset()

    @classmethod
    def of(cls, modules: Iterable[str], sections: Iterable[str] = ()) -> Known:
        files: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
        found = frozenset(modules)
        for module in sorted(found):
            files[module.rsplit(DOT, 1)[-1] + PYTHON_SUFFIX].append((module.replace(DOT, "/") + PYTHON_SUFFIX, module))
            files[INIT_NAME].append((f"{module.replace(DOT, '/')}/{INIT_NAME}", module))
        return cls(found, {name: tuple(rows) for name, rows in files.items()}, frozenset(sections))

    def scripts(self, text: str) -> Iterator[str]:
        """一段文字裡的 ``.py`` 路徑對回哪幾支模組。只寫檔名、認不出是哪一支時，同名的全部算。"""
        for token in _SCRIPT.findall(text):
            path = token.removeprefix("./")
            for where, module in self.by_file.get(path.rsplit("/", 1)[-1], ()):
                if f"/{where}".endswith(f"/{path}") or f"/{path}".endswith(f"/{where}"):
                    yield module


def module_name(rel: str, settings: dict[str, object]) -> tuple[str, bool]:
    """檔案路徑 → 完整模組名，以及它是不是套件的 ``__init__.py``。"""
    parts = [*package_path(rel, settings), rel.rsplit("/", 1)[-1].removesuffix(PYTHON_SUFFIX)]
    return (DOT.join(parts[:-1]), True) if rel.endswith("/" + INIT_NAME) else (DOT.join(parts), False)


def parents(module: str) -> list[str]:
    parts = module.split(DOT)
    return [DOT.join(parts[:end]) for end in range(1, len(parts))]


def docstrings(nodes: Iterable[ast.AST]) -> set[int]:
    """說明文字那幾個字串節點：提到舊檔名不算在用它。"""
    found: set[int] = set()
    for node in nodes:
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def record_import(out: FileNode, node: ast.stmt, settings: dict[str, object], known: Collection[str]) -> None:
    """一行 import 引到的每一支檔。``from 包 import 名字`` 的名字是模組時，記那支模組而不是包。"""
    package = setting_text(settings, "package_name")
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(DOT)[0] == package:
                out.take(alias.name, node.lineno, WHOLE_MODULE)
        return
    if not isinstance(node, ast.ImportFrom) or escapes_root(node, out.rel, settings):
        return
    base = absolute_module(node, out.rel, settings) if node.level else (node.module or "")
    if base.split(DOT)[0] != package:
        return
    for alias in node.names:
        inner = f"{base}{DOT}{alias.name}"
        if inner in known:
            out.take(inner, node.lineno, WHOLE_MODULE)
        else:
            out.take(base, node.lineno, alias.name)
            out.symbols.setdefault(alias.name, node.lineno)


# ── 一支檔用到哪些名字、讀設定的哪幾格 ────────────────────────────────────


def _keyed(node: ast.AST) -> tuple[ast.expr, str] | None:
    """用寫死的鍵往下拿一格（``x["k"]``、``x.get("k")``、``getattr(x, "k")``、``x.k``）→（從誰身上拿, 鍵）。"""
    if isinstance(node, ast.Attribute):
        return node.value, node.attr
    if isinstance(node, ast.Subscript):
        key: ast.expr | None = node.slice
        base = node.value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop") and node.args:
        key, base = node.args[0], node.func.value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) > 1:
        key, base = node.args[1], node.args[0]
    else:
        return None
    return (base, key.value) if isinstance(key, ast.Constant) and isinstance(key.value, str) else None


def _words(node: ast.AST) -> Iterator[str]:
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.arg, ast.keyword)) and node.arg:
        yield node.arg
    elif isinstance(node, ast.Dict):
        yield from (key.value for key in node.keys if isinstance(key, ast.Constant) and isinstance(key.value, str))
    found = _keyed(node)
    if found is not None:
        yield found[1]


def _assignments(nodes: Iterable[ast.AST]) -> dict[str, list[ast.expr]]:
    """每個變數名被指定過哪些東西（不分函式，同名的全部收）。"""
    out: defaultdict[str, list[ast.expr]] = defaultdict(list)
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id].append(node.value)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and isinstance(node.target, ast.Name) and node.value:
            out[node.target.id].append(node.value)
    return dict(out)


def _setting_reads(nodes: list[ast.AST], sections: Collection[str],
                   assigned: Mapping[str, list[ast.expr]]) -> Iterator[tuple[int, str, str]]:
    """從設定的某一節拿了哪一格。先存成變數再拿也認得；整節拿去別的地方用，鍵記成空字串。"""
    keyed = {id(node): (node, *found) for node in nodes
             if isinstance(node, ast.expr) and (found := _keyed(node)) is not None}
    section = {where: key for where, (_node, _base, key) in keyed.items() if key in sections}
    if not section:
        return
    alias = {name: section[id(value)] for name, values in assigned.items() for value in values if id(value) in section}
    settled = {id(value) for values in assigned.values() for value in values if id(value) in section}
    for place, base, key in keyed.values():
        name = section.get(id(base)) or (alias.get(base.id) if isinstance(base, ast.Name) else None)
        if name is None or (isinstance(place, ast.Attribute) and key in _WHOLE_WAYS):
            continue
        settled.add(id(base))
        yield place.lineno, name, key
    for node in nodes:
        name = section.get(id(node)) or (
            alias.get(node.id) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) else None)
        if name is not None and id(node) not in settled and isinstance(node, ast.expr):
            yield node.lineno, name, ""


# ── 啟動列看不看得出目的 ───────────────────────────────────────────────────


@dataclass(frozen=True)
class _Argv:
    """把一條命令列攤開來看：每一格是寫死的文字，還是跑的時候才知道。"""

    assigned: Mapping[str, list[ast.expr]]
    bound: names.Names

    def flat(self, node: ast.expr, depth: int = 0) -> list[ast.expr | None]:
        """攤成一格一格；看不懂的那一段放 ``None``。"""
        if depth > 8:
            return [None]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [part for item in node.elts for part in (
                self.flat(item.value, depth + 1) if isinstance(item, ast.Starred) else [item])]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return [*self.flat(node.left, depth + 1), *self.flat(node.right, depth + 1)]
        if isinstance(node, ast.Name) and len(self.assigned.get(node.id, ())) == 1:
            return self.flat(self.assigned[node.id][0], depth + 1)
        return [node] if self.text(node) is not None else [None]

    def text(self, node: ast.expr | None, depth: int = 0) -> str | None:
        """這一格是哪一段寫死的文字；跑的時候才知道的回 ``None``。"""
        if node is None or depth > 8:
            return None
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name) and len(self.assigned.get(node.id, ())) == 1:
            return self.text(self.assigned[node.id][0], depth + 1)
        found = self.bound.origin(node.func if isinstance(node, ast.Call) else node)
        origin = f"{found.module}{DOT}{found.name}" if found else ""
        if origin == "sys.executable":
            return "python"
        plain = isinstance(node, ast.Call) and node.args and (
            origin == "shutil.which" or isinstance(node.func, ast.Name) and node.func.id == "str")
        return self.text(node.args[0], depth + 1) if plain and isinstance(node, ast.Call) else None

    def visible(self, values: list[ast.expr | None]) -> bool:
        """看得出跑的是誰：外部程式的名字、``-m`` 後面的模組、``-c`` 的程式，或腳本路徑。"""
        words = [self.text(value) for value in values]
        if not words or words[0] is None:
            return False
        program = words[0].rsplit("/", 1)[-1]
        if len(words) == 1 and " " in words[0]:
            return True
        if program in _WRAPPERS:
            return None not in words
        if not program.startswith("python"):
            return True
        for index, word in enumerate(words[1:], start=1):
            if word is None:
                return False
            if word in ("-m", "-c"):
                return index + 1 < len(words) and words[index + 1] is not None
            if not word.startswith("-"):
                return True
        return False


def _hidden_launches(tree: ast.Module, nodes: list[ast.AST],
                     assigned: Mapping[str, list[ast.expr]]) -> Iterator[tuple[int, str]]:
    """開了別的行程、卻看不出跑的是誰的那幾列。"""
    homes = {alias.name.split(DOT)[0] for node in nodes if isinstance(node, ast.Import) for alias in node.names}
    homes |= {(node.module or "").split(DOT)[0] for node in nodes if isinstance(node, ast.ImportFrom)}
    called = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    called |= {alias.name for node in nodes if isinstance(node, ast.ImportFrom) for alias in node.names}
    if not homes & _LAUNCH_HOMES or not called & _LAUNCH_WAYS:
        return
    bound = names.resolve(tree)
    argv = _Argv(assigned, bound)
    for node in nodes:
        found = bound.origin(node.func) if isinstance(node, ast.Call) else None
        origin = f"{found.module}{DOT}{found.name}" if found else ""
        if not isinstance(node, ast.Call) or origin not in LAUNCHERS:
            continue
        given = [word.value for word in node.keywords if word.arg in ("args", "command", "cmd", "mod_name", "path_name")]
        packed = [arg for arg in node.args if isinstance(arg, (ast.List, ast.Tuple))]
        if origin.startswith("runpy."):
            clear = any(argv.text(word) is not None for word in (node.args or given)[:1])
        elif origin.startswith(("os.exec", "os.spawn", "os.posix_spawn", "asyncio.create_subprocess_exec")):
            loose = ast.List(elts=list(node.args[1:] if origin.startswith("os.spawn") else node.args))
            clear = argv.visible(argv.flat(packed[0] if packed else loose))
        else:
            clear = bool(node.args or given) and argv.visible(argv.flat((node.args or given)[0]))
        if not clear:
            yield node.lineno, ast.unparse(node)


def file_node(tree: ast.Module, rel: str, settings: dict[str, object], known: Known) -> FileNode:
    """走一遍語法樹，收這支檔的線、符號、名字與字串。只讀不載入。"""
    name, is_package = module_name(rel, settings)
    out = FileNode(name, rel, is_package)
    nodes = list(ast.walk(tree))
    docs = docstrings(nodes)
    dotted = re.compile(rf"\b{re.escape(setting_text(settings, 'package_name'))}(?:\.[A-Za-z_]\w*)+")
    for node in nodes:
        if isinstance(node, (ast.expr, ast.arg, ast.keyword)):
            for word in _words(node):
                out.words.setdefault(word, node.lineno)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            record_import(out, node, settings, known.modules)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.symbols.setdefault(node.name, node.lineno)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.symbols.setdefault(node.id, node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out.strings.append((node.lineno, node.value))
            spelled = [found for found in dotted.findall(node.value) if found in known.modules]
            for target in (*spelled, *known.scripts(node.value)):
                if target != name:
                    out.launches.setdefault(target, node.lineno)
    assigned = _assignments(nodes)
    out.reads.extend(sorted(set(_setting_reads(nodes, known.sections, assigned))))
    out.hidden.extend(_hidden_launches(tree, nodes, assigned))
    return out


# ── 網頁靜態檔 ─────────────────────────────────────────────────────────────


def static_lines(text: str) -> list[tuple[int, str]]:
    """一支網頁檔逐行的內容，整行與整段的註解先拿掉（行號不變）。跟在程式後面的註解照留：寧可多紅一筆。"""
    kept = _BLOCK_COMMENT.sub(lambda found: "\n" * found.group().count("\n"), text)
    return [(number, line) for number, line in enumerate(kept.split("\n"), start=1) if not line.lstrip().startswith("//")]


def pages_named(text: str) -> set[str]:
    """一段文字提到的網頁檔名（不含資料夾）。"""
    return set(_PAGE.findall(text))


# ── 起點那一版 ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Before:
    """範圍起點那一版：檔對檔的圖，以及這次才新增的網頁檔（路徑）。"""

    graph: Graph
    new_pages: frozenset[str]

    def old_lines(self, name: str) -> set[str]:
        """那一版的這支檔往外拿哪些模組；那時還沒有這支檔就是空的。"""
        node = self.graph.get(name)
        return {*node.imports, *node.launches} if node else set()


def graph_before(work_tree: Path, base: str, graph: Graph, settings: dict[str, object], known: Known) -> Before:
    """起點那一版的圖。只重讀這次動過的檔，其餘沿用現在的節點。"""
    root = setting_text(settings, "package_root").strip("/")
    raw = git_range._run_git(["diff", "--name-status", "-z", "--no-renames", base, "--", root], work_tree, what="比產品檔跟範圍起點")
    entries = git_range.parse_diff(raw.stdout)
    touched = {path for entry in entries for path in entry.sides if path.endswith(PYTHON_SUFFIX)}
    added = {entry.new for entry in entries if entry.status == git_range.STATUS_ADDED}
    old = {name: node for name, node in graph.items() if node.rel not in touched}
    gone = sorted(touched - added)
    modules = Known.of((known.modules - {module_name(rel, settings)[0] for rel in added if rel.endswith(PYTHON_SUFFIX)})
                       | {module_name(rel, settings)[0] for rel in gone}, known.sections)
    for rel in gone:
        text = git_range._run_git(["show", f"{base}:{rel}"], work_tree, what=f"讀範圍起點的 {rel}").stdout
        try:
            node = file_node(ast.parse(text, filename=rel), rel, settings, modules)
        except SyntaxError as exc:
            raise ToolBroken(f"範圍起點的 {rel} 剖不開（{exc.msg}）——沒有舊的那一份就看不出哪條是新線") from exc
        old[node.name] = node
    return Before(old, frozenset(rel for rel in added if rel.endswith(STATIC_SUFFIXES)))


# ── 往下追 ─────────────────────────────────────────────────────────────────


def steps(node: FileNode, graph: Graph, launches: bool) -> set[str]:
    """這支檔一步走得到的模組，連同每一支的父套件。"""
    direct = {*node.imports, *(node.launches if launches else ())}
    return {step for target in (node.name, *direct) for step in (target, *parents(target))} - {node.name}


def reach(start: str, graph: Graph, launches: Callable[[str], bool] = lambda _name: False,
          stop: Collection[str] = ()) -> dict[str, str]:
    """從 ``start`` 追到底：走得到的模組 → 上一站（``start`` 自己的上一站是空字串）。

    ``launches`` 決定哪些檔的啟動字串也當成一條線。樹上沒有的模組、``stop`` 裡的模組停在那裡，
    不往下走，但一樣算走到。
    """
    came: dict[str, str] = {start: ""}
    queue = [start]
    for name in queue:
        node = graph.get(name)
        if node is None or name in stop:
            continue
        for other in sorted(steps(node, graph, launches(name)) - came.keys()):
            came[other] = name
            queue.append(other)
    return came


def route(came: Mapping[str, str], target: str) -> str:
    """走到 ``target`` 的那一條路，給人看。"""
    walked = [target]
    while came[walked[-1]]:
        walked.append(came[walked[-1]])
    return ARROW.join(reversed(walked))
