"""``layers-import-downward-only`` 用的檔對檔圖：把一支 ``.py`` 讀成「它往外拿哪些檔」，再從某一支往下追。

只讀語法樹，不載入產品。判準（哪一條線算違規）全部住在 ``governance.checks.layers_import_downward_only``；
這裡只回答「誰拿誰、走不走得到、起點那一版長怎樣」。

一支檔往外的線有三種：import、字串裡寫的模組名或 ``.py`` 路徑（子行程的啟動目的）、字串裡提到的網頁靜態檔。
啟動列的目的看不出來時不猜，記進 ``FileNode.hidden``，由檢查程式決定要不要紅。
"""
from __future__ import annotations

import ast
import posixpath
import re
import shlex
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
_LAUNCH_WAYS = frozenset(name.rpartition(DOT)[2] for name in LAUNCHERS)
# 這幾支外部程式自己又會去跑別的東西：後面每一格都要看得出來。
_WRAPPERS = frozenset(("env", "bash", "sh", "nohup", "nice", "timeout", "uv", "systemd-run", "taskset", "xargs"))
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
    # 從別支檔拿的每一個名字（模組, 名字）→ 行號；整支拿來再點 ``模組.名字`` 的也算。
    taken: dict[tuple[str, str], int] = field(default_factory=dict)
    # 檔案最上層原封不動轉手的名字 →（真的來源, 原名）；``*`` 是整包轉手的那幾支。
    relays: dict[str, tuple[str, str]] = field(default_factory=dict)
    stars: list[str] = field(default_factory=list)
    # 看不出目的的啟動列：（行號, 那一行程式）。
    hidden: list[tuple[int, str]] = field(default_factory=list)
    # 這支檔的語法樹，後面接它用 ``python -c`` 跑的短程式。
    trees: list[ast.Module] = field(default_factory=list, repr=False)

    @property
    def is_blank(self) -> bool:
        """只有說明文字的套件門面：裡面沒有東西，不算一支要分類的檔。"""
        return self.is_package and not (self.imports or self.launches or self.symbols)

    def take(self, target: str, line: int, symbol: str) -> None:
        self.imports.setdefault(target, (line, set()))[1].add(symbol)


type Graph = dict[str, FileNode]


@dataclass(frozen=True)
class Known:
    """認得出來的模組，以及「檔名 → 哪幾支模組」（腳本路徑要對回模組）。"""

    modules: frozenset[str]
    by_file: Mapping[str, tuple[tuple[str, str], ...]]

    @classmethod
    def of(cls, modules: Iterable[str]) -> Known:
        files: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
        found = frozenset(modules)
        for module in sorted(found):
            files[module.rsplit(DOT, 1)[-1] + PYTHON_SUFFIX].append((module.replace(DOT, "/") + PYTHON_SUFFIX, module))
            files[INIT_NAME].append((f"{module.replace(DOT, '/')}/{INIT_NAME}", module))
        return cls(found, {name: tuple(rows) for name, rows in files.items()})

    def scripts(self, text: str) -> Iterator[str]:
        """一段文字裡的 ``.py`` 路徑對回哪幾支模組。只寫檔名、認不出是哪一支時，同名的全部算。

        中間的 ``./``、``../`` 先消掉；開頭還剩的 ``../`` 不知道從哪裡起算，拿掉之後照尾段認。
        """
        for token in _SCRIPT.findall(text):
            path = posixpath.normpath(token)
            while path.startswith("../"):
                path = path.removeprefix("../")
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


# ── 一支檔用到哪些名字 ──────────────────────────────────────────────────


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


# ── 名字從哪裡來：拿了哪支的哪個名字、轉了誰的手 ───────────────────────────


def _bindings(node: ast.stmt, rel: str, settings: dict[str, object],
              known: Collection[str]) -> Iterator[tuple[str, str, str]]:
    """一行 import 綁進來的每個名字：（這裡叫什麼, 模組, 原名）；拿整支模組的原名是 ``<整支>``。"""
    package = setting_text(settings, "package_name")
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(DOT)[0] == package:
                yield (alias.asname, alias.name, WHOLE_MODULE) if alias.asname else (package, package, WHOLE_MODULE)
        return
    if not isinstance(node, ast.ImportFrom) or escapes_root(node, rel, settings):
        return
    base = absolute_module(node, rel, settings) if node.level else (node.module or "")
    if base.split(DOT)[0] == package:
        for alias in node.names:
            inner = f"{base}{DOT}{alias.name}"
            yield (alias.asname or alias.name, inner, WHOLE_MODULE) if inner in known else (
                alias.asname or alias.name, base, alias.name)


def _home(node: ast.AST, homes: Mapping[str, str], known: Collection[str]) -> str:
    """這個式子是不是一支模組本身（別名、``包.模組`` 一路點下去）；不是就回空字串。"""
    if isinstance(node, ast.Name):
        return homes.get(node.id, "")
    if isinstance(node, ast.Attribute):
        inner = f"{_home(node.value, homes, known)}{DOT}{node.attr}"
        return inner if inner in known else ""
    return ""


def _trace_names(out: FileNode, tree: ast.Module, nodes: list[ast.AST], settings: dict[str, object],
                 known: Collection[str]) -> None:
    """填 ``taken`` 與 ``relays``：這支檔拿了別人的哪些名字，又把哪些原封不動轉出去。"""
    homes: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for bound, module, symbol in _bindings(node, out.rel, settings, known):
                if symbol == WHOLE_MODULE:
                    homes[bound] = module
                else:
                    out.taken.setdefault((module, symbol), node.lineno)
    if homes:
        for node in nodes:
            found = _keyed(node) if isinstance(node, ast.expr) else None
            module = _home(found[0], homes, known) if found else ""
            if found and module and isinstance(node, ast.expr) and f"{module}{DOT}{found[1]}" not in known:
                out.taken.setdefault((module, found[1]), node.lineno)

    def bind(node: ast.AST) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for bound, module, symbol in _bindings(node, out.rel, settings, known):
                if bound == "*":
                    out.stars.append(module)
                else:
                    out.relays[bound] = (module, symbol)

    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.relays.pop(item.name, None)
        elif isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
            keyed = _keyed(item.value)
            origin = out.relays.get(item.value.id) if isinstance(item.value, ast.Name) else (
                (_home(keyed[0], homes, known), keyed[1]) if keyed else None)
            for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                if isinstance(target, ast.Name):
                    out.relays.pop(target.id, None)
                    if origin is not None and origin[0]:
                        out.relays[target.id] = origin
        else:
            for node in ast.walk(item):
                bind(node)


def relayed(node: FileNode, graph: Graph) -> dict[tuple[str, str], int]:
    """這支檔拿的名字，隔著別支的轉手，真正來自哪支模組的哪個名字 → 行號。直接拿的那一站不算。"""
    out: dict[tuple[str, str], int] = {}
    for start, line in node.taken.items():
        queue = [start]
        for module, symbol in queue:
            via = graph.get(module)
            if via is None or symbol == WHOLE_MODULE:
                continue
            if symbol == "*":
                further = [*via.relays.values(), *((star, "*") for star in via.stars)]
            elif symbol in via.relays:
                further = [via.relays[symbol]]
            else:
                further = [(star, symbol) for star in via.stars if symbol not in via.symbols and star in graph
                           and (symbol in graph[star].symbols or graph[star].stars)]
            for hop in further:
                if hop not in queue:
                    queue.append(hop)
                    out.setdefault(hop, line)
    return out


# ── 啟動列看不看得出目的 ───────────────────────────────────────────────────


@dataclass
class _Scope:
    """一個作用域裡指定過的變數。參數、迴圈與 ``with`` 給的名字跑的時候才知道，記在 ``loose``。"""

    parent: _Scope | None = None
    is_class: bool = False
    assigned: dict[str, list[ast.expr]] = field(default_factory=dict)
    loose: set[str] = field(default_factory=set)

    def find(self, name: str) -> tuple[bool, ast.expr | None, _Scope]:
        """（有沒有綁過, 剛好綁過一次的那個值, 綁在哪一層）。內層的參數蓋掉外層同名的變數。"""
        scope: _Scope | None = self
        while scope is not None:
            if (name in scope.loose or name in scope.assigned) and (scope is self or not scope.is_class):
                values = scope.assigned.get(name, [])
                return True, values[0] if len(values) == 1 and name not in scope.loose else None, scope
            scope = scope.parent
        return False, None, self


def _calls_in_scope(node: ast.AST, scope: _Scope) -> Iterator[tuple[ast.Call, _Scope]]:
    """每一個呼叫，連同它住在哪個作用域；順路把變數記進作用域。"""
    inner = scope
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        scope.loose.add(node.name)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        inner = _Scope(scope, loose={arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg)})
    elif isinstance(node, (ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        inner = _Scope(scope, isinstance(node, ast.ClassDef))
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                scope.assigned.setdefault(target.id, []).append(node.value)
            else:
                scope.loose |= {name.id for name in ast.walk(target) if isinstance(name, ast.Name)}
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        scope.loose |= {name.id for name in ast.walk(node.target) if isinstance(name, ast.Name)}
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        scope.loose |= {name.id for name in ast.walk(node.optional_vars) if isinstance(name, ast.Name)}
    elif isinstance(node, ast.Call):
        yield node, scope
    for child in ast.iter_child_nodes(node):
        yield from _calls_in_scope(child, inner)


@dataclass(frozen=True)
class _Argv:
    """把一條命令列攤開來看：每一格是寫死的文字，還是跑的時候才知道（``None``）。"""

    bound: names.Names

    def words(self, node: ast.expr, scope: _Scope, depth: int = 0) -> list[str | None]:
        """攤成一格一格；看不懂的那一段放 ``None``。"""
        if depth > 8:
            return [None]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [part for item in node.elts for part in (
                self.words(item.value, scope, depth + 1) if isinstance(item, ast.Starred) else [self.text(item, scope)])]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return [*self.words(node.left, scope, depth + 1), *self.words(node.right, scope, depth + 1)]
        if isinstance(node, ast.Name):
            _bound, value, home = scope.find(node.id)
            if value is not None:
                return self.words(value, home, depth + 1)
        return [self.text(node, scope)]

    def text(self, node: ast.expr | None, scope: _Scope, depth: int = 0) -> str | None:
        """這一格是哪一段寫死的文字；跑的時候才知道的回 ``None``。"""
        if node is None or depth > 8:
            return None
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name):
            bound, value, home = scope.find(node.id)
            if bound:
                return self.text(value, home, depth + 1)
        found = self.bound.origin(node.func if isinstance(node, ast.Call) else node)
        origin = f"{found.module}{DOT}{found.name}" if found else ""
        if origin == "sys.executable":
            return "python"
        plain = isinstance(node, ast.Call) and len(node.args) == 1 and (
            origin in ("shutil.which", "pathlib.Path") or isinstance(node.func, ast.Name) and node.func.id == "str")
        return self.text(node.args[0], scope, depth + 1) if plain and isinstance(node, ast.Call) else None


# 啟動的目的：``-c`` 的程式文字、``-m`` 的模組名、腳本路徑。
_CODE, _MODULE, _PATH = "-c", "-m", "腳本"


def _python_aim(words: list[str | None]) -> tuple[str, str] | None:
    """``python`` 後面跑的是什麼。``-W``、``-X`` 會吃掉下一格；短選項可以黏在一起寫（``-Im 模組``、``-Wignore``）。"""
    index = 1
    while index < len(words):
        word = words[index]
        if word is None or word == "-":
            return None
        if not word.startswith("-"):
            return _PATH, word
        index += 2 if word == "--check-hash-based-pycs" else 1
        for at, letter in enumerate("" if word.startswith("--") else word[1:], start=2):
            glued = word[at:]
            if letter in "cm":
                value = glued or (words[index] if index < len(words) else None)
                return None if value is None else (f"-{letter}", value)
            if letter in "WX":
                index += not glued
                break
    return None


def _is_python(word: str | None) -> bool:
    return word is not None and word.rsplit("/", 1)[-1].startswith("python")


def _aims(words: list[str | None]) -> tuple[bool, list[tuple[str, str]]]:
    """一條命令列看不看得出跑的是誰，以及裡面每一個 ``python`` 的目的。"""
    if not words or words[0] is None:
        return False, []
    if _is_python(words[0]) and " " not in words[0]:
        aim = _python_aim(words)
        return aim is not None, [aim] if aim else []
    inner: list[tuple[str, str]] = []
    clear = words[0].rsplit("/", 1)[-1] not in _WRAPPERS or None not in words
    for index, word in enumerate(words):
        if word is not None and " " in word.strip():  # 整條寫成一段文字：照殼層的規則拆開再看
            try:
                inner += _aims(list(shlex.split(word)))[1]
            except ValueError:
                clear = False
        elif index and _is_python(word):
            aim = _python_aim(words[index:])
            inner += [aim] if aim else []
    return clear, inner


def _launch_rows(tree: ast.Module, nodes: list[ast.AST]) -> Iterator[tuple[ast.Call, bool, list[tuple[str, str]], str]]:
    """每一列啟動：（呼叫, 看不看得出目的, 目的, 寫死的工作目錄）。"""
    homes = {alias.name.split(DOT)[0] for node in nodes if isinstance(node, ast.Import) for alias in node.names}
    homes |= {(node.module or "").split(DOT)[0] for node in nodes if isinstance(node, ast.ImportFrom)}
    called = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    called |= {alias.name for node in nodes if isinstance(node, ast.ImportFrom) for alias in node.names}
    if not homes & _LAUNCH_HOMES or not called & _LAUNCH_WAYS:
        return
    bound = names.resolve(tree)
    argv = _Argv(bound)
    for node, scope in list(_calls_in_scope(tree, _Scope())):
        found = bound.origin(node.func)
        origin = f"{found.module}{DOT}{found.name}" if found else ""
        if origin not in LAUNCHERS:
            continue
        given = [word.value for word in node.keywords if word.arg in ("args", "command", "cmd", "mod_name", "path_name")]
        packed = [arg for arg in node.args if isinstance(arg, (ast.List, ast.Tuple))]
        cwd = next((argv.text(word.value, scope) for word in node.keywords if word.arg == "cwd"), None)
        first = (node.args or given)[:1]
        if origin.startswith("runpy."):
            yield node, any(argv.text(word, scope) is not None for word in first), [], ""
        elif origin.startswith(("os.exec", "os.spawn", "os.posix_spawn", "asyncio.create_subprocess_exec")):
            loose = ast.List(elts=list(node.args[1:] if origin.startswith("os.spawn") else node.args))
            yield node, *_aims(argv.words(packed[0] if packed else loose, scope)), cwd or ""
        else:
            yield node, *(_aims(argv.words(first[0], scope)) if first else (False, [])), cwd or ""


def _record_launches(out: FileNode, tree: ast.Module, nodes: list[ast.AST], settings: dict[str, object], known: Known) -> None:
    """啟動列的目的收進 ``launches``；``-c`` 的短程式剖開來，當成這支檔自己寫的一段；看不出來的收進 ``hidden``。"""
    for node, clear, aims, cwd in _launch_rows(tree, nodes):
        targets: set[str] = set()
        for kind, text in aims:
            if kind != _CODE:
                targets |= {name for name in (text, f"{text}{DOT}__main__") if name in known.modules}
                # 換了工作目錄，``-m 模組`` 認的是那個資料夾裡的檔：換成路徑再接起來認
                script = text if kind == _PATH else text.replace(DOT, "/") + PYTHON_SUFFIX if cwd else ""
                targets |= set(known.scripts(posixpath.join(cwd, script)))
            else:
                try:
                    code = ast.parse(text)
                except (SyntaxError, ValueError):
                    clear = False
                    continue
                part = file_node(code, out.rel, settings, known)
                targets |= {*part.imports, *part.launches}
                for word in (*part.words, *part.symbols):
                    out.words.setdefault(word, node.lineno)
                for name in part.taken:
                    out.taken.setdefault(name, node.lineno)
                out.trees += part.trees
                clear = clear and not part.hidden
        for target in sorted(targets - {out.name}):
            out.launches.setdefault(target, node.lineno)
        if not clear:
            out.hidden.append((node.lineno, ast.unparse(node)))


def file_node(tree: ast.Module, rel: str, settings: dict[str, object], known: Known) -> FileNode:
    """走一遍語法樹，收這支檔的線、符號、名字與字串。只讀不載入。"""
    name, is_package = module_name(rel, settings)
    out = FileNode(name, rel, is_package, trees=[tree])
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
        elif isinstance(node, ast.JoinedStr):  # 中間填什麼不知道，前後寫死的部分接起來看（路由那一類）
            out.strings.append((node.lineno, "".join(
                part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "{}" for part in node.values)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out.strings.append((node.lineno, node.value))
            spelled = [found for found in dotted.findall(node.value) if found in known.modules]
            for target in (*spelled, *known.scripts(node.value)):
                if target != name:
                    out.launches.setdefault(target, node.lineno)
    _trace_names(out, tree, nodes, settings, known.modules)
    _record_launches(out, tree, nodes, settings, known)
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
                       | {module_name(rel, settings)[0] for rel in gone})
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
