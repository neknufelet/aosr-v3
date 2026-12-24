"""雲端 verify 的三檔位：照真實 git 差異分 docs（純文件）、gui（畫面與考卷）、full（全套），並列出窄檔位要跑的考卷。

* 白名單、共用底座與門檻都登記在 ``governance/verify-shards.toml`` 的 ``[tiers]``，這裡沒有預設值。
* 每個改到的檔只有兩種結局：被一條具名規則收下，或整跑升 full。讀不到差異、範圍對不上也一律 full。
* 前置工作與收尾 ``verify`` 用同一支、對同一顆提交各算一次；收尾不信前置報的檔位。
"""
from __future__ import annotations

import ast
import re
import warnings
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath

from governance.exit_codes import ToolBroken
from governance.git_range import BASE_ENV, HEAD_ENV, PULL_REQUEST_EVENT, DiffEntry, parse_diff
from governance.pin_tests import imported
from governance.test_picker.calls import Wiring, touched, wiring
from governance.test_picker.git_tree import GitError, GitTree
from governance.test_picker.manual import MAPPING, ManualMap, matches
from governance.test_picker.relationships import WORD, family, matching_names, module_name, plain_path
from governance.test_picker.scripts import BROWSER_CALLS, global_names, is_snippet, page_names
from governance.verify_shards import Registry, Tiers

FULL, DOCS, GUI = 'full', 'docs', 'gui'
TESTS_ROOT = 'tests/'
PRODUCT_ROOT = 'src/'
PAPERS = 'docs'
# 只收內容改過與新增；刪除、改名、複製、型別變更（檔變成連結）的考卷與畫面檔一律升 full。
PLAIN_STATUSES = {'A', 'M'}
# 裁判自己（登記簿、檢查程式、工作流程）改了一律全套，不看白名單：不然同一支改動可以先加寬白名單再收下自己。
RULERS = ('governance/', '.github/')
# 考卷檔裡（含說明文字與註解）寫出的完整文件路徑。
PAPER_PATH = re.compile(r'(?<![\w./-])(?:\./)*(docs/[\w./-]+\.(?:md|markdown))(?![\w-])', re.ASCII)
CODE_SUFFIXES = ('.py', '.js', '.css', '.html')


class Escalate(Exception):
    """窄檔位講不出該跑什麼：理由寫進計畫，整跑升 full。"""


def full(reason: str) -> dict[str, object]:
    return {'tier': FULL, 'reason': reason, 'tests': []}


def validate_plan(raw: object) -> dict[str, object]:
    """計畫的形狀；full 不帶清單，窄檔位的清單非空、排序、不重複、都是考卷檔。"""
    if not isinstance(raw, dict) or raw.keys() != {'tier', 'reason', 'tests'}:
        raise ToolBroken(f'檔位計畫欄位不完整：{raw!r}'[:300])
    tier, reason, tests = raw['tier'], raw['reason'], raw['tests']
    if tier not in (FULL, DOCS, GUI) or not isinstance(reason, str) or not reason.strip():
        raise ToolBroken(f'檔位計畫的檔位或理由不認得：{tier!r}、{reason!r}')
    if not isinstance(tests, list) or any(not isinstance(test, str) for test in tests):
        raise ToolBroken('檔位計畫的考卷清單必須是字串清單')
    if (tier == FULL) != (not tests):
        raise ToolBroken(f'檔位 {tier} 的考卷清單不對：full 不帶清單，窄檔位不准空白（實際 {len(tests)} 支）')
    if tests != sorted(set(tests)):
        raise ToolBroken('檔位計畫的考卷清單必須排序且不重複')
    return raw


def cloud_test(path: str) -> bool:
    """雲端會收的考卷：tests/ 底下的 test_*.py；slow_*.py 由驗收者在本機跑。"""
    return path.startswith(TESTS_ROOT) and PurePosixPath(path).match('test_*.py')


@dataclass(frozen=True)
class Facts:
    """一支考卷樹 Python 檔提到什麼：匯入的模組、字串裡的字、程式（不含說明文字）裡的字、寫出的完整文件路徑、
    交給瀏覽器的程式片段、掃不掃程式樹。"""
    imports: frozenset[str]
    words: frozenset[str]
    code_words: frozenset[str]
    papers: frozenset[str]
    snippets: tuple[str, ...]
    scans_code: bool


def _scans(node: ast.Call) -> bool:
    return (isinstance(node.func, ast.Attribute) and node.func.attr in {'glob', 'rglob'}
            and any(isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.endswith(CODE_SUFFIXES)
                    for part in node.args for arg in ast.walk(part)))


def _parsed(source: str, path: str) -> ast.Module:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            return ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        raise Escalate(f'{path} 剖不開，講不出它跟誰有關：{exc}') from exc


def _strings(call: ast.Call) -> set[int]:
    """瀏覽器執行呼叫裡的字串節點。"""
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in BROWSER_CALLS:
        return set()
    return {id(part) for arg in [*call.args, *(item.value for item in call.keywords)] for part in ast.walk(arg)
            if isinstance(part, ast.Constant | ast.JoinedStr)}


def read_facts(source: str, path: str) -> Facts:
    tree = _parsed(source, path)
    prose: set[int] = set()  # 單獨成句的字串是說明文字，不是程式會讀的路徑；外層先走到，所以走一遍就夠
    imports: list[ast.stmt] = []
    words: set[str] = set()
    code: set[str] = set()
    snippets: list[str] = []
    run: set[int] = set()     # 執行呼叫裡的字串
    pieces: set[int] = set()  # f 字串拆開的片段，已經跟著整串看過
    scans = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            prose.add(id(node.value))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pytest_plugins' for t in node.targets):
            # 外掛清單是用字串匯入：conftest 這樣掛上的檔就是共用底座。
            imports += [ast.Import([ast.alias(part.value)]) for part in ast.walk(node.value)
                        if isinstance(part, ast.Constant) and isinstance(part.value, str)]
        elif isinstance(node, ast.Call):
            scans = scans or _scans(node)
            run |= _strings(node)
        elif isinstance(node, ast.JoinedStr):
            pieces |= {id(part) for part in node.values}
            whole = ''.join(str(part.value) if isinstance(part, ast.Constant) else ' "" ' for part in node.values)
            if is_snippet(whole, run=id(node) in run):
                snippets.append(whole)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found = {plain_path(word) for word in WORD.findall(node.value)}
            words |= found
            if id(node) not in prose:
                code |= found
                if id(node) not in pieces and is_snippet(node.value, run=id(node) in run):
                    snippets.append(node.value)
    names = imported(ast.Module(body=imports, type_ignores=[]), module_name(path))
    papers = {plain_path(word) for word in PAPER_PATH.findall(source)}
    return Facts(frozenset(names), frozenset(words), frozenset(code), frozenset(papers), tuple(snippets), scans)


def mentions(facts: Facts, path: str, *, code_only: bool = False) -> bool:
    """直接匯入，或字串寫出模組名、完整路徑、路徑尾段（含單獨檔名）。"""
    module = module_name(path).removesuffix('.__init__') if path.endswith('.py') else ''
    if module and any(name == module or name.startswith(f'{module}.') for name in facts.imports):
        return True
    words = facts.code_words if code_only else facts.words
    return any(path == word or path.endswith(f'/{word.lstrip("/")}')
               or (module and (word == module or word.startswith(f'{module}.')))
               for word in words if word.strip('/'))


@dataclass
class Picker:
    """對一顆提交挑考卷；同一顆提交、同一份登記簿永遠挑出同一批。"""
    git: GitTree
    head: str
    tiers: Tiers
    before: str | None = None  # 改動前那一側：拿掉的名字考卷可能還在用
    files: dict[str, str] = field(default_factory=dict)
    facts: dict[str, Facts] = field(default_factory=dict)
    users: dict[str, set[str]] = field(default_factory=dict)
    wires: dict[str, Wiring] = field(default_factory=dict)
    manual: ManualMap = field(default_factory=lambda: ManualMap(MAPPING))

    def __post_init__(self) -> None:
        self.files = self.git.files(self.head)
        self.facts = {path: read_facts(self.git.blob(oid), path) for path, oid in sorted(self.files.items())
                      if path.startswith(TESTS_ROOT) and path.endswith('.py')}
        self.users = {path: set() for path in self.facts}
        modules = {module_name(path).removesuffix('.__init__'): path for path in self.facts}
        names: dict[str, set[str]] = {}
        for path in self.facts:
            name = PurePosixPath(path)
            for word in {name.stem, name.name, path, module_name(path)}:
                names.setdefault(word, set()).add(path)
        for path, facts in self.facts.items():
            targets = {modules[name] for name in facts.imports & modules.keys()}
            # conftest 用字串列考卷名是排程與時限，不是用它；只有真的匯入才算底座的一部分。
            if not matches(path, self.tiers.shared):
                for word in facts.code_words & names.keys():
                    targets |= names[word]
            for target in targets - {path}:
                self.users[target].add(path)

    @property
    def tests(self) -> set[str]:
        return {path for path in self.files if cloud_test(path)}

    def reached(self, path: str) -> set[str]:
        """經匯入或探針名用到這支檔的雲端考卷；經輔助檔往外追，追到考卷為止。conftest 用到就是共用底座。"""
        found: set[str] = set()
        seen = {path}
        pending = deque([path])
        while pending:
            for user in self.users.get(pending.popleft(), set()) - seen:
                seen.add(user)
                if matches(user, self.tiers.shared):
                    raise Escalate(f'{path} 被共用底座 {user} 用到')
                if cloud_test(user):
                    found.add(user)
                else:
                    pending.append(user)
        return found

    def _wiring(self, path: str) -> Wiring:
        if path not in self.wires:
            self.wires[path] = wiring(_parsed(self.git.blob(self.files[path]), path), module_name(path))
        return self.wires[path]

    def carried(self, path: str) -> set[str]:
        """:meth:`reached` 之外，經中間考卷的函式轉一手才用到這支檔的考卷（只算真的用到的名字）。"""
        found = self.reached(path)
        # 每支檔有哪些名字跟著變；None 是整支。改到的檔、用到它的輔助檔都當整支變。
        changed: dict[str, frozenset[str] | None] = {path: None}
        pending = deque([path])
        while pending:
            source = pending.popleft()
            names, stem = changed[source], PurePosixPath(source)
            spellings = {stem.stem, stem.name, source, module_name(source)}
            for user in sorted(self.users.get(source, set()) - {path}):
                moved = touched(self._wiring(user), module_name(source), names, spellings)
                if moved is not None and not moved:
                    continue
                if matches(user, self.tiers.shared):
                    raise Escalate(f'{path} 被共用底座 {user} 用到')
                if not cloud_test(user):
                    moved = None
                known = changed.get(user, frozenset())
                merged = None if moved is None or known is None else known | moved
                if user not in changed or merged != known:
                    changed[user] = merged
                    pending.append(user)
        return found | {user for user in changed if cloud_test(user)} - {path}

    def for_test_file(self, path: str) -> set[str]:
        """改到考卷樹的檔：考卷本身加上用到它的考卷；用的人太多就是共用底座，它自己是考卷也一樣。"""
        if path not in self.facts:
            found = {test for name, facts in self.facts.items() if mentions(facts, path)
                     for test in self._through(name, path, strict=True)}
            if not found:
                raise Escalate(f'{path} 找不到讀它的考卷')
            return found
        found = self.carried(path)
        if len(found) > self.tiers.shared_users:
            raise Escalate(f'{path} 是共用底座（{len(found)} 支考卷用到，門檻 {self.tiers.shared_users}）')
        if cloud_test(path):
            return found | {path}
        if not found and not PurePosixPath(path).match('slow_*.py'):
            raise Escalate(f'{path} 找不到用到它的考卷')
        return found

    def _through(self, name: str, path: str, *, strict: bool) -> set[str]:
        """提到這個檔的考卷；由輔助檔提到時算輔助檔的使用者，但人人都經過的輔助檔分不出誰相關。"""
        if cloud_test(name):
            return {name}
        try:
            if matches(name, self.tiers.shared):
                raise Escalate(f'{path} 被共用底座 {name} 用到')
            found = self.reached(name)
            if len(found) > self.tiers.shared_users:
                raise Escalate(f'{path} 經共用輔助檔 {name} 影響 {len(found)} 支考卷')
        except Escalate:
            if strict:
                raise
            return set()
        return found

    def for_gui_file(self, path: str) -> set[str]:
        """直接匯入或寫出檔名的考卷；一支都沒有就往引用它的畫面檔找，再沒有就升 full。

        檔名相近、人工對照、直接呼叫腳本裡名字的考卷只加不減，不讓往上找提早停。
        """
        seen = {path}
        level = [path]
        found = {test for test in self.tests if matching_names(family(path), family(test))} | self.callers(path)
        while level:
            for tests in self.manual.associations(set(level), self.tests, scan=False).values():
                found |= tests.keys()
            direct = {test for target in level for name, facts in self.facts.items() if mentions(facts, target)
                      for test in self._through(name, target, strict=False)}
            if direct:
                return found | direct
            level = sorted({user for target in level for user in self._gui_users(target)} - seen)
            seen.update(level)
        if not found:
            raise Escalate(f'{path} 找不到直接相關的考卷，沿引用它的畫面檔往上也沒有')
        return found

    def callers(self, path: str) -> set[str]:
        """在瀏覽器裡直接呼叫或改寫這支腳本全域名字的考卷；改動前後兩側的名字都算，改名時還在用舊名的才挑得到。"""
        if not path.endswith('.js'):
            return set()
        names = global_names(self.git.blob(self.files[path])) if path in self.files else set()
        if self.before is not None and (old := self.git.files(self.before).get(path)):
            names |= global_names(self.git.blob(old))
        if not names:
            return set()
        spoken = re.compile(rf"(?<![\w$])(?:{'|'.join(map(re.escape, sorted(names)))})(?![\w$])")
        return {test for name, facts in self.facts.items()
                if any(spoken.search(snippet) and names & page_names(snippet) for snippet in facts.snippets)
                for test in self._through(name, path, strict=False)}

    def _gui_users(self, path: str) -> set[str]:
        """gui 底下提到這個檔的程式、頁面與腳本。"""
        name = PurePosixPath(path)
        module = module_name(path) if path.endswith('.py') else ''
        # 模組前面常接著套件名與點（``aosr.gui.zone_limits``），靜態檔前面不會。
        pattern = re.compile(rf'(?<![\w{"" if module else "."}-]){re.escape(name.stem if module else name.name)}(?![\w-])')
        suffixes = ('.py',) if module else CODE_SUFFIXES
        folder = f'{PRODUCT_ROOT}aosr/gui/'
        return {other for other, oid in self.files.items()
                if other != path and other.startswith(folder) and other.endswith(suffixes)
                and '/vendor/' not in other and pattern.search(self.git.blob(oid))}

    def for_paper(self, path: str) -> set[str]:
        """程式碼裡寫出這份文件的考卷、任何地方（含說明文字與註解）引用它完整路徑的考卷，加人工對照（例如目錄釘住決策紙行號）。"""
        found = set(self.manual.associations({path}, self.tests, scan=False).get(path, {}))
        for name, facts in self.facts.items():
            read = mentions(facts, path, code_only=True)
            if read or path in facts.papers:
                # 只是引用的輔助檔不當共用底座：文件改字不會改變它的行為。
                found |= self._through(name, path, strict=read)
        return found

    def paper_scanners(self) -> set[str]:
        """不指名單一份、而是照資料夾或樣式讀 docs/ 的考卷：任何文件改動都要跑。"""
        return {test for name, facts in self.facts.items()
                if any(word.split('/', 1)[0] == PAPERS and not PurePosixPath(word).suffix for word in facts.code_words)
                for test in self._through(name, PAPERS, strict=True)}

    def code_scanners(self) -> set[str]:
        """用樣式列舉程式檔的考卷（掃整棵產品樹或考卷樹）：任何程式或考卷改動都要跑。"""
        return {test for name, facts in self.facts.items() if facts.scans_code
                for test in self._through(name, TESTS_ROOT, strict=True)}

    def always(self) -> set[str]:
        """治理層考卷每檔位全跑；住哪個資料夾由登記簿說。"""
        return {path for path in self.tests if PurePosixPath(path).parent.as_posix() == self.tiers.always}


def classify(entries: list[DiffEntry], tiers: Tiers) -> str:
    """全部落在文件白名單是 docs；再加畫面與考卷是 gui；其他一律升 full。"""
    if not entries:
        raise Escalate('差異是空的，講不出改了什麼')
    paths = sorted({path for entry in entries for path in entry.sides})
    rulers = [path for path in paths if path.startswith(RULERS)]
    if rulers:
        raise Escalate(f'{rulers[0]!r} 等 {len(rulers)} 個檔是裁判自己')
    papers = {path for path in paths if matches(path, tiers.docs)}
    outside = [path for path in paths if path not in papers and not matches(path, tiers.gui)]
    if outside:
        raise Escalate(f'{outside[0]!r} 等 {len(outside)} 個檔不在文件與畫面白名單')
    formats = [path for path in paths if path not in papers and matches(path, tiers.formats)]
    if formats:
        raise Escalate(f'{formats[0]!r} 是存檔或讀回格式，或畫面設定檔')
    shared = [path for path in paths if path not in papers and matches(path, tiers.shared)]
    if shared:
        raise Escalate(f'{shared[0]!r} 是共用底座')
    odd = [entry for entry in entries if entry.status not in PLAIN_STATUSES
           and (entry.status == 'T' or not papers.issuperset(entry.sides))]
    if odd:
        raise Escalate(f'{odd[0].sides[0]!r} 是刪除、改名或型別變更（{odd[0].status}）')
    return DOCS if papers.issuperset(paths) else GUI


def pick(picker: Picker, paths: list[str], tier: str) -> list[str]:
    """窄檔位要跑的完整清單：治理層全部、掃樹的考卷，加逐檔挑出來的。"""
    tiers = picker.tiers
    chosen = picker.always()
    papers = [path for path in paths if matches(path, tiers.docs)]
    if papers:
        chosen |= picker.paper_scanners()
    for path in papers:
        chosen |= picker.for_paper(path)
    if tier == GUI:
        chosen |= picker.code_scanners()
        for path in paths:
            if path in papers:
                continue
            chosen |= picker.for_test_file(path) if path.startswith(TESTS_ROOT) else picker.for_gui_file(path)
    return sorted(chosen & picker.tests)


def _entries(git: GitTree, *ranges: tuple[str, str]) -> list[DiffEntry]:
    entries: list[DiffEntry] = []
    for base, head in ranges:
        entries += parse_diff(git.run('diff', '--name-status', '-z', '-M', '--no-relative', base, head, '--'))
    return entries


def _regular(git: GitTree, head: str, paths: set[str]) -> None:
    """白名單裡的檔也必須是一般檔案：連結會讓內容指到白名單外。"""
    for row in filter(None, git.run('ls-tree', '-r', '-z', head).split('\0')):
        fields, path = row.split('\t', 1)
        if path in paths and fields.split()[0] not in {'100644', '100755'}:
            raise Escalate(f'{path} 不是一般檔案（{fields.split()[0]}）')


def pull_request_entries(git: GitTree, base: str, tip: str) -> list[DiffEntry]:
    """被考的樹是合併提交：它相對主線那一側的差異，聯集分支從共同起點以來的差異。範圍對不上就升 full。"""
    parents = git.run('rev-list', '--parents', '-n', '1', 'HEAD').split()[1:]
    if len(parents) != 2 or parents[1] != tip:
        raise Escalate(f'被考的提交不是主線與 {tip[:9]} 的合併提交')
    return _entries(git, (parents[0], 'HEAD'), (git.merge_base(base, tip), tip))


def decide(git: GitTree, registry: Registry, event: str, env: Mapping[str, str]) -> dict[str, object]:
    """整跑唯一的檔位計畫。講不出來一律 full 並寫明理由，不准悄悄降級。"""
    if event != PULL_REQUEST_EVENT:
        return full(f'{event or "沒有事件名"} 一律全套')
    if registry.tiers is None:
        return full('登記簿沒有 [tiers]')
    try:
        base, tip = env.get(BASE_ENV, '').strip(), env.get(HEAD_ENV, '').strip()
        if not base or not tip:
            raise Escalate(f'缺 {BASE_ENV} 或 {HEAD_ENV}，拿不到完整差異')
        entries = pull_request_entries(git, base, tip)
        return narrow(git, 'HEAD', entries, registry, before='HEAD^1')
    except (Escalate, GitError, ToolBroken, OSError, ValueError) as exc:
        return full(f'升全套：{exc}'[:500])


def narrow(git: GitTree, head: str, entries: list[DiffEntry], registry: Registry,
           before: str | None = None) -> dict[str, object]:
    """分檔位並挑考卷；挑不滿每片一支也升 full（空參數檔會跑全套）。``before`` 是改動前那一側。"""
    if registry.tiers is None:
        raise Escalate('登記簿沒有 [tiers]')
    tier = classify(entries, registry.tiers)
    live = sorted({entry.new for entry in entries if entry.new})
    _regular(git, head, set(live))
    gone = sorted({path for entry in entries for path in entry.sides} - set(live))
    tests = pick(Picker(git, head, registry.tiers, before), live + gone, tier)
    if len(tests) < len(registry.shards):
        raise Escalate(f'只挑到 {len(tests)} 支，不夠 {len(registry.shards)} 片各一支')
    return validate_plan({'tier': tier, 'reason': f'{len(live) + len(gone)} 個檔都在 {tier} 白名單', 'tests': tests})


def narrowed(registry: Registry, tests: set[str]) -> Registry:
    """窄檔位的登記簿：群組與分散清單只留挑到的考卷，分配與裁判照用同一套。"""
    groups = tuple(replace(group, files=tuple(file for file in group.files if file in tests)) for group in registry.groups)
    spread = tuple(replace(item, files=tuple(file for file in item.files if file in tests)) for item in registry.spread)
    return replace(registry, groups=tuple(group for group in groups if group.files),
                   spread=tuple(item for item in spread if item.files))
