"""考卷檔不准再多借別支考卷檔：這一趟帶進來的改動裡，誰多匯入了一支考卷就紅（#2234）。

共用的東西放 ``tests/**/_*.py``。瀏覽器夾具與開頁在 tests/engine/_gui_browser_base.py，控制組結果在 tests/engine/_scheme_control_base.py。
舊的互借可以留、可以刪、可以跟著搬家，不准多。沒有名單、沒有例外；輔助檔替人轉手借考卷也算借。

* 比哪一段：合併請求比「主線那一側 → 簽出的樹」；推上主線比 ``HEAD~1 → HEAD``；本機比「跟遠端主線的分岔點 → 磁碟上的檔」，
  還沒提交、還沒 ``git add`` 的也算。沒有上一顆的提交當成從零開始，裡面每一筆都算新借。範圍算不出來、檔案剖不開就直接丟錯，不當成沒事。
* 誰是考卷：``tests/`` 底下的 ``test_*.py``、``*_test.py``、``slow_*.py``（慢速考卷，合併前在本機跑）。只認那一版樹裡真的有的檔，
  所以輔助檔裡叫 ``test_room`` 的東西不會誤認。只新增被借的那一支、來借的沒動，也算新借。
* 符號連結：看它指到的那一支檔的內容；輔助檔連到考卷、或一路連過去時經過考卷，也算借。指不到倉庫裡的檔（斷了、繞圈、跳出去、絕對路徑、指到資料夾）就丟錯。
* 搬家：同檔名剛好少一支、多一支就是搬家；其餘照 git 的相似度（20% 起）。兩邊的借都照新名字比。
* 看不到的：用字串匯入（``import_module``、``pytest_plugins``）；早就在轉手的輔助檔再多一個人用。
* 會當成新借的：把小考卷併進另一支、把刪掉的互借整筆還原；有舊檔只寫檔名借考卷，又在別的資料夾加一支同名的。都要改成從輔助檔拿。
"""
from __future__ import annotations

import ast
import importlib.util
import os
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import pytest

from governance.git_range import BASE_ENV, EVENT_ENV, HEAD_ENV, PULL_REQUEST_EVENT, parse_diff
from governance.pin_tests import imported
from governance.test_picker.git_tree import GitError, GitTree, paths as split_paths
from governance.test_picker.relationships import module_name
from tests.conftest import GitSandbox

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = ("test_*.py", "*_test.py", "slow_*.py")
# 本機的 main 常常落後，工作樹又一律從遠端主線開，所以先問遠端那一個。
MAINLINES = ("refs/remotes/origin/main", "refs/heads/main")


def _range(git: GitTree, env: Mapping[str, str]) -> tuple[str | None, str | None]:
    """（舊的那一顆, 新的那一顆）。舊的是 None：沒有上一顆；新的是 None：看磁碟上的檔。"""
    event, base = env.get(EVENT_ENV, ""), env.get(BASE_ENV, "")
    parents = git.run("rev-list", "--parents", "-n", "1", "HEAD").split()[1:]
    if event == "push":
        return (parents[0] if parents else None), "HEAD"
    if event == PULL_REQUEST_EVENT:
        if len(parents) == 2 and parents[1] == env.get(HEAD_ENV):
            return parents[0], None  # 雲端簽出的是主線與分支的合併提交
        if not base:
            raise GitError(f"合併請求沒有給 {BASE_ENV}，不知道要跟誰比")
    if not base:
        known = git.run("for-each-ref", "--format=%(refname)", *MAINLINES).split()
        base = next((ref for ref in MAINLINES if ref in known), "")
        if not base:
            raise GitError(f"{'、'.join(MAINLINES)} 都沒有，不知道要跟誰比")
    return git.merge_base(base, "HEAD"), None


class Source(NamedTuple):
    text: str
    trail: tuple[str, ...]  # 從自己走到內容住的那一支，路上經過的每一條連結與最後那一支檔；不是連結就只有自己


def _followed(path: str, links: Mapping[str, str], files: Collection[str]) -> tuple[str, ...]:
    """符號連結一路經過哪些連結、最後（末一個）指到倉庫裡的哪一支檔。路上的資料夾本身是連結也照走；走不到就丟錯，不拿連結的字當內容。"""
    folders = {str(folder) for name in (*files, *links) for folder in PurePosixPath(name).parents}
    waiting, here, trail = path.split("/")[::-1], list[str](), list[str]()
    while waiting:
        if here and "/".join(here) not in folders:
            raise GitError(f"{path} 是符號連結，路上的 {'/'.join(here)} 不是倉庫裡的資料夾")
        part = waiting.pop()
        if part == ".." and not here:
            raise GitError(f"{path} 是符號連結，跳出了倉庫")
        if part == "..":
            here.pop()
        elif part not in ("", "."):
            here.append(part)
        target = links.get("/".join(here))
        if target is not None:
            trail.append("/".join(here))
            if target.startswith("/") or len(trail) > 40:  # 跟作業系統一樣，跳四十次還沒到就當成繞圈
                raise GitError(f"{path} 是符號連結，{'/'.join(here)} 指到絕對路徑或繞圈：{target}")
            here.pop()
            waiting += target.split("/")[::-1]
    if "/".join(here) not in files:
        raise GitError(f"{path} 是符號連結，指到的 {'/'.join(here) or '.'} 不是倉庫裡的檔")
    return (*trail, "/".join(here))


def _sources(git: GitTree, commit: str | None) -> dict[str, Source]:
    """那一顆提交（None 是磁碟）裡 ``tests/`` 底下每一支 .py。``tests/`` 底下的連結一條都不准指到別的地方去：
    連到資料夾的那種，裡面的考卷匯入得到、清單上卻看不到。"""
    links, files = dict[str, str](), dict[str, str]()  # 連結對目標；檔對 git 物件（磁碟上的沒有）
    if commit is None:
        for path in split_paths(git.run("ls-files", "--cached", "--others", "--exclude-standard", "-z")):
            if (git.root / path).is_symlink():
                links[path] = os.readlink(git.root / path)  # noqa: PTH115  # expires=2027-12-31 reason=Path.readlink 會吃掉尾巴的斜線，跟 git 存的原文對不上
            elif (git.root / path).is_file():  # 刪了還沒 add 的，清單上還有
                files[path] = ""
    else:
        for row in split_paths(git.run("ls-tree", "-r", "-z", commit)):
            fields, path = row.split("\t", 1)
            mode, kind, oid = fields.split()
            if mode == "120000":
                links[path] = git.blob(oid)
            elif kind == "blob":
                files[path] = oid
    trails = {path: (path,) for path in files} | {path: _followed(path, links, files) for path in links if path.startswith("tests/")}
    return {path: Source((git.root / trail[-1]).read_text(encoding="utf-8") if commit is None else git.blob(files[trail[-1]]), trail)
            for path, trail in trails.items() if path.startswith("tests/") and path.endswith(".py")}


def _by_name(paths: Iterable[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in paths:
        found.setdefault(PurePosixPath(path).name, []).append(path)
    return found


def _moved(git: GitTree, base: str, head: str | None, old: Iterable[str], new: Iterable[str]) -> dict[str, str]:
    """搬了家的檔：舊路徑對新路徑。先認檔名：小檔搬家又改匯入，相似度常常比不過隔壁那支長得像的。"""
    gone, came = _by_name(set(old) - set(new)), _by_name(set(new) - set(old))
    same = {gone[name][0]: came[name][0] for name in gone.keys() & came.keys() if len(gone[name]) == len(came[name]) == 1}
    rows = git.run("diff", "--name-status", "-z", "-M20%", "--no-relative", base, *([head] if head else []), "--", "tests")
    return same | {item.old: item.new for item in parse_diff(rows)
                   if item.status.startswith("R") and item.old not in same and item.new not in same.values()}


def _tests(paths: Iterable[str]) -> dict[str, set[str]]:
    """考卷的模組名對路徑。pytest 把 conftest 與考卷所在的資料夾也放進搜尋路徑，所以從哪一層起算的短名都登記：
    ``tests.engine.test_x``、``engine.test_x``、``test_x``。不同資料夾湊出同一個短名時講不出是哪一支，就每一支都算。"""
    found: dict[str, set[str]] = {}
    for path in paths:
        if any(PurePosixPath(path).match(shape) for shape in TEST_FILES):
            parts = module_name(path).split(".")
            for start in range(len(parts)):
                found.setdefault(".".join(parts[start:]), set()).add(path)
    return found


def _borrowed(text: str, path: str, tests: Mapping[str, set[str]]) -> set[str]:
    module = module_name(path)
    # 往上超過最頂層的相對匯入 Python 自己會丟錯，什麼都借不到；``imported`` 會把它剩下的名字當成只寫檔名的匯入，先拿掉。
    says: list[ast.stmt] = [node for node in ast.walk(ast.parse(text, filename=path)) if isinstance(node, ast.Import)
            or (isinstance(node, ast.ImportFrom) and node.level < len(module.split(".")))]
    names = imported(ast.Module(body=says, type_ignores=[]), module)
    return {test for name in names & tests.keys() for test in tests[name]} - {path}


def _uses(path: str, source: Source, tests: Mapping[str, set[str]]) -> set[str]:
    """這一支借了哪些考卷：匯入的，加上它自己是符號連結時一路經過的考卷。"""
    linked = {one for one in source.trail if one in tests.get(module_name(one), set())}
    return _borrowed(source.text, path, tests) | (linked - {path})


def new_borrows(root: Path, env: Mapping[str, str]) -> list[str]:
    with GitTree(root) as git:
        base, head = _range(git, env)
        old = {} if base is None else _sources(git, base)
        new = _sources(git, head)
        moved = {} if base is None else _moved(git, base, head, old, new)
    before, after, origin = _tests(old), _tests(new), {there: here for here, there in moved.items()}
    if not after:
        raise GitError(f"{root} 的 tests/ 底下一支考卷都沒看到，這一趟不算數")
    # 這一趟才匯入得到的考卷（新增的、搬到新位置的）：內容沒動的檔也可能從此借到它。匯入它一定要寫出檔名，
    # 所以字裡沒有那些檔名的不必剖（Python 認名字前先把全形、連字轉成一般寫法，這裡跟著轉）。
    fresh = {PurePosixPath(test).stem for name, there in after.items() for test in there - {moved.get(one, one) for one in before.get(name, ())}}
    found: list[str] = []
    for path, source in sorted(new.items()):
        was = origin.get(path, path)
        if was == path and old.get(path) == source and not any(name in unicodedata.normalize("NFKC", source.text) for name in fresh):
            continue
        had = _uses(was, old[was], before) if was in old else set[str]()
        found += [f"{path} 新借了 {test}" for test in sorted(_uses(path, source, after) - {moved.get(test, test) for test in had})]
    return found


def test_no_file_under_tests_borrows_another_test_file_anew() -> None:
    found = new_borrows(ROOT, os.environ)
    assert not found, "\n".join([*found, "共用的東西搬進 tests/**/_*.py 再從那裡拿（瀏覽器：_gui_browser_base；控制組：_scheme_control_base）"])


# ---- 自測：沙盒倉庫。路徑用片段拼：寫成整段會被引用檢查當成死引用。 ----

def under(folder: str, name: str) -> str:
    return f"{folder}/{name}"


def p(name: str) -> str:
    return "/".join(("tests", "engine", name))


BORROW = "from tests.engine.test_shared import value\n"
START = {
    p("test_shared.py"): "value = 1\n\n\ndef test_case() -> None:\n    assert value\n",
    p("test_other.py"): "value = 2\n",
    p("kept_test.py"): "value = 3\n",
    p("slow_card.py"): "value = 4\n",
    p("_helper.py"): "test_room = 5\n",
    p("_old_bridge.py"): BORROW,
    p("test_old.py"): BORROW,
}


def write(repo: GitSandbox, files: Mapping[str, str | None]) -> None:
    for path, text in files.items():
        target = repo.root / path
        if text is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")


def commit(repo: GitSandbox, files: Mapping[str, str | None]) -> str:
    write(repo, files)
    repo.git("add", "--all")
    repo.git("commit", "-q", "--allow-empty", "-m", "sample")
    return repo.git("rev-parse", "HEAD").stdout.strip()


def publish(repo: GitSandbox, files: Mapping[str, str | None]) -> None:
    """提交，並當成遠端主線已經走到這一顆。"""
    repo.git("update-ref", "refs/remotes/origin/main", commit(repo, files))


@pytest.fixture
def repo(git_sandbox: GitSandbox) -> GitSandbox:
    publish(git_sandbox, START)
    return git_sandbox


def borrow(name: str, test: str = "test_shared.py") -> str:
    return f"{p(name)} 新借了 {p(test)}"


MODES: tuple[dict[str, str], ...] = ({}, {EVENT_ENV: PULL_REQUEST_EVENT, BASE_ENV: "refs/remotes/origin/main"}, {EVENT_ENV: "push"})


def each_mode(repo: GitSandbox) -> list[list[str]]:
    """遠端主線往上剛好一顆提交時，本機、合併請求、推上主線三種問法各問一次。"""
    return [new_borrows(repo.root, env) for env in MODES]


@pytest.mark.parametrize(("name", "text", "test"), [
    ("test_new.py", BORROW, "test_shared.py"),
    ("test_new.py", "import tests.engine.test_shared\n", "test_shared.py"),
    ("test_new.py", "from tests.engine import test_shared\n", "test_shared.py"),
    ("test_new.py", "def test_x() -> None:\n    from tests.engine import test_shared\n    assert test_shared\n", "test_shared.py"),
    ("test_new.py", "from . import test_shared\n", "test_shared.py"),
    (under("sub", "test_new.py"), "from ..test_shared import value\n", "test_shared.py"),
    ("test_new.py", "import test_shared\n", "test_shared.py"),
    ("test_new.py", "from tests.engine.kept_test import value\n", "kept_test.py"),
    ("test_new.py", "from tests.engine.slow_card import value\n", "slow_card.py"),
    ("new_test.py", BORROW, "test_shared.py"),
    ("slow_new.py", BORROW, "test_shared.py"),
    ("_bridge.py", BORROW, "test_shared.py"),
    ("test_old.py", BORROW + "from tests.engine import test_other\n", "test_other.py"),
    ("_old_bridge.py", BORROW + "from tests.engine import test_other\n", "test_other.py"),
], ids=["from-module", "import-full-name", "from-package", "inside-function", "relative", "relative-parent", "bare-name",
        "borrows-_test", "borrows-slow", "_test-borrows", "slow-borrows", "new-bridge", "old-test-one-more", "old-bridge-one-more"])
def test_each_way_to_borrow_is_red(repo: GitSandbox, name: str, text: str, test: str) -> None:
    write(repo, {p(name): text})
    assert new_borrows(repo.root, {}) == [borrow(name, test)]


@pytest.mark.parametrize(("name", "text"), [
    ("test_new.py", "from tests.engine._helper import test_room\n"),
    ("test_self.py", "from . import test_self\n"),
    (under("sub", "test_new.py"), "from ..... import test_shared\n"),
    ("test_old.py", BORROW + "more = 1\n"),
    ("test_old.py", "value = 1\n"),
    ("_old_bridge.py", BORROW + "more = 1\n"),
], ids=["helper-name-like-a-test", "itself", "above-the-top", "old-borrow-kept", "old-borrow-dropped", "old-bridge-kept"])
def test_what_is_not_a_new_borrow_passes(repo: GitSandbox, name: str, text: str) -> None:
    write(repo, {p(name): text})
    assert new_borrows(repo.root, {}) == []


def test_a_name_that_starts_from_a_lower_folder_is_the_same_file(repo: GitSandbox) -> None:
    """pytest 把 conftest 與考卷所在的資料夾放進搜尋路徑，從那裡起算的短名匯入得到同一支。"""
    nested = under("sub", "test_nested.py")
    publish(repo, {p(nested): "value = 1\n"})
    commit(repo, {p("test_a.py"): "from engine.test_shared import value\n", p("test_b.py"): "import engine.test_shared\n",
                  p("test_c.py"): "from sub.test_nested import value\n", p("test_d.py"): "from engine import _helper, conftest\n"})
    assert each_mode(repo) == [[borrow("test_a.py"), borrow("test_b.py"), borrow("test_c.py", nested)]] * 3
    # 樹裡真的那一支：這一趟 pytest 裡用短名真的找得到它，守衛也要認得。
    real = importlib.util.find_spec("engine.test_gui_browser")
    assert real is not None and real.origin is not None and Path(real.origin).resolve() == ROOT / p("test_gui_browser.py")
    assert _borrowed("from engine.test_gui_browser import _open\n", p("test_new.py"), _tests([p("test_gui_browser.py")])) == {p("test_gui_browser.py")}


def test_an_import_that_climbs_above_the_top_is_not_a_bare_name(repo: GitSandbox) -> None:
    """往上超過最頂層的相對匯入 Python 自己就會丟錯，不能把剩下的 ``test_x`` 當成只寫檔名的匯入。"""
    here, inner, outer = under("suite", "test_a.py"), under("suite", "test_x.py"), "test_x.py"
    publish(repo, {p(inner): "value = 1\n", p(outer): "value = 2\n"})
    said: dict[str, list[str]] = {
        "from .....test_x import value\n": [], "from ....test_x import value\n": [], "from ..... import test_x\n": [], "from .... import test_x\n": [],
        "from . import test_x\n": [inner], "from ..test_x import value\n": [outer], "from ...engine.test_x import value\n": [outer],
        "import test_x\n": [inner, outer], "from test_x import value\n": [inner, outer],
    }
    seen = {}
    for text in said:
        write(repo, {p(here): text})
        seen[text] = new_borrows(repo.root, {})
    assert seen == {text: [borrow(here, test) for test in tests] for text, tests in said.items()}


def test_adding_only_the_borrowed_file_is_a_new_borrow(repo: GitSandbox) -> None:
    """來借的那一支一個字都沒動：它想借的考卷原本不存在，這一趟補上了，從此真的借到。別的舊互借不跟著報。"""
    publish(repo, {p("test_y.py"): "try:\n    from tests.engine.test_x import value\nexcept ImportError:\n    value = 0\n",
                   p("test_z.py"): "try:\n    from tests.engine.room.test_other import value\nexcept ImportError:\n    value = 0\n"})
    commit(repo, {p("test_x.py"): "value = 1\n"})
    assert each_mode(repo) == [[borrow("test_y.py", "test_x.py")]] * 3
    publish(repo, {})
    there = under("room", "test_other.py")
    commit(repo, {p("test_other.py"): None, p(there): "value = 2\n"})  # 搬到它找得到的地方也算
    assert each_mode(repo) == [[borrow("test_z.py", there)]] * 3


@pytest.mark.parametrize("target", ["body", under("..", "step"), under(under("..", ".."), under("shelf", "body"))],
                         ids=["beside", "two-hops", "through-a-linked-folder"])
def test_a_symlink_is_read_as_the_file_it_points_to(repo: GitSandbox, target: str) -> None:
    """git 存的是目標的檔名（``body`` 剛好也剖得開）；要看的是那一支檔的內容，新舊兩邊都是。"""
    write(repo, {p("body"): BORROW, under("store", "body"): BORROW})
    (repo.root / "tests" / "step").symlink_to(under("engine", "body"))
    (repo.root / "shelf").symlink_to("store")
    publish(repo, {})
    (repo.root / p("test_link.py")).symlink_to(target)
    assert new_borrows(repo.root, {}) == [borrow("test_link.py")]
    commit(repo, {})
    assert each_mode(repo) == [[borrow("test_link.py")]] * 3
    publish(repo, {})
    commit(repo, {p("test_other.py"): "value = 6\n"})
    assert each_mode(repo) == [[]] * 3


def test_a_symlink_to_a_test_file_borrows_it(repo: GitSandbox) -> None:
    (repo.root / p("_alias.py")).symlink_to("test_shared.py")
    commit(repo, {})
    assert each_mode(repo) == [[borrow("_alias.py")]] * 3


def test_a_link_chain_that_passes_a_test_file_borrows_it(repo: GitSandbox) -> None:
    """考卷自己也是連結時，路上經過它就是借它，不只看最後那一支檔；考卷原本就在、跟來借的一起加都一樣。考卷連到 ``body`` 不算借自己。"""
    def link(name: str, target: str) -> None:
        (repo.root / p(name)).unlink(missing_ok=True)
        (repo.root / p(name)).symlink_to(target)

    write(repo, {p("body"): "value = 1\n"})
    link("test_x.py", "body")
    publish(repo, {})
    link("_alias.py", "test_x.py")
    link("hop", "test_x.py")
    link("_far.py", "hop")
    assert new_borrows(repo.root, {}) == [borrow("_alias.py", "test_x.py"), borrow("_far.py", "test_x.py")]
    commit(repo, {})
    assert each_mode(repo) == [[borrow("_alias.py", "test_x.py"), borrow("_far.py", "test_x.py")]] * 3
    publish(repo, {})
    link("test_w.py", "body")
    link("_late.py", "test_w.py")
    commit(repo, {})
    assert each_mode(repo) == [[borrow("_late.py", "test_w.py")]] * 3
    publish(repo, {})
    link("_alias.py", "test_w.py")  # 改連到另一支考卷：內容與最後那一支檔都沒變
    commit(repo, {})
    assert each_mode(repo) == [[borrow("_alias.py", "test_w.py")]] * 3
    publish(repo, {})
    commit(repo, {p("test_other.py"): "value = 6\n"})
    assert each_mode(repo) == [[]] * 3


def test_a_link_that_treats_a_file_as_a_folder_is_refused_in_every_mode(repo: GitSandbox) -> None:
    """``body/`` 在 ``body`` 是一般檔時作業系統打不開；尾巴的斜線要原樣留著看，不能本機與合併請求放行、推上去才紅。"""
    link = repo.root / "tests" / "data"
    publish(repo, {under("tests", "body"): "value = 1\n"})
    seen: dict[str, list[str]] = {}
    for target in ("body", under("body", ""), under("body", ".")):
        link.symlink_to(target)
        commit(repo, {})
        assert link.exists() == (target == "body")
        for env in MODES:
            try:
                seen.setdefault(target, []).append(str(new_borrows(repo.root, env)))
            except GitError as error:
                seen.setdefault(target, []).append("丟錯" if "是符號連結" in str(error) else str(error))
        link.unlink()
        publish(repo, {})
    assert seen == {"body": ["[]"] * 3, under("body", ""): ["丟錯"] * 3, under("body", "."): ["丟錯"] * 3}


def test_a_symlink_that_leads_nowhere_safe_is_not_a_pass(repo: GitSandbox, tmp_path: Path) -> None:
    """斷鏈、繞圈、跳出倉庫（外面真的有那一支）、絕對路徑、指到資料夾：三種問法都丟錯；只剩舊的那一邊有也丟錯。"""
    (tmp_path / "outside").write_text(BORROW, encoding="utf-8")
    top = under("..", "..")
    bad = [("test_link.py", target) for target in ("nowhere", "test_link.py", under("..", under(top, "outside")), str(repo.root / p("test_shared.py")),
                                                   under("", "_helper.py"), ".", under("nowhere", under("..", "_helper.py")), under("_helper.py", under("..", "_helper.py")))]
    quiet = []
    for name, target in [*bad, ("room", under("..", "engine")), ("room", under("..", top))]:
        link = repo.root / p(name)
        link.symlink_to(target)
        commit(repo, {})
        for env in MODES:
            try:
                quiet.append((name, target, env, new_borrows(repo.root, env)))
            except GitError as error:
                assert f"{p(name)} 是符號連結" in str(error)
        link.unlink()
        publish(repo, {})
    assert quiet == []
    (repo.root / p("test_link.py")).symlink_to("nowhere")
    publish(repo, {})
    commit(repo, {p("test_link.py"): None})
    for env in MODES:
        with pytest.raises(GitError, match="是符號連結"):
            new_borrows(repo.root, env)


def test_a_bare_name_shared_by_two_folders_means_every_one_of_them(repo: GitSandbox) -> None:
    """只寫檔名、兩個資料夾都有同名的：兩支都報，跟走訪順序無關；寫全名的只算那一支。"""
    here, there = under("room", "test_twin.py"), under("wall", "test_twin.py")
    publish(repo, {p(here): "value = 1\n", p(there): "value = 2\n"})
    write(repo, {p("test_new.py"): "import test_twin\n", p("test_other.py"): "from tests.engine.wall import test_twin\n"})
    assert new_borrows(repo.root, {}) == [borrow("test_new.py", here), borrow("test_new.py", there), borrow("test_other.py", there)]


def test_work_not_committed_yet_is_seen_from_any_folder(repo: GitSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """沒 add 的新檔、改了沒 add 的舊檔、add 了、提交了，四個時候答案都一樣；從別的資料夾跑也一樣。"""
    monkeypatch.chdir(tmp_path)
    red = [borrow("test_new.py"), borrow("test_other.py")]
    write(repo, {p("test_new.py"): BORROW, p("test_other.py"): BORROW})
    assert new_borrows(repo.root, {}) == red
    repo.git("add", "--all")
    assert new_borrows(repo.root, {}) == red
    repo.git("commit", "-q", "-m", "sample")
    assert new_borrows(repo.root, {}) == red
    write(repo, {p("test_new.py"): None, p("test_other.py"): START[p("test_other.py")]})
    assert new_borrows(repo.root, {}) == []


def test_a_stale_local_main_is_not_the_ruler(repo: GitSandbox) -> None:
    """本機 main 落後、遠端主線上早有別人的互借：沒動過的樹不紅。沒有遠端主線才退回本機那一個，都沒有就丟錯。"""
    repo.git("checkout", "-q", "-b", "work")
    publish(repo, {p("test_theirs.py"): BORROW})
    assert new_borrows(repo.root, {}) == []
    assert new_borrows(repo.root, {BASE_ENV: "refs/heads/main"}) == [borrow("test_theirs.py")]
    repo.git("update-ref", "-d", "refs/remotes/origin/main")
    assert new_borrows(repo.root, {}) == [borrow("test_theirs.py")]
    repo.git("update-ref", "-d", "refs/heads/main")
    with pytest.raises(GitError, match="不知道要跟誰比"):
        new_borrows(repo.root, {})


def test_renaming_the_borrowed_file_is_not_a_new_borrow(repo: GitSandbox) -> None:
    """匯入的是裡面叫 ``test_case`` 的東西；被借的改名、來借的跟著改。"""
    case = "from tests.engine.test_shared import test_case\n"
    publish(repo, {p("test_old.py"): case})
    repo.git("mv", p("test_shared.py"), p("test_renamed.py"))
    write(repo, {p("test_old.py"): case.replace("test_shared", "test_renamed"),
                 p("_old_bridge.py"): BORROW.replace("test_shared", "test_renamed")})
    assert new_borrows(repo.root, {}) == []


# 九行小檔，六行是匯入：搬進子資料夾又改匯入，git 預設的五成相似度認不出來。
SMALL_END = "from tests.engine.test_shared import value\n\ndef test_small() -> None:\n    assert (a, b, c, d, e, value)\n"
SMALL = "".join(f"from tests.engine._{one} import {one}\n" for one in "abcde") + SMALL_END
SMALL_MOVED = "".join(f"from tests.engine.room._{one} import {one}\n" for one in "abcde") + SMALL_END


def _statuses(repo: GitSandbox, similarity: str) -> str:
    rows = repo.git("diff", "--cached", "--name-status", similarity, "refs/remotes/origin/main").stdout
    return "".join(sorted(row[0] for row in rows.splitlines()))


@pytest.mark.parametrize(("text", "seen_by_git"), [(SMALL_MOVED, "R"), ("import tests.engine.test_shared as s\nassert s\n", "AD")],
                         ids=["under-half-alike", "under-a-fifth-alike"])
def test_a_small_file_moved_with_rewritten_imports_keeps_its_borrow(repo: GitSandbox, text: str, seen_by_git: str) -> None:
    publish(repo, {p("test_small.py"): SMALL})
    write(repo, {p("test_small.py"): None, p(under("room", "test_small.py")): text})
    assert new_borrows(repo.root, {}) == []  # 還沒 add：git 還看不到新的那一支
    repo.git("add", "--all")
    assert (_statuses(repo, "-M"), _statuses(repo, "-M20%")) == ("AD", seen_by_git)
    assert new_borrows(repo.root, {}) == []
    write(repo, {p(under("room", "test_small.py")): text + "from tests.engine import test_other\n"})
    assert new_borrows(repo.root, {}) == [borrow(under("room", "test_small.py"), "test_other.py")]


def test_a_small_file_moved_and_renamed_is_matched_by_its_content(repo: GitSandbox) -> None:
    """檔名也改了就靠相似度：三成多像也認得。"""
    publish(repo, {p("test_small.py"): SMALL})
    commit(repo, {p("test_small.py"): None, p(under("room", "test_tiny.py")): SMALL_MOVED})
    assert new_borrows(repo.root, {}) == []


def test_two_files_of_one_name_are_not_paired_by_name(repo: GitSandbox) -> None:
    """同名兩支刪、兩支增：檔名講不出誰是誰，內容又不像，就都算新的。兩支舊的都借過，配錯哪一支都會少報。"""
    long = "".join(f"line_{number} = {number}\n" for number in range(40))
    first, second, third, fourth = (under(folder, "test_x.py") for folder in "abcd")
    publish(repo, {p(first): BORROW + long, p(second): BORROW + long})
    commit(repo, {p(first): None, p(second): None, p(third): BORROW, p(fourth): BORROW + "assert value\n"})
    assert new_borrows(repo.root, {}) == [borrow(third), borrow(fourth)]


def test_neighbours_moved_together_are_matched_by_name_first(repo: GitSandbox) -> None:
    """兩支一起搬、內容像的是對方那一支：照檔名認，各自的舊互借都還在。"""
    one, two = ("".join(f"{word}_{number} = {number}\n" for number in range(9)) for word in ("one", "two"))
    other = "from tests.engine.test_other import value\n"
    publish(repo, {p("test_one.py"): BORROW + one, p("test_two.py"): other + two})
    commit(repo, {p("test_one.py"): None, p("test_two.py"): None, p(under("room", "test_one.py")): BORROW + two, p(under("room", "test_two.py")): other + one})
    assert new_borrows(repo.root, {}) == []


def test_a_pull_request_is_judged_on_the_merged_tree(repo: GitSandbox) -> None:
    """雲端簽出的是合併提交：只算分支帶進來的，主線自己的不算；合併時才冒出來的也抓得到。"""
    start = repo.git("rev-parse", "HEAD").stdout.strip()
    repo.git("checkout", "-q", "-b", "work")
    tip = commit(repo, {p("test_mine.py"): BORROW})
    env = {EVENT_ENV: PULL_REQUEST_EVENT, BASE_ENV: start, HEAD_ENV: tip}
    assert new_borrows(repo.root, env) == [borrow("test_mine.py")]  # 簽出的是分支頂端：從分岔點算
    repo.git("checkout", "-q", "main")
    commit(repo, {p("test_theirs.py"): BORROW})
    repo.git("merge", "-q", "--no-ff", "-m", "merged", "work")
    assert new_borrows(repo.root, env) == [borrow("test_mine.py")]
    # 第二個上一顆不是這條分支的頂端：不當它是那顆合併提交，從給的起點算，主線那一筆就進來了。
    assert new_borrows(repo.root, env | {HEAD_ENV: start}) == [borrow("test_mine.py"), borrow("test_theirs.py")]
    write(repo, {p("test_merged.py"): BORROW})
    repo.git("add", "--all")
    repo.git("commit", "-q", "--amend", "-m", "merged")
    assert new_borrows(repo.root, env) == [borrow("test_merged.py"), borrow("test_mine.py")]
    with pytest.raises(GitError, match=BASE_ENV):
        new_borrows(repo.root, {EVENT_ENV: PULL_REQUEST_EVENT, BASE_ENV: "", HEAD_ENV: ""})


def test_a_push_is_judged_on_its_last_commit(repo: GitSandbox) -> None:
    """推上主線比上一顆；沒有上一顆就從零算起，不當掉也不當成沒事。磁碟上沒提交的不算在這一推裡。"""
    push = {EVENT_ENV: "push", BASE_ENV: "", HEAD_ENV: ""}
    assert new_borrows(repo.root, push) == [borrow("_old_bridge.py"), borrow("test_old.py")]
    commit(repo, {p("test_new.py"): BORROW})
    assert new_borrows(repo.root, push) == [borrow("test_new.py")]
    commit(repo, {p("test_other.py"): "value = 6\n"})
    write(repo, {p("test_loose.py"): BORROW})
    assert new_borrows(repo.root, push) == []


def test_what_cannot_be_read_is_not_a_pass(repo: GitSandbox) -> None:
    write(repo, {p("test_new.py"): "from tests.engine import (\n"})
    with pytest.raises(SyntaxError):
        new_borrows(repo.root, {})
    commit(repo, dict.fromkeys([*START, p("test_new.py")]) | {"README.md": "x\n"})
    with pytest.raises(GitError, match="一支考卷都沒看到"):
        new_borrows(repo.root, {})
