"""考卷檔不准再多借別支考卷檔：這一趟帶進來的改動裡，誰多匯入了一支考卷就紅（#2234）。

共用的東西放 ``tests/**/_*.py``。瀏覽器夾具與開頁在 tests/engine/_gui_browser_base.py，控制組結果在 tests/engine/_scheme_control_base.py。
舊的互借可以留、可以刪、可以跟著搬家，不准多。沒有名單、沒有例外；輔助檔替人轉手借考卷也算借。

* 比哪一段：合併請求比「主線那一側 → 簽出的樹」；推上主線比 ``HEAD~1 → HEAD``；本機比「跟遠端主線的分岔點 → 磁碟上的檔」，
  還沒提交、還沒 ``git add`` 的也算。沒有上一顆的提交當成從零開始，裡面每一筆都算新借。範圍算不出來、檔案剖不開就直接丟錯，不當成沒事。
* 誰是考卷：``tests/`` 底下的 ``test_*.py``、``*_test.py``、``slow_*.py``（慢速考卷，合併前在本機跑）。只認那一版樹裡真的有的檔，
  所以輔助檔裡叫 ``test_room`` 的東西不會誤認。
* 搬家：同檔名剛好少一支、多一支就是搬家；其餘照 git 的相似度（20% 起）。兩邊的借都照新名字比。
* 看不到的：用字串匯入（``import_module``、``pytest_plugins``）；早就在轉手的輔助檔再多一個人用。
* 會當成新借的：把小考卷併進另一支、把刪掉的互借整筆還原。兩種都要改成從輔助檔拿。
"""
from __future__ import annotations

import ast
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

import pytest

from governance.git_range import BASE_ENV, EVENT_ENV, HEAD_ENV, PULL_REQUEST_EVENT, parse_diff
from governance.pin_tests import imported
from governance.test_picker.git_tree import GitError, GitTree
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


def _sources(git: GitTree, commit: str | None) -> dict[str, str]:
    """那一顆提交（None 是磁碟）裡 ``tests/`` 底下每一支 .py 的內容。"""
    def wanted(path: str) -> bool:
        return path.startswith("tests/") and path.endswith(".py")

    if commit is None:
        return {path: (git.root / path).read_text(encoding="utf-8") for path in git.checkout_files() if wanted(path)}
    return {path: git.blob(oid) for path, oid in git.files(commit).items() if wanted(path)}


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
    """考卷的模組名對路徑；pytest 也把考卷所在的資料夾放進搜尋路徑，所以只寫檔名一樣匯入得到。
    不同資料夾有同名的考卷時，只寫檔名講不出是哪一支，就每一支都算。"""
    found: dict[str, set[str]] = {}
    for path in paths:
        if any(PurePosixPath(path).match(shape) for shape in TEST_FILES):
            for name in (module_name(path), PurePosixPath(path).stem):
                found.setdefault(name, set()).add(path)
    return found


def _borrowed(text: str, path: str, tests: Mapping[str, set[str]]) -> set[str]:
    names = imported(ast.parse(text, filename=path), module_name(path))
    return {test for name in names & tests.keys() for test in tests[name]} - {path}


def new_borrows(root: Path, env: Mapping[str, str]) -> list[str]:
    with GitTree(root) as git:
        base, head = _range(git, env)
        old = {} if base is None else _sources(git, base)
        new = _sources(git, head)
        moved = {} if base is None else _moved(git, base, head, old, new)
    before, after, origin = _tests(old), _tests(new), {there: here for here, there in moved.items()}
    if not after:
        raise GitError(f"{root} 的 tests/ 底下一支考卷都沒看到，這一趟不算數")
    found: list[str] = []
    for path, text in sorted(new.items()):
        source = origin.get(path, path)
        if source == path and old.get(path) == text:
            continue
        had = _borrowed(old[source], source, before) if source in old else set[str]()
        found += [f"{path} 新借了 {test}" for test in sorted(_borrowed(text, path, after) - {moved.get(test, test) for test in had})]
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
    repo.git("commit", "-q", "-m", "sample")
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
