"""量一段提交範圍的考卷，三組各咬一件事；前兩組考 ``governance/git_range.py``。

1. **讀差異**（``parse_diff``）——``git diff --name-status -z`` 的輸出怎麼讀。檔名裡有空白
   或換行照樣要讀對，改名的兩側都要收下來，截斷或認不出的狀態一律「這一跑不算數」。
2. **範圍**（``resolve_range``／``diff_entries``）——要量哪一段。這一組真的開 git，所以每一支
   都跟 ``git_sandbox`` 要一棵暫存樹（唯一准 spawn 版控工具的那支 fixture）。
   兩點差異在這裡會出錯：主線在分支之後合進來的變更會被算到候選身上。

3. **密碼掃描在合併請求只讀新增提交的那條路**（``secrets_never_committed``，#2252）——什麼時候准少讀、
   少讀的時候新增提交裡的假金鑰照樣要紅、起點證不了乾淨就退回全歷史。

前兩組的零件原本是規矩卡 tests-land-with-code 檢查程式的一部分；那張卡 2026-10-29 退掉（#977），
零件留給 precision-contracts-live-in-one-registry 用，考卷只留零件那兩組（判準那幾組跟卡一起退）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from governance import git_range
from governance.checks import secrets_never_committed as secrets
from governance.exit_codes import ToolBroken
from tests.conftest import GitSandbox

# 這幾條刻意指**今天真的在樹上**的檔：差異的輸入拿真路徑，就不會有「引用解析不到」那種假問題
# （規矩卡 refs-and-links-resolve 會咬）。
PRODUCT = "src/aosr/config/paths.py"
PRODUCT_TWO = "src/aosr/config/early_reflection.py"
EXAM = "tests/engine/test_config_cut1_paths.py"
OUTSIDE = "governance/checks/style_guard.py"
DOC = "docs/decisions/docs-classes-decision-papers-and-entry-files.md"


# ── 第一組：讀差異 ──────────────────────────────────────────────────────────


def test_parser_reads_a_plain_modification() -> None:
    entries = git_range.parse_diff(f"M\0{PRODUCT}\0")
    assert [(e.status, e.old, e.new) for e in entries] == [("M", PRODUCT, PRODUCT)]


def test_parser_reads_a_path_with_a_space() -> None:
    """檔名裡有空白：``-z`` 之下照樣是一個完整路徑，不會被切成兩半。"""
    spaced = "src/aosr/config/two words.py"  # 假設的檔名，只餵給剖析器，不是引用
    entries = git_range.parse_diff(f"M\0{spaced}\0")
    assert [e.new for e in entries] == [spaced]


def test_parser_reads_a_path_with_a_newline() -> None:
    """檔名裡有換行：逐行剖析會漏，``-z`` 的 NUL 界線不會。"""
    odd = "src/aosr/config/two\nlines.py"
    entries = git_range.parse_diff(f"A\0{odd}\0")
    assert [e.new for e in entries] == [odd]


def test_parser_reads_both_sides_of_a_rename() -> None:
    """改名一筆吃三格：狀態、舊路徑、新路徑。"""
    entries = git_range.parse_diff(f"R100\0{PRODUCT}\0{OUTSIDE}\0")
    assert [(e.status, e.old, e.new) for e in entries] == [("R", PRODUCT, OUTSIDE)]


def test_parser_reads_a_copy_as_two_sided() -> None:
    """複製跟改名同一個形狀（兩側），狀態字母不同。"""
    entries = git_range.parse_diff(f"C75\0{PRODUCT}\0{PRODUCT_TWO}\0")
    assert [(e.status, e.old, e.new) for e in entries] == [("C", PRODUCT, PRODUCT_TWO)]


def test_parser_reads_several_records_in_a_row() -> None:
    raw = f"M\0{PRODUCT}\0R100\0{EXAM}\0{OUTSIDE}\0D\0{PRODUCT_TWO}\0"
    entries = git_range.parse_diff(raw)
    assert [(e.status, e.old, e.new) for e in entries] == [
        ("M", PRODUCT, PRODUCT),
        ("R", EXAM, OUTSIDE),
        ("D", PRODUCT_TWO, ""),
    ]


def test_parser_sides_of_an_entry_skip_the_empty_side() -> None:
    """新增只有新路徑、刪除只有舊路徑、改名兩側都算。"""
    added, deleted, renamed = git_range.parse_diff(f"A\0{PRODUCT}\0D\0{EXAM}\0R90\0{OUTSIDE}\0{DOC}\0")
    assert added.sides == (PRODUCT,)
    assert deleted.sides == (EXAM,)
    assert renamed.sides == (OUTSIDE, DOC)


def test_parser_rejects_a_truncated_record() -> None:
    """狀態後面沒有路徑：讀不完整就不出結論。"""
    with pytest.raises(ToolBroken):
        git_range.parse_diff("M\0")


def test_parser_rejects_a_rename_missing_its_second_side() -> None:
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"R100\0{PRODUCT}\0")


def test_parser_rejects_an_unmerged_status() -> None:
    """``U``（未合併）是「我不知道這個檔怎麼了」，不准當成沒改。"""
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"U\0{PRODUCT}\0")


def test_parser_rejects_an_unknown_status() -> None:
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"Z\0{PRODUCT}\0")


def test_parser_rejects_output_that_does_not_end_with_a_nul() -> None:
    """``-z`` 的每一格都以 NUL 收尾；沒有收尾就是輸出被截斷了。

    已被獨立重跑證實的洞：一份「狀態、一個路徑、最後少一個收尾 NUL」的輸出原本照樣被收下，
    等於「讀了半份差異還敢下結論」。
    """
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"M\0{PRODUCT}")


def test_parser_rejects_a_truncated_rename_second_side() -> None:
    """改名的新路徑被截掉一半（沒有收尾的 NUL）也不准收下。"""
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"R100\0{PRODUCT}\0{OUTSIDE}")


def test_parser_rejects_a_similarity_score_on_a_one_sided_status() -> None:
    """一側的狀態不帶相似度數字：``A123`` 是我沒看懂的形狀，不是「新增」。"""
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"A123\0{PRODUCT}\0")


def test_parser_rejects_a_rename_without_a_similarity_score() -> None:
    """兩側的狀態一定帶相似度數字；裸 ``R`` 是我沒看懂的形狀。"""
    with pytest.raises(ToolBroken):
        git_range.parse_diff(f"R\0{PRODUCT}\0{OUTSIDE}")


# ── 第二組：範圍（真的開 git，所以每一支都跟 git_sandbox 要樹）─────────────


def _write(root: Path, rel: str, body: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")


def _commit(sandbox: GitSandbox, message: str, *touched: str) -> str:
    for rel in touched:
        _write(sandbox.root, rel, f"# {rel}\n# {message}\n")
    sandbox.git("add", "-A")
    sandbox.git("commit", "-q", "--allow-empty", "-m", message)
    return sandbox.git("rev-parse", "HEAD").stdout.strip()


def _no_range_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(git_range.BASE_ENV, raising=False)
    monkeypatch.delenv(git_range.HEAD_ENV, raising=False)
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)


def _seeded(sandbox: GitSandbox) -> str:
    """一棵有產品程式與考卷的樹，回傳分支點那一筆。"""
    return _commit(sandbox, "base", PRODUCT, EXAM)


def _touched(sandbox: GitSandbox, rng: git_range.Range) -> set[str]:
    return {e.new for e in git_range.diff_entries(sandbox.root, rng)}


@pytest.fixture
def sandbox_with_a_moving_main(git_sandbox: GitSandbox) -> tuple[GitSandbox, str, str]:
    """分支點之後主線改了考卷、候選分支只改產品程式。"""
    _seeded(git_sandbox)
    _commit(git_sandbox, "主線上另一支 PR 改了考卷", EXAM)
    main_tip = git_sandbox.git("rev-parse", "HEAD").stdout.strip()
    git_sandbox.git("switch", "-q", "-c", "candidate", "HEAD~1")
    head_tip = _commit(git_sandbox, "候選只改產品程式", PRODUCT)
    return git_sandbox, main_tip, head_tip


def test_a_change_that_landed_on_main_is_not_credited_to_the_candidate(
    sandbox_with_a_moving_main: tuple[GitSandbox, str, str],
) -> None:
    """三點差異：主線在分支之後改了考卷，候選只改產品——那筆考卷不算候選的。

    兩點差異（``base..head``）在這裡會把主線那筆考卷列出來。
    """
    sandbox, main_tip, head_tip = sandbox_with_a_moving_main
    touched = _touched(sandbox, git_range.Range.three_dot(main_tip, head_tip))
    assert PRODUCT in touched, f"候選自己改的產品程式沒被列出來：{touched}"
    assert EXAM not in touched, f"主線上那筆考卷被算到候選身上了：{touched}"


def test_two_dot_would_have_credited_the_mainline_change(
    sandbox_with_a_moving_main: tuple[GitSandbox, str, str],
) -> None:
    """對照組：同一棵樹用兩點差異量，主線那筆考卷真的會被算進來。

    這一支是上一支的證據——沒有它，「三點是必要的」只是一句話。
    """
    sandbox, main_tip, head_tip = sandbox_with_a_moving_main
    assert EXAM in _touched(sandbox, git_range.Range.two_dot(main_tip, head_tip)), (
        "兩點差異竟然沒列出主線那筆考卷，這個對照組不成立"
    )


def test_the_whole_range_is_measured_not_just_the_last_commit(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """產品改動在較早那一筆、最後一筆只改文件——量的是整段範圍。"""
    base = _seeded(git_sandbox)
    _commit(git_sandbox, "先改產品", PRODUCT)
    head = _commit(git_sandbox, "最後一筆只改文件", DOC)
    monkeypatch.setenv(git_range.BASE_ENV, base)
    monkeypatch.setenv(git_range.HEAD_ENV, head)
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)
    touched = _touched(git_sandbox, git_range.resolve_range(git_sandbox.root))
    assert touched == {PRODUCT, DOC}, f"只看最後一筆就漏了較早那筆：{touched}"


def test_a_pull_request_without_a_base_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR 事件卻拿不到分支點：沒有範圍就沒有結論，回 2 不回 0。"""
    _seeded(git_sandbox)
    _no_range_env(monkeypatch)
    monkeypatch.setenv(git_range.EVENT_ENV, "pull_request")
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_an_unresolvable_base_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """base 那顆物件不在（淺 clone 的形狀）：回 2，不准當成沒改檔。"""
    head = _seeded(git_sandbox)
    monkeypatch.setenv(git_range.BASE_ENV, "0" * len(head))
    monkeypatch.setenv(git_range.HEAD_ENV, head)
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_an_unresolvable_head_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _seeded(git_sandbox)
    monkeypatch.setenv(git_range.BASE_ENV, base)
    monkeypatch.setenv(git_range.HEAD_ENV, "no-such-ref-at-all")
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_bases_with_no_common_ancestor_are_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """兩條不相干的歷史算不出分支點——算不出可信範圍就回 2。"""
    head = _seeded(git_sandbox)
    git_sandbox.git("switch", "-q", "--orphan", "unrelated")
    stranger = _commit(git_sandbox, "另一條歷史", "README.md")
    monkeypatch.setenv(git_range.BASE_ENV, stranger)
    monkeypatch.setenv(git_range.HEAD_ENV, head)
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_a_local_branch_falls_back_to_the_merge_base(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本機分支沒給 base：從跟主線的共同祖先算起，不是只看最後一筆。

    最後一筆只改文件，所以退回 ``HEAD~1..HEAD`` 的寫法只會列出文件；從共同祖先算才列得出產品。
    """
    _seeded(git_sandbox)
    git_sandbox.git("switch", "-q", "-c", "candidate")
    _commit(git_sandbox, "先改產品", PRODUCT)
    _commit(git_sandbox, "最後一筆只改文件", DOC)
    _no_range_env(monkeypatch)
    touched = _touched(git_sandbox, git_range.resolve_range(git_sandbox.root))
    assert touched == {PRODUCT, DOC}, f"本機分支上只量了最後一筆：{touched}"


def test_on_the_mainline_the_range_is_the_previous_mainline_commit(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """主線 push：共同祖先就是 HEAD 自己，範圍改成上一個主線提交（合併進來的那一整支）。"""
    _seeded(git_sandbox)
    _commit(git_sandbox, "主線上合進來的一筆，只改產品", PRODUCT)
    _no_range_env(monkeypatch)
    touched = _touched(git_sandbox, git_range.resolve_range(git_sandbox.root))
    assert touched == {PRODUCT}, f"主線那一筆沒被量到：{touched}"


def test_a_root_commit_has_no_range(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """根提交沒有父節點、也沒有分支點：回 2，不准拿「什麼都沒改」交差。"""
    _commit(git_sandbox, "根提交", PRODUCT)
    _no_range_env(monkeypatch)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_an_empty_commit_is_a_valid_range(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空提交是有效範圍：差異是空的，不是工具壞。"""
    base = _seeded(git_sandbox)
    head = _commit(git_sandbox, "空提交")
    monkeypatch.setenv(git_range.BASE_ENV, base)
    monkeypatch.setenv(git_range.HEAD_ENV, head)
    monkeypatch.delenv(git_range.EVENT_ENV, raising=False)
    assert git_range.diff_entries(git_sandbox.root, git_range.resolve_range(git_sandbox.root)) == []


def test_git_missing_from_path_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """抽掉外部工具就回 2：這一跑沒量到東西，不是沒有違規。"""
    base = _seeded(git_sandbox)
    head = _commit(git_sandbox, "改產品", PRODUCT)
    monkeypatch.setenv("PATH", str(git_sandbox.root / "no-such-bin-dir"))
    with pytest.raises(ToolBroken):
        git_range.diff_entries(git_sandbox.root, git_range.Range.three_dot(base, head))


def test_rename_detection_is_on(git_sandbox: GitSandbox) -> None:
    """改名要被認出來是改名，不是「刪一個、加一個」——兩側都要收下來。"""
    base = _seeded(git_sandbox)
    body = (git_sandbox.root / PRODUCT).read_text(encoding="utf-8")
    _write(git_sandbox.root, OUTSIDE, body)
    (git_sandbox.root / PRODUCT).unlink()
    git_sandbox.git("add", "-A")
    git_sandbox.git("commit", "-q", "-m", "把引擎的檔改名搬出去")
    head = git_sandbox.git("rev-parse", "HEAD").stdout.strip()
    entries = git_range.diff_entries(git_sandbox.root, git_range.Range.three_dot(base, head))
    assert [(e.status, e.old, e.new) for e in entries] == [("R", PRODUCT, OUTSIDE)]


def test_no_mainline_ref_at_all_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """沒給 base、這棵樹裡又找不到主線參照：拿不到可信範圍就回 2。

    不准默認「任何本機分支都可以退成最後一筆」——那會讓答案取決於跑的時候 HEAD 剛好是哪一筆。
    """
    _seeded(git_sandbox)
    # 刻意多一筆：HEAD~1 解得出來，所以「根提交沒有父節點」那條路被排除掉，
    # 唯一還能讓它回 2 的理由只剩「找不到主線參照」。
    _commit(git_sandbox, "第二筆", PRODUCT)
    git_sandbox.git("branch", "-m", "main", "somewhere-else")
    _no_range_env(monkeypatch)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_a_mainline_ref_without_a_common_ancestor_is_tool_broken(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """有主線參照、卻跟它算不出共同祖先：回 2，不准退回「量最後一筆」。"""
    _seeded(git_sandbox)
    git_sandbox.git("switch", "-q", "--orphan", "stranger")
    _commit(git_sandbox, "另一條歷史", "README.md")
    # 同上，多一筆讓 HEAD~1 解得出來：排除「根提交」那條路，只剩「算不出共同祖先」。
    _commit(git_sandbox, "另一條歷史的第二筆", PRODUCT)
    _no_range_env(monkeypatch)
    with pytest.raises(ToolBroken):
        git_range.resolve_range(git_sandbox.root)


def test_a_fixture_env_does_not_leak_the_callers_git_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """建暫存 repo 的環境要把呼叫端的 GIT_DIR 那幾格丟掉，否則暫存 repo 會指到別人的 .git。"""
    for name in git_range.DROPPED_GIT_ENV:
        monkeypatch.setenv(name, "/somewhere/else")
    env = git_range._fixture_env(tmp_path)
    assert not (set(env) & set(git_range.DROPPED_GIT_ENV)), "呼叫端的 git 環境變數漏進暫存 repo 的環境"
    assert env["GIT_AUTHOR_EMAIL"] == env["GIT_COMMITTER_EMAIL"] == git_range.FIXTURE_IDENTITY
    assert not Path(env["GIT_CONFIG_GLOBAL"]).exists(), "暫存 repo 的全域設定檔應該指到一個不存在的地方"


# ── 第三組：密碼掃描在合併請求只讀新增提交（#2252）─────────────────────────

REPO = Path(__file__).resolve().parents[1]
SECRETS_CARD = "governance/rules/secrets-never-committed.toml"
# 分兩截寫：這支考卷自己也在密碼掃描的掃描面裡，寫成一整串會咬到自己。
OLD_KEY = "gh" + "p_" + "OldOldOldOldOldOldOld1"
NEW_KEY = "gh" + "p_" + "NewNewNewNewNewNewNew2"


class PullRequest:
    """一段像雲端合併請求的歷史。

    主線：第一顆帶一把舊金鑰、第二顆刪掉它（只有全歷史掃描看得到）→ ``clean``（當作主線整跑成功的那顆）→ ``base``。
    分支從 ``base`` 開出去，``merge()`` 之後 HEAD 是主線與分支的合併提交，跟 GitHub 給的樹同一個形狀。"""

    def __init__(self, sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sandbox, self.monkeypatch = sandbox, monkeypatch
        _write(sandbox.root, SECRETS_CARD, (REPO / SECRETS_CARD).read_text(encoding="utf-8"))
        self.add("old.txt", OLD_KEY)
        self.delete("old.txt")
        self.clean = self.add("plain.txt", "平常的內容")
        self.base = self.add("more.txt", "主線又往前一顆")
        sandbox.git("checkout", "-q", "-b", "topic")

    def add(self, rel: str, body: str) -> str:
        _write(self.sandbox.root, rel, body + "\n")
        return self.commit(f"加 {rel}")

    def delete(self, rel: str) -> str:
        (self.sandbox.root / rel).unlink()
        return self.commit(f"刪 {rel}")

    def commit(self, message: str) -> str:
        self.sandbox.git("add", "-A")
        self.sandbox.git("commit", "-q", "--allow-empty", "-m", message)
        return self.sandbox.git("rev-parse", "HEAD").stdout.strip()

    def merge(self, **changed: str) -> None:
        """合出雲端那棵樹並設好那幾格環境變數；``changed`` 換掉其中幾格。"""
        head = self.sandbox.git("rev-parse", "HEAD").stdout.strip()
        self.sandbox.git("checkout", "-q", "main")
        self.sandbox.git("merge", "-q", "--no-ff", "-m", "合併請求的合併提交", "topic")
        env = {git_range.EVENT_ENV: git_range.PULL_REQUEST_EVENT, git_range.BASE_ENV: self.base,
               git_range.HEAD_ENV: head, secrets.CLEAN_SHA_ENV: self.clean, **changed}
        for name, value in env.items():
            self.monkeypatch.setenv(name, value)

    def scan(self) -> list[str]:
        root = self.sandbox.root
        return secrets.check(root, sorted(path for path in root.rglob("*") if path.is_file() and ".git" not in path.parts))


@pytest.fixture
def pull_request(git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch) -> PullRequest:
    return PullRequest(git_sandbox, monkeypatch)


def test_pull_request_reads_only_new_commits_when_the_start_is_proven(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """起點證得了乾淨：舊歷史不重讀（主線那一跑讀過了），而且印得出這一跑少讀了什麼。"""
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    assert pull_request.scan() == []
    printed = capsys.readouterr().err
    assert "history_mode=new-commits" in printed and pull_request.clean in printed


def test_a_key_added_then_deleted_inside_the_pull_request_is_red(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    pull_request.add("new.txt", NEW_KEY)
    pull_request.delete("new.txt")
    pull_request.merge()
    hits = pull_request.scan()
    assert len(hits) == 1 and "new.txt" in hits[0] and "歷史 blob" in hits[0]
    assert "history_mode=new-commits" in capsys.readouterr().err


def test_a_key_in_the_checked_out_tree_is_red_even_if_nobody_committed_it(pull_request: PullRequest) -> None:
    """現在這棵樹永遠整棵掃，跟歷史讀多少無關。"""
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    _write(pull_request.sandbox.root, "loose.txt", NEW_KEY + "\n")
    hits = pull_request.scan()
    assert len(hits) == 1 and "這棵樹" in hits[0] and "loose.txt" in hits[0]


def test_a_key_that_only_the_merge_commit_carries_is_red(pull_request: PullRequest) -> None:
    """兩個父提交都沒有、只在合併提交裡冒出來的內容，也算新增。"""
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    _write(pull_request.sandbox.root, "new.txt", NEW_KEY + "\n")
    pull_request.sandbox.git("commit", "-q", "-a", "--amend", "--no-edit")
    pull_request.delete("new.txt")
    assert any("歷史 blob" in hit and "new.txt" in hit for hit in pull_request.scan())


def test_known_content_moved_to_an_env_name_and_back_is_red(pull_request: PullRequest) -> None:
    """內容主線早就有、只是換成 .env 這種檔名又刪掉：沒有新的內容，但檔名那一層照樣要看到。"""
    pull_request.sandbox.git("mv", "plain.txt", ".env")
    pull_request.commit("改名")
    pull_request.delete(".env")
    pull_request.merge()
    assert any("[①存在性]" in hit and ".env" in hit for hit in pull_request.scan())


@pytest.mark.parametrize("side_branch", [False, True], ids=["直接進主線", "由側枝合進主線"])
def test_a_key_that_came_and_went_between_the_clean_start_and_the_base_is_red(
        side_branch: bool, pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """起點是「主線整跑成功的那顆」，不是合併請求的基底：兩者之間的主線提交還沒有哪一跑整段讀過，要一起讀。"""
    git = pull_request.sandbox.git
    git("checkout", "-q", *(["-b", "side", pull_request.clean] if side_branch else ["main"]))
    pull_request.add("gap.txt", NEW_KEY)
    pull_request.delete("gap.txt")
    if side_branch:
        git("checkout", "-q", "main")
        git("merge", "-q", "--no-ff", "-m", "側枝合進主線", "side")
    pull_request.base = git("rev-parse", "HEAD").stdout.strip()
    git("checkout", "-q", "-B", "topic")
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    hits = pull_request.scan()
    assert len(hits) == 1 and "gap.txt" in hits[0] and "歷史 blob" in hits[0]
    assert "history_mode=new-commits" in capsys.readouterr().err


def _is_full(pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """有沒有真的讀全歷史，看舊歷史那把金鑰抓不抓得到，不是只看印出來的字。"""
    hits = pull_request.scan()
    assert any("old.txt" in hit for hit in hits)
    assert "history_mode=full" in capsys.readouterr().err


@pytest.mark.parametrize("changed", [
    {secrets.CLEAN_SHA_ENV: ""}, {secrets.CLEAN_SHA_ENV: "HEAD"}, {secrets.CLEAN_SHA_ENV: "0" * 40},
    {git_range.BASE_ENV: ""}, {git_range.BASE_ENV: "main"}, {git_range.BASE_ENV: "0" * 40},
    {git_range.HEAD_ENV: ""}, {git_range.HEAD_ENV: "0" * 40},
    {git_range.EVENT_ENV: "push"}, {git_range.EVENT_ENV: "schedule"}, {git_range.EVENT_ENV: "workflow_dispatch"},
    {git_range.EVENT_ENV: ""},
], ids=["沒有起點", "起點不是提交號", "起點不在庫裡", "沒有基底", "基底不是提交號", "基底不在庫裡", "沒有分支頂端",
        "分支頂端不在庫裡", "推主線", "夜間", "手動", "本機"])
def test_anything_unproven_reads_the_whole_history(
        changed: dict[str, str], pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge(**changed)
    _is_full(pull_request, capsys)


@pytest.mark.parametrize("which", ["起點", "基底", "分支頂端"])
def test_a_commit_outside_the_expected_line_reads_the_whole_history(
        which: str, pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """起點不是基底的祖先（例如有人拿分支自己的提交冒充）、基底或分支頂端不在這棵樹的歷史裡，都不准少讀。"""
    branch = pull_request.add("new.txt", "分支的內容")
    pull_request.sandbox.git("checkout", "-q", "-b", "stray", pull_request.clean)
    stray = pull_request.add("stray.txt", "旁支")
    pull_request.sandbox.git("checkout", "-q", "topic")
    pull_request.merge(**{"起點": {secrets.CLEAN_SHA_ENV: branch}, "基底": {git_range.BASE_ENV: stray},
                          "分支頂端": {git_range.HEAD_ENV: stray}}[which])
    _is_full(pull_request, capsys)


@pytest.mark.parametrize("rel", ["governance/exit_codes.py", ".github/workflows/verify.yml", "uv.lock", "pyproject.toml", ".python-version"])
@pytest.mark.parametrize("reverted", [False, True], ids=["留著", "改完又改回來"])
def test_touching_the_scanner_or_its_rules_reads_the_whole_history(
        rel: str, reverted: bool, pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    pull_request.add(rel, "動到工具")
    if reverted:
        pull_request.delete(rel)
    pull_request.merge()
    _is_full(pull_request, capsys)


def test_an_uncommitted_change_to_the_scanner_reads_the_whole_history(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    card = pull_request.sandbox.root / SECRETS_CARD
    card.write_text(card.read_text(encoding="utf-8") + "# 沒提交的改動\n", encoding="utf-8")
    _is_full(pull_request, capsys)


def test_a_pull_request_that_adds_nothing_reads_the_whole_history(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """一顆新內容都沒列到時，分不出是真的沒有還是列錯了：不宣稱掃過，改讀全歷史。"""
    pull_request.clean = pull_request.base
    pull_request.commit("空提交")
    pull_request.merge()
    _is_full(pull_request, capsys)


def test_samples_and_shallow_clones_are_not_affected_by_the_pull_request_shortcut(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """必紅樣本永遠讀它自己宣告的整段歷史；淺 clone 照舊「這一跑不算數」。環境變數設著也一樣。"""
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    fixtures = REPO / "governance" / "fixtures"
    sample = fixtures / "secrets-never-committed" / "case-secret-only-in-history"
    assert secrets.check(sample, sorted(path for path in sample.rglob("*") if path.is_file()))
    assert "history_mode=full：樣本宣告的歷史" in capsys.readouterr().err
    shallow = fixtures / "secrets-never-committed-tool-broken" / "case-shallow-history"
    with pytest.raises(ToolBroken, match="淺 clone"):
        secrets.check(shallow, sorted(path for path in shallow.rglob("*") if path.is_file()))


@pytest.mark.parametrize("rel", ["governance/exit_codes.py", ".github/workflows/verify.yml", "uv.lock", "pyproject.toml", ".python-version"])
def test_an_untracked_tool_file_reads_the_whole_history(
        rel: str, pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """還沒加進版控的治理檔，提交區間與 git diff 都看不到；它一樣是動到工具。"""
    pull_request.add("new.txt", "分支的內容")
    pull_request.merge()
    _write(pull_request.sandbox.root, rel, "還沒加進版控\n")
    _is_full(pull_request, capsys)


def test_ignored_leftovers_beside_the_tools_do_not_force_the_whole_history(
        pull_request: PullRequest, capsys: pytest.CaptureFixture[str]) -> None:
    """雲端每一步都會在治理目錄底下寫收據（已列入忽略）；那不是動到工具，不然永遠少讀不了。"""
    pull_request.add(".gitignore", "*.receipt")
    pull_request.merge()
    _write(pull_request.sandbox.root, "governance/" + "step.receipt", "收據\n")
    assert pull_request.scan() == []
    assert "history_mode=new-commits" in capsys.readouterr().err
