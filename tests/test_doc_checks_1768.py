"""決策紙行數、程式檔與函式大小、設定標記的行為考卷；每題都在隔離目錄拿真正的規矩卡判讀。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from governance.checks import doc_frontmatter_and_dates as papers
from governance.checks import doc_numbers_match_config as numbers
from governance.checks import style_guard
from governance.exit_codes import ToolBroken

REPO = Path(__file__).resolve().parents[1]
PAPER_CARD = Path("governance/rules/doc-frontmatter-and-dates.toml")
NUMBER_CARD = Path("governance/rules/doc-numbers-match-config.toml")
STYLE_CARD = Path("governance/rules/style-guard.toml")
PAPER_PATH = Path("docs") / "decisions" / "paper.md"
ARCHIVE_PATH = Path("docs") / "archive" / "numbers.md"
CONFIG_PATH = Path("blueprint") / "config.toml"
MISSING_PATH = Path("blueprint") / "missing.toml"


def _write(root: Path, rel: str | Path, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def _card(root: Path, relative: Path) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / relative, target)


@pytest.mark.parametrize("count,want", [(219, False), (220, False), (221, True)])
def test_paper_boundary(tmp_path: Path, count: int, want: bool) -> None:
    _card(tmp_path, PAPER_CARD)
    _write(tmp_path, PAPER_PATH, "一行\n" * count)
    hits = papers.check(tmp_path, _files(tmp_path))
    assert bool(hits) is want
    if want:
        assert any(PAPER_PATH.as_posix() in hit and "221" in hit for hit in hits)


def test_paper_limit_is_read_from_card_and_archive_is_excluded(tmp_path: Path) -> None:
    _card(tmp_path, PAPER_CARD)
    card = tmp_path / PAPER_CARD
    card.write_text(card.read_text(encoding="utf-8").replace(
        "max_lines_per_paper = 220", "max_lines_per_paper = 3"
    ), encoding="utf-8")
    _write(tmp_path, PAPER_PATH, "行\n" * 4)
    _write(tmp_path, Path("docs") / "archive" / "history.md", "行\n" * 221)
    hits = papers.check(tmp_path, _files(tmp_path))
    assert hits and all(PAPER_PATH.as_posix() in hit for hit in hits)


@pytest.mark.parametrize("replacement", ["0", "true", '"220"'])
def test_invalid_paper_limit_is_tool_broken(tmp_path: Path, replacement: str) -> None:
    _card(tmp_path, PAPER_CARD)
    card = tmp_path / PAPER_CARD
    card.write_text(card.read_text(encoding="utf-8").replace(
        "max_lines_per_paper = 220", f"max_lines_per_paper = {replacement}"
    ), encoding="utf-8")
    with pytest.raises(ToolBroken):
        papers.check(tmp_path, _files(tmp_path))


CONFIG = '''[settings]
limit = 150
enabled = true
name = "測試值"
[[contract]]
name = "other"
value = 0.2
[[contract]]
name = "rom.search"
value = 0.001
'''


def _number_tree(root: Path, text: str, config: str = CONFIG) -> list[Path]:
    _card(root, NUMBER_CARD)
    _write(root, ARCHIVE_PATH, text)
    _write(root, CONFIG_PATH, config)
    return _files(root)


@pytest.mark.parametrize("key,value", [
    ("settings.limit", "150.0"),
    ("settings.enabled", "true"),
    ("settings.name", '"測試值"'),
    ("contract[name=rom.search].value", "1e-3"),
    ('contract[name="rom.search"].value', "0.001"),
])
def test_equal_values_are_green(tmp_path: Path, key: str, value: str) -> None:
    files = _number_tree(tmp_path, f"`設定 {CONFIG_PATH.as_posix()} {key} = {value}`\n")
    assert numbers.check(tmp_path, files) == []


@pytest.mark.parametrize("key,value", [
    ("settings.limit", "149"), ("settings.limit", "true"),
    ("settings.enabled", "1"), ("settings.name", '"錯值"'),
    ("missing.key", "150"), ("settings.limit", "讀不懂"),
    ("settings.limit", "[150]"), ("settings.limit", "150\nother = 1"),
    ("contract[name=missing].value", "0.001"),
    ("contract[name=rom.search].missing", "0.001"),
    ("settings[name=foo].limit", "150"),
    ("settings..limit", "150"),
])
def test_bad_marker_is_a_located_violation(tmp_path: Path, key: str, value: str) -> None:
    # 換行不屬於一個行內標記，另以同行的非法 TOML 賦值驗值解析失敗。
    value = value.replace("\n", " ")
    marker = f"`設定 {CONFIG_PATH.as_posix()} {key} = {value}`"
    files = _number_tree(tmp_path, "# 標題\n" + marker + "\n")
    hits = numbers.check(tmp_path, files)
    assert hits and any(f"{ARCHIVE_PATH.as_posix()}:2" in hit and marker in hit for hit in hits)


def test_multiple_markers_on_one_line_are_all_checked(tmp_path: Path) -> None:
    files = _number_tree(tmp_path,
        f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150` "
        f"`設定 {CONFIG_PATH.as_posix()} settings.enabled = false`\n")
    hits = numbers.check(tmp_path, files)
    assert hits and "settings.enabled" in hits[0]


def test_duplicate_selector_is_red(tmp_path: Path) -> None:
    files = _number_tree(tmp_path,
        f"`設定 {CONFIG_PATH.as_posix()} contract[name=rom.search].value = 0.001`\n",
        CONFIG + '[[contract]]\nname = "rom.search"\nvalue = 0.001\n')
    assert numbers.check(tmp_path, files)


@pytest.mark.parametrize("config", [None, "not valid TOML", 'value = "unterminated'])
def test_missing_or_unreadable_referenced_toml_is_red(tmp_path: Path, config: str | None) -> None:
    files = _number_tree(tmp_path, f"`設定 {MISSING_PATH.as_posix()} x = 1`\n")
    if config is not None:
        files.append(_write(tmp_path, MISSING_PATH, config))
    assert numbers.check(tmp_path, files)


@pytest.mark.parametrize("path", [
    Path("..") / "outside.toml", Path("/") / "tmp" / "outside.toml",
    Path("blueprint") / "config.txt",
])
def test_non_repo_toml_path_is_red(tmp_path: Path, path: Path) -> None:
    files = _number_tree(tmp_path, f"`設定 {path} settings.limit = 150`\n")
    assert numbers.check(tmp_path, files)


def test_missing_markers_is_tool_broken_and_reports_document_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    files = _number_tree(tmp_path, "# 沒有標記\n")
    with pytest.raises(ToolBroken, match="0 個"):
        numbers.check(tmp_path, files)
    assert "1 份" in capsys.readouterr().err


def test_missing_card_is_tool_broken(tmp_path: Path) -> None:
    _write(tmp_path, PAPER_PATH, "`設定 x.toml v = 1`\n")
    with pytest.raises(ToolBroken):
        numbers.check(tmp_path, _files(tmp_path))


@pytest.mark.parametrize("card", ["broken", 'id = "doc-numbers-match-config"'])
def test_broken_card_or_settings_is_tool_broken(tmp_path: Path, card: str) -> None:
    files = _number_tree(tmp_path, f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150`\n")
    _write(tmp_path, NUMBER_CARD, card)
    with pytest.raises(ToolBroken):
        numbers.check(tmp_path, files)


def test_scope_covers_docs_and_all_candidate_toml_files(tmp_path: Path) -> None:
    files = _number_tree(tmp_path, f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150`\n")
    files.append(_write(tmp_path, Path("other") / "unreferenced.toml", "unreadable TOML"))
    files.append(_write(tmp_path, Path("docs") / "archive" / "ignored.txt", "不是文件"))
    picked = numbers.targets(tmp_path, files)
    assert {p.relative_to(tmp_path).as_posix() for p in picked} == {
        ARCHIVE_PATH.as_posix(), CONFIG_PATH.as_posix(),
        NUMBER_CARD.as_posix(), (Path("other") / "unreferenced.toml").as_posix(),
    }
    assert numbers.check(tmp_path, files) == []


# ---- 審查第一輪補的考卷 ----

def test_untracked_toml_is_not_a_candidate(tmp_path: Path) -> None:
    files = _number_tree(tmp_path, "`設定 untracked.toml x = 1`\n")
    _write(tmp_path, "untracked.toml", "x = 1\n")
    hits = numbers.check(tmp_path, files)
    assert hits and "untracked.toml" in hits[0]


def test_single_line_triple_backtick_code_does_not_open_fence(tmp_path: Path) -> None:
    files = _number_tree(tmp_path,
        f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150`\n"
        "```範例```\n"
        f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 999`\n")
    hits = numbers.check(tmp_path, files)
    assert len(hits) == 1 and f"{ARCHIVE_PATH.as_posix()}:3" in hits[0]


def test_trailing_comment_after_value_is_red(tmp_path: Path) -> None:
    files = _number_tree(tmp_path, f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150 # 其實是 999`\n")
    assert numbers.check(tmp_path, files)


def test_hash_inside_quoted_string_is_still_a_value(tmp_path: Path) -> None:
    config = CONFIG.replace('name = "測試值"', 'name = "a#b"')
    files = _number_tree(tmp_path, f'`設定 {CONFIG_PATH.as_posix()} settings.name = "a#b"`\n', config)
    assert numbers.check(tmp_path, files) == []


@pytest.mark.parametrize("value", [
    '"""a" # b"""', "'''a' # b'''", '"""a""""', '"""a"""""', "'''a''''", "'''a'''''"])
def test_hash_inside_toml_multiline_string_is_value(tmp_path: Path, value: str) -> None:
    config = CONFIG.replace('name = "測試值"', f"name = {value}")
    files = _number_tree(tmp_path, f"`設定 {CONFIG_PATH.as_posix()} settings.name = {value}`\n", config)
    assert numbers.check(tmp_path, files) == []


def test_comment_after_quoted_value_is_red_even_when_comment_ends_with_same_quote(tmp_path: Path) -> None:
    marker = f'`設定 {CONFIG_PATH.as_posix()} settings.name = "測試值" # 其實是 "錯值"`'
    files = _number_tree(tmp_path, marker + "\n")
    hits = numbers.check(tmp_path, files)
    assert len(hits) == 1 and "註解" in hits[0] and marker in hits[0]


def test_double_backtick_example_does_not_turn_inner_marker_into_a_check(tmp_path: Path) -> None:
    files = _number_tree(tmp_path,
        f"`` `設定 {CONFIG_PATH.as_posix()} settings.limit = 999` ``\n"
        f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150`\n")
    assert numbers.check(tmp_path, files) == []


def test_frontmatter_control_explains_all_three_compliant_background_files() -> None:
    why = (REPO / "governance/fixtures/doc-frontmatter-and-dates/control/WHY.txt").read_text(encoding="utf-8")
    assert "另外三份是**合規的背景**" in why


def test_bare_prefix_is_not_a_marker(tmp_path: Path) -> None:
    files = _number_tree(tmp_path,
        "點選 `設定` 開啟\n"
        f"`設定 {CONFIG_PATH.as_posix()} settings.limit = 150`\n")
    assert numbers.check(tmp_path, files) == []


# ---- 老闆 12-10 回 1 三張大紙另訂上限；12-27（#2207）改成一律 220，覆寫表留空 ----

def _with_override(root: Path, text: str) -> None:
    card = root / PAPER_CARD
    body = card.read_text(encoding="utf-8")
    start = body.index("max_lines_per_paper_overrides = ")
    end = body.index("\n", start)
    card.write_text(body[:start] + f"max_lines_per_paper_overrides = {text}" + body[end:], encoding="utf-8")


BIG_PAPERS = (
    "stage-two-furniture-v1-boxes-single-bounce-approximate-ranking.md",
    "optimization-stages-room-with-positions-then-layout-then-zoned-materials.md",
    "wall-constructions-three-lanes-komatsu-measured-table.md",
)


def test_card_keeps_an_empty_override_table() -> None:
    # 2026-12-27（#2207）：一律 220 行，三張大紙的 180 收掉；鍵要留著，檢查程式照樣讀它。
    import tomllib
    raw = tomllib.loads((REPO / PAPER_CARD).read_text(encoding="utf-8"))["settings"]
    assert raw["max_lines_per_paper_overrides"] == {}


@pytest.mark.parametrize("name", BIG_PAPERS)
@pytest.mark.parametrize("count,want", [(220, False), (221, True)])
def test_big_papers_follow_the_general_limit(tmp_path: Path, name: str, count: int, want: bool) -> None:
    _card(tmp_path, PAPER_CARD)
    paper = Path("docs") / "decisions" / name
    _write(tmp_path, paper, "一行\n" * count)
    hits = papers.check(tmp_path, _files(tmp_path))
    assert bool(hits) is want
    assert all(paper.as_posix() in hit and "221" in hit for hit in hits)


@pytest.mark.parametrize("width,want", [(440, False), (441, True)])
def test_line_width_boundary(tmp_path: Path, width: int, want: bool) -> None:
    _card(tmp_path, PAPER_CARD)
    _write(tmp_path, PAPER_PATH, "字" * width + "\n")
    hits = papers.check(tmp_path, _files(tmp_path))
    assert bool(hits) is want
    assert all(PAPER_PATH.as_posix() in hit and "441" in hit for hit in hits)


@pytest.mark.parametrize("limit,count,want", [
    (180, 151, False), (180, 180, False), (180, 181, True),  # 比一般值嚴的那一格也照它自己的
    (240, 221, False), (240, 240, False), (240, 241, True),  # 比一般值寬的那一格
])
def test_override_sets_the_limit_only_for_listed_paper(tmp_path: Path, limit: int, count: int, want: bool) -> None:
    _card(tmp_path, PAPER_CARD)
    _with_override(tmp_path, f'{{ "{PAPER_PATH.as_posix()}" = {limit} }}')
    _write(tmp_path, PAPER_PATH, "一行\n" * count)
    hits = papers.check(tmp_path, _files(tmp_path))
    assert bool(hits) is want
    if want:
        assert any(PAPER_PATH.as_posix() in hit and str(limit) in hit for hit in hits)


def test_unlisted_paper_keeps_default_limit(tmp_path: Path) -> None:
    _card(tmp_path, PAPER_CARD)
    _with_override(tmp_path, f'{{ "{PAPER_PATH.as_posix()}" = 180 }}')
    other = Path("docs") / "decisions" / "other.md"
    _write(tmp_path, other, "一行\n" * 221)
    hits = papers.check(tmp_path, _files(tmp_path))
    assert hits and all(other.as_posix() in hit for hit in hits)


@pytest.mark.parametrize("value", ["0", '"180"', None, "true"])
def test_bad_override_is_tool_broken(tmp_path: Path, value: str | None) -> None:
    text = "[180]" if value is None else f'{{ "{PAPER_PATH.as_posix()}" = {value} }}'
    _card(tmp_path, PAPER_CARD)
    _with_override(tmp_path, text)
    with pytest.raises(ToolBroken):
        papers.check(tmp_path, _files(tmp_path))


# ---- 程式檔與函式的大小（#2207，Florian 2026-12-27 核准 1000→1500、68→100，分支 42 不動）----

SIZE_PROBE = "/".join(("src", "aosr", "probe.py"))


def _size_hits(root: Path, text: str) -> list[str]:
    """用真正的寫法警衛卡判一支假程式，只留講這支檔的那幾筆（卡上具名的輸出檔在這棵假樹裡都不在）。"""
    _card(root, STYLE_CARD)
    _write(root, SIZE_PROBE, text)
    return [hit for hit in style_guard.check(root, _files(root)) if hit.startswith(SIZE_PROBE)]


def _function(lines: int) -> str:
    return "def probe() -> None:\n    \"\"\"說明不算行數。\"\"\"\n" + "    x = 1\n" * (lines - 1)


@pytest.mark.parametrize("text,said", [
    ("x = 1\n" * 1500, ""), ("x = 1\n" * 1501, "1501 行"),
    (_function(100), ""), (_function(101), "101 行"),
    ("def probe(x: int) -> None:\n" + "    if x: x = 1\n" * 42, ""),
    ("def probe(x: int) -> None:\n" + "    if x: x = 1\n" * 43, "43 個分支"),
], ids=["file-1500", "file-1501", "function-100", "function-101", "branches-42", "branches-43"])
def test_size_limits_on_the_real_card(tmp_path: Path, text: str, said: str) -> None:
    hits = _size_hits(tmp_path, text)
    assert len(hits) == bool(said)
    assert all(said in hit for hit in hits)


# ---- 大功能分段驗收的三段硬條件與兩處改字（#2207 第 1 輪審查；#2278 從五席位搬到自己一張紙）：少寫一句，照紙做的人就會漏核 ----

WAVES = "large-feature-waves-and-light-review"


@pytest.mark.parametrize("name,words", [
    (WAVES, ("兩桶各自核算", "不准互相抵銷", "實收 = N − D + A", "實收 ≥ F − D", "保留題必須全在", "多掉一題、收據不完整")),
    (WAVES, ("3B", "獨立的差異方案", "3A 通過前不准套用", "原來那一關的審查者按實際差異嚴格複驗")),
    (WAVES, ("觸發的事件", "base 與 head 的提交", "實際 checkout 的提交與它的樹雜湊", "明印「檔位 full」", "十二片每一片的完整收據")),
    ("stage-three-gradient-search-objective-findings-and-template-rounds", ("低頻的尺與大峰代理已由第 12 條取代",)),
    ("optimization-stages-room-with-positions-then-layout-then-zoned-materials",
     ("有厚度的板也一樣，照活塞型算它的固定薄層係數", "沒有厚度的面才只套牆面阻抗")),
], ids=["兩桶對帳", "退役兩步", "凍結頭", "第十二條取代", "有厚度的板"])
def test_reviewed_clauses_stay_on_paper(name: str, words: tuple[str, ...]) -> None:
    text = (REPO / "docs" / "decisions" / f"{name}.md").read_text(encoding="utf-8")
    assert [word for word in words if word not in text] == []
