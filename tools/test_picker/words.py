"""從消失的畫面字樣找還在引用舊字的考卷。"""

from __future__ import annotations

import re
import subprocess

from tools.test_picker.git_tree import GitError, GitTree

QUOTED = re.compile(r"([\"'`])((?:\\.|(?!\1).)*?)\1")
HTML_TEXT = re.compile(r">\s*([^<>{}]+?)\s*<")
TEMPLATE = re.compile(r"\$?\{[^{}]+\}|%[sdif]")
CJK = re.compile(r"[\u3400-\u9fff]")
ENGLISH = re.compile(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+")
DIFF_HUNK = re.compile(r"^@@ ")
QUOTE = r"[\"'`]"
VALUE = r"[^\"'`<>\r\n]+"


def line_words(line: str) -> set[str]:
    line = line.strip()
    if line.startswith(("//", "/*", "*", "#", "<!--", '"""', "'''")):
        return set()
    candidates = [match[2] for match in QUOTED.finditer(line)] + HTML_TEXT.findall(line)
    static = {value.strip(): TEMPLATE.sub("", value) for value in candidates}
    return {value for value, text in static.items() if len(CJK.findall(text)) >= 2 or ENGLISH.search(text)}


def removed_words(patch: str) -> set[str]:
    old: set[str] = set()
    new: set[str] = set()
    removed: set[str] = set()
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            removed.update(old - new)
            old, new = set(), set()
            in_hunk = False
        elif DIFF_HUNK.match(line):
            in_hunk = True
        elif in_hunk and line.startswith("-"):
            old.update(line_words(line[1:]))
        elif in_hunk and line.startswith("+"):
            new.update(line_words(line[1:]))
    return removed | (old - new)


def interpolated(parts: list[str]) -> str:
    start = re.escape(parts[0]) if parts[0] else QUOTE
    end = re.escape(parts[-1]) if parts[-1] else QUOTE
    # 每個字面片段取第一個符合的位置。鎖住已找到的片段，避免長模板重試所有插值切分。
    interior = "".join(f"(?>{VALUE}?{re.escape(part)})" for part in parts[1:-1] if part)
    return f"{start}{interior}{VALUE}?{end}"


def search_patterns(words: set[str]) -> dict[tuple[str, str], set[str]]:
    """短字要求等值，樣板保留插值位置，長片段也可對應獨立的斷言文字。"""
    results: dict[tuple[str, str], set[str]] = {}
    for word in words:
        parts = TEMPLATE.split(word)
        distinctive = len(CJK.findall("".join(parts))) >= 4 or bool(ENGLISH.search("".join(parts)))
        patterns = set()
        if len(parts) == 1:
            literal = re.escape(word)
            patterns.add((literal if distinctive else QUOTE + literal + QUOTE, word))
        elif distinctive:
            static = [part.strip() for part in parts if part.strip()]
            patterns.add((interpolated(parts), max(static, key=len)))
            patterns.update((QUOTE + re.escape(part) + QUOTE, part) for part in static
                            if len(CJK.findall(part)) >= 4 or ENGLISH.search(part))
        for pattern in patterns:
            results.setdefault(pattern, set()).add(word)
    return results


def word_matches(git: GitTree, base: str, head: str, tests: dict[str, str]) -> dict[str, list[str]]:
    paths = ("src/aosr/gui",)
    patch = git.run("diff", "--no-color", "--no-ext-diff", "--no-renames", "-U0", base, head, "--", *paths)
    patterns = search_patterns(removed_words(patch))
    if not patterns:
        return {}
    needles = {anchor for _, anchor in patterns}
    # 由 Git 在指定版本的 tests/ 先篩檔，再由 Python 記錄每支命中的舊字。
    result = subprocess.run(
        ("git", "grep", "-z", "-l", "-F", "-f", "-", head, "--", "tests"), cwd=git.root,
        input="\n".join(sorted(needles)) + "\n", capture_output=True, encoding="utf-8",
    )
    if result.returncode not in (0, 1):
        raise GitError(result.stderr.strip())
    regexes = [(re.compile(pattern), anchor, words) for (pattern, anchor), words in patterns.items()]
    matches = {}
    for full_path in filter(None, result.stdout.split("\0")):
        path = full_path.removeprefix(f"{head}:")
        if path not in tests:
            continue
        content = git.blob(tests[path])
        hits = {word for pattern, anchor, words in regexes if anchor in content and pattern.search(content)
                for word in words}
        if hits:
            matches[path] = sorted(hits)
    return matches
