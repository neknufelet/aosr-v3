"""文件的行內設定標記必須對得上指名的 TOML；沒有標記不算乾淨。

掃描 docs 的 Markdown 與全部 TOML 候選路徑；候選只判路徑資格，指名的表才讀內容。
值採 TOML 純量寫法，選取條件另准不加引號的字串。
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from governance.exit_codes import ToolBroken, note, run
from governance.loader import expand_scope, setting_text

CARD_REL = "governance/rules/doc-numbers-match-config.toml"
SETTING_KEYS = ("docs_glob", "config_glob", "marker_prefix")
BACKTICK_RUN = re.compile(r"`+")
KEY_PART = re.compile(r"([^\s.\[\]=]+)(?:\[([^\s\[\]=]+)=([^\[\]]+)\])?")
BARE_SELECTOR = re.compile(r"[\w./:-]+")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
type Scalar = str | int | float | bool


def _read_toml(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _settings(scan_root: Path) -> dict[str, object]:
    try:
        data = _read_toml(scan_root / CARD_REL)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ToolBroken(f"讀不到卡 {CARD_REL}：{exc}") from exc
    raw = data.get("settings")
    if not isinstance(raw, dict) or set(raw) != set(SETTING_KEYS):
        raise ToolBroken(f"{CARD_REL} 的 [settings] 必須填滿 {SETTING_KEYS}")
    settings: dict[str, object] = {str(key): value for key, value in raw.items()}
    for key in SETTING_KEYS:
        setting_text(settings, key)
    return settings


def _picked(scan_root: Path, files: list[Path], pattern: str) -> list[Path]:
    names = [path.relative_to(scan_root).as_posix() for path in files]
    return [scan_root / name for name in sorted(expand_scope([pattern], names))]


def targets(scan_root: Path, files: list[Path]) -> list[Path]:
    """全部文件與候選設定路徑；不因今天有沒有標記而收窄掃描面。"""
    settings = _settings(scan_root)
    docs = _picked(scan_root, files, setting_text(settings, "docs_glob"))
    configs = _picked(scan_root, files, setting_text(settings, "config_glob"))
    return sorted({*docs, *configs, scan_root / CARD_REL})


def _scalar(raw: str) -> Scalar:
    quote = ""
    index = 0
    while index < len(raw):
        char = raw[index]
        if quote:
            if quote[0] == '"' and char == "\\":
                index += 2
                continue
            if len(quote) == 3 and char == quote[0]:
                end = index
                while end < len(raw) and raw[end] == char:
                    end += 1
                if end - index >= 3:
                    index = end
                    quote = ""
                    continue
            if raw.startswith(quote, index):
                index += len(quote)
                quote = ""
                continue
        elif char in "\"'":
            quote = char * 3 if raw.startswith(char * 3, index) else char
            index += len(quote)
            continue
        elif char == "#":
            raise ValueError(f"值後面不准接註解：{raw!r}")
        index += 1
    if quote:
        raise ValueError(f"值讀不懂：{raw!r}")
    try:
        data = tomllib.loads(f"value = {raw}")
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"值讀不懂：{raw!r}") from exc
    value = data.get("value")
    if set(data) != {"value"} or not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"值必須是數字、字串或 true／false：{raw!r}")
    return value


def _same(actual: object, expected: Scalar) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual == expected
    return isinstance(actual, str) and actual == expected


def _selector(raw: str) -> Scalar:
    try:
        return _scalar(raw)
    except ValueError:
        if BARE_SELECTOR.fullmatch(raw):
            return raw
        raise


def _lookup(data: dict[str, object], key: str) -> object:
    node: object = data
    remaining = key
    while remaining:
        part = KEY_PART.match(remaining)
        if part is None:
            raise ValueError(f"鍵讀不懂：{key}")
        name, field, raw = part.groups()
        if not isinstance(node, dict) or name not in node:
            raise ValueError(f"鍵找不到：{name}（{key}）")
        node = node[name]
        if field is not None:
            if not isinstance(node, list) or not all(isinstance(item, dict) for item in node):
                raise ValueError(f"{name} 不是表陣列")
            expected = _selector(raw.strip())
            matches = [item for item in node if isinstance(item, dict) and _same(item.get(field), expected)]
            if len(matches) != 1:
                raise ValueError(f"{name}[{field}={raw}] 選到 {len(matches)} 筆，必須剛好一筆")
            node = matches[0]
        remaining = remaining[part.end():]
        if remaining:
            if not remaining.startswith(".") or remaining == ".":
                raise ValueError(f"鍵讀不懂：{key}")
            remaining = remaining[1:]
    return node


def _marker_parts(marker: str, prefix: str) -> tuple[str, str, str]:
    body = marker[len(prefix):].strip()
    path, space, rest = body.partition(" ")
    if not space:
        raise ValueError("記號缺 TOML 路徑、鍵或值")
    # 選取條件中的等號不屬於賦值；鍵本身由 _lookup 再判讀。
    bracket = False
    for index, char in enumerate(rest):
        if char == "[":
            bracket = True
        elif char == "]":
            bracket = False
        elif char == "=" and not bracket:
            key, value = rest[:index].strip(), rest[index + 1:].strip()
            if key and value:
                return path, key, value
            break
    raise ValueError("記號必須寫成 TOML路徑 鍵 = 值")


def _compare(scan_root: Path, marker: str, prefix: str, configs: set[str]) -> None:
    rel, key, raw = _marker_parts(marker, prefix)
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".toml":
        raise ValueError(f"路徑必須是 repo 內的相對 TOML 路徑：{rel}")
    if path.as_posix() not in configs:
        raise ValueError(f"{rel} 不在版控裡的設定表候選（卡上 config_glob）")
    source = scan_root / path
    if not source.resolve().is_relative_to(scan_root.resolve()):
        raise ValueError(f"路徑指到 repo 外：{rel}")
    data = _read_toml(source)
    expected = _scalar(raw)
    actual = _lookup(data, key)
    if not _same(actual, expected):
        raise ValueError(f"{rel} 的 {key} 實際是 {actual!r}，記號寫 {expected!r}")


def _markers(text: str, prefix: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    fence = ""
    for number, line in enumerate(text.splitlines(), start=1):
        match = FENCE.match(line)
        if match:
            token, tail = match.groups()
            if not fence and token[0] == "`" and "`" in tail:
                match = None
        if match:
            token, tail = match.groups()
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not tail.strip():
                fence = ""
            continue
        if fence:
            continue
        runs = list(BACKTICK_RUN.finditer(line))
        index = 0
        while index < len(runs):
            opener = runs[index]
            closing = next((i for i in range(index + 1, len(runs))
                            if len(runs[i].group()) == len(opener.group())), None)
            if closing is None:
                index += 1
                continue
            if len(opener.group()) == 1:
                marker = line[opener.end():runs[closing].start()]
                if marker.startswith(prefix + " "):
                    found.append((number, marker))
            index = closing + 1
    return found


def check(scan_root: Path, files: list[Path]) -> list[str]:
    settings = _settings(scan_root)
    picked = targets(scan_root, files)
    docs = _picked(scan_root, picked, setting_text(settings, "docs_glob"))
    prefix = setting_text(settings, "marker_prefix")
    configs = {p.relative_to(scan_root).as_posix() for p in _picked(scan_root, picked, setting_text(settings, "config_glob"))}
    count = 0
    bad: list[str] = []
    for path in docs:
        rel = path.relative_to(scan_root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ToolBroken(f"讀不到文件 {rel}：{exc}") from exc
        for line, marker in _markers(text, prefix):
            count += 1
            try:
                _compare(scan_root, marker, prefix, configs)
            except (OSError, UnicodeError, ValueError) as exc:
                bad.append(f"{rel}:{line} `{marker}`：{exc}")
    note(f"掃了 {len(docs)} 份文件、查了 {count} 個設定標記")
    if not count:
        raise ToolBroken("查了 0 個設定標記，不能當成乾淨")
    return bad


if __name__ == "__main__":
    sys.exit(run(check, description="文件標記的數字必須符合指名 TOML 設定", targets=targets))
