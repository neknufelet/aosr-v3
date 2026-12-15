"""讀取並驗證人工對照表，對照檔名一律區分大小寫。"""

from __future__ import annotations

import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import cast

from governance.exit_codes import ToolBroken
from governance.test_picker.relationships import Relationships, is_test

MAPPING = Path(__file__).with_name("mapping.toml")


@dataclass(frozen=True)
class Rule:
    paths: tuple[str, ...]
    tests: tuple[str, ...]
    reason: str
    scan: bool


def patterns(raw: object, label: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or any(not isinstance(item, str) or not item.strip() for item in raw):
        raise ToolBroken(f"{label} 必須列出至少一個路徑樣式")
    return tuple(cast(list[str], raw))


REQUIRED = {"paths", "tests", "source", "reason"}


def entry(raw: object, label: str) -> Rule:
    if not isinstance(raw, dict) or not REQUIRED <= raw.keys() <= REQUIRED | {"scan"}:
        raise ToolBroken(f"{label} 需要 paths、tests、source 與 reason，選填只有 scan")
    why = raw["reason"]
    if raw["source"] != "人工" or not isinstance(why, str) or not why.strip() or not why.isprintable():
        raise ToolBroken(f"{label} 需要人工來源與一行理由")
    scan = raw.get("scan", False)
    if not isinstance(scan, bool):
        raise ToolBroken(f"{label} 的 scan 只能寫 true 或 false")
    return Rule(patterns(raw["paths"], f"{label} paths"), patterns(raw["tests"], f"{label} tests"), why, scan)


def matches(path: str, globs: Collection[str]) -> bool:
    return any(fnmatchcase(path, glob) for glob in globs)


class ManualMap:
    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if data.keys() != {"map"} or not isinstance(data["map"], list):
            raise ToolBroken(f"{path} 需要 [[map]] 人工對照列（空表可寫 map = []）")
        self.rules = tuple(entry(raw, f"{path} 第 {index} 列") for index, raw in enumerate(data["map"], 1))

    def validate(self, files: Collection[str]) -> None:
        tests = {path for path in files if is_test(path)}
        invalid = [
            f"第 {index} 列 {field} 的 {glob!r}"
            for index, rule in enumerate(self.rules, 1)
            for field, globs, candidates in (("paths", rule.paths, files), ("tests", rule.tests, tests))
            for glob in globs
            if not any(fnmatchcase(path, glob) for path in candidates)
        ]
        if invalid:
            raise ToolBroken(f"{self.path} 對不到現存檔：{'、'.join(invalid)}")

    def associations(self, changed: set[str], tests: set[str], *, scan: bool) -> Relationships:
        """scan 為真只取掃描整棵樹的列：考卷照樣入選，但不算替改到的檔找到使用者。"""
        links: Relationships = {}
        for index, rule in enumerate(self.rules, 1):
            if rule.scan != scan:
                continue
            reason = f"人工對照第 {index} 列（{rule.reason}）"
            sources = {path for path in changed if matches(path, rule.paths)}
            if not sources:
                continue
            targets = {test for test in tests if matches(test, rule.tests)}
            for path in sources:
                related = links.setdefault(path, {})
                for test in targets:
                    related.setdefault(test, set()).add(reason)
        return links
