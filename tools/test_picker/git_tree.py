"""讀 Git 提交裡的路徑與檔案，供任意分支及歷史回測使用。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import TracebackType
from typing import Self


class GitError(Exception):
    pass


class GitTree:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.reader: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self.reader = subprocess.Popen(
            ("git", "cat-file", "--batch"), cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        if self.reader is not None:
            self.reader.communicate()
            self.reader = None

    def run(self, *args: str, allowed: tuple[int, ...] = (0,)) -> str:
        result = subprocess.run(("git", *args), cwd=self.root, capture_output=True, encoding="utf-8")
        if result.returncode not in allowed:
            raise GitError(result.stderr.strip() or f"git {args[0]} 回 {result.returncode}")
        return result.stdout

    def commit(self, ref: str) -> str:
        return self.run("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip()

    def merge_base(self, base: str, head: str) -> str:
        return self.run("merge-base", self.commit(base), head).strip()

    def files(self, head: str) -> dict[str, str]:
        rows = self.run("ls-tree", "-r", "-z", head).split("\0")
        files = {}
        for row in filter(None, rows):
            fields, path = row.split("\t", 1)
            _, kind, oid = fields.split()
            if kind == "blob":
                files[path] = oid
        return files

    def blob(self, oid: str) -> str:
        if self.reader is None or self.reader.stdin is None or self.reader.stdout is None:
            raise GitError("請先開啟 Git 物件讀取器")
        self.reader.stdin.write(oid.encode("ascii") + b"\n")
        self.reader.stdin.flush()
        header = self.reader.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise GitError(f"讀不到 Git blob {oid}")
        contents: bytes = self.reader.stdout.read(int(header[2]))
        self.reader.stdout.read(1)
        return contents.decode("utf-8")
