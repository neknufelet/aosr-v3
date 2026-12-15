"""讀 Git 提交裡的路徑與檔案，供任意分支及歷史回測使用。"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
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

    def run(self, *args: str) -> str:
        result = subprocess.run(
            ("git", "--no-optional-locks", *args), cwd=self.root, capture_output=True,
            encoding="utf-8", errors="surrogateescape",
        )
        if result.returncode:
            raise GitError(f"git {args[0]} 回 {result.returncode}：{result.stderr.strip()}")
        return result.stdout

    def top_level(self) -> Path:
        return Path(self.run("rev-parse", "--show-toplevel").rstrip("\n"))

    def commit(self, ref: str) -> str:
        try:
            return self.run("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip()
        except GitError as exc:
            raise GitError(f"找不到 Git 提交 {ref!r}：{exc}") from exc

    def merge_base(self, base: str, head: str) -> str:
        return self.run("merge-base", self.commit(base), head).strip()

    def changed(self, base: str, head: str) -> set[str]:
        return set(paths(self.run("diff", "--name-only", "--no-renames", "--no-relative", "-z", base, head, "--")))

    def checkout_files(self) -> set[str]:
        rows = self.run("ls-files", "--cached", "--others", "--exclude-standard", "-z")
        return {path for path in paths(rows) if (self.root / path).is_file()}

    def dirty_paths(self) -> list[str]:
        rows = self.run("status", "--porcelain=v1", "--untracked-files=all", "--no-renames", "-z")
        return sorted({row[3:] for row in paths(rows)})

    def files(self, head: str) -> dict[str, str]:
        files = {}
        for row in paths(self.run("ls-tree", "-r", "-z", head)):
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
        if len(contents) != int(header[2]) or self.reader.stdout.read(1) != b"\n":
            raise GitError(f"Git blob 內容不完整 {oid}")
        return contents.decode("utf-8")


def paths(rows: str) -> Iterator[str]:
    return filter(None, rows.split("\0"))
