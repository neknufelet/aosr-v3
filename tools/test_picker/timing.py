"""由雲端逐題 JUnit 彙成檔案題數、題秒與兩工人的理想用時。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self


@dataclass(frozen=True)
class FileTiming:
    cases: int
    total_seconds: float
    longest_seconds: float


@dataclass(frozen=True)
class Estimate:
    cases: int
    seconds: float
    missing: list[str]


@dataclass(frozen=True)
class Timing:
    run: int
    attempt: int
    sha: str
    created_at: str
    files: dict[str, FileTiming]

    @classmethod
    def read(cls, path: Path) -> Self:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(raw["run"], raw["attempt"], raw["sha"], raw["created_at"],
                   {name: FileTiming(*fields) for name, fields in raw["files"].items()})


def estimate(files: set[str], timings: Mapping[str, FileTiming], *, workers: int = 2) -> Estimate:
    rows = [timings[path] for path in sorted(files) if path in timings]
    seconds = max(sum(row.total_seconds for row in rows) / workers,
                  max((row.longest_seconds for row in rows), default=0.0))
    return Estimate(sum(row.cases for row in rows), seconds, sorted(files - timings.keys()))


def estimate_line(label: str, value: Estimate, files: Sequence[str]) -> str:
    if not files:
        return f"{label} 0 檔、0 題、0.0 分鐘"
    if len(value.missing) == len(files):
        return f"{label} {len(files)} 檔，題數及用時沒有資料"
    known = "其中有資料的檔案共 " if value.missing else ""
    return f"{label} {len(files)} 檔，{known}{value.cases} 題，兩工人估 {value.seconds / 60:.1f} 分鐘"
