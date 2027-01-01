"""照共用耗時快照與倉庫裡的考卷檔名寫出本片的 @參數檔；不清點、不匯入 pytest，也不印裁判的判決行。

全套清點由 shard_collect 那兩個獨立工作做（#2264）；這裡分錯、漏檔，收尾拿清點核對時會紅。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from governance.exit_codes import TOOL_BROKEN, ToolBroken, note
from governance.shard_timing import assignment_hash, chosen, from_snapshot, validate_snapshot
from governance.verify_shards import Registry, exam_files, load_registry, shard_args

# 環境帶進來的選項（可夾 -k、-o testpaths=…）與外掛（可在收集後悄悄刪題、不發 deselect）會縮小清點，也會縮小接著的實跑。
ENVIRONMENT_OPTIONS = ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS')


def guard_entry(root: Path, env: Mapping[str, str]) -> None:
    """準備與清點共用的入口守門：只准在 repo 根跑，環境不准夾帶選項或外掛。"""
    if not (root / 'pyproject.toml').is_file() or not (root / 'tests').is_dir():
        raise ToolBroken(f'cwd: 只准在 repo 根跑，實際 {root}')
    for name in ENVIRONMENT_OPTIONS:
        if env.get(name, '').strip():
            raise ToolBroken(f'{name}: 不收環境帶進來的選項或外掛，實際 {env[name]!r}')


def write_evidence(out: Path, name: str, text: str) -> None:
    """自行建目錄；非空目錄與不可寫輸出回 2，絕不覆蓋舊證據。"""
    try:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ToolBroken(f'out: 證據目錄非空 {str(out)!r}')
        with (out / name).open('x', encoding='utf-8', newline='\n') as target:
            target.write(text)
    except (OSError, ValueError) as exc:  # ValueError：路徑裡有 NUL
        raise ToolBroken(f'out {out}: 寫不了證據，實際 {exc}') from exc


def prepare(files: Iterable[str], registry: Registry, shard: str, out: Path, *, timing: object = None) -> str:
    """只看檔名算出本片參數檔並寫下；帶了共用快照就另存分配來源，供封存與收尾重算。"""
    listed = tuple(files)
    assignments = selected = None
    plan = None
    if timing is not None:
        snapshot = validate_snapshot(timing)
        assignments = from_snapshot(listed, registry, snapshot)
        selected, registry = chosen(listed, registry, snapshot)
        plan = {'timing_source': snapshot['timing_source'], 'timing': snapshot, 'assignment_sha256': assignment_hash(assignments)}
    args = shard_args(listed, registry, shard, assignments=assignments, selected=selected)
    write_evidence(out, registry.evidence.args, args)
    if plan is not None:
        try:
            with (out.parent / 'timing.json').open('x', encoding='utf-8') as target:
                json.dump(plan, target, ensure_ascii=False, sort_keys=True)
        except OSError as exc:
            raise ToolBroken(f'out {out}: 寫不了證據，實際 {exc}') from exc
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """命令列只產證據；ToolBroken 由同一個退出碼約定回 2。"""
    parser = argparse.ArgumentParser(description='照共用快照寫出本片要考的考卷檔')
    parser.add_argument('--shard', required=True)
    parser.add_argument('--registry', type=Path, default=Path('governance/verify-shards.toml'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        root = Path.cwd()
        guard_entry(root, os.environ)
        registry = load_registry(args.registry)
        if args.shard not in registry.shards:
            raise ToolBroken(f'shard: 未登記 {args.shard!r}')
        out = args.out if args.out is not None else root / registry.evidence.dir
        raw = os.environ.get('AOSR_TIMING_SNAPSHOT')
        try:
            timing = json.loads(raw) if raw is not None else None
        except ValueError as exc:
            raise ToolBroken(f'共用耗時快照讀不開：{exc}') from exc
        prepare(exam_files(root), registry, args.shard, out, timing=timing)
    except ToolBroken as exc:
        note(f'分片準備回 2（工具自壞）：{exc}')
        return TOOL_BROKEN
    return 0


if __name__ == '__main__':
    sys.exit(main())
