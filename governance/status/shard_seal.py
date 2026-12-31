"""分片考完、或清點完成後，封存來源與證據位元組，供收尾裁判核對；不印判決行。

manifest 頂層為身分欄位，另有一格封存檔：分片封參數檔 args（帶共用耗時快照時多分配來源三格），
清點工作封逐題清單 expected。每格是 {path: 登記的檔名, sha256: 小寫雜湊, bytes: 實際位元組數}。
workflow_path 保留 owner/repo/ 前綴，workflow_ref 只存 @ 後的 ref。
run_id 與 run_attempt 保留正整數字串，github_sha 與 tested_sha 分開記。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from governance.exit_codes import TOOL_BROKEN, ToolBroken, note
from governance.verify_shards import Registry, collector_manifest_schema, load_registry, manifest_schema, run_identity
from governance.shard_timing import validate_snapshot

def _file_evidence(out: Path, name: str) -> dict[str, object]:
    """對實際位元組封存，檔案不存在或讀不開不能留下假 manifest。"""
    path = out / name
    try:
        content = path.read_bytes()
    except (OSError, ValueError) as exc:  # ValueError：路徑裡有 NUL
        raise ToolBroken(f'evidence {path}: 讀不開，實際 {exc}') from exc
    return {'path': name, 'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}


def _write_manifest(target: Path, manifest: Mapping[str, object]) -> None:
    """只建新檔；寫不開回 2。"""
    try:
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'manifest {target}: 寫不開，實際 {exc}') from exc


def seal_collector(registry: Registry, collector: str, out: Path, *, env: Mapping[str, str], head: Callable[[], str]) -> None:
    """清點工作封身分與逐題清單；已存在就回 2。"""
    if collector not in registry.collectors:
        raise ToolBroken(f'collector: 未登記 {collector!r}')
    target = out / registry.evidence.manifest
    if target.exists():
        raise ToolBroken(f'manifest: 已經存在 {str(target)!r}')
    _write_manifest(target, {'schema': collector_manifest_schema(), 'collector': collector, **run_identity(env, head),
                             'expected': _file_evidence(out, registry.evidence.expected)})


def seal(registry: Registry, shard: str, out: Path, *, env: Mapping[str, str], head: Callable[[], str]) -> None:
    """全部身分與參數檔驗好才建 manifest；已存在就回 2。"""
    if shard not in registry.shards:
        raise ToolBroken(f'shard: 未登記 {shard!r}')
    target = out / registry.evidence.manifest
    if target.exists():
        raise ToolBroken(f'manifest: 已經存在 {str(target)!r}')
    manifest: dict[str, object] = {'schema': manifest_schema(timed=False), 'shard': shard, **run_identity(env, head)}
    timing_path = out.parent / 'timing.json'
    if timing_path.exists():
        try:
            plan = json.loads(timing_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise ToolBroken(f'耗時分配封存讀不開：{exc}') from exc
        if not isinstance(plan, dict) or plan.keys() != {'timing_source', 'timing', 'assignment_sha256'}:
            raise ToolBroken('耗時分配封存欄位不完整')
        validate_snapshot(plan['timing'])
        manifest.update(plan)
        manifest['schema'] = manifest_schema(timed=True)
    manifest['args'] = _file_evidence(out, registry.evidence.args)
    _write_manifest(target, manifest)


def git_head() -> str:
    """正式入口讀被測樹的 HEAD；子程序故障與非零都回 2。"""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    except OSError as exc:
        raise ToolBroken(f'tested_sha: 取 HEAD 失敗，實際 {exc}') from exc
    if result.returncode != 0:
        raise ToolBroken(f'tested_sha: git rev-parse HEAD 回 {result.returncode}，實際 {result.stderr!r}')
    return result.stdout.strip()


def main(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None,
         head: Callable[[], str] = git_head) -> int:
    """雲端傳環境，本機考卷可注入環境與 HEAD；兩者不隱藏在純函式裡。"""
    parser = argparse.ArgumentParser(description='封存分片或清點工作的證據來源與雜湊')
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument('--shard')
    role.add_argument('--collector')
    parser.add_argument('--registry', type=Path, default=Path('governance/verify-shards.toml'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        root = Path.cwd()
        if not (root / 'pyproject.toml').is_file() or not (root / 'tests').is_dir():
            raise ToolBroken(f'cwd: 只准在 repo 根跑，實際 {root}')
        registry = load_registry(args.registry)
        out = args.out if args.out is not None else root / registry.evidence.dir
        identity = os.environ if env is None else env
        if args.collector is not None:
            seal_collector(registry, args.collector, out, env=identity, head=head)
        else:
            seal(registry, args.shard, out, env=identity, head=head)
    except ToolBroken as exc:
        note(f'分片封存回 2（工具自壞）：{exc}')
        return TOOL_BROKEN
    return 0


if __name__ == '__main__':
    sys.exit(main())
