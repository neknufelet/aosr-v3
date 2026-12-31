"""在 repo 根獨立清點全套，寫出逐題清單；兩個清點工作各跑一次，收尾要兩份完全相同（#2264）。不印裁判的判決行。"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pytest

from governance.exit_codes import TOOL_BROKEN, ToolBroken, note
from governance.status.shard_prepare import guard_entry, write_evidence
from governance.verify_shards import collected_file, junit_address, load_registry


class Collector:
    """只在收集完成時取 session.items；不依據收到的 JUnit 反推預期清單。"""
    def __init__(self, root: Path | None = None) -> None:
        self.nodeids: tuple[str, ...] = ()
        self.deselected = 0
        self.root = root

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        """清點不能悄悄採用上層 repo 的設定，也不准縮小收集面：兩份清點會一樣少，互相核對看不出來。"""
        config = session.config
        if self.root is not None and config.rootpath.resolve() != self.root.resolve():
            raise pytest.UsageError(f'只准在 repo 根清點：cwd={self.root}，pytest root={config.rootpath}')
        if config.args_source is not pytest.Config.ArgsSource.TESTPATHS:
            raise pytest.UsageError(f'全套清點只准走設定的 testpaths，實際來源 {config.args_source.name}、參數 {config.args!r}')
        if config.getoption('ignore') or config.getoption('ignore_glob'):
            raise pytest.UsageError(f"全套清點不准帶 --ignore／--ignore-glob：{config.getoption('ignore')!r} {config.getoption('ignore_glob')!r}")

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        """-k、-m、--deselect、--sw 都走這個鉤子；記下來，清點完一律拒收。"""
        self.deselected += len(items)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """pytest 的原始 nodeid 與收集順序是唯一來源。"""
        self.nodeids = tuple(item.nodeid for item in session.items)


def collect_nodeids(*, runner: Callable[..., int] = pytest.main, root: Path | None = None) -> tuple[str, ...]:
    """行程內清點；捕捉 pytest 輸出，避免把全套代號灌進雲端日誌。"""
    collector = Collector(root)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            code = runner(['--collect-only', '-n', '0', '-q', '-p', 'no:cacheprovider'], plugins=[collector])
    except (OSError, ImportError) as exc:  # ImportError：外掛載入失敗，pytest 不轉成回傳碼
        raise ToolBroken(f'pytest 全套清點起不來: {exc}') from exc
    if code != 0:
        raise ToolBroken(f'pytest 全套清點離開碼 {code}: {log.getvalue()[-2000:]}')
    if collector.deselected:
        raise ToolBroken(f'全套清點被篩掉 {collector.deselected} 題（-k／-m／--deselect 之類）：篩過的不是全套')
    return collector.nodeids


def listing(nodeids: Iterable[str]) -> str:
    """逐題清單：一行一題的 JSON，照 pytest 收集順序，每出現一次就一行。

    每行帶 nodeid、考卷檔、junit 的 classname 與含參數的 name，收尾據此逐題對實跑結果。空清單與重複題回 2。
    """
    nodes = tuple(nodeids)
    if not nodes:
        raise ToolBroken('nodeid: 全套清點是空集合')
    if len(set(nodes)) != len(nodes):
        raise ToolBroken('nodeid: 全套清點出現重複題目')
    lines: list[str] = []
    for node in nodes:
        file = collected_file(node)
        classname, name = junit_address(node)
        lines.append(json.dumps({'nodeid': node, 'file': file, 'classname': classname, 'name': name}, separators=(',', ':')))
    return '\n'.join(lines) + '\n'


def main(argv: Sequence[str] | None = None) -> int:
    """命令列只產清單；ToolBroken 由同一個退出碼約定回 2。"""
    parser = argparse.ArgumentParser(description='獨立清點全套考卷，寫出逐題清單')
    parser.add_argument('--collector', required=True)
    parser.add_argument('--registry', type=Path, default=Path('governance/verify-shards.toml'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        root = Path.cwd()
        guard_entry(root, os.environ)
        registry = load_registry(args.registry)
        if args.collector not in registry.collectors:
            raise ToolBroken(f'collector: 未登記 {args.collector!r}')
        text = listing(collect_nodeids(root=root))
        write_evidence(args.out if args.out is not None else root / registry.evidence.dir, registry.evidence.expected, text)
        note(f'{args.collector} 清點全套 {text.count(chr(10))} 題')
    except ToolBroken as exc:
        note(f'全套清點回 2（工具自壞）：{exc}')
        return TOOL_BROKEN
    return 0


if __name__ == '__main__':
    sys.exit(main())
