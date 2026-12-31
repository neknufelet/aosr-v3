"""影子版逐題對帳（#2264）：這一跑的全套清點對上一跑成功主線的清點，印出並存檔保留、新增、刪除了哪些題。

只記不擋：缺歷史、舊格式、平台讀不到、清單壞掉或真的刪了題，都寫進紀錄後照樣回 0；紅綠只由收尾那支檢查判。
放在清點工作封存之後，不碰封存好的證據，也不進收尾的判決。
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType

from governance.exit_codes import ToolBroken, note
from governance.shard_timing import validate_snapshot
from governance.status.shard_history import RetryBudget, command
from governance.verify_shards import Registry, load_registry

# 兩籃照最長符合的前綴分；只用來分開報數，地板住在綠燈卡上，這裡不判。
BASKETS = ('tests.engine.', 'tests.')
# 日誌每籃每種各印幾題；完整名單在存檔裡。
SHOWN = 20
# 平台卡住時最多等這麼久就放棄對照，不拖累清點工作自己的時間上限。
DEADLINE_SECONDS = 180
OUT = Path('governance/receipts') / 'shadow' / 'tests.json'
SKIPPED = '首跑／舊格式略過對照'


class NoHistory(Exception):
    """沒有可比的上一跑：第一次有清點工作、舊格式，或退回快照。"""


def read_listing(raw: bytes) -> Counter[tuple[str, str]]:
    """逐題清單讀成 (籃子, 題號) 的多重集合；題號相同而出現次數不同也看得到。"""
    rows: Counter[tuple[str, str]] = Counter()
    try:
        for line in raw.decode('utf-8').splitlines():
            row = json.loads(line)
            classname, nodeid = row['classname'], row['nodeid']
            rows[next((name for name in BASKETS if f'{classname}.'.startswith(name)), '其他'), str(nodeid)] += 1
    except (ValueError, KeyError, TypeError) as exc:
        raise NoHistory(f'逐題清單讀不懂：{type(exc).__name__}: {exc}') from exc
    if not rows:
        raise NoHistory('逐題清單是空的')
    return rows


def compare(now: Counter[tuple[str, str]], before: Counter[tuple[str, str]]) -> dict[str, dict[str, object]]:
    """每籃的保留、新增、刪除題數與題名；改名或搬檔會同時算一題刪除、一題新增。"""
    result: dict[str, dict[str, object]] = {}
    names = sorted({basket for basket, _ in (*now, *before)} | set(BASKETS))
    for name in names:
        ours, theirs = (Counter({node: count for (basket, node), count in rows.items() if basket == name})
                        for rows in (now, before))
        added, deleted = ours - theirs, theirs - ours
        result[name] = {'kept': (ours & theirs).total(), 'added': added.total(), 'deleted': deleted.total(),
                        'added_names': sorted(added.elements()), 'deleted_names': sorted(deleted.elements())}
    return result


def summary(result: Mapping[str, Mapping[str, object]]) -> list[str]:
    """給日誌看的摘要：每籃一行數字，再列前幾題變動的題名。"""
    lines: list[str] = []
    for name, row in result.items():
        lines.append(f'{name} 保留 {row["kept"]}、新增 A={row["added"]}、刪除 D={row["deleted"]}')
        for label, key in (('新增', 'added_names'), ('刪除', 'deleted_names')):
            nodes = row[key]
            if not isinstance(nodes, list):
                continue
            lines += [f'  {label} {node}' for node in nodes[:SHOWN]]
            if len(nodes) > SHOWN:
                lines.append(f'  {label}還有 {len(nodes) - SHOWN} 題，完整名單在收據 {OUT}')
    return lines


def previous_listing(snapshot: Mapping[str, object], repository: str, registry: Registry,
                     call: Callable[[list[str]], str]) -> tuple[dict[str, object], bytes]:
    """共用快照記的那一跑成功主線、第一個清點工作交的逐題清單；雜湊與跑號對不上就不拿來比。"""
    if snapshot['timing_source'] != 'history':
        raise NoHistory(f"共用快照沒有上一跑：{snapshot['reason']}")
    run_id, collector = str(snapshot['run_id']), registry.collectors[0]
    endpoint = f'repos/{repository}/actions/runs/{run_id}'
    attempt = json.loads(call(['gh', 'api', endpoint]))['run_attempt']
    artifact = f'receipts-{run_id}-{attempt}-{collector}'
    rows = json.loads(call(['gh', 'api', f'{endpoint}/artifacts?name={artifact}']))['artifacts']
    if not [row for row in rows if not row['expired']]:
        raise NoHistory(f'上一跑 {run_id} 沒有清點收據 {artifact}（那時還沒有清點工作，或收據已過期）')
    with TemporaryDirectory(prefix='aosr-shard-shadow-') as temporary:
        out = Path(temporary) / 'part'
        call(['gh', 'run', 'download', run_id, '--repo', repository, '--name', artifact, '--dir', str(out)])
        folder = out / Path(registry.evidence.dir).name
        try:
            raw = (folder / registry.evidence.expected).read_bytes()
            manifest = json.loads((folder / registry.evidence.manifest).read_text(encoding='utf-8'))
            sealed = (manifest['run_id'], manifest['collector'], manifest['expected']['sha256'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise NoHistory(f'上一跑 {run_id} 的清點收據是別種格式：{type(exc).__name__}: {exc}') from exc
    if sealed != (run_id, collector, hashlib.sha256(raw).hexdigest()):
        raise ToolBroken(f'上一跑 {run_id} 的清點清單跟它自己的封存對不上')
    return {'run_id': run_id, 'run_attempt': attempt, 'sha': snapshot['sha']}, raw


@contextmanager
def deadline(seconds: int) -> Iterator[None]:
    """整段對照的時間上限；到點丟 TimeoutError，由入口記下原因。"""
    def expire(_number: int, _frame: FrameType | None) -> None:
        raise TimeoutError(f'對照超過 {seconds} 秒，放棄')
    before = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def shadow(root: Path, env: Mapping[str, str], call: Callable[[list[str]], str]) -> dict[str, object]:
    """讀這一跑封存好的清單，跟上一跑比；沒有上一跑就只記略過的原因。"""
    registry = load_registry(root / 'governance/verify-shards.toml')
    now = read_listing((root / registry.evidence.dir / registry.evidence.expected).read_bytes())
    record: dict[str, object] = {'collected': {name: sum(count for (basket, _), count in now.items() if basket == name)
                                               for name in BASKETS}}
    try:
        snapshot = validate_snapshot(json.loads(env['AOSR_TIMING_SNAPSHOT']))
        previous, raw = previous_listing(snapshot, env['GITHUB_REPOSITORY'], registry, call)
        return {**record, 'status': 'compared', 'previous': previous, 'baskets': compare(now, read_listing(raw))}
    except NoHistory as exc:
        return {**record, 'status': 'skipped', 'reason': f'{SKIPPED}：{exc}'}


def main(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None,
         call: Callable[[list[str]], str] | None = None, seconds: int = DEADLINE_SECONDS) -> int:
    """永遠回 0。任何意外都是一筆紀錄，不是一個離開碼：這一步紅了會把清點工作、再把收尾一起弄紅。"""
    del argv  # 沒有參數；這裡不解析，免得多打一個字就回 2
    root = Path.cwd()
    budget = RetryBudget(1)
    try:
        with deadline(seconds):
            record = shadow(root, os.environ if env is None else env,
                            call if call is not None else lambda words: command(words, budget=budget))
    except Exception as exc:  # 只記不擋：這一層刻意接住全部，原因原文進紀錄
        record = {'status': 'failed', 'reason': f'對照沒做成（只記不擋）：{type(exc).__name__}: {str(exc)[:500]}'}
    try:
        baskets = record.get('baskets')
        lines = summary(baskets) if isinstance(baskets, dict) else [str(record['reason'])]
        note('影子版逐題對帳（只記不擋）：\n' + '\n'.join(lines))
        target = root / OUT
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1) + '\n', encoding='utf-8')
    except (OSError, ValueError) as exc:
        note(f'影子版逐題對帳寫不進收據（只記不擋）：{exc}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
