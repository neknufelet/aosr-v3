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
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType
from typing import cast

from governance.checks.green_shard_evidence import IDENTITY_KEYS, collector_manifest, listed_nodes
from governance.exit_codes import ToolBroken, note
from governance.shard_timing import validate_snapshot
from governance.status.shard_history import RetryBudget, command, successful_attempt
from governance.verify_shards import Registry, junit_address, load_registry

# 兩籃照最長符合的前綴分；只用來分開報數，地板住在綠燈卡上，這裡不判。
BASKETS = ('tests.engine.', 'tests.')
# 日誌每籃每種各印幾題；完整名單在存檔裡。
SHOWN = 20
# 平台卡住時最多等這麼久就放棄對照，不拖累清點工作自己的時間上限。
DEADLINE_SECONDS = 180
OUT = Path('governance/receipts') / 'shadow' / 'tests.json'
SKIPPED = '首跑／舊格式略過對照'
# 上一跑要是這一支工作流程；封存檔記的路徑前面多一段倉庫名。
WORKFLOW = '.github/workflows/verify.yml'


class NoHistory(Exception):
    """沒有可比的上一跑：第一次有清點工作、舊格式，或退回快照。"""


def read_listing(raw: bytes, where: str) -> Counter[tuple[str, str]]:
    """逐題清單讀成 (籃子, 題號) 的多重集合；格式跟收尾同一支嚴格解析器，缺欄、空值、跟題號對不上都拒收。"""
    return Counter((next((name for name in BASKETS if f'{junit_address(node)[0]}.'.startswith(name)), '其他'), node)
                   for node in listed_nodes(raw, where))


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


def previous_listing(snapshot: Mapping[str, object], repository: str, branch: str, registry: Registry,
                     call: Callable[[list[str]], str]) -> tuple[dict[str, object], bytes]:
    """共用快照記的那一跑成功主線、第一個清點工作交的逐題清單。

    快照之後那一跑可能被重跑，所以當場重核最新一次嘗試仍是成功主線，並固定用它的嘗試號；包的身分、大小與雜湊對不上就不比。
    """
    if snapshot['timing_source'] != 'history':
        raise NoHistory(f"共用快照沒有上一跑：{snapshot['reason']}")
    run_id, sha, collector = str(snapshot['run_id']), str(snapshot['sha']), registry.collectors[0]
    endpoint = f'repos/{repository}/actions/runs/{run_id}'
    run = json.loads(call(['gh', 'api', endpoint]))
    attempt = successful_attempt(run, sha, branch)
    if str(run.get('path', WORKFLOW)).partition('@')[0] != WORKFLOW:
        raise ToolBroken(f"上一跑 {run_id} 的工作流程是 {run['path']!r}，預期 {WORKFLOW!r}")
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
            sealed = (folder / registry.evidence.manifest).read_bytes()
            old = json.loads(sealed)
            # 舊格式沒有這幾格，在這裡就停；其餘不合一律當壞包（記 error），不當舊格式。
            for key in (*sorted(IDENTITY_KEYS - {'workflow_path'}), 'collector', 'expected'):
                old[key]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise NoHistory(f'上一跑 {run_id} 的清點收據是別種格式：{type(exc).__name__}: {exc}') from exc
    manifest = collector_manifest(sealed, f'上一跑 {run_id} 的清點封存檔')
    actual = manifest | {f'expected.{key}': value for key, value in cast(dict[str, object], manifest['expected']).items()}
    wanted: dict[str, object] = {
        'repository': repository, 'event': 'push', 'workflow_path': f'{repository}/{WORKFLOW}', 'workflow_ref': f'refs/heads/{branch}',
        'run_id': run_id, 'run_attempt': str(attempt), 'job': collector, 'collector': collector, 'github_sha': sha, 'tested_sha': sha,
        'expected.path': registry.evidence.expected, 'expected.bytes': len(raw),
        'expected.sha256': hashlib.sha256(raw).hexdigest()}
    wrong = [f'{key}={actual[key]!r}，預期 {value!r}' for key, value in wanted.items() if actual[key] != value]
    if wrong:
        raise ToolBroken(f'上一跑 {run_id} 的清點收據身分或封存對不上：{"；".join(wrong)}')
    return {'run_id': run_id, 'run_attempt': attempt, 'sha': sha}, raw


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
    now = read_listing((root / registry.evidence.dir / registry.evidence.expected).read_bytes(), '這一跑的逐題清單')
    record: dict[str, object] = {'collected': {name: sum(count for (basket, _), count in now.items() if basket == name)
                                               for name in BASKETS}}
    try:
        snapshot = validate_snapshot(json.loads(env['AOSR_TIMING_SNAPSHOT']))
        previous, raw = previous_listing(snapshot, env['GITHUB_REPOSITORY'], env['AOSR_DEFAULT_BRANCH'], registry, call)
        before = read_listing(raw, f"上一跑 {previous['run_id']} 的逐題清單")
        return {**record, 'status': 'compared', 'previous': previous, 'baskets': compare(now, before)}
    except NoHistory as exc:
        return {**record, 'status': 'skipped', 'reason': f'{SKIPPED}：{exc}'}


def write_new(root: Path, content: bytes) -> None:
    """只新建輸出檔：一層一層開資料夾，遇到符號連結不跟；檔案已經在（普通檔、符號連結、硬連結都算）就丟錯，絕不覆寫封存好的證據。"""
    folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in OUT.parent.parts:
            with suppress(FileExistsError):
                os.mkdir(name, dir_fd=folder)
            inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
            os.close(folder)
            folder = inner
        target = os.open(OUT.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=folder)
    finally:
        os.close(folder)
    with os.fdopen(target, 'wb') as stream:
        stream.write(content)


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
        text = str(exc)
        text = text if len(text) <= 600 else f'{text[:300]} …… {text[-300:]}'  # 缺哪一格寫在最後面，頭尾都留
        record = {'status': 'error', 'reason': f'對照沒做成（只記不擋）：{type(exc).__name__}: {text}'}
    try:
        baskets = record.get('baskets')
        lines = summary(baskets) if isinstance(baskets, dict) else [str(record['reason'])]
        note('影子版逐題對帳（只記不擋）：\n' + '\n'.join(lines))
        write_new(root, (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1) + '\n').encode())
    except (OSError, ValueError) as exc:
        note(f'影子版逐題對帳寫不進收據（只記不擋）：{OUT} 只新建，已經在就略過、不覆寫、不跟符號連結，實際 {type(exc).__name__}: {exc}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
