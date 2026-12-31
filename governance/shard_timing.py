"""分片共用的純分配器：整群最大先放、路徑平手、缺值用中位數。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from typing import cast

from governance.exit_codes import ToolBroken
from governance.test_picker.tiers import FULL, full, narrowed, validate_plan
from governance.verify_shards import Registry, unregistered_shard


def history_sha(event: Mapping[str, object]) -> str:
    """合併請求釘住目標提交；主線推送釘住推送前提交。"""
    pull = event.get('pull_request')
    base = pull.get('base') if isinstance(pull, dict) else None
    sha = base.get('sha') if isinstance(base, dict) else event.get('before')
    if not isinstance(sha, str) or re.fullmatch('[0-9a-f]{40}', sha) is None:
        raise ToolBroken(f'歷史提交不完整：{sha!r}')
    return sha


def fallback(sha: str, reason: str) -> dict[str, object]:
    """共同快照明記退回與原因，不能把壞資料冒充零秒。"""
    return {'timing_source': 'fallback', 'run_id': None, 'sha': sha, 'reason': reason, 'times': {}}


def select_run(rows: Sequence[Mapping[str, object]], sha: str, branch: str) -> str:
    """只選這顆提交已完成成功的主線推送；多跑取最早跑號，不取啟動時的最新一跑。"""
    ids = [row['databaseId'] for row in rows if row.get('headSha') == sha and row.get('headBranch') == branch
           and row.get('event') == 'push' and row.get('status') == 'completed' and row.get('conclusion') == 'success'
           and type(row.get('databaseId')) is int]
    if not ids:
        raise ToolBroken('該提交沒有已完成而且成功的主線驗證')
    return str(min(cast(list[int], ids)))


def first_parent_chain(commits: Sequence[Mapping[str, object]], sha: str, limit: int) -> list[str]:
    """從起點沿第一父鏈往回，最多 limit 顆；清單外的父提交就停，不猜。"""
    parents: dict[str, str | None] = {}
    for row in commits:
        raw = row.get('parents')
        first = raw[0] if isinstance(raw, list) and raw else None
        parent = first.get('sha') if isinstance(first, dict) else None
        if isinstance(row.get('sha'), str):
            parents[cast(str, row['sha'])] = parent if isinstance(parent, str) else None
    if sha not in parents:
        raise ToolBroken('提交清單沒有起點那一顆')
    chain = [sha]
    while len(chain) < limit and parents.get(chain[-1]) in parents:
        chain.append(cast(str, parents[chain[-1]]))
    return chain


def nearest_success(chain: Sequence[str], rows: Sequence[Mapping[str, object]], branch: str) -> str:
    """起點沒有成功主線驗證時用最近一顆有的祖先（#1059）；整條都沒有才交給退回。"""
    for sha in chain:
        try:
            select_run(rows, sha, branch)
        except ToolBroken:
            continue
        return sha
    raise ToolBroken(f'起點連祖先共 {len(chain)} 顆主線提交都沒有已完成而且成功的主線驗證')


def resolve_snapshot(event: Mapping[str, object], reader: Callable[[str], tuple[str, dict[str, float]]],
                     locate: Callable[[str], str] = lambda sha: sha) -> dict[str, object]:
    """歷史讀不到時產生整跑共用的退回決定；分片不再獨自碰網路。快照的提交記實際讀秒數的那一顆。"""
    base = history_sha(event)
    try:
        sha = locate(base)
        run_id, times = reader(sha)
        return validate_snapshot({'timing_source': 'history', 'run_id': run_id, 'sha': sha, 'reason': '', 'times': times})
    except (ToolBroken, OSError, ValueError) as exc:
        return fallback(base, str(exc))


def _validate_spreads(files: set[str], registry: Registry) -> list[tuple[str, frozenset[str]]]:
    """確認分散清單的考卷都存在，且不與任何強制共片群組矛盾。"""
    spread_sets: list[tuple[str, frozenset[str]]] = []
    seen_names: set[str] = set()
    for spread in registry.spread:
        if spread.name in seen_names:
            raise ToolBroken(f'分散清單名稱重複：{spread.name}')
        seen_names.add(spread.name)
        members = frozenset(spread.files)
        missing = sorted(members - files)
        if missing:
            raise ToolBroken(f'分散清單考卷缺失：{spread.name}：{missing!r}')
        for group in registry.groups:
            if group.name.startswith('balance-'):
                continue
            overlap = sorted(members.intersection(group.files))
            if len(overlap) >= 2:
                raise ToolBroken(f'分散清單與群組矛盾：{spread.name} 與 {group.name} 同時包含 {overlap!r}')
        spread_sets.append((spread.name, members))
    return spread_sets


def speed_factor(machine: str | None, cpu_speed: Sequence[tuple[str, float]]) -> float:
    """這一型機器比平均慢幾倍；讀不到機型或登記簿沒有這一型就當平均機器，不猜。"""
    return dict(cpu_speed).get(machine, 1.0) if machine is not None else 1.0


def normalise(times: Mapping[str, float], machine: str | None, cpu_speed: Sequence[tuple[str, float]]) -> dict[str, float]:
    """把一片在某型機器上量到的秒數換成平均機器的秒數（#2252）：上一跑剛好抽到慢機的那一片，下一跑才不會被高估。"""
    factor = speed_factor(machine, cpu_speed)
    return {file: seconds / factor for file, seconds in times.items()}


def assign(files: Sequence[str], registry: Registry, times: Mapping[str, float]) -> dict[str, str]:
    """每群或單檔是一個單位；先避開同片已有同分散清單單位，再比含 head_start 的負載、檔數、片名。"""
    if not files or len(set(files)) != len(files):
        raise ToolBroken('考卷清單不得空白或重複')
    if any(isinstance(value, bool) or not math.isfinite(value) or value < 0 for value in times.values()):
        raise ToolBroken('歷史秒數必須有限且非負')
    known = [times[file] for file in sorted(files) if file in times]
    if not known:
        raise ToolBroken('歷史秒數沒有現存考卷')
    file_set = set(files)
    default = median(known)
    weights = {file: times.get(file, default) for file in files}
    grouped: set[str] = set()
    units: list[tuple[str, ...]] = []
    for group in registry.groups:
        # 舊 balance 群只是手動配平，並非共用前置；退回時才沿用。
        if group.name.startswith('balance-'):
            continue
        if not set(group.files) <= file_set or grouped.intersection(group.files):
            raise ToolBroken(f'群組考卷缺失或重複：{group.name}')
        grouped.update(group.files)
        units.append(tuple(sorted(group.files)))
    units.extend((file,) for file in sorted(file_set - grouped))
    spread_sets = _validate_spreads(file_set, registry)
    spread_counts = {name: dict.fromkeys(registry.shards, 0) for name, _ in spread_sets}
    loads = dict.fromkeys(sorted(registry.shards), 0.0)
    # 有別的步驟要跑的那幾片先帶著秒數起跑（登記簿的 head_start），分到的考卷就少一些、跟別片同時收尾。
    loads.update(registry.head_start)
    counts = dict.fromkeys(registry.shards, 0)
    assigned: dict[str, str] = {}
    for unit in sorted(units, key=lambda unit: (-sum(weights[file] for file in unit), unit)):
        unit_files = set(unit)
        hit_spreads = tuple(name for name, members in spread_sets if unit_files & members)
        shard = min(loads, key=lambda name: (
            *(spread_counts[spread_name][name] for spread_name in hit_spreads),
            loads[name], counts[name], name,
        ))
        assigned.update((file, shard) for file in unit)
        for spread_name in hit_spreads:
            spread_counts[spread_name][shard] += 1
        loads[shard] += sum(weights[file] for file in unit)
        counts[shard] += len(unit)
    return dict(sorted(assigned.items()))


def validate_snapshot(raw: object) -> dict[str, object]:
    """共用輸入必須完整；不准單片因壞快照自行退回而形成混用。plan（檔位計畫）選填，沒帶就是全套。"""
    keys = {'timing_source', 'run_id', 'sha', 'reason', 'times'}
    if not isinstance(raw, dict) or raw.keys() - {'plan'} != keys:
        raise ToolBroken('耗時快照欄位不完整')
    if 'plan' in raw:
        validate_plan(raw['plan'])
    if not isinstance(raw['sha'], str) or re.fullmatch('[0-9a-f]{40}', raw['sha']) is None:
        raise ToolBroken('耗時快照提交不完整')
    if not isinstance(raw['reason'], str) or not isinstance(raw['times'], dict):
        raise ToolBroken('耗時快照原因或秒數格式錯')
    if raw['timing_source'] == 'fallback':
        if raw['run_id'] is not None or raw['times'] or not raw['reason'].strip():
            raise ToolBroken('退回快照必須有原因且沒有歷史秒數')
    elif raw['timing_source'] == 'history':
        if not isinstance(raw['run_id'], str) or re.fullmatch('[1-9][0-9]*', raw['run_id']) is None or raw['reason']:
            raise ToolBroken('歷史快照必須有唯一跑號且沒有退回原因')
        if not raw['times'] or any(not isinstance(key, str) or isinstance(value, bool)
                                   or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                                   for key, value in raw['times'].items()):
            raise ToolBroken('歷史快照秒數必須有限且非負')
    else:
        raise ToolBroken('未知耗時來源')
    return cast(dict[str, object], raw)


def snapshot_plan(snapshot: Mapping[str, object]) -> dict[str, object] | None:
    """窄檔位的計畫；沒帶計畫或 full 都回 None，照全套判。"""
    plan = cast(dict[str, object] | None, snapshot.get('plan'))
    return None if plan is None or plan['tier'] == FULL else plan


def chosen(files: Sequence[str], registry: Registry, snapshot: Mapping[str, object]) -> tuple[tuple[str, ...], Registry]:
    """這一跑要考的檔與對應的登記簿：全套原樣，窄檔位只留計畫裡的考卷。清點不到的考卷或群組檔就是工具自壞。"""
    plan = snapshot_plan(snapshot)
    if plan is None:
        return tuple(files), registry
    tests = set(cast(list[str], plan['tests']))
    registered = {file for listed in (*(item.files for item in registry.groups), *(item.files for item in registry.spread))
                  for file in listed}
    missing = sorted((tests | registered) - set(files))
    if missing:
        raise ToolBroken(f'窄檔位的考卷或登記的群組檔清點不到：{missing[:5]!r}')
    return tuple(file for file in files if file in tests), narrowed(registry, tests)


def fill_empty(assigned: Mapping[str, str], registry: Registry) -> dict[str, str]:
    """窄檔位考卷少，先帶秒數的片可能一支都分不到，而空參數檔會跑全套：從支數最多的片撥一支不在群組裡的過去。"""
    result = dict(assigned)
    grouped = {file for group in registry.groups if not group.name.startswith('balance-') for file in group.files}
    for shard in registry.shards:
        if shard in result.values():
            continue
        counts = {name: sum(owner == name for owner in result.values()) for name in registry.shards}
        spare = [file for file in sorted(result) if file not in grouped and counts[result[file]] > 1]
        if not spare:
            raise ToolBroken(f'窄檔位的考卷不夠每片至少一支：{shard}')
        result[min(spare, key=lambda file: (-counts[result[file]], file))] = shard
    return dict(sorted(result.items()))


def from_snapshot(files: Sequence[str], registry: Registry, raw: object) -> dict[str, str]:
    """各片與本機預覽共用；整跑退回才採原登記簿與路徑雜湊（不看 head_start 也不看 spread）。"""
    snapshot = validate_snapshot(raw)
    selected, registry = chosen(files, registry, snapshot)
    times = cast(dict[str, float], snapshot['times'])
    if snapshot['timing_source'] == 'history':
        assigned = assign(selected, registry, times)
    else:
        assigned = {file: unregistered_shard(file, registry.shards) for file in selected}
        for group in registry.groups:
            assigned.update((file, group.shard) for file in group.files)
    return dict(sorted(assigned.items())) if snapshot_plan(snapshot) is None else fill_empty(assigned, registry)


def with_plan(snapshot: dict[str, object], plan: dict[str, object], files: Sequence[str],
              registry: Registry) -> dict[str, object]:
    """把檔位計畫併進共用快照；窄檔位只留用得到的秒數，而且要先分得出每片一支，分不出就升全套。"""
    if plan['tier'] == FULL:
        return {**snapshot, 'plan': plan}
    tests = set(cast(list[str], plan['tests']))
    times = {file: value for file, value in cast(dict[str, float], snapshot['times']).items() if file in tests}
    trimmed = dict(snapshot, times=times, plan=plan)
    if snapshot['timing_source'] == 'history' and not times:
        return {**snapshot, 'plan': full('升全套：挑到的考卷都沒有歷史秒數')}
    try:
        from_snapshot(files, registry, trimmed)
    except ToolBroken as exc:
        return {**snapshot, 'plan': full(f'升全套：窄檔位分不成片：{exc}'[:500])}
    return trimmed


def assignment_hash(assigned: Mapping[str, str]) -> str:
    """整份分配摘要只由排序後的檔案與片名決定。"""
    return hashlib.sha256(json.dumps(dict(assigned), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
