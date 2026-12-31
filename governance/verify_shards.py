"""分片工具與未來收尾裁判共用的不可變登記簿；不依賴 status 產證據層。"""
from __future__ import annotations

import hashlib
import math
import re
import tomllib
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from governance.exit_codes import ToolBroken


@dataclass(frozen=True)
class Evidence:
    """證據的相對目錄與檔名：expected 只由清點工作交，args 與 junit 只由分片交，manifest 兩種都交。"""
    dir: str
    expected: str
    args: str
    junit: str
    manifest: str


@dataclass(frozen=True)
class Group:
    """互斥的考卷檔群；why 保留人核過的共片理由。"""
    name: str
    shard: str
    why: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Spread:
    """優先分散到不同分片的考卷檔清單；why 保留人核過的分散理由。"""
    name: str
    why: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Tiers:
    """選填的 [tiers]：合併請求可以少跑考卷的白名單與門檻；樣式的 * 會跨資料夾。沒有這張表就一律全套。"""
    docs: tuple[str, ...]
    gui: tuple[str, ...]
    formats: tuple[str, ...]
    shared: tuple[str, ...]
    always: str
    shared_users: int


@dataclass(frozen=True)
class Registry:
    """schema 2；所有容器都是不可變的 tuple 或 frozen 資料物件。"""
    schema: int
    shards: tuple[str, ...]
    unregistered: str
    evidence: Evidence
    groups: tuple[Group, ...]
    # 分配時這幾片先帶著的秒數（跟歷史逐題秒數同一種單位）：那一片除了考卷還有別的步驟要跑，分配只看考卷會讓它最晚收尾。
    head_start: tuple[tuple[str, float], ...] = ()
    # 選填的 [[spread]]：同一清單內的單位在歷史耗時分配時優先分落不同分片，退回路徑雜湊時不看。
    spread: tuple[Spread, ...] = ()
    tiers: Tiers | None = None
    # 選填的 [cpu_speed]：機型 → 相對耗時係數（平均機器是 1.0，越大越慢）；讀歷史秒數時拿來除，沒登記的機型當 1.0。
    cpu_speed: tuple[tuple[str, float], ...] = ()
    # 獨立清點全套的工作（#2264）：不考卷，各自交一份逐題清單，收尾要它們完全相同。登記簿必填，至少兩個。
    collectors: tuple[str, ...] = ()


def _table(raw: object, field: str, keys: frozenset[str]) -> dict[str, object]:
    """表格的鍵必須恰好等於契約。"""
    if not isinstance(raw, dict) or raw.keys() != keys:
        actual = raw.keys() if isinstance(raw, dict) else set()
        raise ToolBroken(f"{field}: 預期鍵 {sorted(keys)!r}，實際 {raw!r}；"
                         f"缺 {sorted(keys - actual)!r}；多 {sorted(actual - keys, key=str)!r}")
    return cast(dict[str, object], raw)


def _string(raw: object, field: str) -> str:
    """非空字串；禁止換行（文字證據一格變兩行）與 NUL（拿去開檔會漏成未捕捉的 ValueError）。"""
    if not isinstance(raw, str) or not raw.strip() or any(char in raw for char in '\n\r\x00'):
        raise ToolBroken(f"{field}: 預期非空單行字串，實際 {raw!r}")
    return raw


def _strings(raw: object, field: str) -> tuple[str, ...]:
    """非空、不重複的字串清單。"""
    if not isinstance(raw, list) or not raw:
        raise ToolBroken(f"{field}: 預期非空字串清單，實際 {raw!r}")
    items = tuple(_string(value, field) for value in raw)
    if len(set(items)) != len(items):
        raise ToolBroken(f"{field}: 不准重複，實際 {raw!r}")
    return items


def _member(raw: object, field: str, shards: tuple[str, ...]) -> str:
    """分片 id 必須出自唯一的 shards 清單。"""
    value = _string(raw, field)
    if value not in shards:
        raise ToolBroken(f"{field}: 必須在 shards {shards!r}，實際 {raw!r}")
    return value


def _relative(raw: str, field: str) -> PurePosixPath:
    """只認 repo 內的標準 POSIX 相對路徑：不許父目錄、反斜線，也不許 `//`、`./`、結尾 `/` 這類會被正規化掉的拼法。"""
    path = PurePosixPath(raw)
    if (path.is_absolute() or '..' in path.parts or '\\' in raw or path == PurePosixPath('.')
            or str(path) != raw):
        raise ToolBroken(f"{field}: 預期 repo 內相對路徑，實際 {raw!r}")
    return path


def _evidence(raw: object) -> Evidence:
    """目錄可以分層，四個檔名不可以。"""
    table = _table(raw, 'evidence', frozenset({'dir', 'expected', 'args', 'junit', 'manifest'}))
    values = {key: _string(value, f'evidence.{key}') for key, value in table.items()}
    _relative(values['dir'], 'evidence.dir')
    for key in ('expected', 'args', 'junit', 'manifest'):
        value = values[key]
        if '/' in value or '\\' in value or value in {'.', '..'}:
            raise ToolBroken(f"evidence.{key}: 預期單一檔名，實際 {value!r}")
    return Evidence(**values)


def _files(raw: object, field: str) -> tuple[str, ...]:
    """每個檔必須在 tests/ 下，以 test_ 開頭且以 .py 結尾。"""
    files = _strings(raw, field)
    for file in files:
        path = _relative(file, field)
        if path.parts[0] != 'tests' or not path.name.startswith('test_') or path.suffix != '.py':
            raise ToolBroken(f"{field}: 預期 tests/ 底下的 test_*.py，實際 {file!r}")
    return files


def _groups(raw: object, shards: tuple[str, ...]) -> tuple[Group, ...]:
    """群名與檔案都互斥；空群清單可用路徑雜湊覆蓋全套。"""
    if not isinstance(raw, list):
        raise ToolBroken(f"group: 預期群清單，實際 {raw!r}")
    groups: list[Group] = []
    names: set[str] = set()
    registered: set[str] = set()
    for index, value in enumerate(raw):
        field = f'group[{index}]'
        table = _table(value, field, frozenset({'name', 'shard', 'why', 'files'}))
        name = _string(table['name'], f'{field}.name')
        shard = _member(table['shard'], f'{field}.shard', shards)
        why = _string(table['why'], f'{field}.why')
        files = _files(table['files'], f'{field}.files')
        if name in names:
            raise ToolBroken(f"{field}.name: 群名重複，實際 {name!r}")
        if registered.intersection(files):
            raise ToolBroken(f"{field}.files: 同一檔在兩群，實際 {sorted(registered.intersection(files))!r}")
        names.add(name)
        registered.update(files)
        groups.append(Group(name, shard, why, files))
    return tuple(groups)


def load_registry(path: Path) -> Registry:
    """讀不開、TOML 不合法、形狀錯誤都由 ToolBroken 報成 2。"""
    try:
        raw = tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:  # ValueError 含解碼錯、TOML 錯與路徑裡的 NUL
        raise ToolBroken(f"registry {path}: 讀不開，實際 {exc}") from exc
    head_start_raw = raw.pop('head_start', None) if isinstance(raw, dict) else None
    spread_raw = raw.pop('spread', None) if isinstance(raw, dict) else None
    tiers_raw = raw.pop('tiers', None) if isinstance(raw, dict) else None
    speed_raw = raw.pop('cpu_speed', None) if isinstance(raw, dict) else None
    table = _table(raw, 'registry', frozenset({'schema', 'shards', 'collectors', 'unregistered', 'evidence', 'group'}))
    schema = table['schema']
    if type(schema) is not int or schema != 2:
        raise ToolBroken(f"schema: 預期整數 2，實際 {schema!r}")
    shards = _strings(table['shards'], 'shards')
    collectors = _strings(table['collectors'], 'collectors')
    if len(collectors) < 2 or set(collectors) & set(shards):
        raise ToolBroken(f"collectors: 預期至少兩個、而且不跟 shards 重複的清點工作，實際 {collectors!r}")
    policy = _string(table['unregistered'], 'unregistered')
    if policy != 'path-hash':
        raise ToolBroken(f"unregistered: 只認 path-hash，實際 {policy!r}")
    return Registry(schema, shards, policy,
                    _evidence(table['evidence']), _groups(table['group'], shards),
                    () if head_start_raw is None else _head_start(head_start_raw, shards),
                    () if spread_raw is None else _spread(spread_raw),
                    None if tiers_raw is None else _tiers(tiers_raw),
                    () if speed_raw is None else _cpu_speed(speed_raw),
                    collectors)


def _tiers(raw: object) -> Tiers:
    """選填的 [tiers]：六格都要，樣式非空，門檻是正整數。"""
    table = _table(raw, 'tiers', frozenset({'docs', 'gui', 'formats', 'shared', 'always', 'shared_users'}))
    users = table['shared_users']
    if type(users) is not int or users < 1:
        raise ToolBroken(f"tiers.shared_users: 預期正整數，實際 {users!r}")
    always = _string(table['always'], 'tiers.always')
    _relative(always, 'tiers.always')
    return Tiers(_strings(table['docs'], 'tiers.docs'), _strings(table['gui'], 'tiers.gui'), _strings(table['formats'], 'tiers.formats'),
                 _strings(table['shared'], 'tiers.shared'), always, users)


def _spread(raw: object) -> tuple[Spread, ...]:
    """選填的 [[spread]]：寫了就必須是非空清單，每項含 name、why、至少 2 個不重複的 tests/test_*.py 路徑。"""
    if not isinstance(raw, list) or not raw:
        raise ToolBroken(f"spread: 預期非空的分散清單，實際 {raw!r}")
    spreads: list[Spread] = []
    names: set[str] = set()
    for index, value in enumerate(raw):
        field = f'spread[{index}]'
        table = _table(value, field, frozenset({'name', 'why', 'files'}))
        name = _string(table['name'], f'{field}.name')
        why = _string(table['why'], f'{field}.why')
        files = _files(table['files'], f'{field}.files')
        if len(files) < 2:
            raise ToolBroken(f"{field}.files: 預期至少 2 個不重複考卷檔，實際 {files!r}")
        if name in names:
            raise ToolBroken(f"{field}.name: 分散清單名重複，實際 {name!r}")
        names.add(name)
        spreads.append(Spread(name, why, files))
    return tuple(spreads)


def _head_start(raw: object, shards: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    """選填的 [head_start]：片名必須出自 shards，秒數是有限的正數；寫了就不准是空表。"""
    if not isinstance(raw, dict) or not raw:
        raise ToolBroken(f"head_start: 預期非空的「片名 = 秒數」表，實際 {raw!r}")
    return tuple((_member(name, 'head_start', shards), _positive(seconds, f'head_start.{name}'))
                 for name, seconds in sorted(raw.items()))


def _positive(raw: object, field: str) -> float:
    """有限的正數；超大整數在 TOML 合法，換浮點會溢位，照樣當壞登記，不讓它變成追蹤訊息。"""
    try:
        value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else math.nan
    except OverflowError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise ToolBroken(f"{field}: 預期有限的正數，實際 {raw!r}")
    return value


def _cpu_speed(raw: object) -> tuple[tuple[str, float], ...]:
    """選填的 [cpu_speed]：機型原文 → 係數；寫了就不准是空表，名字不准帶頭尾空白（收據那一行去過空白，帶了永遠比不中）。"""
    if not isinstance(raw, dict) or not raw:
        raise ToolBroken(f"cpu_speed: 預期非空的「機型 = 係數」表，實際 {raw!r}")
    for name in raw:
        if _string(name, 'cpu_speed') != name.strip():
            raise ToolBroken(f"cpu_speed: 機型名不准帶頭尾空白，實際 {name!r}")
    return tuple((name, _positive(factor, f'cpu_speed.{name}')) for name, factor in sorted(raw.items()))


ENV_KEYS = ('GITHUB_REPOSITORY', 'GITHUB_WORKFLOW_REF', 'GITHUB_EVENT_NAME', 'GITHUB_RUN_ID',
            'GITHUB_RUN_ATTEMPT', 'GITHUB_JOB', 'GITHUB_SHA')


def run_identity(env: Mapping[str, str], head: Callable[[], str]) -> dict[str, object]:
    """環境與 HEAD 均由呼叫端提供，考卷不碰真環境或真 git。"""
    for key in ENV_KEYS:
        if not env.get(key, '').strip():
            raise ToolBroken(f'{key}: 必填非空環境變數，實際 {env.get(key)!r}')
    for key in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT'):
        if re.fullmatch(r'[1-9][0-9]*', env[key]) is None:
            raise ToolBroken(f'{key}: 必須是正整數字串，實際 {env[key]!r}')
    tested_sha = head()
    for key, value in (('GITHUB_SHA', env['GITHUB_SHA']), ('tested_sha', tested_sha)):
        if re.fullmatch(r'[0-9a-f]{40}', value) is None:
            raise ToolBroken(f'{key}: 必須是 40 位小寫十六進位，實際 {value!r}')
    # 路徑到 .yml／.yaml 為止、不含 @；ref 一律 refs/ 開頭，裡面可以有合法的 @（例如分支 review@format）。
    workflow = re.fullmatch(r'([^@\n]+\.ya?ml)@(refs/[^\n]+)', env['GITHUB_WORKFLOW_REF'])
    if workflow is None:
        raise ToolBroken(f'GITHUB_WORKFLOW_REF: 必須是 <workflow 路徑>.yml@refs/…，實際 {env["GITHUB_WORKFLOW_REF"]!r}')
    return {'repository': env['GITHUB_REPOSITORY'], 'workflow_path': workflow[1], 'workflow_ref': workflow[2],
            'event': env['GITHUB_EVENT_NAME'], 'run_id': env['GITHUB_RUN_ID'],
            'run_attempt': env['GITHUB_RUN_ATTEMPT'], 'job': env['GITHUB_JOB'],
            'github_sha': env['GITHUB_SHA'], 'tested_sha': tested_sha}


def manifest_schema(*, timed: bool) -> int:
    """分片封存檔的版本：帶共用耗時快照是 5、沒帶是 4（2 與 3 是每片還附全套清點的舊形狀）；清點工作的封存檔自成一種。"""
    return 5 if timed else 4


def collector_manifest_schema() -> int:
    """清點工作封存檔的版本；封存時寫這一版，影子版讀上一跑時也只認這一版。"""
    return 1


def _test_file(file: str) -> bool:
    """標準拼法的 tests/ 底下 test_*.py。"""
    path = PurePosixPath(file)
    return (not path.is_absolute() and '..' not in path.parts and '\\' not in file and bool(path.parts)
            and path.parts[0] == 'tests' and path.name.startswith('test_') and path.suffix == '.py' and str(path) == file)


def collected_file(nodeid: str) -> str:
    """題目所屬的考卷檔；只接 pytest 的 tests/test_*.py::題目地址，不准含換行。"""
    if '\n' in nodeid or '\r' in nodeid:
        raise ToolBroken(f'nodeid 不准含換行: {nodeid!r}')
    file, separator, item = nodeid.partition('::')
    if not separator or not item or not _test_file(file):
        raise ToolBroken(f'nodeid 必須來自 tests/test_*.py 的題目: {nodeid!r}')
    return file


def junit_address(nodeid: str) -> tuple[str, str]:
    """題目在 junit 裡的 (classname, name)：classname 直接組合、只有 name 做 bin_xml_escape；對照 record_testreport。"""
    from _pytest.junitxml import bin_xml_escape, mangle_test_address
    names = mangle_test_address(nodeid)
    return '.'.join(names[:-1]), str(bin_xml_escape(names[-1]))


def exam_files(root: Path) -> tuple[str, ...]:
    """倉庫裡的全部考卷檔，照路徑排序；分片照這份檔名分配，收尾拿清點到的檔名核對，兩邊差一支就紅。"""
    return tuple(sorted(path.relative_to(root).as_posix() for path in (root / 'tests').rglob('test_*.py')))


def shard_args(files: Iterable[str], registry: Registry, shard: str, *, assignments: Mapping[str, str] | None = None,
               selected: Collection[str] | None = None) -> str:
    """本片的 pytest 參數檔全文：群檔加未登記檔的路徑雜湊，或照給定的分配；只看檔名、不清點。

    selected 是窄檔位要考的檔，只縮參數檔。文字是一行一檔、排序、以單一換行結尾。
    """
    if shard not in registry.shards:
        raise ToolBroken(f'shard: 未登記 {shard!r}，實際 shards={registry.shards!r}')
    listed = tuple(files)
    if not listed:
        raise ToolBroken('考卷檔: 一支都沒有')
    if len(set(listed)) != len(listed):
        raise ToolBroken('考卷檔: 名單出現重複')
    for file in listed:
        if not _test_file(file):
            raise ToolBroken(f'考卷檔: 預期 tests/ 底下的 test_*.py，實際 {file!r}')
    wanted = set(listed)
    if selected is not None:
        if not selected or set(selected) - wanted:
            raise ToolBroken(f'窄檔位的考卷必須非空而且在考卷檔名單裡，實際多出 {sorted(set(selected) - wanted)[:5]!r}')
        wanted = set(selected)
    registered = {file for group in registry.groups for file in group.files}
    missing = registered - wanted
    if missing:
        raise ToolBroken(f'group.files: 登記了收集不到的考卷 {sorted(missing)!r}')
    mine = {file for group in registry.groups if group.shard == shard for file in group.files}
    mine.update(file for file in wanted - registered if unregistered_shard(file, registry.shards) == shard)
    if assignments is not None:
        if set(assignments) != wanted or set(assignments.values()) - set(registry.shards):
            raise ToolBroken('耗時分配必須恰好覆蓋要考的考卷且只用登記片名')
        mine = {file for file in wanted if assignments[file] == shard}
    if not mine:
        raise ToolBroken(f'shard {shard!r}: 本片考卷集合是空的，空參數檔會跑全套')
    return '\n'.join(sorted(mine)) + '\n'


def unregistered_shard(file: str, shards: tuple[str, ...]) -> str:
    """POSIX 路徑 UTF-8 摘要的前八位元組，按登記順序分片。"""
    return shards[int.from_bytes(hashlib.sha256(file.encode("utf-8")).digest()[:8], "big") % len(shards)]
