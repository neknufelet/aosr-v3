"""分片收尾的純裁判：違規回問題清單，讀不開或形狀不明拋 ToolBroken。

不讀真環境、不跑 git、不寫收據。呼叫端提供設定、收尾身分、登記簿、下載樹與已剖開的 workflow。
manifest 依封存契約，片段依下一版抄寫員契約；所有版本均由設定指定。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shlex
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import cast

from governance.checks.ci_command_segments import (
    SEGMENT_SEP_RE, _command_lines, _command_text, _is_wrapped, _split_outside_quotes, is_pytest_argv,
)
from governance.exit_codes import ToolBroken, note
from governance.verify_shards import (
    Registry, _relative, _string, _table, collected_file, collector_manifest_schema, junit_address, manifest_schema, run_identity,
    shard_args,
)
from governance.shard_timing import assignment_hash, from_snapshot, validate_snapshot

TestKey = tuple[str, str]
IDENTITY_KEYS = frozenset({'repository', 'workflow_path', 'workflow_ref', 'event', 'run_id', 'run_attempt',
                           'job', 'github_sha', 'tested_sha'})
TIMING_KEYS = frozenset({'timing_source', 'timing', 'assignment_sha256'})
LISTING_KEYS = frozenset({'nodeid', 'file', 'classname', 'name'})
FRAGMENT_KEYS = frozenset({'schema', 'name', 'argv', 'started', 'seconds', 'exit_code', 'signal', 'report',
                           'stdout_tail', 'stderr_tail', 'run_id', 'run_attempt', 'job', 'output'})
# 清點工作與分片都有的兩步：先備料（清點或寫參數檔）、最後封存。哪一步跑哪個程式固定寫在這裡，不從受驗的流程檔反推；
# 整條命令是「開頭、程式、角色旗標、自己的工作名」。
ROLE_PREFIX = ('uv', 'run', 'python', '-m')
COLLECTOR_STEPS = {'prepare': 'governance.status.shard_collect', 'seal': 'governance.status.shard_seal'}
SHARD_STEPS = {'prepare': 'governance.status.shard_prepare', 'seal': 'governance.status.shard_seal'}
# 這三個程式只准出現在自己那一步；模組寫法、檔案路徑、換資料夾跑都算，test_shard_seal 這種考卷檔名不算。
ROLE_PROGRAM_RE = re.compile(r'(?<![A-Za-z0-9_])shard_(?:collect|prepare|seal)(?![A-Za-z0-9_])')
# 抄寫員記的是 shell 展開之後的參數；子命令裡有這些字元就對不回流程檔寫的字。
SHELL_EXPANSION = frozenset('$`*?[~<>')


@dataclass(frozen=True)
class FinalizerSettings:
    """由卡設定注入；本庫沒有路徑、包名前綴或版本預設值。"""
    artifact_root: str
    artifact_prefix: str
    steps_subdir: str
    manifest_schema: int
    fragment_schema: int
    pytest_version: str
    wrapper_command: str
    pytest_command: str
    junit_binding_message: str
    collector_manifest_schema: int
    collect_command: str

    def __post_init__(self) -> None:
        """錯設定不能變成空掃描面或逃出包根。"""
        for key in ('artifact_root', 'steps_subdir'):
            _relative(_string(getattr(self, key), f'settings.{key}'), f'settings.{key}')
        for key in ('artifact_prefix', 'pytest_version', 'wrapper_command', 'pytest_command', 'junit_binding_message',
                    'collect_command'):
            _string(getattr(self, key), f'settings.{key}')
        for key in ('wrapper_command', 'pytest_command', 'collect_command'):
            try:
                tokens = shlex.split(getattr(self, key))
            except ValueError as exc:
                raise ToolBroken(f'settings.{key}: 命令解不開，實際 {getattr(self, key)!r}') from exc
            if not tokens or (key == 'pytest_command' and not is_pytest_argv(tokens, self.wrapper_command)) or (
                    key == 'collect_command' and (len(tokens) < 2 or not tokens[-1].startswith('--'))):
                raise ToolBroken(f'settings.{key}: 預期可辨識的命令前綴，實際 {getattr(self, key)!r}')
        if '/' in self.artifact_prefix or '\\' in self.artifact_prefix:
            raise ToolBroken(f'settings.artifact_prefix: 預期檔名前綴，實際 {self.artifact_prefix!r}')
        for key in ('manifest_schema', 'fragment_schema', 'collector_manifest_schema'):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ToolBroken(f'settings.{key}: 預期正整數，實際 {value!r}')


@dataclass(frozen=True)
class Expected:
    """完整 nodeid 與不撞名的 junit 地址到原考卷檔對照。"""
    nodeids: tuple[str, ...]
    files: tuple[tuple[TestKey, str], ...]


def _problem(where: str, field: str, actual: object, wanted: object) -> str:
    """每條違規帶片、檔、格、實際值與預期值。"""
    return f'{where}.{field}={actual!r}，預期 {wanted!r}'


def _who(job: str, registry: Registry) -> str:
    """訊息的主詞：清點工作與分片各有各的證據，紅的時候要一眼看出是哪一種。"""
    return f'清點 {job}' if job in registry.collectors else f'片 {job}'


def _json(raw: bytes | str, where: str) -> object:
    """JSON 與 UTF-8 讀不懂就是工具自壞；重複鍵也不能被最後一格悄悄蓋掉。"""
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ToolBroken(f'{where}: JSON 鍵 {key!r} 重複，實際 {pairs!r}')
            result[key] = value
        return result
    try:
        return cast(object, json.loads(raw, object_pairs_hook=unique))
    except (ValueError, TypeError) as exc:
        raise ToolBroken(f'{where}: JSON 解不開，實際 {exc}') from exc


def needs_problems(raw: str, registry: Registry) -> list[str]:
    """上游每個清點工作與每片都必須 success；缺／多一個是違規，result 無法判讀是工具自壞。"""
    value = _json(raw, 'needs')
    if not isinstance(value, dict):
        raise ToolBroken(f'needs: 頂層須物件，實際 {value!r}')
    bad: list[str] = []
    for job, row in value.items():
        if not isinstance(row, dict) or not isinstance(row.get('result'), str):
            raise ToolBroken(f'needs[{job!r}].result: 須字串，實際 {row!r}')
        if row['result'] != 'success':
            bad.append(_problem(f'{_who(job, registry)} needs', 'result', row['result'], 'success'))
    wanted = {*registry.collectors, *registry.shards}
    if set(value) != wanted:
        bad.append(_problem('needs', '鍵集合', sorted(value), sorted(wanted)))
    return bad


def _no_symlink(path: Path, root: Path) -> None:
    """從 path 往上到 root（含）每一層的符號連結都拒收；root 以上是跑者的路徑，不歸證據管。"""
    try:
        for candidate in (path, *path.parents):
            if candidate.is_symlink():
                raise ToolBroken(f'{path}: 符號連結不准跟隨，實際 {candidate}')
            if candidate == root:
                break
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'{path}: 檔案種類讀不開，實際 {exc}') from exc


def _kind(path: Path, query: Callable[[Path], bool]) -> bool:
    """查檔案種類讀不開（例如權限）不改成「不存在」或「不是目錄」。"""
    try:
        return query(path)
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'{path}: 檔案種類讀不開，實際 {exc}') from exc


def _children(path: Path, root: Path) -> list[Path]:
    """缺目錄與不可讀目錄不改成空集合。"""
    _no_symlink(path, root)
    try:
        return sorted(path.iterdir())
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'{path}: 目錄讀不開，實際 {exc}') from exc


def _read_bytes(path: Path, root: Path) -> bytes:
    """不可讀或連結的證據絕不替成空位元組。"""
    _no_symlink(path, root)
    try:
        return path.read_bytes()
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'{path}: 檔案讀不開，實際 {exc}') from exc


def _walk(path: Path, root: Path) -> list[Path]:
    """只列舉，不跟連結；其他子樹仍要檢查連結與額外 XML。"""
    result: list[Path] = []
    for child in _children(path, root):
        _no_symlink(child, root)
        result.append(child)
        if _kind(child, Path.is_dir):
            result.extend(_walk(child, root))
    return result


def _evidence_relative(registry: Registry, settings: FinalizerSettings) -> PurePosixPath:
    """artifact 根上傳的是內容，所以去掉根前綴才能找分片證據。"""
    path = _relative(registry.evidence.dir, 'evidence.dir')
    try:
        return path.relative_to(PurePosixPath(settings.artifact_root))
    except ValueError as exc:
        raise ToolBroken(f'evidence.dir={registry.evidence.dir!r} 不在 artifact_root={settings.artifact_root!r} 底下') from exc


def _evidence_names(job: str, registry: Registry) -> set[str]:
    """清點工作交清單與封存檔；分片交參數檔、junit 與封存檔。"""
    keys = ('expected', 'manifest') if job in registry.collectors else ('args', 'junit', 'manifest')
    return {getattr(registry.evidence, key) for key in keys}


def _inventory(part: Path, relative: PurePosixPath, registry: Registry, job: str) -> list[str]:
    """每包恰好自己那一種的證據檔；包內其他 XML 一律紅（清點工作不考卷，一份都不准有），非 XML 的其他子樹不判。"""
    entries = _walk(part, part)
    evidence = part / relative
    wanted = _evidence_names(job, registry)
    actual = {p.name for p in _children(evidence, part)} if _kind(evidence, Path.exists) else set()
    who = _who(job, registry)
    where = f'{who} {evidence}'
    bad = [_problem(where, '缺證據', sorted(wanted - actual), sorted(wanted))] if wanted - actual else []
    if actual - wanted:
        bad.append(_problem(where, '多證據', sorted(actual - wanted), sorted(wanted)))
    junit = registry.evidence.junit if registry.evidence.junit in wanted else None
    for path in entries:
        if path.parent == evidence and path.name in wanted and not _kind(path, Path.is_file):
            raise ToolBroken(f'{who} {path}: 證據須一般檔案，實際非檔案')
        if path.suffix == '.xml' and (junit is None or path != evidence / junit):
            bad.append(_problem(f'{who} {part}', '額外 XML', str(path.relative_to(part)), junit))
    return bad


def part_dirs(download: Path, registry: Registry, run_id: str, run_attempt: str,
              settings: FinalizerSettings) -> tuple[dict[str, Path], list[str]]:
    """回傳本次各包根與違規；缺包不造假目錄，下載樹不可讀則拋 ToolBroken。"""
    relative = _evidence_relative(registry, settings)
    wanted = {f'{settings.artifact_prefix}{run_id}-{run_attempt}-{job}': job for job in (*registry.collectors, *registry.shards)}
    parts: dict[str, Path] = {}
    bad: list[str] = []
    for path in _children(download, download):
        _no_symlink(path, download)
        job = wanted.get(path.name)
        if job is None or not _kind(path, Path.is_dir):
            bad.append(_problem(str(download), '未登記的包', path.name, sorted(wanted)))
            if _kind(path, Path.is_dir):
                _walk(path, path)
            continue
        parts[job] = path
        bad.extend(_inventory(path, relative, registry, job))
    for name, job in wanted.items():
        if job not in parts:
            bad.append(_problem(f'{_who(job, registry)} {download}', '缺包', None, name) + '；請整個 workflow 重跑')
    return parts, bad


def finalizer_identity(env: Mapping[str, str], head: Callable[[], str]) -> dict[str, object]:
    """與封存共用唯一身分驗法；HEAD／GITHUB_SHA 不一致由出處裁判報違規。"""
    return run_identity(env, head)


def _schema(row: Mapping[str, object], field: str, wanted: int) -> None:
    """只認設定指定的一版；舊／新版本與 bool 均不可判。"""
    value = row['schema']
    if type(value) is not int or value != wanted:
        raise ToolBroken(f'{field}.schema: 預期整數 {wanted!r}，實際 {value!r}')


def _manifest(raw: bytes, where: str, settings: FinalizerSettings, *, collector: bool = False) -> dict[str, object]:
    """manifest 頂層與封存檔那一格的鍵、型別全部嚴格核對；清點工作與分片各有各的形狀。"""
    role, sealed = ('collector', 'expected') if collector else ('shard', 'args')
    schema = settings.collector_manifest_schema if collector else settings.manifest_schema
    timed = not collector and settings.manifest_schema == manifest_schema(timed=True)
    return _sealed_manifest(raw, where, schema, role, sealed, TIMING_KEYS if timed else frozenset())


def collector_manifest(raw: bytes, where: str) -> dict[str, object]:
    """清點工作的封存檔，跟收尾同一支嚴格解析：重複鍵、未知版本、缺格、多格、型別錯都拒收；給沒有卡設定的影子版用。"""
    return _sealed_manifest(raw, where, collector_manifest_schema(), 'collector', 'expected', frozenset())


def _sealed_manifest(raw: bytes, where: str, schema: int, role: str, sealed: str, extra: frozenset[str]) -> dict[str, object]:
    """身分、版本、角色與封存檔那一格；鍵要恰好相同。"""
    row = _table(_json(raw, where), where, IDENTITY_KEYS | {'schema', role, sealed} | extra)
    _schema(row, where, schema)
    for key in IDENTITY_KEYS | {role}:
        _string(row[key], f'{where}.{key}')
    file = _table(row[sealed], f'{where}.{sealed}', frozenset({'path', 'sha256', 'bytes'}))
    for label in ('path', 'sha256'):
        _string(file[label], f'{where}.{sealed}.{label}')
    if type(file['bytes']) is not int or file['bytes'] < 0:
        raise ToolBroken(f'{where}.{sealed}.bytes: 預期非負整數，實際 {file["bytes"]!r}')
    return row


def _own_identity(own: Mapping[str, object]) -> dict[str, object]:
    """記憶體的收尾身分也要完整；原始環境的驗法仍只有 run_identity。"""
    identity = _table(dict(own), '收尾身分', IDENTITY_KEYS)
    for key in IDENTITY_KEYS:
        _string(identity[key], f'收尾身分.{key}')
    return identity


def provenance_problems(own: Mapping[str, object], job: str, evidence: Path, registry: Registry,
                        settings: FinalizerSettings) -> list[str]:
    """每包身分必須等於收尾，job 與 shard／collector 指向包名；封存的那一份證據重新算位元組。"""
    own = _own_identity(own)
    collector = job in registry.collectors
    role, sealed = ('collector', 'expected') if collector else ('shard', 'args')
    path = evidence / registry.evidence.manifest
    who = _who(job, registry)
    where = f'{who} {path}'
    row = _manifest(_read_bytes(path, evidence), where, settings, collector=collector)
    bad: list[str] = []
    if own['tested_sha'] != own['github_sha']:
        bad.append(_problem(f'{who} 收尾 HEAD', 'tested_sha', own['tested_sha'], own['github_sha']))
    for key in (*sorted(IDENTITY_KEYS), role):
        wanted = job if key in {'job', role} else own[key]
        if row[key] != wanted:
            bad.append(_problem(where, key, row[key], wanted))
    filename = getattr(registry.evidence, sealed)
    content = _read_bytes(evidence / filename, evidence)
    actual = cast(dict[str, object], row[sealed])
    wanted_file = {'path': filename, 'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    for field, wanted in wanted_file.items():
        if actual[field] != wanted:
            bad.append(_problem(where, f'{sealed}.{field}', actual[field], wanted))
    return bad


def _fragment(raw: bytes, where: str, settings: FinalizerSettings) -> dict[str, object]:
    """下一版片段完整形狀；離開碼不是整數不能誤讀為零。"""
    row = _table(_json(raw, where), where, FRAGMENT_KEYS)
    _schema(row, where, settings.fragment_schema)
    for key in ('name', 'started', 'run_id', 'run_attempt', 'job'):
        _string(row[key], f'{where}.{key}')
    for key in ('argv', 'stdout_tail', 'stderr_tail'):
        value = row[key]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ToolBroken(f'{where}.{key}: 預期字串清單，實際 {value!r}')
    if type(row['exit_code']) is not int:
        raise ToolBroken(f'{where}.exit_code: 預期整數，實際 {row["exit_code"]!r}')
    signal = row['signal']
    if signal is not None and (type(signal) is not int or signal < 1):
        raise ToolBroken(f'{where}.signal: 預期正整數或 null，實際 {signal!r}')
    seconds = row['seconds']
    # 整數不轉浮點（10**400 轉不過去會漏成 OverflowError）；浮點才核有限。
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0 or (
            isinstance(seconds, float) and not math.isfinite(seconds)):
        raise ToolBroken(f'{where}.seconds: 預期非負有限數，實際 {seconds!r}')
    if row['report'] is not None and not isinstance(row['report'], str):
        raise ToolBroken(f'{where}.report: 預期字串或 null，實際 {row["report"]!r}')
    return row


def _recorder_commands(steps: object, who: str, settings: FinalizerSettings) -> dict[str, list[str]]:
    """每個抄寫步驟的名字與它包的子命令；共用 ci 第⑤條的斷行、切段與開頭判讀，--name 只從抄寫員自己的參數取。"""
    if not isinstance(steps, list):
        raise ToolBroken(f'{who} workflow.steps: 預期清單，實際 {steps!r}')
    commands: dict[str, list[str]] = {}
    for index, step in enumerate(steps):
        where = f'{who} workflow.steps[{index}]'
        if not isinstance(step, dict) or ('run' not in step and 'uses' not in step):
            raise ToolBroken(f'{where}: 預期 run／uses 物件，實際 {step!r}')
        if 'run' not in step:
            continue
        if not isinstance(step['run'], str):
            raise ToolBroken(f'{where}.run: 預期字串，實際 {step["run"]!r}')
        for line in _command_lines(step['run']):
            for command in _split_outside_quotes(_command_text(line), SEGMENT_SEP_RE):
                if not _is_wrapped(command, settings.wrapper_command):
                    continue
                name, child = _recorder_command(command, settings.wrapper_command, where)
                if name in commands:
                    raise ToolBroken(f'{where}.name: 同名抄寫步驟無法區分，實際 {name!r}')
                commands[name] = child
    return commands


def _recorder_command(command: str, wrapper: str, where: str) -> tuple[str, list[str]]:
    """名字只剖 wrapper 之後、-- 之前，不把子程序裡的字樣當抄寫員；-- 之後逐段就是片段該記的命令。"""
    try:
        tokens = shlex.split(command[len(wrapper):])
    except ValueError as exc:
        raise ToolBroken(f'{where}: 抄寫員參數解不開，實際 {command!r}') from exc
    parent = tokens[:tokens.index('--')] if '--' in tokens else tokens
    names: list[str] = []
    for index, token in enumerate(parent):
        if token == '--name' and index + 1 < len(parent):
            names.append(parent[index + 1])
        elif token.startswith('--name='):
            names.append(token.partition('=')[2])
    if len(names) != 1 or re.fullmatch(r'[A-Za-z0-9_.-]+', names[0]) is None:
        raise ToolBroken(f'{where}.name: 預期一個合法 --name，實際 {names!r}，命令 {command!r}')
    child = tokens[len(parent) + 1:]
    if not child or any(SHELL_EXPANSION & set(token) for token in child):
        raise ToolBroken(f'{where}.{names[0]}: 子命令是空的或帶 shell 展開字元，跟片段逐字核不了，實際 {command!r}')
    return names[0], child


def step_fragment_problems(steps: object, part: Path, shard: str, own: Mapping[str, object],
                           settings: FinalizerSettings, registry: Registry) -> list[str]:
    """yaml 每個抄寫步驟都有恰好一片、命令逐字相同、身分正確、離開碼零的證據；清點工作另核清單由登記的命令當場產生。"""
    own = _own_identity(own)
    who = _who(shard, registry)
    wanted = _recorder_commands(steps, who, settings)
    directory = part / settings.steps_subdir
    _no_symlink(directory, part)
    paths = _children(directory, part) if _kind(directory, Path.exists) else []
    bad = role_step_problems(wanted, shard, f'{who} workflow', settings, registry)
    found: dict[str, tuple[str, list[str]]] = {}
    outputs: dict[str, object] = {}
    for path in paths:
        where = f'{who} {path}'
        _no_symlink(path, part)
        if path.suffix != '.json' or not _kind(path, Path.is_file):
            raise ToolBroken(f'{where}: 片段須 JSON 一般檔案，實際 {path.name!r}')
        name = path.stem
        row = _fragment(_read_bytes(path, part), where, settings)
        found[name] = (where, cast(list[str], row['argv']))
        outputs[name] = row['output']
        for key, expected in (('name', name), ('exit_code', 0), ('run_id', own['run_id']),
                              ('run_attempt', own['run_attempt']), ('job', shard)):
            if row[key] != expected:
                bad.append(_problem(where, key, row[key], expected))
        if row['signal'] is not None:
            bad.append(_problem(where, 'signal', row['signal'], None) + f'；離開碼記 {row["exit_code"]!r}，被訊號殺掉不是跑完')
    if wanted.keys() - found.keys():
        bad.append(_problem(f'{who} {directory}', '缺片段', sorted(wanted.keys() - found.keys()), sorted(wanted)))
    if found.keys() - wanted.keys():
        bad.append(_problem(f'{who} {directory}', '多片段', sorted(found.keys() - wanted.keys()), sorted(wanted)))
    bad.extend(command_problems(found, wanted))
    pytest_rows = {name: row for name, row in found.items() if is_pytest_argv(row[1], settings.wrapper_command)}
    if shard in registry.collectors:
        collect_argv = [*shlex.split(settings.collect_command), shard]
        collected = [(where, outputs[name]) for name, (where, argv) in found.items() if argv == collect_argv]
        return bad + collect_fragment_problems(collected, list(pytest_rows.values()), f'{who} {directory}', collect_argv,
                                               part, settings, registry)
    bad.extend(pytest_fragment_problems(list(pytest_rows.values()), shard, directory, settings, registry))
    if len(pytest_rows) == 1:
        name, (where, _) = next(iter(pytest_rows.items()))
        bad.extend(pytest_output_problems(outputs[name], where, part, settings, registry))
    return bad


def role_step_problems(commands: Mapping[str, list[str]], job: str, where: str, settings: FinalizerSettings,
                       registry: Registry) -> list[str]:
    """流程檔這個工作的備料與封存兩步都在，整條命令恰好是固定角色表寫的那一條；清點的備料另要等於卡上登記的清點命令。"""
    collector = job in registry.collectors
    modules, flag = (COLLECTOR_STEPS, '--collector') if collector else (SHARD_STEPS, '--shard')
    wanted = {name: [*ROLE_PREFIX, module, flag, job] for name, module in modules.items()}
    bad = [_problem(where, f'{name}.命令', commands.get(name), argv) for name, argv in wanted.items() if commands.get(name) != argv]
    registered = [*shlex.split(settings.collect_command), job]
    if collector and registered != wanted['prepare']:
        bad.append(_problem(where, 'settings.collect_command', registered, wanted['prepare']))
    return bad


def command_problems(found: Mapping[str, tuple[str, list[str]]], wanted: Mapping[str, list[str]]) -> list[str]:
    """片段記的命令逐字等於流程檔同名那一步寫的；清點、備料與封存的程式不准出現在別的步驟。

    只核「命令有沒有出現過」不夠：第二份清點的封存步驟可以換成第一份的命令，兩份獨立清點就只剩一份。
    """
    bad = [_problem(where, 'argv', argv, wanted[name]) + '；片段的命令要跟流程檔同名那一步一字不差'
           for name, (where, argv) in found.items() if name in wanted and argv != wanted[name]]
    for name, (where, argv) in found.items():
        programs = sorted({match for token in argv for match in ROLE_PROGRAM_RE.findall(token)})
        if name not in SHARD_STEPS and programs:
            bad.append(_problem(where, 'argv', argv, f'{programs!r} 只准在 {sorted(SHARD_STEPS)!r} 這兩步'))
    return bad


def collect_fragment_problems(rows: list[tuple[str, object]], pytest_rows: list[tuple[str, list[str]]], where: str,
                              argv: list[str], part: Path, settings: FinalizerSettings, registry: Registry) -> list[str]:
    """清點工作不考卷，恰好一筆登記的清點命令，而且那一步結束當下的清單就是包裡那一份，不讓後面的步驟改寫。"""
    bad = [f'{where}.pytest 片段={[Path(row).name for row, _ in pytest_rows]!r}，清點工作不准跑考卷'] if pytest_rows else []
    if len(rows) != 1:
        return [*bad, f'{where}.清點片段={[Path(row).name for row, _ in rows]!r}，預期恰好一筆 {argv!r}']
    source, output = rows[0]
    wanted = _sealed_output(registry.evidence.expected, part, settings, registry)
    if not _same_output(output, wanted):
        bad.append(_problem(source, '清點.output', output, wanted) + '；清點那一步結束時的清單跟包裡的不是同一份')
    return bad


def _sealed_output(filename: str, part: Path, settings: FinalizerSettings, registry: Registry) -> dict[str, object]:
    """包裡那一份證據該有的抄寫員輸出欄：登記的路徑、實際雜湊與大小。"""
    raw = _read_bytes(part / _evidence_relative(registry, settings) / filename, part)
    return {'path': f'{registry.evidence.dir}/{filename}', 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


def _same_output(output: object, wanted: Mapping[str, object]) -> bool:
    """逐格相等；bytes 要真的是整數，布林不冒充。"""
    return isinstance(output, dict) and output == wanted and type(output.get('bytes')) is int


def pytest_fragment_problems(rows: list[tuple[str, list[str]]], shard: str, directory: Path,
                             settings: FinalizerSettings, registry: Registry) -> list[str]:
    """每片恰好一筆 pytest argv，並與卡前綴和登記簿路徑組成的完整清單相等。"""
    if len(rows) != 1:
        return [f'片 {shard} {directory}.pytest 片段={[Path(where).name for where, _ in rows]!r}，預期恰好一筆']
    wanted = [*shlex.split(settings.pytest_command), f'@{registry.evidence.dir}/{registry.evidence.args}',
              f'--junitxml={registry.evidence.dir}/{registry.evidence.junit}']
    where, argv = rows[0]
    return [_problem(where, 'argv', argv, wanted)] if argv != wanted else []


def pytest_output_problems(output: object, where: str, part: Path,
                           settings: FinalizerSettings, registry: Registry) -> list[str]:
    """正式考卷結束當下的輸出必須逐格等於包裡 junit，不讓重封替換結果。"""
    wanted = _sealed_output(registry.evidence.junit, part, settings, registry)
    if _same_output(output, wanted):
        return []
    return [_problem(where, 'pytest.output', output, wanted) + '；' + settings.junit_binding_message]


def listed_nodes(raw: bytes, where: str) -> tuple[str, ...]:
    """逐題清單：UTF-8、最後有 LF、非空、一行一題的 JSON，四格都是非空字串，照收集順序；檔名與 junit 地址由題號重算，對不上不判。"""
    try:
        text = raw.decode('utf-8')
    except UnicodeError as exc:
        raise ToolBroken(f'{where}: 預期 UTF-8 位元組，實際 {exc}') from exc
    if not text:
        raise ToolBroken(f'{where}: 清單是空的，實際 {raw!r}')
    if '\r' in text:
        raise ToolBroken(f'{where}: 不准 CR')
    if not text.endswith('\n'):
        raise ToolBroken(f'{where}: 結尾缺換行')
    nodes: list[str] = []
    for number, line in enumerate(text[:-1].split('\n'), start=1):
        at = f'{where} 第 {number} 行'
        if not line:
            raise ToolBroken(f'{at}: 不准空行')
        row = _table(_json(line, at), at, LISTING_KEYS)
        for key in sorted(LISTING_KEYS):
            _string(row[key], f'{at}.{key}')
        node = cast(str, row['nodeid'])
        # 參數從第一個 [ 起算；前面的檔名、類別與題名少一段，換算出來的地址會跟著空，兩邊都空也算相等。
        if any(not part.strip() for part in node.partition('[')[0].split('::')):
            raise ToolBroken(f'{at}.nodeid: 檔名、類別或題名有空的一段，實際 {node!r}')
        classname, name = junit_address(node)
        wanted = {'nodeid': node, 'file': collected_file(node), 'classname': classname, 'name': name}
        if row != wanted:
            raise ToolBroken(f'{at}: 檔名或 junit 地址跟題號對不上，實際 {row!r}，預期 {wanted!r}')
        nodes.append(node)
    return tuple(nodes)


def listing_problems(lists: Mapping[str, bytes], registry: Registry) -> list[str]:
    """各份獨立清點必須逐位元組相同；不同就報少哪幾題、多哪幾題、出現次數或順序不同，各列前五題；兩份全文都在各自的證據包裡。"""
    if set(lists) != set(registry.collectors):
        raise ToolBroken(f'expected: 鍵集合須全部登記的清點工作 {sorted(registry.collectors)!r}，實際 {sorted(lists)!r}')
    base, *others = registry.collectors
    bad: list[str] = []
    for other in others:
        if lists[other] == lists[base]:
            continue
        ours, theirs = (listed_nodes(lists[name], f'清點 {name} expected') for name in (base, other))
        lost, extra = Counter(ours) - Counter(theirs), Counter(theirs) - Counter(ours)
        facts = [f'{other} 少 {sum(lost.values())} 題 {sorted(lost)[:5]!r}'] if lost else []
        facts += [f'{other} 多 {sum(extra.values())} 題 {sorted(extra)[:5]!r}'] if extra else []
        if not facts:
            index = next((index for index, pair in enumerate(zip(ours, theirs, strict=True)) if pair[0] != pair[1]), None)
            facts = ['題目相同但位元組不同' if index is None
                     else f'題目相同但順序不同，第 {index + 1} 題 {ours[index]!r} 對 {theirs[index]!r}']
        bad.append(f'清點 {base} 與 {other} 的逐題清單不同（{len(ours)} 題對 {len(theirs)} 題）：{"；".join(facts)}')
    return bad


def _pytest_version(settings: FinalizerSettings) -> None:
    """私有換算函式只對人重核過的 pytest 版本算數。"""
    try:
        actual = metadata.version('pytest')
    except metadata.PackageNotFoundError as exc:
        raise ToolBroken('pytest: 版本讀不到，實際套件不存在') from exc
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'pytest: 版本讀不到，實際 {exc}') from exc
    if actual != settings.pytest_version:
        raise ToolBroken(f'pytest.version: 預期 {settings.pytest_version!r}，實際 {actual!r}；升版須重核 nodeid 換算')


def expected_set(lists: Mapping[str, bytes], settings: FinalizerSettings, registry: Registry) -> Expected:
    """各份清點已核過相同，取其一；重複題與換算撞名一律拒收。"""
    _pytest_version(settings)
    if listing_problems(lists, registry):
        raise ToolBroken('expected: 清點不一致，沒有可信的預期清單')
    where = f'清點 {registry.collectors[0]} expected'
    nodes = listed_nodes(lists[registry.collectors[0]], where)
    repeated = sorted(node for node, count in Counter(nodes).items() if count > 1)
    if repeated:
        raise ToolBroken(f'{where}: 不准重複，實際 {repeated[:5]!r}')
    return Expected(nodes, _mapped_files(nodes))


def _mapped_files(nodes: tuple[str, ...]) -> tuple[tuple[TestKey, str], ...]:
    """每題的 junit 地址對回考卷檔；兩題換成同一個地址就分不出誰沒跑，拒收。"""
    mapped: dict[TestKey, str] = {}
    for node in nodes:
        file = collected_file(node)
        key = junit_address(node)
        if key in mapped:
            raise ToolBroken(f'expected.nodeid: 換算撞名 {key!r}，實際 {node!r} 與檔 {mapped[key]!r}')
        mapped[key] = file
    return tuple(mapped.items())


def only(expected: Expected, files: Collection[str]) -> Expected:
    """窄檔位：全套清點裡只留計畫要考的檔，後面逐題恰好一次照這一份判。"""
    keep = set(files)
    return Expected(tuple(node for node in expected.nodeids if node.partition('::')[0] in keep),
                    tuple((key, file) for key, file in expected.files if file in keep))


def collected_tree(expected: Expected) -> ET.Element:
    """把全套清點寫成收據樹：每個檔位都用它核兩籃地板與整支檔沒題，考卷不見在合併前就紅。"""
    root = ET.Element('testsuites')
    suite = ET.SubElement(root, 'testsuite', tests=str(len(expected.files)))
    for (classname, name), _file in expected.files:
        ET.SubElement(suite, 'testcase', classname=classname, name=name)
    return root


def read_junit(raw: bytes, shard: str, filename: str) -> ET.Element:
    """記憶體的位元組剖 XML；未解開、沒有 testsuite、或 testsuite 外面還有節點都回 2。

    合併只抄 testsuite：根層的 failure／error／skipped 一抄就不見、套疊的 testsuite 會抄兩次，
    舊判準看不到原樣，所以這兩種形狀在合併前就判不出來。
    """
    where = f'片 {shard} {filename}'
    try:
        root = ET.fromstring(raw.decode('utf-8'))
    except (ValueError, ET.ParseError) as exc:
        raise ToolBroken(f'{where}: junit 解不開，實際 {exc}') from exc
    suites = _suites(root, where)
    outside = [] if root.tag == 'testsuite' else [child.tag for child in root if child.tag != 'testsuite']
    nested = any(inner is not suite for suite in suites for inner in suite.iter('testsuite'))
    if root.tag not in {'testsuites', 'testsuite'} or outside or nested:
        raise ToolBroken(f'{where}: 預期根是 testsuites 或 testsuite、testsuite 只有一層且外面沒有別的節點，'
                         f'實際根 {root.tag!r}、外面 {outside!r}、套疊 {nested}')
    return root


def _suites(root: ET.Element, where: str) -> list[ET.Element]:
    """記憶體樹也要有 testsuite，不把未知形狀當零題。"""
    suites = list(root.iter('testsuite'))
    if not suites:
        raise ToolBroken(f'{where}: 沒有 testsuite，實際 {ET.tostring(root)!r}')
    return suites


def direct_cases(root: ET.Element, where: str) -> tuple[list[ET.Element], list[str]]:
    """testsuite 直屬的 testcase，與埋在別處的違規；pytest 只寫直屬的，輸出欄裡的同名標籤不是考過的題。

    testsuite 自己也只認根或根的直屬，整個 testsuite 抄進輸出欄一樣不算。
    """
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    cases = [case for suite in suites for case in suite.findall('testcase')]
    direct = {id(case) for case in cases}
    stray = [(case.get('classname'), case.get('name')) for case in root.iter('testcase') if id(case) not in direct]
    return cases, [_problem(where, 'testcase 位置', stray[:5], 'testsuite 直屬') + f'；共 {len(stray)} 個不算考過'] if stray else []


def _cases(root: ET.Element, where: str) -> tuple[Counter[TestKey], list[str]]:
    """逐題取多重集合；failure／error／skipped 逐片逐題先記，避免重複題遮住真正失敗、也讓合併後的跳過指得出是哪一片。

    只有 testsuite 直屬的 testcase 算跑過；埋在輸出欄或別題裡的一律紅，也不計數。

    收集期爆掉的檔，pytest 交 classname 是空字串的 testcase：那是紅（不明題＋error），不是讀不懂。
    """
    _suites(root, where)
    counts: Counter[TestKey] = Counter()
    cases, bad = direct_cases(root, where)
    for case in cases:
        classname = case.get('classname')
        if classname is None:
            raise ToolBroken(f'{where}.testcase.classname: 缺屬性，實際 {ET.tostring(case, encoding="unicode")!r}')
        key = (classname, _string(case.get('name'), f'{where}.testcase.name'))
        counts[key] += 1
        for tag, wanted in (('failure', '沒有失敗／錯誤'), ('error', '沒有失敗／錯誤'), ('skipped', '沒有跳過')):
            for child in case.iter(tag):
                bad.append(_problem(where, f'testcase{key!r}.{tag}', ET.tostring(child, encoding='unicode'), wanted))
    return counts, bad


def _coverage_inputs(expected: Expected, roots: Mapping[str, ET.Element], args: Mapping[str, bytes], registry: Registry,
                     settings: FinalizerSettings, assignments: Mapping[str, str] | None = None) -> tuple[dict[str, Counter[TestKey]], list[str]]:
    """逐片重算參數檔，逐題核所屬考卷檔；失敗訊息先於所有覆蓋率訊息。"""
    if set(roots) != set(registry.shards) or set(args) != set(registry.shards):
        raise ToolBroken(f'coverage: 必須提供全部登記片，實際 junit={sorted(roots)!r} args={sorted(args)!r}')
    counts: dict[str, Counter[TestKey]] = {}
    failures: list[str] = []
    problems: list[str] = []
    files = dict(expected.files)
    names = sorted(set(files.values()))
    for shard in registry.shards:
        wanted = shard_args(names, registry, shard, assignments=assignments).encode('utf-8')
        try:
            args[shard].decode('utf-8')
        except (UnicodeError, AttributeError) as exc:
            raise ToolBroken(f'片 {shard} {registry.evidence.args}: 預期 UTF-8 位元組，實際 {args[shard]!r}') from exc
        if args[shard] != wanted:
            problems.append(_problem(f'片 {shard} {registry.evidence.args}', '位元組', args[shard], wanted))
        counts[shard], failed = _cases(roots[shard], f'片 {shard} {registry.evidence.junit}')
        failures.extend(failed)
        allowed = set(wanted.decode('utf-8').splitlines()) & set(args[shard].decode('utf-8').splitlines())
        for key in counts[shard]:
            if key in files and files[key] not in allowed:
                problems.append(_problem(f'片 {shard} {registry.evidence.junit}', f'testcase{key!r}.不屬本片', files[key], sorted(allowed)))
    return counts, failures + problems


def coverage_problems(expected: Expected, roots: Mapping[str, ET.Element], args: Mapping[str, bytes], registry: Registry,
                      settings: FinalizerSettings, assignments: Mapping[str, str] | None = None) -> list[str]:
    """漏題、不明題、片內重複、跨片重複分開報，實跑篩題靠此關擋。"""
    counts, bad = _coverage_inputs(expected, roots, args, registry, settings, assignments)
    files = dict(expected.files)
    wanted = set(files)
    actual = set().union(*(set(part) for part in counts.values()))
    owner = {file: shard for shard in registry.shards
             for file in shard_args(set(files.values()), registry, shard, assignments=assignments).splitlines()}
    for key in sorted(wanted - actual):
        bad.append(_problem(f'片 {owner.get(files[key], registry.shards)} {registry.evidence.junit}', f'testcase{key!r}.漏題', [],
                            f'在 {files[key]} 恰好一次'))
    for shard, part in counts.items():
        where = f'片 {shard} {registry.evidence.junit}'
        for key, count in sorted(part.items()):
            if key not in wanted:
                bad.append(_problem(where, '不明題', key, f'應跑清單 {len(wanted)} 題之一'))
            if count > 1:
                bad.append(_problem(where, f'testcase{key!r}.片內重複', count, '恰好一次'))
    for key in sorted(actual):
        shards = [shard for shard, part in counts.items() if key in part]
        if len(shards) > 1:
            bad.append(_problem(f'片 {shards!r} {registry.evidence.junit}', f'testcase{key!r}.跨片重複', shards, '僅一片'))
    return bad


def tree_problems(expected: Expected, test_files: Collection[str]) -> list[str]:
    """清點到的考卷檔必須恰好是考卷樹裡的檔；多一支不存在的檔就能替地板灌水，窄檔位縮小前就要核。"""
    listed, present = {file for _, file in expected.files}, set(test_files)
    if listed == present:
        return []
    return [f'清點的考卷檔跟考卷樹不同：考卷樹裡有、清點一題都沒有 {sorted(present - listed)[:5]!r}；'
            f'清點裡有、考卷樹沒有這支檔 {sorted(listed - present)[:5]!r}']


def assignment_problems(expected: Expected, args: Mapping[str, bytes]) -> list[str]:
    """各片參數檔合起來的檔名，必須就是清點裡這一跑該考的檔名；分片沒有自己清點，漏檔與多檔在這裡指名。"""
    listed = {file for _, file in expected.files}
    assigned = {line for raw in args.values() for line in raw.decode('utf-8', 'replace').splitlines()}
    if listed == assigned:
        return []
    return [f'分片參數檔合起來跟清點的檔名不同：清點有、沒分給任何一片 {sorted(listed - assigned)[:5]!r}；'
            f'分給了某一片、清點卻沒有 {sorted(assigned - listed)[:5]!r}']


def merged_receipt(roots: Mapping[str, ET.Element]) -> ET.Element:
    """複製原樣 testsuite 到新的 testsuites，不修改輸入，也不寫正式收據。"""
    if not roots:
        raise ToolBroken(f'junit: 缺分片樹，實際 {roots!r}')
    merged = ET.Element('testsuites')
    for shard, root in roots.items():
        for suite in _suites(root, f'片 {shard} junit'):
            merged.append(copy.deepcopy(suite))
    return merged


def part_attr_problems(roots: Mapping[str, ET.Element], filename: str) -> list[str]:
    """逐片的 tests 加總必須等於實際 testcase 數，不能讓兩片誤差互相抵消。"""
    bad: list[str] = []
    if not roots:
        raise ToolBroken(f'junit: 缺分片樹，實際 {roots!r}')
    for shard, root in roots.items():
        where = f'片 {shard} {filename}'
        declared = 0
        for suite in _suites(root, where):
            value = suite.get('tests')
            if value is None or re.fullmatch(r'[0-9]+', value) is None:
                raise ToolBroken(f'{where}.tests: 預期非負整數屬性，實際 {value!r}')
            try:
                declared += int(value)
            except ValueError as exc:
                raise ToolBroken(f'{where}.tests: 數字讀不懂，實際 {exc}') from exc
        actual = len(direct_cases(root, where)[0])
        if declared != actual:
            bad.append(_problem(where, 'tests', declared, actual))
    return bad


def timing_consensus(manifests: Mapping[str, Mapping[str, object]], files: tuple[str, ...],
                     registry: Registry) -> tuple[dict[str, str] | None, list[str]]:
    """來源、全部權重與分配摘要必須同一份；再由共同輸入重算，防止一致的假摘要。"""
    if set(manifests) != set(registry.shards):
        return None, ['耗時來源缺片或多片，不准判綠']
    first = manifests[registry.shards[0]]
    wanted = {key: first.get(key) for key in ('timing_source', 'timing', 'assignment_sha256')}
    bad = [f'片 {shard} 耗時來源或分配雜湊不同' for shard, manifest in manifests.items()
           if any(manifest.get(key) != value for key, value in wanted.items())]
    snapshot = validate_snapshot(wanted['timing'])
    assigned = from_snapshot(files, registry, snapshot)
    if wanted['timing_source'] != snapshot['timing_source'] or wanted['assignment_sha256'] != assignment_hash(assigned):
        bad.append('耗時來源標記或分配雜湊與重算不同')
    if snapshot['timing_source'] == 'fallback':
        note(f"耗時來源 fallback（退回登記簿加路徑雜湊）：{snapshot['reason']}")
    else:
        note(f"耗時來源：成功跑號 {snapshot['run_id']}；提交 {snapshot['sha']}")
    return assigned, bad
