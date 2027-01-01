"""green 收尾模式的設定、來源選擇與裁判編排；舊判樹函式由主檔注入。"""
from __future__ import annotations

import os
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from governance.checks import green_shard_evidence as evidence
from governance.checks.acceptance_verdict_points_at_head import _toplevel
from governance.checks.ci_jobs_cannot_die_quietly import YAML_IMPORT_ERROR, _workflow
from governance.exit_codes import ToolBroken, note
from governance.git_range import EVENT_ENV
from governance.loader import Card
from governance.shard_timing import chosen, snapshot_plan, validate_snapshot, with_plan
from governance.test_picker.git_tree import GitTree
from governance.test_picker.tiers import FULL, decide, validate_plan
from governance.verify_shards import ENV_KEYS, Registry, _relative, _string, _table, load_registry, manifest_schema

EVIDENCE_KEYS = tuple(evidence.FinalizerSettings.__dataclass_fields__)
VERSION_KEYS = tuple(key for key in EVIDENCE_KEYS if key.endswith('_schema'))
MODE_KEYS = ('finalizer_needs_env', 'fixture_finalizer_run_file', 'shard_registry', 'parts_dir')
# 最後一格是窄檔位的全套清點（合成的收據樹）：地板與「整支檔沒題」看清點，不看少跑的收據；給 None 就看收據自己。
JudgeReceipt = Callable[[Card, str, ET.Element, ET.Element | None], list[str]]


@dataclass(frozen=True)
class Settings:
    """所有座標與版本都來自被掃的卡，沒有默認判準。"""
    finalizer_needs_env: str
    fixture_finalizer_run_file: str
    shard_registry: str
    parts_dir: str
    evidence: evidence.FinalizerSettings


@dataclass(frozen=True)
class Run:
    """只含這次收尾的環境快照與已驗形狀的身分。"""
    env: Mapping[str, str]
    own: Mapping[str, object]
    # 收尾自己照差異重算檔位計畫；樣本樹沒有 git，由樣本身分檔的 plan 格代替。
    replan: Callable[[Registry], Mapping[str, object]]


def read_settings(card: Card) -> Settings | None:
    """没有 settings 保持單機；表存在則每個鍵與型別嚴格核對。"""
    try:
        raw = tomllib.loads(card.source.read_bytes().decode('utf-8'))
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'{card.source}: 卡讀不開，實際 {exc}') from exc
    if 'settings' not in raw:
        return None
    table = _table(raw['settings'], f'{card.source} settings 表', frozenset((*MODE_KEYS, *EVIDENCE_KEYS)))
    mode = {key: _string(table[key], f'settings.{key}') for key in MODE_KEYS}
    for key in MODE_KEYS[1:]:
        _relative(mode[key], f'settings.{key}')
    strings = {key: _string(table[key], f'settings.{key}') for key in EVIDENCE_KEYS if not key.endswith('_schema')}
    versions: dict[str, int] = {}
    for key in VERSION_KEYS:
        value = table[key]
        if type(value) is not int or value < 1:
            raise ToolBroken(f'settings.{key}: 預期正整數，實際 {value!r}')
        versions[key] = value
    settings = evidence.FinalizerSettings(strings['artifact_root'], strings['artifact_prefix'], strings['steps_subdir'],
                                          versions['manifest_schema'], versions['fragment_schema'],
                                          strings['pytest_version'], strings['wrapper_command'], strings['pytest_command'],
                                          strings['junit_binding_message'], versions['collector_manifest_schema'],
                                          strings['collect_command'])
    return Settings(**mode, evidence=settings)


def process_env() -> Mapping[str, str]:
    """唯一讀取行程環境的位置；樣本樹不會叫它。"""
    return dict(os.environ)


def git_head(scan_root: Path) -> str:
    """只讀被掃根的真 HEAD，git 不可用與非零都回 2。"""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=scan_root, capture_output=True, text=True)
    except OSError as exc:
        raise ToolBroken(f'tested_sha: git rev-parse HEAD 叫不動，實際 {exc}') from exc
    if result.returncode != 0:
        raise ToolBroken(f'tested_sha: git rev-parse HEAD 回 {result.returncode}，實際 {result.stderr!r}')
    return result.stdout.strip()


def fixture_run(path: Path, settings: Settings) -> Run:
    """樣本 env 恰好列必要鍵；空 needs 留給 JSON 裁判，head 仍要合法。"""
    raw = evidence._json(evidence._read_bytes(path, path.parent), str(path))
    if not isinstance(raw, dict):
        raise ToolBroken(f'{path}: 頂層須物件，實際 {raw!r}')
    plan = raw.pop('plan', None)
    row = _table(raw, str(path), frozenset({'env', 'head'}))
    table = _table(row['env'], f'{path}.env', frozenset((*ENV_KEYS, settings.finalizer_needs_env)))
    env: dict[str, str] = {}
    for key, value in table.items():
        if not isinstance(value, str):
            raise ToolBroken(f'{path}.env.{key}: 預期字串，實際 {value!r}')
        env[key] = value
    head = row['head']
    if not isinstance(head, str) or re.fullmatch(r'[0-9a-f]{40}', head) is None:
        raise ToolBroken(f'{path}.head: 預期 40 位小寫十六進位，實際 {head!r}')

    def replan(_registry: Registry) -> Mapping[str, object]:
        if plan is None:
            raise ToolBroken(f'{path}: 各片封了窄檔位，樣本卻沒寫收尾重算的 plan')
        return validate_plan(plan)
    return Run(env, evidence.finalizer_identity(env, lambda: head), replan)


def git_replan(scan_root: Path, env: Mapping[str, str]) -> Callable[[Registry], Mapping[str, object]]:
    """真根：對被考的同一顆提交再算一次差異、檔位與考卷清單，不讀前置工作報的東西。"""
    def replan(registry: Registry) -> Mapping[str, object]:
        with GitTree(scan_root) as git:
            return decide(git, registry, env.get(EVENT_ENV, ''), env)
    return replan


def resolve_run(scan_root: Path, settings: Settings) -> Run | None:
    """只有真 git 根採用環境；其他掃描根只採樣本檔，結果不隨跑者環境變化。"""
    path = scan_root / settings.fixture_finalizer_run_file
    present = evidence._kind(path, Path.exists) or evidence._kind(path, Path.is_symlink)
    top = _toplevel(scan_root)
    if top is not None and top == scan_root.resolve():
        if present:
            raise ToolBroken(f'這是真的 git 工作樹的根，卻放著樣本身分檔 {path}；樣本檔只准活在樣本樹')
        env = process_env()
        if settings.finalizer_needs_env in env:
            return Run(env, evidence.finalizer_identity(env, lambda: git_head(scan_root)), git_replan(scan_root, env))
        require_finalizer_trigger(scan_root, settings, env)
        return None
    if present:
        return fixture_run(path, settings)
    return None


def repository_workflow(scan_root: Path, own: Mapping[str, object]) -> dict[str, object]:
    """依 workflow 身分去掉 repository 前綴，共用 ci 的 YAML 讀法。"""
    prefix = _string(own['repository'], 'repository') + '/'
    path = _string(own['workflow_path'], 'workflow_path')
    if not path.startswith(prefix):
        raise ToolBroken(f'workflow_path: 預期 repository 前綴 {prefix!r}，實際 {path!r}')
    rel = str(_relative(path[len(prefix):], 'workflow_path'))
    return read_workflow_jobs(scan_root / rel, rel)


def read_workflow_jobs(path: Path, rel: str) -> dict[str, object]:
    """YAML 工具缺席、內容讀不開與 jobs 形狀不對均回 ToolBroken。"""
    if YAML_IMPORT_ERROR:
        raise ToolBroken(f'workflow_path {rel}: YAML 剖析器不可用，實際 {YAML_IMPORT_ERROR}')
    jobs = _workflow(path, rel)['jobs']
    if not isinstance(jobs, dict):
        raise ToolBroken(f'{rel}.jobs: 預期表，實際 {jobs!r}')
    return jobs


def needs_set(raw: object, where: str) -> set[str]:
    """needs 支援字串與清單；無法判讀的值不當成空集合。"""
    if isinstance(raw, str):
        return {_string(raw, where)}
    if not isinstance(raw, list):
        raise ToolBroken(f'{where}: 預期字串或清單，實際 {raw!r}')
    return {_string(value, where) for value in raw}


def require_finalizer_trigger(scan_root: Path, settings: Settings, env: Mapping[str, str]) -> None:
    """真根雲端收尾缺觸發鍵時停在回 2，防止拿單機正式收據判綠。"""
    if 'GITHUB_JOB' not in env:
        return
    job_name = _string(env['GITHUB_JOB'], 'GITHUB_JOB')
    workflow_ref = _string(env.get('GITHUB_WORKFLOW_REF'), 'GITHUB_WORKFLOW_REF')
    split = workflow_ref.split('@')
    if len(split) != 2 or not all(split):
        raise ToolBroken(f'GITHUB_WORKFLOW_REF: 預期 workflow@ref，實際 {workflow_ref!r}')
    jobs = repository_workflow(scan_root, {'repository': env.get('GITHUB_REPOSITORY'), 'workflow_path': split[0]})
    job = jobs.get(job_name)
    if not isinstance(job, dict):
        raise ToolBroken(f'GITHUB_JOB={job_name}: workflow 找不到 job，實際 {job!r}')
    if 'needs' not in job:
        return
    registry = load_registry(scan_root / settings.shard_registry)
    if needs_set(job['needs'], f'job={job_name} needs') == {*registry.collectors, *registry.shards}:
        raise ToolBroken(f'收尾 job={job_name} 沒帶觸發變數 {settings.finalizer_needs_env}，'
                         '會退回單機模式拿正式收據判綠；這一跑不算數')


def workflow_jobs(scan_root: Path, own: Mapping[str, object], registry: Registry) -> dict[str, object]:
    """共用同一份身分解析與 YAML 讀法後，找每個清點工作與每片的步驟。"""
    jobs = repository_workflow(scan_root, own)
    result: dict[str, object] = {}
    for name in (*registry.collectors, *registry.shards):
        job = jobs.get(name)
        if not isinstance(job, dict) or 'steps' not in job:
            raise ToolBroken(f'{evidence._who(name, registry)} {own["workflow_path"]}.jobs.{name}.steps: 找不到工作與步驟，實際 {job!r}')
        result[name] = job['steps']
    return result


def downloaded_parts(download: Path, registry: Registry, own: Mapping[str, object],
                     settings: evidence.FinalizerSettings) -> tuple[dict[str, Path], list[str]]:
    """下載目錄不在是逐包缺包紅；其他種類與連結是未知輸入。"""
    evidence._no_symlink(download, download)
    if not evidence._kind(download, Path.exists):
        return {}, [f'{evidence._who(name, registry)} {download}: 缺包 {settings.artifact_prefix}{own["run_id"]}-{own["run_attempt"]}-{name}；'
                    '請整個 workflow 重跑' for name in (*registry.collectors, *registry.shards)]
    if not evidence._kind(download, Path.is_dir):
        raise ToolBroken(f'{download}: parts_dir 須目錄，實際不是目錄')
    return evidence.part_dirs(download, registry, str(own['run_id']), str(own['run_attempt']), settings)


def part_problems(scan_root: Path, parts: Mapping[str, Path], registry: Registry, settings: Settings,
                  own: Mapping[str, object]) -> list[str]:
    """先核封存出處，再核每個清點工作與每片在 workflow 列的全部抄寫步驟片段。"""
    relative = evidence._evidence_relative(registry, settings.evidence)
    bad: list[str] = []
    for shard, part in parts.items():
        bad.extend(evidence.provenance_problems(own, shard, part / relative, registry, settings.evidence))
    steps = workflow_jobs(scan_root, own, registry)
    for shard, part in parts.items():
        bad.extend(evidence.step_fragment_problems(steps[shard], part, shard, own, settings.evidence, registry))
    return bad


def plan_problems(sealed: Mapping[str, object], own_run: Run, registry: Registry) -> list[str]:
    """各片封的窄檔位必須與收尾重算的檔位、理由與考卷清單逐格相同；重算是全套就是假檔位。"""
    wanted = own_run.replan(registry)
    if sealed == wanted:
        note(f"檔位 {sealed['tier']}：{sealed['reason']}；收尾重算相同，考卷 {len(cast(list[str], sealed['tests']))} 支")
        return []
    ours, theirs = set(cast(list[str], wanted['tests'])), set(cast(list[str], sealed['tests']))
    gap = (f'少考 {sorted(ours - theirs)[:5]!r}、多考 {sorted(theirs - ours)[:5]!r}' if ours
           else f'該考全套，實際只封 {len(theirs)} 支')
    return [f"各片照檔位 {sealed['tier']!r} 考，收尾照差異重算是 {wanted['tier']!r}（{wanted['reason']}）；"
            f"{gap}。檔位只認收尾重算的，不准判綠"]


def full_claim_problems(snapshot: Mapping[str, object], own_run: Run, registry: Registry, files: Sequence[str]) -> list[str]:
    """各片帶了計畫而且寫全套：收尾照差異與同一份歷史秒數重算，升全套的條件要真的成立；該走窄檔位卻自稱全套就紅。

    重算跟前置工作同一套規矩：差異或登記簿讀不到就是全套。沒帶計畫的快照不歸這裡，一律照全套判。
    """
    try:
        wanted = own_run.replan(registry)
    except (OSError, ToolBroken) as exc:
        note(f'檔位 {FULL}：收尾重算不出檔位，照讀不到就全套判：{exc}')
        return []
    bare = {key: value for key, value in snapshot.items() if key != 'plan'}
    official = cast(dict[str, object], with_plan(bare, dict(wanted), files, registry)['plan'])
    if official['tier'] == FULL:
        note(f"檔位 {FULL}：收尾重算相同，理由 {official['reason']}")
        return []
    return [f"各片自稱檔位 {FULL!r}，收尾照差異重算是 {official['tier']!r}（{official['reason']}），"
            f"該考 {len(cast(list[str], official['tests']))} 支；升全套的條件不成立，不准判綠"]


def receipt_problems(card: Card, parts: Mapping[str, Path], registry: Registry, settings: Settings,
                     judge_receipt: JudgeReceipt, own_run: Run, test_files: Sequence[str]) -> list[str]:
    """先要兩份清點完全相同，再拿它逐題核各片實跑；覆蓋與逐片對帳收齊，最後才合併給舊判準。

    清點不同、或清點的檔跟考卷樹對不上，就沒有可信的預期清單，報完就停，不往下猜。
    全套檔位的清點也過一次兩籃地板與整支檔沒題；窄檔位那兩條本來就看清點。
    """
    relative = evidence._evidence_relative(registry, settings.evidence)
    every = {name: part / relative for name, part in parts.items()}
    lists = {name: evidence._read_bytes(every[name] / registry.evidence.expected, every[name]) for name in registry.collectors}
    different = evidence.listing_problems(lists, registry)
    if different:
        return different
    expected = evidence.expected_set(lists, settings.evidence, registry)
    strangers = evidence.tree_problems(expected, test_files)
    if strangers:
        return strangers
    roots = {shard: every[shard] for shard in registry.shards}
    trees: dict[str, ET.Element] = {}
    args: dict[str, bytes] = {}
    for shard, root in roots.items():
        trees[shard] = evidence.read_junit(evidence._read_bytes(root / registry.evidence.junit, root), shard, registry.evidence.junit)
        args[shard] = evidence._read_bytes(root / registry.evidence.args, root)
    assignments = None
    narrow = False
    collected = evidence.collected_tree(expected)
    bad: list[str] = []
    if settings.evidence.manifest_schema == manifest_schema(timed=True):
        manifests = {shard: evidence._manifest(evidence._read_bytes(root / registry.evidence.manifest, root),
                                              f'片 {shard} 耗時清單', settings.evidence) for shard, root in roots.items()}
        files = tuple(sorted({file for _, file in expected.files}))
        assignments, timing_bad = evidence.timing_consensus(manifests, files, registry)
        bad.extend(timing_bad)
        snapshot = validate_snapshot(manifests[registry.shards[0]]['timing'])
        plan = snapshot_plan(snapshot)
        if plan is not None:
            bad.extend(plan_problems(plan, own_run, registry))
            narrow = True
            selected, registry = chosen(files, registry, snapshot)
            expected = evidence.only(expected, selected)
        elif 'plan' in snapshot:
            bad.extend(full_claim_problems(snapshot, own_run, registry, files))
    bad.extend(evidence.assignment_problems(expected, args))
    bad.extend(evidence.coverage_problems(expected, trees, args, registry, settings.evidence, assignments))
    bad.extend(evidence.part_attr_problems(trees, registry.evidence.junit))
    name = f'{len(trees)} 片合併 {sorted(trees)} {registry.evidence.junit}'
    bad.extend(judge_receipt(card, name, evidence.merged_receipt(trees), collected if narrow else None))
    if not narrow:
        bad.extend(judge_receipt(card, f'全套清點 {registry.evidence.expected}', collected, None))
    return bad


def judge(card: Card, scan_root: Path, settings: Settings, own_run: Run, judge_receipt: JudgeReceipt,
          test_files: Sequence[str]) -> list[str]:
    """編排次序固定；包清點有紅就停，之後各組違規全部收齊。"""
    registry = load_registry(scan_root / settings.shard_registry)
    bad = evidence.needs_problems(own_run.env[settings.finalizer_needs_env], registry)
    parts, inventory = downloaded_parts(scan_root / settings.parts_dir, registry, own_run.own, settings.evidence)
    bad.extend(inventory)
    if inventory:
        return bad
    bad.extend(part_problems(scan_root, parts, registry, settings, own_run.own))
    bad.extend(receipt_problems(card, parts, registry, settings, judge_receipt, own_run, test_files))
    formal = scan_root / card.junit_path
    if evidence._kind(formal, Path.exists) or evidence._kind(formal, Path.is_symlink):
        bad.append(f'卡 {card.id} {card.junit_path}: 收尾的正式收據在場；收尾不跑 pytest，不准帶入單機收據')
    return bad


def finalizer_problems(card: Card, scan_root: Path, judge_receipt: JudgeReceipt, test_files: Sequence[str]) -> list[str] | None:
    """None 是單機模式；空清單則是收尾判綠，兩者不混用。test_files 是考卷樹裡的全部考卷檔。"""
    settings = read_settings(card)
    if settings is None:
        return None
    own_run = resolve_run(scan_root, settings)
    if own_run is None:
        return None
    return judge(card, scan_root, settings, own_run, judge_receipt, test_files)


@dataclass(frozen=True)
class Policy:
    """沿用單機的第二套 pytest 設定判準；沒有第二份字典。"""
    rival_configs: tuple[tuple[str, str], ...]
    config_home: str


def rival_problems(root: Path, files: list[Path], policy: Policy) -> list[str]:
    """第二套 pytest 設定的判準與訊息；分片與單機拓撲都判，跟拓撲無關。"""
    bad: list[str] = []
    for name, marker in policy.rival_configs:
        path = root / name
        if path not in files or not path.is_file():
            continue
        if marker:
            try:
                text = path.read_text(encoding='utf-8')
            except (OSError, ValueError) as exc:
                raise ToolBroken(f'讀不到 {name}：{exc}') from exc
            if marker not in text:
                continue
        bad.append(f'多了一份 pytest 設定 {name}——pytest 設定只准寫在 {policy.config_home}，'
                   '第二套設定等於第二種跑法，裸 pytest 跟 CI 跑的就不是同一套了')
    return bad


def topology_problems(card: Card, root: Path, files: list[Path], policy: Policy) -> list[str]:
    """needs 拓撲須有可讀的設定與登記簿；命令與結果交由執行期判。"""
    settings = read_settings(card)
    if settings is None:
        raise ToolBroken(f'收尾 job={card.job} 有 needs 但沒有 [settings]，拓撲需要分片登記簿才判得出來')
    load_registry(root / settings.shard_registry)
    return rival_problems(root, files, policy)


def source_problems(card: Card, root: Path, files: list[Path], workflows: list[Path], policy: Policy) -> list[str] | None:
    """找到卡的 workflow 才讀 needs；無 needs 回 None，由呼叫端改判第二套 pytest 設定（跟拓撲無關）。"""
    for path in workflows:
        jobs = read_workflow_jobs(path, str(path.relative_to(root)))
        job = jobs.get(card.job)
        if job is None:
            continue
        if not isinstance(job, dict):
            raise ToolBroken(f'job={card.job}: 預期 job 表，實際 {job!r}')
        if 'needs' not in job:
            return None
        return topology_problems(card, root, files, policy)
    return None
