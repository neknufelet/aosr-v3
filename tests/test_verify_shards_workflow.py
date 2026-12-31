"""分片分攤的 verify 契約：分片、清點工作與收尾同一份環境、每支治理檢查恰好跑一次、pytest 命令及收尾登記對帳。"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import tomllib
from collections import Counter
from pathlib import Path
from typing import cast

import pytest
import yaml

from governance.checks import green_finalizer_mode as finalizer, green_shard_evidence as evidence
from governance.checks.ci_command_segments import _uv_child
from governance.loader import load_all_cards, load_card
from governance.status import build_receipt, mirror_receipts, record_step
from governance.status.collect import VERIFY_WORKFLOW
from governance.verify_shards import load_registry

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / '.github' / 'workflows' / 'verify.yml'
RECORD = 'uv run python -m governance.status.record_step'
RECORD_MENTION_RE = re.compile(r'governance[./]status[./]record_step')
SETUP_PREFIXES = ('actions/checkout@', 'astral-sh/setup-uv@')


def _jobs() -> dict[str, dict[str, object]]:
    """只讀版控設定，不執行 workflow 或寫進工作樹。"""
    workflow = cast(dict[object, object], yaml.safe_load(WORKFLOW.read_text(encoding='utf-8')))
    assert workflow['name'] == 'verify'
    return cast(dict[str, dict[str, object]], workflow['jobs'])


def _steps(job: dict[str, object]) -> list[dict[str, object]]:
    """工作步驟保留所有欄位，供逐格對帳。"""
    return cast(list[dict[str, object]], job['steps'])


def _segments(run: str) -> list[list[str]]:
    """把一步的 shell 切成一段一段命令；引號裡的字不切。引號沒收就拋錯，不猜。"""
    lexer = shlex.shlex(run, posix=True, punctuation_chars='();|&\n')
    lexer.whitespace = ' \t\r'
    lexer.whitespace_split = True
    lexer.commenters = ''
    segments: list[list[str]] = [[]]
    for token in lexer:
        if set(token) <= set('();|&\n'):
            segments.append([])
        else:
            segments[-1].append(token)
    return segments


def _wrapped(step: dict[str, object]) -> list[argparse.Namespace]:
    """一步裡每一段抄寫員命令，用抄寫員自己的參數解析讀（#1953 審查：自己找 --name 會漏掉等號寫法）。

    提到抄寫員卻讀不出來就失敗，不當成沒有。只讀工作流程裡直接寫的命令。"""
    run = str(step.get('run', '')).replace('\\\n', '')  # 反斜線換行照 shell 直接拿掉，數次數之前就要做
    mentions = len(RECORD_MENTION_RE.findall(run))
    if not mentions:
        return []
    prefix = shlex.split(RECORD)
    found = [record_step.parse_args(words[len(prefix):]) for words in _segments(run) if words[:len(prefix)] == prefix]
    assert len(found) == mentions, f'這一步提到抄寫員 {mentions} 次、讀得懂 {len(found)} 段，命令要以 {RECORD} 開頭：{run}'
    return found


def _recorded(job: dict[str, object]) -> dict[str, dict[str, object]]:
    """用抄寫員的名字找原步驟；不得同一工作內重複登記。"""
    result: dict[str, dict[str, object]] = {}
    for step in _steps(job):
        for wrapped in _wrapped(step):
            assert wrapped.name not in result, f'重複抄寫步驟 {wrapped.name}'
            result[wrapped.name] = step
    return result


def _setup(job: dict[str, object]) -> list[dict[str, object]]:
    """checkout、setup-uv、系統函式庫與鎖定安裝那幾步（不含 if，收尾每步都帶 always）。"""
    picked = [step for step in _steps(job) if str(step.get('uses', '')).startswith(SETUP_PREFIXES)
              or str(step.get('run', '')).startswith(('sudo ', 'uv sync'))]
    return [{key: value for key, value in step.items() if key != 'if'} for step in picked]


def _shards() -> list[str]:
    registry = tomllib.loads((ROOT / 'governance/verify-shards.toml').read_text(encoding='utf-8'))
    return cast(list[str], registry['shards'])


def _collectors() -> list[str]:
    registry = tomllib.loads((ROOT / 'governance/verify-shards.toml').read_text(encoding='utf-8'))
    return cast(list[str], registry['collectors'])


def _artifact_name(step: dict[str, object], job: str, run: build_receipt.RunMeta) -> str:
    """只代換本題提供的雲端身分；未支援的運算式不當成包名。"""
    options = cast(dict[str, str], step['with'])
    name = options['name']
    for key, value in {'run_id': str(run.run_id), 'run_attempt': str(run.attempt), 'job': job}.items():
        name = name.replace('${{ github.' + key + ' }}', value)
    assert '${{' not in name, name
    return name


def test_every_verify_job_uploads_artifact_with_recorded_steps(tmp_path: Path) -> None:
    """漏上傳、包名不符或上傳路徑沒帶 steps，實際合成器就讀不到本 job 的片段。"""
    run = build_receipt.RunMeta(1045, 2, 'pull_request', 'fake', 'a' * 40, 'success',
                                'https://example.invalid/runs/1045', '', '')
    artifacts = tmp_path / 'artifacts'
    for name, job in _jobs().items():
        records = _recorded(job)
        assert records, f'{name} 沒有任何一步留收據'
        for step in _steps(job):
            if not str(step.get('uses', '')).startswith('actions/upload-artifact@'):
                continue
            options = cast(dict[str, str], step['with'])
            assert options['if-no-files-found'] == 'error'
            paths = options['path'].splitlines()
            roots = [Path(path) for path in paths if not path.startswith('!')]
            excluded = [Path(path[1:]) for path in paths if path.startswith('!')]
            upload_root = Path(os.path.commonpath(roots))
            folder = artifacts / _artifact_name(step, name, run)
            for record, wrapped in records.items():
                argv = shlex.split(str(wrapped['run']))
                source = Path(argv[argv.index('--out-dir') + 1]) / f'{record}.json'
                if not any(source.is_relative_to(root) for root in roots) or any(
                    source.is_relative_to(root) for root in excluded
                ):
                    continue
                target = folder / source.relative_to(upload_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({'name': record, 'exit_code': 0, 'signal': None,
                                               'report': None, 'seconds': 1, 'stderr_tail': []}), encoding='utf-8')
        folder = build_receipt.job_artifact_dir(artifacts, run, name)
        assert {part.name for part in build_receipt.read_fragments(folder)} == set(records)


def test_finalizer_download_selects_exactly_registered_shard_artifacts() -> None:
    """前置工作也有收據包；收尾下載多包或漏片，都會破壞分片證據清點。"""
    run = build_receipt.RunMeta(1045, 2, 'pull_request', 'fake', 'a' * 40, 'success',
                                'https://example.invalid/runs/1045', '', '')
    jobs = _jobs()
    finalizer = jobs[VERIFY_WORKFLOW]
    downloads = [step for step in _steps(finalizer)
                 if str(step.get('uses', '')).startswith('actions/download-artifact@')]
    assert downloads
    available = {_artifact_name(step, name, run): name for name, job in jobs.items() for step in _steps(job)
                 if str(step.get('uses', '')).startswith('actions/upload-artifact@')}
    selected: set[str] = set()
    # 收尾只讀卡上登記的這一個目錄；下載到別處，本機檢查全過、雲端卻到收尾才發現整批缺包。
    card = tomllib.loads((ROOT / 'governance/rules/green-must-be-real-green.toml').read_text(encoding='utf-8'))
    parts = card['settings']['parts_dir']
    assert parts == str(Path('governance') / 'receipts' / 'parts')
    assert len(downloads) == 2
    for step in downloads:
        options = cast(dict[str, str], step['with'])
        assert options.get('path') == parts, f'{options}：證據包要下載到收尾讀的 {parts}'
        assert options.keys() == {'pattern', 'path'}, f'{options}：合併成一包或換別的選法，收尾就認不出各包'
        pattern = _artifact_name({'with': {'name': options['pattern']}}, VERIFY_WORKFLOW, run)
        selected.update(name for artifact, name in available.items() if fnmatch.fnmatchcase(artifact, pattern))
    assert selected == {*_collectors(), *_shards()}


def test_shards_and_finalizer_share_one_environment() -> None:
    """清點與分片的環境不一致時，清點到的題會跟實跑對不上；每個 job 用同一份 env 與同一份鎖定環境。"""
    jobs = _jobs()
    first, *others = _shards()
    for shard in (*others, *_collectors()):
        assert jobs[shard]['env'] == jobs[first]['env']
        assert _setup(jobs[shard]) == _setup(jobs[first])
    assert jobs['verify']['env'] == jobs[first]['env']
    finalizer = _setup(jobs['verify'])
    assert [step for step in _setup(jobs[first]) if not str(step.get('run', '')).startswith('sudo ')] == finalizer


def test_every_verify_card_check_runs_in_exactly_one_shard() -> None:
    """掛在 verify 的每張卡，它的檢查在兩片之間恰好跑一次；綠燈卡只在收尾判。"""
    jobs = _jobs()
    shards = _shards()
    runs = [str(step.get('run', '')) for shard in shards for step in _steps(jobs[shard])]
    cards = [card for card in load_all_cards(ROOT) if card.job == 'verify']
    assert cards, '一張掛在 verify 的卡都沒讀到：讀法壞了，這一題就沒在考'
    for card in cards:
        module = f'-m {card.check_module} '
        where = sum(module in f'{run} ' for run in runs)
        if card.id == 'green-must-be-real-green':
            assert where == 0, '綠燈卡要在收尾判，不在分片'
            assert module in f"{_recorded(jobs['verify'])['green_must_be_real_green']['run']} "
        else:
            assert where == 1, f'{card.id} 在兩片共跑了 {where} 次'
    names: Counter[str] = Counter(name for shard in shards for name in _recorded(jobs[shard]))
    assert names['ruff'] == 1 and names['mirror_receipts'] == 1 and names['install_browser'] == len(shards)


def test_receipt_cards_read_the_mirror_in_the_same_shard_and_browser_lives_in_a() -> None:
    """鏡像排在四張收據卡前面、同一片；瀏覽器只在跑瀏覽器考卷的 shard-a。"""
    jobs = _jobs()
    readers = ('receipt_schema_complete', 'receipt_authority_is_the_cloud_run', 'four_roles_different_actors',
               'identity_strings_generated')
    home = next(shard for shard in _shards() if 'mirror_receipts' in _recorded(jobs[shard]))
    order = list(_recorded(jobs[home]))
    assert all(order.index('mirror_receipts') < order.index(name) for name in readers)
    browser = list(_recorded(jobs['shard-a']))
    assert browser.index('install_browser') < browser.index('pytest')


def test_shard_pytest_and_finalizer_match_registries() -> None:
    jobs = _jobs()
    settings = tomllib.loads((ROOT / 'governance/rules/green-must-be-real-green.toml').read_text(encoding='utf-8'))
    registry = tomllib.loads((ROOT / 'governance/verify-shards.toml').read_text(encoding='utf-8'))
    evidence = registry['evidence']
    junit = f"{evidence['dir']}/{evidence['junit']}"
    args = f"{evidence['dir']}/{evidence['args']}"
    for shard in registry['shards']:
        records = _recorded(jobs[shard])
        argv = shlex.split(str(records['pytest']['run']))
        command = shlex.split(settings['settings']['pytest_command'])
        assert argv[argv.index('--') + 1:] == command + [f'@{args}', f'--junitxml={junit}']
        assert argv[argv.index('--output') + 1] == junit
        assert list(records).index('prepare') < list(records).index('pytest') < list(records).index('seal')
        assert not records['pytest'].get('env')
    ci = tomllib.loads((ROOT / 'governance/rules/ci-jobs-cannot-die-quietly.toml').read_text(encoding='utf-8'))
    finalizer = jobs['verify']
    registration = ci['settings']['finalizer_jobs']['verify']
    assert set(cast(list[str], finalizer['needs'])) == {*registry['collectors'], *registry['shards']}
    assert finalizer['if'] == registration['job_if']
    assert all(step['if'] == registration['step_if'] for step in _steps(finalizer))
    verdict = _recorded(finalizer)['green_must_be_real_green']
    assert verdict['run'] == registration['verdict_run']
    assert cast(dict[str, str], verdict['env'])[registration['verdict_env_name']] == registration['verdict_env_value']


def test_two_collectors_run_beside_the_shards_and_shards_never_collect() -> None:
    """#2264：全套清點只剩兩份、跟十二片同時起跑；命令與收尾要核的那一條一致，清單在那一步結束時就記雜湊。"""
    jobs = _jobs()
    green = tomllib.loads((ROOT / 'governance/rules/green-must-be-real-green.toml').read_text(encoding='utf-8'))['settings']
    registry = load_registry(ROOT / 'governance/verify-shards.toml')
    assert registry.collectors == ('collect-1', 'collect-2')
    assert len(registry.collectors) + len(registry.shards) == 14, '免費額度同時 20 台，十二片加兩份清點要排得下'
    where = [name for name, job in jobs.items() for step in _steps(job)
             if 'governance.status.shard_collect' in str(step.get('run', '')) or '--collect-only' in str(step.get('run', ''))]
    assert sorted(where) == ['collect-1', 'collect-2']
    for name in registry.collectors:
        job = jobs[name]
        assert job['needs'] == jobs['shard-a']['needs'] == ['timing-history']
        assert not {'if', 'strategy', 'continue-on-error'} & set(job)
        records = _recorded(job)
        assert 'pytest' not in records and 'install_browser' not in records
        argv = shlex.split(str(records['prepare']['run']))
        assert argv[argv.index('--') + 1:] == [*shlex.split(green['collect_command']), name]
        assert argv[argv.index('--output') + 1] == f'{registry.evidence.dir}/{registry.evidence.expected}'
        sealed = shlex.split(str(records['seal']['run']))
        assert sealed[sealed.index('--') + 1:] == ['uv', 'run', 'python', '-m', 'governance.status.shard_seal', '--collector', name]
        assert list(records).index('prepare') < list(records).index('seal')
    # 收尾要把每筆命令對回流程檔同名那一步；流程檔寫了核不了的字，本機就要紅，不是等到雲端收尾。
    settings = finalizer.read_settings(load_card(ROOT / 'governance/rules/green-must-be-real-green.toml', ROOT))
    assert settings is not None
    for name in (*registry.collectors, *registry.shards):
        commands = evidence._recorder_commands(jobs[name]['steps'], name, settings.evidence)
        assert evidence.role_step_problems(commands, name, name, settings.evidence, registry) == []
        # 每一步該跑哪個程式手寫在這裡，不從流程檔反推；整個工作裡這三個程式各只准出現在自己那一步。
        first, flag = ('shard_collect', '--collector') if name in registry.collectors else ('shard_prepare', '--shard')
        for step, program in (('prepare', first), ('seal', 'shard_seal')):
            assert commands[step] == ['uv', 'run', 'python', '-m', f'governance.status.{program}', flag, name], f'{name}.{step}'
        names = list(commands)
        assert names.index('prepare') < names.index('seal') and ('pytest' not in names or names.index('prepare') < names.index('pytest') < names.index('seal'))
        runs = '\n'.join(str(step.get('run', '')) for step in _steps(jobs[name]))
        assert re.findall(r'shard_(?:collect|prepare|seal)\b', runs) == [first, 'shard_seal'], name


def test_shadow_comparison_runs_after_sealing_and_never_hides_its_exit_code() -> None:
    """影子對帳只在一份清點之後跑一次；只記不擋靠程式自己收斂，不靠工作流程吞離開碼。"""
    jobs = _jobs()
    assert [name for name, job in jobs.items() if 'shard_shadow' in _recorded(job)] == ['collect-1']
    records = _recorded(jobs['collect-1'])
    assert list(records)[-2:] == ['seal', 'shard_shadow']
    step = records['shard_shadow']
    assert set(step) == {'name', 'env', 'run'}
    assert str(step['run']).endswith(' -- uv run python -m governance.status.shard_shadow')
    assert step['env'] == {'AOSR_TIMING_SNAPSHOT': '${{ needs.timing-history.outputs.snapshot }}'}
    # 少了這兩格只會每次都記「沒對成」，不會有哪裡變紅。
    env = cast(dict[str, str], jobs['collect-1']['env'])
    assert env['AOSR_DEFAULT_BRANCH'] == '${{ github.event.repository.default_branch }}'
    assert env['GH_TOKEN'] == '${{secrets.GITHUB_TOKEN}}'


def test_browser_archive_cache_order_and_exact_restore() -> None:
    """#928：只在 a 片、安裝前放回，考卷前存好；命中仍跑原來的安裝命令。"""
    jobs = _jobs()
    steps = _steps(jobs['shard-a'])
    records = _recorded(jobs['shard-a'])
    browser_key = '${{ steps.apt_archives_key.outputs.key }}'
    restore = next(step for step in steps if step.get('uses') == 'actions/cache/restore@v4'
                   and cast(dict[str, str], step['with'])['key'] == browser_key)
    save = next(step for step in steps if step.get('uses') == 'actions/cache/save@v4'
                and cast(dict[str, str], step['with'])['key'] == browser_key)
    sequence = [records['apt_archives_key'], restore, records['apt_archives_restore'],
                records['install_browser'], records['apt_archives_stash'], save]
    start = steps.index(sequence[0])
    assert steps[start:steps.index(save) + 1] == sequence
    assert steps.index(save) < steps.index(records['pytest'])
    key = records['apt_archives_key']
    assert key['id'] == 'apt_archives_key'
    assert restore['id'] == 'apt_archives_cache'
    for step in (restore, save):
        options = cast(dict[str, str], step['with'])
        assert options['key'] == '${{ steps.apt_archives_key.outputs.key }}'
        assert 'restore-keys' not in options
    assert save['with'] == restore['with']
    assert save['if'] == "steps.apt_archives_cache.outputs.cache-hit != 'true'"
    ci = tomllib.loads((ROOT / 'governance/rules/ci-jobs-cannot-die-quietly.toml').read_text(encoding='utf-8'))
    assert save['if'] == ci['settings']['allowed_required_step_ifs']['shard-a'][save['name']]
    assert records['install_browser']['run'] == (
        'uv run python -m governance.status.record_step --name install_browser '
        '--out-dir governance/receipts/steps -- uv run playwright install --with-deps --only-shell chromium'
    )
    for command in ('key', 'restore', 'stash'):
        step = records[f'apt_archives_{command}']
        assert step['run'] == (
            f'uv run python -m governance.status.record_step --name apt_archives_{command} '
            f'--out-dir governance/receipts/steps -- uv run python -m governance.status.apt_archives {command}'
        )
        assert 'if' not in step
    for shard in _shards():
        assert 'install_browser' in _recorded(jobs[shard])
        assert 'apt_archives_key' in _recorded(jobs[shard])


def test_browser_archive_cache_path_matches_module() -> None:
    """#928：快取 action 與模組必須讀寫同一個暫存子目錄。"""
    from governance.status.apt_archives import CACHE_SUBDIR

    steps = _steps(_jobs()['shard-a'])
    cache_steps = [step for step in steps if str(step.get('uses', '')).startswith('actions/cache/')
                   and cast(dict[str, str], step['with'])['key'] == '${{ steps.apt_archives_key.outputs.key }}']
    assert len(cache_steps) == 2
    for step in cache_steps:
        assert cast(dict[str, str], step['with'])['path'] == f'${{{{ runner.temp }}}}/{CACHE_SUBDIR}'


def test_browser_archive_records_are_registered_without_verdict_lines() -> None:
    """#928：實際抄寫名單與收據規矩同步，新增的套件紀錄不冒充治理判決。"""
    settings = tomllib.loads((ROOT / 'governance/rules/receipt-schema-complete.toml').read_text(encoding='utf-8'))
    names = set(settings['settings']['report_optional_names'])
    for command in ('key', 'restore', 'stash'):
        name = f'apt_archives_{command}'
        assert name in _recorded(_jobs()['shard-a'])
        assert name in names


def _runs_a_check(child: list[str], modules: set[str]) -> bool:
    """子命令真的在跑一支治理檢查：執行位置是 python -m，後面接卡上登記的檢查模組。參數裡提到檢查名字不算。"""
    words = _uv_child(child) if child[:2] == ['uv', 'run'] else child
    return words[:2] == ['python', '-m'] and bool(modules.intersection(words[2:3]))


def _step_kinds(jobs: dict[str, dict[str, object]]) -> tuple[set[str], set[str]]:
    """所有抄寫步驟分兩堆：跑治理檢查的（會印判決行）、其他的（不印）。"""
    modules = {card.check_module for card in load_all_cards(ROOT)}
    checks: set[str] = set()
    others: set[str] = set()
    for job in jobs.values():
        for step in _steps(job):
            for wrapped in _wrapped(step):
                (checks if _runs_a_check(wrapped.child, modules) else others).add(wrapped.name)
    return checks, others


def _registered_without_verdict() -> set[str]:
    """卡上登記「本來就不印判決行」的步驟名。"""
    card = tomllib.loads((ROOT / 'governance/rules/receipt-schema-complete.toml').read_text(encoding='utf-8'))
    return set(card['settings']['report_optional_names'])


def test_steps_without_a_verdict_line_are_exactly_the_non_check_steps() -> None:
    """#1953：新步驟沒登記，要在它自己那支合併請求的第一跑就紅，不拖到合併後由主線收據來紅。

    不是治理檢查的抄寫步驟不印判決行，一律要登記；治理檢查一支都不准登記，登記了它就可以不附判決行。"""
    registered = _registered_without_verdict()
    checks, others = _step_kinds(_jobs())
    assert checks and others, '兩種步驟有一種一個都沒讀到：讀法壞了，這一題就沒在考'
    assert not others - registered, f'這幾步不印判決行，要登記進 report_optional_names：{sorted(others - registered)}'
    assert not checks & registered, f'治理檢查不准登記成不印判決行：{sorted(checks & registered)}'


STEPS_DIR = '--out-dir governance/receipts/steps'


# 只給下面幾題合成題用的步驟名；真工作流程與卡上的登記由上面那題對帳，這幾題都不讀。
MADE_UP = 'made_up_step_of_this_exam'


def _only(run: str) -> dict[str, dict[str, object]]:
    """只有一步的合成工作流程。"""
    return {'made_up_job': {'steps': [{'run': run}]}}


@pytest.mark.parametrize('run', [
    f'{RECORD} --name={MADE_UP} {STEPS_DIR} -- uv run python --version',
    f'{RECORD} --name "{MADE_UP}" {STEPS_DIR} -- uv run python -c "print(1)" governance.checks.style_guard',
    f'{RECORD} --name {MADE_UP} {STEPS_DIR} -- echo governance.checks.style_guard',
    f'{RECORD} --name {MADE_UP} {STEPS_DIR} -- uv run python -m governance.checks.no_such_check --scan-root .',
    f'{RECORD} {STEPS_DIR} --name {MADE_UP} \\\n  -- uv run python --version',
    f'{RECORD} --name {MADE_UP}_before {STEPS_DIR} -- uv run ruff check\n{RECORD} --name {MADE_UP} {STEPS_DIR} -- uv run python --version',
    f'uv run ruff check && {RECORD} --name={MADE_UP} {STEPS_DIR} -- uv run python --version',
    f'uv run python -m governance.status.\\\nrecord_step --name={MADE_UP} {STEPS_DIR} -- uv run python --version',
], ids=['等號', '參數裡有檢查名', '印出檢查名', '不認得的檢查', '換行續寫', '一步兩段', '接在別的命令後面', '模組名寫到一半換行'])
def test_an_unregistered_step_is_seen_however_it_is_written(run: str) -> None:
    """#1953 審查：抄寫員收得下的寫法，這一題都要讀得到；只是提到檢查名字不算在跑檢查。"""
    checks, others = _step_kinds(_only(run))
    assert MADE_UP in others and not checks


def test_a_check_written_with_equals_is_still_a_check() -> None:
    """反過來不准誤紅：執行位置真的是治理檢查，換個寫法照樣算檢查。"""
    run = f'{RECORD} --name={MADE_UP} {STEPS_DIR} -- uv run --locked python -m governance.checks.style_guard --scan-root .'
    checks, others = _step_kinds(_only(run))
    assert checks == {MADE_UP} and not others


@pytest.mark.parametrize('run', [
    f'{RECORD} --name "$STEP" {STEPS_DIR} -- uv run python --version',
    f'{RECORD} {STEPS_DIR} -- uv run python --version',
    f'{RECORD} --name {MADE_UP} {STEPS_DIR}',
    f'uv run --locked python -m governance.status.record_step --name {MADE_UP} {STEPS_DIR} -- uv run python --version',
    f'uv run python governance/status/record_step.py --name {MADE_UP} {STEPS_DIR} -- uv run python --version',
    f'{RECORD} --name {MADE_UP} {STEPS_DIR} -- uv run python -c "print(1)',
], ids=['名字是變數', '沒有名字', '沒有子命令', '包裝前綴不同', '直接跑檔案', '引號沒收'])
def test_a_recorder_command_that_cannot_be_read_is_an_error(run: str) -> None:
    """讀不懂的包裝命令不准當成沒有：整份對帳要直接失敗。"""
    with pytest.raises((SystemExit, AssertionError, ValueError)):
        _step_kinds(_only(run))


GMSH_KEY = '${{ steps.gmsh_libs_key.outputs.key }}'
GMSH_SAVE_IF = "steps.gmsh_libs_cache.outputs.cache-hit != 'true'"


def _gmsh_sequence(steps: list[dict[str, object]]) -> list[dict[str, object]]:
    """裝依賴之後緊接的四步：鑰匙、讀快取、安裝、未命中才存。"""
    sync = next(index for index, step in enumerate(steps) if step.get('run') == 'uv sync --locked')
    return steps[sync + 1:sync + 5]


def test_gmsh_libs_cache_steps_in_every_shard() -> None:
    """#1112：每片與每個清點工作都在裝依賴之後、任何治理檢查、清點與考卷之前補 gmsh 系統函式庫；命中不連套件站，5 分上限照舊。"""
    from governance.status.gmsh_libs import CACHE_SUBDIR

    ci = tomllib.loads((ROOT / 'governance/rules/ci-jobs-cannot-die-quietly.toml').read_text(encoding='utf-8'))
    jobs = _jobs()
    sequences = []
    for shard in (*_shards(), *_collectors()):
        steps = _steps(jobs[shard])
        key, restore, install, save = _gmsh_sequence(steps)
        assert key['id'] == 'gmsh_libs_key'
        assert key['run'] == ('uv run python -m governance.status.record_step --name gmsh_libs_key '
                              '--out-dir governance/receipts/steps -- uv run python -m governance.status.gmsh_libs key')
        assert restore['id'] == 'gmsh_libs_cache'
        assert restore['uses'] == 'actions/cache/restore@v4'
        assert save['uses'] == 'actions/cache/save@v4'
        for step in (restore, save):
            assert step['with'] == {'path': f'${{{{ runner.temp }}}}/{CACHE_SUBDIR}', 'key': GMSH_KEY}
        assert install['name'] == '裝 gmsh 載入要的系統圖形函式庫'
        assert install['timeout-minutes'] == 5
        assert install['run'] == (
            'uv run python -m governance.status.record_step --name gmsh_libs_install '
            '--out-dir governance/receipts/steps -- uv run python -m governance.status.gmsh_libs install')
        assert save['if'] == GMSH_SAVE_IF == ci['settings']['allowed_required_step_ifs'][shard][save['name']]
        assert all('if' not in step for step in (key, restore, install))
        assert steps.index(save) < steps.index(_recorded(jobs[shard])['pytest' if shard in _shards() else 'prepare'])
        assert not [step for step in steps if 'apt-get' in str(step.get('run', ''))]
        sequences.append([key, restore, install, save])
    assert all(sequence == sequences[0] for sequence in sequences)


def test_gmsh_libs_records_are_registered_without_verdict_lines() -> None:
    """#1112：新抄寫的兩步登記成不印判決行，不冒充治理判決。"""
    settings = tomllib.loads((ROOT / 'governance/rules/receipt-schema-complete.toml').read_text(encoding='utf-8'))
    names = set(settings['settings']['report_optional_names'])
    for shard in (*_shards(), *_collectors()):
        recorded = _recorded(_jobs()[shard])
        for name in ('gmsh_libs_key', 'gmsh_libs_install'):
            assert name in recorded
            assert name in names


def test_secrets_step_gets_only_a_proven_clean_start_and_the_whole_history() -> None:
    """#2252：起點只收耗時前置找到的「主線整跑成功」那顆；前置退回時給空值，檢查就讀全歷史。每片照舊簽出整條歷史。"""
    from governance.checks.secrets_never_committed import CLEAN_SHA_ENV

    jobs = _jobs()
    step = _recorded(jobs['shard-c'])['secrets_never_committed']
    snapshot = 'fromJSON(needs.timing-history.outputs.snapshot)'
    assert step['env'] == {CLEAN_SHA_ENV: f"${{{{ {snapshot}.timing_source == 'history' && {snapshot}.sha || '' }}}}"}
    assert 'if' not in step
    env = cast(dict[str, str], jobs['shard-c']['env'])
    assert env['AOSR_RANGE_BASE'] == '${{ github.event.pull_request.base.sha }}'
    assert env['AOSR_RANGE_HEAD'] == '${{ github.event.pull_request.head.sha }}'
    for name in ('timing-history', *_collectors(), *_shards()):
        checkout = next(step for step in _steps(jobs[name]) if str(step.get('uses', '')).startswith('actions/checkout@'))
        assert cast(dict[str, object], checkout['with'])['fetch-depth'] == 0


def test_browser_flake_nightly_uses_the_same_gmsh_libs_steps() -> None:
    """#1112：夜跑兩個 job 也不再把整串清單交給 apt，用同一把鑰匙與同一個快取目錄。"""
    from governance.status.gmsh_libs import CACHE_SUBDIR

    nightly = cast(dict[str, dict[str, object]], yaml.safe_load(
        (ROOT / '.github/workflows/browser-flake-nightly.yml').read_text(encoding='utf-8'))['jobs'])
    assert {'prepare', 'browser-flake-nightly'} <= set(nightly)
    for name, job in nightly.items():
        steps = _steps(job)
        assert not [step for step in steps if 'apt-get' in str(step.get('run', ''))]
        if name not in {'prepare', 'browser-flake-nightly'}:
            continue
        key, restore, install, save = _gmsh_sequence(steps)
        assert key['run'] == 'uv run python -m governance.status.gmsh_libs key'
        assert install['run'] == 'uv run python -m governance.status.gmsh_libs install'
        assert install['timeout-minutes'] == 5
        for step in (restore, save):
            assert step['with'] == {'path': f'${{{{ runner.temp }}}}/{CACHE_SUBDIR}', 'key': GMSH_KEY}
        assert save['if'] == GMSH_SAVE_IF


def test_twelve_explicit_shards_keep_two_required_checks() -> None:
    """十二台手寫工作（#1363 由五台加到六台，#1536 加到七台，#1439 加到九台，#2030 加到十二台）、不改合併門的兩個名字或每片三十分鐘上限。"""
    assert _shards() == [f'shard-{letter}' for letter in 'abcdefghijkl']
    jobs = _jobs()
    for shard in _shards():
        assert 'strategy' not in jobs[shard]
        assert jobs[shard]['timeout-minutes'] == 30
    assert [line for line in (ROOT / 'governance/required-status-checks.txt').read_text().splitlines() if line and not line.startswith('#')] == ['verify', 'acceptance']


def test_shards_that_run_checks_before_tests_start_with_head_start() -> None:
    """#2030：考卷之外還要跑治理檢查的片，分配時都要先帶秒數起跑（登記簿 [head_start]），沒跑的片不准帶。

    分配只看考卷秒數；shard-b 自 #1439 帶著秒數，shard-a 跑收據鏡像與三十幾支規矩檢查卻沒帶，12-20 常是最晚收尾的那片。
    秒數多少由登記簿的量法定，這一題只對「哪幾片」，不重釘數字。"""
    modules = {card.check_module for card in load_all_cards(ROOT)}
    jobs = _jobs()
    with_checks = {shard for shard in _shards()
                   if any(_runs_a_check(wrapped.child, modules) for step in _steps(jobs[shard]) for wrapped in _wrapped(step))}
    assert with_checks, '一片跑治理檢查的都沒讀到：讀法壞了，這一題就沒在考'
    head_start = dict(load_registry(ROOT / 'governance/verify-shards.toml').head_start)
    assert set(head_start) == with_checks, f'跑治理檢查的片 {sorted(with_checks)}，帶秒數起跑的片 {sorted(head_start)}'


def _upload_paths(step: dict[str, object]) -> tuple[list[Path], list[Path], list[str]]:
    """解析 upload-artifact 的 path 行：回傳納入根、排除路徑與排除原文。"""
    options = cast(dict[str, str], step['with'])
    lines = options['path'].splitlines()
    roots = [Path(line) for line in lines if not line.startswith('!')]
    exclusion_texts = [line[1:] for line in lines if line.startswith('!')]
    return roots, [Path(text) for text in exclusion_texts], exclusion_texts


def _upload_includes(path: Path, roots: list[Path], excluded: list[Path]) -> bool:
    """模擬 upload-artifact 納入／排除判定（目錄邊界以 Path.is_relative_to 為準）。"""
    return any(path.is_relative_to(root) for root in roots) and not any(
        path.is_relative_to(root) for root in excluded
    )


def test_every_shard_upload_excludes_mirror_receipts_and_keeps_receipt_paths() -> None:
    """#2071：12 片與兩份清點上傳收據片段皆排除歷史鏡像目錄，且不改 steps/ 與 shard/ 的相對路徑。"""
    jobs = _jobs()
    registry = tomllib.loads((ROOT / 'governance/verify-shards.toml').read_text(encoding='utf-8'))
    evidence = cast(dict[str, str], registry['evidence'])
    evidence_dir = Path(evidence['dir'])
    mirror_dir = Path(mirror_receipts.DEFAULT_OUT)
    mirror_samples = (
        mirror_dir / mirror_receipts.PROVENANCE_FILE,
        mirror_dir / mirror_receipts.BRANCH_DIR / '1-1.json',
    )
    expected_root = Path('governance/receipts')

    for shard in (*_shards(), *_collectors()):
        keys = ('args', 'junit', 'manifest') if shard in _shards() else ('expected', 'manifest')
        evidence_files = [evidence_dir / evidence[key] for key in keys]
        uploads = [step for step in _steps(jobs[shard])
                   if str(step.get('uses', '')).startswith('actions/upload-artifact@')]
        assert len(uploads) == 1, f'{shard} 預期恰好有 1 個 upload-artifact 步驟，實際 {len(uploads)}'
        # 整份有序比對：多一行 `!!` 反排除，或用萬用字元排除步驟收據、分片證據，都會紅；
        # 不自行重做 @actions/glob 的解析（#2073 R1 B1）。
        lines = cast(dict[str, str], uploads[0]['with'])['path'].splitlines()
        assert lines == [str(expected_root), f'!{mirror_receipts.DEFAULT_OUT}/'], (
            f'{shard} 上傳路徑必須恰好是收據根與排除鏡像兩行，實際 {lines}'
        )
        roots, excluded, exclusion_texts = _upload_paths(uploads[0])
        assert roots == [expected_root], f'{shard} 上傳根目錄必須維持 {expected_root}，實際 {roots}'
        assert Path(os.path.commonpath(roots)) == expected_root
        assert f'{mirror_receipts.DEFAULT_OUT}/' in exclusion_texts, (
            f'{shard} 必須比照收尾排除 {mirror_receipts.DEFAULT_OUT}/，實際 {exclusion_texts}'
        )
        assert mirror_dir in excluded

        for sample in mirror_samples:
            assert not _upload_includes(sample, roots, excluded), f'{shard} 仍會上傳鏡像檔 {sample}'

        step_samples = [
            Path(build_receipt.STEPS_SUBDIR) / f'{name}.json'
            for name in _recorded(jobs[shard])
        ]
        assert step_samples, f'{shard} 沒有讀到任何抄寫步驟'
        for rel in step_samples:
            source = expected_root / rel
            assert _upload_includes(source, roots, excluded), f'{shard} 誤排除片段 {source}'
            assert source.relative_to(expected_root) == rel

        for source in evidence_files:
            assert _upload_includes(source, roots, excluded), f'{shard} 誤排除證據 {source}'
            assert source.relative_to(expected_root) == evidence_dir.relative_to(expected_root) / source.name
            assert source.relative_to(expected_root) == Path('shard') / source.name


def test_plan_job_and_finalizer_both_see_the_real_range() -> None:
    """#269：算檔位的前置工作與重算的收尾都要拿得到同一段差異與整條歷史；少一個，窄檔位就全變全套或全紅。"""
    jobs = yaml.safe_load((ROOT / '.github/workflows/verify.yml').read_text())['jobs']
    for name in ('timing-history', 'verify'):
        env = jobs[name]['env']
        assert env['AOSR_RANGE_BASE'] == '${{ github.event.pull_request.base.sha }}', name
        assert env['AOSR_RANGE_HEAD'] == '${{ github.event.pull_request.head.sha }}', name
        checkout, = [step for step in jobs[name]['steps'] if str(step.get('uses', '')).startswith('actions/checkout@')]
        assert checkout['with']['fetch-depth'] == 0, name


def test_every_shard_starts_in_every_tier() -> None:
    """窄檔位不靠跳過分片省時間：分片與清點沒有工作層條件，登記簿的每一片與每份清點都照樣起跑、照樣要有包。"""
    jobs = yaml.safe_load((ROOT / '.github/workflows/verify.yml').read_text())['jobs']
    registry = load_registry(ROOT / 'governance/verify-shards.toml')
    assert registry.tiers is not None
    assert [name for name in (*registry.collectors, *registry.shards) if 'if' in jobs[name]] == []
