"""必要檢查的名稱、觸發與步驟條件；判準由 ci-jobs 卡傳入。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import cast

from governance.exit_codes import ToolBroken
from governance.loader import setting_text
from governance.checks.ci_command_segments import (
    SEGMENT_SEP_RE, _command_lines, _command_text, _is_wrapped, _split_outside_quotes,
)

FINALIZER_KEY = "finalizer_jobs"
FINALIZER_FIELDS = ("registry", "job_if", "step_if", "verdict_env_name", "verdict_env_value", "verdict_run")
PREPARATION_FIELDS = ('preparation_job', 'preparation_run', 'preparation_output')


@dataclass(frozen=True)
class Finalizer:
    """卡的整串設定與登記簿的分片、清點工作集合；沒有內建判準值。"""
    settings: dict[str, str]
    shards: frozenset[str]
    collectors: frozenset[str] = frozenset()

    @property
    def upstream(self) -> frozenset[str]:
        """收尾要等、要核、跟收尾一樣受保護的全部工作。"""
        return self.shards | self.collectors


def finalizer_entries(settings: dict[str, object]) -> dict[str, dict[str, str]]:
    """設定形狀已在主檔驗證，這裡只供型別與共用取值。"""
    return cast(dict[str, dict[str, str]], settings[FINALIZER_KEY])


def finalizer_registry_paths(settings: dict[str, object]) -> list[str]:
    """掃描面列舉使用卡的路徑，空登記不多讀任何檔。"""
    return sorted({entry["registry"] for entry in finalizer_entries(settings).values()})


def read_finalizers(scan_root: Path, files: list[Path], settings: dict[str, object]) -> dict[str, Finalizer]:
    """本步只讀 shards 與 collectors；不存在、不可讀、不可解或形狀不對均回 2。

    collectors（獨立清點工作，#2264）沒寫就是沒有：真登記簿少了它，工作流程裡的清點工作會變成未登記的工作而紅，
    分片工具與收尾也都讀不開登記簿。
    """
    finalizers: dict[str, Finalizer] = {}
    for job_id, entry in finalizer_entries(settings).items():
        rel = entry["registry"]
        path = scan_root / rel
        if path not in files:
            raise ToolBroken(f"收尾 {job_id!r} 的登記簿 {rel} 不在掃描檔案裡")
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ToolBroken(f"收尾 {job_id!r} 的登記簿 {rel} 讀不開：{exc}") from exc
        shards = data.get("shards")
        if not isinstance(shards, list) or not shards or not all(isinstance(s, str) and s.strip() for s in shards):
            raise ToolBroken(f"登記簿 {rel} 的 shards 必須是非空的分片 id 清單")
        if len(set(shards)) != len(shards) or set(shards).intersection(finalizer_entries(settings)):
            raise ToolBroken(f"登記簿 {rel} 的 shards 不准重複或包含收尾 id")
        collectors = data.get("collectors", [])
        if not isinstance(collectors, list) or not all(isinstance(c, str) and c.strip() for c in collectors):
            raise ToolBroken(f"登記簿 {rel} 的 collectors 必須是清點工作 id 清單")
        if len(set(collectors)) != len(collectors) or set(collectors).intersection([*shards, *finalizer_entries(settings)]):
            raise ToolBroken(f"登記簿 {rel} 的 collectors 不准重複，也不准跟分片或收尾同名")
        finalizers[job_id] = Finalizer(entry, frozenset(shards), frozenset(collectors))
    return finalizers


def _needs_match(job: dict[str, object], finalizer: Finalizer) -> bool:
    """只接受字面 id 或字面 id 清單，不把運算式當依賴集合。"""
    needs = job.get("needs")
    if isinstance(needs, str):
        return frozenset({needs}) == finalizer.upstream
    return isinstance(needs, list) and all(isinstance(n, str) for n in needs) and frozenset(needs) == finalizer.upstream


def job_identity_problems(
    where: str, job_id: str, job: dict[str, object], required: frozenset[str], finalizer: Finalizer | None = None,
    *, preparation: str | None = None,
) -> list[str]:
    """GitHub 以 job name（未寫才用 id）比必要檢查名。"""
    raw_name = job.get("name")
    actual = raw_name if isinstance(raw_name, str) else job_id
    bad: list[str] = []
    if job_id in required and "name" in job and raw_name != job_id:
        bad.append(f"{where} 是必要檢查，name: {raw_name!r} 與 job id {job_id!r} 不同——GitHub 按 name 比必要檢查")
    if actual in required and job_id != actual:
        bad.append(f"{where} 的 name: {actual!r} 冒用必要檢查名，跳過的冒名 job 也會回報 Success")
    needs = job.get('needs')
    if preparation is not None and needs not in (preparation, [preparation]):
        bad.append(f'{where} 的耗時前置 needs 必須恰好是 {preparation!r}')
    if job_id in required and "needs" in job and finalizer is None and preparation is None:
        bad.append(f"{where} 是必要檢查卻有 needs:——前置 job 被跳過會連帶跳過它並回報 Success")
    if finalizer is not None and not _needs_match(job, finalizer):
        bad.append(f"{where} 的收尾 needs 集合必須等於登記簿的分片加清點工作 {sorted(finalizer.upstream)}")
    if finalizer is not None and job.get("if") != finalizer.settings["job_if"]:
        bad.append(f"{where} 的收尾 job 層 if 必須整串等於卡上登記的 {finalizer.settings['job_if']!r}，缺席也紅")
    if isinstance(raw_name, str) and "${{" in raw_name:
        # 運算式的值要到雲端才算得出來，這裡判不出它會不會等於必要檢查名，一律不准。
        bad.append(f"{where} 的 name: {raw_name!r} 是運算式——算出來可能冒用必要檢查名，這裡判不出，不准")
    if job_id in required and "strategy" in job:
        bad.append(f"{where} 是必要檢查卻有 strategy:——matrix 會把檢查名改成帶括號的另一個名字，必要檢查就對不上它")
    return bad


def _is_condition(value: object) -> bool:
    """``if:`` 後面真的有寫東西；空白、``null`` 對 GitHub 等於沒寫，每一跑都會做。"""
    return isinstance(value, str) and bool(value.strip())


def step_if_problems(
    where: str, job_id: str, label: str, step: dict[str, object], allowed: object, finalizer: Finalizer | None = None,
) -> list[str]:
    """必要工作只有卡上指名的步驟與 if 值可帶條件；指名了的步驟也不准把條件整行拿掉（#2252）。"""
    if finalizer is not None:
        return []
    if "if" not in step:
        registered = allowed.get(job_id) if isinstance(allowed, dict) else None
        if isinstance(registered, dict) and label in registered:
            return [f"{where} 在卡上登記了條件卻沒寫 if——登記的是 {registered[label]!r}，拿掉就變成每一跑都做"]
        return []
    if not isinstance(allowed, dict):
        raise ToolBroken("allowed_required_step_ifs 不是表")
    per_job = allowed.get(job_id)
    if not isinstance(per_job, dict):
        raise ToolBroken(f"必要 job {job_id!r} 沒在 allowed_required_step_ifs 登記")
    condition = step["if"]
    if _is_condition(condition) and per_job.get(label) == condition:
        return []
    return [f"{where} 是必要檢查的步驟，if: {step['if']!r} 沒在卡上按 job 與步驟名登記——步驟可被跳過"]


def cache_write_problems(where: str, step: dict[str, object]) -> list[str]:
    """受保護工作寫雲端快取一定要有條件，而且讀跟寫要拆成兩步（#2252）。

    合在一起的 ``actions/cache`` 在工作收尾才自動寫，步驟條件分不出「可以讀」跟「可以寫」；
    沒有條件的 ``actions/cache/save`` 則是每個合併請求都寫。條件的值對不對由 step_if_problems 比。
    GitHub 不分 action 名的大小寫，執行器找動作時也會丟掉多餘的斜線，這裡照同一套讀法；``actions/cache`` 底下只認得
    ``restore`` 與 ``save``，其他寫法（含 ``..``）認不出會不會寫，有沒有條件都紅。
    """
    uses = step.get("uses")
    if not isinstance(uses, str):
        return []
    path = uses.strip().lower().partition("@")[0].replace("\\", "/")
    folders = [part for part in path.split("/") if part not in ("", ".")]
    if folders[:2] != ["actions", "cache"] or folders[2:] == ["restore"] or uses.strip().startswith("."):
        return []
    if folders[2:] != ["save"]:
        return [f"{where} 用了讀寫合在一起的 actions/cache（或認不出的寫法）——收尾會自動寫快取，條件管不住誰能寫；要拆成 restore 與 save"]
    if not _is_condition(step.get("if")):
        return [f"{where} 存雲端快取卻沒有 if——任何合併請求都會寫快取，要寫明條件並在卡上登記"]
    return []


def required_trigger_problems(
    rel: str, data: dict[str, object], jobs: dict[str, object],
    required: frozenset[str], settings: dict[str, object],
) -> list[str]:
    """必要 job 的 pull_request 事件必須明寫 types 且不得過濾。"""
    registered = settings["required_pull_request_events"]
    filters = settings["forbidden_pull_request_filters"]
    if not isinstance(registered, dict) or not isinstance(filters, list):
        raise ToolBroken("必要檢查的事件設定不是表與名單")
    present = sorted(required.intersection(jobs))
    for job in present:
        if job not in registered:
            raise ToolBroken(f"{rel} 的必要 job {job!r} 沒在卡的 required_pull_request_events 登記")
    raw_data = cast(Mapping[object, object], data)
    triggers = raw_data.get("on", raw_data.get(True))
    if not isinstance(triggers, dict):
        return [f"{rel} 的必要檢查所在 workflow 的 on 要寫成表、pull_request 要明寫 types"] if present else []
    pull = triggers.get("pull_request")
    bad: list[str] = []
    for job in present:
        if not isinstance(pull, dict):
            bad.append(f"{rel} 的必要 job {job!r}：on 要寫成表、pull_request 要明寫 types")
            continue
        for key in filters:
            if isinstance(key, str) and key in pull:
                bad.append(f"{rel} 的必要 job {job!r} 有 on.pull_request.{key} 過濾，檢查會停在 Pending")
        types = pull.get("types")
        if not isinstance(types, list) or not all(isinstance(item, str) for item in types):
            bad.append(f"{rel} 的必要 job {job!r}：pull_request 要明寫 types")
            continue
        expected = registered[job]
        if not isinstance(expected, list):
            raise ToolBroken(f"required_pull_request_events.{job} 不是事件名單")
        missing = [item for item in expected if item not in types]
        if missing:
            bad.append(f"{rel} 的必要 job {job!r} 少了 pull_request.types 事件 {missing}")
    return bad


def protected_ids_unique(
    workflows: list[tuple[str, dict[str, object], dict[str, object]]], protected: frozenset[str],
) -> list[str]:
    """每個受保護 id 在全部 workflow 恰好一份，缺席與重複均紅。"""
    bad: list[str] = []
    for job_id in sorted(protected):
        locations = [rel for rel, _, jobs in workflows if job_id in jobs]
        if len(locations) != 1:
            bad.append(f"受保護 id {job_id!r} 在全部 workflow 必須恰好出現一次，實際所在：{locations}")
    return bad


def _wrapped_step(step: dict[str, object], wrapper: str) -> bool:
    """沿用⑤切段器，只認真的命令開頭；註解與引號都不能冒充。"""
    body = step.get("run")
    if not isinstance(body, str):
        return False
    return any(
        _is_wrapped(command, wrapper)
        for line in _command_lines(body)
        for command in _split_outside_quotes(_command_text(line), SEGMENT_SEP_RE)
    )


def finalizer_problems(
    rel: str, jobs: dict[str, object], finalizers: dict[str, Finalizer], settings: dict[str, object],
) -> list[str]:
    """登記只豁免 needs 與條件的禁令；整串、判決環境與工作集合仍嚴格守住。"""
    bad: list[str] = []
    for job_id, finalizer in finalizers.items():
        job = jobs.get(job_id)
        if not isinstance(job, dict):
            continue  # 缺席由唯一性判；非表由主檔回 2。
        where = f"{rel} 的收尾 job {job_id!r}"
        entry = finalizer.settings
        preparation = entry.get('preparation_job')
        allowed = finalizer.upstream | {job_id} | ({preparation} if preparation else set())
        if set(jobs) != allowed:
            bad.append(f"{where} 所在 workflow 只准有收尾和分片、清點與耗時前置，實際工作：{sorted(jobs)}")
        if preparation:
            bad.extend(preparation_problems(jobs, finalizer, settings))
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue
        wrapped: list[dict[str, object]] = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            if step.get("if") != entry["step_if"]:
                bad.append(f"{where} 第 {index} 步的步驟 if 必須整串等於卡上登記的 {entry['step_if']!r}")
            if _wrapped_step(step, setting_text(settings, "wrapper_command")):
                wrapped.append(step)
        if len(wrapped) != 1:
            bad.append(f"{where} 必須恰好一步包抄寫員，作為判決步驟")
        else:
            run = wrapped[0].get("run")
            if not isinstance(run, str) or run.strip() != entry["verdict_run"]:
                # 整串比，不靠切段器數段：同一步再串一段（`水管 || 判決`、`判決 & 水管`），
                # 判決就可能沒跑、或它的紅被後一段洗成綠；切段器的引號、註解、`&` 判讀都有縫。
                bad.append(f"{where} 的判決步驟 run 必須整串等於卡上登記的 verdict_run")
            env = wrapped[0].get("env")
            if not isinstance(env, dict) or env.get(entry["verdict_env_name"]) != entry["verdict_env_value"]:
                bad.append(f"{where} 的判決 env.{entry['verdict_env_name']} 必須整串等於 {entry['verdict_env_value']!r}")
    return bad


def preparation_problems(jobs: Mapping[str, object], finalizer: Finalizer, settings: dict[str, object]) -> list[str]:
    """快照只准一份完整命令與輸出；各片只讀同一輸出，不准自行決定退回。"""
    entry = finalizer.settings
    name = entry['preparation_job']
    job = jobs.get(name)
    if not isinstance(job, dict) or not isinstance(job.get('steps'), list):
        return [f'耗時前置 {name} 缺工作或步驟']
    wrapped = [step for step in job['steps'] if isinstance(step, dict)
               and _wrapped_step(step, setting_text(settings, 'wrapper_command'))]
    if len(wrapped) != 1 or wrapped[0].get('run') != entry['preparation_run'] or wrapped[0].get('id') != 'history':
        return [f'耗時前置 {name} 必須恰好執行登記的完整快照命令']
    bad = []
    if job.get('outputs') != {'snapshot': '${{ steps.history.outputs.snapshot }}'}:
        bad.append(f'耗時前置 {name} 輸出不是同一份快照')
    for shard in sorted(finalizer.shards):
        part = jobs.get(shard)
        steps = part.get('steps') if isinstance(part, dict) else None
        readers = [step for step in steps if isinstance(step, dict) and isinstance(step.get('env'), dict)
                   and step['env'].get('AOSR_TIMING_SNAPSHOT') == entry['preparation_output']] if isinstance(steps, list) else []
        body = readers[0].get('run') if len(readers) == 1 else None
        expected = setting_text(settings, 'prepare_run').replace('{shard}', shard)
        if not isinstance(body, str) or body.strip() != expected:
            bad.append(f'片 {shard} 必須由準備步驟讀同一份耗時前置快照；run（完整命令）須整串符合 prepare_run（準備樣板），認不出就紅')
    return bad


def upload_overwrite_problems(rel: str, jobs: dict[str, object], protected: frozenset[str]) -> list[str]:
    """受保護工作上傳不准覆蓋已有證據；只有未寫與布林 false 放行。
    動作把輸入當字串讀，``'true'``、``TRUE`` 與運算式一樣會開覆蓋，認不出的值一律紅；
    輸入鍵也不分大小寫（``Overwrite:`` 一樣是那個輸入）。
    """
    bad: list[str] = []
    for job_id in sorted(protected.intersection(jobs)):
        job = jobs[job_id]
        if not isinstance(job, dict) or not isinstance(job.get("steps"), list):
            continue
        for index, step in enumerate(job["steps"], start=1):
            if not isinstance(step, dict):
                continue
            uses, options = step.get("uses"), step.get("with")
            if isinstance(uses, str) and uses.lower().startswith("actions/upload-artifact") and isinstance(options, dict):
                for key, value in options.items():
                    if str(key).lower() == "overwrite" and value is not False:
                        bad.append(f"{rel} 的受保護 job {job_id!r} 第 {index} 步的 {key}: {value!r} "
                                   "不是 false——證據不准被覆蓋")
    return bad
