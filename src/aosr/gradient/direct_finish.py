"""直接求解搜尋的終點：選定規格與原牆各送一次正式 04（#2208 M1）。

骨架，限公開合成小房各向同性範例，待波 2 C2 擴充與 3 級審查。

搜尋算過的聲壓一概不交給 04：這裡只交方案檔，04 在另開的行程裡自己切網格、自己解每一對喇叭與座位（:func:`stage_four_arguments`
是唯一組參數的地方，沒有交頻率分片或房間預備檔的那兩格）。兩份方案用同一個用途、同一張能力表、同一個引擎提交。

順序：核結果檔由兩本帳重建得出來 → 寫兩份方案 → 04 算選定規格 → 04 算原牆 → 讀回兩份報告，核算的就是那兩份方案、物理身分
跟開跑時相同、低頻每一頻都是 04 自己解的 → 最後才寫 ``endpoint.json`` v7。中途停下沒有 ``endpoint.json``，重跑整段重算。
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast

from aosr import runtime
from aosr.config.compute_devices import allowed_cpu_cores, stage_cpu_cores
from aosr.gradient.direct_start import FinalSchemes, final_schemes
from aosr.gradient.folder_files import (
    ENDPOINT_FILE, ENDPOINT_PHASE_FILE, EXPORTED_SCHEME_FILE, RESULT_FILE, EndpointPhase, EndpointPhaseName, require_direct,
)
from aosr.gradient.result_documents import (
    DIRECT_ENDPOINT_VERSION, DirectEndpointRecord, FormalRun, file_sha256, now_text, write_json_atomic,
)

ORIGINAL_SCHEME_FILE: Final = "scheme-original.json"
CHOSEN_REPORT_FILE: Final = "stage-four-chosen.json"
ORIGINAL_REPORT_FILE: Final = "stage-four-original.json"
EXISTING_TEXT: Final = "這一份的終點已經算過；要重算請先把 endpoint.json 改名保留"
# 引擎提交沒交進來時報告上寫的字；正式網頁開的都有。
UNKNOWN_COMMIT: Final = "unknown"
# 04 命令列上「低頻聲壓、房間預備由別人算好交來」的那兩格；終點一格都不准給，04 要自己算。
GIVEN_BY_OTHERS: Final = ("--fem-parts", "--room-prep")
_FORWARDED: Final = frozenset((signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
_STOP_WAIT_S: Final = 30.0

Which = Literal["chosen", "original"]
_Part = dict[str, object]
# 跑一份 04 的那一步：收 04 命令列的參數，回離開碼與標準錯誤的尾巴。
RunStageFour = Callable[[Sequence[str]], tuple[int, str]]


class FormalRunFailed(RuntimeError):
    """正式 04 沒有算成；訊息帶它印的原因。"""


class _Place(NamedTuple):
    """一份 04 用的方案檔、報告檔與畫面上那一段的名字。"""

    scheme_file: str
    report_file: str
    phase: EndpointPhaseName


PLACES: Final[dict[Which, _Place]] = {
    "chosen": _Place(EXPORTED_SCHEME_FILE, CHOSEN_REPORT_FILE, "endpoint"),
    "original": _Place(ORIGINAL_SCHEME_FILE, ORIGINAL_REPORT_FILE, "baseline")}


def stage_four_arguments(scheme: Path, report: Path, *, capabilities: Path, engine_commit: str | None) -> tuple[str, ...]:
    """跑一份正式 04 的參數：只交方案、能力表與提交，其餘由 04 自己算。"""
    return ("run", str(scheme), "--out", str(report), "--capabilities", str(capabilities), "--engine-commit", engine_commit or UNKNOWN_COMMIT)


def run_stage_four(arguments: Sequence[str]) -> tuple[int, str]:
    """在自己的行程群裡跑一份 04，等它結束；收到停止就先把它收掉再往外丟。低頻照規定表用幾核處理器。"""
    _check_own_calculation(arguments)
    cores = min(allowed_cpu_cores(), stage_cpu_cores("endpoint"))
    env = runtime.child_process_env(threads=1, fem=runtime.FemCompute("cpu", cores), jax_cache_dir=runtime.inherited_jax_cache_dir())
    process: subprocess.Popen[str] | None = None
    try:
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, _FORWARDED)
        try:
            process = subprocess.Popen([sys.executable, "-m", "aosr.reporting.scheme_cli", *arguments], env=env, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                       encoding="utf-8", errors="replace")
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        _, said = process.communicate()
        return process.returncode, said
    except KeyboardInterrupt:
        if process is not None:
            _stop(process)
        raise


def _check_own_calculation(arguments: Sequence[str]) -> None:
    """04 要自己切網格、自己解每一頻；命令列夾帶搜尋或別處算好的聲壓就不跑。"""
    if given := [item for item in arguments if item.split("=", 1)[0] in GIVEN_BY_OTHERS]:
        raise FormalRunFailed(f"正式 04 要自己算，命令列不准夾帶別處算好的結果：{'、'.join(given)}")


def _stop(process: subprocess.Popen[str]) -> None:
    process.terminate()
    try:
        process.wait(timeout=_STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _enter(folder: Path, phase: EndpointPhaseName) -> None:
    write_json_atomic(folder / ENDPOINT_PHASE_FILE, EndpointPhase(phase=phase, started_at=now_text()))


def _solved_here(report: Mapping[str, object]) -> bool:
    """每一對、每一個低頻點都帶複數聲壓才是 04 自己解的；別處交進來的只有能量，沒有複數聲壓。"""
    points = [point for pair in cast(list[_Part], report.get("pairs") or [])
              for point in cast(list[_Part], cast(_Part, pair["report"])["points"]) if point.get("fem_energy") is not None]
    return bool(points) and all(point.get(name) is not None for point in points for name in ("fem_pressure_real", "fem_pressure_imag"))


def _formal(folder: Path, which: Which, found: FinalSchemes, run: RunStageFour) -> FormalRun:
    """算一份 04，讀回報告核過才算數。"""
    place, project = PLACES[which], found.project
    scheme_path, report_path = folder / place.scheme_file, folder / place.report_file
    scheme = found.chosen if which == "chosen" else found.original
    _enter(folder, place.phase)
    write_json_atomic(scheme_path, scheme)
    given = file_sha256(scheme_path)
    report_path.unlink(missing_ok=True)  # 上一次沒跑完留下的那一份，不能被當成這一次的
    arguments = stage_four_arguments(scheme_path, report_path, capabilities=Path(project.capabilities_path), engine_commit=project.engine_commit)
    _check_own_calculation(arguments)
    code, said = run(arguments)
    if code != 0 or not report_path.is_file():
        raise FormalRunFailed(f"{place.scheme_file} 的正式 04 沒有算成（離開碼 {code}）：{said.strip()[-2000:]}")
    if file_sha256(scheme_path) != given:
        raise FormalRunFailed(f"{place.scheme_file} 在 04 計算途中被改過，這一次不算數")
    report = json.loads(report_path.read_bytes())
    if report["scheme"] != scheme.model_dump(mode="json"):
        raise FormalRunFailed(f"{place.report_file} 算的不是 {place.scheme_file} 那一份方案")
    if report["physics_identity"] != project.physics_identity:
        raise FormalRunFailed(f"{place.report_file} 的物理身分跟搜尋開始時不同，這一次不算數")
    if report.get("fem_device") != "cpu":
        raise FormalRunFailed(f"{place.report_file} 的低頻不是 04 自己用處理器算的，這一次不算數")
    if not _solved_here(report):
        raise FormalRunFailed(f"{place.report_file} 的低頻沒有逐頻的複數聲壓，是別處交進來的能量，這一次不算數")
    return FormalRun(scheme_file=place.scheme_file, scheme_sha256=given, report_file=place.report_file, report_sha256=file_sha256(report_path))


def run_endpoint(folder: Path, *, run: RunStageFour = run_stage_four) -> DirectEndpointRecord:
    """終點一次；做完才寫 ``endpoint.json``，算過就不覆寫。``run`` 是跑一份 04 的那一步。"""
    require_direct(folder)
    if (folder / ENDPOINT_FILE).exists():
        raise ValueError(EXISTING_TEXT)
    try:
        _enter(folder, "export")
        found = final_schemes(folder)
        chosen, original = _formal(folder, "chosen", found, run), _formal(folder, "original", found, run)
        result = found.result
        record = DirectEndpointRecord(
            format_version=DIRECT_ENDPOINT_VERSION, solver="direct", gradient_id=found.project.gradient_id,
            result_ledger_sha256=result.ledger_sha256, result_template_ledger_sha256=result.template_ledger_sha256,
            result_sha256=file_sha256(folder / RESULT_FILE), chosen=chosen, original=original, finished_at=now_text(),
            engine_commit=found.project.engine_commit)
        write_json_atomic(folder / ENDPOINT_FILE, record)
        return record
    finally:
        (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)
