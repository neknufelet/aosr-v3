"""直接求解搜尋的終點：選定規格與原牆各送一次正式 04（#2208）。

搜尋算過的聲壓一概不交給 04：這裡只交方案檔，04 在另開的行程裡自己切網格、自己解每一對喇叭與座位（:func:`stage_four_arguments`
是唯一組參數的地方，沒有交頻率分片或房間預備檔的那兩格）。兩份方案用同一個用途、同一張能力表、同一個引擎提交。

順序：核結果檔由兩本帳重建得出來 → 兩份方案與它們能不能互相比的身分 → 選定規格的 04 → 原牆的 04 → 讀回兩份報告，核算的就是那兩份
方案、物理身分跟開跑時相同、每一對每一個低頻點都是 04 自己解的（:func:`aosr.gradient.formal_04.low_frequency_problem`）→ 最後才寫
``endpoint.json`` v7。中途停下沒有 ``endpoint.json``；算好的那一份留在共用夾（:class:`aosr.gradient.formal_04.FormalStore`），重跑不重算，
兩份工作指到同一個共用夾時同一份原牆也只算一次。

匯出的方案檔（``scheme-endpoint.json``）使用者可能打開來改，所以從來不蓋（#2216）：內容就是這次要的就沿用那個檔、一個位元不動；
檔不在才寫，而且只在那個名字還空著時落地；跟 ``scheme-endpoint-written.json``（最後一次匯出的摘要）一字不差、內容卻是舊的，先移開、
核過移開的真的是那一份才換新的，移開的留在旁邊（``scheme-endpoint-previous-*.json``）。其餘一律停下來請人改名保留。
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from aosr import runtime
from aosr.gradient.direct_start import FinalSchemes, final_schemes
from aosr.gradient.folder_files import (
    ENDPOINT_FILE, ENDPOINT_PHASE_FILE, EXPORTED_SCHEME_FILE, RESULT_FILE, EndpointPhase, EndpointPhaseName, require_direct,
)
from aosr.gradient.formal_04 import (
    Compute, FormalContext, FormalOutcome, FormalRunFailed, FormalStore, InjectedFem, Reuse, SearchPressure, formal_comparison_identity,
    formal_context, formal_scores, low_frequency_problem, pressure_gap, refuse_injected, run_formal,
)
from aosr.gradient.result_documents import (
    DIRECT_ENDPOINT_VERSION, DirectEndpointRecord, FormalRun, endpoint_stale_reasons, file_sha256, now_text, write_json_atomic,
)
from aosr.reporting.fem_devices import endpoint_child_env
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import Scheme

ORIGINAL_SCHEME_FILE: Final = "scheme-original.json"
CHOSEN_REPORT_FILE: Final = "stage-four-chosen.json"
ORIGINAL_REPORT_FILE: Final = "stage-four-original.json"
# 沒有指定共用夾時，算好的那一份放在搜尋資料夾裡：斷掉重試照樣沿用。
FORMAL_DIR: Final = "formal-04"
EXISTING_TEXT: Final = "這一份的終點已經算過；要重算請先把 endpoint.json 改名保留"
# 匯出的方案的收據。
EXPORT_RECEIPT_FILE: Final = "scheme-endpoint-written.json"
# 第一行是畫面上給人看的那一句，不放檔名（帶英文代號的整句會被畫面換成通用句）；檔名在第二行，留在每一步的紀錄裡。
EDITED_EXPORT_TEXT: Final = f"匯出的方案跟程式寫出的內容不同，可能被改過，沒有蓋掉它；請先把那個檔改名保留，再重試終點\n要改名的檔：{EXPORTED_SCHEME_FILE}"
# 引擎提交沒交進來時報告上寫的字；正式網頁開的都有。
UNKNOWN_COMMIT: Final = "unknown"
# 04 命令列上「低頻聲壓、房間預備由別人算好交來」的那兩格；終點一格都不准給，04 要自己算。
GIVEN_BY_OTHERS: Final = ("--fem-parts", "--room-prep")
_DEVICE_WORDS: Final[dict[str, str]] = {"cpu": "處理器", "gpu": "顯卡"}
_FORWARDED: Final = frozenset((signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
_STOP_WAIT_S: Final = 30.0

Which = Literal["chosen", "original"]
_Part = Mapping[str, object]
# 跑一份 04 的那一步：收 04 命令列的參數，回離開碼與標準錯誤的尾巴。
RunStageFour = Callable[[Sequence[str]], tuple[int, str]]


class EditedExport(FormalRunFailed, ValueError):
    """匯出的方案檔被改過、或認不出是不是程式寫的：不蓋掉它，等人改名保留。"""


class _ExportReceipt(BaseModel):
    """最後一次寫出或沿用的匯出方案整份的 SHA-256。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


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


def run_stage_four(arguments: Sequence[str], *, device: runtime.FemDevice = "cpu", gpu_index: int | None = None) -> tuple[int, str]:
    """在自己的行程群裡跑一份 04，等它結束；收到停止就先把它收掉再往外丟。

    低頻用什麼算、幾核照規定表「算終點」那一格；用顯卡時子行程只看得見那一張（``gpu_index`` 是 ``nvidia-smi -L`` 的編號）。
    一定是另一個行程：搜尋那個行程拿著整張卡，不能再登記正式 04 的顯卡分解器。"""
    _check_own_calculation(arguments)
    env = endpoint_child_env(device, gpu_index=gpu_index, jax_cache_dir=runtime.inherited_jax_cache_dir())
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


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """同一層同一個鍵寫了兩次就不認：照平常的讀法前面那一個會無聲不見。"""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("同一個鍵寫了兩次")
    return found


def _decimal(text: str) -> tuple[str, int, str, int]:
    """小數照十進位一位不捨：正負號、去掉尾零的數字、次方。``1.0`` 與 ``1e0`` 同一個，``-0.0`` 跟 ``0.0`` 不同。"""
    sign, digits, exponent = Decimal(text).as_tuple()
    kept = "".join(map(str, digits)).rstrip("0")
    return "小數", sign, kept, cast(int, exponent) + len(digits) - len(kept) if kept else 0


def _not_a_number(text: str) -> object:
    raise ValueError(f"{text} 不是 JSON 的數字")


def _exact(content: str | bytes) -> object:
    """讀成可以直接比相等的樣子，數字不轉二進位：整數與小數各帶自己的記號，``true``、``1``、``1.0`` 三個互不相等。"""
    return json.loads(content, object_pairs_hook=_once, parse_float=_decimal, parse_int=lambda text: ("整數", text),
                      parse_constant=_not_a_number)


def _same_scheme(content: bytes, scheme: Scheme) -> bool:
    """這個檔寫的就是 ``scheme``，只准差空白排版、鍵的先後與同一個小數的寫法。"""
    try:
        return _exact(content) == _exact(json.dumps(scheme.model_dump(mode="json"), allow_nan=False))
    except (ValueError, ArithmeticError, RecursionError):
        return False


def _refuse_edited_export(folder: Path, scheme: Scheme) -> bytes | None:
    """已經有匯出的方案時，內容就是這次要寫的 ``scheme``、或跟收據一字不差才放行，回那個檔現在的內容；沒有檔回空的。
    沒有收據的舊資料夾只看內容。"""
    try:
        content = (folder / EXPORTED_SCHEME_FILE).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise EditedExport(EDITED_EXPORT_TEXT) from error
    if _same_scheme(content, scheme):
        return content
    try:
        receipt = _ExportReceipt.model_validate_json((folder / EXPORT_RECEIPT_FILE).read_bytes())
    except (OSError, ValueError):
        receipt = None
    if receipt is None or receipt.sha256 != hashlib.sha256(content).hexdigest():
        raise EditedExport(EDITED_EXPORT_TEXT)
    return content


def _land(source: Path, target: Path) -> None:
    """``source`` 改叫 ``target``，只在那個名字還空著時；被別人先占走就停，``source`` 留著。"""
    try:
        os.link(source, target)
    except FileExistsError as error:
        raise EditedExport(EDITED_EXPORT_TEXT) from error
    source.unlink()


def _clear_earlier_export(folder: Path, content: bytes) -> None:
    """把程式自己寫的舊內容移開。先換名再核：移開的不是剛才核過的 ``content``（中間被人改了），就放回原位並停下。
    移開的那一份留著不刪：使用者可能還開著它，晚一點的存檔會寫進這裡。"""
    path, aside = folder / EXPORTED_SCHEME_FILE, folder / f"scheme-endpoint-previous-{uuid4().hex[:12]}.json"
    path.rename(aside)
    if aside.read_bytes() != content:
        _land(aside, path)
        raise EditedExport(EDITED_EXPORT_TEXT)
    with suppress(OSError, ValueError):  # 講不出去不影響計算
        sys.stderr.write(f"舊的匯出方案另存成 {aside.name}\n")


def _write_export(folder: Path, scheme: Scheme) -> None:
    """匯出的那一份：已經有同內容的檔就沿用，沒有才落地；收據記的是這裡認過的內容，不重讀。"""
    path, content = folder / EXPORTED_SCHEME_FILE, _refuse_edited_export(folder, scheme)
    if content is not None and not _same_scheme(content, scheme):
        _clear_earlier_export(folder, content)
        content = None
    if content is None:
        fresh = folder / f".scheme-endpoint-{uuid4().hex}.json"
        try:
            write_json_atomic(fresh, scheme)
            content = fresh.read_bytes()
            _land(fresh, path)
        finally:
            fresh.unlink(missing_ok=True)
    write_json_atomic(folder / EXPORT_RECEIPT_FILE, _ExportReceipt(sha256=hashlib.sha256(content).hexdigest()))


def _write_scheme(folder: Path, place: _Place, scheme: Scheme) -> None:
    if place.scheme_file == EXPORTED_SCHEME_FILE:
        _write_export(folder, scheme)
    else:
        write_json_atomic(folder / place.scheme_file, scheme)


def _scheme_sha256(folder: Path, place: _Place, scheme: Scheme) -> str:
    """方案檔的摘要；那個檔這時已經不是 ``scheme`` 就停，不替別的內容背書。"""
    content = (folder / place.scheme_file).read_bytes()
    if not _same_scheme(content, scheme):
        if place.scheme_file == EXPORTED_SCHEME_FILE:
            raise EditedExport(EDITED_EXPORT_TEXT)
        raise FormalRunFailed(f"{place.scheme_file} 在終點途中被改過，這一次不算數")
    return hashlib.sha256(content).hexdigest()


def _computing(folder: Path, place: _Place, found: FinalSchemes, run: RunStageFour, device: runtime.FemDevice) -> Compute:
    """在搜尋資料夾裡算這一份：寫方案檔、另開行程跑 04、讀回報告核過才交出來。"""
    def compute(scheme: Scheme, context: FormalContext) -> SchemeResult:
        project = found.project
        scheme_path, report_path = folder / place.scheme_file, folder / place.report_file
        _write_scheme(folder, place, scheme)
        given = _scheme_sha256(folder, place, scheme)
        report_path.unlink(missing_ok=True)  # 上一次沒跑完留下的那一份，不能被當成這一次的
        arguments = stage_four_arguments(scheme_path, report_path, capabilities=Path(project.capabilities_path),
                                         engine_commit=project.engine_commit)
        _check_own_calculation(arguments)
        code, said = run(arguments)
        if code != 0 or not report_path.is_file():
            raise FormalRunFailed(f"{place.scheme_file} 的正式 04 沒有算成（離開碼 {code}）：{said.strip()[-2000:]}")
        if file_sha256(scheme_path) != given:
            raise FormalRunFailed(f"{place.scheme_file} 在 04 計算途中被改過，這一次不算數")
        content = report_path.read_bytes()
        report = json.loads(content)
        if report["scheme"] != scheme.model_dump(mode="json"):
            raise FormalRunFailed(f"{place.report_file} 算的不是 {place.scheme_file} 那一份方案")
        if report["physics_identity"] != context.version.physics_identity:
            raise FormalRunFailed(f"{place.report_file} 的物理身分跟搜尋開始時不同，這一次不算數")
        if report.get("fem_device") != device:
            raise FormalRunFailed(f"{place.report_file} 的低頻不是 04 自己用{_DEVICE_WORDS[device]}算的，這一次不算數")
        pairs = [(pair.get("speaker_id"), pair.get("receiver_id"), cast(Sequence[_Part], cast(_Part, pair["report"])["points"]))
                 for pair in cast(list[_Part], report.get("pairs") or [])]
        if (problem := low_frequency_problem(pairs, scheme)) is not None:
            raise InjectedFem(f"{place.report_file} 的低頻不是 04 自己逐頻解的，是別處交進來的能量或聲壓，這一次不算數：{problem}")
        return SchemeResult.model_validate_json(content)
    return compute


def _formal(folder: Path, place: _Place, scheme: Scheme, outcome: FormalOutcome) -> FormalRun:
    """這一份 04 在終點紀錄裡的那一格；沿用共用夾那一份時把方案檔與報告檔放進這個資料夾。沒算成就丟錯。"""
    if outcome.result is None:
        raise FormalRunFailed(outcome.error or f"{place.scheme_file} 的正式 04 還沒算就停了")
    if outcome.reused:
        _write_scheme(folder, place, scheme)
        save_result(outcome.result, folder / place.report_file)
    return FormalRun(scheme_file=place.scheme_file, scheme_sha256=_scheme_sha256(folder, place, scheme), report_file=place.report_file,
                     report_sha256=file_sha256(folder / place.report_file), key=outcome.key, scores=formal_scores(outcome.result),
                     reused=outcome.reused)


def run_direct_endpoint(folder: Path, *, device: runtime.FemDevice = "cpu", gpu_index: int | None = None, store: FormalStore | None = None,
                        reuse: Reuse | None = None, search_pressure: SearchPressure | None = None,
                        run: RunStageFour | None = None) -> DirectEndpointRecord:
    """終點一次；做完才寫 ``endpoint.json``，算過就不覆寫，匯出的方案被改過也不覆寫（:class:`EditedExport`）。

    ``store`` 給好幾份工作共用（同一份原牆只算一次），沒給就放在搜尋資料夾裡。``reuse`` 讓呼叫端交出別處（04 結果頁）算好的同一份。
    ``search_pressure`` 是搜尋最後一點的複數聲壓，只拿來列差多少，不進 04。``run`` 是跑一份 04 的那一步，考卷換它。"""
    require_direct(folder)
    if (folder / ENDPOINT_FILE).exists():
        raise ValueError(EXISTING_TEXT)
    begun = time.perf_counter()
    execute = run or (lambda arguments: run_stage_four(arguments, device=device, gpu_index=gpu_index))
    try:
        _enter(folder, "export")
        found, result_sha256 = final_schemes(folder), file_sha256(folder / RESULT_FILE)
        project, result = found.project, found.result
        _refuse_edited_export(folder, found.chosen)  # 先核一次，不等 04 那一段；真的要寫的那一刻再核一次
        context = formal_context(project.purpose, capabilities_path=Path(project.capabilities_path), engine_commit=project.engine_commit,
                                 device=device)
        if context.version.physics_identity != project.physics_identity:
            raise FormalRunFailed("物理計算的程式或設定跟開跑時不同，要重新搜尋才能做終點")
        identity = formal_comparison_identity(found.chosen, found.original, context.version)
        shared = store or FormalStore(folder / FORMAL_DIR)

        def formal(which: Which) -> tuple[FormalRun, SchemeResult]:
            place, scheme = PLACES[which], found.chosen if which == "chosen" else found.original
            _enter(folder, place.phase)
            (outcome,) = run_formal((scheme,), context, compute=_computing(folder, place, found, execute, device), store=shared,
                                    reuse=reuse).values()
            record = _formal(folder, place, scheme, outcome)
            assert outcome.result is not None
            return record, outcome.result

        (chosen, solved), (original, _) = formal("chosen"), formal("original")
        record = DirectEndpointRecord(
            format_version=DIRECT_ENDPOINT_VERSION, solver="direct", gradient_id=project.gradient_id,
            result_ledger_sha256=result.ledger_sha256, result_template_ledger_sha256=result.template_ledger_sha256,
            result_sha256=result_sha256, chosen=chosen, original=original, finished_at=now_text(), engine_commit=project.engine_commit,
            device=device, comparison=identity, search_total=result.value,
            pressure_gap=None if search_pressure is None else pressure_gap(search_pressure, refuse_injected(solved)),
            exported_scheme=chosen.scheme_file, exported_scheme_sha256=chosen.scheme_sha256, seconds=time.perf_counter() - begun)
        if stale := endpoint_stale_reasons(folder, project.gradient_id, record):
            raise FormalRunFailed(f"算終點的途中檔案被換過，這一次不算數：{'、'.join(stale)}")
        write_json_atomic(folder / ENDPOINT_FILE, record)
        return record
    finally:
        (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)
