"""第三階段停在半路的那一次，還接不接得起來（#2132）：命令列接續一定會拒收的，網頁先講原因、不給「接著跑」。

拒收的規矩只住命令列（``aosr.gradient.cli`` 的接續與 ``aosr.gradient.run.check_inputs``），這裡一條都不改，只讀檔先看出來。
讀得到、而且確定不同（或那個檔不見了）才說接不起來；紀錄缺格、讀不懂、一時讀不到的都不猜，照舊給接續，由命令列自己核。

先看得出來的：物理身分、計算程式指紋（設定檔、構造預設、評分目標都在套件裡，改了指紋就變）、舊版沒記全、方案快照、材料快照、
替身摘要、替身的驗證收據。看不出來的（要載入替身或 JAX：替身閘門、訓練涵蓋、搜尋身分重算、帳本矛盾，還有放在套件外的設定檔）等命令列拒收過一次
（:func:`_refused_before`），之後就不再給同一顆。先看得出來的那幾種不照舊紀錄擋：以現在的檔案為準，程式或檔案換回來了就又接得起來。

物理身分不能只用網頁啟動時那一份（``aosr.gui.__main__``）：接續那一刻命令列量的是磁碟上現在的程式，網頁開著時主線更新過、
還沒重開，兩份就不同，照舊的那份會說接得起來、按了照樣被拒。所以量磁碟上現在的，但程式檔的大小與修改時間沒變就沿用上一次的
（:func:`program_now`）；啟動時量過，同一個行程裡再量也只剩八十毫秒左右。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sysconfig
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.gradient.folder_files import LEDGER_FILE, PROJECT_FILE, TEMPLATES_FILE
from aosr.gradient.surrogate_retired import located_surrogate
from aosr.gui.gradient_completion import folder_snapshot
from aosr.gui.gradient_records import GradientJob
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs

_LOG = logging.getLogger(__name__)
RESUMABLE_STATES: Final = frozenset(("stopped", "interrupted", "failed"))
_TAIL: Final = "這一次接不下去，要另開一次"
PROGRAM_TEXT: Final = f"程式更新過，{_TAIL}"
OLD_TEXT: Final = f"當時的舊版程式沒有記全，{_TAIL}"
INPUT_TEXT: Final = f"當時留下的房間或材料檔變了，{_TAIL}"
SURROGATE_TEXT: Final = f"先準備的資料重做過，{_TAIL}"
REFUSED_TEXT: Final = f"上次按「接著跑」時核對沒過，{_TAIL}"
CAN_RESUME_TAIL: Final = "，可以接續"

# 命令列與工作行程印的「…失敗：<例外名>：<原因>」。只收「輸入核不過」這一類；記憶體不足、顯卡用不了、資料夾有人拿著不在裡面。
# ``MaterialsRefused`` 也不在：接續用的材料全從那份快照與套件裡的預設重建，開跑時核過了，會變的只有這兩樣，下面照現況看得出來；
# 例外是設定檔放在套件外的那種（服務另給了 ``--settings``），改了看不出來，照算（:func:`_refused_before`）。
_FAILED_LINE: Final = re.compile(r"^梯度搜尋(?:接續)?失敗：([A-Za-z_][\w.]*)：(.*)$", re.MULTILINE)
REFUSALS: Final = frozenset((
    "ValueError", "ValidationError", "JSONDecodeError", "FileNotFoundError", "ReducedModelNotValidated", "SurrogateNotTrainedOn",
    "FixedCandidateInaccurate", "SurrogateScoringChanged", "TieRefused", "TieBroken", "SchemeValidationError",
    "ReportInputError", "FieldValueError"))
# 這幾句拒收的是上面先看得出來的東西：照現在的檔案判，不算「看不出來、拒收過一次」。字改了就當看不出來的那一種，寧可多擋。
SEEN_LIVE: Final = ("評分程式跟開始時不同", "（scheme_sha256 變了）", "（manifest 摘要變了）", "替身的驗證收據跟開始時不同",
                          "跟開跑時不同（SHA-256 變了）")
# 指定的那張卡一時數不到（``gpu_cards.card_problem``）也是 ValueError，但那不是核對沒過。
_CARD_WORDS: Final = ("數不出這台有幾張顯卡", "這台只有 ")

_LOOK_AGAIN_S: Final = 2.0  # 同一次清單裡的每一筆共用一次「程式檔變了沒」（隨手定的，比輪詢的 5 秒短）
_clock = time.monotonic
Stamp = tuple[tuple[str, int, int], ...]


class Program(NamedTuple):
    """磁碟上現在這一份程式的物理身分與計算程式指紋。"""

    physics: str
    fingerprint: str


class _Seen(NamedTuple):
    at: float
    files: Stamp
    program: Program | None


_WEIGHING: Final = threading.Lock()
_SEEN: dict[Path, _Seen] = {}


def _program_files() -> Stamp:
    """套件裡會進指紋的每個檔（網頁這一層不算）與套件安裝資料夾的大小、修改時間：四百個檔一毫秒多。"""
    root = config_path("capabilities.toml").parents[2]
    found: list[tuple[str, int, int]] = []
    pending = [str(root)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir():
                    if entry.name != "__pycache__" and entry.path != str(root / "gui"):
                        pending.append(entry.path)
                else:
                    info = entry.stat()
                    found.append((entry.path, info.st_mtime_ns, info.st_size))
    contracts = default_precision_contracts_path()  # 住在套件外，兩樣指紋都收
    installed = Path(sysconfig.get_paths()["purelib"]).stat()  # 換過套件版本：這個資料夾會增減子資料夾
    others = (("contracts", contracts.stat()), ("packages", installed))
    return (*sorted(found), *((name, info.st_mtime_ns, info.st_size) for name, info in others))


def program_now(capabilities: Path) -> Program | None:
    """現在開一個命令列會量到的那兩樣；量不出來是 None（不猜）。程式檔沒變就不重量。"""
    with _WEIGHING:
        seen = _SEEN.get(capabilities)
        if seen is not None and _clock() - seen.at < _LOOK_AGAIN_S:
            return seen.program
        try:
            table = capabilities.stat()
            files = (*_program_files(), (str(capabilities), table.st_mtime_ns, table.st_size))
            if seen is None or seen.files != files:
                program: Program | None = Program(
                    physics_identity(capabilities=load_capabilities(capabilities),
                                     directivity=load_directivity_defaults(config_path("directivity_defaults.toml"))),
                    calculation_fingerprint(capabilities_path=capabilities))
            else:
                program = seen.program
        except (OSError, ValueError):  # 多半是程式正在更新、讀到一半；下一次再量
            _LOG.warning("現在這一份程式的身分量不出來", exc_info=True)
            return None
        _SEEN[capabilities] = _Seen(_clock(), files, program)
        return program


def _document(path: Path) -> dict[str, object]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _changed(path: object, digest: object) -> bool:
    """這個檔跟當時記的確定不同，或不見了；沒記、一時讀不到都不算。"""
    if not isinstance(path, (str, Path)) or not isinstance(digest, str):
        return False
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _surrogate_changed(project: dict[str, object]) -> bool:
    """替身或它的驗證收據換過。重建時搬走的舊替身照命令列同一支找回來，找得到就不算換過。"""
    recorded, digest = project.get("surrogate_path"), project.get("surrogate_manifest_sha256")
    if not isinstance(recorded, str) or not isinstance(digest, str):
        return False
    surrogate = located_surrogate(Path(recorded), digest)
    if not manifest_path(surrogate).exists():
        return True
    found = _document(manifest_path(surrogate)).get("manifest_sha256")
    return isinstance(found, str) and (found != digest or _changed(receipt_path(surrogate), project.get("receipt_sha256")))


def _program_reason(project: dict[str, object]) -> str | None:
    physics, table = project.get("physics_identity"), project.get("capabilities_path")
    if not isinstance(physics, str) or not isinstance(table, str):
        return None
    fingerprint = project.get("program_fingerprint")
    now = program_now(Path(table))
    if now is not None and (physics != now.physics or (isinstance(fingerprint, str) and fingerprint != now.fingerprint)):
        return PROGRAM_TEXT
    return OLD_TEXT if fingerprint is None or project.get("template_settings_fingerprint") is None else None


def _refused_before(jobs: GradientJobs, job: GradientJob, folder: Path, project: dict[str, object]) -> bool:
    """最後一步是接續、而且命令列核對沒過就停了，原因又是這裡看不出來的：帳本從那一步起沒動過（核過了才會寫），輸出是核對類的錯。"""
    step = job.steps[-1]
    record = jobs._exit(job.job_id, len(job.steps) - 1)
    if step.kind != "resume" or record is None or record.exit_code != 1:
        return False
    for name in (LEDGER_FILE, TEMPLATES_FILE):
        try:
            if (folder / name).stat().st_mtime >= step.launched_at:
                return False
        except FileNotFoundError:
            continue
        except OSError:
            return False
    settings = project.get("settings_path")
    outside = isinstance(settings, str) and Path(settings).resolve() != config_path("material_gradient.toml").resolve()
    kinds = REFUSALS | {"MaterialsRefused"} if outside else REFUSALS
    return any(kind.rpartition(".")[2] in kinds and not text.startswith(_CARD_WORDS) and not any(words in text for words in SEEN_LIVE)
               for kind, text in _FAILED_LINE.findall(jobs._last_log(job)))


def dead_end(jobs: GradientJobs, job: GradientJob, state: str, folder: Path | None) -> str | None:
    """停在半路的這一次注定接不起來的原因，一句人話；接得起來、說不準、或本來就不是停在半路的都是 None。"""
    if folder is None or state not in RESUMABLE_STATES or not job.steps:
        return None
    if jobs._completion.check(folder_snapshot(folder, endpoint=False), probe=False).unavailable:
        return None  # 說不定其實跑完了，等核出來再講
    project = _document(folder / PROJECT_FILE)
    program = _program_reason(project)
    if program is not None:
        return program
    if any(_changed(project.get(path), project.get(digest)) for path, digest in (
            ("scheme_path", "scheme_sha256"), ("materials_path", "materials_sha256"))):
        return INPUT_TEXT
    if _surrogate_changed(project):
        return SURROGATE_TEXT
    return REFUSED_TEXT if _refused_before(jobs, job, folder, project) else None


def dead_text(text: str, reason: str) -> str:
    """狀態那一句：拿掉「可以接續」，接上原因。"""
    return f"{text.removesuffix(CAN_RESUME_TAIL)}；{reason}"
