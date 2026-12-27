"""第三階段停在半路的那一次，還接不接得起來（#2132）：命令列接續一定會拒收的，網頁先講原因、不給「接著跑」。

拒收的規矩只住命令列（``aosr.gradient.cli`` 的接續與 ``aosr.gradient.run.check_inputs``），這裡一條都不改，只讀檔先看出來。
讀得到、而且確定不同（或那個檔不見了）才說接不起來；紀錄缺格、讀不懂、一時讀不到的都不猜，照舊給接續，由命令列自己核。

先看得出來的：物理身分、計算程式指紋（設定檔、構造預設、評分目標都在套件裡，改了指紋就變）、舊版沒記全、方案快照、材料快照、
替身摘要、替身的驗證收據。舊流程的工作（#2208）不看這些，一律接不起來。看不出來的（要載入替身或 JAX：替身閘門、訓練涵蓋、搜尋身分重算、帳本矛盾，還有放在套件外的設定檔）照舊給接續，
按了由命令列拒收。只看現在的檔案，不看以前被拒過沒有：程式或檔案換回來了就又接得起來。

物理身分不能只用網頁啟動時那一份（``aosr.gui.__main__``）：接續那一刻命令列量的是磁碟上現在的程式，網頁開著時主線更新過、
還沒重開，兩份就不同，照舊的那份會說接得起來、按了照樣被拒。所以量磁碟上現在的，但程式檔的大小與修改時間沒變就沿用上一次的
（:func:`program_now`）；啟動時量過，同一個行程裡再量也只剩八十毫秒左右。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sysconfig
import threading
import time
from pathlib import Path
from typing import Final, NamedTuple

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.surrogate_retired import located_surrogate
from aosr.gui.gradient_cards import ActionRefused
from aosr.gui.gradient_completion import FolderChecks, folder_snapshot
from aosr.gui.gradient_records import GradientJob, refuse_read_only
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity

_LOG = logging.getLogger(__name__)
RESUMABLE_STATES: Final = frozenset(("stopped", "interrupted", "failed"))
_TAIL: Final = "這一次接不下去，要另開一次"
PROGRAM_TEXT: Final = f"程式更新過，{_TAIL}"
OLD_TEXT: Final = f"當時的舊版程式沒有記全，{_TAIL}"
INPUT_TEXT: Final = f"當時留下的房間或材料檔變了，{_TAIL}"
SURROGATE_TEXT: Final = f"先準備的資料重做過，{_TAIL}"
CAN_RESUME_TAIL: Final = "，可以接續"
UNCHECKED_TEXT: Final = "完成狀態一時核不出來"

_LOOK_AGAIN_S: Final = 2.0  # 同一次清單裡的每一筆共用一次「程式檔變了沒」（隨手定的，比輪詢的 5 秒短）
_clock = time.monotonic
Stamp = tuple[tuple[str, int, int], ...]


class DeadEnd(NamedTuple):
    """注定接不起來的原因，一句人話。``unsure``：說不定其實已經算完了，完成狀態一時核不出來。"""

    text: str
    unsure: bool = False

    def fields(self) -> dict[str, object]:
        """網頁看的那幾格：清單、單筆與送接續被擋的回覆都放同一份。"""
        return {"cannot_resume": self.text, **({"completion_unknown": True} if self.unsure else {})}


class CannotResume(ActionRefused):
    """注定接不起來的那一次還送了接續（多半是畫面上的清單比較舊）。"""

    def __init__(self, dead: DeadEnd) -> None:
        super().__init__(dead.text)
        self.dead = dead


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
    """現在開一個命令列會量到的那兩樣；量不出來是 None（不猜）。程式檔沒變就不重量；量不出來的只記到下一次該看的時候，再重量。"""
    with _WEIGHING:
        seen = _SEEN.get(capabilities)
        if seen is not None and _clock() - seen.at < _LOOK_AGAIN_S:
            return seen.program
        files: Stamp = ()
        program: Program | None = None
        try:
            table = capabilities.stat()
            files = (*_program_files(), (str(capabilities), table.st_mtime_ns, table.st_size))
            if seen is None or seen.program is None or seen.files != files:
                program = Program(
                    physics_identity(capabilities=load_capabilities(capabilities),
                                     directivity=load_directivity_defaults(config_path("directivity_defaults.toml"))),
                    calculation_fingerprint(capabilities_path=capabilities))
            else:
                program = seen.program
        except Exception:  # 程式正在更新時什麼都可能丟（語法不通、設定缺格、套件資訊不在）；不管哪一種，清單都不能跟著壞
            _LOG.warning("現在這一份程式的身分量不出來", exc_info=True)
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


def _reason(project: dict[str, object]) -> str | None:
    program = _program_reason(project)
    if program is not None:
        return program
    if any(_changed(project.get(path), project.get(digest)) for path, digest in (
            ("scheme_path", "scheme_sha256"), ("materials_path", "materials_sha256"))):
        return INPUT_TEXT
    return SURROGATE_TEXT if _surrogate_changed(project) else None


def dead_end(job: GradientJob, state: str, folder: Path | None, checks: FolderChecks) -> DeadEnd | None:
    """停在半路的這一次注定接不起來的原因；接得起來、說不準、或本來就不是停在半路的都是 None。
    結果檔已經在、算完了沒卻一時核不出來時（``unsure``）說不定早就算完了：照樣不給接續，但不叫人另開一次。"""
    if folder is None or state not in RESUMABLE_STATES or not job.steps:
        return None
    try:
        refuse_read_only(folder.parent.parent)
    except ActionRefused as refused:
        return DeadEnd(str(refused))
    reason = _reason(_document(folder / PROJECT_FILE))
    if reason is None:
        return None
    if checks.check(folder_snapshot(folder, endpoint=False), probe=False).unavailable:
        return DeadEnd(f"{UNCHECKED_TEXT}，說不定已經算完了；{reason.removesuffix(f'，{_TAIL}')}，先不給接著跑", unsure=True)
    return DeadEnd(reason)


def dead_text(text: str, dead: DeadEnd) -> str:
    """狀態那一句：拿掉「可以接續」與（原因自己會講的）核不出來，接上原因。"""
    return f"{text.removesuffix(f'；{UNCHECKED_TEXT}').removesuffix(CAN_RESUME_TAIL)}；{dead.text}"
