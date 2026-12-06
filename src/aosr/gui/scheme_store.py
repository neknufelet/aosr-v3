"""存一份方案（PUT /api/schemes/<名字>）：核版本、核凍結、寫檔在同一把工作鎖裡一口氣做完，核完到寫進去之間
別的分頁不能先存同一份或開算（Astra 補審 #1443 第 1、4 條，#1109 r1-3、#1103 r1-2）。從 app.py 搬出來，app.py 不超過行數上限。

每一區的做法可以跟著一起存（#1468 A-4）：本文多一格 ``zone_design``＝``{"settings": 整份做法, "version": 打開時做法那一版}``
（``settings`` 同 PUT /api/designs 的本文，``version`` 同那一支的 If-Match，null 不核）。同一把鎖裡先核完方案（版本、撞名、凍結）
再核做法（:func:`~aosr.gui.zone_design.design_refusal`），都過了才寫；一邊被拒兩邊都不寫，回的碼與字句跟單獨存那一支一樣。
寫的時候方案、做法、分區位置先各寫成暫存檔，都寫好了才依序換上；換到一半失敗，已換上的照原本的位元組還原。
修前網頁先存方案、回來才存做法，中間被別頁刪掉（封存），包裡就是新方案配舊做法。沒帶這一格照舊只存方案。"""
from __future__ import annotations

import errno
import functools
import json
import logging
import os
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.responses import JSONResponse, Response

from aosr.gui.file_version import STALE_WORDS, file_version, stale
from aosr.gui.problem_text import checked_scheme
from aosr.gui.zone_design import (
    DesignSettings, design_files, design_refusal, design_relative, design_saved, mismatches, read_design,
)
from aosr.physics.report_plan import CornerName
from aosr.reporting.scheme import Scheme

DESIGN_FIELD = "zone_design"
_LOG = logging.getLogger(__name__)
# 換檔失敗時給人看的原因（審查 A-4 L1）：原始錯誤是英文、帶伺服器上的路徑，只進日誌；沒列的一律「寫檔失敗」。
_PLAIN_REASONS = {errno.ENOSPC: "磁碟滿了", errno.EACCES: "沒有寫入權限", errno.EPERM: "沒有寫入權限"}


class DesignPart(BaseModel):
    """跟方案一起送來的每一區做法（本文的 ``zone_design`` 那一格）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    settings: DesignSettings
    version: str | None = None


def take_design(document: object) -> DesignPart | None:
    """把本文裡的 ``zone_design`` 拿出來（從本文拿掉，方案照原本的驗法驗）；沒帶回 None。格式不對丟 ValueError，字句同單獨存做法。"""
    if not isinstance(document, dict) or DESIGN_FIELD not in document:
        return None
    try:
        return DesignPart.model_validate(document.pop(DESIGN_FIELD))
    except ValidationError as exc:
        raise ValueError(f"設計設定格式不對：{exc.error_count()} 處") from exc


def read_scheme(path: Path) -> Scheme:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    return checked_scheme(loaded)


def read_scheme_and_version(path: Path) -> tuple[Scheme, str]:
    """打開一份：內容與版本取自同一次讀的位元組（分兩次讀，中間別的分頁存了，就會拿舊內容配新版本，再存回去蓋掉那邊）。"""
    raw = path.read_bytes()
    return checked_scheme(json.loads(raw.decode("utf-8"))), file_version(raw)


def same_saved_scheme(path: Path, scheme: Scheme) -> bool:
    """存檔前跟磁碟上那份按值比；沒有檔、舊格式或壞掉的舊檔都當成不同，不拿舊檔的問題擋新存。"""
    try:
        return path.is_file() and read_scheme(path) == scheme
    except (ValueError, OSError):
        return False


def name_taken(name: str, busy: str | None) -> str:
    # 開舊方案會用存檔內容蓋掉表單上剛改的；那一份又改不得時，叫他開舊方案就是死路，直接叫他換名字。
    if busy:
        return (f"已經有叫「{name}」的方案，而且它{busy}，不能再改；要保留表單上現在的設定，"
                "請在「新名字」這一格填一個新名字，再按「另存新名字」")
    return (f"已經有叫「{name}」的方案；要保留表單上現在的設定，請在「新名字」這一格填一個新名字，再按「另存新名字」。"
            "要改原本那一份，先用「開舊方案」打開再改（表單上現在改的不會帶過去）")


def _refused(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=409)


def _saved(path: Path, message: str) -> JSONResponse:
    return JSONResponse({"scheme_id": path.stem, "message": message, "version": file_version(path)})


def read_stored_design(
    data_dir: Path, lock: AbstractContextManager[object], name: str, *, save_as: bool,
) -> DesignSettings | None:
    """更新既有方案且請求沒帶 zone_design 時，只有磁碟上已有該 URL 代號的設計檔才讀；新建、無檔或壞檔回 None。"""
    if save_as or not (data_dir / design_relative(name)).is_file():
        return None
    try:
        with lock:
            return read_design(data_dir, name)
    except (OSError, ValueError):
        return None


def _auto_picked_design(
    data_dir: Path, scheme_id: str, picked_corners: tuple[CornerName, ...],
) -> DesignSettings | None:
    """自動補斜牆且設計檔還沒寫明 picked_corners 時，建只含 picked_corners 的新設定或補上該欄；已有明確清單就不動。"""
    path = data_dir / design_relative(scheme_id)
    if not path.is_file():
        return DesignSettings(scheme_id=scheme_id, picked_corners=picked_corners)
    try:
        stored = read_design(data_dir, scheme_id)
    except (OSError, ValueError):
        return None
    if stored is None or stored.picked_corners is not None:
        return None
    return stored.model_copy(update={"picked_corners": picked_corners})


def _auto_design_entries(data_dir: Path, settings: DesignSettings, scheme: Scheme) -> list[tuple[Path, str]]:
    """只寫設計設定本身（不重蓋分區位置檔）；既有舊設計檔有對不上的區時不丟錯也不刪區，只補上 picked_corners。"""
    if not mismatches(settings, scheme):
        return design_files(data_dir, settings, scheme, stamp=False)
    return [(data_dir / design_relative(settings.scheme_id), settings.model_dump_json())]


def store_scheme(lock: AbstractContextManager[object], in_use: Callable[[str], str | None],
                 path: Path, scheme: Scheme, save_as: bool, wanted: str | None, design: DesignPart | None = None,
                 *, auto_picked_corners: tuple[CornerName, ...] | None = None) -> Response:
    """``save_as``：只准新建（If-None-Match: *）。``wanted``：網頁開這一份時拿到的版本（If-Match），存回原名時核對；沒帶照舊不核。
    ``design``：跟著一起存的每一區做法（見檔頭）；None 就是只存方案，跟以前一字不差。
    ``auto_picked_corners``：伺服器自動補了角且設計設定尚未寫明 ``picked_corners`` 時，要同次寫進去的明確清單。"""
    if design is not None and auto_picked_corners is not None and design.settings.picked_corners is None:
        design = design.model_copy(update={"settings": design.settings.model_copy(update={"picked_corners": auto_picked_corners})})
    with lock:
        # 只准新建時內容一樣也算撞名：兩個分頁同時存成 A-2，後到的換下一個名字（審查 #1443）。
        unchanged = not save_as and same_saved_scheme(path, scheme)
        if unchanged and design is None and auto_picked_corners is None:
            return _saved(path, "方案沒有變動")
        # 正在算／已經有結果問一次就好：方案、做法兩邊用同一個答案。
        busy = functools.cache(lambda: in_use(path.stem))
        refused = None if unchanged else _scheme_refusal(path, save_as, wanted, busy)
        if refused is None and design is not None:
            refused = design_refusal(path.parent.parent, path.stem, design.settings, design.version, scheme, busy)
        if refused is not None:
            return refused
        if design is None:
            auto_settings = (_auto_picked_design(path.parent.parent, path.stem, auto_picked_corners)
                             if auto_picked_corners is not None else None)
            if auto_settings is not None:
                return _write_with_auto_design(path, scheme, save_as, unchanged, auto_settings, in_use)
            if unchanged:
                return _saved(path, "方案沒有變動")
            return _write_scheme(path, scheme, save_as, in_use)
        return _write_together(path, scheme, save_as, unchanged, design.settings, in_use)


def _scheme_refusal(path: Path, save_as: bool, wanted: str | None, busy: Callable[[], str | None]) -> JSONResponse | None:
    """方案那一邊的核對（內容沒變時不核，跟以前一樣）：被拒回 409，都過了回 None。"""
    # 打開時那一版不是檔案現在的：別的分頁先存過，整份蓋回去會洗掉那邊的改動。
    if not save_as and stale(path, wanted):
        return _refused(f"方案「{path.stem}」{STALE_WORDS}")
    taken = busy()
    # 另存撞到名字：方案檔在，或檔不在但這個名字已經有正常完成的結果（完成或沒有計算紀錄）／正在算，
    # 都叫他換名字。失敗、停止的產物不凍名字。
    if save_as and (path.exists() or taken):
        return _refused(name_taken(path.stem, taken))
    if taken:
        return _refused(f"「{path.stem}」{taken}；改過的設定請用「另存新名字」存成新方案，{path.stem} 才留得住當比較基準")
    return None


def _write_scheme(path: Path, scheme: Scheme, save_as: bool, in_use: Callable[[str], str | None]) -> Response:
    """只存方案（沒帶做法）：寫暫存檔再換上；只准新建就用建連結，名字已經有人就 409。"""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(scheme.model_dump_json())
        if save_as:
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                # 只准新建就是只准新建：撞名時內容一樣也回 409，不讓兩個寫入的人認領同一個名字、各寫各的做法
                # （Astra 補審 #1443 第 4 條）。
                return _refused(name_taken(path.stem, in_use(path.stem)))
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return _saved(path, "方案已儲存")


def _write_staged(data_dir: Path, path: Path, files: list[tuple[Path, str]], save_as: bool,
                  in_use: Callable[[str], str | None]) -> JSONResponse | None:
    """先全寫暫存檔再依序換上；撞名回 409，中途失敗照原本位元組還原。成功回 None。"""
    staged: list[tuple[Path, Path]] = []
    try:
        for target, text in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.append((target, _stage(target, text)))
        before = {target: target.read_bytes() if target.exists() else None for target, _temporary in staged}
        done: list[Path] = []
        for target, temporary in staged:
            create_only = save_as and target == path
            try:
                _swap(temporary, target, create_only)
            except OSError as exc:
                # 只准新建撞名（方案永遠第一個換，這時還沒換上任何一份）：跟只存方案一樣 409。
                if create_only and isinstance(exc, FileExistsError):
                    return _refused(name_taken(path.stem, in_use(path.stem)))
                raise _put_back(data_dir, done, before, exc) from exc
            done.append(target)
    finally:
        for _target, temporary in staged:
            temporary.unlink(missing_ok=True)
    return None


def _write_with_auto_design(path: Path, scheme: Scheme, save_as: bool, unchanged: bool, settings: DesignSettings,
                            in_use: Callable[[str], str | None]) -> Response:
    """請求沒帶設計設定但伺服器自動補了斜牆：跟方案同一輪原子寫入只帶明確 picked_corners 的設計設定。"""
    data_dir = path.parent.parent
    files = [*([] if unchanged else [(path, scheme.model_dump_json())]), *_auto_design_entries(data_dir, settings, scheme)]
    refused = _write_staged(data_dir, path, files, save_as, in_use)
    if refused is not None:
        return refused
    return _saved(path, "方案沒有變動" if unchanged else "方案已儲存")


def _write_together(path: Path, scheme: Scheme, save_as: bool, unchanged: bool, settings: DesignSettings,
                    in_use: Callable[[str], str | None]) -> Response:
    """方案（內容沒變就不重寫）、做法、分區位置先各寫成暫存檔，都寫好了才照這個順序換上。
    換到一半失敗：已換上的照原本的位元組放回去（原本沒有的拿掉），回一句白話；放回去也失敗就照實講哪幾檔沒放回去。"""
    data_dir = path.parent.parent
    files = [*([] if unchanged else [(path, scheme.model_dump_json())]), *design_files(data_dir, settings, scheme)]
    refused = _write_staged(data_dir, path, files, save_as, in_use)
    if refused is not None:
        return refused
    return JSONResponse({"scheme_id": path.stem, "message": "方案沒有變動" if unchanged else "方案已儲存",
                         "version": file_version(path), DESIGN_FIELD: design_saved(data_dir, path.stem, settings, scheme)})


def _stage(target: Path, text: str) -> Path:
    """寫成同一個資料夾裡的暫存檔（換上時才是同一個磁碟上的改名）；寫失敗就把暫存檔收掉再丟出去。"""
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _swap(temporary: Path, target: Path, create_only: bool) -> None:
    """換上一份：只准新建用建連結（名字已經有就丟 FileExistsError），其餘整份換掉。考卷從這裡讓第幾個換上失敗。"""
    if create_only:
        target.hardlink_to(temporary)
    else:
        temporary.replace(target)


def _put_back(data_dir: Path, done: list[Path], before: dict[Path, bytes | None], cause: OSError) -> OSError:
    """把已經換上的幾份照原本的位元組放回去（原本沒有的拿掉），回要丟給網頁的那一句。"""
    stuck: list[str] = []
    for target in reversed(done):
        try:
            old = before[target]
            if old is None:
                target.unlink(missing_ok=True)
            else:
                _replace_bytes(target, old)
        except OSError:
            stuck.append(target.relative_to(data_dir).as_posix())
    # 原始錯誤（錯誤代碼、伺服器上的路徑）只進伺服器日誌給助理查；回給網頁的那一句換成白話原因。
    _LOG.warning("方案與每一區的做法換檔失敗：%s；已換上 %d 份，放不回原本的：%s", cause, len(done), "、".join(stuck) or "沒有")
    reason = _PLAIN_REASONS.get(cause.errno, "寫檔失敗") if cause.errno is not None else "寫檔失敗"
    if stuck:
        return OSError(f"方案與每一區的做法存到一半失敗（{reason}），{'、'.join(stuck)} 放不回原本的："
                       "這幾檔可能是新方案配舊做法，請助理檢查")
    return OSError(f"方案與每一區的做法沒存成（{reason}），兩份都還是原本的")


def _replace_bytes(target: Path, raw: bytes) -> None:
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
