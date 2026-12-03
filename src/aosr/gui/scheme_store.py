"""存一份方案（PUT /api/schemes/<名字>）：核版本、核凍結、寫檔在同一把工作鎖裡一口氣做完，核完到寫進去之間
別的分頁不能先存同一份或開算（Astra 補審 #1443 第 1、4 條，#1109 r1-3、#1103 r1-2）。從 app.py 搬出來，app.py 不超過行數上限。"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from starlette.responses import JSONResponse, Response

from aosr.gui.file_version import STALE_WORDS, file_version, stale
from aosr.gui.problem_text import checked_scheme
from aosr.reporting.scheme import Scheme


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


def store_scheme(lock: AbstractContextManager[object], in_use: Callable[[str], str | None],
                 path: Path, scheme: Scheme, save_as: bool, wanted: str | None) -> Response:
    """``save_as``：只准新建（If-None-Match: *）。``wanted``：網頁開這一份時拿到的版本（If-Match），存回原名時核對；沒帶照舊不核。"""
    with lock:
        # 只准新建時內容一樣也算撞名：兩個分頁同時存成 A-2，後到的換下一個名字（審查 #1443）。
        if not save_as and same_saved_scheme(path, scheme):
            return _saved(path, "方案沒有變動")
        # 打開時那一版不是檔案現在的：別的分頁先存過，整份蓋回去會洗掉那邊的改動。
        if not save_as and stale(path, wanted):
            return _refused(f"方案「{path.stem}」{STALE_WORDS}")
        busy = in_use(path.stem)
        # 另存撞到名字：方案檔在，或檔不在但這個名字已經有正常完成的結果（完成或沒有計算紀錄）／正在算，
        # 都叫他換名字。失敗、停止的產物不凍名字。
        if save_as and (path.exists() or busy):
            return _refused(name_taken(path.stem, busy))
        if busy:
            return _refused(f"「{path.stem}」{busy}；改過的設定請用「另存新名字」存成新方案，{path.stem} 才留得住當比較基準")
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
