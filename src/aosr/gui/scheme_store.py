"""存一份方案（PUT /api/schemes/<名字>）：核版本、核凍結、寫檔在同一把工作鎖裡一口氣做完，核完到寫進去之間不准有
別的分頁開算或存同一份（Astra 補審 #1443 第 1、2、4 條）。"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from starlette.responses import JSONResponse, Response

from aosr.gui.problem_text import checked_scheme
from aosr.gui.zone_design import changed_since, saved_version
from aosr.reporting.scheme import Scheme


def read_scheme(path: Path) -> Scheme:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    return checked_scheme(loaded)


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


def _taken(name: str, busy: str | None) -> JSONResponse:
    return JSONResponse({"error": name_taken(name, busy)}, status_code=409)


def store_scheme(data_dir: Path, lock: AbstractContextManager[object], in_use: Callable[[str], str | None],
                 path: Path, scheme: Scheme, save_as: bool, wanted: str | None) -> Response:
    """``save_as``：只准新建（If-None-Match: *）。``wanted``：網頁開這一份時拿到的版本（If-Match），存回原名時核對。"""
    with lock:
        conflict = None if save_as else changed_since(data_dir, path.stem, wanted)
        if conflict is not None:
            return conflict
        # 只准新建時內容一樣也算撞名：兩個分頁同時存成 A-2，後到的換下一個名字（審查 #1443）。
        if not save_as and same_saved_scheme(path, scheme):
            return JSONResponse({"scheme_id": path.stem, "message": "方案沒有變動",
                                 "version": saved_version(data_dir, path.stem)})
        busy = in_use(path.stem)
        # 另存撞到名字：方案檔在，或檔不在但這個名字已經有正常完成的結果（完成或沒有計算紀錄）／正在算，
        # 都叫他換名字。失敗、停止的產物不凍名字。
        if save_as and (path.exists() or busy):
            return _taken(path.stem, busy)
        if busy:
            # code：網頁的自動存檔照這個代號把改動另存成新的一份（Astra 補審 #1443 第 2 條）。
            return JSONResponse({"error": f"「{path.stem}」{busy}；改過的設定請用「另存新名字」存成新方案，"
                                          f"{path.stem} 才留得住當比較基準", "code": "busy"}, status_code=409)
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
                    return _taken(path.stem, in_use(path.stem))
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return JSONResponse({"scheme_id": path.stem, "message": "方案已儲存", "version": saved_version(data_dir, path.stem)})
