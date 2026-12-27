"""網頁新入口讀方案與相關檔之前先核「真的在網頁資料夾裡」（#2010 第 1 輪 F6）：網頁資料夾以下每一層都不是連結、解析後也還在裡面。

判法照搬 :func:`aosr.search.stage_one_nearby.own_path`（細算資料夾那一套）；這裡只把拒收換成給畫面的一句白話（不帶本機路徑、
不帶 Errno），並列出存好的方案要讀的那幾個位置。檔不在不算拒收：照原本那一條回「不在了」。

檔尾登記直解固定模型快取與共用正式 04 的位置（#2208）：網頁只負責證明那個根是自己的，再把根交給計算那一側；讀寫與回收全住
``src/aosr/gradient/direct_cache.py``，這裡不建、不清、不看內容。
"""
from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from aosr.gui.zone_design import NAME, design_relative, places_relative
from aosr.search.stage_one_nearby import OutsideFolder, own_path


class LinkedFile(ValueError):
    """要讀的位置是連結、或解析後落在網頁資料夾外面；訊息是給畫面的白話。"""


def scheme_files(data_dir: Path, scheme_id: str) -> list[Path]:
    """存好的那一份方案要讀的檔：方案檔、設計設定、分區位置。代號格式不對的不列（照原本那一條回格式那一句）。"""
    if not NAME.fullmatch(scheme_id):
        return []
    return [data_dir / "schemes" / f"{scheme_id}.json", data_dir / design_relative(scheme_id), data_dir / places_relative(scheme_id)]


def own_files(data_dir: Path, paths: Iterable[Path]) -> None:
    """``paths`` 每一個都要在 ``data_dir`` 裡、沿路沒有連結；有一個不是就丟 :class:`LinkedFile`。"""
    for path in paths:
        try:
            own_path(data_dir, path)
        except OutsideFolder as error:
            raise LinkedFile(f"讀檔前核到{error}；請助理檢查網頁資料夾裡的連結") from error


# 跟 src/aosr/gradient/direct_cache.py 的 CACHE_PARTS 是同一個位置（考卷核相等）；網頁入口在切換到直解之前不匯入那支檔。
_DIRECT_CACHE_PARTS: Final = ("cache", "stage3-direct", "v1")


# 算好的正式 04：同一份規格、同一種算法只算一次，幾份搜尋共用（兩份搜尋加一份原牆，只有三份要算）。
_FORMAL_STORE_PARTS: Final = ("cache", "stage3-formal", "v1")


def direct_cache_dir(data_dir: Path) -> Path:
    """直解固定模型快取的位置：在個別搜尋資料夾之外，一個網頁資料夾一處。"""
    return data_dir.joinpath(*_DIRECT_CACHE_PARTS)


def managed_cache_root(data_dir: Path) -> Path:
    """核過才交給計算那一側的受管根：根與快取的每一層都不是連結、是這個使用者自己的資料夾；不是就丟 :class:`LinkedFile`。
    還不存在的層不算拒收，也不建。只讀，畫面查狀態時可以叫。"""
    if data_dir.is_symlink():
        raise LinkedFile("網頁資料夾本身是連結，不拿來放計算快取")
    own_files(data_dir, [direct_cache_dir(data_dir)])
    here = data_dir
    for part in ("", *_DIRECT_CACHE_PARTS):
        here = here / part
        try:
            status = here.lstat()
        except FileNotFoundError:
            break
        if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid():
            raise LinkedFile(f"「{part or '網頁資料夾'}」不是這個使用者自己的資料夾，不拿來放計算快取")
    return data_dir


def formal_store_dir(data_dir: Path) -> Path:
    """幾份搜尋共用的正式 04 放哪：核過沿路沒有連結才交給計算那一側；不建、不看內容。"""
    if data_dir.is_symlink():
        raise LinkedFile("網頁資料夾本身是連結，不拿來放算好的 04")
    place = data_dir.joinpath(*_FORMAL_STORE_PARTS)
    own_files(data_dir, [place])
    return place
