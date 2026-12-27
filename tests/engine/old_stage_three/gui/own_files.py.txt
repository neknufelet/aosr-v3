"""網頁新入口讀方案與相關檔之前先核「真的在網頁資料夾裡」（#2010 第 1 輪 F6）：網頁資料夾以下每一層都不是連結、解析後也還在裡面。

判法照搬 :func:`aosr.search.stage_one_nearby.own_path`（細算資料夾那一套）；這裡只把拒收換成給畫面的一句白話（不帶本機路徑、
不帶 Errno），並列出這兩條入口要讀的那幾個位置（含「要不要重建」那一行會碰的計算資料）。檔不在不算拒收：照原本那一條回「不在了」。
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import NAME, design_relative, places_relative
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.scheme import Scheme
from aosr.search.stage_one_nearby import OutsideFolder, own_path


class LinkedFile(ValueError):
    """要讀的位置是連結、或解析後落在網頁資料夾外面；訊息是給畫面的白話。"""


def scheme_files(data_dir: Path, scheme_id: str) -> list[Path]:
    """存好的那一份方案要讀的檔：方案檔、設計設定、分區位置。代號格式不對的不列（照原本那一條回格式那一句）。"""
    if not NAME.fullmatch(scheme_id):
        return []
    return [data_dir / "schemes" / f"{scheme_id}.json", data_dir / design_relative(scheme_id), data_dir / places_relative(scheme_id)]


def surrogate_files(data_dir: Path, scheme: Scheme) -> list[Path]:
    """「要不要重建計算資料」那一行會碰的計算資料（第 2 輪 F6）：這份切法那一格、登記簿別的用途那幾格（這一格缺件時
    ``surrogate_slots`` 會去找），每格模型、說明檔、驗證收據三件。"""
    names = [item.name for item in load_quality_targets(config_path("quality_targets.toml")).purposes if item.name != scheme.purpose]
    files: list[Path] = []
    for purpose in [scheme.purpose, *names]:
        path = surrogate_path(data_dir, scheme.model_copy(update={"purpose": purpose}))
        files += [path, manifest_path(path), receipt_path(path)]
    return files


def own_files(data_dir: Path, paths: Iterable[Path]) -> None:
    """``paths`` 每一個都要在 ``data_dir`` 裡、沿路沒有連結；有一個不是就丟 :class:`LinkedFile`。"""
    for path in paths:
        try:
            own_path(data_dir, path)
        except OutsideFolder as error:
            raise LinkedFile(f"讀檔前核到{error}；請助理檢查網頁資料夾裡的連結") from error
