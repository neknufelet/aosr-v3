"""方案旁邊的畫面設定側檔（#1830）：開門方向只給 01 平面圖畫門弧用，不進方案、不進任何計算輸入與身分。

側檔放在資料目錄的 ``scheme-views/<方案代號>.json``：與方案同名、只存畫面用的東西，讀寫走
``/api/schemes/<名字>/view`` 這一支小介面。方案檔本身一個位元組都不動，所以搜尋帳本雜湊、梯度身分、
方案版本與「算過了沒」都不會因為換門向而變；改門向也不標過期、不另存新方案。
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.geometry.shoebox import Wall

# 開門方向：內開／外開 × 鉸鏈在畫面左邊／右邊。這四個字只影響顯示。
DOOR_SWINGS = ("in_left", "in_right", "out_right", "out_left")
DoorSwing = Literal["in_left", "in_right", "out_right", "out_left"]
VIEW_DIR = "scheme-views"
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


class SchemeView(BaseModel):
    """一份方案的畫面設定：目前只有開門方向（鍵是「牆名:分區代號」，例：x0:z1）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    door_swings: dict[str, DoorSwing] = Field(default_factory=dict)

    @field_validator("door_swings")
    @classmethod
    def _door_swing_keys(cls, value: dict[str, DoorSwing]) -> dict[str, DoorSwing]:
        walls = set(Wall.wall_names())
        for key in value:
            wall, _, zone = key.partition(":")
            if wall not in walls or not zone:
                raise ValueError(f"開門方向的鍵要是「牆名:分區代號」，現在是 {key!r}")
        return value


def view_path(data_dir: Path, name: str) -> Path:
    """側檔放哪：跟方案同一個資料目錄、同一個代號，只是換一個資料夾。"""
    if not _SAFE_ID.fullmatch(name) or len(name) > 200:
        raise ValueError("方案代號只收英數字、底線與連字號")
    return data_dir / VIEW_DIR / f"{name}.json"


def read_view(data_dir: Path, name: str) -> SchemeView:
    """沒有側檔回空的；側檔壞掉丟 ValueError（不當成沒有，讓網頁講出來）。"""
    path = view_path(data_dir, name)
    if not path.is_file():
        return SchemeView()
    return SchemeView.model_validate_json(path.read_bytes())


def write_view(data_dir: Path, name: str, view: SchemeView) -> SchemeView:
    """寫暫存檔再換上。側檔不跟方案共用版本：兩個分頁各寫各的，後寫的蓋先寫的。"""
    path = view_path(data_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(view.model_dump_json())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return view


def view_routes(data_dir: Path) -> list[Route]:
    """側檔的讀寫介面（app.py 掛上去）：GET 讀、PUT 寫；格式不對回 400 講原因，不碰方案檔。"""

    async def scheme_view(request: Request) -> Response:
        try:
            name = request.path_params["name"]
            if request.method == "GET":
                view = await run_in_threadpool(read_view, data_dir, name)
                return JSONResponse(view.model_dump(mode="json"))
            document = cast(object, await request.json())
            view = await run_in_threadpool(write_view, data_dir, name, SchemeView.model_validate(document))
            return JSONResponse(view.model_dump(mode="json"))
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return [Route("/api/schemes/{name}/view", scheme_view, methods=["GET", "PUT"])]
