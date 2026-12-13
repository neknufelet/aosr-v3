"""收藏、最近用過的材料與可重用的勾選組合，跟材料庫放在同一個資料目錄。"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from aosr.gradient.depth_fit import ZoneRange
from aosr.gui.gradient_jobs import write_text_atomic

MaterialId = Annotated[str, StringConstraints(min_length=1)]
GroupName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class MaterialGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed: list[MaterialId] = Field(min_length=1)
    ranges: dict[MaterialId, ZoneRange] = Field(default_factory=dict)


class Preferences(BaseModel):
    favorites: list[MaterialId] = Field(default_factory=list)
    recent: list[MaterialId] = Field(default_factory=list)
    groups: dict[GroupName, MaterialGroup] = Field(default_factory=dict)


class Favorite(BaseModel):
    action: Literal["favorite"]
    id: MaterialId
    enabled: bool


class Recent(BaseModel):
    action: Literal["recent"]
    ids: list[MaterialId]


class SaveGroup(BaseModel):
    action: Literal["group"]
    name: GroupName
    group: MaterialGroup


Update = Annotated[Favorite | Recent | SaveGroup, Field(discriminator="action")]
_UPDATE: TypeAdapter[Update] = TypeAdapter(Update)


class PreferenceStore:
    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "material-preferences.json"
        self.lock = threading.Lock()

    def read(self) -> Preferences:
        try:
            return Preferences.model_validate_json(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Preferences()

    def update(self, change: Update) -> Preferences:
        with self.lock:
            prefs = self.read()
            if isinstance(change, Favorite):
                prefs.favorites = [item for item in prefs.favorites if item != change.id]
                if change.enabled:
                    prefs.favorites.append(change.id)
            elif isinstance(change, Recent):
                prefs.recent = list(dict.fromkeys([*change.ids, *prefs.recent]))[:12]
            else:
                prefs.groups[change.name] = change.group
            write_text_atomic(self.path, json.dumps(prefs.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")
            return prefs


def material_preference_routes(data_dir: Path) -> list[Route]:
    store = PreferenceStore(data_dir)

    async def preferences(request: Request) -> JSONResponse:
        try:
            change = _UPDATE.validate_python(await request.json()) if request.method == "POST" else None
        except ValueError:
            return JSONResponse({"error": "材料偏好欄位格式不對"}, status_code=400)
        try:
            prefs = await run_in_threadpool(store.read if change is None else lambda: store.update(change))
        except (ValueError, OSError):
            return JSONResponse({"error": "材料偏好檔讀寫失敗，請重新整理後再試"}, status_code=409)
        return JSONResponse(prefs.model_dump(mode="json"))

    return [Route("/api/material-preferences", preferences, methods=["GET", "POST"])]
