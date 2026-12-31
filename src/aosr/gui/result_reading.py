"""結果頁與比較頁「看得懂」那幾樣的入口（#2263）：每次計算的短備註、「改了哪裡」的簡要版、頻響圖的顯示平滑。只給畫面用，不碰結果檔、方案與計分。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.gui.compare_brief import brief_changes
from aosr.gui.display_smoothing import smoothed_document
from aosr.gui.material_editor import user_library_path
from aosr.gui.result_views import RUN_ID
from aosr.gui.run_notes import read_note, write_note
from aosr.materials.library import LibraryEntry, builtin_entries, full_library
from aosr.reporting.scheme import Scheme


def _note(data_dir: Path, run_id: str) -> dict[str, str]:
    """備註與這一份什麼時候算完（同名的兩份靠它分）；結果檔不在就報錯。"""
    finished = (data_dir / "results" / f"{run_id}.json").stat().st_mtime
    return {"note": read_note(data_dir, run_id),
            "finished_text": datetime.fromtimestamp(finished).strftime("%Y-%m-%d %H:%M")}


def _library(data_dir: Path) -> tuple[LibraryEntry, ...]:
    """使用者材料庫讀不進來時退回內建那幾筆：簡要版只是少幾個名字，不整段消失。"""
    try:
        return full_library(user_library_path(data_dir))
    except (ValueError, OSError):
        return builtin_entries()


def _scheme(data_dir: Path, run_id: str) -> Scheme:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("計算代號無效")
    document = json.loads((data_dir / "results" / f"{run_id}.json").read_text(encoding="utf-8"))
    return Scheme.model_validate(document["scheme"])


def _brief(data_dir: Path, a: str, b: str) -> list[dict[str, object]]:
    changes = brief_changes(_scheme(data_dir, a), _scheme(data_dir, b), _library(data_dir))
    return [item.model_dump(mode="json") for item in changes]


def reading_routes(data_dir: Path) -> list[Route]:
    async def note(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        try:
            found = await run_in_threadpool(_note, data_dir, run_id)
            if request.method == "PUT":
                document: object = await request.json()
                if not isinstance(document, dict) or set(document) != {"note"}:
                    raise ValueError("備註格式不對：只收 note 一格")
                found["note"] = await run_in_threadpool(write_note, data_dir, run_id, document["note"])
            return JSONResponse(found)
        except FileNotFoundError:
            return JSONResponse({"error": "找不到這一份結果，備註沒有存"}, status_code=404)
        except OSError:
            return JSONResponse({"error": "備註寫不進資料夾，沒有存"}, status_code=500)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def brief(request: Request) -> Response:
        try:
            changes = await run_in_threadpool(_brief, data_dir, request.path_params["a"], request.path_params["b"])
            return JSONResponse({"changes": changes})
        except (KeyError, TypeError, ValueError, OSError):  # 頁面退回完整那張表，不擋比較
            return JSONResponse({"error": "簡要說明整理不出來，看下面的技術細節"}, status_code=400)

    async def smoothing(request: Request) -> Response:
        try:
            document: object = await request.json()
            return JSONResponse({"curves": await run_in_threadpool(smoothed_document, document)})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return [Route("/api/results/{run_id}/note", note, methods=["GET", "PUT"]),
            Route("/api/compare/{a}/{b}/brief", brief),
            Route("/api/frequency-smoothing", smoothing, methods=["POST"])]
