"""結果頁與比較頁「看得懂」那幾樣的入口（#2263）：每次計算的短備註。只給畫面用，不碰結果檔、方案與計分。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.gui.run_notes import read_note, write_note


def _note(data_dir: Path, run_id: str) -> dict[str, str]:
    """備註與這一份什麼時候算完（同名的兩份靠它分）；結果檔不在就報錯。"""
    finished = (data_dir / "results" / f"{run_id}.json").stat().st_mtime
    return {"note": read_note(data_dir, run_id),
            "finished_text": datetime.fromtimestamp(finished).strftime("%Y-%m-%d %H:%M")}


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

    return [Route("/api/results/{run_id}/note", note, methods=["GET", "PUT"])]
