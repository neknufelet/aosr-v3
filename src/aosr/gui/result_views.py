"""結果頁要畫的資料（反射路徑、聽位能量、低頻聲壓場）：計算行程另存在 ``views/<計算代號>.json``，這裡原樣交給網頁。

不放在 ``results/``：那個資料夾每一個 ``*.json`` 都被當成一份結果讀。封存與刪除照 ``scheme_archive.result_relatives``
跟著那一份結果走。舊的計算沒有這一份就回 404，網頁照舊只畫結果檔裡有的。
"""
from __future__ import annotations

import re
from pathlib import Path

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

RUN_ID = re.compile(r"[0-9a-f]{32}")


def views_file(data_dir: Path, run_id: str) -> Path:
    """一跑的結果頁資料放哪裡；計算行程（``jobs``）與這個入口用同一條。"""
    return data_dir / "views" / f"{run_id}.json"


def result_views_routes(data_dir: Path) -> list[Route]:
    async def item(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not RUN_ID.fullmatch(run_id):
            return JSONResponse({"error": "計算代號無效"}, status_code=400)
        # 一次讀進來再交：先查有沒有、後開檔，中間剛好被封存搬走會變 500。檔不大（約半 MB）。
        try:
            body = views_file(data_dir, run_id).read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return JSONResponse({"error": "這一跑沒有存結果頁資料（舊的計算，重算一次就有）"}, status_code=404)
        return Response(body, media_type="application/json", headers={"Cache-Control": "no-store"})

    return [Route("/api/results/{run_id}/views", item)]
