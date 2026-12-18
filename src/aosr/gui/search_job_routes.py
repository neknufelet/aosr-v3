"""02 搜擺位的網址（從 ``search_jobs`` 拆出來，那一支守 1000 行上限，#2009）：每一條網址把請求交給 :class:`SearchJobs`，
錯誤照種類換成狀態碼；門窗處置那兩條交給 ``search_openings``。"""
from __future__ import annotations

import json
from collections.abc import Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.gui.gradient_jobs import ActionRefused, LaunchFailed
from aosr.gui.placement_history import placement_history_routes
from aosr.gui.search_jobs import MEMORY_MAX as SEARCH_MEMORY_MAX, PAGE, SearchBusy, SearchJobs
from aosr.gui.search_openings import save_choices

# app.py 一行就拿到網址與搜尋工作（那一支守 1000 行上限）。
__all__ = ["SEARCH_MEMORY_MAX", "SearchJobHandlers", "SearchJobs", "search_job_routes"]


def _error(message: str, code: int, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=code)


def _answer(call: Callable[[], dict[str, object]]) -> dict[str, object] | JSONResponse:
    try:
        return call()
    except FileNotFoundError as error:
        return _error(str(error), 404)
    except SearchBusy as error:
        return _error(str(error), 409, busy=error.what)
    except ActionRefused as error:
        return _error(str(error), 409)
    except LaunchFailed as error:
        return _error(str(error), 503)
    except ValueError as error:
        return _error(str(error), 400)


class SearchJobHandlers:
    def __init__(self, jobs: SearchJobs) -> None:
        self.jobs = jobs

    async def _respond(self, call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer)

    async def _with_body(self, request: Request, call: Callable[[str, object], dict[str, object]]) -> Response:
        raw = await request.body()
        try:
            body: object = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return _error("搜尋設定不是 JSON", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: call(name, body))

    async def preview(self, request: Request) -> Response:
        return await self._with_body(request, self.jobs.preview)

    async def start(self, request: Request) -> Response:
        checked = request.query_params.get("checked")
        return await self._with_body(request, lambda name, body: self.jobs.start(name, body, checked))

    async def openings(self, request: Request) -> Response:
        """存 02 右欄選的門窗處置（#2009）：照現在的方案核過才存。"""
        return await self._with_body(request, lambda name, body: save_choices(self.jobs.data_dir, self.jobs.inputs(name)[1], body))

    async def facts(self, request: Request) -> Response:
        name = request.path_params["name"]
        return await self._respond(lambda: self.jobs.facts(name))

    async def listing(self, request: Request) -> Response:
        return await self._respond(self.jobs.listing)

    async def previous(self, request: Request) -> Response:
        return await self._respond(self.jobs.previous)

    async def room_search(self, request: Request) -> Response:
        return await self._with_body(request, self.jobs.room_search)

    async def rooms(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.rooms(job_id))

    async def room_curve(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.room_curve(job_id, trial))

    async def adopt_room(self, request: Request) -> Response:
        raw = await request.body()
        try:
            body: object = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return _error("採用候選房的資料不是 JSON", 400)
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.adopt_room(job_id, trial, body))

    async def best_curve(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.best_curve(job_id, trial))

    async def placements(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.placements(job_id))

    async def placement(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.placement(job_id, trial))

    async def item(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.get(job_id))

    async def action(self, request: Request) -> Response:
        job_id, action = request.path_params["job_id"], request.path_params["action"]
        calls = {"stop": self.jobs.stop, "resume": self.jobs.resume, "select": self.jobs.select}
        if action not in calls:
            return _error(f"不認識的動作：{action}", 404)
        call = calls[action]
        return await self._respond(lambda: call(job_id))


async def _page(request: Request) -> Response:
    return FileResponse(PAGE, media_type="text/html")


def search_job_routes(jobs: SearchJobs) -> list[Route]:
    handlers = SearchJobHandlers(jobs)
    return [Route("/search-start", _page),
            *placement_history_routes(jobs.searches, jobs.placement_history, jobs._history_held, handlers._respond),
            Route("/api/search-jobs", handlers.listing),
            Route("/api/search-jobs/previous", handlers.previous),
            Route("/api/search-jobs/schemes/{name}", handlers.facts),
            Route("/api/search-jobs/schemes/{name}/openings", handlers.openings, methods=["PUT"]),
            Route("/api/search-jobs/schemes/{name}/preview", handlers.preview, methods=["POST"]),
            Route("/api/search-jobs/schemes/{name}/start", handlers.start, methods=["POST"]),
            Route("/api/search-jobs/schemes/{name}/room-search", handlers.room_search, methods=["POST"]),
            Route("/api/search-jobs/{job_id}", handlers.item),
            Route("/api/search-jobs/{job_id}/rooms", handlers.rooms),
            Route("/api/search-jobs/{job_id}/rooms/{trial}", handlers.room_curve),
            Route("/api/search-jobs/{job_id}/rooms/{trial}/adopt", handlers.adopt_room, methods=["POST"]),
            Route("/api/search-jobs/{job_id}/best/{trial}", handlers.best_curve),
            Route("/api/search-jobs/{job_id}/placements", handlers.placements),
            Route("/api/search-jobs/{job_id}/placements/{trial}", handlers.placement),
            Route("/api/search-jobs/{job_id}/{action}", handlers.action, methods=["POST"])]
