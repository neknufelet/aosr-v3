"""02 的搜尋紀錄，只讀既有網頁工作與搜尋快照。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Route

from aosr.gui.placement_rows import placement_for_trial, placement_progress, placement_rows, read_placement_progress
from aosr.gui.search_view import SEARCH_ID, search_path
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore


def web_record(view: dict[str, object], folder: Path | None) -> dict[str, object]:
    try:
        progress = read_placement_progress(folder) if folder is not None else {}
    except (OSError, ValueError):
        progress = {}
    return {**view, "progress": progress}


def saved_folder(root: Path, search_id: str) -> Path:
    folder = search_path(root, search_id)
    if SearchStore.open(folder).settings.stage is not None:
        raise ValueError("這份紀錄屬於房型搜尋")
    return folder


def saved_record(folder: Path, held: str | None) -> dict[str, object] | None:
    store = SearchStore.open(folder)
    if store.settings.stage is not None:
        return None
    created = (folder / "project.json").stat().st_mtime
    try:
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    except (OSError, ValueError) as error:
        state, progress, steps = "unavailable", {}, [{"error": str(error)}]
    else:
        state = {"running": "interrupted", "user_stopped": "stopped",
                 "converged": "done", "budget_exhausted": "done"}.get(status.state, status.state)
        if held == f"搜尋 {folder.name}":
            state = "searching" if status.state == "running" else "finishing"
        elif held == "" and status.state == "running":
            state = "unavailable"
        progress, steps = placement_progress(store, status), [{"error": status.message}]
    return {"search_id": folder.name, "scheme_id": store.project.scheme_id, "created_at": created,
            "state": state, "progress": progress, "steps": steps, "actions": {}}


def saved_records(root: Path, linked: set[str], held: str | None) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    if not root.is_dir():
        return records
    try:
        folders = sorted(root.iterdir())
    except OSError:
        return records
    for folder in folders:
        if folder.name in linked or not SEARCH_ID.fullmatch(folder.name) or not folder.is_dir() or folder.is_symlink():
            continue
        try:
            record = saved_record(folder, held)
        except (OSError, ValueError) as error:
            record = {"search_id": folder.name, "state": "unavailable", "created_at": 0,
                      "steps": [{"error": str(error)}], "actions": {}}
        if record is not None:
            records.append(record)
    return records


def placement_history_routes(
    root: Path,
    listing: Callable[[], dict[str, object]],
    held: Callable[[], str | None],
    respond: Callable[[Callable[[], dict[str, object]]], Awaitable[Response]],
) -> list[Route]:
    async def page(request: Request) -> Response:
        return FileResponse(Path(__file__).parent / "static" / "placement_history.html", media_type="text/html")

    async def history(request: Request) -> Response:
        return await respond(listing)

    def metadata(search_id: str) -> dict[str, object]:
        record = saved_record(saved_folder(root, search_id), held())
        if record is None:
            raise ValueError("這份紀錄屬於房型搜尋")
        return record

    async def saved_run(request: Request) -> Response:
        return await respond(lambda: metadata(request.path_params["search_id"]))

    async def saved_rows(request: Request) -> Response:
        return await respond(lambda: placement_rows(saved_folder(root, request.path_params["search_id"])))

    async def saved_placement(request: Request) -> Response:
        search_id, trial = request.path_params["search_id"], request.path_params["trial"]
        return await respond(lambda: placement_for_trial(saved_folder(root, search_id), trial))

    return [Route("/search-start/runs", page), Route("/api/placement-runs", history),
            Route("/api/placement-runs/{search_id}", saved_run),
            Route("/api/placement-runs/{search_id}/placements", saved_rows),
            Route("/api/placement-runs/{search_id}/placements/{trial}", saved_placement)]
