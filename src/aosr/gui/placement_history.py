"""02 的搜尋紀錄，只讀既有網頁工作與搜尋快照。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Final

from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Route

from aosr.gui.placement_rows import placement_for_trial, placement_progress, placement_rows, read_placement_progress
from aosr.gui.search_view import SEARCH_ID, search_path
from aosr.search.outer import _terminal
from aosr.search.outer_status import OuterConclusion, snapshot_of
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore

# 其他有效結論已收尾，但不代表達到細算的完成條件。
CONCLUSION_STATES: Final[dict[str, str]] = {
    "complete": "done", "user_stopped": "stopped", "search_failed": "failed", "refine_failed": "failed",
    "search_interrupted": "interrupted", "refine_interrupted": "interrupted", "search_paused_time_limit": "paused_time_limit",
}


def current_conclusion(status: SearchStatus | None) -> OuterConclusion | None:
    """搜尋或細算推進後，舊快照的結論不再適用。"""
    if status is None or status.outer.snapshot != snapshot_of(status):
        return None
    return status.outer.conclusion


def linked_folder(searches: Path, id_file: Path) -> Path | None:
    try:
        name = id_file.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    path = searches / name
    return path if SEARCH_ID.fullmatch(name) and path.is_dir() and not path.is_symlink() else None


def web_record(view: dict[str, object], folder: Path | None) -> dict[str, object]:
    try:
        progress = read_placement_progress(folder) if folder is not None else {}
    except (OSError, ValueError):
        progress = {}
    return {**view, "progress": progress}


def unavailable_record(error: Exception, **identity: object) -> dict[str, object]:
    return {**identity, "state": "unavailable", "created_at": 0, "steps": [{"error": str(error)}], "actions": {}}


def saved_folder(root: Path, search_id: str) -> Path:
    folder = search_path(root, search_id)
    if SearchStore.open(folder).settings.stage is not None:
        raise ValueError("這份紀錄屬於房型搜尋")
    return folder


def _saved_state(store: SearchStore, status: SearchStatus, held: str | None) -> str:
    stopped = store.stop_path.exists() or store.refine_stop_path.exists()
    if held == f"搜尋 {store.search_id}":
        if stopped:
            return "stopping"
        return "searching" if status.state == "running" else "finishing"
    terminal = _terminal(status, stopped)
    if terminal is not None:
        return CONCLUSION_STATES[terminal]
    conclusion = current_conclusion(status)
    if conclusion is not None:
        return CONCLUSION_STATES.get(conclusion, "concluded")
    if status.state == "paused_time_limit":
        return status.state
    if store.settings.refine is None and status.state in ("converged", "budget_exhausted"):
        return "done"  # 命令列單獨跑初搜，沒有細算也不會寫外圈結論。
    return "unavailable" if held == "" else "interrupted"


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
        state = _saved_state(store, status, held)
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
            record = unavailable_record(error, search_id=folder.name)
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

    def placement(search_id: str, trial: str) -> dict[str, object]:
        folder = saved_folder(root, search_id)
        try:
            return placement_for_trial(folder, trial)
        except (OSError, ValueError, KeyError) as error:
            return {"problem": "這組資料暫時無法顯示", "detail": str(error)}

    async def saved_placement(request: Request) -> Response:
        search_id, trial = request.path_params["search_id"], request.path_params["trial"]
        return await respond(lambda: placement(search_id, trial))

    return [Route("/search-start/runs", page), Route("/api/placement-runs", history),
            Route("/api/placement-runs/{search_id}", saved_run),
            Route("/api/placement-runs/{search_id}/placements", saved_rows),
            Route("/api/placement-runs/{search_id}/placements/{trial}", saved_placement)]
