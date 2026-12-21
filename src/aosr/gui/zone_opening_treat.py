"""03 貼什麼替門窗那一區選可拆的做法（#2010；後端判法 #1979、#1985）：原樣、厚窗簾、軌道活動板、門面貼板。

分區頁換材料（``zone_modes``）不記「處置之前那一片門窗」：掛了窗簾或活動板之後再改回原樣，沒指原方案就找不回原本的玻璃。
這一條入口直接用 ``opening_treatments.treat_openings``（第二階段同一支），回那一區換好的材料與要存進設計設定的門窗紀錄
（裡面記著處置之前那一片），網頁原地換進方案。判准不准、認不認得出是門窗，全照 ``opening_lock`` 那一套，這裡不另訂；
只多一條：這一條入口給門的只有原樣、厚簾、門面貼板，軌道活動板只給窗，門上已經存了活動板紀錄的舊方案照舊讀得回（第 1 輪 F6）；
紀錄要跟那一區現在的材料對得上（照紀錄再掛一次那一片活動板，得到的就是現在的材料）才算，裸木門自己帶一份紀錄不算（第 2 輪 F6）。
讀使用者材料庫與原方案檔之前先過 :mod:`aosr.gui.own_files`（沿路有連結就拒收、白話講）。

解鎖封窗不走這裡：那是使用者明說要固定構造，照分區頁換材料那一條送、帶著解鎖的紀錄。鎖回時先用這一條放回原樣。
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.gui.material_editor import user_library_path
from aosr.gui.opening_contract import TREATMENT_WORDS, OpeningTreatment, OpeningZone, removable_words
from aosr.gui.opening_treatments import OpeningTreatmentError, treat_openings
from aosr.gui.own_files import LinkedFile, own_files, scheme_files
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.gui.zone_limits import zone_words
from aosr.gui.zone_modes import WallName, ZoneMaterialError, ZoneMaterialHandlers, ZoneScene, request_problem, zone_material_routes
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.reporting.scheme import Scheme

_GENERAL = "門窗做法的請求格式不完整：要有方案、哪一面、哪一區與選了哪一種做法"


class OpeningTreatRequest(BaseModel):
    """一區門窗選一種可拆做法：整份方案（網頁表單現在的樣子）、設計設定指的原方案、哪一面哪一區、做法、之前存的門窗紀錄。"""

    model_config = ConfigDict(extra="forbid")
    scheme: dict[str, object]
    original_scheme_id: str | None = None
    wall: WallName
    zone: str = Field(min_length=1)
    treatment: OpeningTreatment
    opening: OpeningZone | None = None


def _zone_in(scheme: Scheme, wall: str, key: str) -> SurfaceZone:
    cells = (scheme.scene.surface_zones_by_wall or {}).get(wall, ())
    return next(item for item in cells if isinstance(item, RectangleZone) and item.id == key
                or not isinstance(item, RectangleZone) and key == WHOLE_WALL_KEY)


def _panel_agreed(scene: ZoneScene, body: OpeningTreatRequest) -> bool:
    """之前存的門窗紀錄裡，這一扇已經說好用軌道活動板（``opening_contract`` 門上活動板的相容約定），而且那一區現在真的掛著
    紀錄那一片：照紀錄再掛一次，得到的材料跟現在一樣（第 2 輪 F6：請求自己帶的紀錄不能單獨證明歷史）。"""
    record = body.opening
    if record is None or record.treatment.kind != "sliding_panel":
        return False
    try:
        again, _ = treat_openings(scene.scheme, {body.wall: {body.zone: record.treatment}}, scene.entries,
                                  records={body.wall: {body.zone: record}}, original=scene.original_walls)
    except OpeningTreatmentError:
        return False
    return _zone_in(again, body.wall, body.zone).material == _zone_in(scene.scheme, body.wall, body.zone).material


def _dumped(record: OpeningZone) -> dict[str, object]:
    return record.model_dump(mode="json")


def treat_one(handlers: ZoneMaterialHandlers, body: OpeningTreatRequest) -> dict[str, object]:
    """回 ``{material, scattering?, opening}``：那一區換好的材料、它帶的散射（沒有就不帶這一格）、要存的門窗紀錄。"""
    # 讀使用者材料庫與原方案檔之前先核沒有往外連（第 1 輪 F6，判法同細算資料夾的 own_path）。
    original = [] if body.original_scheme_id is None else scheme_files(handlers.data_dir, body.original_scheme_id)[:1]
    try:
        own_files(handlers.data_dir, [user_library_path(handlers.data_dir), *original])
    except LinkedFile as exc:
        raise ZoneMaterialError(str(exc)) from exc
    scene = handlers._scene(body.scheme, body.original_scheme_id)
    wall: str = body.wall
    records: dict[str, dict[str, OpeningZone]] = {} if body.opening is None else {wall: {body.zone: body.opening}}
    try:
        treated, made = treat_openings(scene.scheme, {body.wall: {body.zone: body.treatment}}, scene.entries,
                                       records=records, original=scene.original_walls)
    except OpeningTreatmentError as exc:
        raise ZoneMaterialError(f"{zone_words(body.wall, body.zone, scene.names)}：{exc}") from exc
    if made[body.wall][body.zone].kind == "door" and body.treatment.kind == "sliding_panel" and not _panel_agreed(scene, body):
        # 03 給門的只有原樣、厚簾、門面貼板（Florian 12-16）；門上已經說好的活動板（舊方案存的紀錄）照舊讀得回、換得了板。
        raise ZoneMaterialError(f"{zone_words(body.wall, body.zone, scene.names)}：門的可拆做法是{removable_words('door')}，"
                                f"「{TREATMENT_WORDS['sliding_panel']}」只給窗")
    zone = _zone_in(treated, body.wall, body.zone)
    result: dict[str, object] = {"material": zone.material.model_dump(mode="json"), "opening": _dumped(made[body.wall][body.zone])}
    if zone.scattering is not None:
        result["scattering"] = zone.scattering.model_dump(mode="json")
    return result


def zone_opening_routes(data_dir: Path, lock: AbstractContextManager[object], *, capabilities: CapabilityTable,
                        directivity: DirectivityDefaults) -> list[Route]:
    handlers = ZoneMaterialHandlers(data_dir, lock, capabilities=capabilities, directivity=directivity)

    async def treat(request: Request) -> Response:
        try:
            body = OpeningTreatRequest.model_validate(await request.json())
        except ValueError as exc:  # 格式檢查的 ValidationError 也是 ValueError
            return JSONResponse({"error": request_problem(exc, _GENERAL)}, status_code=400)
        try:
            return JSONResponse(await run_in_threadpool(treat_one, handlers, body))
        except ZoneMaterialError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)

    return [Route("/api/zone-opening/treat", treat, methods=["POST"])]


def zone_change_routes(data_dir: Path, lock: AbstractContextManager[object], *, capabilities: CapabilityTable,
                       directivity: DirectivityDefaults) -> list[Route]:
    """分區頁換材料的兩條入口一起登記：換一區、一批（``zone_modes``）與門窗的可拆做法（這一支）；
    切斜牆（#2026 第三棒，``corner_zone_edit``）也在這裡登記。"""
    from aosr.gui.corner_zone_edit import corner_zone_routes

    return [*zone_material_routes(data_dir, lock, capabilities=capabilities, directivity=directivity),
            *zone_opening_routes(data_dir, lock, capabilities=capabilities, directivity=directivity),
            *corner_zone_routes()]
