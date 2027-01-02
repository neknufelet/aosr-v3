"""03 頁切斜牆（#2026 第三棒）：一面斜牆照它自己的座標切成矩形分區（u 沿斜牆寬、從前牆或後牆那一端量起，v 是房高）。

切法跟六面牆同一支（``zone_edit.cut_wall``：吸邊、補滿、沿用材料與散射、窄條與框外變更照擋），斜牆借一面大小一樣的牆切，
切好的分區寫回 ``scene.plan.corner_zones`` 那一角。沒切過的斜牆（整面一種材質、或跟著側牆）第一次切或選整面時，
整面變成一區蓋滿整面的矩形（老闆 12 月拍板 B：``corner_materials`` 只留給 01 的初始原牆）。

「兩邊一起畫」：座標照第一棒的 ``stage_three_plan.mirrored_corner_zones`` 抄到對面那一角（前左↔前右、後左↔後右），
對面原本配成一對的框沿用它自己的材料與做法，其餘沿用那個位置原本的那一區；兩面斜牆寬不一樣、或抄過去會改到對面框外
原本的材料或做法，就只切這一面，講一句白話。

斜牆寬改了（01 改切角）：分區照比例縮放，外緣照樣貼齊；那一角不再切出斜牆，分區拿掉並講一句。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Final, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.geometry.shoebox import Room
from aosr.gui.wall_words import CORNER_WORDS
from aosr.gui.zone_edit import MAX_BOXES, MIN_SIDE_M, WHOLE_WALL_KEY, CutBox, ZoneCutError, cut_wall, draft_room
from aosr.geometry.plan_zones import corner_zone_spans
from aosr.geometry.report_plan import (
    CornerName, PlanCorner, RoomPlan, corner_widths, corner_zone_text, plan_input_text, plan_limits, room_dimension_text,
    shell_snap_m,
)
from aosr.geometry.report_surfaces import RectangleZone
from aosr.geometry.zone_fill import FILL_PREFIX, is_fill_id
from aosr.reporting.stage_three_plan import MIRROR_CORNER, mirrored_corner_zones

# 整面斜牆變成一區時那一區的代號（自動補滿的那一種，畫面照樣叫整面那一塊的號碼）。
WHOLE_CORNER_ID: Final = f"{FILL_PREFIX}1"
# 借來切的那一面：x0 的大小是（Ly, Lz），把 Ly 換成斜牆寬就是一面跟斜牆一樣大的牆。
_STAND_IN: Final = "x0"
NOT_CUT: Final = "這一角沒有切出斜牆，先在「房間方案輸入」把這一角切出來"
_SHAPE: Final = "這一面斜牆的分區資料不完整，網頁讀不出來；請重新打開方案"


class CornerCutError(ValueError):
    """切不成：給畫面的一句白話與要畫紅虛線的窄條（斜牆座標）。"""

    def __init__(self, message: str, thin: Sequence[tuple[tuple[float, float], tuple[float, float]]] = ()) -> None:
        super().__init__(message)
        self.thin = tuple(thin)


class CornerCut(BaseModel):
    """一次切一面斜牆：整份方案（表單現在的樣子）、哪一角、這一面所有畫的框；``mirror`` 是「兩邊一起畫」開著。"""

    model_config = ConfigDict(extra="forbid")
    scheme: dict[str, object]
    corner: CornerName
    boxes: list[CutBox] = Field(max_length=MAX_BOXES)
    mirror: bool = False
    zone_settings: dict[str, dict[str, object]] | None = None


def _plan(document: Mapping[str, object]) -> tuple[RoomPlan, Room, dict[str, float]]:
    room = draft_room(cast(dict[str, object], document))
    scene = document.get("scene")
    raw = scene.get("plan") if isinstance(scene, Mapping) else None
    try:
        plan = RoomPlan.model_validate(raw)
    except ValidationError as exc:
        raise CornerCutError("房間的平面還沒填好，切不了斜牆；先把「房間方案輸入」的切角填好") from exc
    return plan, room, corner_widths(plan, room)


def _side_entry(document: Mapping[str, object], plan: RoomPlan, room: Room, corner: str) -> dict[str, object]:
    """沒自己給材質的斜牆跟著它那一側的側牆：整面一區那一份材料（散射不帶，沒帶就照側牆）。"""
    scene = cast(Mapping[str, object], document["scene"])
    zones = scene.get("surface_zones_by_wall")
    side = plan.frame(room).box_wall(corner)
    entries = zones.get(side) if isinstance(zones, Mapping) else None
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict) or "material" not in entries[0]:
        raise CornerCutError(_SHAPE)
    return {"area": "whole_wall", "material": deepcopy(entries[0]["material"])}


def corner_entries(document: Mapping[str, object], corner: str) -> list[dict[str, object]]:
    """這一面斜牆現在的分區（網頁表單的寫法）：分了區照 ``corner_zones``；整面一種材質照 ``corner_materials``；
    都沒有就跟著側牆的整面一區。"""
    plan, room, _ = _plan(document)
    raw_plan = cast(Mapping[str, object], cast(Mapping[str, object], document["scene"])["plan"])
    zones = raw_plan.get("corner_zones")
    if isinstance(zones, Mapping) and isinstance(zones.get(corner), list) and zones[corner]:
        return [deepcopy(cast(dict[str, object], entry)) for entry in cast(list[object], zones[corner])]
    whole = raw_plan.get("corner_materials")
    item = whole.get(corner) if isinstance(whole, Mapping) else None
    if isinstance(item, Mapping) and "material" in item:
        found: dict[str, object] = {"area": "whole_wall", "material": deepcopy(item["material"])}
        if item.get("scattering") is not None:
            found["scattering"] = deepcopy(item["scattering"])
        return [found]
    return [_side_entry(document, plan, room, corner)]


def _stand_in(entries: list[dict[str, object]], width: float, height: float) -> dict[str, object]:
    return {"scene": {"room_m": {"Lx": 1.0, "Ly": width, "Lz": height}, "surface_zones_by_wall": {_STAND_IN: entries}}}


def _plain(exc: ZoneCutError) -> CornerCutError:
    """借來那一面的訊息會寫牆的代號；斜牆換成白話（不露代號）。"""
    thin = [(box.u_m, box.v_m) for box in (*exc.thin, *exc.outside)]
    if exc.thin:
        return CornerCutError(f"補滿後會剩一條比最小邊 {MIN_SIDE_M:g} 公尺還窄的窄條；請把框貼齊斜牆邊或鄰框，"
                              f"或離開至少 {MIN_SIDE_M:g} 公尺（紅色虛線是太窄的那幾條）", thin)
    if exc.outside:
        return CornerCutError("這樣切會改到框外別的區的材料或做法；請把框畫在同一種材料裡", thin)
    text = str(exc)
    if "最小邊" in text:
        return CornerCutError(f"框的寬或高不到最小邊 {MIN_SIDE_M:g} 公尺")
    if FILL_PREFIX in text and "自動補滿" in text:
        return CornerCutError(f"畫的框代號不能是 {FILL_PREFIX} 接數字（那是自動補滿用的）")
    return CornerCutError("框超出這面斜牆或互相重疊，請移開一點")


def _as_rectangles(cut: dict[str, object], width: float, height: float) -> dict[str, object]:
    """借來那一面切回整面一區時，斜牆改成一區蓋滿整面的矩形（代號 :data:`WHOLE_CORNER_ID`）。"""
    zones = cast(list[dict[str, object]], cut["zones"])
    if len(zones) != 1 or zones[0].get("area") != "whole_wall":
        return cut
    inherited = cast(dict[str, str], cut["inherited"])
    surface = {key: value for key, value in zones[0].items() if key != "area"}
    return {"zones": [{"area": "rectangle", "id": WHOLE_CORNER_ID, "u_m": [0.0, width], "v_m": [0.0, height], **surface}],
            "filled_ids": [WHOLE_CORNER_ID], "inherited": {WHOLE_CORNER_ID: inherited.get(WHOLE_WALL_KEY, WHOLE_WALL_KEY)}}


def cut_corner(document: Mapping[str, object], corner: str, boxes: Sequence[CutBox],
               settings: Mapping[str, Mapping[str, object]] | None = None) -> dict[str, object]:
    """切一面斜牆，回 ``zones``（這一角新的分區，都是矩形）、``filled_ids``、``inherited``（同六面牆的切法）。"""
    _, room, widths = _plan(document)
    if corner not in widths:
        raise CornerCutError(NOT_CUT)
    width, height = widths[corner], room.Lz
    entries = corner_entries(document, corner)
    try:
        cut = cut_wall(_stand_in(entries, width, height), _STAND_IN, boxes,
                       {_STAND_IN: settings[corner]} if settings and corner in settings else None)
    except ZoneCutError as exc:
        raise _plain(exc) from exc
    return _as_rectangles(cut, width, height)


type _Span = tuple[tuple[float, float], tuple[float, float]]


def _center_key(entries: Sequence[dict[str, object]], u: float, v: float) -> tuple[str, dict[str, object]]:
    """對面那一角原本在這一點的那一區（代號、材料與散射）。"""
    for entry in entries:
        if entry.get("area") == "whole_wall":
            return WHOLE_WALL_KEY, entry
        (u0, u1), (v0, v1) = cast(_Span, (entry["u_m"], entry["v_m"]))
        if u0 <= u <= u1 and v0 <= v <= v1:
            return cast(str, entry["id"]), entry
    return WHOLE_WALL_KEY, entries[0]


def _span(entry: Mapping[str, object], width: float, height: float) -> _Span:
    if entry.get("area") == "whole_wall":
        return (0.0, width), (0.0, height)
    u, v = cast(list[float], entry["u_m"]), cast(list[float], entry["v_m"])
    return (u[0], u[1]), (v[0], v[1])


def _key(entry: Mapping[str, object]) -> str:
    return WHOLE_WALL_KEY if entry.get("area") == "whole_wall" else cast(str, entry["id"])


def _look(entry: Mapping[str, object]) -> tuple[object, object]:
    return entry.get("material"), entry.get("scattering")


def _paired(document: Mapping[str, object], corner: str, before: Sequence[dict[str, object]],
            widths: Mapping[str, float], height: float) -> dict[str, str]:
    """這一角改前畫的每一個框（不含自動補的）→ 對面那一角跟它剛好鏡像的那一個舊框的代號（兩邊原本就配成一對的）。
    只認位置、不認代號：對面剛好有一個同名卻在別處的框，不算一對（不然要放過的正是要被蓋掉的那一塊）。"""
    tol, twin = plan_limits().tolerance_m, MIRROR_CORNER[corner]
    found: dict[str, str] = {}
    for entry in corner_entries(document, corner):
        if entry.get("area") == "whole_wall" or is_fill_id(_key(entry)):
            continue
        (u0, u1), v = _span(entry, widths[corner], height)
        moved = tuple(widths[twin] if abs(value - widths[corner]) <= tol else value for value in (u0, u1))
        for old in before:
            if old.get("area") == "whole_wall" or is_fill_id(_key(old)):
                continue
            (a0, a1), b = _span(old, widths[twin], height)
            if all(abs(x - y) <= tol for x, y in zip((*moved, *v), (a0, a1, *b))):
                found[_key(entry)] = _key(old)
    return found


def _untouched(document: Mapping[str, object], corner: str, source: Mapping[str, object],
               width: float, height: float) -> tuple[set[str], set[str]]:
    """這一刀沒動到的框（不含自動補的）：改後還在改前同一個位置（只認位置、同 :func:`_paired` 的容差）。回（改後的代號、
    改前的代號）。這幾個框鏡過去不算這一次畫的，框外比對照樣要比（#2063 R2 擋項 B：修前這一角原本就有、跟對面不對稱的
    舊框也一起放過，對面那一塊原本貼的棉被換成搜尋、照樣回成功）。"""
    tol = plan_limits().tolerance_m
    before = [(_key(entry), _span(entry, width, height)) for entry in corner_entries(document, corner)
              if entry.get("area") != "whole_wall" and not is_fill_id(_key(entry))]
    filled = set(cast(list[str], source["filled_ids"]))
    after = [(cast(str, zone["id"]), _span(zone, width, height)) for zone in cast(list[dict[str, object]], source["zones"])
             if zone["id"] not in filled]
    same = [(new, old) for new, (nu, nv) in after for old, (ou, ov) in before
            if all(abs(x - y) <= tol for x, y in zip((*nu, *nv), (*ou, *ov)))]
    return {new for new, _ in same}, {old for _, old in same}


def _loses(before: Sequence[dict[str, object]], after: Sequence[dict[str, object]], inherited: Mapping[str, str],
           settings: Mapping[str, object], spared: Sequence[_Span], size: tuple[float, float]) -> bool:
    """抄到對面之後，``spared``（這一刀新增、搬動的框鏡過去的位置，與跟這一角搬走、刪掉的框配成一對的舊框）以外有沒有哪裡的
    材料、散射或做法變了
    （同直牆 ``zone_edit.changes_outside`` 的逐格比中心，另比 03 記的做法；斜牆直接比，不借直牆的尺寸）。"""
    width, height = size
    spans = [_span(entry, width, height) for entry in (*before, *after)]
    us = sorted({0.0, width, *(edge for span in (*spans, *spared) for edge in span[0])})
    vs = sorted({0.0, height, *(edge for span in (*spans, *spared) for edge in span[1])})

    def at(entries: Sequence[dict[str, object]], u: float, v: float) -> dict[str, object] | None:
        for entry in entries:
            (a, b), (c, d) = _span(entry, width, height)
            if a < u < b and c < v < d:
                return entry
        return None

    for (u0, u1), (v0, v1) in ((pair_u, pair_v) for pair_u in zip(us, us[1:]) for pair_v in zip(vs, vs[1:])):
        u, v = (u0 + u1) / 2, (v0 + v1) / 2
        if any(a < u < b and c < v < d for (a, b), (c, d) in spared):
            continue
        old, new = at(before, u, v), at(after, u, v)
        if old is None or new is None:
            continue
        came_from = inherited.get(_key(new), _key(new))
        if _look(old) != _look(new) or settings.get(_key(old)) != settings.get(came_from):
            return True
    return False


def mirror_corner(document: Mapping[str, object], corner: str, source: dict[str, object],
                  settings: Mapping[str, Mapping[str, object]] | None = None) -> dict[str, object] | str:
    """「兩邊一起畫」：這一角切好的分區照左右鏡射抄到對面那一角（座標照 ``mirrored_corner_zones``）。對面原本跟這一角
    配成一對的框沿用它自己的材料與做法，其餘照那個位置原本的那一區。抄不過去（對面沒切斜牆、兩面寬不一樣），或抄過去
    會改到框外原本的材料、散射或 03 記的做法（``settings`` 要帶對面那一角的），回一句白話、只切這一面
    （同直牆「翻過去重切對面時，會改到框外別的區的材料」；修前照中心點認材料，對面框外貼的東西被默默蓋掉，#2063 R1 第 4 項）。"""
    _, room, widths = _plan(document)
    twin = MIRROR_CORNER[corner]
    if twin not in widths:
        return f"對面那一角沒有斜牆，只切了{CORNER_WORDS[corner]}"
    cells = tuple(RectangleZone.model_construct(area="rectangle", id=cast(str, zone["id"]),
                                                u_m=cast(tuple[float, float], tuple(cast(list[float], zone["u_m"]))),
                                                v_m=cast(tuple[float, float], tuple(cast(list[float], zone["v_m"]))))
                  for zone in cast(list[dict[str, object]], source["zones"]))
    try:
        mirrored = mirrored_corner_zones(cells, source_width_m=widths[corner], target_width_m=widths[twin])
    except ValueError:
        return f"{CORNER_WORDS[twin]}跟這一面寬度不一樣，只切了{CORNER_WORDS[corner]}"
    before = corner_entries(document, twin)
    by_key = {_key(entry): entry for entry in before}
    filled_ids = cast(list[str], source["filled_ids"])
    paired = _paired(document, corner, before, widths, room.Lz)
    zones: list[dict[str, object]] = []
    inherited: dict[str, str] = {}
    for cell in mirrored:
        key = None if cell.id in filled_ids else paired.get(cell.id)
        if key is None:
            key, _ = _center_key(before, (cell.u_m[0] + cell.u_m[1]) / 2, (cell.v_m[0] + cell.v_m[1]) / 2)
        surface = {name: deepcopy(value) for name, value in by_key[key].items() if name in ("material", "scattering")}
        zones.append({"area": "rectangle", "id": cell.id, "u_m": list(cell.u_m), "v_m": list(cell.v_m), **surface})
        inherited[cell.id] = key
    # 放過的只有這一刀真的新增、搬動的框，與跟這一角搬走或刪掉的框配成一對的對面舊框；沒動到的框鏡過去照樣比框外。
    kept_new, kept_old = _untouched(document, corner, source, widths[corner], room.Lz)
    spared = [(cell.u_m, cell.v_m) for cell in mirrored if cell.id not in filled_ids and cell.id not in kept_new]
    spared += [_span(by_key[key], widths[twin], room.Lz) for mine, key in paired.items() if mine not in kept_old]
    if _loses(before, zones, inherited, (settings or {}).get(twin) or {}, spared, (widths[twin], room.Lz)):
        return (f"{CORNER_WORDS[twin]}原本的分區跟這一刀對不上，抄過去會改掉框外原本的材料或做法；"
                f"只切了{CORNER_WORDS[corner]}，{CORNER_WORDS[twin]}要的話請自己畫")
    filled = [cell.id for cell in mirrored if cell.id in filled_ids]
    return {"zones": zones, "filled_ids": filled, "inherited": inherited}


def _at(value: float, old: float, new: float) -> float:
    """照比例換算一條邊；原本貼著外緣的那一條正好落在新的外緣。"""
    return new if value == old else value * new / old


def _removed(plan: RoomPlan, corner: str) -> bool:
    """這一角的切角真的拿掉了（有一條腿歸零，引擎照「有一邊是零」當沒切）。斜邊短於最短牆長、兩條腿都還在的不算：
    那是還沒改完或改太短，分區留著，平面檢查會講（#2063 R1 第 1 項）。"""
    cut = cast(PlanCorner, getattr(plan, corner))
    tolerance = plan_limits().tolerance_m
    return cut.along_end_m <= tolerance or cut.along_side_m <= tolerance


def _too_narrow(plan: RoomPlan, room: Room, changed: Mapping[str, Mapping[str, Mapping[str, list[float]]]]) -> str | None:
    """縮放後過不了存檔那一支斜牆分區檢查（``corner_zone_text``：蓋滿、不重疊、造殼不會併掉；門檻照引擎、不放寬）的
    那一角，回一句白話（只寫「左前斜牆」這種叫法）；都過得了回 None。修前照縮、存檔才 422、還露出英文角名（#2063 R1 第 7 項）。"""
    widths, snap = corner_widths(plan, room), shell_snap_m()
    for corner, cells in (plan.corner_zones or {}).items():
        moved = changed.get(str(corner))
        if moved is None:
            continue
        scaled = tuple(cell.model_copy(update={"u_m": tuple(moved[cell.id]["u_m"]), "v_m": tuple(moved[cell.id]["v_m"])})
                       for cell in cells)
        if corner_zone_text(plan.model_copy(update={"corner_zones": {corner: scaled}}), room) is None:
            continue
        lost = [name for name, span in corner_zone_spans(scaled, widths[corner], room.Lz, snap).items() if span is None]
        where = f"的 {'、'.join(lost)} 區會窄到不到 {2.0 * snap:g} 公尺、房間殼會把它併掉" if lost else "的分區縮放後蓋不滿整面"
        return f"{CORNER_WORDS[str(corner)]}{where}，這一次沒有改；請先在 03 把那一區加寬或併進隔壁區"
    return None


def resized_corners(document: Mapping[str, object]) -> dict[str, object]:
    """斜牆寬或房高改了（01 改切角、改房間）：每一角分區照比例縮放到新的寬與高（外緣照樣貼齊）；那一角的切角拿掉了，
    分區拿掉（``dropped``）。都沒變回空的。縮放後有一區窄到造殼會併掉（或蓋不滿）就整次不改、回 ``refused`` 一句白話。

    平面或房間尺寸還不合法時（例如切角太長、前牆剩不到最短牆長）一律不動：那時引擎量不出斜牆寬，不能拿來判哪一角
    取消了斜牆；分區與 03 的做法都留著，等改回合法再照新的寬縮放（#2063 R1 第 1 項：修前暫時改太長再改回，四角的分區
    與做法全被清掉）。"""
    plan, room, widths = _plan(document)
    changed: dict[str, object] = {}
    dropped: list[str] = []
    if plan.corner_zones and (plan_input_text(plan, room) is not None or room_dimension_text(room) is not None):
        return {"zones": changed, "dropped": dropped}
    for corner, cells in (plan.corner_zones or {}).items():
        if corner not in widths:
            if _removed(plan, corner):
                dropped.append(str(corner))
            continue
        old_w = max(cell.u_m[1] for cell in cells)
        old_h = max(cell.v_m[1] for cell in cells)
        width, height = widths[corner], room.Lz
        if (old_w, old_h) == (width, height):
            continue
        changed[str(corner)] = {cell.id: {"u_m": [_at(cell.u_m[0], old_w, width), _at(cell.u_m[1], old_w, width)],
                                          "v_m": [_at(cell.v_m[0], old_h, height), _at(cell.v_m[1], old_h, height)]}
                                for cell in cells}
    refused = _too_narrow(plan, room, cast(dict[str, dict[str, dict[str, list[float]]]], changed))
    if refused is not None:
        return {"zones": {}, "dropped": [], "refused": refused}
    return {"zones": changed, "dropped": dropped,
            **({"message": "、".join(CORNER_WORDS[name] for name in dropped) + "不再切出斜牆，那一面的分區拿掉了"}
               if dropped else {})}


async def corner_zone_cut(request: Request) -> Response:
    try:
        body = CornerCut.model_validate(await request.json())
    except (ValidationError, ValueError):
        return JSONResponse({"error": "切斜牆的請求格式不完整：要有方案、哪一角與畫的框"}, status_code=400)
    try:
        cut = cut_corner(body.scheme, body.corner, body.boxes, body.zone_settings)
        walls: dict[str, object] = {body.corner: cut}
        reply: dict[str, object] = {"walls": walls}
        if body.mirror:
            twin = mirror_corner(body.scheme, body.corner, cut, body.zone_settings)
            if isinstance(twin, str):
                reply["message"] = twin
            else:
                walls[MIRROR_CORNER[body.corner]] = twin
        return JSONResponse(reply)
    except (CornerCutError, ZoneCutError) as exc:
        thin = exc.thin if isinstance(exc, CornerCutError) else ()
        return JSONResponse({"error": str(exc), "display_error": str(exc),
                             "thin": [{"u_m": list(u), "v_m": list(v)} for u, v in thin]}, status_code=400)


async def corner_zone_resize(request: Request) -> Response:
    try:
        document = await request.json()
        if not isinstance(document, dict):
            raise CornerCutError(_SHAPE)
        return JSONResponse(resized_corners(document))
    except (CornerCutError, ZoneCutError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def corner_zone_routes() -> list[Route]:
    return [Route("/api/corner-zone-cut", corner_zone_cut, methods=["POST"]),
            Route("/api/corner-zone-resize", corner_zone_resize, methods=["POST"])]
