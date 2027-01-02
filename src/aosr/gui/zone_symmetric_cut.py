"""「切成左右一樣」（#2174）：左右兩面牆都能貼的地方切成同位置的一對一對，只有一面能貼的切成剩餘。只算不寫。

- 牆有多長照引擎建的房間殼（``plan_walls`` 的真牆段）：短到被引擎併掉的切角不扣，真的切掉的那一截另列「牆外」。
- 哪一區能動照全房分類（``zone_tally``）：交給程式挑的與初始材質能動；門窗、指定材料、看不出原牆的一律原框原樣留著。
  門窗交給程式挑處置時分類是程式挑，所以另外照限制判決的門窗記號與設計設定的門窗紀錄認。
- 兩面牆所有區的邊合成一張格子，差在配對容差內的當同一條、各牆照自己原來的座標。人畫的區各自保住界線；
  自動補滿的區材料與做法都一樣才併。切由 ``zone_edit.cut_wall`` 做，材料、散射係數與做法照它的沿用規則跟著來源走。
- 切不下去（有一條不到最小邊、沒有同位置、殼不對稱……）回一句白話原因，不回切法。

剩餘要不要貼由網頁按「確定」時用既有的「初始材質」寫進去；這裡不碰設計設定、不多存檔欄位。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

from pydantic import TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.geometry.plan_walls import CORNERS
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme
from aosr.gui.wall_words import OPPOSITE
from aosr.gui.zone_areas import ZoneAreas, zone_areas
from aosr.gui.zone_cut_surfaces import surface_key
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.gui.zone_edit import EDGE_MERGE_TOL, MAX_BOXES, MIN_SIDE_M, CutBox, WallName, ZoneCutError, cut_wall
from aosr.gui.zone_symmetry import (
    PAIR_WITHIN_M, SIDES_NOT_MIRRORED, Frame, Span, ZoneFrame, _ID_TOO_LONG, _shell_differs, symmetry_axis,
)
from aosr.geometry.report_surfaces import SurfaceZone
from aosr.geometry.zone_fill import is_fill_id
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import plan_limits

Role = Literal["pair", "rest", "outside", "held"]
Cell = tuple[int, int]
Block = tuple[int, int, int, int]  # 格子的起訖：u 起、u 訖（不含）、v 起、v 訖（不含）
Judge = Callable[[dict[str, object], object], Mapping[str, object]]
_ZONES: TypeAdapter[tuple[SurfaceZone, ...]] = TypeAdapter(tuple[SurfaceZone, ...])
_HELD_WORDS: Final = {"fixed": "指定", "unknown": "待確認"}
_FREE_KINDS: Final = ("search", "keep")
ALREADY: Final = "左右兩面牆已經切得一樣，不用再切。"
WALLS_TOO_SHORT: Final = "房間的牆推得太裡面或切角切得太大，算不出側牆剩多長；請先回 01 改房間形狀。"
NOTHING_SHARED: Final = "左右兩面牆沒有同一個位置都能貼的地方，切不出一對。"
_ALIGN: Final = f"請把兩面牆的門窗或分區的邊對齊，或錯開 {MIN_SIDE_M:g} 公尺以上，再按一次。"


class SymmetricCutError(ValueError):
    """切不下去：訊息就是給人看的那一句。"""


@dataclass(frozen=True)
class _Old:
    """切之前的一區。``held`` 是原樣留著的那一塊叫什麼（門、窗、指定……）；空的就是能動。``surface`` 是材料加做法。"""

    key: str
    u: Span
    v: Span
    held: str
    surface: str

    @property
    def label(self) -> str:
        """同一個字才准併成一塊：人畫的區各算各的，自動補滿與整面照材料加做法。"""
        return self.surface if self.key == WHOLE_WALL_KEY or is_fill_id(self.key) else f"@{self.key}"


@dataclass(frozen=True)
class _Side:
    """一面側牆：切之前的區，與引擎真的建出來的那一段（這一面自己的 u，公尺）。"""

    wall: str
    zones: tuple[_Old, ...]
    span: Span

    def at(self, u: float, v: float) -> _Old:
        return next(zone for zone in self.zones if zone.u[0] <= u <= zone.u[1] and zone.v[0] <= v <= zone.v[1])


@dataclass(frozen=True)
class _Piece:
    role: Role
    u: Span
    v: Span
    source: _Old
    pair: int = 0  # 成對的第幾對（從 1 起）；其餘是 0


def _real_span(scheme: Scheme, wall: str, length: float) -> Span:
    """這一面側牆真的在的那一段；沒有平面就是整面。平面的前牆不一定是聽的那一面：照外框的牆名找，不認平面自己的左右。"""
    plan = scheme.scene.plan
    if plan is None:
        return 0.0, length
    room = scheme.scene.room_m
    frame, along = plan.frame(room), 1 if wall[0] == "x" else 0
    try:
        edges = plan.plan_walls(room).edges(plan_limits())
    except ValueError as exc:
        raise SymmetricCutError(WALLS_TOO_SHORT) from exc
    ends = [frame.to_room(point)[along] for edge in edges if edge.wall not in CORNERS and frame.box_wall(edge.wall) == wall
            for point in (edge.start, edge.end)]
    if not ends:
        raise SymmetricCutError(WALLS_TOO_SHORT)
    low, high = min(ends), max(ends)
    return 0.0 if abs(low) <= EDGE_MERGE_TOL else low, length if abs(high - length) <= EDGE_MERGE_TOL else high


def _entries(document: Mapping[str, object], wall: str) -> list[dict[str, object]]:
    """這一面在草稿裡的分區。照草稿讀：六面都是整面固定阻抗時，方案模型會折成六個數字，那裡就沒有分區了。"""
    by_wall = cast(Mapping[str, object], document["scene"]).get("surface_zones_by_wall")
    found = by_wall.get(wall) if isinstance(by_wall, Mapping) else None
    if not found:
        raise SymmetricCutError("左右兩面牆還沒有材料，請先回 01 把六面都填好。")
    return cast(list[dict[str, object]], found)


def _side(scheme: Scheme, frame: Frame, wall: str, document: Mapping[str, object], design: object, judged: Mapping[str, object]) -> _Side:
    width, height = frame.sizes[wall]
    tally = cast(Mapping[str, Mapping[str, Mapping[str, str]]], judged["zone_tally"])[wall]
    marks = cast(Mapping[str, Mapping[str, object]], judged.get("openings") or {}).get(wall, {})
    settings = _settings(design).get(wall, {})
    zones = []
    for entry in _entries(document, wall):
        key, u, v = WHOLE_WALL_KEY, (0.0, width), (0.0, height)
        if entry["area"] == "rectangle":
            key, u, v = cast(str, entry["id"]), *(cast(Span, tuple(cast(list[float], entry[name]))) for name in ("u_m", "v_m"))
        tag, setting = tally[key], settings.get(key)
        opening = key in marks or (isinstance(setting, Mapping) and setting.get("opening") is not None)
        held = tag.get("special", "門窗") if opening or tag["kind"] == "opening" else _HELD_WORDS.get(tag["kind"], "")
        assert held or tag["kind"] in _FREE_KINDS
        surface = {"material": entry["material"], "scattering": entry.get("scattering")}
        zones.append(_Old(key, u, v, held, surface_key(key, surface, settings)))
    return _Side(wall, tuple(zones), _real_span(scheme, wall, width))


def _settings(design: object) -> Mapping[str, Mapping[str, object]]:
    zones = design.get("zones") if isinstance(design, Mapping) else None
    return zones if isinstance(zones, Mapping) else {}


def _distinct(edges: Iterable[float]) -> list[float]:
    found: list[float] = []
    for edge in sorted(edges):
        if not found or edge - found[-1] > EDGE_MERGE_TOL:
            found.append(edge)
    return found


def _lines(first: Iterable[float], second: Iterable[float]) -> list[tuple[float, float]]:
    """兩面牆的邊合成同一組格線，每一條是（第一面的座標, 第二面的座標）。差在配對容差內的是同一條、各留各的座標；
    只有一面有的，另一面照抄。一條邊旁邊有兩條都在容差內時只跟近的那一條併。"""
    left, right = _distinct(first), _distinct(second)
    merged: list[tuple[float, float]] = []
    while left and right:
        gap = abs(left[0] - right[0])
        nearer = (len(left) > 1 and abs(left[1] - right[0]) < gap) or (len(right) > 1 and abs(left[0] - right[1]) < gap)
        if gap <= PAIR_WITHIN_M + EDGE_MERGE_TOL and not nearer:
            merged.append((left.pop(0), right.pop(0)))
            continue
        edge = (left if left[0] < right[0] else right).pop(0)
        merged.append((edge, edge))
    return [*merged, *((edge, edge) for edge in (*left, *right))]


class _Grid:
    """兩面牆疊在一起的格子。``owner[面][格]`` 是那一格原來屬於哪一區，``role[面][格]`` 是切完算哪一種。"""

    def __init__(self, sides: tuple[_Side, _Side]) -> None:
        self.sides = sides
        first, second = sides
        # 兩面牆同一端切得一樣長：那一截兩面都不在，跟著旁邊那一格走，不另外切一條。
        ends = [{edge for edge, other in zip(side.span, facing.span, strict=True) if abs(edge - other) > PAIR_WITHIN_M + EDGE_MERGE_TOL}
                for side, facing in ((first, second), (second, first))]
        self.u = _lines(*({edge for zone in side.zones for edge in zone.u} | own for side, own in zip(sides, ends, strict=True)))
        self.v = _lines(*({edge for zone in side.zones for edge in zone.v} for side in sides))
        self.cells = [(i, j) for i in range(len(self.u) - 1) for j in range(len(self.v) - 1)]
        self.owner: tuple[dict[Cell, _Old], dict[Cell, _Old]] = ({}, {})
        for index, side in enumerate(sides):
            for cell in self.cells:
                (u0, u1), (v0, v1) = self.frame(index, (cell[0], cell[0] + 1, cell[1], cell[1] + 1))
                self.owner[index][cell] = side.at((u0 + u1) / 2, (v0 + v1) / 2)
        self.role = tuple({cell: self._role(index, cell) for cell in self.cells} for index in (0, 1))

    def frame(self, index: int, block: Block) -> tuple[Span, Span]:
        u0, u1, v0, v1 = block
        return (self.u[u0][index], self.u[u1][index]), (self.v[v0][index], self.v[v1][index])

    def _open(self, index: int, cell: Cell) -> Role | None:
        """只看這一面：原樣留著、牆外，或能貼（None）。"""
        if self.owner[index][cell].held:
            return "held"
        (u0, u1), (low, high) = self.frame(index, (cell[0], cell[0] + 1, 0, 1))[0], self.sides[index].span
        return "outside" if u1 <= low + EDGE_MERGE_TOL or u0 >= high - EDGE_MERGE_TOL else None

    def _role(self, index: int, cell: Cell) -> Role:
        mine = self._open(index, cell)
        if mine is not None:
            return mine
        return "pair" if self._open(1 - index, cell) is None else "rest"

    def already_same(self) -> bool:
        """能貼的每一區，不是整區都沒有對象，就是跟對面同一區剛好佔同樣的格子。"""
        held: tuple[dict[str, set[Cell]], dict[str, set[Cell]]] = ({}, {})
        for index in (0, 1):
            for cell in self.cells:
                held[index].setdefault(self.owner[index][cell].key, set()).add(cell)
        for index in (0, 1):
            for cells in held[index].values():
                paired = {cell for cell in cells if self.role[index][cell] == "pair"}
                if paired and (paired != cells or any(held[1 - index][self.owner[1 - index][cell].key] != cells for cell in paired)):
                    return False
        return True

    def size(self, index: int, block: Block, role: Role) -> tuple[float, float]:
        """這一塊真的在牆上有多寬多高；牆外的那一截照框算。"""
        (u0, u1), (v0, v1) = self.frame(index, block)
        low, high = (u0, u1) if role in ("outside", "held") else self.sides[index].span
        return min(u1, high) - max(u0, low), v1 - v0

    def blocks(self, labels: Mapping[Cell, object], walls: tuple[int, ...], role: Role) -> list[Block]:
        """同一個字、連在一起的格子併成矩形：先橫著併與先直著併都試，挑窄條少、塊數少的那一種。"""
        found: list[Block] = []
        for island in _islands(labels):
            choices = [((sum(self.narrow(index, block, role) for block in blocks for index in walls), len(blocks)), blocks)
                       for blocks in (_rectangles(island, True), _rectangles(island, False))]
            found += min(choices, key=lambda choice: choice[0])[1]
        return found

    def narrow(self, index: int, block: Block, role: Role) -> bool:
        return min(self.size(index, block, role)) < MIN_SIDE_M - EDGE_MERGE_TOL


def _islands(labels: Mapping[Cell, object]) -> list[set[Cell]]:
    left, found = dict(labels), []
    while left:
        start = min(left)
        label, island, edge = left.pop(start), {start}, [start]
        while edge:
            i, j = edge.pop()
            for near in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if near in left and left[near] == label:
                    del left[near]
                    island.add(near)
                    edge.append(near)
        found.append(island)
    return found


def _rectangles(island: set[Cell], across: bool) -> list[Block]:
    """``across``：先沿 u 併到最長再往 v 疊；否則反過來。"""
    cells = set(island) if across else {(j, i) for i, j in island}
    found: list[Block] = []
    while cells:
        i, j = min(cells, key=lambda cell: (cell[1], cell[0]))
        i_end, j_end = i + 1, j + 1
        while (i_end, j) in cells:
            i_end += 1
        while all((k, j_end) in cells for k in range(i, i_end)):
            j_end += 1
        cells -= {(k, m) for k in range(i, i_end) for m in range(j, j_end)}
        found.append((i, i_end, j, j_end) if across else (j, j_end, i, i_end))
    return found


def _pieces(grid: _Grid, frame: Frame) -> tuple[list[_Piece], list[_Piece]]:
    """兩面牆切完的每一塊；有一塊不到最小邊就講是哪一塊，不給切法。"""
    found: tuple[list[_Piece], list[_Piece]] = ([], [])

    def add(index: int, block: Block, role: Role, pair: int = 0) -> None:
        if grid.narrow(index, block, role):
            raise SymmetricCutError(_narrow_words(grid, frame, index, block, role))
        found[index].append(_Piece(role, *grid.frame(index, block), grid.owner[index][block[0], block[2]], pair))

    shared = {cell: (grid.owner[0][cell].label, grid.owner[1][cell].label) for cell in grid.cells if grid.role[0][cell] == "pair"}
    for number, block in enumerate(sorted(grid.blocks(shared, (0, 1), "pair"), key=lambda item: (item[0], item[2])), start=1):
        for index in (0, 1):
            add(index, block, "pair", number)
    for index in (0, 1):
        lonely: tuple[Role, ...] = ("rest", "outside")
        for role in lonely:
            labels = {cell: grid.owner[index][cell].label for cell in grid.cells if grid.role[index][cell] == role}
            for block in grid.blocks(labels, (index,), role):
                add(index, block, role)
        for zone in grid.sides[index].zones:
            if zone.held:
                found[index].append(_Piece("held", zone.u, zone.v, zone))
    return found


def _narrow_words(grid: _Grid, frame: Frame, index: int, block: Block, role: Role) -> str:
    wall = grid.sides[index].wall
    where = f"{frame.names[wall]}{frame.words(wall, *grid.frame(index, block), (True, True))}"
    what = {"pair": "兩面都能貼的地方", "rest": "剩下的地方", "outside": "被切角切掉的地方"}.get(role, "")
    size = max(0.0, min(grid.size(index, block, role)))
    return f"切不下去：{what}有一條只有 {size:.2f} 公尺（{where}），不到最小邊 {MIN_SIDE_M:g} 公尺。{_ALIGN}"


def _named(pieces: Sequence[_Piece], side: _Side) -> list[tuple[str, _Piece]]:
    """每一塊的代號：人畫的區框沒變就留原代號，其餘照網頁的編法給新的 z 幾號。"""
    used = {zone.key for zone in side.zones}
    numbers = (f"z{number}" for number in range(1, len(pieces) + len(used) + 1) if f"z{number}" not in used)
    return [(piece.source.key if (piece.u, piece.v) == (piece.source.u, piece.source.v) and piece.source.label.startswith("@")
             else next(numbers), piece) for piece in pieces]


def _cut(document: dict[str, object], design: object, frame: Frame, side: _Side, named: Sequence[tuple[str, _Piece]]) -> dict[str, object]:
    name = frame.names[side.wall]
    if len(named) > MAX_BOXES:
        raise SymmetricCutError(f"{name}切完會有 {len(named)} 塊，超過一面 {MAX_BOXES} 塊；請先合併一些分區。")
    small = next((zone for zone in side.zones if zone.held and min(zone.u[1] - zone.u[0], zone.v[1] - zone.v[0]) < MIN_SIDE_M - EDGE_MERGE_TOL), None)
    if small is not None:
        raise SymmetricCutError(f"{name}{frame.words(side.wall, small.u, small.v, (True, True))}那一塊（{small.held}）"
                                f"不到最小邊 {MIN_SIDE_M:g} 公尺，這一面切不了；請先把它改大。")
    try:
        boxes = [CutBox(id=key, u_m=piece.u, v_m=piece.v) for key, piece in named]
    except ValidationError as exc:
        raise SymmetricCutError(f"{name}切不了：{_ID_TOO_LONG}。") from exc
    try:
        return cut_wall(document, cast(WallName, side.wall), boxes, _settings(design))
    except ZoneCutError as exc:
        raise SymmetricCutError(f"{name}切不了：分區的框超出牆面或互相重疊，請先在立面圖改好。") from exc


def _shells_mirrored(areas: ZoneAreas, frame: Frame, pairs: Iterable[tuple[ZoneFrame, ZoneFrame]]) -> bool:
    """每一對在真的房間殼上都互為鏡像；跟配對用同一支核（``_shell_differs``），兩邊不會講得不一樣。"""
    return all(_shell_differs(areas, first, second, frame) is None for first, second in pairs)


def _framed(wall: str, key: str, box: _Old | _Piece) -> ZoneFrame:
    return ZoneFrame(f"{wall}@{key}", wall, box.u, box.v)


def _already_mirrored(scheme: Scheme, frame: Frame, grid: _Grid, walls: tuple[str, str]) -> bool:
    """不用再切：框已經一對一對，而且推牆或切角之後真的牆面也一樣。"""
    if not grid.already_same():
        return False
    if scheme.scene.plan is None:
        return True
    pairs = {(grid.owner[0][cell], grid.owner[1][cell]) for cell in grid.cells if grid.role[0][cell] == "pair"}
    return _shells_mirrored(zone_areas(scheme), frame, [(_framed(walls[0], one.key, one), _framed(walls[1], other.key, other)) for one, other in pairs])


def _check_shell(scheme: Scheme, frame: Frame, cuts: Mapping[str, dict[str, object]],
                 pairs: Iterable[tuple[tuple[str, _Piece], tuple[str, _Piece]]], walls: tuple[str, str]) -> None:
    """推牆或切角的房間：切完每一對在真的房間殼上也要互為鏡像。平的長方形房框就是牆，不用核。"""
    if scheme.scene.plan is None:
        return
    zones = {**(scheme.scene.surface_zones_by_wall or {}), **{wall: _ZONES.validate_python(cut["zones"]) for wall, cut in cuts.items()}}
    areas = zone_areas(scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"surface_zones_by_wall": zones})}))
    if not areas.known:
        raise SymmetricCutError("切完之後算不出每一塊在房間殼上的面積，沒辦法確認左右一不一樣，所以不切。")
    if not _shells_mirrored(areas, frame, [(_framed(walls[0], *one), _framed(walls[1], *other)) for one, other in pairs]):
        raise SymmetricCutError("左右兩面牆推牆或切角之後形狀不對稱，切不出左右一樣的分區；要切請先回 01 把兩面牆改成對稱。")


def symmetric_cut(document: dict[str, object], design: object, judge: Judge) -> dict[str, object]:
    """算一次「切成左右一樣」。``judge`` 是分區頁那一份限制判決（要有 ``zone_tally`` 與 ``openings``）。切不了丟 :class:`SymmetricCutError`。"""
    try:
        scheme = checked_scheme(document)
    except SchemeProblemsError as exc:
        raise SymmetricCutError(f"方案還沒填好，{exc.first_fix()}") from exc
    axis = symmetry_axis(scheme)
    if isinstance(axis, str):
        raise SymmetricCutError(f"{axis}。")
    if not axis.centred:
        raise SymmetricCutError(f"{SIDES_NOT_MIRRORED}。請先把兩支喇叭和主位移到房間正中。")
    walls = (axis.left, OPPOSITE[axis.left])
    judged = judge(document, design)
    if "zone_tally" not in judged:
        raise SymmetricCutError(f"{judged.get('zone_tally_problem') or '這份方案的分區現在查不了'}，認不出門窗和指定材料，所以不切。")
    frame = Frame(scheme, axis)
    sides = (_side(scheme, frame, walls[0], document, design, judged), _side(scheme, frame, walls[1], document, design, judged))
    grid = _Grid(sides)
    if "pair" not in grid.role[0].values():
        raise SymmetricCutError(NOTHING_SHARED)
    if _already_mirrored(scheme, frame, grid, walls):
        raise SymmetricCutError(ALREADY)
    named = [_named(pieces, side) for pieces, side in zip(_pieces(grid, frame), sides, strict=True)]
    cuts = {side.wall: _cut(document, design, frame, side, items) for side, items in zip(sides, named, strict=True)}
    # 兩面的成對塊照同一個順序排，第幾對就是第幾個。
    pairs = list(zip(*([item for item in items if item[1].role == "pair"] for items in named), strict=True))
    _check_shell(scheme, frame, cuts, pairs, walls)
    faces = {side.wall: {"name": frame.names[side.wall], "span": list(side.span),
                         "zones": [{"id": key, "role": piece.role, "u_m": list(piece.u), "v_m": list(piece.v),
                                    **({"pair": piece.pair} if piece.pair else {}), **({"words": piece.source.held} if piece.source.held else {})}
                                   for key, piece in items]}
             for side, items in zip(sides, named, strict=True)}
    return {"reason": "", "walls": cuts, "faces": faces, "pairs": len(pairs),
            "differ": sum(first.source.surface != second.source.surface for (_, first), (_, second) in pairs),
            "rest": {side.wall: sum(piece.role == "rest" for _, piece in items) for side, items in zip(sides, named, strict=True)}}


def symmetric_cut_route(judge: Judge) -> Route:
    """請求壞了回 400；切不了照樣回 200，只有一句 ``reason``，沒有切法。"""

    def answer(document: dict[str, object], design: object) -> dict[str, object]:
        try:
            return symmetric_cut(document, design, judge)
        except SymmetricCutError as exc:
            return {"reason": str(exc)}

    async def respond(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "切成左右一樣的請求不是 JSON"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("scheme"), dict):
            return JSONResponse({"error": "切成左右一樣的請求要有 scheme（整份方案）"}, status_code=400)
        return JSONResponse(await run_in_threadpool(answer, body["scheme"], body.get("design")))

    return Route("/api/zone-symmetric-cut", respond, methods=["POST"])
