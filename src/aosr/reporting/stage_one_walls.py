"""第一階段的牆面（老闆 12-04 拍板）：各面用這間房自己的初始材質與門窗，不再六面同一個阻抗。

決定見 ``docs/decisions/optimization-stages-room-with-positions-then-layout-then-zoned-materials.md`` 的 2026-12-04 那一行。這一支管兩件事：

* 牆面假設的身分（:func:`own_walls_key`）：同一張比較表的每一間房都必須是「同一套牆」——每面牆上有哪幾種材料、
  每個門窗多大，切角的斜牆併進它那一側的側牆。房型會變、門窗會挪、補滿的塊數會變，這些都不改身分。
* 房型搜尋換了房間尺寸之後，牆面分區跟著換（:func:`refit_walls`）：門窗（不是補滿代號的那幾區）大小不變，
  貼著遠端那一邊的照舊貼著、其餘起點不動，放不下就往回推、推到誰就一起推；推到牆邊還放不下，那一題不合法
  （門窗縮了就不是同一間房）。空出來的地方用那一面補滿區的材料重新補滿（補滿區必須是同一種材料，
  :func:`refit_problem` 在建搜尋目錄前就擋）。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.physics.zone_fill import Box, fill_wall, is_fill_id, wall_size_m
from aosr.reporting.scheme import Scheme

OWN_WALLS_TEXT = "在這個牆面假設下：各面用這間房自己的初始材質與門窗"
OWN_WALLS_PREFIX = "own-walls:"


def _material_text(material: SurfaceMaterial) -> str:
    return json.dumps(material.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _constant_text(value: float) -> str:
    """六面固定數字那一種寫法的一面牆。只寫數字、不另建材料（固定阻抗材料只有一個出生地）；所以跟「整面一塊固定阻抗
    材料」的寫法不算同一套牆，各自一張比較表——同一次搜尋裡每一題都同一種寫法，不影響比較。"""
    return f"constant:{float(value)!r}"


def own_walls_key(scheme: Scheme) -> str:
    """每面牆上的材料種類（去重、排序）、每個門窗的大小與材料，加斜牆（併進它那一側的側牆），取 SHA-256；
    不收門窗位置、補滿塊數與房間尺寸（大小取到微米，推移留下的浮點尾數不算）。"""
    scene = scheme.scene
    walls: dict[str, set[str]] = {wall.wall_name(): set() for wall in Wall.all()}
    if scene.surface_zones_by_wall is not None:
        for wall, zones in scene.surface_zones_by_wall.items():
            walls[wall].update(_material_text(zone.material) for zone in zones)
            # 門窗（不是補滿的那幾區）大小也算：大小在房型搜尋裡不變（放不下那一題不合法），換了大小就不是同一套牆。
            walls[wall].update(f"opening:{zone.u_m[1] - zone.u_m[0]:.6f}x{zone.v_m[1] - zone.v_m[0]:.6f}:"
                               f"{_material_text(zone.material)}"
                               for zone in zones if isinstance(zone, RectangleZone) and not is_fill_id(zone.id))
    else:
        for wall, value in (scene.impedance_pa_s_per_m_by_wall or {}).items():
            walls[wall].add(_constant_text(value))
    plan = scene.plan
    if plan is not None and plan.corner_materials:
        frame = plan.frame(scene.room_m)
        for corner, item in plan.corner_materials.items():
            walls[frame.box_wall(corner)].add(_material_text(item.material))
    content = json.dumps({wall: sorted(found) for wall, found in walls.items()}, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False)
    return OWN_WALLS_PREFIX + hashlib.sha256(content.encode("utf-8")).hexdigest()


def _base(wall: str, fills: Sequence[RectangleZone]) -> tuple[SurfaceMaterial, MaterialScattering | None]:
    if not fills:
        raise ValueError(f"牆面 {wall} 整面都是門窗（沒有補滿的地方），房間尺寸一換就不知道空出來的地方放什麼")
    first = fills[0]
    if any(zone.material != first.material or zone.scattering != first.scattering for zone in fills[1:]):
        raise ValueError(f"牆面 {wall} 補滿的幾塊材料不一樣，房間尺寸一換就不知道空出來的地方放哪一種")
    return first.material, first.scattering


def refit_problem(project: Scheme) -> str | None:
    """房型會變的搜尋建目錄前先問：每一面分了區的牆，補滿區（``auto`` 接數字）都在、而且同一種材料；不行回一句人話。"""
    for wall, zones in (project.scene.surface_zones_by_wall or {}).items():
        rectangles = [zone for zone in zones if isinstance(zone, RectangleZone)]
        if rectangles:
            try:
                _base(wall, [zone for zone in rectangles if is_fill_id(zone.id)])
            except ValueError as exc:
                return str(exc)
    return None


# 兩條邊差不到這麼多就當同一條（浮點推移留下的一兩個最小單位）：補滿不准切出寬度近乎零的縫，網格會拒收整場。
SNAP_M = 1e-9


def _fit_axis(spans: list[tuple[float, float]], others: list[tuple[float, float]], length: float,
              old_length: float) -> float:
    """門窗在一個方向上照原大小放進新長度（就地改 ``spans``），回放不下的量（公尺；0＝放得下）。

    貼著遠端那一邊（房間伸縮的那一邊）的照舊貼著，其餘起點不動；超出去的往回推，推到誰（另一個方向有重疊、
    原本在它前面的那一個）就一起推，推到起點還不夠就是放不下。遠端那一條邊直接等於新長度，不用起點加大小算。"""
    old = list(spans)
    order = sorted(range(len(spans)), key=lambda index: old[index][1], reverse=True)
    for index in order:
        lo, hi = old[index]
        size = hi - lo
        limit = length
        for other in order:
            # 原本在它後面（遠端那一側）、另一個方向有重疊的：只能推到那一個的起點。
            if other != index and old[other][0] >= hi and _overlap(others[index], others[other]):
                limit = min(limit, spans[other][0])
        # 只有真的要動才改寫：貼著遠端、長度沒變的照原樣（起點加大小算回去會差一個浮點單位，審查 N1）。
        if (hi == old_length and limit != hi) or hi > limit:
            spans[index] = (limit - size, limit)
    return max(0.0, -min((lo for lo, _ in spans), default=0.0))


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _snapped(spans: list[tuple[float, float]], length: float) -> list[tuple[float, float]]:
    """差一兩個浮點單位的邊並成同一條：所有邊（含兩條牆邊）排序後，彼此相距不到 ``SNAP_M`` 的連成一串，整串換成
    同一個值——有牆邊就用牆邊，沒有就用最小那一個。整串一起換，不會兩條邊互換位置（審查 N1）。"""
    values = sorted({0.0, length, *(edge for span in spans for edge in span)})
    chosen: dict[float, float] = {}
    cluster: list[float] = []
    for value in [*values, float("inf")]:
        if cluster and value - cluster[-1] >= SNAP_M:
            walls = [edge for edge in cluster if edge in (0.0, length)]
            for edge in cluster:
                chosen[edge] = walls[0] if walls else cluster[0]
            cluster = []
        cluster.append(value)
    return [(chosen[lo], chosen[hi]) for lo, hi in spans]


def _refit_wall(wall: str, rectangles: Sequence[RectangleZone], width: float, height: float, old_w: float,
                old_h: float) -> tuple[tuple[RectangleZone, ...], float]:
    """門窗照原大小放好、其餘補回初始材質；放不下（門窗加起來比牆還大）回放不下的量，交回的分區不用。"""
    openings = [zone for zone in rectangles if not is_fill_id(zone.id)]
    material, scattering = _base(wall, [zone for zone in rectangles if is_fill_id(zone.id)])
    us, vs = [zone.u_m for zone in openings], [zone.v_m for zone in openings]
    short = _fit_axis(vs, us, height, old_h)
    vs = _snapped(vs, height)
    short += _fit_axis(us, vs, width, old_w)
    us = _snapped(us, width)
    if short > 0:
        return tuple(rectangles), short
    placed = [Box(zone.id, u, v) for zone, u, v in zip(openings, us, vs, strict=True)]
    filled = fill_wall(wall, width, height, placed, min_side_m=SNAP_M)
    if filled.problems:
        raise ValueError(f"牆面 {wall} 的門窗放不進新的房間尺寸：{'；'.join(filled.problems)}")
    moved = tuple(zone.model_copy(update={"u_m": box.u_m, "v_m": box.v_m}) for zone, box in zip(openings, placed, strict=True))
    added = tuple(RectangleZone(area="rectangle", id=box.id, u_m=box.u_m, v_m=box.v_m, material=material, scattering=scattering)
                  for box in filled.zones if box.id in filled.filled_ids)
    return (*moved, *added), 0.0


def refit_walls(project: Scheme, original: Scheme) -> tuple[Scheme, float]:
    """房間尺寸換過之後（``layout.project_in`` 交回、還沒驗的那一份）把每面分了區的牆照新尺寸重排；尺寸沒變的面原樣。

    舊尺寸取那一面分區的外緣（分區一定蓋滿整面）。門窗大小一律不變：放不下就交回放不下的量（各面相加，公尺），
    那一題由搜尋記成不合法（門窗縮了就不是同一間房）。回傳的方案同樣還沒驗，交給 ``layout.to_scheme`` 整份驗。
    ``original`` 是使用者原來那一間：不規則房裡原房本來就被平面裁掉的那一截不算放不下，只算比原房多裁的。
    """
    zones = project.scene.surface_zones_by_wall
    if not zones:
        return project, 0.0
    room = project.scene.room_m
    changed: dict[str, tuple[RectangleZone, ...]] = {}
    short = 0.0
    for wall, cells in zones.items():
        rectangles = [zone for zone in cells if isinstance(zone, RectangleZone)]
        if not rectangles:
            continue
        width, height = wall_size_m(room, wall)
        old_w, old_h = max(zone.u_m[1] for zone in rectangles), max(zone.v_m[1] for zone in rectangles)
        if (width, height) != (old_w, old_h):
            changed[wall], missing = _refit_wall(wall, rectangles, width, height, old_w, old_h)
            short += missing
    if changed:
        scene = project.scene.model_copy(update={"surface_zones_by_wall": {**zones, **changed}})
        project = project.model_copy(update={"scene": scene})
    if short == 0.0 and project.scene.plan is not None:
        before = {key: cut for key, (cut, _) in _cut_by_plan(original).items()} if original.scene.plan is not None else {}
        extra = ((cut - before.get(key, 0.0), width) for key, (cut, width) in _cut_by_plan(project).items())
        short = sum(more for more, width in extra if more > _CUT_TOLERANCE * width)
    return project, short


# 平面裁到的只看四面直立的牆：地板、天花板的分區本來就照平面多邊形裁（外框四角在房外），不是門窗放不下。
_STANDING = frozenset(wall.wall_name() for wall in (Wall.X0, Wall.XL, Wall.Y0, Wall.YL))


def _cut_by_plan(project: Scheme) -> dict[tuple[str, str], tuple[float, float]]:
    """不規則房：四面直立牆上每個門窗（不是補滿的分區）被平面裁掉的那一截寬（裁掉的面積 ÷ 它的高，公尺）與原寬。

    外框牆寬放得下不代表真的牆放得下：側牆內縮、切角都讓那一面比外框短（逐塊審主線第六步 Astra 高 6b-02：
    修前 2 m² 的窗被裁成 1.2 m² 照樣送算）。平面本身建不起來（牆太短）交給搜尋的限制檢查，這裡不另判。"""
    scene = project.scene
    assert scene.plan is not None
    try:
        room = PlanRoom.of(scene.plan, scene.room_m, scene.surface_zones_by_wall or {})
        areas = room.layer_areas_m2()
    except ValueError:
        return {}
    kept: dict[tuple[str, str | None], float] = {}
    for layer, area in areas.items():
        key = (room.frame.box_wall(plan_wall_of(layer)), zone_of(layer))
        kept[key] = kept.get(key, 0.0) + area
    cuts: dict[tuple[str, str], tuple[float, float]] = {}
    for wall, cells in (scene.surface_zones_by_wall or {}).items():
        if wall not in _STANDING:
            continue
        for zone in cells:
            if isinstance(zone, RectangleZone) and not is_fill_id(zone.id):
                height, width = zone.v_m[1] - zone.v_m[0], zone.u_m[1] - zone.u_m[0]
                # 斜的側牆（前後內縮不同）比外框長，留下的面積會比門窗還大：負的不算裁掉（複查：不然直一點的房反而算多裁）。
                cuts[(wall, zone.id)] = (max(0.0, width - kept.get((wall, zone.id), 0.0) / height), width)
    return cuts


# 三角化面積加總的捨入（相對門窗寬）：比原房多裁不到這個比例的當沒有多裁。
_CUT_TOLERANCE = 1e-9
