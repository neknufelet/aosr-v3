"""第一階段的牆面：這間房自己的初始材質與門窗怎麼跟著房型走（老闆 12-04），與搜尋期的統一空殼（老闆 12-16）。

決定見 ``docs/decisions/optimization-stages-room-with-positions-then-layout-then-zoned-materials.md`` 的 2026-12-04 那一行。這一支管三件事：

* 牆面假設的身分（:func:`own_walls_key`）：同一張比較表的每一間房都必須是「同一套牆」——每面牆上有哪幾種材料、
  每個門窗多大，切角的斜牆併進它那一側的側牆。房型會變、門窗會挪、補滿的塊數會變，這些都不改身分。
* 房型搜尋換了房間尺寸之後，牆面分區跟著換（:func:`refit_walls`）：門窗（不是補滿代號的那幾區）大小不變，
  貼著遠端那一邊的照舊貼著、其餘起點不動，放不下就往回推、推到誰就一起推；推到牆邊還放不下，那一題不合法
  （門窗縮了就不是同一間房）。空出來的地方用那一面補滿區的材料重新補滿（補滿區必須是同一種材料，
  :func:`refit_problem` 在建搜尋目錄前就擋）。
* 統一吸音空殼（:func:`uniform_absorption_shell_scheme`，老闆 2026-12-16 第 2 波第 2 題，決策紙
  ``docs/decisions/low-frequency-three-axis-ruler-wave-two.md``）：六面、斜牆、門窗全換成吸音率 0.1，比的是房型與擺位、
  不是牆。#1966 起搜尋與細算都算這個空殼；決賽那幾間另外換回這間房自己的牆重算一次，放在旁邊對照。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Final

from aosr.geometry.plan_walls import BACK, CORNERS, FRONT, LEFT, RIGHT
from aosr.geometry.shoebox import Wall
from aosr.materials.catalog_absorption import normalized_impedance_from_random_incidence_absorption
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.geometry.report_plan import PlanCorner, PlanCornerMaterial, PlanSide, RoomPlan, effective_plan, plan_limits
from aosr.geometry.report_surfaces import RectangleZone
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.geometry.zone_fill import Box, fill_wall, is_fill_id, wall_size_m
from aosr.scoring.scheme import Scheme

OWN_WALLS_TEXT = "在這個牆面假設下：各面用這間房自己的初始材質與門窗"
OWN_WALLS_PREFIX = "own-walls:"
# 統一空殼每一面的無規入射吸音率；各頻帶同一個值，所以換成頻率無關的實數阻抗。
SHELL_ABSORPTION: Final = 0.1


def uniform_absorption_shell_scheme(scheme: Scheme) -> Scheme:
    """同一個房型與擺位，六面全換成吸音率 ``SHELL_ABSORPTION`` 的實數阻抗；交回新的一份，原方案不動。

    阻抗由 Paris 閉式的硬側反推、再乘這份方案自己的 ρc，不手抄。分區（含門窗）與斜牆自己的材質（整面或分區）全部拿掉，
    斜牆就跟著它那一側的側牆。其餘每一格照舊：房間尺寸、平面形狀、喇叭、座位、低頻軸、空氣、用途、代號，以及散射（有限元素不讀）。

    空殼跟原牆走同一條計算路：原方案的平面是全零、只因為帶斜牆材質才當長方形算時（``effective_plan`` 回 None），空殼就不帶
    平面，照樣走長方體那一路；不然清掉斜牆材質會換到平面那一路，兩路差網格誤差，同一間房的空殼與真牆就不是只差在牆。其餘平面
    照留。門窗放不放得進新尺寸仍由 :func:`refit_walls` 用原本的牆判，要先判再換空殼。
    """
    scene = scheme.scene
    impedance = (normalized_impedance_from_random_incidence_absorption(SHELL_ABSORPTION)
                 * (scene.density_kg_m3 * scene.sound_speed_m_s))
    plan = None if effective_plan(scene.plan, scene.room_m) is None else scene.plan
    shell = scene.model_copy(update={
        "surface_zones_by_wall": None,
        "impedance_pa_s_per_m_by_wall": {wall.wall_name(): impedance for wall in Wall.all()},
        "plan": None if plan is None else plan.model_copy(update={"corner_materials": None, "corner_zones": None}),
    })
    # 整份印出來重驗：model_copy 不驗內容，留下的空分區那一格也會被當成「兩種牆面都給了」而在開算時被拒收。
    return Scheme.model_validate(scheme.model_copy(update={"scene": shell}).model_dump())


def _material_text(material: SurfaceMaterial) -> str:
    return json.dumps(material.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _constant_text(value: float) -> str:
    """六面固定數字那一種寫法的一面牆。只寫數字、不另建材料（固定阻抗材料只有一個出生地）；所以跟「整面一塊固定阻抗
    材料」的寫法不算同一套牆，各自一張比較表——同一次搜尋裡每一題都同一種寫法，不影響比較。"""
    return f"constant:{float(value)!r}"


def own_walls_key(scheme: Scheme) -> str:
    """每面牆上的材料種類（去重、排序）、每個門窗的大小與材料，加斜牆（整面或分區，併進它那一側的側牆），取 SHA-256；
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
    if plan is not None and plan.corner_zones:
        frame = plan.frame(scene.room_m)
        for corner, cells in plan.corner_zones.items():
            walls[frame.box_wall(corner)].update(_material_text(cell.material) for cell in cells)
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
    """房型會變的搜尋建目錄前先問：每一面分了區的牆，補滿區（``auto`` 接數字）都在、而且同一種材料；不行回一句人話。

    斜牆分了區（``corner_zones``）的方案一律擋下：分區座標是那一面斜牆的寬×房高，切角或房高一換就蓋不滿，
    重排斜牆分區還沒做（#2026 第一棒只把斜牆分區當固定圖層打通）。"""
    plan = project.scene.plan
    if plan is not None and plan.corner_zones:
        return ("斜牆分了區（corner_zones）時，房型會變的搜尋還不支援：切角或房高一換，斜牆分區就蓋不滿整面；"
                "請先固定房型，或把斜牆改回整面一種材質")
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


def _zero_plan_with_corners(original: Scheme) -> RoomPlan | None:
    """專案有挑斜牆材料時，沒切角的候選改存成全零平面＋挑的材料（計算時由 effective_plan 當長方形算，身分照挑的材料算）。"""
    plan = original.scene.plan
    if plan is None or not plan.corner_materials:
        return None
    zero_side = PlanSide(front_inset_m=0.0, back_inset_m=0.0)
    zero_corner = PlanCorner(along_end_m=0.0, along_side_m=0.0)
    return RoomPlan(
        front_wall=plan.front_wall,
        left=zero_side, right=zero_side,
        front_left=zero_corner, front_right=zero_corner,
        back_left=zero_corner, back_right=zero_corner,
        corner_materials=dict(plan.corner_materials),
    )


def refit_walls(project: Scheme, original: Scheme, *, plan_searched: bool) -> tuple[Scheme, float]:
    """房間尺寸換過之後（``layout.project_in`` 交回、還沒驗的那一份）把每面分了區的牆照新尺寸重排；尺寸沒變的面原樣。

    舊尺寸取那一面分區的外緣（分區一定蓋滿整面）。門窗大小一律不變：放不下就交回放不下的量（各面相加，公尺），
    那一題由搜尋記成不合法（門窗縮了就不是同一間房）。回傳的方案同樣還沒驗，交給 ``layout.to_scheme`` 整份驗。
    ``original`` 是使用者原來那一間：不規則房裡原房本來就被平面裁掉的那一截不算放不下，只算比原房多裁的。
    ``plan_searched``：這一場有搜房型（切角、內推）。有搜才把斜牆材質改成那一側側牆的初始材質（每一題同一套規則、
    同一張比較表）；形狀固定的切角房保留使用者自己給的斜牆材質，門窗照樣挪進剩下的直牆。
    """
    zones = project.scene.surface_zones_by_wall
    if not zones:
        if plan_searched:
            if project.scene.plan is not None:
                return _refit_plan(project, original, rewrite_corners=True)
            zero = _zero_plan_with_corners(original)
            if zero is not None:
                return project.model_copy(update={"scene": project.scene.model_copy(update={"plan": zero})}), 0.0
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
        # 長寬高那一步已經放不下：這一題反正不合法，不再沿直牆挪（舊的 v 塞不進新房高，fill_wall 會丟錯讓整支搜尋停掉）。
        project, cut_short = _refit_plan(project, original, rewrite_corners=plan_searched)
        short += cut_short
    if short == 0.0 and project.scene.plan is not None:
        before = {key: cut for key, (cut, _) in _cut_by_plan(original).items()} if original.scene.plan is not None else {}
        full_width = _full_width_zone_ids(original)
        extra: list[float] = []
        for key, (cut, width) in _cut_by_plan(project).items():
            # 整面寬的使用者分區跟著平面牆一起縮，不算門窗放不下；只佔一段的分區照舊算。
            if key in full_width:
                continue
            more = cut - before.get(key, 0.0)
            if more > _CUT_TOLERANCE * width:
                extra.append(more)
        short = sum(extra)
    if short == 0.0 and plan_searched and project.scene.plan is None:
        zero = _zero_plan_with_corners(original)
        if zero is not None:
            project = project.model_copy(update={"scene": project.scene.model_copy(update={"plan": zero})})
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
        if zone_of(layer) is not None and plan_wall_of(layer) in CORNERS:
            # 斜牆分區（「角名.區代號」）不是側牆上的門窗：區代號可能跟側牆的同名，併進去會把側牆那一區算成沒被裁。
            continue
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


def _full_width_zone_ids(project: Scheme) -> set[tuple[str, str]]:
    """整面寬的使用者分區（不是補滿的那幾區）：腰板、上段這種貼滿整面牆的分區。

    這幾區不是門窗：平面內縮比原房深時，它們被裁掉的寬度跟著變多不算放不下（跟著平面牆一起縮）。
    只佔一段的分區照舊算放不下。分區本身不動，牆面身分（門窗大小那一格）也不變。
    判定看的是原方案（使用者原來那一間）：原房只佔一段的分區，候選外框縮到剛好等於它時不算整面寬。
    """
    room = project.scene.room_m
    found: set[tuple[str, str]] = set()
    for wall, cells in (project.scene.surface_zones_by_wall or {}).items():
        if wall not in _STANDING:
            continue
        width = wall_size_m(room, wall)[0]
        for zone in cells:
            if isinstance(zone, RectangleZone) and not is_fill_id(zone.id) \
                    and zone.u_m[0] <= SNAP_M and zone.u_m[1] >= width - SNAP_M:
                found.add((wall, zone.id))
    return found


CORNER_ZH: dict[str, str] = {
    "front_left": "前左斜牆",
    "front_right": "前右斜牆",
    "back_left": "後左斜牆",
    "back_right": "後右斜牆",
}


def _corner_materials(project: Scheme, original: Scheme,
                      zones: Mapping[str, Sequence[object]]) -> dict[str, PlanCornerMaterial]:
    """切到的角：專案有挑的角保留使用者挑的；切到又沒挑的才照側牆初始材質補（分區側牆取補滿區，整面一區的側牆不寫、
    由引擎照側牆取）。側牆是實測表也照寫（#1446 第 1 條）。"""
    scene = project.scene
    plan = scene.plan
    assert plan is not None
    room = scene.room_m
    limits = plan_limits()
    frame = plan.frame(room)
    picked: dict[str, PlanCornerMaterial] = {}
    if plan.corner_materials:
        for name, item in plan.corner_materials.items():
            picked[str(name)] = item
    if original.scene.plan is not None and original.scene.plan.corner_materials:
        for name, item in original.scene.plan.corner_materials.items():
            picked[str(name)] = item
    cut = {edge.wall for edge in plan.plan_walls(room).edges(limits)} & set(CORNERS)
    found: dict[str, PlanCornerMaterial] = dict(picked)
    for corner in CORNERS:
        if corner not in cut or corner in found or corner in (plan.corner_zones or {}):
            continue
        box = frame.box_wall(corner)
        fills = [zone for zone in zones.get(box, ()) if isinstance(zone, RectangleZone) and is_fill_id(zone.id)]
        if fills:
            material, scattering = _base(box, fills)
            found[corner] = PlanCornerMaterial(material=material, scattering=scattering)
    return found


def _refit_plan(project: Scheme, original: Scheme, *, rewrite_corners: bool) -> tuple[Scheme, float]:
    """平面切角那一題：把四面直牆上的門窗照原大小挪進「剩下的直牆」，空出來的地方補回那一面的初始材質；
    ``rewrite_corners``（有搜房型）時專案有挑的角保留使用者挑的，切到又沒挑的才照側牆初始材質補；
    形狀固定時保留專案自己的 ``corner_materials``。

    有牆太短（``_straight_spans`` 回 None）就整題跳過，交給硬限制；門窗放不下回放不下的量（各面相加，公尺），
    那一題由搜尋記成不合法。回傳的方案同樣還沒驗，交給 ``layout.to_scheme`` 整份驗。"""
    scene = project.scene
    plan = scene.plan
    assert plan is not None
    spans = _straight_spans(project)
    if spans is None:
        return project, 0.0
    zones = scene.surface_zones_by_wall or {}
    already_cut = _already_cut_walls(original)
    full_width = _full_width_zone_ids(original)
    plan_changed: dict[str, tuple[RectangleZone, ...]] = {}
    short = 0.0
    for wall, (low, high) in spans.items():
        rectangles = [zone for zone in zones.get(wall, ()) if isinstance(zone, RectangleZone)]
        openings = [zone for zone in rectangles if not is_fill_id(zone.id)]
        if not openings or wall in already_cut or any((wall, zone.id) in full_width for zone in openings):
            # 原房本來就有分區超出剩下的直牆（被平面裁掉一截）：這面不挪，
            # 交給 _cut_by_plan 只算比原房多裁的（逐塊審主線第六步 Astra 6b-02）。
            # 整面寬的分區（腰板、上段）跟著平面牆一起縮，不當成固定尺寸的門窗去塞剩下的直牆。
            continue
        us = [zone.u_m for zone in openings]
        missing = _fit_between(us, [zone.v_m for zone in openings], low, high)
        if missing > 0:
            short += missing
            continue
        if us == [zone.u_m for zone in openings]:
            continue
        width, height = wall_size_m(scene.room_m, wall)
        us = _snapped(us, width)
        material, scattering = _base(wall, [zone for zone in rectangles if is_fill_id(zone.id)])
        placed = [Box(zone.id, u, zone.v_m) for zone, u in zip(openings, us, strict=True)]
        filled = fill_wall(wall, width, height, placed, min_side_m=SNAP_M)
        if filled.problems:
            raise ValueError(f"牆面 {wall} 的門窗挪不進剩下的直牆：{'；'.join(filled.problems)}")
        moved = tuple(zone.model_copy(update={"u_m": box.u_m}) for zone, box in zip(openings, placed, strict=True))
        added = tuple(RectangleZone(area="rectangle", id=box.id, u_m=box.u_m, v_m=box.v_m,
                                    material=material, scattering=scattering)
                      for box in filled.zones if box.id in filled.filled_ids)
        plan_changed[wall] = (*moved, *added)
    merged = {**zones, **plan_changed}
    update: dict[str, object] = {}
    if rewrite_corners:
        corners = _corner_materials(project, original, merged)
        update["plan"] = plan.model_copy(update={"corner_materials": corners or None})
    if plan_changed:
        update["surface_zones_by_wall"] = merged
    return project.model_copy(update={"scene": scene.model_copy(update=update)}), short


def _already_cut_walls(original: Scheme) -> set[str]:
    """原房（使用者那一間）就有門窗或分區超出剩下直牆的那幾面；原房沒有平面＝每面整面都是直牆，一面也沒有。"""
    if original.scene.plan is None:
        return set()
    spans = _straight_spans(original)
    if spans is None:
        return set()
    zones = original.scene.surface_zones_by_wall or {}
    room = original.scene.room_m
    walls: set[str] = set()
    for wall, (low, high) in spans.items():
        # 平面框轉房間座標的捨入：跟 _cut_by_plan 同一個相對牆寬的餘量。
        slack = _CUT_TOLERANCE * wall_size_m(room, wall)[0]
        if any(zone.u_m[0] < low - slack or zone.u_m[1] > high + slack
               for zone in zones.get(wall, ()) if isinstance(zone, RectangleZone) and not is_fill_id(zone.id)):
            walls.add(wall)
    return walls


def _fit_between(spans: list[tuple[float, float]], others: Sequence[tuple[float, float]], low: float,
                 high: float) -> float:
    """門窗照原大小放進 [low, high]（就地改 ``spans``），回放不下的量（公尺；0＝放得下）。

    沒超出的不動；先從遠端往回推（超出遠端的往回推，推到另一個方向有重疊、排在它後面的門窗就一起推），再從近端往前推
    （同理一起推）；兩趟之後還超出遠端的量就是放不下的量（門窗縮了就不是同一間房）。"""
    done: list[int] = []
    for index in sorted(range(len(spans)), key=lambda item: spans[item][1], reverse=True):
        lo, hi = spans[index]
        limit = min([high, *(spans[other][0] for other in done if _overlap(others[index], others[other]))])
        if hi > limit:
            spans[index] = (limit - (hi - lo), limit)
        done.append(index)
    done = []
    for index in sorted(range(len(spans)), key=lambda item: spans[item][0]):
        lo, hi = spans[index]
        limit = max([low, *(spans[other][1] for other in done if _overlap(others[index], others[other]))])
        if lo < limit:
            spans[index] = (limit, limit + (hi - lo))
        done.append(index)
    return max(0.0, max((hi for _, hi in spans), default=high) - high)


# ── 搜推牆切角（老闆 12-04「放了就算，切角避開門窗」）：門窗照原大小挪進剩下的直牆，新斜牆照旁邊側牆的初始材質。──

_STRAIGHT = (FRONT, BACK, LEFT, RIGHT)


def _straight_spans(project: Scheme) -> dict[str, tuple[float, float]] | None:
    """四面直牆「剩下的直牆」在外框那一軸的 [low, high]（房間座標，跟分區的 u 同一軸）；有牆太短回 None，交給硬限制。"""
    scene = project.scene
    plan = scene.plan
    assert plan is not None
    room = scene.room_m
    walls = plan.plan_walls(room)
    limits = plan_limits()
    if walls.shortfalls(limits):
        return None
    frame = plan.frame(room)
    spans: dict[str, tuple[float, float]] = {}
    for edge in walls.edges(limits):
        if edge.wall in _STRAIGHT:
            box = frame.box_wall(edge.wall)
            axis = 1 if box in ("x0", "xL") else 0
            start, end = frame.to_room(edge.start)[axis], frame.to_room(edge.end)[axis]
            spans[box] = (min(start, end), max(start, end))
    return spans
