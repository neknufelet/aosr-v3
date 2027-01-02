"""座位鎖定、喇叭放桌面與型號適用聆聽距離的建檔前核對；只在搜尋層拒收整場不可能成立的輸入。"""
import math

from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.room_plan import room_input_bounds
from aosr.geometry.furniture import FurnitureKind, contact_margin_m
from aosr.geometry.shoebox import Point, Room, Wall, distance
from aosr.reporting.furniture_layout import furniture_boxes
from aosr.scoring.scheme import ListenerPlacement, Scheme, project_facing
from aosr.geometry.report_plan import RoomPlan, plan_limits

from aosr.reporting.validation import SchemeProblem, SchemeValidationError, check_clear_of_shell, check_inside_plan
from aosr.search import constraints, furniture_prefilter, layout
from aosr.search.layout import LayoutParams, derived_listening_distance
from aosr.search.layout_settings import Cabinet, LayoutSettings


def front_wall_of(project: Scheme) -> str:
    """原方案面向那面牆的名字；鎖定時前牆一定要是它。"""
    facing = project_facing(project)
    return {(-1.0, 0.0): "x0", (1.0, 0.0): "xL", (0.0, -1.0): "y0", (0.0, 1.0): "yL"}[facing]


def _geometric_problems(project: Scheme, settings: LayoutSettings, margin: float) -> tuple[SchemeProblem, ...]:
    p = project.receiver_set.primary.position_m
    expected = front_wall_of(project)
    wall_ok = settings.front_wall == expected
    problems = []
    if not wall_ok:
        # 中軸、離前牆上限、推出範圍都要用前牆算；牆錯時那幾條不報，免得印出用錯牆算的值把人帶去改錯欄位。
        problems.append(SchemeProblem("settings.layout.front_wall",
            f"座位鎖定時前牆要是原方案面向的 {expected}；設定寫 {settings.front_wall}"))
    wall = Wall.from_name(settings.front_wall)
    axis = wall.axis()
    # 中軸跟擺位同一支算法：有平面時用前牆實際那一段的中點，不是外框橫幅一半。
    center = layout.axis_center(project, settings)
    across = p[1 - axis]
    offset = settings.axis_offset_m
    if wall_ok and abs(center - across) > margin:
        label = "y" if axis == 0 else "x"
        problems.append(SchemeProblem("settings.layout.axis_offset_m",
            f"座位鎖定時中軸要通過主位：主位{label} {across!r} m，推出偏移 {across - (center - offset)!r} m；設定寫 {offset!r} m"))
    # 耳高與「不准寫聆聽距離範圍」跟前牆無關，牆錯也照報。
    if settings.ear_height_m != p[2]:
        problems.append(SchemeProblem("settings.layout.ear_height_m",
            f"座位鎖定時耳高要等於主位高度 {p[2]!r} m；設定寫 {settings.ear_height_m!r} m"))
    front = settings.front_distance_m
    low = derived_listening_distance(project, settings, front.high)
    high = derived_listening_distance(project, settings, front.low)
    if settings.listening_distance_m is not None:
        derived = f"，範圍 {low!r}～{high!r} m" if wall_ok else ""
        problems.append(SchemeProblem("settings.layout.listening_distance_m",
            f"座位鎖定時不准寫聆聽距離範圍；聆聽距離由座位推出{derived}"))
    if wall_ok and low <= 0.0:
        distance = p[axis] if wall.kind() == "zero" else wall.plane(project.scene.room_m) - p[axis]
        problems.append(SchemeProblem("settings.layout.front_distance_m",
            f"座位鎖定時離前牆上限 {front.high!r} m 要小於主位到前牆的距離 {distance!r} m（聆聽距離由座位推出，要永遠為正）"))
    return tuple(problems)


def _keep_out_problems(project: Scheme, settings: LayoutSettings, *, contact_rel: float) -> tuple[SchemeProblem, ...]:
    problems = []
    for receiver in project.receiver_set.points:
        point = Point(*receiver.position_m)
        for region in settings.keep_out:
            amount = constraints._seat_penetration(point, region)
            if amount > 0.0:
                problems.append(SchemeProblem(f"receiver_set.{receiver.receiver_id}",
                    f"座位鎖定時座位 {receiver.receiver_id} 在門或走道禁區內：{amount!r} m"))
    if project.furniture is not None:
        boxes = furniture_boxes(project, contact_rel=contact_rel)
        moving = {item.furniture_id for item in project.furniture if isinstance(item.placement, ListenerPlacement)}
        for item in boxes.furniture:
            if item.furniture_id not in moving:
                continue
            prism = furniture_prefilter._furniture_prism(item.box)
            for region in settings.keep_out:
                amount = furniture_prefilter._contact_penetration(prism, constraints._box_prism(region), boxes.margin_m)
                if amount > boxes.margin_m:
                    problems.append(SchemeProblem(f"furniture.{item.furniture_id}",
                        f"座位鎖定時家具 {item.furniture_id} 在門或走道禁區內：{amount!r} m"))
    return tuple(problems)


def _always_out(cabinet: Cabinet) -> tuple[float, float, float]:
    """箱體朝主位時一定伸出聲學中心的量：往牆那側、往聽者那側、左右外側（兩支都朝內，箱背的角一定往外）。"""
    behind = cabinet.depth_m - cabinet.acoustic_center_behind_front_m
    toward_wall = min(behind, cabinet.width_m / 2.0)
    return toward_wall, min(cabinet.acoustic_center_behind_front_m, cabinet.width_m / 2.0), toward_wall


def _desk_possible(project: Scheme, settings: LayoutSettings, *, contact_rel: float) -> bool:
    """必要條件：箱體朝主位時一定伸出聲學中心的那段先從桌面頂扣掉，再看聲學中心有沒有落點。

    喇叭朝主位，箱背一定朝牆：往牆那側至少伸出 min(箱深−聲學中心離前面板, 箱寬/2)，
    往聽者那側至少 min(聲學中心離前面板, 箱寬/2)；座位鎖定時喇叭中點橫向對齊主位，兩支都朝內，
    箱背的角一定往外，左右外側也至少 min(箱深−聲學中心離前面板, 箱寬/2)。只扣一定伸出的量，不會誤擋可行的設定；
    伸出桌緣不超過接觸界線不算超出，跟候選預篩「箱體超出桌面」同一把界線。
    """
    if project.speaker_setup is None or project.speaker_setup.mount != "desk":
        return True
    boxes = furniture_boxes(project, contact_rel=contact_rel)
    table = next(item.box for item in boxes.furniture if item.box.kind in (FurnitureKind.DESK, FurnitureKind.COFFEE_TABLE))
    wall = Wall.from_name(settings.front_wall)
    axis = wall.axis()
    inward = 1.0 if wall.kind() == "zero" else -1.0
    toward_wall, toward_listener, sideways = _always_out(settings.cabinet)
    low_margin, high_margin = (toward_wall, toward_listener) if inward > 0.0 else (toward_listener, toward_wall)
    contact = boxes.margin_m
    front = settings.front_distance_m
    along = sorted(wall.plane(project.scene.room_m) + inward * value for value in (front.low, front.high))
    if max(along[0], table.minimum_m[axis] + low_margin - contact) > min(along[1], table.maximum_m[axis] - high_margin + contact):
        return False
    across = project.receiver_set.primary.position_m[1 - axis]
    maximum = min(settings.spacing_m.high, 2.0 * (across - table.minimum_m[1 - axis] - sideways + contact),
                  2.0 * (table.maximum_m[1 - axis] - sideways - across + contact))
    return settings.spacing_m.low <= maximum


DESK_REACH_NOTE = "（只扣了箱體朝主位時一定伸出聲學中心的部分；範圍內也不一定都放得上）"


def _desk_reach_problems(project: Scheme, settings: LayoutSettings, *, contact_rel: float) -> tuple[SchemeProblem, ...]:
    """沒鎖定時的必要條件：承托的桌子跟著主位走，桌面相對主位固定；聲學中心在主位正前方聆聽距離、左右各半個間距。

    一定伸出的量與接觸界線照 _desk_possible，聆聽距離與間距各自判，只擋一定全滅的範圍；
    訊息寫的是必要範圍，範圍內也不一定都放得上。書桌與茶几一定跟著主位（方案驗證拒收釘在房間裡的），所以桌面相對主位的位置跟離前牆無關。
    """
    boxes = furniture_boxes(project, contact_rel=contact_rel)
    table = next(item for item in boxes.furniture if item.box.kind in (FurnitureKind.DESK, FurnitureKind.COFFEE_TABLE))
    fx, fy = project_facing(project)
    px, py, _ = project.receiver_set.primary.position_m
    corners = tuple((x, y) for x in (table.box.minimum_m[0], table.box.maximum_m[0])
                    for y in (table.box.minimum_m[1], table.box.maximum_m[1]))
    # 主位座標系：前方 f、左方 (−f_y, f_x)；候選換前牆時桌子跟著轉，這兩個量不變。
    ahead = tuple((x - px) * fx + (y - py) * fy for x, y in corners)
    left = tuple((y - py) * fx - (x - px) * fy for x, y in corners)
    toward_wall, toward_listener, sideways = _always_out(settings.cabinet)
    near, far = min(ahead) + toward_listener, max(ahead) - toward_wall
    widest = 2.0 * min(max(left) - sideways, -min(left) - sideways)
    contact = boxes.margin_m  # 每支箱體的角可以伸出桌緣到這把界線；間距兩支各算一次。
    listening = settings.listening_distance_m
    assert listening is not None  # 設定驗證已保證未鎖定時必填。
    problems = []
    if max(listening.low, near - contact) > min(listening.high, far + contact):
        reach = (f"聲學中心至少要落在主位前方 {near!r}～{far!r} m 之內" if near <= far
                 else "桌面前後深度扣掉之後放不下聲學中心")
        problems.append(SchemeProblem("settings.layout.listening_distance_m",
            f"喇叭放桌面時聆聽距離範圍 {listening.low!r}～{listening.high!r} m 內，箱體都放不上桌面頂："
            f"桌子跟著主位走，{reach}" + DESK_REACH_NOTE))
    if settings.spacing_m.low > widest + 2.0 * contact:
        problems.append(SchemeProblem("settings.layout.spacing_m",
            f"喇叭放桌面時間距下限 {settings.spacing_m.low!r} m 超過桌面最多放得下的 {widest!r} m" + DESK_REACH_NOTE))
    return tuple(problems)


def check_desk_reach(project: Scheme, settings: LayoutSettings) -> None:
    """建目錄之前才呼叫；座位鎖定時桌面由 check_seat_lock 判，沒放桌面的不讀登記簿。"""
    if settings.seat_locked or project.speaker_setup is None or project.speaker_setup.mount != "desk":
        return
    try:
        problems = _desk_reach_problems(project, settings,
                                        contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    except ValueError as error:
        raise SchemeValidationError((SchemeProblem("settings.layout", str(error)),)) from error
    if problems:
        raise SchemeValidationError(problems)


def _reach(project: Scheme, settings: LayoutSettings, params: LayoutParams) -> tuple[float, float]:
    """照候選同一條算式擺一次，回兩支喇叭聲學中心到主位三維距離的最小與最大。"""
    placement = layout.place(project, settings, params)
    values = [distance(center, placement.primary) for center in (placement.left, placement.right)]
    return min(values), max(values)


def check_listening_reach(project: Scheme, settings: LayoutSettings) -> None:
    """型號適用聆聽距離（喇叭聲學中心到主位的三維距離）跟搜尋範圍碰不到，就在建目錄之前拒收（#765）。

    三維距離對聆聽距離、間距都只會變大（座位鎖定時聆聽距離隨離前牆變小），所以範圍兩端各擺一次：
    最遠那端仍不到下限、或最近那端已超過上限，整場一定全滅。沒鎖定時離前牆只改座標的浮點尾差，
    不同離前牆的候選會差最後一位（候選那邊判這條沒有容差），所以比的時候留一把接觸界線，剛好碰界線的照樣放行。
    """
    limits = settings.listening_range_m
    if limits is None:
        return
    envelope = settings.room_range
    if envelope is not None:
        original = project.scene.room_m
        maximum = Room(*(edge if span is None else span.high for edge, span in zip(
            (original.Lx, original.Ly, original.Lz), (envelope.Lx, envelope.Ly, envelope.Lz), strict=True)))
        project = layout.project_in(project, maximum)
    room = project.scene.room_m
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz),
                              contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    front, spacing = settings.front_distance_m, settings.spacing_m
    if settings.seat_locked:
        far = LayoutParams(front.low, spacing.high, derived_listening_distance(project, settings, front.low))
        near = LayoutParams(front.high, spacing.low, derived_listening_distance(project, settings, front.high))
    else:
        listening = settings.listening_distance_m
        assert listening is not None  # 設定驗證已保證未鎖定時必填。
        far = LayoutParams(front.low, spacing.high, listening.high)
        near = LayoutParams(front.low, spacing.low, listening.low)
    nearest, farthest = _reach(project, settings, near)[0], _reach(project, settings, far)[1]
    if farthest < limits.low - margin or nearest > limits.high + margin:
        raise SchemeValidationError((SchemeProblem("settings.layout.listening_range_m",
            f"型號適用聆聽距離 {limits.low!r}～{limits.high!r} m（喇叭聲學中心到主位的三維距離）跟搜尋範圍碰不到："
            f"範圍兩端擺出來的三維距離只有 {nearest!r}～{farthest!r} m"),))



def check_room_plan(project: Scheme, settings: LayoutSettings, *, stage_one: bool) -> None:
    """非長方形房間（專案帶平面或要搜房型，票 #1403）建目錄之前的幾條：搜房型只在第一階段、前牆一致、
    搜房型時專案平面左右對稱；候選的斜牆材質與門窗分區由 stage_one_walls.refit_walls 每題補。
    第二階段（第四刀 c）照專案平面擺位。"""
    plan = project.scene.plan
    searched = settings.room_range is not None and settings.room_range.plan is not None
    if plan is None and not searched:
        return
    problems = []
    if not stage_one and searched:
        problems.append(SchemeProblem("settings.layout.room_range.plan", "第二階段房型要固定：搜房型只在第一階段"))
    if plan is not None and plan.front_wall != settings.front_wall:
        problems.append(SchemeProblem("settings.layout.front_wall",
                                      f"前牆要跟房間平面的前牆一樣（平面是 {plan.front_wall}，設定是 {settings.front_wall}）"))
    if searched and plan is not None and not layout.is_symmetric(plan):
        problems.append(SchemeProblem("scene.plan", "房型搜尋目前只做左右對稱，專案平面左右不對稱"))
    if problems:
        raise SchemeValidationError(tuple(problems))
    if plan is not None:
        check_inside_plan(project)  # 專案的喇叭與座位落在平面外，求解入口會擋；建目錄前就先擋。
        if not stage_one:
            # 第二階段起原方案走房間殼那一路：貼牆、貼地或貼天花的點求解入口會擋，建目錄前就先擋（#1449 回頭審）。
            check_clear_of_shell(project)


_Pair = tuple[float, float]  # 一格的（下限, 上限）公尺


def _shortest_side_wall_m(project: Scheme, settings: LayoutSettings) -> float:
    """整個房型範圍裡「較長那一面」側牆最短可能多長（下界）：任一面側牆超過上限，這間房就建不成。

    側牆是前後兩個真轉角連成的斜線（plan_walls 的轉角）：前後長取下限、兩端內推取最接近的一對；
    切角沿側牆的腿從兩端照實扣（沒真的切時牆更長），只扣可能真切的角（見 ``leg``）。
    """
    limits = settings.room_range
    assert limits is not None
    depth_axis, width_axis = ("Lx", "Ly") if settings.front_wall in ("x0", "xL") else ("Ly", "Lx")

    def bounds(axis: str) -> tuple[float, float]:
        span, fixed = getattr(limits, axis), getattr(project.scene.room_m, axis)
        return (fixed, fixed) if span is None else (span.low, span.high)

    (depth, depth_high), (width_low, _) = bounds(depth_axis), bounds(width_axis)
    plan, walls = project.scene.plan, plan_limits()
    if limits.plan is None:
        if plan is None:
            return depth

        def fixed(value: float) -> _Pair:
            return value, value

        sides: list[tuple[_Pair, _Pair, tuple[_Pair, _Pair], tuple[_Pair, _Pair]]] = [
            (fixed(side.front_inset_m), fixed(side.back_inset_m), (fixed(front.along_end_m), fixed(front.along_side_m)),
             (fixed(back.along_end_m), fixed(back.along_side_m)))
            for side, front, back in ((plan.left, plan.front_left, plan.back_left),
                                      (plan.right, plan.front_right, plan.back_right))]
        end_insets = {"front": plan.left.front_inset_m + plan.right.front_inset_m,
                      "back": plan.left.back_inset_m + plan.right.back_inset_m}
    else:
        cells = {name: (value, value) for name, value in zip(layout.PLAN_QUANTITIES, layout.plan_values(plan), strict=True)}
        cells |= {name: (span.low, span.high) for name, span in zip(layout.PLAN_QUANTITIES, limits.plan.spans(), strict=True)
                  if span is not None}
        sides = [(cells["plan_side_front_inset"], cells["plan_side_back_inset"],
                  (cells["plan_front_corner_end"], cells["plan_front_corner_side"]),
                  (cells["plan_back_corner_end"], cells["plan_back_corner_side"]))]
        end_insets = {"front": 2.0 * cells["plan_side_front_inset"][1], "back": 2.0 * cells["plan_side_back_inset"][1]}

    def leg(end: str, corner: tuple[_Pair, _Pair], near: _Pair, far: _Pair) -> float:
        """這個角沿側牆的腿最多扣多少；照 plan_walls._effective，整個範圍都不切的角不扣。

        任一條腿最多不超過長度容差就不切。端牆可能縮成一點時 _effective 照給的腿算有切，照扣。其餘用斜牆長度的上界：
        端牆方向固定、側牆傾角隨內推差變，斜牆平方是 e² + s² + 2·e·s·c，c 是側牆傾角的餘弦項、取整個範圍最大值；
        對 e、s 是凸的，最大值落在兩腿範圍（下限、上限）的四個頂點。上界再加長度容差吸收浮點捨入（同建檔預檢的選項 A），
        還短於最短牆就不切。
        """
        e, s = corner[0][1], corner[1][1]
        if e <= walls.tolerance_m or s <= walls.tolerance_m:
            return 0.0
        if width_low - end_insets[end] <= 0.0:
            return s
        gap = near[1] - far[0]
        cosine = gap / math.hypot(depth if gap >= 0.0 else depth_high, gap)
        reach = math.sqrt(max(max(0.0, a * a + b * b + 2.0 * a * b * cosine) for a in corner[0] for b in corner[1]))
        return 0.0 if walls.too_short(reach + walls.tolerance_m) else s

    def shortest(front: _Pair, back: _Pair, front_corner: tuple[_Pair, _Pair], back_corner: tuple[_Pair, _Pair]) -> float:
        gap = max(0.0, back[0] - front[1], front[0] - back[1])
        return math.hypot(depth, gap) - leg("front", front_corner, front, back) - leg("back", back_corner, back, front)

    return max(shortest(*side) for side in sides)


def check_room_range(project: Scheme, settings: LayoutSettings) -> None:
    """建目錄前只擋外框必定全滅的面積、側牆長度或耳距；專案房間本身不必落在外框內。"""
    limits = settings.room_range
    if limits is None:
        return
    maximum, shortest = room_input_bounds().max_length_m, _shortest_side_wall_m(project, settings)
    # 每一題的側牆都超過房型輸入上限（#1848），開跑後每題都建不成方案；建目錄前就擋（#1933）。下界是實數算的，
    # 逐題量牆是浮點：剛好 100 m 的候選下界可能多出 1e-14 m 級的捨入，所以多讓已登記、只吸收浮點捨入的平面長度容差
    # 才拒收（指揮 2026-12-14 選 A）；逐題判定照舊嚴格大於上限，漏過的不到 1 奈米範圍逐題記不合法。
    if shortest > maximum + plan_limits().tolerance_m:
        raise SchemeValidationError((SchemeProblem("settings.layout.room_range",
            f"房型範圍裡每個候選的側牆都超過 {maximum:g} 公尺（最短也有 {shortest:.3f} m）：每段牆的長度都不得超過 {maximum:g} 公尺"),))
    room = project.scene.room_m
    minimum = limits.min_floor_area_m2
    if minimum is not None:
        # 房型不搜時照專案平面圍出來的面積量（搜房型時上限仍是外框，只擋必定全滅的）。
        fixed_area = layout.floor_area_m2(room, project.scene.plan if limits.plan is None else None)
        if limits.Lx is None and limits.Ly is None and fixed_area < minimum:
            raise SchemeValidationError((SchemeProblem("settings.layout.room_range",
                f"地板兩邊都不可調：專案地板面積 {fixed_area!r} m² 小於最小地板面積 {minimum!r} m²"),))
        maximum_x = room.Lx if limits.Lx is None else limits.Lx.high
        maximum_y = room.Ly if limits.Ly is None else limits.Ly.high
        if maximum_x * maximum_y < minimum:
            raise SchemeValidationError((SchemeProblem("settings.layout.room_range",
                f"外框最大地板面積 {maximum_x * maximum_y!r} m² 小於最小地板面積 {minimum!r} m²"),))
    check_listening_reach(project, settings)


def check_seat_lock(project: Scheme, settings: LayoutSettings) -> None:
    """建目錄之前才呼叫；open 不重驗新限制。"""
    if not settings.seat_locked:
        return
    contact_rel = furniture_contact_rel(default_precision_contracts_path())
    room = project.scene.room_m
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz), contact_rel=contact_rel)
    try:
        problems = (*_geometric_problems(project, settings, margin),
                    *_keep_out_problems(project, settings, contact_rel=contact_rel))
        # 桌面判準也要用前牆算；牆錯時只報前牆那條。
        if settings.front_wall == front_wall_of(project) and not _desk_possible(project, settings, contact_rel=contact_rel):
            problems = (*problems, SchemeProblem("settings.layout",
                "座位鎖定時離前牆與間距範圍內，沒有任何一組能讓兩支喇叭的箱體放上桌面頂（箱體朝主位時一定伸出聲學中心的部分已扣掉）"))
    except ValueError as error:
        raise SchemeValidationError((SchemeProblem("settings.layout.seat_locked", str(error)),)) from error
    if problems:
        raise SchemeValidationError(problems)


def _metres(value: float, digits: int = 3) -> str:
    """給人看的公尺：平常取到公釐、去掉尾零。"""
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _digits_apart(more: float, less: float) -> int:
    """同一句裡兩個數字寫幾位：平常公釐；寫到公釐會變成「差 0」或兩個一樣的，就多寫到看得出差別（同 seat_rear.js 的 apart）。"""
    return next((digits for digits in range(3, 9)
                 if _metres(more - less, digits) != "0" and _metres(more, digits) != _metres(less, digits)), 9)


def check_seat_rear(project: Scheme, settings: LayoutSettings) -> None:
    """座位離後牆至少（#1414）：整場一定放不下就在建目錄之前講清楚；接觸界線跟逐題判定同一把。

    座位鎖定時量鎖定的位置，不足只講差多少、不搬座位。沒鎖定時看離前牆、離喇叭都取最近那一端放不放得下；
    房間尺寸也在搜時用外框最深的那一邊（有平面時實際只會更淺），只擋必定全滅的。
    """
    minimum = settings.seat_rear_wall_min_m
    if minimum is None:
        return
    original, limits = project.scene.room_m, settings.room_range
    room = original if limits is None else Room(*(edge if span is None else span.high for edge, span in zip(
        (original.Lx, original.Ly, original.Lz), (limits.Lx, limits.Ly, limits.Lz), strict=True)))
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz),
                              contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    path = "settings.layout.seat_rear_wall_min_m"
    if settings.seat_locked:
        primary = Point(*project.receiver_set.primary.position_m)
        rear = constraints.seat_rear_distance_m(project, settings.front_wall, primary)
        if minimum - rear > margin:
            digits = _digits_apart(minimum, rear)
            raise SchemeValidationError((SchemeProblem(path,
                f"座位鎖定，現在離後牆 {_metres(rear, digits)} 公尺，少於要求的 {_metres(minimum, digits)} 公尺"
                f"（差 {_metres(minimum - rear, digits)} 公尺）；座位不會自動搬"),))
        return
    front, listening = settings.front_distance_m, settings.listening_distance_m
    assert listening is not None  # 設定驗證已保證未鎖定時必填。
    ahead = front.low + listening.low
    if limits is None:
        nearest = layout.place(project, settings, LayoutParams(front.low, settings.spacing_m.low, listening.low))
        depth = ahead + constraints.seat_rear_distance_m(project, settings.front_wall, nearest.primary)
    else:
        depth = room.length(Wall.from_name(settings.front_wall).axis())
    if ahead + minimum - depth > margin:
        raise SchemeValidationError((SchemeProblem(path,
            f"房間太短，座位放不下：喇叭離前牆至少 {_metres(front.low)} 公尺、"
            f"座位離喇叭至少 {_metres(listening.low)} 公尺、座位離後牆至少 {_metres(minimum)} 公尺，"
            f"加起來要 {_metres(ahead + minimum)} 公尺，前後只有 {_metres(depth)} 公尺"),))
