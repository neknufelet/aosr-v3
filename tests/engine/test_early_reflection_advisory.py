"""純幾何 1–2 階早期反射提醒單（票 #1978）。

答案一律在這支檔裡用標準庫自己硬算：自己從平面的數字推轉角、自己鏡射、自己驗落點、自己量橢圓，不借產品的
任何幾何輔助函式。房間全是編的（長方形、切角加斜側牆），座標刻意不對稱、不落在牆邊或牆角。
"""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest
from pydantic import ValidationError

from aosr.config.paths import config_path
from aosr.config.quality_targets import SettingEntry, load_quality_targets
from aosr.reporting.early_reflection_advisory import (
    AdvisoryPath, BoxWallName, EarlyReflectionAdvisory, WallOpening, early_reflection_advisory, scheme_openings,
)
from aosr.reporting.early_reflection_footprint import (
    Ellipse, Ring, contains, intersection, panel_fits, panel_shift_m, rectangle,
)
from aosr.reporting.physics_identity import physics_import_closure
from aosr.reporting.scheme import Scheme
from aosr.scoring.reflections import WINDOW_KEY
from tests.engine import _scoring_source_model_control as control
from tests.engine._zone_tally_room import Case, eight_faces, four_corners

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Plane = tuple[Vec3, float]

C = 343.0
TOL = 1e-9
WINDOW_MS, FREQUENCY_HZ, CLOUD_M = 20.0, 500.0, 2.0
BOX: Vec3 = (6.1, 4.3, 2.9)
LEFT: Vec3 = (1.21, 1.07, 1.15)
RIGHT: Vec3 = (1.34, 3.02, 1.23)
SEAT: Vec3 = (3.93, 2.06, 1.11)
NO_CUT = (0.0, 0.0)
CORNERS = ("front_left", "front_right", "back_left", "back_right")


def _plan(front_wall: str = "x0", *, left: Vec2 = (0.0, 0.0), right: Vec2 = (0.0, 0.0),
          cuts: Mapping[str, Vec2] | None = None) -> dict[str, object]:
    chosen = {name: (cuts or {}).get(name, NO_CUT) for name in CORNERS}
    return {"front_wall": front_wall,
            "left": {"front_inset_m": left[0], "back_inset_m": left[1]},
            "right": {"front_inset_m": right[0], "back_inset_m": right[1]},
            **{name: {"along_end_m": cut[0], "along_side_m": cut[1]} for name, cut in chosen.items()}}


def _scheme(*, box: Vec3 = BOX, left: Vec3 = LEFT, right: Vec3 = RIGHT, seat: Vec3 = SEAT,
            plan: dict[str, object] | None = None, zones: dict[str, object] | None = None) -> Scheme:
    """一份合成方案；材料是隨便一個固定阻抗（提醒單不看材料）。"""
    material = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
    walls: dict[str, object] = {wall: [{"area": "whole_wall", "material": material}]
                                for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}
    scene: dict[str, object] = {"room_m": dict(zip(("Lx", "Ly", "Lz"), box, strict=True)), "sound_speed_m_s": C,
                                "density_kg_m3": 1.2, "surface_zones_by_wall": walls | (zones or {})}
    if plan is not None:
        scene["plan"] = plan
    receivers = control.receivers().model_dump(mode="json")
    base = next(item["position_m"] for item in receivers["points"] if item["role"] == "primary")
    for item in receivers["points"]:
        offset = [a - b for a, b in zip(item["position_m"], base, strict=True)]
        item["position_m"] = [s + 0.1 * d for s, d in zip(seat, offset, strict=True)]
    group = control.group().model_dump(mode="json")
    names = {channel["role"]: channel["speaker_id"] for channel in group["channels"]}
    return Scheme.model_validate({
        "schema_version": "aosr.scheme.v1", "scheme_id": "advisory-synthetic", "purpose": control.PURPOSE, "scene": scene,
        "source_model": "omnidirectional", "channel_group": group, "receiver_set": receivers,
        "speakers": {names["left"]: dict(zip("xyz", left, strict=True)),
                     names["right"]: dict(zip("xyz", right, strict=True))}})


# ── 獨立硬算 ────────────────────────────────────────────────────────────────────────


def _toward(a: Vec2, b: Vec2, distance: float) -> Vec2:
    length = math.dist(a, b)
    return a[0] + (b[0] - a[0]) * distance / length, a[1] + (b[1] - a[1]) * distance / length


def _corners_by_hand(depth: float, width: float, left: Vec2, right: Vec2, cuts: Mapping[str, Vec2]) -> dict[str, tuple[Vec2, Vec2]]:
    """平面框（前牆在 x=0、左側牆在 y=0 那一側）每面牆的兩端，逆時針。"""
    fl, bl = (0.0, left[0]), (depth, left[1])
    br, fr = (depth, width - right[1]), (0.0, width - right[0])

    def two(name: str, here: Vec2, end: Vec2, side: Vec2) -> tuple[Vec2, Vec2]:
        """（沿前後牆量的那一點，沿側牆量的那一點）；沒切就是轉角本身。"""
        along_end, along_side = cuts.get(name, NO_CUT)
        return (_toward(here, end, along_end), _toward(here, side, along_side)) if along_end else (here, here)

    fl_end, fl_side = two("front_left", fl, fr, bl)
    bl_end, bl_side = two("back_left", bl, br, fl)
    br_end, br_side = two("back_right", br, bl, fr)
    fr_end, fr_side = two("front_right", fr, fl, br)
    walls = {"front_left": (fl_end, fl_side), "left": (fl_side, bl_side), "back_left": (bl_side, bl_end),
             "back": (bl_end, br_end), "back_right": (br_end, br_side), "right": (br_side, fr_side),
             "front_right": (fr_side, fr_end), "front": (fr_end, fl_end)}
    return {name: ends for name, ends in walls.items() if ends[0] != ends[1]}


def _turned(front_wall: str, box: Vec3, p: Vec2) -> Vec2:
    """平面框換房間座標：前牆是外框的哪一面，就轉幾個直角。"""
    lx, ly, _ = box
    return {"x0": p, "xL": (lx - p[0], ly - p[1]), "y0": (lx - p[1], p[0]), "yL": (p[1], ly - p[0])}[front_wall]


def _walls_by_hand(front_wall: str, box: Vec3, left: Vec2 = NO_CUT, right: Vec2 = NO_CUT,
                   cuts: Mapping[str, Vec2] | None = None) -> dict[str, tuple[Vec2, Vec2]]:
    depth, width = (box[0], box[1]) if front_wall in ("x0", "xL") else (box[1], box[0])
    return {name: (_turned(front_wall, box, a), _turned(front_wall, box, b))
            for name, (a, b) in _corners_by_hand(depth, width, left, right, cuts or {}).items()}


def _planes(walls: Mapping[str, tuple[Vec2, Vec2]], height: float) -> dict[str, Plane]:
    """每一面朝房內的單位法線與常數；牆段逆時針走，房內在左手邊。"""
    out: dict[str, Plane] = {"floor": ((0.0, 0.0, 1.0), 0.0), "ceiling": ((0.0, 0.0, -1.0), -height)}
    for name, (a, b) in walls.items():
        length = math.dist(a, b)
        normal = (-(b[1] - a[1]) / length, (b[0] - a[0]) / length, 0.0)
        out[name] = (normal, normal[0] * a[0] + normal[1] * a[1])
    return out


def _height(plane: Plane, p: Vec3) -> float:
    return sum(a * b for a, b in zip(plane[0], p, strict=True)) - plane[1]


def _mirror(plane: Plane, p: Vec3) -> Vec3:
    h = _height(plane, p)
    x, y, z = (a - 2.0 * h * n for a, n in zip(p, plane[0], strict=True))
    return x, y, z


def _trace(planes: Mapping[str, Plane], names: Sequence[str], source: Vec3, seat: Vec3) -> tuple[float, list[Vec3]] | None:
    images = [source]
    for name in names:
        if _height(planes[name], images[-1]) <= 0.0:
            return None
        images.append(_mirror(planes[name], images[-1]))
    point, hits = seat, []
    for name, image in zip(reversed(names), reversed(images[1:]), strict=True):
        near, far = _height(planes[name], point), _height(planes[name], image)
        if near - far <= 0.0:
            return None
        t = near / (near - far)
        x, y, z = (p + t * (q - p) for p, q in zip(point, image, strict=True))
        point = (x, y, z)
        if not 0.0 < t < 1.0 or any(_height(plane, point) < -1e-9 for plane in planes.values()):
            return None
        hits.append(point)
    return math.dist(images[-1], seat), hits[::-1]


def _answers(planes: Mapping[str, Plane], source: Vec3, seat: Vec3) -> dict[tuple[str, ...], tuple[float, list[Vec3]]]:
    """20 ms 內每一條 1、2 階路徑：牆面次序 → （總長，落點）。"""
    direct, found = math.dist(source, seat), {}
    for names in itertools.chain(((name,) for name in planes), itertools.permutations(planes, 2)):
        answer = _trace(planes, names, source, seat)
        if answer is not None and 1000.0 * (answer[0] - direct) / C <= WINDOW_MS:
            found[names] = answer
    return found


def _walls_of(path: AdvisoryPath) -> tuple[str, ...]:
    return tuple(bounce.wall for bounce in path.bounces)


def _check_paths(got: EarlyReflectionAdvisory, planes: Mapping[str, Plane], speakers: Mapping[str, Vec3], seat: Vec3) -> None:
    for role, source in speakers.items():
        answers = _answers(planes, source, seat)
        rows = {_walls_of(path): path for path in got.paths if path.speaker_role == role}
        assert len(rows) == sum(path.speaker_role == role for path in got.paths)
        assert set(rows) == set(answers)
        direct = math.dist(source, seat)
        for names, (length, hits) in answers.items():
            path = rows[names]
            assert path.order == len(names)
            assert path.length_m == pytest.approx(length, abs=TOL)
            assert path.delay_ms == pytest.approx(1000.0 * (length - direct) / C, abs=TOL)
            assert path.geometric_level_db == pytest.approx(-20.0 * math.log10(length / direct), abs=TOL)
            before, gone = source, 0.0
            for bounce, hit in zip(path.bounces, hits, strict=True):
                assert math.dist(bounce.point_m, hit) < TOL
                gone += math.dist(before, hit)
                cos = abs(_height(planes[bounce.wall], before)) / math.dist(before, hit)
                diameter = 2.0 * math.sqrt(C / FREQUENCY_HZ * gone * (length - gone) / length)
                assert bounce.zone_diameter_m == pytest.approx(diameter, abs=TOL)
                assert bounce.zone_long_axis_m == pytest.approx(diameter / cos, abs=1e-8)
                assert math.cos(math.radians(bounce.incidence_deg)) == pytest.approx(cos, abs=TOL)
                before = hit


# ── 路徑 ──────────────────────────────────────────────────────────────────────────


def test_rectangle_paths_match_hand_computed_images() -> None:
    got = early_reflection_advisory(_scheme())
    planes = _planes(_walls_by_hand("x0", BOX), BOX[2])
    _check_paths(got, planes, {"left": LEFT, "right": RIGHT}, SEAT)
    assert sum(path.order == 1 for path in got.paths) == 12  # 六面牆 × 兩支喇叭
    # 另用長方體的閉式鏡像核一條：左喇叭先打左側牆（y=0）再打天花。
    image = (LEFT[0], -LEFT[1], 2.0 * BOX[2] - LEFT[2])
    row = next(p for p in got.paths if p.speaker_role == "left" and _walls_of(p) == ("left", "ceiling"))
    assert row.length_m == pytest.approx(math.dist(image, SEAT), abs=TOL)


SIDE_LEFT, SIDE_RIGHT = (0.12, 0.31), (0.27, 0.08)
CUTS: dict[str, Vec2] = {"front_left": (0.9, 0.7), "front_right": (0.6, 0.8), "back_left": (1.1, 1.0), "back_right": (0.8, 1.2)}


@pytest.mark.parametrize("front_wall", ["x0", "xL", "y0", "yL"])
def test_cut_corner_and_slanted_paths_match_hand_computed_images(front_wall: str) -> None:
    """前後四個切角加斜側牆；前牆是外框哪一面都要對（四個方向抓座標轉錯、牆名轉錯）。"""
    # 平面框裡的同一間房（前後 6.1、左右 4.3），外框跟著前牆轉。
    box = BOX if front_wall in ("x0", "xL") else (BOX[1], BOX[0], BOX[2])

    def turned(p: Vec3) -> Vec3:
        return (*_turned(front_wall, box, (p[0], p[1])), p[2])

    left, right, seat = turned(LEFT), turned(RIGHT), turned(SEAT)
    got = early_reflection_advisory(_scheme(box=box, left=left, right=right, seat=seat,
                                            plan=_plan(front_wall, left=SIDE_LEFT, right=SIDE_RIGHT, cuts=CUTS)))
    walls = _walls_by_hand(front_wall, box, SIDE_LEFT, SIDE_RIGHT, CUTS)
    assert len(walls) == 8
    _check_paths(got, _planes(walls, box[2]), {"left": left, "right": right}, seat)
    assert got.front_wall == front_wall
    assert got.summary.total.first_order_on_corner > 0
    reference = early_reflection_advisory(_scheme(plan=_plan("x0", left=SIDE_LEFT, right=SIDE_RIGHT, cuts=CUTS)))
    assert len(got.paths) == len(reference.paths)


@pytest.mark.parametrize(("case", "zone_ids"), [(eight_faces, ["auto1"]), (four_corners, ["z1", "auto1"])], ids=["one-whole-zone", "two-zones"])
def test_zoned_corners_give_the_same_paths_as_the_same_room_unzoned(case: Callable[[], Case], zone_ids: list[str]) -> None:
    """斜牆有分區（#2117）：分區只管貼什麼材料、不動幾何，所以整份提醒跟同一間房「斜牆不分區」一個位元都不差。"""
    zoned = Scheme.model_validate(case().document)
    document = zoned.model_dump(mode="json")
    plan = document["scene"]["plan"]
    cells = plan.pop("corner_zones")
    assert {corner: [cell["id"] for cell in found] for corner, found in cells.items()} == dict.fromkeys(("front_left", "front_right"), zone_ids)
    # 側牆分了區，斜牆就一定要自帶材質：不分區的那一間整面照第一區的材料（提醒單不看材料）。
    plan["corner_materials"] = (plan.get("corner_materials") or {}) | {corner: {"material": found[0]["material"]} for corner, found in cells.items()}
    got, plain = early_reflection_advisory(zoned), early_reflection_advisory(Scheme.model_validate(document))
    # 兩面分了區的斜牆，一次反射都真的打得到；打不到的座位在修之前也算得出來，考不到東西。
    assert {hit.wall for hit in got.corners.extra_first_order} >= {"front_left", "front_right"}
    assert [(path.speaker_role, _walls_of(path), path.delay_ms) for path in got.paths] == [
        (path.speaker_role, _walls_of(path), path.delay_ms) for path in plain.paths]
    assert got == plain


def test_only_paths_inside_the_window_are_listed() -> None:
    box, seat = (14.0, 4.3, 2.9), (3.93, 2.06, 1.11)
    got = early_reflection_advisory(_scheme(box=box, seat=seat))
    planes = _planes(_walls_by_hand("x0", box), box[2])
    _check_paths(got, planes, {"left": LEFT, "right": RIGHT}, seat)
    late = _trace(planes, ("back",), LEFT, seat)
    assert late is not None and 1000.0 * (late[0] - math.dist(LEFT, seat)) / C > WINDOW_MS
    assert all(bounce.wall != "back" for path in got.paths for bounce in path.bounces)


def test_reflection_at_exactly_twenty_ms_is_listed_wherever_the_seat_is() -> None:
    """喇叭離前牆 x、主位在同一條軸線上：前牆一次反射永遠多走 2x，主位前後挪不影響；2 × 3.43 m ÷ 343 m/s 剛好 20 ms。

    浮點算出來會是 20 差一兩個末位（主位 5.5 偏少、5.53 偏多），列不列得到、記成多少都不能看主位放哪：一律剛好記 20.0；
    真的超過的（多 0.4 奈米也是）照樣不列，真的不到的照原值記。"""
    box = (8.0, 6.0, 3.2)
    for x in (3.429999, 3.43, 3.4300000002, 3.430001):
        for seat_x in (5.5, 5.53, 4.07, 6.01, 7.39):
            got = early_reflection_advisory(_scheme(box=box, left=(x, 2.0, 1.6), right=(x, 4.0, 1.6), seat=(seat_x, 2.0, 1.6), plan=_plan()))
            front = [p.delay_ms for p in got.paths if p.speaker_role == "left" and _walls_of(p) == ("front",)]
            assert len(front) == (x <= 3.43), (x, seat_x)
            assert all(delay == pytest.approx(2000.0 * x / C, abs=TOL) and delay <= WINDOW_MS for delay in front)
            assert all((delay == WINDOW_MS) == (x == 3.43) for delay in front), (x, seat_x, front)
            assert EarlyReflectionAdvisory.model_validate_json(got.model_dump_json()) == got


def test_rectangle_front_wall_follows_the_speakers() -> None:
    """沒有平面的長方形房：喇叭在主位的哪一側，哪一側就是前牆；左右照面向前牆時的左右手。"""
    box = (BOX[1], BOX[0], BOX[2])
    left, right, seat = ((*_turned("yL", box, (p[0], p[1])), p[2]) for p in (LEFT, RIGHT, SEAT))
    got = early_reflection_advisory(_scheme(box=box, left=left, right=right, seat=seat))
    assert got.front_wall == "yL"
    bounces = {b.wall: b.room_wall for p in got.paths for b in p.bounces}
    assert bounces == {"front": "yL", "back": "y0", "left": "x0", "right": "xL", "floor": "floor", "ceiling": "ceiling"}


def test_straight_hit_and_room_edge_hit_stay_finite() -> None:
    """兩種退化：垂直打牆（處理圈就是圓）；剛好打在兩面牆交線上（同一點連撞兩面，只算一條、方向照樣算得出來）。"""
    got = early_reflection_advisory(_scheme(left=(1.3, 1.3, 1.2), right=(1.3, 3.0, 1.2), seat=(2.6, 2.6, 1.2)))
    edge = [path for path in got.paths if path.speaker_role == "left" and set(_walls_of(path)) == {"front", "left"}]
    assert len(edge) == 1
    assert edge[0].length_m == pytest.approx(math.hypot(3.9, 3.9), abs=TOL)
    assert all(bounce.point_m == pytest.approx((0.0, 0.0, 1.2), abs=1e-6) for bounce in edge[0].bounces)
    assert all(bounce.incidence_deg == pytest.approx(45.0, abs=1e-6) for bounce in edge[0].bounces)
    ahead = early_reflection_advisory(_scheme(left=(1.3, 2.0, 1.2), right=(1.3, 3.0, 1.2), seat=(3.6, 2.0, 1.2)))
    straight = next(p for p in ahead.paths if p.speaker_role == "left" and _walls_of(p) == ("front",)).bounces[0]
    assert straight.incidence_deg == pytest.approx(0.0, abs=TOL)
    assert straight.zone_long_axis_m == pytest.approx(straight.zone_diameter_m, abs=TOL)


# ── 門窗與處理圈 ──────────────────────────────────────────────────────────────────


def _opening(wall: BoxWallName, u: Vec2, v: Vec2, name: str = "w1") -> WallOpening:
    return WallOpening(room_wall=wall, opening_id=name, u_m=u, v_m=v)


def _share_by_strips(center: Vec2, direction: Vec2, long_m: float, short_m: float, wall: tuple[Vec2, Vec2],
                     opening: tuple[Vec2, Vec2]) -> float:
    """處理圈橢圓落在門窗上的比例（分母是橢圓留在牆面上的部分）：沿牆切細條，每條的上下界用橢圓方程式解出來。"""
    a, b, (cos, sin) = long_m / 2.0, short_m / 2.0, direction
    half = math.hypot(a * cos, b * sin)
    count = 400_000
    inside = total = 0.0
    qa = (sin / a) ** 2 + (cos / b) ** 2
    for index in range(count):
        x = -half + (index + 0.5) * 2.0 * half / count
        qb = 2.0 * x * sin * cos * (1.0 / a**2 - 1.0 / b**2)
        qc = x * x * ((cos / a) ** 2 + (sin / b) ** 2) - 1.0
        root = math.sqrt(max(0.0, qb * qb - 4.0 * qa * qc))
        low, high = center[1] + (-qb - root) / (2.0 * qa), center[1] + (-qb + root) / (2.0 * qa)
        for box, hit in ((wall, False), (opening, True)):
            if box[0][0] <= center[0] + x <= box[0][1]:
                chord = max(0.0, min(high, box[1][1]) - max(low, box[1][0]))
                inside, total = (inside + chord, total) if hit else (inside, total + chord)
    return inside / total


def test_openings_full_partial_missed_and_absent() -> None:
    """同一條左側牆反射，四種門窗：整圈都在窗上、只蓋到一部分、完全避開、沒有門窗。"""
    # 喇叭與主位同高，處理圈長軸剛好水平：落點與左右前後的答案手算得出來。
    left, seat, box = (1.3, 1.0, 1.4), (3.7, 2.0, 1.4), (6.0, 4.4, 2.8)
    hit = (1.3 + 2.4 / 3.0, 0.0, 1.4)  # 到牆 1.0 與 2.0，落點在三分之一處
    cos = 3.0 / math.hypot(2.4, 3.0)
    length = math.hypot(2.4, 3.0)
    diameter = 2.0 * math.sqrt(C / 500.0 * (length / 3.0) * (2.0 * length / 3.0) / length)
    long_m = diameter / cos
    u_all, v_all = (hit[0] - long_m / 2 - 0.05, hit[0] + long_m / 2 + 0.05), (1.4 - diameter / 2 - 0.05, 1.4 + diameter / 2 + 0.05)

    def check(openings: tuple[WallOpening, ...], name: str | None, share: float) -> None:
        got = early_reflection_advisory(_scheme(box=box, left=left, right=(1.3, 3.2, 1.4), seat=seat), openings=openings)
        path = next(p for p in got.paths if p.speaker_role == "left" and _walls_of(p) == ("left",))
        found = path.bounces[0]
        assert math.dist(found.point_m, hit) < TOL
        assert found.zone_diameter_m == pytest.approx(diameter, abs=TOL)
        assert found.zone_long_axis_m == pytest.approx(long_m, abs=TOL)
        assert found.zone_on_wall_share == pytest.approx(1.0, abs=TOL)
        assert found.opening_id == name and path.hits_opening is (name is not None)
        assert found.opening_share == pytest.approx(share, abs=TOL)

    check((_opening("y0", u_all, v_all),), "w1", 1.0)
    # 窗邊剛好過落點：一半；再切掉上面一半：四分之一（落點在窗角上，算命中）。
    check((_opening("y0", (hit[0], u_all[1]), v_all),), "w1", 0.5)
    check((_opening("y0", (hit[0], u_all[1]), (1.4, v_all[1])),), "w1", 0.25)
    # 落點不在窗上、圈有一段壓到：弓形面積的閉式解。
    k = 0.4
    cap = (math.acos(k) - k * math.sqrt(1.0 - k * k)) / math.pi
    check((_opening("y0", (hit[0] + k * long_m / 2, u_all[1]), v_all),), None, cap)
    # 兩個窗各壓一邊：兩塊弓形相加。
    both = (_opening("y0", (hit[0] + k * long_m / 2, u_all[1]), v_all), _opening("y0", (u_all[0], hit[0] - k * long_m / 2), v_all, "w2"))
    check(both, None, 2.0 * cap)
    check((_opening("y0", (u_all[1], u_all[1] + 0.9), v_all),), None, 0.0)
    check((_opening("yL", u_all, v_all),), None, 0.0)
    check((), None, 0.0)


def test_tilted_zone_on_a_slanted_wall_and_mirrored_frame() -> None:
    """右側牆是斜的、前牆在 xL（沿牆座標跟外框座標反向）、喇叭與主位不同高（處理圈長軸斜的）、圈有一截超出牆頂。"""
    plan = _plan("xL", right=(0.1, 0.6))
    left, right, seat = (BOX[0] - 1.21, BOX[1] - 1.07, 0.95), (BOX[0] - 1.34, BOX[1] - 3.02, 2.45), (BOX[0] - 3.93, BOX[1] - 2.06, 1.75)
    u, v = (3.1, 4.05), (1.2, 2.5)
    got = early_reflection_advisory(_scheme(left=left, right=right, seat=seat, plan=plan), openings=(_opening("y0", u, v),))
    walls = _walls_by_hand("xL", BOX, NO_CUT, (0.1, 0.6))
    planes = _planes(walls, BOX[2])
    _check_paths(got, planes, {"left": left, "right": right}, seat)
    a, b = walls["right"]
    length = math.dist(a, b)
    along = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    ends = sorted((x - a[0]) / along[0] for x in u)
    seen = 0
    for path in got.paths:
        for bounce in path.bounces:
            if bounce.wall != "right":
                assert bounce.opening_share == 0.0 and bounce.opening_id is None
                continue
            source = {"left": left, "right": right}[path.speaker_role]
            point = bounce.point_m
            before = source if bounce is path.bounces[0] else path.bounces[0].point_m
            s = (point[0] - a[0]) * along[0] + (point[1] - a[1]) * along[1]
            direction = ((point[0] - before[0]) * along[0] + (point[1] - before[1]) * along[1], point[2] - before[2])
            size = math.hypot(*direction)
            expected = _share_by_strips((s, point[2]), (direction[0] / size, direction[1] / size), bounce.zone_long_axis_m,
                                        bounce.zone_diameter_m, ((0.0, length), (0.0, BOX[2])), ((ends[0], ends[1]), v))
            assert bounce.opening_share == pytest.approx(expected, abs=2e-6)
            assert (bounce.opening_id == "w1") == (ends[0] <= s <= ends[1] and v[0] <= point[2] <= v[1])
            seen += 0.0 < expected < 1.0 and bounce.zone_on_wall_share < 1.0
    assert seen >= 2  # 真的有「部分壓到、又超出牆面」的圈


def test_second_order_paths_report_openings_too() -> None:
    window = (_opening("y0", (0.4, 5.6), (0.2, 2.7)),)
    got = early_reflection_advisory(_scheme(), openings=window)
    second = [p for p in got.paths if p.order == 2]
    assert {p.hits_opening for p in second} == {True, False}
    assert all(p.hits_opening == any(b.opening_id == "w1" for b in p.bounces) for p in got.paths)
    for part, role in ((got.summary.left, "left"), (got.summary.right, "right"), (got.summary.total, None)):
        rows = [p for p in got.paths if role is None or p.speaker_role == role]
        assert part.first_order == sum(p.order == 1 for p in rows)
        assert part.second_order == sum(p.order == 2 for p in rows)
        assert part.first_order_on_opening == sum(p.order == 1 and p.hits_opening for p in rows)
        assert part.second_order_on_opening == sum(p.order == 2 and p.hits_opening for p in rows)
        assert part.earliest_delay_ms == min(p.delay_ms for p in rows)
        assert part.max_first_order_opening_share == max(b.opening_share for p in rows if p.order == 1 for b in p.bounces)


def _zones(width: float, height: float, drawn: Mapping[str, tuple[Vec2, Vec2]]) -> list[dict[str, object]]:
    """一面牆中間畫一個框，四周補滿（補滿區的代號是 auto 接數字）。"""
    material = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
    (name, ((u0, u1), (v0, v1))), = drawn.items()
    boxes = {name: ((u0, u1), (v0, v1)), "auto1": ((0.0, width), (0.0, v0)), "auto2": ((0.0, width), (v1, height)),
             "auto3": ((0.0, u0), (v0, v1)), "auto4": ((u1, width), (v0, v1))}
    return [{"area": "rectangle", "id": key, "u_m": list(u), "v_m": list(v), "material": material}
            for key, (u, v) in boxes.items()]


def test_openings_default_to_drawn_boxes_on_upright_walls() -> None:
    """不另給清單時沿用第一階段那套認法：直立牆上畫的框算門窗，補滿的（auto 接數字）、地板天花的不算。"""
    zones: dict[str, object] = {"yL": _zones(BOX[0], BOX[2], {"window": ((1.83, 3.27), (0.64, 1.93))}),
                                "floor": _zones(BOX[0], BOX[1], {"rug": ((1.0, 3.0), (1.0, 3.0))})}
    scheme = _scheme(zones=zones)
    assert scheme_openings(scheme) == (_opening("yL", (1.83, 3.27), (0.64, 1.93), "window"),)
    got = early_reflection_advisory(scheme)
    assert got.openings == scheme_openings(scheme)
    assert {b.wall for p in got.paths for b in p.bounces if b.opening_id} == {"right"}
    assert early_reflection_advisory(scheme, openings=()).summary.total.first_order_on_opening == 0
    assert early_reflection_advisory(_scheme()).openings == ()


def test_scheme_openings_in_a_cut_room_match_the_explicit_list() -> None:
    """切角房、方案自己帶門窗分區（決賽方案的樣子）：走預設認法，跟自己傳同一個窗逐項相同，落點有沒有在窗上照手算。"""
    u, v = (1.83, 3.27), (0.64, 1.93)
    plan = _plan(left=SIDE_LEFT, right=SIDE_RIGHT, cuts=CUTS)
    own = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}}
    plan["corner_materials"] = {"front_right": own, "back_right": own}  # 側牆分了區，那一側的斜牆要自己給材質
    got = early_reflection_advisory(_scheme(plan=plan, zones={"yL": _zones(BOX[0], BOX[2], {"window": (u, v)})}))
    assert got.paths == early_reflection_advisory(_scheme(plan=plan), openings=(_opening("yL", u, v, "window"),)).paths
    planes = _planes(_walls_by_hand("x0", BOX, SIDE_LEFT, SIDE_RIGHT, CUTS), BOX[2])
    _check_paths(got, planes, {"left": LEFT, "right": RIGHT}, SEAT)
    bounces = [bounce for path in got.paths for bounce in path.bounces]
    inside = [b.wall == "right" and u[0] <= b.point_m[0] <= u[1] and v[0] <= b.point_m[2] <= v[1] for b in bounces]
    assert [b.opening_id == "window" for b in bounces] == inside and 0 < sum(inside) < len(bounces)


def test_openings_on_the_ceiling_and_cut_away_by_a_corner() -> None:
    """自己傳的清單可以放天窗；門窗被切角裁掉的那一截不算（剩下的照算），整個落在切角上的等於沒有。"""
    spot = early_reflection_advisory(_scheme()).ceiling.spots[0].point_m
    skylight = _opening("ceiling", (spot[0] - 0.2, spot[0] + 0.3), (spot[1] - 0.3, spot[1] + 0.1))
    got = early_reflection_advisory(_scheme(), openings=(skylight,))
    up = next(p for p in got.paths if p.speaker_role == "left" and _walls_of(p) == ("ceiling",)).bounces[0]
    assert up.opening_id == "w1"
    ellipse_area = math.pi / 4.0 * up.zone_diameter_m * up.zone_long_axis_m  # 天窗整個在圈裡，比例就是面積比
    assert up.zone_on_wall_share == pytest.approx(1.0, abs=TOL)
    assert up.opening_share == pytest.approx(0.5 * 0.4 / ellipse_area, abs=TOL)
    plan = _plan(cuts={"front_left": (0.8, 1.4)})  # 左側牆從 x = 1.4 才開始
    half, trimmed, gone = (early_reflection_advisory(_scheme(plan=plan), openings=(_opening("y0", (u0, u1), (0.4, 2.6)),))
                           for u0, u1 in ((0.9, 3.0), (1.4, 3.0), (0.2, 1.4)))
    assert half.paths == trimmed.paths and half.summary.total.first_order_zone_on_opening > 0
    assert gone.summary.total.first_order_zone_on_opening == 0


def test_bad_openings_are_refused() -> None:
    with pytest.raises(ValidationError):
        WallOpening.model_validate({"room_wall": "left", "opening_id": "w1", "u_m": (0.0, 1.0), "v_m": (0.0, 1.0)})
    with pytest.raises(ValidationError):
        _opening("y0", (1.0, 1.0), (0.0, 1.0))
    with pytest.raises(ValueError, match="重疊"):
        early_reflection_advisory(_scheme(), openings=(_opening("y0", (1.0, 2.0), (0.5, 1.5)), _opening("y0", (1.5, 3.0), (1.0, 2.0), "w2")))
    with pytest.raises(ValueError, match="代號"):
        early_reflection_advisory(_scheme(), openings=(_opening("y0", (1.0, 2.0), (0.5, 1.5)), _opening("y0", (2.5, 3.0), (1.0, 2.0))))


@pytest.mark.parametrize(("wall", "u", "v"), [
    ("y0", (-2.0, -1.0), (0.0, 3.2)), ("y0", (9.0, 10.0), (0.0, 3.2)), ("y0", (-1.0, 2.0), (0.0, 3.2)),
    ("yL", (7.0, 8.01), (0.0, 3.2)), ("yL", (1.0, 2.0), (-0.5, 1.0)), ("y0", (1.0, 2.0), (1.0, 3.3)), ("y0", (1.0, 2.0), (4.0, 5.0)),
    ("x0", (6.5, 7.5), (0.0, 3.2)), ("xL", (5.0, 6.01), (0.0, 3.2)),  # 前後牆的寬是 6 m，不是 8 m
    ("floor", (7.0, 8.5), (1.0, 2.0)), ("ceiling", (1.0, 2.0), (5.0, 6.5)),  # 地板天花兩軸是 x、y
])
def test_openings_outside_the_room_box_are_refused(wall: BoxWallName, u: Vec2, v: Vec2) -> None:
    """超出外框那一面的門窗是方向或單位填錯，要講出哪一面、哪一個；算的時候與讀回存檔時同一條規則。貼齊整面的照收。"""
    scheme = _scheme(box=(8.0, 6.0, 3.2), plan=_plan())
    whole = (_opening("y0", (0.0, 8.0), (0.0, 3.2)), _opening("x0", (0.0, 6.0), (0.0, 3.2)), _opening("ceiling", (0.0, 8.0), (0.0, 6.0)))
    with pytest.raises(ValueError, match=f"{wall}.*skewed.*超出"):
        early_reflection_advisory(scheme, openings=(*(item for item in whole if item.room_wall != wall), _opening(wall, u, v, "skewed")))
    document = early_reflection_advisory(scheme).model_dump(mode="json")
    document["openings"] = [_opening(wall, u, v, "skewed").model_dump(mode="json")]
    with pytest.raises(ValidationError, match=f"{wall}.*skewed.*超出"):
        EarlyReflectionAdvisory.model_validate_json(json.dumps(document))


# ── 天雲 ──────────────────────────────────────────────────────────────────────────


def test_cloud_width_for_both_speakers_matches_the_reviewed_formula() -> None:
    """兩支喇叭一起蓋：等高時單支左右全寬是 D·sqrt(1+(Δy/2h)²)，再加兩落點橫距（2026-12-16 第 2 輪複審那一條）。"""
    left, right, seat, box = (1.2, 1.0, 1.1), (1.5, 3.3, 1.1), (3.9, 2.0, 1.1), (6.2, 4.6, 2.9)
    got = early_reflection_advisory(_scheme(box=box, left=left, right=right, seat=seat))
    h = box[2] - 1.1
    edges_y, edges_x = [], []
    for source, spot in zip((left, right), got.ceiling.spots, strict=True):
        dx, dy = seat[0] - source[0], seat[1] - source[1]
        length = math.sqrt(dx * dx + dy * dy + 4.0 * h * h)
        diameter = math.sqrt(C / FREQUENCY_HZ * length)  # 落點在正中間：2·sqrt(λ·L/4)
        wide, deep = diameter * math.sqrt(1.0 + (dy / (2.0 * h)) ** 2), diameter * math.sqrt(1.0 + (dx / (2.0 * h)) ** 2)
        middle = ((source[0] + seat[0]) / 2.0, (source[1] + seat[1]) / 2.0, box[2])
        assert math.dist(spot.point_m, middle) < TOL
        assert spot.zone_diameter_m == pytest.approx(diameter, abs=TOL)
        assert spot.zone_width_m == pytest.approx(wide, abs=TOL)
        assert spot.zone_depth_m == pytest.approx(deep, abs=TOL)
        assert spot.cloud_fits_centred and spot.cloud_shift_m == 0.0
        assert spot.cloud_covers_zone == (wide <= CLOUD_M and deep <= CLOUD_M)
        edges_y += [middle[1] - wide / 2.0, middle[1] + wide / 2.0]
        edges_x += [middle[0] - deep / 2.0, middle[0] + deep / 2.0]
    pair = got.ceiling.both
    assert pair is not None
    assert pair.width_m == pytest.approx(max(edges_y) - min(edges_y), abs=TOL)
    assert pair.depth_m == pytest.approx(max(edges_x) - min(edges_x), abs=TOL)
    assert pair.center_m == pytest.approx(((max(edges_x) + min(edges_x)) / 2.0, (max(edges_y) + min(edges_y)) / 2.0), abs=TOL)
    assert pair.fits_ceiling and not pair.one_cloud_covers


def test_cloud_width_is_left_right_whichever_wall_is_front() -> None:
    box = (BOX[1], BOX[0], BOX[2])
    left, right, seat = ((*_turned("y0", box, (p[0], p[1])), p[2]) for p in (LEFT, RIGHT, SEAT))
    here = early_reflection_advisory(_scheme()).ceiling
    there = early_reflection_advisory(_scheme(box=box, left=left, right=right, seat=seat)).ceiling
    assert here.both is not None and there.both is not None
    assert there.both.width_m == pytest.approx(here.both.width_m, abs=TOL)
    assert there.both.depth_m == pytest.approx(here.both.depth_m, abs=TOL)
    assert here.both.width_m > here.both.depth_m


@pytest.mark.parametrize(("width", "centred", "shift"), [
    (4.0, False, 0.2),  # 落點離左牆 0.8 m：往右挪 0.2 m 才放得下
    (2.1, False, 0.2),  # 房間只比天雲寬 0.1 m，挪 0.2 m 還放得下
    (2.0, False, 0.2),  # 剛好一樣寬
    (1.95, False, None),  # 怎麼挪都放不下
])
def test_cloud_placement_near_a_wall(width: float, centred: bool, shift: float | None) -> None:
    got = early_reflection_advisory(_scheme(box=(6.1, width, 2.9), left=(1.2, 0.7, 1.15), right=(1.2, 1.5, 1.15), seat=(3.9, 0.9, 1.15)))
    spot = got.ceiling.spots[0]
    assert spot.speaker_role == "left" and spot.point_m[1] == pytest.approx(0.8, abs=TOL)
    assert spot.cloud_fits_centred is centred
    assert spot.cloud_shift_m == (None if shift is None else pytest.approx(shift, abs=1e-8))
    # 一起蓋的那一片：左喇叭處理圈的半寬（同高，落點在正中間）比落點離牆的 0.8 m 大，一定伸出天花。
    half = math.sqrt(C / FREQUENCY_HZ * math.sqrt(2.7**2 + 0.2**2 + 3.5**2)) * math.sqrt(1.0 + (0.2 / 3.5) ** 2) / 2.0
    assert half > 0.8 and got.ceiling.both is not None and not got.ceiling.both.fits_ceiling


def test_cloud_placement_against_a_cut_corner() -> None:
    """切角那一側：方形天雲的角碰到 45 度斜牆，最短的挪法是沿斜牆法線退開。"""
    cut = 2.0
    got = early_reflection_advisory(_scheme(
        box=(6.0, 4.4, 2.9), left=(1.5, 1.1, 1.2), right=(1.5, 3.3, 1.2), seat=(2.1, 1.7, 1.2),
        plan=_plan(cuts={"front_left": (cut, cut)})))
    spot = got.ceiling.spots[0]
    assert spot.point_m[:2] == pytest.approx((1.8, 1.4), abs=TOL)
    # 天雲靠斜牆的角在 (0.8, 0.4)；斜牆是 x + y = 2，離它還差 (2 − 1.2)/√2。
    assert not spot.cloud_fits_centred
    assert spot.cloud_shift_m == pytest.approx((cut - 1.2) / math.sqrt(2.0), abs=1e-8)


# ── 切角 ──────────────────────────────────────────────────────────────────────────


def test_corner_reflections_counted_and_detailed() -> None:
    """沒切角、有切角但一條都沒接到、切角真的多送反射回來，三種房。"""
    plain = early_reflection_advisory(_scheme())
    assert plain.corners.cut_walls == () and plain.corners.extra_first_order == () and plain.summary.total.first_order_on_corner == 0
    small = {"front_left": (0.5, 1.2), "front_right": (0.5, 1.2)}
    assert not [names for source in (LEFT, RIGHT) for names in _answers(_planes(_walls_by_hand("x0", BOX, cuts=small), BOX[2]), source, SEAT)
                if len(names) == 1 and names[0] in small]
    missed = early_reflection_advisory(_scheme(plan=_plan(cuts=small)))
    assert missed.corners.cut_walls == ("front_left", "front_right") and missed.corners.extra_first_order == ()
    cuts = {"back_left": (1.5, 1.3), "back_right": (1.2, 1.6)}
    got = early_reflection_advisory(_scheme(plan=_plan(cuts=cuts)))
    assert got.corners.cut_walls == ("back_left", "back_right")
    planes = _planes(_walls_by_hand("x0", BOX, cuts=cuts), BOX[2])
    expected = {(role, names[0]): answer for role, source in (("left", LEFT), ("right", RIGHT))
                for names, answer in _answers(planes, source, SEAT).items() if len(names) == 1 and names[0] in cuts}
    assert expected and {(row.speaker_role, row.wall) for row in got.corners.extra_first_order} == set(expected)
    assert len(got.corners.extra_first_order) == got.summary.total.first_order_on_corner == len(expected)
    for row in got.corners.extra_first_order:
        length, hits = expected[row.speaker_role, row.wall]
        direct = math.dist({"left": LEFT, "right": RIGHT}[row.speaker_role], SEAT)
        assert row.delay_ms == pytest.approx(1000.0 * (length - direct) / C, abs=TOL)
        assert row.geometric_level_db == pytest.approx(20.0 * math.log10(direct / length), abs=TOL)
        assert math.dist(row.point_m, hits[0]) < TOL


def test_corner_too_short_to_build_is_not_a_cut() -> None:
    got = early_reflection_advisory(_scheme(plan=_plan(cuts={"back_left": (0.3, 0.3)})))
    assert got.corners.cut_walls == ()


# ── 契約 ──────────────────────────────────────────────────────────────────────────


def _full() -> EarlyReflectionAdvisory:
    return early_reflection_advisory(_scheme(plan=_plan(left=SIDE_LEFT, right=SIDE_RIGHT, cuts=CUTS)), openings=(_opening("y0", (1.72, 3.41), (0.67, 1.96)),))


def test_contract_round_trips_and_stays_advice_only() -> None:
    got = _full()
    text = got.model_dump_json()
    assert EarlyReflectionAdvisory.model_validate_json(text) == got
    document = json.loads(json.dumps(got.model_dump(mode="json"), allow_nan=False))
    assert EarlyReflectionAdvisory.model_validate(document) == got
    assert (document["advisory_only"], document["scored"], document["eliminates"]) == (True, False, False)
    assert document["notice"] == "只提醒、不計分、不淘汰"
    assert "未含牆面吸音與喇叭指向性" in document["basis"]
    assert (document["window_ms"], document["frequency_hz"], document["cloud_size_m"]) == (WINDOW_MS, FREQUENCY_HZ, CLOUD_M)
    with pytest.raises(ValidationError, match="frozen"):
        setattr(got, "scored", True)


@pytest.mark.parametrize(("key", "value"), [("scored", True), ("eliminates", True), ("advisory_only", False), ("score", 1.0),
                                            ("schema_version", "aosr.early_reflection_advisory.v0"), ("window_ms", 30.0)])
def test_contract_refuses_to_become_a_score(key: str, value: object) -> None:
    with pytest.raises(ValidationError):
        EarlyReflectionAdvisory.model_validate(_full().model_dump(mode="json") | {key: value})


def test_contract_refuses_a_summary_that_disagrees_with_its_paths() -> None:
    document = _full().model_dump(mode="json")
    document["summary"]["total"]["first_order"] += 1
    with pytest.raises(ValidationError, match="摘要"):
        EarlyReflectionAdvisory.model_validate(document)
    document = _full().model_dump(mode="json")
    document["corners"]["extra_first_order"].pop()
    with pytest.raises(ValidationError, match="切角"):
        EarlyReflectionAdvisory.model_validate(document)


Document = dict[str, Any]  # JSON 讀回來的文件，內容本來就沒有固定型別


def _append_a_copied_path(document: Document) -> None:
    """同一支喇叭、同一個牆序再列一次；摘要跟著加，只剩「重複」這一件事不對。"""
    copied = next(p for p in document["paths"] if p["speaker_role"] == "left" and p["order"] == 2 and not p["hits_opening"])
    document["paths"].append(copied)
    for part in ("left", "total"):
        document["summary"][part]["second_order"] += 1


def _point_at_an_unknown_opening(document: Document) -> None:
    """二階路徑上打在窗上的那個落點換一個清單裡沒有的代號（不動到任何摘要數字）。"""
    next(b for p in document["paths"] if p["order"] == 2 for b in p["bounces"] if b["opening_id"] is not None)["opening_id"] = "ghost"


def _share_without_openings(document: Document) -> None:
    """門窗清單是空的、沒有任何落點在窗上，二階落點卻說處理圈整個壓在門窗上。"""
    document.clear()
    document.update(early_reflection_advisory(_scheme(), openings=()).model_dump(mode="json"))
    next(p for p in document["paths"] if p["order"] == 2)["bounces"][0]["opening_share"] = 1.0


def _pair_for_one_speaker(document: Document) -> None:
    """左喇叭低、右喇叭高：只有右邊的天花反射在 20 ms 內，卻寫了「兩支一起蓋」。"""
    pair = document["ceiling"]["both"]
    document.clear()
    document.update(early_reflection_advisory(_scheme(box=(6.1, 4.3, 6.0), left=(1.21, 1.07, 1.0), right=(1.34, 3.02, 4.9)))
                    .model_dump(mode="json"))
    assert [spot["speaker_role"] for spot in document["ceiling"]["spots"]] == ["right"] and document["ceiling"]["both"] is None
    document["ceiling"]["both"] = pair


def _squeeze_below_the_short_axis(document: Document, narrow: str, wide: str) -> None:
    """天花處理圈的一邊縮成短軸的一半、另一邊補大到寬深平方和不變：橢圓怎麼轉，外框每一邊都只能在短軸與長軸之間。"""
    spot = document["ceiling"]["spots"][0]
    diagonal = math.hypot(spot["zone_width_m"], spot["zone_depth_m"])
    spot[narrow] = spot["zone_diameter_m"] / 2.0
    spot[wide] = math.sqrt(diagonal ** 2 - spot[narrow] ** 2)


TAMPERED: dict[str, tuple[Callable[[Document], object], str]] = {
    "ceiling-spots-emptied": (lambda d: d.update(ceiling={"spots": [], "both": None}), "天花"),
    "ceiling-one-spot-missing": (lambda d: d["ceiling"].update(spots=d["ceiling"]["spots"][:1], both=None), "天花"),
    "ceiling-roles-swapped": (lambda d: [s.update(speaker_role=r) for s, r in zip(d["ceiling"]["spots"], ("right", "left"), strict=True)], "天花"),
    "ceiling-point-moved": (lambda d: d["ceiling"]["spots"][0]["point_m"].__setitem__(0, 1.0), "天花"),
    "ceiling-diameter-changed": (lambda d: d["ceiling"]["spots"][1].update(zone_diameter_m=0.5), "天花"),
    "ceiling-width-changed": (lambda d: d["ceiling"]["spots"][1].update(zone_width_m=0.5), "天花"),
    "ceiling-width-below-short-axis": (lambda d: _squeeze_below_the_short_axis(d, "zone_width_m", "zone_depth_m"), "短軸與長軸之間"),
    "ceiling-depth-below-short-axis": (lambda d: _squeeze_below_the_short_axis(d, "zone_depth_m", "zone_width_m"), "短軸與長軸之間"),
    "both-missing": (lambda d: d["ceiling"].update(both=None), "一起蓋"),
    "both-for-one-speaker": (_pair_for_one_speaker, "一起蓋"),
    "cut-walls-emptied": (lambda d: d["corners"].update(cut_walls=[]), "切到的角裡沒有它"),
    "cut-wall-of-second-order-missing": (lambda d: d["corners"]["cut_walls"].remove("back_right"), "back_right"),
    "share-without-openings": (_share_without_openings, "門窗"),
    "unknown-opening-id": (_point_at_an_unknown_opening, "ghost"),
    "openings-emptied": (lambda d: d.update(openings=[]), "門窗"),
    "opening-on-another-wall": (lambda d: d["openings"][0].update(room_wall="yL"), "門窗"),
    "opening-listed-twice": (lambda d: d["openings"].append(d["openings"][0]), "代號"),
    "openings-overlap": (lambda d: d["openings"].append(d["openings"][0] | {"opening_id": "w2"}), "重疊"),
    "path-listed-twice": (_append_a_copied_path, "重複"),
}


@pytest.mark.parametrize("name", TAMPERED)
def test_contract_refuses_advice_that_contradicts_itself(name: str) -> None:
    """一次只改一處，其餘照真的算出來的；讀回 JSON 與直接用 Python 資料建立都要拒收，理由要講對地方。"""
    document = _full().model_dump(mode="json")
    tamper, reason = TAMPERED[name]
    tamper(document)
    with pytest.raises(ValidationError, match=reason):
        EarlyReflectionAdvisory.model_validate_json(json.dumps(document))
    with pytest.raises(ValidationError, match=reason):
        EarlyReflectionAdvisory(**document)


def test_window_is_the_registered_one() -> None:
    """提醒單不讀品質登記簿（不跟評分綁在一起），但講的是同一個 20 ms；登記簿改了這裡要紅。"""
    entry = load_quality_targets(config_path("quality_targets.toml")).purpose(control.PURPOSE).entry(WINDOW_KEY)
    assert isinstance(entry, SettingEntry) and entry.value == WINDOW_MS


def test_speaker_cut_off_by_the_corner_is_refused() -> None:
    with pytest.raises(ValueError, match="不在房間裡面"):
        early_reflection_advisory(_scheme(left=(0.2, 0.2, 1.1), plan=_plan(cuts={"front_left": (1.0, 1.0)})))


def test_physics_and_low_frequency_closures_do_not_load_the_advisory() -> None:
    for entry in ("aosr.reporting.physics_stage", "aosr.reporting.fem_slices"):
        modules = physics_import_closure(entry_module=entry).modules
        assert entry in modules and not [name for name in modules if "early_reflection" in name]


# ── 平面小幾何的前置條件 ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(("long_m", "short_m"), [(2.0, 0.0), (0.0, 2.0), (2.0, -1.0), (-2.0, 1.0), (math.nan, 1.0), (math.inf, 1.0)])
def test_ellipse_needs_two_positive_axes(long_m: float, short_m: float) -> None:
    with pytest.raises(ValueError, match="軸長"):
        Ellipse((0.0, 0.0), (1.0, 0.0), long_m, short_m).share_inside(rectangle((-1.0, 1.0), (-1.0, 1.0)))


def test_rings_must_be_convex_and_counter_clockwise() -> None:
    """順時針的框以前會靜靜回「一點都沒蓋到」；凹的框算出來的交集也不對。很小的框也分得出轉向。"""
    good, tiny, disc = rectangle((-3.0, 3.0), (-2.0, 2.0)), rectangle((7.0, 7.0001), (2.0, 2.0001)), Ellipse((0.0, 0.0), (1.0, 0.0), 4.0, 2.0)
    dented = ((-3.0, -2.0), (3.0, -2.0), (0.0, 0.0), (3.0, 2.0), (-3.0, 2.0))
    asks: tuple[Callable[[Ring], object], ...] = (
        disc.share_inside, lambda ring: contains(ring, (0.0, 0.0)), lambda ring: intersection(ring, good), lambda ring: intersection(good, ring),
        lambda ring: panel_fits(ring, (0.0, 0.0), (1.0, 1.0)), lambda ring: panel_shift_m(ring, (0.0, 0.0), 1.0))
    for bad in (good[::-1], tiny[::-1], dented):
        for ask in asks:
            with pytest.raises(ValueError, match="逆時針"):
                ask(bad)
    assert contains(tiny, (7.00005, 2.00005))


def test_rings_may_repeat_a_vertex_or_have_one_mid_edge() -> None:
    good, disc = rectangle((-3.0, 3.0), (-2.0, 2.0)), Ellipse((0.0, 0.0), (1.0, 0.0), 4.0, 2.0)
    for ring in ((good[0], *good), (good[0], (0.0, -2.0), *good[1:])):
        assert disc.share_inside(ring) == 1.0
        assert contains(ring, (3.0, 2.0)) and not contains(ring, (3.1, 2.0))
        assert panel_shift_m(ring, (2.5, 0.0), 2.0) == pytest.approx(0.5, abs=5e-12)


def test_panel_shift_is_measured_to_the_real_edge() -> None:
    """要挪多遠量到真的牆邊；「在邊上也算」讓的那 1e-9 m 只用在放不放得下，不能從距離裡扣掉。"""
    room = rectangle((0.0, 8.0), (0.0, 6.0))
    cut = ((1.0, 0.0), (7.0, 0.0), (8.0, 1.0), (8.0, 5.0), (7.0, 6.0), (1.0, 6.0), (0.0, 5.0), (0.0, 1.0))
    narrow = rectangle((0.0, 8.0), (0.0, 2.0))
    slack = rectangle((0.0, 8.0), (0.0, 2.0 - 1e-13))  # 比板窄一個捨入：還是放得下
    for ring, point, expected in ((room, (0.5, 2.0), 0.5), (room, (0.5, 0.5), math.sqrt(0.5)), (cut, (0.9, 0.9), math.sqrt(0.72)),
                                  (narrow, (3.0, 0.8), 0.2), (slack, (3.0, 0.8), 0.2)):
        shift = panel_shift_m(ring, point, 2.0)
        assert shift == pytest.approx(expected, abs=5e-12)
    assert panel_shift_m(room, (1.0, 1.0), 2.0) == 0.0 and panel_shift_m(room, (1.0 - 1e-12, 1.0), 2.0) == 0.0
    assert panel_shift_m(rectangle((0.0, 8.0), (0.0, 1.99)), (3.0, 0.8), 2.0) is None
