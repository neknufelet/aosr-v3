"""房間殼與匯入檢查（票 #1299）：手造的盒子逐項弄壞，加上老闆的第一份測試房當固定考題。

盒子的答案是手算的（六面、三對平行面、體積 −長×寬×高），不從被測程式反推。
測試房的面積與面數是 2026-11-26 用另一支獨立腳本（不是這支程式）對同一份檔量到的。
"""
from __future__ import annotations

import itertools
import math
import os

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rhino3dm

from aosr.config.paths import config_path
from aosr.config.room_shell_import import RoomShellImportSettings, load_room_shell_import_settings
from aosr.geometry import room_shell
from aosr.geometry.rhino_room import RhinoRoomError, mesh_triangles, read_rhino_room
from aosr.geometry.room_shell import (
    ImportReport, LayerTriangle, Placement, RoomShell, Solid, Vec3, check_room_shell, plane_groups, signed_volume,
)


TEST_ROOM = Path(__file__).parent / "data" / "room_shell_test_room.3dm"


@pytest.fixture(scope="module")
def settings() -> RoomShellImportSettings:
    return load_room_shell_import_settings(config_path("room_shell_import.toml"))


def _quad(layer: str, p: Vec3, q: Vec3, r: Vec3, s: Vec3) -> tuple[LayerTriangle, LayerTriangle]:
    return LayerTriangle(layer, p, q, r), LayerTriangle(layer, p, r, s)


def box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, layer: str,
        inward: bool) -> tuple[LayerTriangle, ...]:
    """長方體六面；``inward`` 為真時法線朝裡（外殼），否則朝外（房內實體）。"""
    c = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    # 每面四個角照「從盒子外面看是逆時針」排，法線朝外。
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    triangles: list[LayerTriangle] = []
    for a, b, d, e in faces:
        order = (a, e, d, b) if inward else (a, b, d, e)
        triangles.extend(_quad(layer, *(c[i] for i in order)))
    return tuple(triangles)


def good_room() -> RoomShell:
    shell = box(0, 0, 0, 5, 4, 3, "Wall", inward=True)
    cloud = Solid("cloud", box(1, 1, 2.5, 3, 3, 2.54, "Cloud", inward=False))
    speakers = (Placement("SPK_BOOKSHELF", (1.0, 1.0, 1.1), (1.0, 0.0, 0.0)),
                Placement("SPK_BOOKSHELF", (1.0, 3.0, 1.1), (1.0, 0.0, 0.0)))
    seats = (Placement("SEAT_MAIN", (3.5, 2.0, 1.2), (-1.0, 0.0, 0.0)),)
    return RoomShell("m", shell, (cloud,), speakers, seats)


def assert_blocked(report: ImportReport, code: str) -> None:
    # 警告也能帶同一個代號，必須同時核對這一項和整份報告的判決。
    assert any(p.code == code and p.blocking is True for p in report.problems), report.problems
    assert report.ok is False


def test_good_box_room_passes_with_hand_counted_facts(settings: RoomShellImportSettings) -> None:
    report = check_room_shell(good_room(), settings)
    assert report.ok, report.problems
    assert report.problems == ()
    # 外殼六面加天雲六面；天雲頂面與天花、底面與地板同向但位置不同，所以不合併。
    assert report.plane_count == 12
    assert dict(report.area_by_layer) == pytest.approx({"Wall": 2 * (20 + 15 + 12), "Cloud": 2 * 4 + 4 * 2 * 0.04})
    assert signed_volume(good_room().shell) == pytest.approx(-60.0)
    assert signed_volume(good_room().solids[0].triangles) == pytest.approx(0.16)


def test_parallel_pairs_face_each_other(settings: RoomShellImportSettings) -> None:
    pairs = check_room_shell(good_room(), settings).parallel_pairs
    gaps = sorted(round(pair.gap_m, 6) for pair in pairs)
    # 外殼三對（3、4、5 公尺），加上天雲底面對地板（2.5）、天雲頂面對天花（0.46）；
    # 天雲側面每面 0.08 平方公尺，小於 0.1 的下限，不列。
    assert gaps == [0.46, 2.5, 3.0, 4.0, 5.0]
    assert all(pair.angle_deg == pytest.approx(0.0, abs=1e-9) for pair in pairs)


def test_hole_in_shell_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    broken = replace(room, shell=room.shell[1:])
    assert_blocked(check_room_shell(broken, settings), "not_closed")


def test_one_flipped_face_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    first = room.shell[0]
    flipped = replace(room, shell=(LayerTriangle(first.layer, first.a, first.c, first.b), *room.shell[1:]))
    assert_blocked(check_room_shell(flipped, settings), "inconsistent_faces")


def test_whole_shell_flipped_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    outward = replace(room, shell=box(0, 0, 0, 5, 4, 3, "Wall", inward=False))
    assert_blocked(check_room_shell(outward, settings), "faces_flipped")


def test_solid_facing_inward_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    inward_cloud = replace(room, solids=(Solid("cloud", box(1, 1, 2.5, 3, 3, 2.54, "Cloud", inward=True)),))
    assert_blocked(check_room_shell(inward_cloud, settings), "faces_flipped")


def test_solid_poking_out_of_room_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    poking = replace(room, solids=(Solid("cloud", box(1, 1, 2.9, 3, 3, 3.2, "Cloud", inward=False)),))
    assert_blocked(check_room_shell(poking, settings), "solid_outside")


def test_panel_touching_wall_counts_as_inside(settings: RoomShellImportSettings) -> None:
    room = good_room()
    panel = Solid("panel", box(0, 1, 0.5, 0.1, 3, 2.0, "Panel", inward=False))
    assert check_room_shell(replace(room, solids=(*room.solids, panel)), settings).problems == ()


def test_speaker_outside_or_inside_solid_is_blocked(settings: RoomShellImportSettings) -> None:
    room = good_room()
    outside = replace(room, speakers=(Placement("SPK_FLOOR", (6.0, 2.0, 1.0), (1.0, 0.0, 0.0)),))
    assert_blocked(check_room_shell(outside, settings), "placement_outside")
    buried = replace(room, speakers=(Placement("SPK_FLOOR", (2.0, 2.0, 2.52), (1.0, 0.0, 0.0)),))
    assert_blocked(check_room_shell(buried, settings), "placement_in_solid")


def _room_with_placement_obstacle() -> RoomShell:
    solid = Solid("測試塊", box(1, 1, 1, 3, 3, 2, "Panel", inward=False))
    room = good_room()
    speaker = replace(room.speakers[0], position=(0.5, 1, 1.1))
    return replace(room, solids=(solid,), speakers=(speaker,))


def test_solid_surface_blocks_seats_and_regular_speakers(settings: RoomShellImportSettings) -> None:
    room = _room_with_placement_obstacle()
    xyz: tuple[Vec3, ...] = ((1, 2.1, 1.4), (3, 2.1, 1.4), (2.1, 1, 1.4),
                             (2.1, 3, 1.4), (2.1, 2, 1), (2.1, 2, 2))
    seats = (*room.seats, *(Placement("SEAT", point, (-1, 0, 0)) for point in xyz))
    speakers = tuple(Placement("SPK_FLOOR", point, (1, 0, 0)) for point in xyz[:2])
    report = check_room_shell(replace(room, seats=seats, speakers=speakers), settings)
    assert_blocked(report, "placement_in_solid")
    contacts = [problem for problem in report.problems if problem.code == "placement_in_solid"]
    assert len(contacts) == len(seats) - 1 + len(speakers)
    for kind, points in (("座位", xyz), ("喇叭", xyz[:2])):
        for x, y, z in points:
            position = f"（x {x:.2f}、y {y:.2f}、z {z:.2f} 公尺）"
            assert any(problem.blocking and problem.text.startswith(f"{kind}{position}貼在造型「測試塊」的表面上")
                       for problem in contacts)


def test_solid_surface_allows_in_wall_speakers(settings: RoomShellImportSettings) -> None:
    room = _room_with_placement_obstacle()
    speakers = tuple(Placement(room_shell.IN_WALL_SPEAKER, (x, 2.1, 1.4), (1, 0, 0)) for x in (1, 3))
    report = check_room_shell(replace(room, speakers=speakers), settings)
    assert report.ok, report.problems


def test_solid_placement_control_inside_and_clear_of_surface(settings: RoomShellImportSettings) -> None:
    room = _room_with_placement_obstacle()
    seat = replace(room.seats[0], position=(2.0, 2.1, 1.4))
    buried = check_room_shell(replace(room, seats=(seat,)), settings)
    assert_blocked(buried, "placement_in_solid")
    assert any("在造型「測試塊」裡面" in problem.text for problem in buried.problems)
    clear = check_room_shell(replace(room, seats=(replace(seat, position=(3.01, 2.1, 1.4)),)), settings)
    assert clear.ok, clear.problems


def test_solid_placement_sentences_carry_no_component_code(settings: RoomShellImportSettings) -> None:
    """#1468 L1：「在造型裡面」與「貼在造型表面上」兩句都不帶元件的英文種類代號（SPK_FLOOR、SEAT_MAIN 那類），斷言整句。"""
    room = _room_with_placement_obstacle()
    seat = replace(room.seats[0], position=(2.0, 2.1, 1.4))
    speakers = (Placement("SPK_FLOOR", (2.0, 2.2, 1.4), (1, 0, 0)), Placement("SPK_FLOOR", (3.0, 2.1, 1.4), (1, 0, 0)))
    texts = [problem.text for problem in check_room_shell(replace(room, seats=(seat,), speakers=speakers),
                                                         settings).problems if problem.code == "placement_in_solid"]
    assert sorted(texts) == sorted([
        "喇叭（x 2.00、y 2.20、z 1.40 公尺）在造型「測試塊」裡面",
        "喇叭（x 3.00、y 2.10、z 1.40 公尺）貼在造型「測試塊」的表面上，請往外挪一點",
        "座位（x 2.00、y 2.10、z 1.40 公尺）在造型「測試塊」裡面",
    ])


def _ray_tip_hull() -> tuple[LayerTriangle, ...]:
    """九條判內外射線的原始（沒正規化）端點圍成的凸包（convex hull，包住這些點的最小凸多面體），法線朝內。

    原點朝每個方向射出去都正好打到一個頂點，九條射線全擦邊，判內外只能走退路。
    """
    from scipy.spatial import ConvexHull

    tips = np.array(room_shell._RAY_DIRECTIONS)
    hull = ConvexHull(tips)
    # equations 每列是 n·x + d，凸包裡面小於零；原點代進去就是 d，逐面核過才算真的在裡面。
    assert (hull.equations[:, 3] < 0).all()
    triangles = []
    for simplex in hull.simplices:
        a, b, c = ((float(tips[i, 0]), float(tips[i, 1]), float(tips[i, 2])) for i in simplex)
        normal = np.cross(np.subtract(b, a), np.subtract(c, a))
        if float(normal @ np.add(np.add(a, b), c)) > 0:
            b, c = c, b
        triangles.append(LayerTriangle("Wall", a, b, c))
    return tuple(triangles)


def test_point_inside_when_every_ray_grazes(settings: RoomShellImportSettings) -> None:
    """#1301-5：九條射線都擦邊的房內點，退路不准用原始票數判成房外。"""
    shell = _ray_tip_hull()
    assert signed_volume(shell) < 0
    corners = room_shell._corners(shell)
    # 距離容差取零是最嚴的：零都判不乾淨，產品用的那個正容差只會更不乾淨，所以這題一定走到退路。
    for direction in room_shell._RAY_DIRECTIONS:
        unit = np.array(direction) / np.linalg.norm(direction)
        _, clean = room_shell._parity(np.zeros((1, 3)), corners, unit, 0.0)
        assert not clean.any()
    assert room_shell._inside_mask(np.zeros((1, 3)), shell, settings.weld_m).tolist() == [True]
    room = RoomShell("m", shell, (), (Placement("SPK_FLOOR", (0.1, 0.1, 0.1), (1.0, 0.0, 0.0)),),
                     (Placement("SEAT_MAIN", (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),))
    report = check_room_shell(room, settings)
    assert not any(problem.code == "placement_outside" for problem in report.problems), report.problems


def test_point_outside_ray_tip_hull_control(settings: RoomShellImportSettings) -> None:
    """#1301-5 控制組：同一個凸包外面的點照判房外；退路那支函式本身也分得出裡外。"""
    shell = _ray_tip_hull()
    outside = np.array([[2.0, 0.0, 0.0], [0.0, -1.5, 0.3]])
    assert room_shell._inside_mask(outside, shell, settings.weld_m).tolist() == [False, False]
    probes = np.vstack([np.zeros((1, 3)), outside])
    assert room_shell._winding_inside(probes, room_shell._corners(shell)).tolist() == [True, False, False]


def _three_blocks(shift: float = 0.0) -> RoomShell:
    """三塊 1×1 m 造型，底面高 0.500、0.504、0.508 公尺（兩兩差 4 mm、頭尾差 8 mm，共平面界線 5 mm）。"""
    blocks = tuple(Solid(f"塊{i}", box(x + shift, 1 + shift, z + shift, x + 1 + shift, 2 + shift, z + 0.1 + shift,
                                        "Block", inward=False))
                   for i, (x, z) in enumerate(((1.0, 0.500), (2.5, 0.504), (4.0, 0.508))))
    shell = box(shift, shift, shift, 5 + shift, 4 + shift, 3 + shift, "Wall", inward=True)
    return replace(good_room(), shell=shell, solids=blocks)


def test_plane_count_does_not_depend_on_solid_order(settings: RoomShellImportSettings) -> None:
    """#1301-3：同一間房，造型換排列順序，合併後的平面數與判決都要一樣（修前 0.504 那塊排第一時 16 個、其餘 18 個）。"""
    room = _three_blocks()
    counts = {check_room_shell(replace(room, solids=order), settings).plane_count
              for order in itertools.permutations(room.solids)}
    assert len(counts) == 1
    limited = settings.model_copy(update={"max_planes": min(counts)})
    verdicts = {check_room_shell(replace(room, solids=order), limited).ok
                for order in itertools.permutations(room.solids)}
    assert len(verdicts) == 1


def test_plane_count_does_not_depend_on_where_the_blocks_sit(settings: RoomShellImportSettings) -> None:
    """#1301-3 控制組：整間房平移 1000 公尺，每一種排列的平面數都跟原位一樣。"""
    for order in itertools.permutations(range(3)):
        counts = {check_room_shell(replace(room, solids=tuple(room.solids[i] for i in order)), settings).plane_count
                  for room in (_three_blocks(), _three_blocks(1000.0))}
        assert len(counts) == 1


def test_seats_and_speakers_must_exist(settings: RoomShellImportSettings) -> None:
    room = good_room()
    missing = check_room_shell(replace(room, speakers=(), seats=()), settings)
    assert_blocked(missing, "no_speaker")
    assert_blocked(missing, "main_seat_count")
    no_facing = replace(room, seats=(Placement("SEAT_MAIN", (3.5, 2.0, 1.2), (0.0, 0.0, 0.0)),))
    assert_blocked(check_room_shell(no_facing, settings), "no_facing")


def test_units_layers_and_unreadable_objects(settings: RoomShellImportSettings) -> None:
    room = good_room()
    assert_blocked(check_room_shell(replace(room, units="Millimeters"), settings), "units")
    unnamed = replace(room, shell=box(0, 0, 0, 5, 4, 3, "", inward=True))
    assert_blocked(check_room_shell(unnamed, settings), "no_material_layer")
    assert_blocked(check_room_shell(replace(room, unreadable=("牆（Brep）",)), settings), "unreadable")
    skipped = check_room_shell(replace(room, skipped=("家具",)), settings)
    assert skipped.ok and {p.code for p in skipped.problems} == {"skipped"}


def test_units_and_flipped_faces_each_block_import(settings: RoomShellImportSettings) -> None:
    # 兩個錯誤同時存在時，只看 report.ok 會漏掉其中一個被降成提醒。
    shell = box(0, 0, 0, 5, 4, 3, "Wall", inward=False)
    report = check_room_shell(replace(good_room(), shell=shell, units="Millimeters"), settings)
    assert_blocked(report, "units")
    assert_blocked(report, "faces_flipped")


def test_outside_and_no_facing_sentences_carry_no_component_code(settings: RoomShellImportSettings) -> None:
    """#1468 Fable 複查第 3 條：「不在房間裡面」「沒有朝向」兩句也不帶元件的英文種類代號，斷言整句。"""
    room = replace(good_room(), speakers=(Placement("SPK_FLOOR", (6.0, 2.0, 1.0), (1.0, 0.0, 0.0)),),
                   seats=(Placement("SEAT_MAIN", (3.5, 2.0, 1.2), (0.0, 0.0, 0.0)),))
    texts = {p.code: p.text for p in check_room_shell(room, settings).problems
             if p.code in ("placement_outside", "no_facing")}
    assert texts == {"placement_outside": "喇叭（x 6.00、y 2.00、z 1.00 公尺）不在房間裡面",
                     "no_facing": "座位（x 3.50、y 2.00、z 1.20 公尺）沒有朝向"}


def test_plane_limit_and_tiny_faces(settings: RoomShellImportSettings) -> None:
    room = good_room()
    assert_blocked(check_room_shell(room, settings.model_copy(update={"max_planes": 11})), "too_many_planes")
    speck = Solid("speck", box(2, 2, 1, 2.005, 2.005, 1.005, "Speck", inward=False))
    report = check_room_shell(replace(room, solids=(*room.solids, speck)), settings)
    assert {p.code for p in report.problems} == {"tiny_faces"}
    assert report.ok


@pytest.mark.parametrize("overflow_field", (
    "weld_m", "coplanar_angle_deg", "coplanar_offset_m", "min_triangle_area_m2",
    "parallel_angle_deg", "parallel_min_area_m2",
))
def test_settings_reject_missing_or_bad_values(settings: RoomShellImportSettings, overflow_field: str) -> None:
    data = settings.model_dump()
    with pytest.raises(ValueError, match="十進位"):
        RoomShellImportSettings.model_validate({**data, "weld_m": 0.0001})
    with pytest.raises(ValueError, match="大於零"):
        RoomShellImportSettings.model_validate({**{k: str(v) for k, v in data.items()}, "weld_m": "0"})
    valid = {key: str(value) if isinstance(value, float) else value for key, value in data.items()}
    with pytest.raises(ValueError, match=rf"(?s){overflow_field}.*有限"):
        RoomShellImportSettings.model_validate({**valid, overflow_field: "9" * 309})


def test_owner_test_room_reads_and_passes(settings: RoomShellImportSettings) -> None:
    room = read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert room.units == "m"
    assert len(room.shell) == 124
    assert [len(solid.triangles) for solid in room.solids] == [12]
    assert [s.kind for s in room.speakers] == ["SPK_BOOKSHELF", "SPK_BOOKSHELF"]
    assert [s.kind for s in room.seats] == ["SEAT_MAIN"]
    # 由檔內各元件的變換矩陣讀出平移與 +Y 欄，釘住三個元件各自的位置和朝向。
    expected_poses = (
        ((1.160823941230774, 2.9000000953674316, 1.1000001430511475), (0.911921501159668, -0.41036468744277954, 0.0)),
        ((1.160823941230774, 1.1000001430511475, 1.1000001430511475), (0.911921501159668, 0.41036468744277954, 0.0)),
        ((3.1608235836029053, 2.0, 1.1999999284744263), (-1.0, 4.832871947314723e-16, 0.0)),
    )
    for item, (position, facing) in zip((*room.speakers, *room.seats), expected_poses, strict=True):
        assert item.position == pytest.approx(position, rel=0, abs=1e-9)
        assert item.facing == pytest.approx(facing, rel=0, abs=1e-9)
    report = check_room_shell(room, settings)
    assert report.ok, report.problems
    assert report.plane_count == 32
    areas = dict(report.area_by_layer)
    expected = {"Ceiling_石膏板": 25.50, "Door_金屬門": 1.94, "Floor_木地板": 25.50, "Panel_吸音棉": 5.73,
                "Wall_乳膠漆": 42.05, "Wall_吸音區A": 0.77, "Wall_吸音區_B": 3.68, "Wall_吸音區_C": 4.70,
                "Window_玻璃窗": 2.54, "Cloud_木板": 11.51}
    assert areas == pytest.approx(expected, abs=0.006)
    assert signed_volume(room.shell) == pytest.approx(-70.003, abs=0.001)


def test_owner_test_room_flags_floor_against_cloud(settings: RoomShellImportSettings) -> None:
    report = check_room_shell(read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m), settings)
    layer_pairs = {frozenset((pair.first.layers, pair.second.layers)) for pair in report.parallel_pairs}
    assert frozenset((("Floor_木地板",), ("Cloud_木板",))) in layer_pairs
    assert frozenset((("Ceiling_石膏板",), ("Floor_木地板",))) in layer_pairs


def test_reader_refuses_big_or_foreign_files(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    with pytest.raises(RhinoRoomError, match="超過上限"):
        read_rhino_room(TEST_ROOM, 1000, settings.coplanar_angle_deg, settings.weld_m)
    foreign = tmp_path / "not-a-model.3dm"
    foreign.write_bytes(b"solid nope\nendsolid nope\n")
    with pytest.raises(RhinoRoomError, match="讀不出"):
        read_rhino_room(foreign, 10_000, settings.coplanar_angle_deg, settings.weld_m)


def test_reader_refuses_missing_file(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    missing = tmp_path / "missing.3dm"
    with pytest.raises(RhinoRoomError, match=r"讀不到檔案 missing\.3dm") as error:
        read_rhino_room(missing, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_reader_explains_os_errors_in_chinese_only(settings: RoomShellImportSettings, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """#1468 M4：作業系統的英文原文（strerror，作業系統給的錯誤說明）不准接進給人看的句子；不存在、沒權限、其他三種
    各一句中文，斷言整句。「沒權限」那格不靠真的拿掉目錄權限（root 跑時照樣讀得到，會變成「檔案不存在」而紅，
    Fable 複查第 2 條），改成讓查檔案資訊（stat）對那一個檔丟 PermissionError（沒有權限的錯誤）。"""
    missing = tmp_path / "missing.3dm"
    locked = tmp_path / "room.3dm"
    too_long = tmp_path / ("x" * 300 + ".3dm")  # 檔名超過系統上限：既不是不存在也不是沒權限的其他錯誤
    real_stat = Path.stat

    def refusing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == locked:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", refusing_stat)
    cases = (
        (missing, "讀不到檔案 missing.3dm：檔案不存在，請確認檔案還在、名字沒打錯"),
        (locked, "讀不到檔案 room.3dm：沒有權限讀這份檔，請確認檔案的讀取權限"),
        (too_long, f"讀不到檔案 {too_long.name}：系統讀這份檔時出錯，請重新存檔後再試一次"),
    )
    for path, expected in cases:
        with pytest.raises(RhinoRoomError) as error:
            read_rhino_room(path, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
        assert str(error.value) == expected


# ── 獨立審查（11-26）找到的十個洞，各一題 ──────────────────────────────────────


def _layer_index(model: rhino3dm.File3dm, full_path: str) -> int:
    return next(i for i in range(len(model.Layers)) if model.Layers[i].FullPath == full_path)


def _tetra_mesh() -> rhino3dm.Mesh:
    mesh = rhino3dm.Mesh()
    for point in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        mesh.Vertices.Add(*point)
    for a, b, c in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
        mesh.Faces.AddFace(a, b, c)
    return mesh


def test_block_members_and_loose_speaker_objects(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """元件定義裡的網格不是場景裡的造型；喇叭圖層上不是元件的東西要擋，不准靜靜消失。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    member = rhino3dm.ObjectAttributes()
    member.LayerIndex = _layer_index(model, "TREAT::Cloud_木板")
    model.InstanceDefinitions.Add("PAIR", "", "", "", rhino3dm.Point3d(0.0, 0.0, 0.0), (_tetra_mesh(),), (member,))
    loose = rhino3dm.ObjectAttributes()
    loose.LayerIndex = _layer_index(model, "SPEAKER")
    model.Objects.AddPoint(rhino3dm.Point3d(2.0, 2.0, 1.0), loose)
    edited = tmp_path / "edited.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert [len(solid.triangles) for solid in room.solids] == [12]
    assert len(room.unreadable) == 1 and "SPEAKER" in room.unreadable[0]
    assert_blocked(check_room_shell(room, settings), "unreadable")


def test_unknown_speaker_block_blocks(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """喇叭圖層上認不出名字的元件不准只留一句提醒就算過。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    index = model.InstanceDefinitions.Add("Genelec_8030", "", "", "", rhino3dm.Point3d(0.0, 0.0, 0.0),
                                          (_tetra_mesh(),), (rhino3dm.ObjectAttributes(),))
    definition = model.InstanceDefinitions.FindIndex(index)
    assert definition is not None
    placed = rhino3dm.ObjectAttributes()
    placed.LayerIndex = _layer_index(model, "SPEAKER")
    model.Objects.AddInstanceObject(
        rhino3dm.InstanceReference(definition.Id, rhino3dm.Transform.Translation(2.0, 2.0, 1.0)), placed)
    edited = tmp_path / "unknown-block.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert len(room.speakers) == 2
    assert len(room.unreadable) == 1 and "SPK_BOOKSHELF" in room.unreadable[0]
    assert_blocked(check_room_shell(room, settings), "unreadable")


def test_every_disconnected_piece_is_judged(settings: RoomShellImportSettings) -> None:
    room = good_room()
    stray = box(10, 10, 0, 11, 11, 1, "Wall", inward=True)
    assert_blocked(check_room_shell(replace(room, shell=(*room.shell, *stray)), settings), "shell_pieces")
    mixed = Solid("cloud", (*room.solids[0].triangles, *box(2, 2, 1, 2.5, 2.5, 1.5, "Cloud", inward=True)))
    assert_blocked(check_room_shell(replace(room, solids=(mixed,)), settings), "faces_flipped")


def test_in_wall_speaker_may_sit_on_the_wall(settings: RoomShellImportSettings) -> None:
    room = good_room()
    flush = Placement("SPK_INWALL", (0.0, 2.0, 1.2), (1.0, 0.0, 0.0))
    assert check_room_shell(replace(room, speakers=(flush,)), settings).problems == ()
    floating = Placement("SPK_BOOKSHELF", (0.0, 2.0, 1.2), (1.0, 0.0, 0.0))
    assert_blocked(check_room_shell(replace(room, speakers=(floating,)), settings), "placement_outside")


def test_points_whose_ray_grazes_a_shared_edge_stay_inside(settings: RoomShellImportSettings) -> None:
    # 審查實測：這一點用舊的單一方向會擦過天花對角線、被判成在房外。
    room = good_room()
    seat = Placement("SEAT_MAIN", (2.09589, 1.57097, 2.62221), (-1.0, 0.0, 0.0))
    assert check_room_shell(replace(room, seats=(seat,)), settings).ok


def test_weld_tolerates_noise_across_grid_lines(settings: RoomShellImportSettings) -> None:
    shifted = box(1.00015, 0, 0, 6.00015, 4, 3, "Wall", inward=True)
    noisy = tuple(
        LayerTriangle(t.layer, *((x + 2e-9, y, z) for x, y, z in (t.a, t.b, t.c))) if i % 2 else t
        for i, t in enumerate(shifted))
    room = replace(good_room(), shell=noisy, solids=(), speakers=(Placement("SPK_FLOOR", (2.0, 1.0, 1.0), (1.0, 0.0, 0.0)),),
                   seats=(Placement("SEAT_MAIN", (4.0, 2.0, 1.2), (-1.0, 0.0, 0.0)),))
    assert check_room_shell(room, settings).problems == ()


def test_plane_grouping_does_not_depend_on_where_the_model_sits(settings: RoomShellImportSettings) -> None:
    near = box(0, 0, 0, 5, 4, 3, "Wall", inward=True)
    far = box(100, 100, 0, 105, 104, 3, "Wall", inward=True)
    count = [len(plane_groups(shell, settings.coplanar_angle_deg, settings.coplanar_offset_m)) for shell in (near, far)]
    assert count == [6, 6]
    # 遠處一個只歪 0.3 度的三角形仍然跟同一面牆算同一個平面。
    tilt = 0.3 * 3.141592653589793 / 180.0
    wall = LayerTriangle("Wall", (100.0, 100.0, 0.0), (100.0 + 1.0 * tilt, 101.0, 0.0), (100.0, 100.0, 3.0))
    assert len(plane_groups((*far, wall), settings.coplanar_angle_deg, settings.coplanar_offset_m)) == 6


def test_flat_closed_solid_is_zero_volume(settings: RoomShellImportSettings) -> None:
    room = good_room()
    # 厚 0.15 毫米：比焊點距離大（面不會被焊在一起），體積卻小到等於零。
    flat = Solid("flat", box(1, 1, 1, 2, 2, 1.00015, "Flat", inward=False))
    assert_blocked(check_room_shell(replace(room, solids=(*room.solids, flat)), settings), "zero_volume")


@pytest.mark.parametrize(("width", "thickness", "flipped", "volume", "blocker"), [
    (.1, .04, False, .0004, None), (.1, .04, True, -.0004, "faces_flipped"),
    (1., .00015, False, .00015, "zero_volume"),
], ids=["outward", "inward", "flat"])
def test_survey_coordinates_preserve_panel_volume_and_orientation(
    settings: RoomShellImportSettings, width: float, thickness: float, flipped: bool, volume: float, blocker: str | None,
) -> None:
    # 方板移到測量座標後，手算的面積乘厚度、翻面和近零體積的判決都應相同。
    x, y, z = 500000, 2750000, 100
    panel = box(x + 1, y + 1, z + 1, x + 1 + width, y + 1 + width, z + 1 + thickness, "Panel", inward=flipped)
    room = good_room()
    room = replace(room, shell=box(x, y, z, x + 5, y + 4, z + 3, "Wall", inward=True), solids=(Solid("panel", panel),),
                   speakers=(replace(room.speakers[0], position=(x + 1, y + 3, z + 1.1)),),
                   seats=(replace(room.seats[0], position=(x + 3.5, y + 2, z + 1.2)),))
    report = check_room_shell(room, settings)
    if blocker is None:
        assert report.ok, report.problems
    else:
        assert_blocked(report, blocker)
    assert signed_volume(panel) == pytest.approx(volume, rel=1e-8)


@pytest.mark.parametrize(("bounds", "speaker", "inside"), [
    ((-.105275, .0625, -.098675, .144325, 1., .134925), (.02, .3, .03), False),
    ((-.105275, -1., -.098675, .28865, .30645, .6), (.02, 0., .03), True),
], ids=["outside", "inside"])
def test_two_grazing_rays_do_not_decide_the_seat(settings: RoomShellImportSettings,
                                                 bounds: tuple[float, float, float, float, float, float],
                                                 speaker: Vec3, inside: bool) -> None:
    # 前兩條射線都擦共用邊；由盒子三軸的上下界可直接判原點在不在裡面。
    room = good_room()
    room = replace(room, shell=box(*bounds, "Wall", inward=True), solids=(),
                   speakers=(replace(room.speakers[0], position=speaker),),
                   seats=(replace(room.seats[0], position=(0., 0., 0.)),))
    report = check_room_shell(room, settings)
    if inside:
        assert report.ok, report.problems
    else:
        assert_blocked(report, "placement_outside")
        assert all("座位" in p.text for p in report.problems if p.code == "placement_outside")


def test_each_placement_uses_its_own_clean_rays(settings: RoomShellImportSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    # 前六個方向從喇叭射出會擦天花的 x=y 對角線，第七個從座位射出會擦側牆的 y=z 對角線。
    directions = tuple((d, d, 1.) for d in (-.25, -.125, -.0625, .0625, .125, .25)) + ((1., .125, .125),)
    monkeypatch.setattr(room_shell, "_RAY_DIRECTIONS", directions)
    room = good_room()
    room = replace(room, shell=box(0, 0, 0, 1, 1, 1, "Wall", inward=True), solids=(),
                   speakers=(replace(room.speakers[0], position=(.25, .25, .5)),),
                   seats=(replace(room.seats[0], position=(.25, .625, .625)),))
    report = check_room_shell(room, settings)
    assert report.ok, report.problems


def test_seat_in_overlapping_pieces_of_one_solid_is_blocked(settings: RoomShellImportSettings) -> None:
    a = box(1, 1, .5, 3, 3, 2.5, "foam", inward=False)
    b = box(2, 1.5, .75, 4, 3.5, 2.75, "foam", inward=False)
    room = good_room()
    room = replace(room, solids=(Solid("foam", a + b),), speakers=(replace(room.speakers[0], position=(.3, .4, 1)),),
                   seats=(replace(room.seats[0], position=(2.5, 2, 1.5)),))
    report = check_room_shell(room, settings)
    assert_blocked(report, "placement_in_solid")
    buried, = (p for p in report.problems if p.code == "placement_in_solid")
    # #1468 L1（協調方准）：收緊不是放鬆——句子要指得出是哪個座位、在哪個造型，而且不帶英文種類代號。
    assert buried.text == "座位（x 2.50、y 2.00、z 1.50 公尺）在造型「foam」裡面"
    assert "SEAT_MAIN" not in buried.text


def test_chained_weld_reports_affected_layers(settings: RoomShellImportSettings) -> None:
    room = good_room()
    steps = iter(i * .00009 for i in range(6))
    shell = tuple(LayerTriangle("Floor" if i < 2 else t.layer,
                                *((next(steps), 0., 0.) if p == (0, 0, 0) else p for p in (t.a, t.b, t.c)))
                  for i, t in enumerate(room.shell))
    report = check_room_shell(replace(room, shell=shell), settings)
    assert_blocked(report, "weld_spread")
    text = next(p.text for p in report.problems if p.code == "weld_spread")
    assert "Floor" in text and "Wall" in text


def test_weld_cluster_within_tolerance_pairwise_is_not_blocked(settings: RoomShellImportSettings) -> None:
    # 盒角的幾次出現輪流錯開到三個軸上：兩兩相距 0.9 個焊點距離（沒有接力），
    # 但外接盒對角線超過焊點距離；量外接盒會誤擋，這一題釘住不擋。
    room = good_room()
    d = 0.9 * settings.weld_m / 2 ** 0.5
    offsets = iter([(d, 0., 0.), (0., d, 0.), (0., 0., d)] * 4)
    shell = tuple(LayerTriangle(t.layer, *(next(offsets) if p == (0, 0, 0) else p for p in (t.a, t.b, t.c)))
                  for t in room.shell)
    report = check_room_shell(replace(room, shell=shell), settings)
    assert "weld_spread" not in {p.code for p in report.problems}
    assert report.ok, report.problems


@pytest.mark.parametrize("layer", ["ROOM::Wall_乳膠漆", "TREAT::Cloud_木板"], ids=["room", "treat"])
def test_faceless_mesh_is_unreadable(settings: RoomShellImportSettings, tmp_path: Path, layer: str) -> None:
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    attrs = rhino3dm.ObjectAttributes()
    attrs.LayerIndex, attrs.Name = _layer_index(model, layer), "faceless"
    mesh = rhino3dm.Mesh()
    mesh.Vertices.Add(1., 1., 1.)
    objects = model.Objects
    assert hasattr(objects, "AddMesh")  # 寫考題用的 API 超出匯入器唯讀存根的範圍。
    objects.AddMesh(mesh, attrs)
    edited = tmp_path / "faceless.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert any("faceless" in note and "沒有面" in note for note in room.unreadable)
    assert_blocked(check_room_shell(room, settings), "unreadable")


def test_empty_solid_from_another_importer_is_blocked(settings: RoomShellImportSettings) -> None:
    room = replace(good_room(), solids=(Solid("empty", ()),))
    assert_blocked(check_room_shell(room, settings), "empty_solid")


def test_rhino_speaker_with_nan_facing_is_blocked(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    attrs = rhino3dm.ObjectAttributes()
    attrs.LayerIndex = _layer_index(model, "SPEAKER")
    reference = next(obj.Geometry for obj in model.Objects if obj.Attributes.LayerIndex == attrs.LayerIndex
                     and isinstance(obj.Geometry, rhino3dm.InstanceReference))
    transform = rhino3dm.Transform.Translation(2., 1., 1.)
    transform.M01 = float("nan")
    model.Objects.AddInstanceObject(rhino3dm.InstanceReference(reference.ParentIdefId, transform), attrs)
    edited = tmp_path / "nan-facing.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert_blocked(check_room_shell(room, settings), "bad_placement")


@pytest.mark.parametrize("speaker", [True, False], ids=["speaker", "seat"])
@pytest.mark.parametrize("position", [True, False], ids=["position", "facing"])
def test_nonfinite_placement_is_blocked(settings: RoomShellImportSettings, speaker: bool, position: bool) -> None:
    room = good_room()
    item = room.speakers[0] if speaker else room.seats[0]
    bad = replace(item, position=(1., float("inf"), 1.)) if position else replace(item, facing=(0., 1., float("nan")))
    room = replace(room, speakers=(bad,)) if speaker else replace(room, seats=(bad,))
    assert_blocked(check_room_shell(room, settings), "bad_placement")


@pytest.mark.parametrize("shell", [True, False], ids=["shell-nan", "solid-inf"])
def test_nonfinite_vertex_is_blocked_before_geometry(settings: RoomShellImportSettings, shell: bool) -> None:
    room = good_room()
    if shell:
        room = replace(room, shell=(replace(room.shell[0], b=(1., float("nan"), 1.)), *room.shell[1:]))
    else:
        solid, = room.solids
        faces = (*solid.triangles[:-1], replace(solid.triangles[-1], c=(1., 1., float("inf"))))
        room = replace(room, solids=(replace(solid, triangles=faces),))
    report = check_room_shell(room, settings)
    assert_blocked(report, "bad_coordinates")
    assert (report.plane_count, report.area_by_layer, report.parallel_pairs) == (0, (), ())


def test_nonmanifold_shell_edge_is_blocked(settings: RoomShellImportSettings) -> None:
    # 重複一面使它的三條邊各接三面；只驗破洞的考題漏得過這種未封閉。
    room = good_room()
    assert_blocked(check_room_shell(replace(room, shell=(*room.shell, room.shell[0])), settings), "not_closed")


def test_millimeter_file_is_blocked_on_readback(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    units = rhino3dm.UnitSystem
    assert hasattr(units, "Millimeters")  # 存根只列匯入器用到的 Meters，考題用真套件寫毫米檔。
    model.Settings.ModelUnitSystem = units.Millimeters
    edited = tmp_path / "millimeters.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert room.units == "Millimeters"
    assert_blocked(check_room_shell(room, settings), "units")


# ── Astra 補審（12-01）讀 Rhino 檔的兩個高風險洞，各一題 ─────────────────────────


def _triangle_area(triangle: LayerTriangle) -> float:
    a, b, c = triangle.a, triangle.b, triangle.c
    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    return float(sum(x * x for x in cross) ** 0.5 / 2.0)


def _quad_mesh(points: tuple[Vec3, ...], faces: tuple[tuple[int, int, int, int], ...] = ((0, 1, 2, 3),)) -> rhino3dm.Mesh:
    mesh = rhino3dm.Mesh()
    for point in points:
        mesh.Vertices.Add(*point)
    for a, b, c, d in faces:
        mesh.Faces.AddFace(a, b, c, d)
    return mesh


def test_concave_quad_splits_along_the_inside_diagonal(settings: RoomShellImportSettings) -> None:
    """凹在頂點 3 的四邊形（飛鏢形）手算面積 1.5 m²；固定沿 0–2 拆會多出一塊不存在的面變 2.5 m²。
    凸四邊形照舊沿 0–2 拆（既有的房間答案不動）。"""
    angle = settings.coplanar_angle_deg
    dart = mesh_triangles(_quad_mesh(((0.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.5, 1.0, 0.0))), "Wall", angle)
    assert sum(_triangle_area(t) for t in dart) == pytest.approx(1.5, abs=1e-12)
    square = mesh_triangles(_quad_mesh(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0))), "Wall", angle)
    assert [t.c for t in square] == [(1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]


def test_reader_lists_self_intersecting_quads_as_unreadable(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """#1468 L5：自交（蝴蝶結）四邊形不再讓整份檔中止讀取，跟其他讀不了的物件一樣收進「讀不了」清單、匯入擋下；
    兩個都列出來（第一版遇到第一個就停，第二個要修完再傳一次才看得到）。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    objects = model.Objects
    assert hasattr(objects, "AddMesh")
    for name in ("bow-tie", "bow-tie-2"):
        attrs = rhino3dm.ObjectAttributes()
        attrs.LayerIndex, attrs.Name = _layer_index(model, "ROOM::Wall_乳膠漆"), name
        objects.AddMesh(_quad_mesh(((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))), attrs)
    edited = tmp_path / "bow-tie.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    for name in ("bow-tie", "bow-tie-2"):
        assert f"{name}（網格裡有四個角交叉成蝴蝶結的四邊形，請在 Rhino 重畫這個面）" in room.unreadable
    assert_blocked(check_room_shell(room, settings), "unreadable")


def test_review_concave_prism_counts_its_true_area(settings: RoomShellImportSettings) -> None:
    """審查的原案：底面 (1,1)(2,1.5)(3,1)(1,3)（凹在頂點 1）、高 0.5 m 的柱體，全用四邊形網格。
    手算：上下各 1.5 m²、側面周長 7.0645 × 0.5，合計 6.53225 m²（修前 8.53225）。"""
    outline = ((1.0, 1.0), (2.0, 1.5), (3.0, 1.0), (1.0, 3.0))
    points = tuple((x, y, z) for z in (0.0, 0.5) for x, y in outline)
    faces = ((3, 2, 1, 0), (4, 5, 6, 7), *((k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4) for k in range(4)))
    triangles = mesh_triangles(_quad_mesh(points, faces), "Cloud", settings.coplanar_angle_deg)
    perimeter = sum(((outline[k][0] - outline[k - 1][0]) ** 2 + (outline[k][1] - outline[k - 1][1]) ** 2) ** 0.5
                    for k in range(4))
    assert sum(_triangle_area(t) for t in triangles) == pytest.approx(2 * 1.5 + 0.5 * perimeter, abs=1e-12)


def test_folded_quad_keeps_the_old_diagonal(settings: RoomShellImportSettings) -> None:
    """審查第二輪：不共平面的屋頂四邊形說不清哪一條對角線才對，照舊沿 0–2 拆（換邊會把屋頂形狀換掉）。"""
    roof = mesh_triangles(_quad_mesh(((0.0, 0.0, 1.0), (1.0, -1.0, 2.0), (3.0, 0.0, 1.0), (1.0, 1.0, 5.0))), "Ceiling",
                          settings.coplanar_angle_deg)
    assert [(t.a, t.b, t.c) for t in roof] == [((0.0, 0.0, 1.0), (1.0, -1.0, 2.0), (3.0, 0.0, 1.0)),
                                               ((0.0, 0.0, 1.0), (3.0, 0.0, 1.0), (1.0, 1.0, 5.0))]


_CONCAVE_OUTLINE = ((1.0, 1.0), (2.0, 1.5), (3.0, 1.0), (1.0, 3.0))  # 凹在頂點 1，上下各 1.5 m²


def _concave_prism_area(settings: RoomShellImportSettings, degrees: float = 0.0,
                        bottom: tuple[int, int, int, int] = (3, 2, 1, 0), lift: float = 0.0) -> float:
    """審查原案的凹柱（高 0.5 m）繞 Y 轉 ``degrees`` 度、底面從 ``bottom`` 那個頂點起算、頂點 3 抬高 ``lift``，數材料
    面積。網格頂點照 Rhino 的預設存成單精度，轉過的座標就帶著單精度捨入（審查原案是存成 .3dm 再讀回來，一樣）。"""
    angle = math.radians(degrees)
    points = tuple((math.cos(angle) * x + math.sin(angle) * z, y,
                    -math.sin(angle) * x + math.cos(angle) * z + (lift if (k, z) == (3, 0.0) else 0.0))
                   for z in (0.0, 0.5) for k, (x, y) in enumerate(_CONCAVE_OUTLINE))
    sides = tuple((k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4) for k in range(4))
    mesh = _quad_mesh(points, (bottom, (4, 5, 6, 7), *sides))
    return sum(_triangle_area(t) for t in mesh_triangles(mesh, "Cloud", settings.coplanar_angle_deg))


def test_concave_prism_keeps_its_area_when_turned_or_renumbered(settings: RoomShellImportSettings) -> None:
    """Astra 再審 #1479 r1-1、r2-N1：同一根凹柱轉 20°（存檔頂點只剩單精度的捨入），或底面只換起點、某一點高出
    2⁻²⁸ m，第一版的共平面判斷就說不共平面、照舊沿 0–2 拆，面積從 6.53 變 7.53 m²。"""
    perimeter = sum(math.dist(_CONCAVE_OUTLINE[k], _CONCAVE_OUTLINE[k - 1]) for k in range(4))
    truth = 2 * 1.5 + 0.5 * perimeter
    assert _concave_prism_area(settings) == pytest.approx(truth, abs=1e-9)
    assert _concave_prism_area(settings, 20.0) == pytest.approx(truth, rel=1e-6)
    for bottom in ((0, 3, 2, 1), (2, 1, 0, 3)):
        assert _concave_prism_area(settings, bottom=bottom, lift=2.0 ** -28) == pytest.approx(truth, rel=1e-6)


def test_quad_whose_first_three_corners_line_up_has_no_empty_triangle(settings: RoomShellImportSettings) -> None:
    """Astra 再審 #1479 r1-2：底邊三點共線的四邊形其實是一個三角形；沿 0–2 拆出一塊零面積三角形，匯入檢查只提醒，
    到高頻入口才拒算。換另一條對角線拆，兩塊都有面積、合起來是那個三角形。"""
    triangles = mesh_triangles(_quad_mesh(((1.0, 1.0, 0.0), (2.0, 1.0, 0.0), (3.0, 1.0, 0.0), (1.0, 3.0, 0.0))),
                               "Wall", settings.coplanar_angle_deg)
    areas = [_triangle_area(t) for t in triangles]
    assert min(areas) > 0.0
    assert sum(areas) == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("space", [rhino3dm.ActiveSpace.PageSpace, rhino3dm.ActiveSpace(3), rhino3dm.ActiveSpace(4)],
                         ids=["page", "uv-editor", "block-editor"])
def test_seat_outside_model_space_is_not_the_main_seat(settings: RoomShellImportSettings, tmp_path: Path,
                                                        space: rhino3dm.ActiveSpace) -> None:
    """圖紙空間（出圖的版面配置）、UV 編輯器、元件編輯器裡的主聽位元件都不在房間裡：加一個不准變成第二個主聽位，
    把唯一的主聽位搬過去，房間就沒有主聽位、擋下來。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    seat_layer = _layer_index(model, "SEAT")
    reference = next(obj.Geometry for obj in model.Objects if obj.Attributes.LayerIndex == seat_layer
                     and isinstance(obj.Geometry, rhino3dm.InstanceReference))
    before = read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m).seats
    attrs = rhino3dm.ObjectAttributes()
    attrs.LayerIndex = seat_layer
    attrs.ActiveSpace = space
    model.Objects.AddInstanceObject(
        rhino3dm.InstanceReference(reference.ParentIdefId, rhino3dm.Transform.Translation(9.0, 9.0, 0.0)), attrs)
    edited = tmp_path / "extra-seat.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert room.seats == before
    assert any("不在模型空間" in note for note in room.skipped)
    for obj in model.Objects:
        if obj.Attributes.LayerIndex == seat_layer:
            obj.Attributes.ActiveSpace = space
    moved = tmp_path / "moved-seat.3dm"
    assert model.Write(str(moved), 8)
    assert_blocked(check_room_shell(read_rhino_room(moved, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m), settings), "main_seat_count")


def test_page_space_object_without_a_layer_is_skipped(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """圖紙空間裡圖層序號是 -1 的物件：先篩空間再查圖層，不准整份檔讀不了。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    attrs = rhino3dm.ObjectAttributes()
    attrs.ActiveSpace = rhino3dm.ActiveSpace.PageSpace
    attrs.LayerIndex = -1
    model.Objects.AddPoint(rhino3dm.Point3d(1.0, 1.0, 1.0), attrs)
    edited = tmp_path / "page-point.3dm"
    assert model.Write(str(edited), 8)
    room = read_rhino_room(edited, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert room.seats == read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m).seats
