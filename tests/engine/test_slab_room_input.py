"""輸入與幾何 → 幾何離散的交接（#2208 K1）：``SlabRoomInput.v1`` 收什麼、拒什麼、摘要認什麼。

參照是房間殼自己的圖層與手寫的期望值，不拿建構函式的輸出回頭驗它自己。新檔在每一題裡面才匯入：
還沒有這支檔的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from aosr.geometry.plan_walls import NO_CUT, CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
from aosr.geometry.room_shell import LayerTriangle, RoomShell, Solid
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins

if TYPE_CHECKING:
    from aosr.geometry.patch_keys import PatchKey, PatchKeys, SlabPatch, SlabRoomInput

ROOM = Room(4.5, 3.5, 2.6)
LIMITS = PlanLimits(0.5, 1e-9)
SOURCES = {"right": Point(1.0, 2.5, 1.2), "left": Point(1.0, 1.3, 1.2)}
SEATS = {"main": Point(3.2, 1.9, 1.2), "side": Point(3.1, 1.9, 1.2)}
AXIS = (20.0, 63.0, 300.0)
# 方案把 b 寫在 a 前面：順序照方案，不照字母。
ZONES = {"x0": (ZoneCell("b", (2.0, 3.5), (0.0, 2.6)), ZoneCell("a", (0.0, 2.0), (0.0, 2.6)))}
CORNER_ZONES = {"front_left": (ZoneCell("b", (0.5, 1.0), (0.0, 2.6)), ZoneCell("a", (0.0, 0.5), (0.0, 2.6)))}
SLABS: dict[str, tuple[tuple[float, ...], float]] = {"b": ((0.05, 0.1), 0.15), "a": ((0.05,), 0.05)}
Change = Callable[["SlabRoomInput"], "SlabRoomInput"]


def _shell(front: str = "x0", *, cut: bool = False) -> RoomShell:
    """長方形房；``cut`` 時前左斜牆分 b、a 兩區，後右斜牆整面，右側牆往內推 0.2 m。"""
    frame = PlanFrame(front, ROOM)
    depth, width = frame.depth_width()
    corner = CornerCut(0.8, 0.6)
    plan = (PlanWalls(depth, width, SideWall(0.0, 0.0), SideWall(0.2, 0.0), (corner, NO_CUT, NO_CUT, corner)) if cut
            else PlanWalls.rectangle(depth, width))
    return zoned_room_shell(plan, ROOM.Lz, LIMITS, frame, {} if cut else ZONES, corner_zones=CORNER_ZONES if cut else None)


def _build(shell: RoomShell, keys: PatchKeys, **changes: object) -> SlabRoomInput:
    from aosr.geometry.patch_keys import SlabMeshSettings, slab_room_input

    given: dict[str, object] = {
        "source_version": "scheme.v9", "keys": keys, "slabs": {key: SLABS.get(key[1], ((), 0.0)) for key in keys},
        "sources": SOURCES, "receivers": SEATS, "frequencies_hz": AXIS, "length_unit": "m", "frequency_unit": "Hz",
        "mesh": SlabMeshSettings(max_frequency_hz=300.0, elements_per_wavelength=6, sound_speed_m_s=343.0, random_seed=1,
                                 weld_m=1e-4)}
    return slab_room_input(shell, **{**given, **changes})  # type: ignore[arg-type]  # 考卷逐格換掉一個欄位


def _rectangle(**changes: object) -> SlabRoomInput:
    from aosr.geometry.patch_keys import boundary_patches

    return _build(_shell(), boundary_patches({Wall.X0: ("b", "a")}), **changes)


def _slanted(**changes: object) -> SlabRoomInput:
    from aosr.geometry.patch_keys import boundary_patches

    return _build(_shell(cut=True), boundary_patches(None, {"front_left": ("b", "a")}), **changes)


def _patch(room: SlabRoomInput, wall: str, zone: str = "") -> SlabPatch:
    return next(patch for patch in room.patches if (patch.key[0].wall_name(), patch.key[1]) == (wall, zone))


def _with(room: SlabRoomInput, wall: str, zone: str, **changes: object) -> SlabRoomInput:
    """只換一片裡的一格，其餘照舊。"""
    old = _patch(room, wall, zone)
    new = replace(old, **changes)  # type: ignore[arg-type]  # 考卷逐格換掉一個欄位
    return replace(room, patches=tuple(new if patch is old else patch for patch in room.patches))


def _swapped(room: SlabRoomInput, *fields: str) -> SlabRoomInput:
    """把 a、b 兩區對調：給欄名就只對調那幾格，沒給就整筆換位置。"""
    first, second = (next(i for i, patch in enumerate(room.patches) if patch.key[1] == zone) for zone in ("b", "a"))
    patches = list(room.patches)
    b, a = patches[first], patches[second]
    patches[first] = replace(b, **{name: getattr(a, name) for name in fields}) if fields else a
    patches[second] = replace(a, **{name: getattr(b, name) for name in fields}) if fields else b
    return replace(room, patches=tuple(patches))


# ---- 收得下的：手寫期望 ----

def test_rectangle_keeps_the_scheme_order_and_reads_layers_from_the_shell() -> None:
    room = _rectangle()
    assert [(key[0].wall_name(), key[1]) for key in room.patch_keys()] == [
        ("floor", ""), ("ceiling", ""), ("x0", "b"), ("x0", "a"), ("xL", ""), ("y0", ""), ("yL", "")]
    assert [patch.layer for patch in room.patches] == ["floor", "ceiling", "front.b", "front.a", "back", "left", "right"]
    assert [patch.zoned for patch in room.patches] == [False, False, True, True, False, False, False]
    assert [patch.normal for patch in room.patches] == [
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]
    assert (_patch(room, "x0", "b").cuts_m, _patch(room, "x0", "a").depth_limit_m) == ((0.05, 0.1), 0.05)
    assert room.fixed_layers == () and room.sources == tuple(SOURCES.items())


@pytest.mark.parametrize("front,layers", [
    ("x0", ["front", "back", "left", "right"]), ("xL", ["back", "front", "right", "left"]),
    ("y0", ["right", "left", "front", "back"]), ("yL", ["left", "right", "back", "front"]),
])
def test_frame_walls_are_recognised_whichever_wall_is_the_front(front: str, layers: list[str]) -> None:
    from aosr.geometry.patch_keys import boundary_patches

    frame = PlanFrame(front, ROOM)
    shell = PlanWalls.rectangle(*frame.depth_width()).room_shell(ROOM.Lz, LIMITS, frame=frame)
    room = _build(shell, boundary_patches())
    assert [_patch(room, wall).layer for wall in ("x0", "xL", "y0", "yL")] == layers


def test_slanted_zones_follow_the_frame_walls_and_whole_corners_stay_fixed() -> None:
    room = _slanted()
    assert [(key[0].wall_name(), key[1]) for key in room.patch_keys()] == [
        ("floor", ""), ("ceiling", ""), ("x0", ""), ("xL", ""), ("y0", ""), ("yL", ""), ("front_left", "b"), ("front_left", "a")]
    assert [patch.layer for patch in room.patches[-2:]] == ["front_left.b", "front_left.a"]
    assert room.fixed_layers == ("back_right",)
    normal, tilted = room.patches[-1].normal, _patch(room, "yL").normal
    assert normal is not None and normal[0] > 0.0 and normal[1] > 0.0 and normal[2] == 0.0
    assert tilted is not None and 0.0 < abs(tilted[0]) < -tilted[1]  # 斜推的側牆不是軸向，照樣認得出是 yL


def test_zone_clipped_out_of_the_room_keeps_its_key_without_a_layer() -> None:
    from aosr.geometry.patch_keys import boundary_patches

    frame = PlanFrame("x0", ROOM)
    plan = PlanWalls(4.5, 3.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.8, 0.6), NO_CUT, NO_CUT, NO_CUT))
    cells = (ZoneCell("gone", (0.0, 0.3), (0.0, 2.6)), ZoneCell("kept", (0.3, 3.5), (0.0, 2.6)))
    shell = zoned_room_shell(plan, ROOM.Lz, LIMITS, frame, {"x0": cells})
    keys = boundary_patches({Wall.X0: ("gone", "kept")})
    room = _build(shell, keys)
    gone = _patch(room, "x0", "gone")
    assert (gone.layer, gone.normal, gone.zoned) == (None, None, True) and _patch(room, "x0", "kept").layer == "front.kept"
    with pytest.raises(ValueError, match="不在房間殼裡，不能有切面"):
        _with(room, "x0", "gone", cuts_m=(0.05,), depth_limit_m=0.05)
    with pytest.raises(ValueError, match="x0 'gone' 的圖層"):
        _with(room, "x0", "gone", layer="front.kept", normal=(1.0, 0.0, 0.0))


# ---- 交換、錯鍵、接錯牆 ----

@pytest.mark.parametrize("build", [_rectangle, _slanted], ids=["長方形", "斜牆"])
@pytest.mark.parametrize("fields,match", [
    ((), "分區順序跟房間殼不同"), (("key",), "圖層、分區標記或法向"), (("layer",), "圖層、分區標記或法向"),
], ids=["整筆換位置", "只換鍵", "只換圖層"])
def test_swapping_two_zones_is_refused(build: Callable[[], SlabRoomInput], fields: tuple[str, ...], match: str) -> None:
    room = build()
    with pytest.raises(ValueError, match=match):
        _swapped(room, *fields)


def test_builder_refuses_keys_in_another_order_than_the_shell() -> None:
    from aosr.geometry.patch_keys import boundary_patches

    with pytest.raises(ValueError, match="分區順序跟房間殼不同"):
        _build(_shell(), boundary_patches({Wall.X0: ("a", "b")}))


def _wrong_keys(name: str) -> PatchKeys:
    from aosr.geometry.patch_keys import CornerWall, boundary_patches

    good: tuple[PatchKey, ...] = boundary_patches({Wall.X0: ("b", "a")})
    return {
        "區代號寫錯": boundary_patches({Wall.X0: ("b", "c")}),
        "分區掛到對面牆": boundary_patches({Wall.XL: ("b", "a")}),
        "六面次序錯": (good[1], good[0], *good[2:]),
        "同一片寫兩次": (*good[:3], good[2], *good[4:]),
        "一片換成斜牆": (*good[:-1], (CornerWall("front_left"), "a")),
    }[name]


@pytest.mark.parametrize("name,match", [
    ("區代號寫錯", "x0 'c'|沒有對到面片"), ("分區掛到對面牆", "沒有圖層|沒有對到面片"), ("六面次序錯", "照牆序"),
    ("同一片寫兩次", "同面唯一"), ("一片換成斜牆", "照牆序"),
])
def test_same_number_of_wrong_keys_is_refused(name: str, match: str) -> None:
    room, keys = _rectangle(), _wrong_keys(name)
    assert len(keys) == len(room.patches)
    with pytest.raises(ValueError, match=match):
        replace(room, patches=tuple(replace(patch, key=key) for patch, key in zip(room.patches, keys, strict=True)))
    with pytest.raises(ValueError, match=match):
        _build(_shell(), keys)


def test_unknown_corner_name_is_refused() -> None:
    from aosr.geometry.patch_keys import CornerWall

    with pytest.raises(ValueError, match="不認識的斜牆角名"):
        CornerWall("front")


@pytest.mark.parametrize("wall,changes", [
    ("xL", {"layer": "left"}), ("xL", {"normal": (1.0, 0.0, 0.0)}), ("xL", {"zoned": True}), ("xL", {"layer": None, "normal": None}),
], ids=["圖層接到別面牆", "法向朝外", "整面標成分區", "整面牆沒有圖層"])
def test_patch_that_disagrees_with_the_shell_is_refused(wall: str, changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="xL '' 的圖層、分區標記或法向"):
        _with(_rectangle(), wall, "", **changes)


def test_fixed_corners_must_be_listed_and_unclaimed_walls_are_refused() -> None:
    room = _slanted()
    for wrong in ((), ("back_right", "front_left"), ("back_left",)):
        with pytest.raises(ValueError, match="固定圖層要照殼的次序列齊"):
            replace(room, fixed_layers=wrong)
    extra = LayerTriangle("shelf", (1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (1.0, 2.0, 1.0))
    with pytest.raises(ValueError, match="對到同一片 floor"):
        replace(room, shell=replace(room.shell, shell=(*room.shell.shell, extra)))


# ---- 單位、數值、版本 ----

@pytest.mark.parametrize("change,match", [
    (lambda room: replace(room, length_unit="mm"), "長度只收 m"),
    (lambda room: replace(room, shell=replace(room.shell, units="mm")), "房間殼 'mm'"),
    (lambda room: replace(room, frequency_unit="kHz"), "頻率只收 Hz"),
    (lambda room: _with(room, "x0", "b", cuts_m=(50.0, 100.0), depth_limit_m=150.0), "單位要用公尺"),
    (lambda room: replace(room, sources=(("left", Point(1000.0, 1300.0, 1200.0)),)), "不在房間裡"),
    (lambda room: replace(room, mesh=replace(room.mesh, max_frequency_hz=0.3)), "超過網格的頻率上限"),
    (lambda room: replace(room, version="SlabRoomInput.v0"), "只收 SlabRoomInput.v1"),
    (lambda room: replace(room, source_version=" "), "來源版本"),
], ids=["標毫米", "殼標毫米", "標千赫", "切面填毫米", "座標填毫米", "上限填千赫", "舊版本", "沒有來源版本"])
def test_wrong_unit_or_version_is_refused(change: Change, match: str) -> None:
    room = _rectangle()
    with pytest.raises(ValueError, match=match):
        change(room)


@pytest.mark.parametrize("cuts,limit", [
    ((0.1, 0.05), 0.15), ((0.05, 0.05), 0.15), ((0.0, 0.05), 0.15), ((0.05, 0.2), 0.15), ((), -0.1), ((), 4.5),
], ids=["倒序", "重複", "切在牆面上", "超過上限", "上限是負的", "上限等於房深"])
def test_bad_cuts_are_refused(cuts: tuple[float, ...], limit: float) -> None:
    with pytest.raises(ValueError, match="x0 'b' 的(切面|深度上限)"):
        _with(_rectangle(), "x0", "b", cuts_m=cuts, depth_limit_m=limit)


@pytest.mark.parametrize("axis", [(), (0.0, 20.0), (63.0, 20.0), (20.0, 20.0), (20.0, float("nan")), (20.0, 300.5)])
def test_bad_frequency_axis_is_refused(axis: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="頻率軸|不是有限數"):
        _rectangle(frequencies_hz=axis)


@pytest.mark.parametrize("points", [
    (), (("", Point(1.0, 1.3, 1.2)),), (("s", Point(1.0, 1.3, 1.2)), ("s", Point(1.0, 2.5, 1.2))),
    (("s", Point(0.0, 1.3, 1.2)),), (("s", Point(1.0, float("inf"), 1.2)),),
], ids=["沒有點", "空名字", "同名", "貼在牆面上", "無限大"])
def test_bad_points_are_refused(points: tuple[tuple[str, Point], ...]) -> None:
    room = _rectangle()
    with pytest.raises(ValueError, match="喇叭|有不是有限數"):
        replace(room, sources=points)
    with pytest.raises(ValueError, match="座位|有不是有限數"):
        replace(room, receivers=points)


def test_point_outside_a_slanted_wall_is_refused() -> None:
    """外框裡、但在切掉的那個角裡：拿外框長寬核會放過。"""
    with pytest.raises(ValueError, match="front_left"):
        _slanted(sources={"left": Point(0.2, 0.3, 1.2)})


def test_builder_needs_slabs_for_exactly_the_listed_patches() -> None:
    from aosr.geometry.patch_keys import boundary_patches

    whole = {key: ((), 0.0) for key in boundary_patches()}
    with pytest.raises(ValueError, match="恰好覆蓋"):
        _rectangle(slabs=whole)


def test_unsupported_shells_are_refused() -> None:
    room = _rectangle()
    block = Solid("cloud", room.shell.shell)
    for shell in (replace(room.shell, solids=(block,)), replace(room.shell, unreadable=("曲面",))):
        with pytest.raises(ValueError, match="不收房內造型"):
            replace(room, shell=shell)
    flipped = tuple(LayerTriangle(t.layer, t.a, t.c, t.b) for t in room.shell.shell)
    with pytest.raises(ValueError, match="floor '' 的圖層"):  # 面朝外的殼：每一面都會認成對面那一面
        replace(room, shell=replace(room.shell, shell=flipped))


# ---- 不可變與摘要 ----

def test_input_is_frozen_hashable_and_cut_off_from_the_callers_data() -> None:
    from aosr.geometry.patch_keys import boundary_patches

    keys = boundary_patches({Wall.X0: ("b", "a")})
    cuts, axis, sources = [0.05, 0.1], list(AXIS), dict(SOURCES)
    slabs = {key: ((cuts, 0.15) if key[1] == "b" else SLABS.get(key[1], ((), 0.0))) for key in keys}
    room = _rectangle(slabs=slabs, frequencies_hz=axis, sources=sources)
    before = room.digest()
    assert room == _rectangle() and hash(room) == hash(_rectangle()) and before == _rectangle().digest()
    cuts.append(0.12)
    axis[0] = 25.0
    sources["left"] = Point(2.0, 2.0, 1.0)
    slabs.clear()
    assert room.digest() == before and room == _rectangle()
    with pytest.raises(FrozenInstanceError):
        room.frequencies_hz = (1.0,)  # type: ignore[misc]  # 就是要考它改不動
    with pytest.raises(FrozenInstanceError):
        room.patches[0].depth_limit_m = 0.3  # type: ignore[misc]  # 同上


@pytest.mark.parametrize("change", [
    lambda room: replace(room, frequencies_hz=list(AXIS)),
    lambda room: replace(room, patches=list(room.patches)),
    lambda room: _with(room, "x0", "b", cuts_m=[0.05, 0.1]),
    lambda room: replace(room, shell=replace(room.shell, shell=list(room.shell.shell))),
], ids=["頻率軸", "面片", "切面", "殼的三角形"])
def test_lists_are_refused(change: Change) -> None:
    room = _rectangle()
    with pytest.raises(ValueError, match="只收不可變的值，拿到 list"):
        change(room)


def test_every_part_of_the_input_changes_the_digest() -> None:
    room = _rectangle()
    moved = replace(room.shell, shell=tuple(
        LayerTriangle(t.layer, *((x, y, 2.7 if z == 2.6 else z) for x, y, z in (t.a, t.b, t.c))) for t in room.shell.shell))
    others = [
        replace(room, source_version="scheme.v10"), replace(room, shell=moved), _with(room, "x0", "b", cuts_m=(0.05,)),
        _with(room, "x0", "b", depth_limit_m=0.16), _swapped(room, "cuts_m", "depth_limit_m"),
        replace(room, sources=room.sources[::-1]), replace(room, receivers=room.receivers[:1]),
        replace(room, frequencies_hz=AXIS[:2]), _slanted(), *(replace(room, mesh=mesh) for mesh in (
            replace(room.mesh, max_frequency_hz=301.0), replace(room.mesh, elements_per_wavelength=7),
            replace(room.mesh, sound_speed_m_s=344.0), replace(room.mesh, random_seed=2), replace(room.mesh, weld_m=2e-4)))]
    assert len({item.digest() for item in (room, *others)}) == len(others) + 1
    negative = replace(room, shell=replace(room.shell, shell=tuple(
        LayerTriangle(t.layer, *((-0.0 if x == 0.0 else x, y, z) for x, y, z in (t.a, t.b, t.c))) for t in room.shell.shell)))
    assert negative == room and negative.digest() == room.digest()  # 相等的兩份輸入摘要也要相同


def test_digest_is_the_same_in_another_process() -> None:
    """換行程、換雜湊種子都要同一個摘要：下游拿它當快取的鑰匙。"""
    code = ("from tests.engine import test_slab_room_input as t\n"
            "print(t._rectangle().digest(), t._slanted().digest())\n")
    env = forward_cpu_pins(child_process_env()) | {"PYTHONHASHSEED": "7"}
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, check=False,
                         timeout=120, cwd=Path(__file__).resolve().parents[2])
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == [_rectangle().digest(), _slanted().digest()]
