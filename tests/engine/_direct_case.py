"""直解骨架考卷共用的公開合成小房（#2208）：4.5×3.5×2.6 m，前牆分 b、a 兩區，全部是自編數字。

``b`` 是剛背的控制區（只當牆面阻抗）；``a`` 是貼在原牆上的 50 mm 棉加 50 mm 空腔，只有它的流阻率會變。原牆與其餘五面照
``_six_category_jax_cases.scheme_case`` 的固定阻抗。新檔一律在函式裡才匯入：還沒有直解的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants, load_physics_constants
from aosr.config.porous_model_ranges import PorousModelRanges, load_porous_model_ranges
from aosr.geometry.plan_walls import PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, MountedOnWall, PorousLayer, SurfaceMaterial

if TYPE_CHECKING:
    from aosr.geometry.patch_keys import SlabRoomInput

ROOM = Room(4.5, 3.5, 2.6)
SPLIT = 2.0 * ROOM.Ly / 3.0
BASE_SIGMA, ALT_SIGMA = 16000.0, 8000.0
WOOL_M = CAVITY_M = 0.05
WALLS = {wall: 411.6 * (111.0 + 7 * index) for index, wall in enumerate(Wall.all())}
SOURCES = {"left": Point(1.0, 1.3, 1.2), "right": Point(1.0, 2.5, 1.2)}
SEATS = {"main": Point(3.2, 1.9, 1.2), "front": Point(3.3, 1.9, 1.2)}
NAMES = ("floor", "ceiling", "x0@b", "x0@a", "xL", "y0", "yL")


def wool(sigma: float = BASE_SIGMA) -> PorousLayer:
    return PorousLayer(thickness_m=WOOL_M, flow_resistivity_pa_s_m2=sigma, material_class="fibrous")


def mounted(sigma: float = BASE_SIGMA) -> MountedOnWall:
    """``a`` 區：棉朝房間、空腔靠牆，背後是原牆。"""
    return MountedOnWall(layers=(wool(sigma), AirLayer(thickness_m=CAVITY_M)), wall=ConstantImpedance(impedance_pa_s_m=WALLS[Wall.X0]))


def control() -> Assembly:
    """``b`` 區：同一種棉與空腔，背後是剛背。"""
    return Assembly(layers=(wool(), AirLayer(thickness_m=CAVITY_M)), backing="rigid")


def materials(sigma: float = BASE_SIGMA) -> dict[str, SurfaceMaterial]:
    walls: dict[str, SurfaceMaterial] = {wall.wall_name(): ConstantImpedance(impedance_pa_s_m=value) for wall, value in WALLS.items()}
    return {name: walls.get(name) or (control() if name == "x0@b" else mounted(sigma)) for name in NAMES}


def air() -> PhysicsConstants:
    return load_physics_constants(config_path("physics_constants.toml"))


def ranges() -> PorousModelRanges:
    return load_porous_model_ranges(config_path("porous_model_ranges.toml"))


def room_input(frequencies_hz: tuple[float, ...] = (40.0, 90.0), *, max_frequency_hz: float = 100.0,
               cuts: dict[str, tuple[float, ...]] | None = None, seats: dict[str, Point] | None = None) -> SlabRoomInput:
    """這間房的標準輸入。``max_frequency_hz`` 決定網格多密：預設只到 100 Hz，考卷幾秒就算得完。"""
    from aosr.geometry.patch_keys import SlabMeshSettings, boundary_patches, slab_room_input

    frame, cells = PlanFrame("x0", ROOM), (ZoneCell("b", (SPLIT, ROOM.Ly), (0.0, ROOM.Lz)), ZoneCell("a", (0.0, SPLIT), (0.0, ROOM.Lz)))
    shell = zoned_room_shell(PlanWalls.rectangle(*frame.depth_width()), ROOM.Lz, PlanLimits(0.5, 1e-9), frame, {"x0": cells})
    keys, chosen = boundary_patches({Wall.X0: ("b", "a")}), {"a": (CAVITY_M, CAVITY_M + WOOL_M)} if cuts is None else cuts
    slabs = {key: (found := chosen.get(key[1] or key[0].wall_name(), ()), found[-1] if found else 0.0) for key in keys}
    return slab_room_input(
        shell, source_version="public-small-room.v1", keys=keys, slabs=slabs, sources=SOURCES, receivers=seats or SEATS,
        frequencies_hz=frequencies_hz, mesh=SlabMeshSettings(
            max_frequency_hz=max_frequency_hz, elements_per_wavelength=6, sound_speed_m_s=343.0, random_seed=1, weld_m=1e-4),
        length_unit="m", frequency_unit="Hz")


def scheme_document(sigma: float = ALT_SIGMA, scheme_id: str = "direct-small", *, bare: bool = False) -> dict[str, object]:
    """同一間房寫成網頁存的那種方案檔：兩支喇叭、主位加前後左右上下各 0.1 m，散射逐面不同，低頻軸是搜尋那一種。

    ``bare`` 是 ``a`` 區還沒貼東西、就是那面原牆：搜尋把樣板貼上去的起點。"""
    chosen = materials(sigma) | ({"x0@a": ConstantImpedance(impedance_pa_s_m=WALLS[Wall.X0])} if bare else {})
    kept = {name: material.model_dump(mode="json") for name, material in chosen.items()}
    zones: dict[str, object] = {wall.wall_name(): [{"area": "whole_wall", "material": kept.get(wall.wall_name())}] for wall in WALLS}
    spans = {"b": [SPLIT, ROOM.Ly], "a": [0.0, SPLIT]}
    zones["x0"] = [{"area": "rectangle", "id": name, "u_m": span, "v_m": [0.0, ROOM.Lz], "material": kept[f"x0@{name}"]}
                   for name, span in spans.items()]
    main = SEATS["main"]
    moves = {"front": (0.1, 0.0, 0.0), "back": (-0.1, 0.0, 0.0), "left": (0.0, 0.1, 0.0), "right": (0.0, -0.1, 0.0),
             "up": (0.0, 0.0, 0.1), "down": (0.0, 0.0, -0.1)}
    seats: list[dict[str, object]] = [{"receiver_id": "main", "position_m": [main.x, main.y, main.z], "role": "primary", "importance": 1.0,
                                       "direction_relative_to_primary": None}]
    seats += [{"receiver_id": name, "position_m": [main.x + dx, main.y + dy, main.z + dz], "role": "surrounding", "importance": 1.0,
               "direction_relative_to_primary": name} for name, (dx, dy, dz) in moves.items()]
    return {
        "schema_version": "aosr.scheme.v1", "scheme_id": scheme_id, "purpose": "dedicated_two_channel_listening_room",
        "scene": {"room_m": {"Lx": ROOM.Lx, "Ly": ROOM.Ly, "Lz": ROOM.Lz}, "sound_speed_m_s": 343.0, "density_kg_m3": 1.2,
                  "surface_zones_by_wall": zones, "reflection_order_k": 3, "low_frequency_axis": "search_octave_48",
                  "scattering_by_wall": {wall.wall_name(): 0.08 + 0.07 * index for index, wall in enumerate(WALLS)}},
        "source_model": "product_default",
        "speakers": {name: {"x": point.x, "y": point.y, "z": point.z} for name, point in SOURCES.items()},
        "channel_group": {"channels": [{"role": name, "speaker_id": name} for name in SOURCES],
                          "comparisons": [{"left_role": "left", "right_role": "right"}], "feature_match_tolerance_hz": 10.0},
        "receiver_set": {"points": seats}, "furniture": None}
