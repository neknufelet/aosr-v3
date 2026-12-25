"""非長方形房間的牆面分區進有限元素分片與第二階段搜擺位（票 #1403 第四刀 d2，#1455）。

分片那一路的鑰匙帶分區的位置與各區阻抗（長方體那一路本來就有），求解時照分區切網格；這裡攔下求解那一支，
看它拿到的分區與阻抗，網格本身逐區吃阻抗見 ``test_plan_zones.test_fem_splits_the_zoned_ceiling``。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
from aosr.geometry.room_shell_mesh import generate_room_shell_mesh
from aosr.geometry.shoebox import Room, Wall
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.reflection_screen import build_reflection_screen
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting import fem_slices
from aosr.reporting.fem_slices import solve_slice
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.search.seat_lock import check_room_plan
from tests.engine import _plan_lining_probe
from tests.engine._directivity import DIRECTIVITY
from tests.engine._search_run_cases import make_store
from tests.engine._surface_zone_cases import NEW, rectangle_scene
from tests.engine.test_plan_zones import _corner_materials, _zoned_document
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _with_plan
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

IDENTITY = "phys-v1:" + "0" * 64
Seen = list[dict[str, object]]


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _cut_zoned(document: dict[str, object] | None = None) -> Scheme:
    """後兩角切 0.8 m、五面各 2×2（每區阻抗不同）、兩面斜牆自己給材質（側牆分了區就得給）。"""
    item = Scheme.model_validate(_zoned_document() if document is None else document)
    return _with_plan(item, _plan(back_left=BACK_CUT, back_right=BACK_CUT,
                                  corner_materials=_corner_materials("back_left", "back_right")))


def _recording(seen: Seen) -> object:
    def record(**kwargs: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        seen.append(kwargs)
        candidates = cast(dict[str, tuple[dict[str, object], dict[str, object]]], kwargs["candidates"])
        count = len(cast(tuple[int, ...], kwargs["frequency_indices"]))
        return {name: {(s, r): (1.0,) * count for s in sources for r in receivers}
                for name, (sources, receivers) in candidates.items()}
    return record


def _shard(item: Scheme, capabilities: CapabilityTable) -> fem_slices.FemShard:
    return solve_slice([item], capabilities=capabilities, directivity=DIRECTIVITY, slices=1, slice_index=0,
                       physics_identity=IDENTITY)


def test_fem_slices_carry_plan_zones(capabilities: CapabilityTable, monkeypatch: pytest.MonkeyPatch) -> None:
    """分片照分區切網格、逐區取阻抗；鑰匙存讀一圈不變；換一區的材料鑰匙就不同，舊分片不收。"""
    seen: Seen = []
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _recording(seen))
    item = _cut_zoned()
    shard = _shard(item, capabilities)
    zones = cast(dict[str, tuple[ZoneCell, ...]], seen[0]["zones"])
    rows = cast(dict[Wall, dict[str, object]], seen[0]["zone_impedances"])
    assert set(zones) == {"ceiling", "x0", "xL", "y0", "yL"}
    assert [cell.id for cell in zones["y0"]] == ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]
    assert zones["y0"][1] == ZoneCell("r0_c1", (0.43 * 6.0, 6.0), (0.0, 0.57 * 3.0))
    scene = item.scene.surface_zones_by_wall
    assert scene is not None
    expected = {cast(RectangleZone, cell).id: cast(ConstantImpedance, cell.material).impedance_pa_s_m for cell in scene["y0"]}
    n = len(shard.fem_key.frequency_hex)
    assert rows[Wall.Y0] == expected  # 固定阻抗整條軸同一個值，照長方體那一路交一個數
    assert set(cast(dict[str, object], seen[0]["layer_impedances"])) == {"back_left", "back_right"}
    assert fem_slices.FemKey.model_validate_json(shard.fem_key.model_dump_json()) == shard.fem_key
    energies = fem_slices.energies_from_shards([shard], scheme=item, capabilities=capabilities,
                                               directivity=DIRECTIVITY, physics_identity=IDENTITY)
    assert energies and all(values == (1.0,) * n for values in energies.values())
    document = _zoned_document()
    cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    cells["y0"][0]["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 420.0}
    changed = _cut_zoned(document)
    assert _shard(changed, capabilities).fem_key != shard.fem_key
    with pytest.raises(ValueError, match="鑰匙與方案不同"):
        fem_slices.energies_from_shards([shard], scheme=changed, capabilities=capabilities, directivity=DIRECTIVITY,
                                        physics_identity=IDENTITY)


def test_fem_key_needs_slanted_walls_beside_zoned_side_walls(capabilities: CapabilityTable,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """鑰匙讀回時核：側牆分了區，那一側切出來的斜牆要自己有阻抗（同方案門口）。"""
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _recording([]))
    key = _shard(_cut_zoned(), capabilities).fem_key.model_dump(mode="json")
    rows = key["corner_impedance_hex"]
    with pytest.raises(ValidationError, match="斜牆要自己有阻抗"):
        fem_slices.FemKey.model_validate(key | {"corner_impedance_hex": rows[:1]})


def test_zone_outside_the_plan_does_not_weigh_in_the_screen(capabilities: CapabilityTable) -> None:
    """反射篩檢：左牆最後一區（x 5.6–6.0）整塊在後左斜牆外面（左牆到 x 5.2 就轉成斜牆），把它換成很吸音的，
    篩檢每一對都不動：分了區的牆只照每一區真的在平面裡的面積加權（#1455；之前照外框整塊面積算）。"""
    def screen(impedance: float) -> dict[str, object]:
        document = _zoned_document()
        zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
        zones["y0"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, 3.0], "material": {
            "kind": "constant_impedance", "impedance_pa_s_m": value}}
            for name, u, value in (("in", [0.0, 5.6], 2000.0), ("out", [5.6, 6.0], impedance))]
        item = _cut_zoned(document)
        _, documents = checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
        inputs = next(iter(documents.values()))[1]
        result = build_reflection_screen(inputs, (125.0, 1000.0), materials_by_wall={})
        return {row.pair: row.round_trip_retained_energy for row in result.pairs}

    hard, soft = screen(2000.0), screen(420.0)
    assert "y" in hard and hard == soft


def test_screen_weighs_each_zone_by_its_area_inside_the_plan(capabilities: CapabilityTable) -> None:
    """手算：左牆分 a（x 0–2）、b（x 2–6）兩區，左牆到 x 5.2 就轉成後左斜牆，所以平面裡 a 是 2 × 3 = 6 m²、b 是 3.2 × 3 = 9.6 m²。
    左牆留下的能量＝(6·E_a + 9.6·E_b)／15.6，E_a、E_b 是整面左牆換成那一區材料時的值。

    抓（#1458 回頭審）：每區面積都當 1（或照外框整塊算），上面那一題照過。"""
    def left_face(zones: list[tuple[str, list[float], float]]) -> tuple[float, ...]:
        document = _zoned_document()
        cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
        cells["y0"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, 3.0], "material": {
            "kind": "constant_impedance", "impedance_pa_s_m": value}} for name, u, value in zones]
        _, documents = checked_scheme_inputs(_cut_zoned(document), capabilities=capabilities, directivity=DIRECTIVITY)
        inputs = next(iter(documents.values()))[1]
        screen = build_reflection_screen(inputs, (125.0, 1000.0), materials_by_wall={})
        row = next(item for item in screen.pairs if item.pair == "y")
        return row.face_retained_energy[row.faces.index("y0")]

    whole_a, whole_b = left_face([("w", [0.0, 6.0], 900.0)]), left_face([("w", [0.0, 6.0], 4000.0)])
    zoned = left_face([("a", [0.0, 2.0], 900.0), ("b", [2.0, 6.0], 4000.0)])
    assert whole_a != whole_b
    assert zoned == pytest.approx(tuple((6.0 * a + 9.6 * b) / 15.6 for a, b in zip(whole_a, whole_b, strict=True)),
                                  rel=1e-12)


def test_stage_two_takes_zones_on_a_plan_room(tmp_path: Path) -> None:
    """非長方形房間牆面上的矩形分區建得了第二階段搜尋目錄（分片的鑰匙帶分區）。"""
    store, _ = make_store(tmp_path / "work", scene_changes={"plan": _plan().model_dump(mode="json")})
    scene = store.project.scene.model_dump(mode="json")
    scene.pop("impedance_pa_s_per_m_by_wall")
    scene[NEW] = rectangle_scene(only_wall="ceiling")[NEW]
    zoned = Scheme.model_validate(store.project.model_dump(mode="json") | {"scene": scene})
    check_room_plan(zoned, store.settings.layout, stage_one=False)


def test_zone_edge_microns_from_a_wall_end_is_snapped_at_the_weld_distance() -> None:
    """左牆前端內推 1 cm、四角切 0.9 m：左牆端點落在 x≈0.8999984，寫在 0.9 的區界離它 1.6 µm。比網格焊接距離
    還窄的細條會被網格焊成重疊的面（#1455），房間殼照焊接距離貼齊：左牆只剩中間那一區，網格建得起來。"""
    room = Room(5.3, 4.1, 2.7)
    frame = PlanFrame("x0", room)
    depth, width = frame.depth_width()
    plan = PlanWalls(depth, width, SideWall(0.01, 0.0), SideWall(0.0, 0.0), (CornerCut(0.9, 0.9),) * 4)
    limits = PlanLimits(0.5, 1e-9)
    zones = {"y0": tuple(ZoneCell(name, u, (0.0, 2.7))
                         for name, u in (("a", (0.0, 0.9)), ("b", (0.9, 4.4)), ("c", (4.4, 5.3))))}
    weld = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    loose = {t.layer for t in zoned_room_shell(plan, 2.7, limits, frame, zones).shell}
    room_shell = zoned_room_shell(plan, 2.7, limits, frame, zones, snap_m=weld)
    assert {"left.a", "left.b"} <= loose
    assert {t.layer for t in room_shell.shell if t.layer.startswith("left")} == {"left.b"}
    mesh = generate_room_shell_mesh(room_shell, weld_m=weld, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
                                    elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=343.0,
                                    random_seed=FEM_MESH_RANDOM_SEED)
    assert "left.b" in mesh.layer_names  # 之前網格產生器在這裡報重疊的面停下


# ---- 貼材（#2167）：分區、斜牆局部貼片、布，與分片鑰匙；量測全部在同一支子行程 -------------------------------------

FABRIC_CASES = ("sheer_fabric_equals_bare_absorber", "fabric_over_absorber_and_cavity_matches_exact",
                "fabric_over_absorber_matches_exact", "fabric_over_cavity_matches_exact", "fabric_inside_and_behind_matches_exact",
                "sheer_fabric_on_a_slanted_patch_equals_bare_absorber", "slanted_patch_equals_carved_room")


@pytest.fixture(scope="module")
def lining(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    return _plan_lining_probe.measure(
        tmp_path_factory.mktemp("lining"), *FABRIC_CASES, "floor_and_ceiling_zones_stay_inside_their_own_edges",
        "scheme_points_near_linings", "slice_key_tells_linings_apart", "slice_key_carries_every_lining_number",
        "fabrics_from_nothing_to_solid_match_exact", "faint_fabric_among_other_fabrics_changes_nothing")


@pytest.mark.parametrize("name", FABRIC_CASES)
def test_fabric_and_partial_linings_match_an_independent_answer(lining: dict[str, dict[str, object]], name: str) -> None:
    """布是壓力跳躍面、後面的棉與空腔照舊是體積；斜牆局部圓孔板等於手工挖掉的房間。做法寫在 ``_plan_lining_probe`` 同名函式。"""
    assert "error" not in lining[name], lining[name]
    assert cast(float, lining[name]["relative"]) < 0.02, lining[name]
    _plan_lining_probe.assert_pointwise(lining[name])


def test_fabric_answers_hold_from_nothing_to_solid(lining: dict[str, dict[str, object]]) -> None:
    """布從近乎不存在到近乎實牆，都對得上解析解。"""
    found = lining["fabrics_from_nothing_to_solid_match_exact"]
    assert set(found) == {"1e-13", "1e-12", "1e-08", "PET_A", "PET_B", "1e+12"}, found
    for name, row in found.items():
        measured = cast(dict[str, float], row)
        assert measured["relative"] < 0.02, (name, found)
        _plan_lining_probe.assert_pointwise(measured)


def test_a_faint_fabric_among_other_fabrics_changes_nothing(lining: dict[str, dict[str, object]]) -> None:
    """極透明的布在好幾塊介質相接的線上、或只蓋一段斜牆：跟沒有那片布是同一張網格，沒有離散誤差可推，只准差捨入。
    相接線上的未知數取錯，只壞那幾格，差 3e-5 到 1%，用離散誤差的尺看不出來。"""
    found = lining["faint_fabric_among_other_fabrics_changes_nothing"]
    assert set(found) == {"corner", "slanted"}, found
    assert all(cast(dict[str, float], row)["pointwise"] < 1e-9 for row in found.values()), found


def test_floor_and_ceiling_zones_do_not_grow_into_the_next_zone(lining: dict[str, dict[str, object]]) -> None:
    """斜牆房的地板、天花分區：靠側牆的邊補縫，兩區之間的邊一公釐都不外推。"""
    found = lining["floor_and_ceiling_zones_stay_inside_their_own_edges"]
    assert "error" not in found, found
    assert len(found) == 6
    for name, pair in found.items():
        actual, expected = cast(list[float], pair)
        assert actual == pytest.approx(expected, rel=1e-6), name


def test_slice_key_carries_the_lining_volume(lining: dict[str, dict[str, object]]) -> None:
    """分片鑰匙帶貼材佔的體積（#2167）：厚度不同鑰匙不同；「棉貼在原牆外」與「棉就是原牆的一部分」前表面阻抗
    只差捨入、但只有前者佔房間體積，鑰匙也要不同。沒貼材的方案送給求解器的引數與鑰匙都沒有這一格。"""
    found = lining["slice_key_tells_linings_apart"]
    assert found == {"bare_has_no_lining": True, "solver_gets_linings": [False, True, True, True, False],
                     "ends": [[0.05], [0.10]], "round_trip": True, "thickness_differs": True,
                     "same_surface_impedance": True, "on_wall_differs_from_in_wall": True}


def test_slice_key_reads_back_every_number_and_sees_every_change(lining: dict[str, dict[str, object]]) -> None:
    """鑰匙讀回來的貼材跟原本要送給求解器的逐項逐位相同，含布的阻抗與位置；前表面阻抗不動、只改裡面任何一個數，鑰匙都要變。
    只看鑰匙自己來回一致，抓不到「寫進去的時候就寫錯」。"""
    found = lining["slice_key_carries_every_lining_number"]
    assert found == {"kinds": ["air", "fluid"], "same_numbers": True, "unchanged_keys": []}


def test_checked_schemes_agree_with_the_mesh_about_points_near_linings(lining: dict[str, dict[str, object]]) -> None:
    """整份方案過了前置驗證再走分片：地板分區外 1 公分的喇叭、座位要放行；剛好 1 公分的牆角縫裡、網格落在棉裡的那一點
    （驗證只量得到離牆 4 公釐，看不出貼材）要擋，點名是喇叭還是座位。"""
    found = lining["scheme_points_near_linings"]
    assert "error" not in found, found
    assert (found["floor speaker"], found["floor seat"]) == ("", "")
    assert "喇叭 left" in str(found["gap speaker"]) and "back" in str(found["gap speaker"])
    assert "座位" in str(found["gap seat"]) and "back" in str(found["gap seat"])
    for side in ("left", "right"):
        assert "喇叭 left" in str(found[f"mirror_{side} speaker"]) and "back" in str(found[f"mirror_{side} speaker"]), side
        assert "座位" in str(found[f"mirror_{side} seat"]) and "back" in str(found[f"mirror_{side} seat"]), side
