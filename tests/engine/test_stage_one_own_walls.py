"""第一階段用這間房自己的牆（老闆 12-04 拍板，取代 11-30 的六面同一個阻抗）。

抓四件事：開跑那一份照 01 那一列的初始材質（03 貼的拿掉、門窗留著）；房型搜尋換房間尺寸時門窗大小不變、
空出來的地方補回初始材質；牆面假設的身分不隨房型與門窗位置變、換了材料就變；舊的六面同一個阻抗結果照舊讀得回來。
答案照考卷自己寫的方案算，不拿受測那一支的中間值。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from aosr.geometry.shoebox import Room
from aosr.gui.room_search import stage_one_snapshot
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.physics.report_surfaces import RectangleZone, WholeWallZone
from aosr.physics.zone_fill import Box, fill_wall
from aosr.reporting.scheme import Scene, Scheme
from aosr.reporting.stage_one_result import check_stage_one_prerequisites, uniform_walls
from aosr.reporting.stage_one_walls import OWN_WALLS_TEXT, own_walls_key, refit_problem, refit_walls
from aosr.search.layout import project_in
from aosr.search.stage_one_trial import real_walls_scheme
from tests.engine._zone_result_cases import mounted
from tests.engine.test_gui_room_search import NAME, RANGE, _jobs, ready_project
from tests.engine.test_gui_gradient_jobs import FakeLauncher

BASE = ConstantImpedance(impedance_pa_s_m=4000.0)
CEILING = ConstantImpedance(impedance_pa_s_m=2500.0)
DOOR: dict[str, object] = {"area": "rectangle", "id": "door", "u_m": [4.5, 5.4], "v_m": [0.0, 2.1]}
PANEL: dict[str, object] = {"area": "rectangle", "id": "panel", "u_m": [1.0, 2.0], "v_m": [1.0, 2.0]}


def _door_material() -> dict[str, object]:
    entry = next(item for item in builtin_entries() if item.id == "door_wood_solid")
    material = fixed_surface(entry)
    assert material is not None
    return material.model_dump(mode="json")


def _cells(boxes: list[tuple[str, tuple[float, float], tuple[float, float]]], material: dict[str, object]) -> list[dict[str, object]]:
    return [{"area": "rectangle", "id": name, "u_m": list(u), "v_m": list(v), "material": material} for name, u, v in boxes]


def zoned_project() -> Scheme:
    """6×4×3 的房間：前牆 y0（6×3）有一扇門（右端 4.5–5.4 m、落地）和 03 貼上去的一塊板，其餘照手切補滿；
    天花整面貼了一層；其他面整面初始材質。"""
    project = ready_project()
    base = BASE.model_dump(mode="json")
    panel = mounted(BASE).model_dump(mode="json")
    walls: dict[str, list[dict[str, object]]] = {
        wall: [{"area": "whole_wall", "material": base}] for wall in ("floor", "x0", "xL", "yL")}
    walls["ceiling"] = [{"area": "whole_wall", "material": mounted(CEILING).model_dump(mode="json")}]
    walls["y0"] = [DOOR | {"material": _door_material()}, PANEL | {"material": panel},
                   *_cells([("auto1", (0.0, 1.0), (0.0, 3.0)), ("auto2", (1.0, 2.0), (0.0, 1.0)),
                            ("auto3", (1.0, 2.0), (2.0, 3.0)), ("auto4", (2.0, 4.5), (0.0, 3.0)),
                            ("auto5", (4.5, 5.4), (2.1, 3.0)), ("auto6", (5.4, 6.0), (0.0, 3.0))], base)]
    document = project.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    document["scene"]["surface_zones_by_wall"] = walls
    return Scheme.model_validate(document)


def _area(zones: tuple[object, ...]) -> float:
    return sum((zone.u_m[1] - zone.u_m[0]) * (zone.v_m[1] - zone.v_m[0]) for zone in zones if isinstance(zone, RectangleZone))


def test_snapshot_keeps_the_door_and_takes_off_what_was_stuck_on() -> None:
    snapshot = stage_one_snapshot(zoned_project(), library=builtin_entries())
    zones = snapshot.scene.surface_zones_by_wall
    assert zones is not None
    front = zones["y0"]
    door = [zone for zone in front if isinstance(zone, RectangleZone) and zone.id == "door"]
    assert len(door) == 1 and door[0].u_m == (4.5, 5.4) and door[0].v_m == (0.0, 2.1)
    assert door[0].material.model_dump(mode="json") == _door_material()
    rest = [zone for zone in front if zone not in door]
    assert rest and all(zone.material == BASE for zone in rest)  # 板拿掉了，門以外都是初始材質
    assert _area(front) == pytest.approx(6.0 * 3.0, rel=1e-12)
    assert zones["ceiling"] == (WholeWallZone(area="whole_wall", material=CEILING),)  # 貼上去的那一層拆掉
    check_stage_one_prerequisites(snapshot)
    assert refit_problem(snapshot) is None
    assert not uniform_walls(snapshot)


def test_a_bigger_room_keeps_the_door_size_and_fills_the_rest_with_the_initial_material() -> None:
    snapshot = stage_one_snapshot(zoned_project(), library=builtin_entries())
    room = snapshot.scene.room_m
    for bigger in (Room(Lx=7.0, Ly=room.Ly, Lz=3.4), Room(Lx=5.2, Ly=room.Ly, Lz=2.6)):
        moved, short = refit_walls(project_in(snapshot, bigger), snapshot, plan_searched=False)
        assert short == 0.0
        checked = Scheme.model_validate(moved.model_dump(mode="json"))  # 整份驗得過（分區蓋滿新牆面、不重疊）
        zones = checked.scene.surface_zones_by_wall
        assert zones is not None
        door = next(zone for zone in zones["y0"] if isinstance(zone, RectangleZone) and zone.id == "door")
        # 門原本不貼右端（離右端 0.6 m）：起點不動，放不下才往回推；大小不變、照樣落地。
        assert door.u_m[1] - door.u_m[0] == pytest.approx(0.9, abs=1e-12) and door.v_m == (0.0, 2.1)
        assert door.u_m[0] == min(4.5, bigger.Lx - 0.9)
        assert all(zone.material == BASE for zone in zones["y0"] if zone is not door)
        assert _area(zones["y0"]) == pytest.approx(bigger.Lx * bigger.Lz, rel=1e-12)
        assert own_walls_key(checked) == own_walls_key(snapshot)  # 房型與門窗位置不改牆面假設


def _with_openings(openings: list[tuple[str, tuple[float, float], tuple[float, float]]]) -> Scheme:
    """前牆 y0（6×3）只放這幾個門窗（實心木門的材料），其餘照補滿；交回開跑那一份快照。"""
    document = zoned_project().model_dump(mode="json")
    boxes = [Box(name, u, v) for name, u, v in openings]
    filled = fill_wall("y0", 6.0, 3.0, boxes, min_side_m=0.0)
    document["scene"]["surface_zones_by_wall"]["y0"] = [
        *_cells(openings, _door_material()),
        *_cells([(box.id, box.u_m, box.v_m) for box in filled.zones if box.id in filled.filled_ids], BASE.model_dump(mode="json"))]
    return stage_one_snapshot(Scheme.model_validate(document), library=builtin_entries())


@pytest.mark.parametrize("openings", [
    [("door", (4.9, 6.0), (0.0, 2.1))],                                   # 貼右端、1.1 m 寬（推回去的起點算不回原值）
    [("window", (0.5, 2.0), (1.7, 3.0))],                                 # 貼天花
    [("door", (3.0, 3.9), (0.0, 2.1)), ("window", (3.9, 5.2), (0.9, 2.3))],  # 門窗相鄰：推窗要連門一起推
    [("low", (1.0, 2.0), (0.9, 1.5)), ("tall", (3.0, 4.0), (0.9, 3.0))],   # 同一條窗台、一個頂到天花（審查 N1）
], ids=["far-edge", "ceiling", "adjacent", "shared-sill"])
def test_openings_keep_their_size_in_every_room_or_the_room_is_illegal(openings: list[tuple[str, tuple[float, float],
                                                                                          tuple[float, float]]]) -> None:
    """抓（審查 H1、M1）：浮點推移在牆邊留下一條近乎零寬的縫（網格拒收、整場停）；相鄰門窗被整面等比縮小。
    每一間不是放得下（門窗大小不變、照樣落地或貼頂、沒有細縫、網格切得出來、牆面身分不變），就是報放不下的量。"""
    from aosr.physics.report_surfaces import mesh_partitions
    from aosr.geometry.shoebox_mesh import prepared_partitions
    snapshot = _with_openings(openings)
    sizes = {name: (u[1] - u[0], v[1] - v[0]) for name, u, v in openings}
    generator = random.Random(1204)
    fitted = 0
    for _ in range(300):
        # 三分之一的房間只換寬、高度不變（只動一個方向時，沒動的那個方向一個浮點單位都不准變）。
        room = Room(Lx=generator.uniform(2.0, 9.0), Ly=4.0, Lz=3.0 if generator.random() < 1 / 3 else generator.uniform(1.9, 3.6))
        moved, short = refit_walls(project_in(snapshot, room), snapshot, plan_searched=False)
        need_u = sum(size[0] for size in sizes.values()) if len(openings) > 1 else max(size[0] for size in sizes.values())
        if short > 0:
            assert room.Lx < need_u + 1e-9 or room.Lz < max(size[1] for size in sizes.values()) + 1e-9
            continue
        fitted += 1
        scene = Scene.model_validate(moved.scene.model_dump(mode="json"))  # 只驗牆面（小房間裡座位本來就可能出界，由搜尋另判）
        zones = (scene.surface_zones_by_wall or {})["y0"]
        for zone in zones:
            assert isinstance(zone, RectangleZone)
            assert min(zone.u_m[1] - zone.u_m[0], zone.v_m[1] - zone.v_m[0]) > 1e-6, (room, zone)
            if zone.id in sizes:
                assert zone.u_m[1] - zone.u_m[0] == pytest.approx(sizes[zone.id][0], abs=1e-9)
                assert zone.v_m[1] - zone.v_m[0] == pytest.approx(sizes[zone.id][1], abs=1e-9)
                if room.Lz == 3.0:
                    assert zone.v_m == dict((name, v) for name, _, v in openings)[zone.id]
        prepared_partitions(room, mesh_partitions(room, scene.surface_zones_by_wall or {}))
        assert own_walls_key(moved.model_copy(update={"scene": scene})) == own_walls_key(snapshot)
    assert fitted > 100


def test_a_room_too_small_for_the_door_reports_how_much_is_missing() -> None:
    snapshot = stage_one_snapshot(zoned_project(), library=builtin_entries())
    _, short = refit_walls(project_in(snapshot, Room(Lx=6.0, Ly=4.0, Lz=2.0)), snapshot, plan_searched=False)
    assert short == pytest.approx(0.1, abs=1e-12)  # 門高 2.1 m，房間只有 2.0 m


def test_the_wall_assumption_changes_with_door_size_or_wall() -> None:
    one = _with_openings([("door", (3.0, 3.9), (0.0, 2.1))])
    wider = _with_openings([("door", (3.0, 4.0), (0.0, 2.1))])
    assert own_walls_key(wider) != own_walls_key(one)
    document = one.model_dump(mode="json")
    zones = document["scene"]["surface_zones_by_wall"]
    zones["yL"], zones["y0"] = zones["y0"], zones["yL"]  # 同一扇門換到對面牆
    assert own_walls_key(Scheme.model_validate(document)) != own_walls_key(one)


def test_walls_that_cannot_be_refit_are_named_before_the_search_starts() -> None:
    snapshot = _with_openings([("door", (3.0, 3.9), (0.0, 2.1))])
    document = snapshot.model_dump(mode="json")
    fills = [zone for zone in document["scene"]["surface_zones_by_wall"]["y0"] if zone["id"].startswith("auto")]
    fills[0]["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 1234.0}
    assert "補滿的幾塊材料不一樣" in (refit_problem(Scheme.model_validate(document)) or "")
    document = snapshot.model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["y0"] = _cells([("door", (0.0, 6.0), (0.0, 3.0))], _door_material())
    assert "整面都是門窗" in (refit_problem(Scheme.model_validate(document)) or "")


def test_an_opening_named_like_a_fill_zone_gets_a_free_name() -> None:
    snapshot = _with_openings([("auto7", (3.0, 3.9), (0.0, 2.1)), ("opening1", (0.5, 1.5), (1.0, 2.0))])
    names = {zone.id for zone in (snapshot.scene.surface_zones_by_wall or {})["y0"] if isinstance(zone, RectangleZone)
             and zone.material.model_dump(mode="json") == _door_material()}
    assert names == {"opening1", "opening2"}


def test_the_wall_assumption_changes_when_a_material_changes() -> None:
    snapshot = stage_one_snapshot(zoned_project(), library=builtin_entries())
    document = snapshot.model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["floor"][0]["material"]["impedance_pa_s_m"] = 4100.0
    assert own_walls_key(Scheme.model_validate(document)) != own_walls_key(snapshot)


def test_room_search_launches_with_the_rooms_own_walls(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, zoned_project())
    view = jobs.room_search(NAME, {"room_range": RANGE})
    snapshot = Scheme.model_validate_json((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert snapshot.scene.surface_zones_by_wall == stage_one_snapshot(zoned_project(), library=builtin_entries()).scene.surface_zones_by_wall
    stored = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    assert any(zone["id"] == "panel" for zone in stored["scene"]["surface_zones_by_wall"]["y0"])  # 存著的方案不動
    assert len(launcher.launched) == 1


def test_old_uniform_results_keep_their_old_wall_sentence() -> None:
    """舊的六面同一個阻抗（11-30 到 12-04 搜出來的）讀回時牆面那一句照舊，不改判成「自己的牆」。"""
    from aosr.reporting.stage_one_result import wall_assumption_text
    project = stage_one_snapshot(ready_project())
    assert uniform_walls(project)
    assert wall_assumption_text(project) != OWN_WALLS_TEXT and "ρc" in wall_assumption_text(project)
    assert wall_assumption_text(stage_one_snapshot(zoned_project(), library=builtin_entries())) == OWN_WALLS_TEXT


def test_a_room_search_moves_the_door_with_every_room_and_keeps_every_trial_comparable(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """每一題換一間房：門大小不變、照樣落地，其餘補回初始材質；每一題的牆面假設都一樣，沒有一題被判成不能比。"""
    from collections.abc import Iterator, Mapping, Sequence

    from aosr.config.paths import config_path
    from aosr.geometry.shoebox import Point, Wall
    from aosr.search import ledger
    from aosr.search.run import CandidateJob
    from aosr.search.stage_one_run import start_stage_one_search
    from aosr.search.stage_one_worker import StageOneComputed
    from tests.engine import _search_stage_one_cases as search, _stage_one_cases as stage
    from tests.engine._search_room_loop_cases import layout_for

    original = stage.scheme()
    walls = original.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    base = {"kind": "constant_impedance", "impedance_pa_s_m": next(iter(walls.values()))}
    room = original.scene.room_m
    document = original.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    zones: dict[str, list[dict[str, object]]] = {wall: [{"area": "whole_wall", "material": base}] for wall in walls}
    # 門用固定阻抗：同程式考卷的 JAX 沒開雙精度，實測表要冷子行程才算得了（conftest 說明）；門窗怎麼認由上面幾題守。
    door = {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}
    zones["y0"] = [{"area": "rectangle", "id": "door", "u_m": [1.0, 1.9], "v_m": [0.0, 2.1], "material": door},
                   *_cells([("auto1", (0.0, 1.0), (0.0, room.Lz)), ("auto2", (1.0, 1.9), (2.1, room.Lz)),
                            ("auto3", (1.9, room.Lx), (0.0, room.Lz))], base)]
    document["scene"]["surface_zones_by_wall"] = zones
    own = Scheme.model_validate(document)
    monkeypatch.setattr(stage, "scheme", lambda: own)
    placed = search.placed_slices
    zoned: list[bool] = []

    def zoned_slices(*, room: Room, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
                     wall_impedances: Mapping[Wall, float], frequencies_hz: tuple[float, ...], density_kg_m3: float,
                     sound_speed_m_s: float, frequency_indices: Sequence[int], partitions: object = None,
                     zone_impedances: object = None) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        zoned.append(bool(partitions and zone_impedances))
        return placed(room=room, candidates=candidates, wall_impedances=wall_impedances, frequencies_hz=frequencies_hz,
                      density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, frequency_indices=frequency_indices)
    monkeypatch.setattr(search, "placed_slices", zoned_slices)
    store = search.make_store(tmp_path, layout=layout_for())
    fake = search.FakeCompute(store, monkeypatch)
    status = start_stage_one_search(store, compute=fake, probe=lambda: store.identity,
                                    registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
                                    engine_version=store.identity.program_fingerprint)
    assert zoned and not any(zoned)  # 搜尋送算的是統一空殼（#1966）；使用者自己的牆要看換回來的那一份
    rooms = set()
    for number in fake.calls:
        real = real_walls_scheme(store, number)
        cells = (real.scene.surface_zones_by_wall or {})["y0"]
        shown = next(zone for zone in cells if isinstance(zone, RectangleZone) and zone.id == "door")
        assert shown.u_m[1] - shown.u_m[0] == pytest.approx(0.9, abs=1e-12) and shown.v_m == (0.0, 2.1)
        assert all(zone.material.model_dump(mode="json") == base for zone in cells if zone is not shown)
        rooms.add(real.scene.room_m)
    zoned.clear()
    stage.shards(monkeypatch, real, solver=zoned_slices)
    assert zoned and all(zoned)  # 門那一塊真的照分區進有限元素，不是整面平均
    assert status.state == "budget_exhausted" and len(rooms) > 1
    rows = ledger.read_for(store).rows
    assert any(row.outcome == "scored" for row in rows) and not any(row.outcome == "excluded" for row in rows)
