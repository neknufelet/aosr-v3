"""結果頁資料（views）：聲壓場跟主管線同一次求解、座位能量逐位相同；反射、聽位能量、聲壓場的形狀。"""
from __future__ import annotations

import base64
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import three_lane_report
from aosr.physics.fem_batch import solve_fem_energies_many
from aosr.physics.fem_helmholtz import FrequencyWallImpedances
from aosr.reporting import run_views_field, scheme_cli
from aosr.reporting.fem_slices import FemInputs
from aosr.reporting.run_views import REFLECTION_MAX_ORDER, REFLECTION_WINDOW_MS, RunViews
from aosr.reporting.run_views_field import FieldSolve, field_planes, listening_direction, solve_fem_with_field
from tests.engine import _fem_cli_cases as cli
from tests.engine import _fem_shared_cases as cases
from tests.engine import _zone_rom_case as zone_case
from tests.engine.test_scheme_pipeline import _many_fem
from tests.engine.test_three_lane_reports_batch import DENSITY, FEM_RECEIVERS, FEM_ROOM, FEM_SOURCES, SOUND_SPEED, WALLS


def _inputs(walls: FrequencyWallImpedances = WALLS) -> FemInputs:
    return FemInputs(room=FEM_ROOM, wall_impedances=walls, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED,
                     frequencies_hz=cases.FREQUENCIES, sources=FEM_SOURCES, receivers=FEM_RECEIVERS)


def _planes() -> tuple[run_views_field.FieldPlane, ...]:
    return field_planes(FEM_ROOM, tuple(FEM_SOURCES.values()), FEM_RECEIVERS["front"])


def test_field_solve_energies_equal_the_batch_solver_bit_for_bit() -> None:
    expected = solve_fem_energies_many(
        room=FEM_ROOM, candidates={"case": (FEM_SOURCES, FEM_RECEIVERS)}, wall_impedances=WALLS,
        frequencies_hz=cases.FREQUENCIES, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED)["case"]
    solved = solve_fem_with_field(_inputs(), _planes())
    assert solved.energies == expected
    points = sum(plane.nu * plane.nv for plane in solved.planes)
    assert {name: values.shape for name, values in solved.energy_by_speaker.items()} == {
        name: (len(cases.FREQUENCIES), points) for name in FEM_SOURCES}
    assert all(bool(np.isfinite(values).all()) and bool((values >= 0).all()) for values in solved.energy_by_speaker.values())


def test_zoned_field_solve_energies_equal_the_batch_solver_bit_for_bit() -> None:
    walls = {wall: (None if wall is Wall.X0 else value) for wall, value in WALLS.items()}
    zones = {Wall.X0: {"left": 900.0, "right": 5200.0}}
    partitions = {wall: tuple(cells) for wall, cells in zone_case.PARTITIONS.items()}
    expected = solve_fem_energies_many(
        room=FEM_ROOM, candidates={"case": (FEM_SOURCES, FEM_RECEIVERS)}, wall_impedances=walls,
        frequencies_hz=cases.FREQUENCIES, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED,
        partitions=partitions, zone_impedances=zones)["case"]
    inputs = dataclasses.replace(_inputs(walls), partitions=partitions, zone_impedances=zones)
    solved = solve_fem_with_field(inputs, _planes())
    assert solved.energies == expected


def test_planes_cover_the_room_and_the_listening_axis_passes_through_the_seat() -> None:
    room = Room(5.0, 4.0, 2.7)
    speakers = (Point(0.8, 1.2, 1.0), Point(0.8, 2.8, 1.0))
    seat = Point(3.2, 2.0, 1.1)
    planes = {plane.name: plane for plane in field_planes(room, speakers, seat)}
    assert set(planes) == {"ear_height", "listening_axis", "floor", "ceiling", "x0", "xL", "y0", "yL"}
    assert planes["ear_height"].origin[2] == seat.z
    axis = planes["listening_axis"]
    assert axis.origin == (0.0, 2.0, 0.0) and axis.u == (5.0, 0.0, 0.0) and axis.v == (0.0, 0.0, 2.7)
    for plane in planes.values():
        points = plane.points(room)
        assert points.shape == (plane.nu * plane.nv, 3)
        assert bool((points > 0).all()) and bool((points < np.asarray((5.0, 4.0, 2.7))).all())
    assert planes["ear_height"].nu == 35 and planes["floor"].nu == 21


def test_listening_direction_falls_back_to_the_baseline_normal() -> None:
    speakers = (Point(1.0, 1.0, 1.0), Point(1.0, 3.0, 1.0))
    assert listening_direction(speakers, Point(3.0, 2.0, 1.2)) == (1.0, 0.0)
    assert listening_direction(speakers, Point(1.0, 2.0, 1.2)) == (-1.0, 0.0)


def _fake_field(scheme: object, documents: Mapping[tuple[str, str], object]) -> FieldSolve:
    """主管線替身能量加一張可預測的場；這一題核接線，真解在上面兩題。"""
    planes = _planes()
    points = sum(plane.nu * plane.nv for plane in planes)
    energies = _many_fem(room=FEM_ROOM, sources=FEM_SOURCES, receivers=FEM_RECEIVERS, wall_impedances=WALLS,
                         frequencies_hz=cases.FREQUENCIES, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED)
    field = np.tile(np.linspace(1.0, 1e-4, points), (len(cases.FREQUENCIES), 1))
    return FieldSolve(energies=dict(energies), planes=planes, frequencies_hz=cases.FREQUENCIES,
                      energy_by_speaker={name: field for name in FEM_SOURCES})


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """先照常跑一份（不存結果頁資料），再帶 ``--views-out`` 跑一份；第二份不准再解有限元素（能量從聲壓場那一次注入）。"""
    paths, common = cli.prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(three_lane_report, "_solve_fem_energies", _many_fem)
    plain, with_views = tmp_path / "plain", tmp_path / "with"
    assert scheme_cli.main(cli.run_args(paths[0], common, plain)) == 0
    calls = cli.forbid_fem(monkeypatch)
    monkeypatch.setattr(run_views_field, "solve_scheme_fem_with_field", _fake_field)
    views = tmp_path / "views" / "run.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, with_views), "--views-out", str(views)]) == 0
    assert calls == []
    return plain, with_views


def test_views_do_not_change_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plain, with_views = (json.loads(path.read_text()) for path in _run(tmp_path, monkeypatch))
    plain.pop("timings")
    with_views.pop("timings")
    assert with_views == plain


def test_views_document_shapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, monkeypatch)
    views = RunViews.model_validate_json((tmp_path / "views" / "run.json").read_bytes())
    assert views.scheme_id == "trial" and views.primary_receiver_id == "front"
    pairs = {(item.speaker_id, item.receiver_id) for item in views.reflections.pairs}
    assert pairs == {(s, r) for s in FEM_SOURCES for r in FEM_RECEIVERS}
    for item in views.reflections.pairs:
        assert item.paths[0].order == 0 and item.paths[0].t_ms == 0.0 and item.paths[0].db == 0.0
        assert all(0.0 <= path.t_ms <= REFLECTION_WINDOW_MS and path.order <= REFLECTION_MAX_ORDER for path in item.paths)
        assert any(path.order == REFLECTION_MAX_ORDER for path in item.paths)
        for path in item.paths:
            assert len(path.points) == len(path.via) + 2 and len(path.via) == len(path.zones) <= path.order
            assert path.points[0] == tuple(round(v, 4) for v in FEM_SOURCES[item.speaker_id].as_tuple())
            assert path.points[-1] == tuple(round(v, 4) for v in FEM_RECEIVERS[item.receiver_id].as_tuple())
    energy = views.seat_energy
    assert len(energy.pairs) == 4 and all(len(pair.total_db) == len(energy.frequencies_hz) for pair in energy.pairs)
    field = views.low_frequency_field
    assert field is not None and field.frequencies_hz == cases.FREQUENCIES
    plane = field.planes[0]
    levels = np.frombuffer(base64.b64decode(field.speakers["left"].planes[plane.name]), dtype=np.uint8)
    assert levels.shape == (len(cases.FREQUENCIES) * plane.nu * plane.nv,)
    assert int(levels.min()) == 0 and int(levels.max()) <= 255


def test_views_without_own_fem_solve_have_no_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, common = cli.prepare(tmp_path, monkeypatch)
    parts = cli.parts(tmp_path, paths, common)
    calls = cli.forbid_fem(monkeypatch)
    monkeypatch.setattr(run_views_field, "solve_scheme_fem_with_field", lambda *a: pytest.fail("帶分片不得求解"))
    views_out = tmp_path / "views" / "run.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, tmp_path / "out", parts), "--views-out", str(views_out)]) == 0
    assert calls == []
    assert RunViews.model_validate_json(views_out.read_bytes()).low_frequency_field is None


def test_field_failure_falls_back_to_the_normal_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    paths, common = cli.prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(three_lane_report, "_solve_fem_energies", _many_fem)

    def broken(*args: object) -> FieldSolve:
        raise ValueError("取樣點落在網格外")

    monkeypatch.setattr(run_views_field, "solve_scheme_fem_with_field", broken)
    views_out = tmp_path / "views" / "run.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, tmp_path / "out"), "--views-out", str(views_out)]) == 0
    assert "低頻聲壓場沒算成" in capsys.readouterr().err
    assert RunViews.model_validate_json(views_out.read_bytes()).low_frequency_field is None


def test_views_route_serves_the_file_and_404s_for_old_runs(tmp_path: Path) -> None:
    """網頁入口原樣交出那一份；舊的計算沒有就 404（頁面講「這一跑沒有這份資料」），代號不合規 400。"""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from aosr.gui.result_views import result_views_routes, views_file
    client = TestClient(Starlette(routes=result_views_routes(tmp_path)))
    run_id = "a" * 32
    assert client.get(f"/api/results/{run_id}/views").status_code == 404
    views_file(tmp_path, run_id).parent.mkdir()
    views_file(tmp_path, run_id).write_text('{"schema_version": "aosr.run_views.v1"}', encoding="utf-8")
    found = client.get(f"/api/results/{run_id}/views")
    assert found.status_code == 200 and found.json() == {"schema_version": "aosr.run_views.v1"}
    assert client.get("/api/results/not-an-id/views").status_code == 400
