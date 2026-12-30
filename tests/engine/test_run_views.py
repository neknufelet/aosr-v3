"""結果頁資料（views）：聲壓場跟主管線同一次求解、座位能量逐位相同；反射、聽位能量、聲壓場的形狀。"""
from __future__ import annotations

import base64
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
from aosr.physics import three_lane_report
from aosr.physics.fem_batch import solve_fem_energies_many
from aosr.physics.fem_helmholtz import FrequencyWallImpedances, assemble_p2_operators
from aosr.reporting import run_views, run_views_field, scheme_cli
from aosr.reporting.fem_slices import FemInputs
from aosr.reporting.run_views import REFLECTION_MAX_ORDER, REFLECTION_WINDOW_MS, RunViews
from aosr.reporting.run_views_field import FieldSolve, field_planes, listening_direction, solve_fem_with_field
from tests.engine import _fem_cli_cases as cli
from tests.engine import _fem_shared_cases as cases
from tests.engine import _small_room_cases as zone_case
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


def test_a_frequency_without_any_sound_is_stored_as_the_darkest_level() -> None:
    """抓：某一頻整張場都是 0 時，參考值也是 0，兩邊墊同一個極小值就存成最亮那一級。有聲音的那一頻照原本的公式，一格不變；
    離喇叭夠遠的點全是 0、只有喇叭旁邊有聲音時，也只有是 0 的點記最暗。"""
    planes = _planes()
    points = np.concatenate([plane.points(FEM_ROOM) for plane in planes])
    name, source = next(iter(FEM_SOURCES.items()))
    far = np.linalg.norm(points - np.asarray(source.as_tuple()), axis=1) > run_views.NEAR_SOURCE_M
    loud = np.linspace(1.0, 1e-9, len(points))
    loud[::7] = 0.0
    near = np.where(far, 0.0, 1e-3)
    assert 0 < int(far.sum()) < len(points)
    stored = run_views._field(FieldSolve(energies={}, planes=planes, frequencies_hz=(40.0, 50.0, 63.0),
                                         energy_by_speaker={name: np.array([loud, np.zeros(len(points)), near])}), FEM_ROOM, FEM_SOURCES)
    levels = np.concatenate([np.frombuffer(base64.b64decode(stored.speakers[name].planes[plane.name]), dtype=np.uint8).reshape(3, -1)
                             for plane in planes], axis=1)
    relative = 10.0 * np.log10(np.maximum(loud, 1e-30) / loud[far].max())
    assert levels[0].tolist() == np.clip(np.rint(-relative / run_views.FIELD_STEP_DB), 0, run_views.FIELD_LEVELS).tolist()
    assert levels[1].tolist() == [run_views.FIELD_LEVELS] * len(points)
    assert levels[2].tolist() == np.where(far, run_views.FIELD_LEVELS, 0).tolist()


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


@pytest.mark.parametrize("error", [ValueError("取樣點落在網格外"), MemoryError()])
def test_field_failure_falls_back_to_the_normal_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str], error: Exception) -> None:
    """聲壓場那一段出錯（含記憶體不夠）不擋這一跑：主管線照常自己解有限元素、照常存結果，結果頁少聲壓場那一張。"""
    paths, common = cli.prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(three_lane_report, "_solve_fem_energies", _many_fem)

    def broken(*args: object) -> FieldSolve:
        raise error

    monkeypatch.setattr(run_views_field, "solve_scheme_fem_with_field", broken)
    views_out = tmp_path / "views" / "run.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, tmp_path / "out"), "--views-out", str(views_out)]) == 0
    assert "低頻聲壓場沒算成" in capsys.readouterr().err
    assert RunViews.model_validate_json(views_out.read_bytes()).low_frequency_field is None
    assert (tmp_path / "out").is_file()


def test_batched_field_probes_equal_one_shot_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """取樣點分批找元素（省記憶體）疊出來的取值矩陣，跟全部一次找一樣：交界上的點可能分到相鄰元素，只差浮點捨入。"""
    mesh = generate_shoebox_mesh(
        FEM_ROOM, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ, elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
        sound_speed_m_s=SOUND_SPEED, random_seed=FEM_MESH_RANDOM_SEED)
    operators = assemble_p2_operators(mesh)
    points = np.concatenate([plane.points(FEM_ROOM) for plane in _planes()])
    monkeypatch.setattr(run_views_field, "PROBE_BATCH_POINTS", 50)
    batched = run_views_field._probe_matrix(operators, points)
    whole = csr_matrix(operators.basis.probes(np.ascontiguousarray(points.T)))
    assert len(points) > 50 and batched.shape == whole.shape
    np.testing.assert_allclose(batched.toarray(), whole.toarray(), rtol=0.0, atol=1e-12)


def test_views_trouble_never_costs_the_main_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    """結果頁資料清不掉舊檔（上一層是一般檔）、或組的時候記憶體不夠，都只講原因；主結果照存、命令回 0。"""
    paths, common = cli.prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(three_lane_report, "_solve_fem_energies", _many_fem)
    monkeypatch.setattr(run_views_field, "solve_scheme_fem_with_field", _fake_field)
    blocker = tmp_path / "plain-file"
    blocker.write_text("", encoding="utf-8")
    first = tmp_path / "first.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, first), "--views-out", str(blocker / "views.json")]) == 0
    assert first.is_file() and "舊的結果頁資料清不掉" in capsys.readouterr().err

    def no_memory(*args: object) -> RunViews:
        raise MemoryError

    from aosr.reporting import run_views
    monkeypatch.setattr(run_views, "build_views", no_memory)
    second, views = tmp_path / "second.json", tmp_path / "views.json"
    assert scheme_cli.main([*cli.run_args(paths[0], common, second), "--views-out", str(views)]) == 0
    assert second.is_file() and not views.exists() and "結果頁資料沒存成" in capsys.readouterr().err


def test_views_out_must_not_be_the_result_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一個檔會被結果頁資料蓋掉主結果，命令還回 0；開算前就拒收。"""
    paths, common = cli.prepare(tmp_path, monkeypatch)
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as stopped:
        scheme_cli.main([*cli.run_args(paths[0], common, out), "--views-out", str(out)])
    assert stopped.value.code == 2 and not out.exists()


def test_only_the_scheme_run_manager_passes_views_out(tmp_path: Path) -> None:
    """模態、自訂房間低頻與高頻的入口不收 ``--views-out``；只有開了 ``save_views`` 的那條（方案一般計算）才帶。"""
    import sys
    import time

    from aosr.gui.jobs import JobManager
    echo = "import json, sys; from pathlib import Path; Path(sys.argv[sys.argv.index('--out') + 1]).write_text(json.dumps(sys.argv))"
    for save in (False, True):
        jobs = JobManager(tmp_path / str(save), (sys.executable, "-c", echo), "a" * 40, tmp_path / "capabilities.toml",
                          save_views=save)
        run_id = str(jobs.start_snapshot("{}", "trial")["run_id"])
        deadline = time.monotonic() + 60
        while jobs.get(run_id)["status"] == "running":
            assert time.monotonic() < deadline, "假計算程式一分鐘內沒結束"
            time.sleep(0.05)
        argv = json.loads((tmp_path / str(save) / "results" / f"{run_id}.json").read_text(encoding="utf-8"))
        assert ("--views-out" in argv) is save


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
