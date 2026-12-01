"""結果頁資料收非長方形房間（#1450）：反射照房間殼算、存地板輪廓；沒推沒切的平面跟長方體逐條對得上。

有限元素一律注入同一份能量（同 :mod:`tests.engine.test_stage_two_plan_room`），這裡驗的是反射路徑與輪廓，不是網格。
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable
from aosr.physics import three_lane_report_plan
from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.physics.three_lane_report_plan import PlanRoom, report_wall_name
from aosr.reporting import run_views, run_views_plan, scheme_cli
from aosr.reporting.result import SchemeResult
from aosr.reporting.run_views import REFLECTION_WINDOW_MS, ReflectionPath, RunViews, build_views
from aosr.reporting.run_views_field import FieldSolve
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _views(result: SchemeResult, capabilities: CapabilityTable, field: FieldSolve | None = None) -> RunViews:
    _, documents = checked_scheme_inputs(result.scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    return build_views(result, {key: inputs for key, (_document, inputs) in documents.items()}, field)


@pytest.fixture(scope="module")
def cut_scheme() -> Scheme:
    return _with_plan(_scheme("wall-1"), _plan(back_left=BACK_CUT, back_right=BACK_CUT))


@pytest.fixture(scope="module")
def box_flat_cut(capabilities: CapabilityTable, cut_scheme: Scheme) -> Iterator[tuple[RunViews, RunViews, RunViews]]:
    base = _scheme("wall-1")
    box, flat, cut = (_views(_run(item, capabilities), capabilities)
                      for item in (base, _with_plan(base, _plan()), cut_scheme))
    yield box, flat, cut


def _by_route(paths: tuple[ReflectionPath, ...]) -> dict[tuple[int, tuple[str, ...]], ReflectionPath]:
    return {(path.order, path.via): path for path in paths}


def _path_length_matches_its_delay(item: RunViews) -> None:
    """折線照聲音走的次序（喇叭、每一個反彈點、座位）：總長換成時間正好是直達加 ``t_ms``；次序顛倒總長就不對。"""
    for pair in item.reflections.pairs:
        line = np.asarray(pair.paths[0].points)
        speed = float(np.linalg.norm(line[-1] - line[0])) / pair.direct_ms
        for path in pair.paths:
            length = float(np.sum(np.linalg.norm(np.diff(np.asarray(path.points), axis=0), axis=1)))
            assert math.isclose(length / speed, pair.direct_ms + path.t_ms, abs_tol=2e-3), path.via


def test_flat_plan_reflections_match_the_box(box_flat_cut: tuple[RunViews, RunViews, RunViews]) -> None:
    """沒推沒切的平面：每一對同一組路徑（階數、牆名），反彈點、到達時間、大小都跟長方體那一路一樣。"""
    box, flat, _ = box_flat_cut
    assert box.outline is None and "outline" not in box.model_dump()
    assert flat.outline is not None and [wall.wall for wall in flat.outline] == ["y0", "xL", "yL", "x0"]
    assert flat.room_m == box.room_m
    _path_length_matches_its_delay(box)
    _path_length_matches_its_delay(flat)
    for pair_box, pair_flat in zip(box.reflections.pairs, flat.reflections.pairs, strict=True):
        routes_box, routes_flat = _by_route(pair_box.paths), _by_route(pair_flat.paths)
        assert routes_box.keys() == routes_flat.keys() and len(routes_box) == len(pair_box.paths)
        for key, path in routes_box.items():
            other = routes_flat[key]
            assert np.allclose(path.points, other.points, rtol=0.0, atol=2e-4), key
            assert math.isclose(path.t_ms, other.t_ms, abs_tol=2e-3) and math.isclose(path.db, other.db, abs_tol=0.02), key
            assert other.zones == tuple(tuple((wall, None) for wall in via.split("+")) for via in other.via)


def test_cut_room_paths_bounce_on_the_cut_walls(box_flat_cut: tuple[RunViews, RunViews, RunViews],
                                                cut_scheme: Scheme) -> None:
    """後兩角各切 0.8 m：輪廓六段（斜牆用角名），20 ms 內有打到斜牆的路徑，每一個反彈點都落在它寫的那面牆上。"""
    _, _, cut = box_flat_cut
    assert cut.outline is not None
    assert [wall.wall for wall in cut.outline] == ["y0", "back_left", "xL", "back_right", "yL", "x0"]
    plan = cut_scheme.scene.plan
    assert plan is not None
    room = PlanRoom.of(plan, cut_scheme.scene.room_m)
    walls = {report_wall_name(room, edge.wall): edge for edge in room.plan.edges(room.limits)}
    seen = set()
    for pair in cut.reflections.pairs:
        assert pair.paths[0].order == 0 and all(path.t_ms <= REFLECTION_WINDOW_MS for path in pair.paths)
        for path in pair.paths:
            for via, point in zip(path.via, path.points[1:-1], strict=True):
                seen.update(via.split("+"))
                for wall in via.split("+"):
                    if wall in ("floor", "ceiling"):
                        assert math.isclose(point[2], 0.0 if wall == "floor" else room.height_m, abs_tol=2e-4)
                    else:
                        edge = walls[wall]
                        start, end = room.frame.to_room(edge.start), room.frame.to_room(edge.end)
                        cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])
                        assert abs(cross) / edge.length_m() < 3e-4, (wall, point)
    assert {"back_left", "back_right"} & seen
    _path_length_matches_its_delay(cut)


def test_plan_room_views_refuse_a_box_field(box_flat_cut: tuple[RunViews, RunViews, RunViews],
                                            capabilities: CapabilityTable, cut_scheme: Scheme) -> None:
    """聲壓切面還照外框取點：非長方形房間帶聲壓場直接擋，不畫一張牆外也有聲壓的圖。"""
    field = FieldSolve(energies={}, planes=(), frequencies_hz=(), energy_by_speaker={})
    with pytest.raises(ValueError, match="非長方形"):
        _views(_run(cut_scheme, capabilities), capabilities, field)


def test_scheme_run_saves_plan_views_without_a_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     cut_scheme: Scheme) -> None:
    """單一方案那一跑帶 ``--views-out``：切角房間照樣存結果頁資料（有輪廓、沒有聲壓場），有限元素照主管線那一路解一次。"""
    calls: list[str] = []

    def fake_plan_fem(*, candidates: dict[str, tuple[dict[str, object], dict[str, object]]],
                      frequencies_hz: tuple[float, ...], **_: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        calls.append("plan")
        return {name: {(s, r): (1e-3,) * len(frequencies_hz) for s in sources for r in receivers}
                for name, (sources, receivers) in candidates.items()}

    monkeypatch.setattr(three_lane_report_plan, "solve_plan_fem_energies_many", fake_plan_fem)
    scheme_path, out, views_path = tmp_path / "scheme.json", tmp_path / "out.json", tmp_path / "views.json"
    scheme_path.write_text(cut_scheme.model_dump_json(), encoding="utf-8")
    assert scheme_cli.main(["run", str(scheme_path), "--out", str(out), "--run-date", "2026-11-30",
                            "--capabilities", str(config_path("capabilities.toml")), "--engine-commit", "0" * 40,
                            "--views-out", str(views_path)]) == 0
    assert calls == ["plan"]
    views = RunViews.model_validate_json(views_path.read_bytes())
    assert views.low_frequency_field is None and views.outline is not None and len(views.outline) == 6


def test_bounces_that_do_not_line_up_with_the_path_table_are_refused(
        capabilities: CapabilityTable, cut_scheme: Scheme, monkeypatch: pytest.MonkeyPatch) -> None:
    """反彈點與路徑表只靠列號接起來：次序一錯（這裡把牆面列倒過來）就擋下，不把甲路徑的點配上乙路徑的能量。"""
    result = _run(cut_scheme, capabilities)
    real = run_views_plan.plan_path_bounces
    monkeypatch.setattr(run_views, "plan_path_bounces", lambda **kwargs: (real(**kwargs)[0], *real(**kwargs)[:0:-1]))
    with pytest.raises(ValueError, match="對不上"):
        _views(result, capabilities)
