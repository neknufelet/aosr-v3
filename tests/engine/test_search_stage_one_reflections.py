"""決賽早反射提醒單的接線（#1991）：門窗只收真的門窗、存檔綁幾何、算不出來寫原因，絕不影響入選。

提醒單本身的幾何由 ``test_early_reflection_advisory.py`` 考；這裡只考餵進去的門窗對不對、存的讀的是不是那一份。房間與材料是編的。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from aosr.geometry.shoebox import Point
from aosr.materials.construction_models import Assembly
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.physics.zone_fill import Box, fill_wall
from aosr.reporting.early_reflection_advisory import early_reflection_advisory, scheme_openings
from aosr.reporting.scheme import Scheme
from aosr.search.stage_one_reflections_record import ReflectionDigest
from aosr.search.stage_one_shortlist import stage_one_shortlist
from aosr.search.stage_one_trial import real_walls_scheme
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._stage_one_refine_cases import pool, snapshot
from tests.engine.test_search_stage_one_nearby import layout, placed
from tests.engine.test_search_stage_one_refine import refine

ROWS = [(3, 1., 5., .5), (4, 2., 5., .5), (6, 3., 5., .5)]
Vec2 = tuple[float, float]
BASE: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1652.0}


def builtin(identifier: str) -> dict[str, object]:
    surface = fixed_surface(next(entry for entry in builtin_entries() if entry.id == identifier))
    assert surface is not None
    return surface.model_dump(mode="json")


def walled(boxes: Mapping[str, Sequence[tuple[str, Vec2, Vec2, dict[str, object]]]], *, plan: dict[str, object] | None = None) -> Scheme:
    """造數方案畫上分區：每一塊自己的材料，其餘補滿同一種底材。"""
    document = stage.scheme().model_dump(mode="json")
    scene = document["scene"]
    scene.pop("impedance_pa_s_per_m_by_wall")
    room = stage.scheme().scene.room_m
    zones: dict[str, object] = {wall: [{"area": "whole_wall", "material": BASE}] for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}
    for wall, items in boxes.items():
        width = room.Ly if wall in ("x0", "xL") else room.Lx
        filled = fill_wall(wall, width, room.Lz, [Box(name, u, v) for name, u, v, _ in items], min_side_m=0.0)
        assert not filled.problems
        own = {name: material for name, _, _, material in items}
        zones[wall] = [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
                        "material": own.get(box.id, BASE)} for box in filled.zones]
    scene["surface_zones_by_wall"] = zones
    if plan is not None:
        scene["plan"] = plan
    return Scheme.model_validate(document)


def cut_plan() -> dict[str, object]:
    side, none = {"front_inset_m": 0.0, "back_inset_m": 0.0}, {"along_end_m": 0.0, "along_side_m": 0.0}
    cut = {"along_end_m": 0.8, "along_side_m": 0.8}
    return {"front_wall": "x0", "left": side, "right": side, "front_left": cut, "front_right": cut, "back_left": none, "back_right": none}


def treated() -> Scheme:
    """一扇門、一扇窗，加三塊不是門窗的：貼牆玻璃棉、掛在牆上的吸音板、自己填的固定阻抗（認不出來）。"""
    wool = builtin("glass_wool_48k_50mm")
    mounted = {"kind": "mounted_on_wall", "layers": wool["layers"], "wall": BASE}
    return walled({"y0": [("door", (1.0, 1.9), (0.0, 2.1), builtin("door_wood_solid")), ("wool", (2.0, 3.6), (0.3, 2.4), wool)],
                   "yL": [("glass", (2.0, 4.0), (0.8, 2.2), builtin("glass_double_gap30")),
                          ("board", (0.5, 1.5), (0.5, 2.0), mounted)],
                   "xL": [("odd", (0.5, 1.5), (0.5, 1.5), {"kind": "constant_impedance", "impedance_pa_s_m": 4321.0})]})


def test_only_real_doors_and_windows_are_openings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """五塊畫上去的分區，只有門和窗算；玻璃棉正好在側牆一次反射點上，算錯就會多出門窗衝突。"""
    from aosr.search.stage_one_reflections import run_reflections, shown_reflections
    store = pool(tmp_path, monkeypatch, ROWS, project=treated())
    digest = run_reflections(store, 3)
    scheme = real_walls_scheme(store, 3)
    everything = scheme_openings(scheme)
    only = tuple(item for item in everything if item.opening_id in ("door", "glass"))
    assert len(everything) == 5 and len(only) == 2
    right, wrong = early_reflection_advisory(scheme, openings=only), early_reflection_advisory(scheme)
    assert digest.state == "done" and digest.openings == only and digest.unrecognized_zones == ("xL:odd",)
    assert (digest.summary, digest.ceiling, digest.corners) == (right.summary, right.ceiling, right.corners)
    assert right.summary.total.first_order_on_opening != wrong.summary.total.first_order_on_opening
    document = json.loads((store.path / digest.record_file).read_bytes())
    assert document["advisory"] == right.model_dump(mode="json") and document["digest"] == digest.model_dump(mode="json")
    assert shown_reflections(store, 3, digest) == digest


def test_air_backed_construction_is_an_opening_and_the_rigid_one_is_not() -> None:
    from aosr.search.stage_one_reflections import builtin_opening
    wool = Assembly.model_validate(builtin("glass_wool_48k_50mm"))
    thin = wool.model_copy(update={"layers": (wool.layers[0].model_copy(update={"thickness_m": .031}),)})
    assert builtin_opening("y0", "a", thin) is False
    assert builtin_opening("y0", "a", thin.model_copy(update={"backing": "air"})) is True


def test_cloud_and_corner_reminders_come_through(tmp_path: Path) -> None:
    from aosr.search.stage_one_reflections import reflections_text, run_reflections
    store = placed(tmp_path, layout(), front=1., spacing=1.4, listening=2., project=walled({}, plan=cut_plan()))
    digest, expected = run_reflections(store, 0), early_reflection_advisory(real_walls_scheme(store, 0), openings=())
    assert digest.ceiling == expected.ceiling and digest.corners == expected.corners
    assert digest.corners is not None and digest.corners.cut_walls == ("front_left", "front_right")
    extra = len(expected.corners.extra_first_order)
    both = expected.ceiling.both
    assert extra > 0 and both is not None and len(expected.ceiling.spots) == 2
    text = reflections_text(digest)
    assert f"切角多餘的一次反射 {extra} 條" in text and f"兩支一起蓋要寬 {both.width_m:.2f}×深 {both.depth_m:.2f} m" in text
    assert "只提醒、不計分、不淘汰" in text and "2 m 天雲" in text


def test_geometry_the_core_refuses_becomes_a_reason_and_the_run_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """喇叭貼在牆上：核心丟 ValueError，這裡接住；名次、層與前緣跟沒事時一樣。"""
    control_store = pool(tmp_path / "control", monkeypatch, ROWS)
    control = refine(control_store, search.FakeCompute(control_store, monkeypatch))
    store = pool(tmp_path / "bad", monkeypatch, ROWS)
    from aosr.search import stage_one_reflections

    def against_the_wall(opened: SearchStore, number: int) -> Scheme:
        scheme = real_walls_scheme(opened, number)
        left = scheme.speakers["left"]
        return scheme.model_copy(update={"speakers": dict(scheme.speakers) | {"left": Point(0.0, left.y, left.z)}}) if number == 3 else scheme
    monkeypatch.setattr(stage_one_reflections, "real_walls_scheme", against_the_wall)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    seats = {seat.trial_number: seat for seat in status.results}
    bad, good = seats[3].early_reflections, seats[4].early_reflections
    assert bad is not None and bad.state == "failed" and bad.reason.startswith("早反射提醒沒算成：") and bad.summary is None
    assert good is not None and good.state == "done" and seats[3].nearby_placements is not None
    assert status.state == "done" and "早反射提醒有 1 間沒算成，不影響入選" in status.message
    assert [(s.trial_number, s.refine_rank, s.pareto_layer, s.pareto_front, s.state) for s in status.results] == [
        (s.trial_number, s.refine_rank, s.pareto_layer, s.pareto_front, s.state) for s in control.results]


@pytest.mark.parametrize("damage", ["missing", "broken", "swapped", "version"])
def test_wrong_file_is_never_shown_and_the_next_run_replaces_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    digests = {seat.trial_number: seat.early_reflections for seat in status.results}
    first, second = digests[3], digests[4]
    assert first is not None and second is not None and first.geometry_digest != second.geometry_digest
    path = store.path / first.record_file
    if damage == "missing":
        path.unlink()
    elif damage == "broken":
        path.write_text("{")
    elif damage == "swapped":  # 別的擺位的提醒單，只把編號改成這一席
        document = json.loads((store.path / second.record_file).read_bytes())
        document["digest"] |= {"trial_number": 3, "record_file": first.record_file}
        path.write_text(json.dumps(document))
    else:
        document = json.loads(path.read_bytes())
        document["digest"]["advisory_schema_version"] = "aosr.early_reflection_advisory.v0"
        path.write_text(json.dumps(document))
    before = snapshot(store)
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None and snapshot(store) == before
    rows = {row.trial_number: row.early_reflections for row in shortlist.rows}
    shown, other = rows[3], rows[4]
    assert shown is not None and shown.state == "failed" and "讀不回" in shown.reason and shown.summary is None
    assert other == second
    again = refine(store, search.FakeCompute(store, monkeypatch))
    assert {seat.trial_number: seat.early_reflections for seat in again.results} == digests


def test_verified_file_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search import stage_one_reflections
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch))

    def refuse(scheme: Scheme, *, openings: object) -> None:
        raise AssertionError("已核對的提醒單不該重算")
    monkeypatch.setattr(stage_one_reflections, "early_reflection_advisory", refuse)
    assert refine(store, search.FakeCompute(store, monkeypatch)) == status


# ---- 別席的完整內容、只改標頭（#1993 第 1 輪）----

def relabelled(store: SearchStore, first: ReflectionDigest, second: ReflectionDigest) -> None:
    """把第二席整份存檔放到第一席的位置，標頭三格改成第一席的；檔內自己看起來前後一致。"""
    document = json.loads((store.path / second.record_file).read_bytes())
    document["digest"] |= {"trial_number": first.trial_number, "record_file": first.record_file, "geometry_digest": first.geometry_digest}
    (store.path / first.record_file).write_text(json.dumps(document))


def test_another_seats_content_under_this_seats_label_is_recomputed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_reflections import run_reflections, shown_reflections
    store = pool(tmp_path, monkeypatch, ROWS)
    first, second = run_reflections(store, 3), run_reflections(store, 4)
    assert first.ceiling != second.ceiling
    good = (store.path / first.record_file).read_bytes()
    relabelled(store, first, second)
    shown = shown_reflections(store, 3, first)
    assert shown is not None and shown.state == "failed"
    assert run_reflections(store, 3) == first and (store.path / first.record_file).read_bytes() == good


def test_resumed_run_never_writes_another_seats_content_into_the_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    digests = {seat.trial_number: seat.early_reflections for seat in status.results}
    first, second = digests[3], digests[4]
    assert first is not None and second is not None and first.ceiling != second.ceiling
    relabelled(store, first, second)
    again = refine(store, search.FakeCompute(store, monkeypatch))
    assert again.state == "done" and {seat.trial_number: seat.early_reflections for seat in again.results} == digests


def test_swapped_path_list_alone_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """摘要、天花與切角都沒動，只有逐條路徑被改：完整內容也要對得上摘要記的那一份。"""
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    first = next(seat for seat in status.results if seat.trial_number == 3).early_reflections
    assert first is not None
    path = store.path / first.record_file
    good = path.read_bytes()
    document = json.loads(good)
    document["advisory"]["scheme_id"] = "somebody-else"
    path.write_text(json.dumps(document))
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    shown = next(row for row in shortlist.rows if row.trial_number == 3).early_reflections
    assert shown is not None and shown.state == "failed"
    assert refine(store, search.FakeCompute(store, monkeypatch)) == status and path.read_bytes() == good


def test_linked_reflection_file_is_neither_read_nor_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_reflections import run_reflections, shown_reflections
    store = pool(tmp_path, monkeypatch, ROWS)
    digest = run_reflections(store, 3)
    path, outside = store.path / digest.record_file, tmp_path / "outside.json"
    path.rename(outside)
    path.symlink_to(outside)
    before = outside.read_bytes()
    shown, again = shown_reflections(store, 3, digest), run_reflections(store, 3)
    assert shown is not None and shown.state == again.state == "failed" and "連結" in again.reason
    assert str(tmp_path) not in shown.reason + again.reason and outside.read_bytes() == before and path.is_symlink()


def test_summary_without_the_content_fingerprint_still_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """記內容指紋以前寫的摘要與存檔：續跑不崩潰、不沿用，照原幾何補成現在這一版。"""
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    summary = store.path / "stage_one_refine.json"
    document = json.loads(summary.read_bytes())
    for seat in document["results"]:
        if seat.get("early_reflections"):
            path = store.path / seat["early_reflections"]["record_file"]
            record = json.loads(path.read_bytes())
            del seat["early_reflections"]["advisory_digest"], record["digest"]["advisory_digest"]
            path.write_text(json.dumps(record))
    summary.write_text(json.dumps(document))
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    shown = next(row for row in shortlist.rows if row.trial_number == 3).early_reflections
    assert shown is not None and shown.state == "failed"
    assert refine(store, search.FakeCompute(store, monkeypatch)) == status
