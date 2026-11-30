"""斜天雲（#695、#838）：斜板幾何、方案存傾角、第二階段多一個「天雲傾角」搜尋維度。

幾何的期望值用另一套算法（側面二維直線鏡射）在測試裡獨立算，不呼叫產品的鏡射函式；
搜尋的期望值都手算寫死。參考房 6×4×3 公尺、前牆 x0、聆聽者面向 −x；輸入頁勾的天雲房間角度 90 度，
本地 +深度方向是房間 −x（朝前牆），所以「靠喇叭那端往下 τ 度」＝盒子絕對傾角 −τ。
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from aosr.geometry.furniture import (
    FaceDirection, FurnitureBox, FurnitureFace, FurnitureKind, point_inside_box, segment_blocked_by_box,
    single_bounce_point,
)
from aosr.geometry.shoebox import Point
from aosr.gui.input_setup import default_furniture
from aosr.physics.finite_reflector import finite_size_energy
from aosr.reporting.scheme import RoomPlacement, Scheme, absolute_furniture
from aosr.search import layout
from aosr.search.layout_settings import LayoutSettings
from aosr.search.store import checked_inputs
from tests.engine._search_furniture_cases import enqueue_hand_placements
from tests.engine._search_refine_cases import SearchCompute
from tests.engine._search_run_cases import make_store, rows, run
from tests.engine._search_store_cases import reference_project

if TYPE_CHECKING:
    from aosr.search.run import CandidateJob, ComputedCandidate

MARGIN = 1e-6
TILT_SPAN = {"low": -15.0, "high": 15.0}


def cloud(tilt: float, *, yaw: float = 90.0, bottom: tuple[float, float, float] = (2.0, 2.0, 2.4)) -> FurnitureBox:
    return FurnitureBox(kind="ceiling_cloud", width_m=1.35, depth_m=1.8, height_m=0.05, bottom_center_m=bottom,
                        yaw_deg=yaw, tilt_deg=tilt, margin_m=MARGIN)


def bottom_face(box: FurnitureBox) -> FurnitureFace:
    return next(face for face in box.faces if face.direction == FaceDirection.BOTTOM)


# ---- 幾何 ----

def test_only_clouds_tilt_and_tilt_stays_below_ninety() -> None:
    with pytest.raises(ValueError, match="只有天雲可以前後傾斜"):
        FurnitureBox(kind="desk", width_m=1.4, depth_m=0.75, height_m=0.03, bottom_center_m=(2.0, 2.0, 0.72),
                     tilt_deg=5.0, margin_m=MARGIN)
    for bad in (90.0, -90.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            cloud(bad)


def test_side_view_reflection_matches_two_dimensional_mirror() -> None:
    """房間角度 90：深度沿 x，傾斜在 x–z 平面看得見。獨立用二維直線鏡射算反射點。"""
    source, receiver = (0.9, 2.0, 1.2), (3.1, 2.0, 1.05)
    for tilt in (-12.0, -5.0, 5.0, 12.0):
        box = cloud(tilt)
        face = bottom_face(box)
        hit = single_bounce_point(source, receiver, face, margin_m=MARGIN)
        assert hit is not None
        # 二維：yaw 90 時本地 +深度＝(−x)；絕對傾角 t 讓 +深度端抬高 → 板面方向 (−cos t, sin t)。
        t = math.radians(tilt)
        direction = (-math.cos(t), math.sin(t))
        normal = (-math.sin(t), -math.cos(t))  # 底面朝下的法向。
        px, pz = 2.0, 2.4
        sx, sz = source[0], source[2]
        distance = (sx - px) * normal[0] + (sz - pz) * normal[1]
        ix, iz = sx - 2 * distance * normal[0], sz - 2 * distance * normal[1]
        rx, rz = receiver[0], receiver[2]
        # 鏡像到接收點的直線與板面直線的交點。
        denominator = (rx - ix) * normal[0] + (rz - iz) * normal[1]
        fraction = -((ix - px) * normal[0] + (iz - pz) * normal[1]) / denominator
        expected = (ix + fraction * (rx - ix), iz + fraction * (rz - iz))
        assert hit[0] == pytest.approx(expected[0], abs=1e-12)
        assert hit[2] == pytest.approx(expected[1], abs=1e-12)
        assert hit[1] == pytest.approx(2.0, abs=1e-12)
        along = (hit[0] - px) * direction[0] + (hit[2] - pz) * direction[1]
        assert abs(along) <= 0.9


def test_reflection_law_and_outward_normals_at_every_yaw() -> None:
    source, receiver = (1.5, 0.9, 1.2), (2.3, 3.1, 1.05)
    for yaw in (0.0, 90.0, 180.0, 270.0):
        box = cloud(12.0, yaw=yaw)
        for face in box.faces:
            (cx, cy, cz), (nx, ny, nz) = face.center_m, face.normal
            outside = (cx + 0.01 * nx, cy + 0.01 * ny, cz + 0.01 * nz)
            inside = (cx - 0.01 * nx, cy - 0.01 * ny, cz - 0.01 * nz)
            assert not point_inside_box(outside, box, margin_m=MARGIN), (yaw, face.direction)
            assert point_inside_box(inside, box, margin_m=MARGIN), (yaw, face.direction)
            hit = single_bounce_point(source, receiver, face, margin_m=MARGIN)
            if hit is None:
                continue
            incoming = (hit[0] - source[0], hit[1] - source[1], hit[2] - source[2])
            outgoing = [r - h for r, h in zip(receiver, hit, strict=True)]
            cos_in = sum(a * b for a, b in zip(incoming, face.normal, strict=True)) / math.hypot(*incoming)
            cos_out = sum(a * b for a, b in zip(outgoing, face.normal, strict=True)) / math.hypot(*outgoing)
            assert cos_in == pytest.approx(-cos_out, abs=1e-12)
            energy = finite_size_energy((125.0, 4000.0), face, incoming, d_inc=math.hypot(*incoming),
                                        d_refl=math.hypot(*outgoing), c=343.0)
            assert all(0.0 < value <= 1.0 for value in energy)


def test_tiny_tilt_is_continuous_with_horizontal() -> None:
    source, receiver = (1.5, 0.9, 1.2), (2.3, 3.1, 1.05)
    flat, nearly = cloud(0.0), cloud(1e-9)
    assert not flat.tilted and nearly.tilted
    for first, second in zip(flat.faces, nearly.faces, strict=True):
        assert first.direction == second.direction
        assert first.normal == pytest.approx(second.normal, abs=1e-9)
        assert first.center_m == pytest.approx(second.center_m, abs=1e-9)
        hits = (single_bounce_point(source, receiver, first, margin_m=MARGIN),
                single_bounce_point(source, receiver, second, margin_m=MARGIN))
        assert (hits[0] is None) == (hits[1] is None)
        if hits[0] is not None and hits[1] is not None:
            assert hits[0] == pytest.approx(hits[1], abs=1e-9)


def test_tilted_box_blocks_by_its_own_shape_not_its_outer_frame() -> None:
    box = cloud(12.0)
    low, high = box.minimum_m, box.maximum_m
    # 外框：深 1.8 cos12 加厚 0.05 sin12；最高點＝2.4＋0.9 sin12＋0.05 cos12。
    assert high[0] - low[0] == pytest.approx(1.8 * math.cos(math.radians(12)) + 0.05 * math.sin(math.radians(12)))
    assert high[2] == pytest.approx(2.4 + 0.9 * math.sin(math.radians(12)) + 0.05 * math.cos(math.radians(12)))
    # 穿過中心的垂直線被擋；外框裡、板子上方的角落（高的那端在 −x，低的 +x 端上方是空的）不擋。
    assert segment_blocked_by_box((2.0, 2.0, 0.5), (2.0, 2.0, 2.9), box, margin_m=MARGIN)
    corner_gap = (high[0] - 0.02, 2.0, high[2] - 0.01)
    assert low[0] < corner_gap[0] < high[0] and low[2] < corner_gap[2] < high[2]
    assert not point_inside_box(corner_gap, box, margin_m=MARGIN)
    assert not segment_blocked_by_box((high[0] - 0.02, 0.5, high[2] - 0.01), (high[0] - 0.02, 3.5, high[2] - 0.01),
                                      box, margin_m=MARGIN)


# ---- 方案 ----

def _furnished(tmp_path: Path, **placement: object) -> Scheme:
    project = reference_project(tmp_path)
    item = default_furniture("ceiling_cloud", json.loads(project.model_dump_json()))
    item["placement"] = dict(cast(dict[str, object], item["placement"])) | placement
    return Scheme.model_validate(project.model_dump() | {"furniture": [item]})


def test_scheme_keeps_old_documents_and_carries_tilt(tmp_path: Path) -> None:
    flat = _furnished(tmp_path)
    assert "tilt_deg" not in json.loads(flat.model_dump_json())["furniture"][0]["placement"]
    tilted = _furnished(tmp_path, tilt_deg=-8.0)
    assert json.loads(tilted.model_dump_json())["furniture"][0]["placement"]["tilt_deg"] == -8.0
    item, = absolute_furniture(tilted) or ()
    assert item.tilt_deg == -8.0 and item.kind == FurnitureKind.CEILING_CLOUD
    with pytest.raises(ValueError):
        _furnished(tmp_path, tilt_deg=95.0)


# ---- 搜尋 ----

def _settings(tmp_path: Path, **changes: object) -> LayoutSettings:
    store, _ = make_store(tmp_path / "base", budget=1, batch=1)
    return LayoutSettings.model_validate(store.settings.layout.model_dump() | changes)


def test_unit_space_and_meters_gain_cloud_tilt(tmp_path: Path) -> None:
    plain = _settings(tmp_path)
    tilted = _settings(tmp_path, cloud_tilt_deg=TILT_SPAN)
    assert layout.CLOUD_TILT not in layout.space_for(plain)
    assert list(layout.space_for(tilted)) == [*layout.space_for(plain), layout.CLOUD_TILT]
    assert layout.meter_quantities_for(tilted) == (*layout.SEARCH_QUANTITIES, layout.CLOUD_TILT)
    unit = dict.fromkeys(layout.space_for(tilted), 0.5) | {layout.CLOUD_TILT: 0.75}
    params = layout.params_from_unit(unit, tilted)
    assert params.cloud_tilt_deg == 7.5
    assert layout.params_to_meters(params)[layout.CLOUD_TILT] == 7.5
    # 起點從水平開始：0 度在 −15～15 的正中。
    start = layout.unit_from_params(layout.LayoutParams(1.0, 1.2, 1.5), tilted)
    assert start[layout.CLOUD_TILT] == 0.5
    with pytest.raises(ValueError, match="room_range"):
        _settings(tmp_path, cloud_tilt_deg=TILT_SPAN, room_range={"Lx": {"low": 5.0, "high": 7.0}})
    with pytest.raises(ValueError, match="−90 到 90"):
        _settings(tmp_path, cloud_tilt_deg={"low": -95.0, "high": 15.0})


def test_candidate_cloud_tilts_front_down_and_keeps_its_highest_point(tmp_path: Path) -> None:
    project = _furnished(tmp_path)
    placement = layout.Placement(project.speakers["left"], project.speakers["right"],
                                 Point(*project.receiver_set.primary.position_m),
                                 tuple((p.receiver_id, Point(*p.position_m)) for p in project.receiver_set.points),
                                 (-1.0, 0.0), 10.0)
    candidate = layout.to_scheme(project, placement, "tilted")
    original, = project.furniture or ()
    moved, = candidate.furniture or ()
    assert isinstance(original.placement, RoomPlacement) and isinstance(moved.placement, RoomPlacement)
    # 面向 −x、天雲 +深度＝−x（朝喇叭）：靠喇叭那端往下 10 度＝絕對傾角 −10。
    assert moved.placement.tilt_deg == -10.0
    # 最高點不動：原本水平時頂面 2.85＋0.05＝2.90；斜了以後最高點＝底面中心＋0.9 sin10＋0.05 cos10。
    z = moved.placement.bottom_center_m[2]
    assert z + 0.9 * math.sin(math.radians(10.0)) + 0.05 * math.cos(math.radians(10.0)) == pytest.approx(2.90, abs=1e-12)
    box, = (FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
                         bottom_center_m=item.bottom_center_m, yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg,
                         margin_m=MARGIN) for item in absolute_furniture(candidate) or ())
    assert box.maximum_m[2] == pytest.approx(2.90, abs=1e-12)
    # 靠喇叭（−x）那一端比較低。
    low_end = min(box.corners_m, key=lambda corner: corner[2])
    assert low_end[0] < moved.placement.bottom_center_m[0]
    # 移位檢查不跟：天雲留在入選方案的位置與角度。
    shifted = layout.to_scheme(candidate, placement, "shift", cloud_follows=False)
    assert shifted.furniture == candidate.furniture


def test_tilt_settings_are_refused_where_they_cannot_apply(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path / "base", budget=1, batch=1)
    tilted = store.settings.model_copy(update={"layout": _settings(tmp_path, cloud_tilt_deg=TILT_SPAN)})
    with pytest.raises(ValueError, match="沒有天雲"):
        checked_inputs(store.project, tilted)
    sideways = _furnished(tmp_path, yaw_deg=0)
    with pytest.raises(ValueError, match="垂直"):
        checked_inputs(sideways, tilted)
    project, settings = checked_inputs(_furnished(tmp_path), tilted)
    assert settings.layout.cloud_tilt_deg is not None and project.furniture


def test_search_records_and_applies_each_candidate_tilt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enqueue_hand_placements(monkeypatch, placements=((1.0, 1.5),))
    cloud_item = default_furniture("ceiling_cloud", json.loads(reference_project(tmp_path).model_dump_json()))
    store, registry = make_store(tmp_path / "search", budget=3, batch=3, furniture=[cloud_item],
                                 layout_changes={"cloud_tilt_deg": TILT_SPAN})
    sent: dict[int | None, Scheme] = {}

    class Recording(SearchCompute):
        def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[ComputedCandidate]:
            sent.update({job.trial_number: job.scheme for job in jobs})
            yield from super().__call__(jobs, workers)

    status = run(store, registry, Recording(store))
    assert status.state == "budget_exhausted"
    recorded = rows(store)
    assert len(recorded) == 3
    # 手定點的傾角＝水平起點（單位 0.5 → 0 度）。
    assert recorded[0].params_m[layout.CLOUD_TILT] == 0.0
    for row in recorded:
        tilt = row.params_m[layout.CLOUD_TILT]
        assert -15.0 <= tilt <= 15.0
        if row.trial_number in sent:
            item, = sent[row.trial_number].furniture or ()
            assert isinstance(item.placement, RoomPlacement)
            assert item.placement.tilt_deg == -tilt + 0.0
    # 原方案照存檔：水平。
    baseline, = sent[None].furniture or ()
    assert isinstance(baseline.placement, RoomPlacement) and baseline.placement.tilt_deg == 0.0


# ---- 圖面與搜尋表單 ----

def test_plan_draws_the_slant_and_names_the_angle(tmp_path: Path) -> None:
    from aosr.gui.plan_objects import plan_objects
    from aosr.gui.search_jobs import scheme_facts

    tilted = _furnished(tmp_path, tilt_deg=-10.0, bottom_center_m=[2.1, 1.9, 2.7])
    item, = (entry for entry in cast(list[dict[str, object]], plan_objects(tilted)["furniture"]))
    # 房間角度 90：深度沿 x，側面（x–z）看是一塊斜板，四個角的高度兩兩不同、不是正放的長方形。
    side = cast(tuple[tuple[float, float], ...], item["side_polygon"])
    assert len(side) == 4 and len({round(z, 9) for _, z in side}) == 4
    assert "前後傾 10 度" in str(item["detail_text"])
    facts = scheme_facts(tilted)
    assert facts["has_cloud"] is True and facts["cloud_tilt_default"] == TILT_SPAN
    assert scheme_facts(reference_project(tmp_path))["has_cloud"] is False
