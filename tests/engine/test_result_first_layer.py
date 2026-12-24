"""#1342 04 結果第一層：施工清單（改過的區照做法併行）與三個數字、一句結論（只讀存下的評估，不另立量法）。"""
from __future__ import annotations

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.build_list import build_list, depth_m
from aosr.gui.result_summary import NOTHING_OVER, build_summary
from aosr.gui.result_view import _flutter_groups, build_result_view
from aosr.gui.room_words import treated_words
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_areas import zone_areas
from aosr.gui.zone_result import derive_baseline, zone_rows
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall
from aosr.materials.library import builtin_entries
from aosr.reporting.compare import compare_results
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import plan_wall_of
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.scoring.contract import QualityCategory, ReverberationPayload
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from aosr.scoring.review_alert import FlutterReviewAlert, PeakDipReviewAlert
from tests.engine._gui_best_cases import reevaluated
from tests.engine._zone_result_cases import design_scheme, mounted, original_x0
from tests.engine._zoned_report_cases import small_scheme, split_x0, with_x0
from tests.engine.test_scheme_pipeline import shared_control_result

POROUS_50 = "多孔層 50 mm（流阻 19,100 Pa·s/m²）"


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _with_gap(wall: ConstantImpedance) -> MountedOnWall:
    layers = [*mounted(wall).model_dump(mode="json")["layers"], {"kind": "air", "thickness_m": 0.15}]
    return MountedOnWall.model_validate({"kind": "mounted_on_wall", "layers": layers, "wall": wall.model_dump(mode="json")})


def test_build_list_lists_only_the_changed_zone_with_its_depth_place_and_area() -> None:
    scheme = design_scheme()
    built = build_list(derive_baseline(scheme), scheme, builtin_entries())
    assert built is not None and built.lead_text == "貼 1.0 m² 以後"
    (row,) = built.rows
    assert (row.depth_text, row.method_text, row.where_text, row.area_text) == (
        "5 cm", POROUS_50, wall_words(scheme)["x0"], "1.0 m²")
    assert [(patch.wall, patch.u_m, patch.v_m) for patch in row.patches] == [("x0", (0.0, 2.0 / 3.0), (0.0, 1.5))]


def test_one_build_on_two_pieces_is_one_row_and_thicker_builds_come_first() -> None:
    wall = original_x0()
    same = with_x0(split_x0(mounted(wall), mounted(wall)))
    built = build_list(derive_baseline(same), same, builtin_entries())
    assert built is not None and built.lead_text == "貼 3.0 m² 以後"
    assert [(row.method_text, row.where_text, row.area_text) for row in built.rows] == [
        (POROUS_50, f"{wall_words(same)['x0']} 2 塊", "3.0 m²")]
    mixed = with_x0(split_x0(mounted(wall), _with_gap(wall)))
    built = build_list(derive_baseline(mixed), mixed, builtin_entries())
    assert built is not None
    assert [(row.depth_text, row.method_text) for row in built.rows] == [
        ("20 cm", f"{POROUS_50}＋150 mm 空腔"), ("5 cm", POROUS_50)]
    assert depth_m(wall) is None


def test_a_room_with_nothing_changed_has_no_build_list() -> None:
    scheme = small_scheme(zoned=True)
    assert build_list(derive_baseline(scheme), scheme, builtin_entries()) is None


def test_the_five_figures_and_the_sentence_come_from_the_stored_evaluations(result: SchemeResult) -> None:
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    view = build_result_view(result, quality_targets_path=targets)
    summary = build_summary(result, view, registry)
    reverberation, low, _, reflection, flutter = summary.figures
    assert [figure.key for figure in summary.figures] == ["reverberation", "low_frequency", "seats", "reflection", "flutter"]
    assert [figure.category for figure in summary.figures] == [
        "reverberation", "low_frequency_response", "low_frequency_response", "reflections_and_echo", "reflections_and_echo"]
    evaluations = {item.category: item for item in result.candidate.evaluations}
    payload = evaluations[QualityCategory.REVERBERATION].payload
    assert isinstance(payload, ReverberationPayload)
    mid = [band.t20.value for band in payload.bands if band.center_frequency_hz in (500.0, 1000.0)]
    assert all(value is not None for value in mid)
    assert reverberation.value_text == f"{sum(value for value in mid if value is not None) / len(mid):.2f} 秒"
    verdicts = {band.verdict for band in view.reverberation.bands if band.center_frequency_hz in (500.0, 1000.0)}
    assert reverberation.verdict == ("below" if "below_range" in verdicts else "above" if "above_range" in verdicts
                                     else "within")
    # 這一份控制組低頻不可估（沒有原值）時寫「量不到」，有就照原值。
    ripple = next((item.value for item in evaluations[QualityCategory.LOW_FREQUENCY_RESPONSE].raw_quantities
                   if item.name == "own_line_ripple_rms_db"), None)
    assert (low.value_text, low.verdict) == ("量不到" if ripple is None else f"{ripple:.1f} dB", "none")
    reflections = evaluations[QualityCategory.REFLECTIONS_AND_ECHO].payload
    assert isinstance(reflections, ReflectionsAndEchoPayload)
    level, strongest = max(((path.broadband_level_db, path) for channel in reflections.channels if channel.is_primary
                            for path in channel.reflections
                            if path.within_window and path.broadband_level_db is not None), key=lambda item: item[0])
    assert reflection.value_text == f"{level:.1f} dB"
    assert reflection.detail_text.endswith(f"晚 {strongest.relative_direct_delay_s * 1000:.1f} 毫秒")
    # 結論：殘響不在目標內才講；主位超過警戒線的峰谷各講最超的那一個；都沒有就說沒有。
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    primary = result.scheme.receiver_set.primary.receiver_id
    over = [alert for row in tuple(ranking.rankable) + tuple(ranking.eliminated) for alert in row.review_alerts
            if isinstance(alert, PeakDipReviewAlert) and alert.receiver_id == primary and abs(alert.depth_db) > alert.limit_db]
    parts = summary.issues_text.split("，")
    assert ("殘響太短" in parts) is (reverberation.verdict == "below")
    assert ("殘響太長" in parts) is (reverberation.verdict == "above")
    for kind, word in (("dip", "凹"), ("peak", "凸")):
        mine = [alert for alert in over if alert.kind == kind]
        if mine:
            worst = max(mine, key=lambda alert: abs(alert.depth_db) - alert.limit_db)
            assert f"{worst.center_frequency_hz:.0f} Hz 一帶{word} {abs(worst.depth_db):.0f} dB" in parts
        else:
            assert not any(f"一帶{word}" in part for part in parts)
    assert (summary.issues_text == NOTHING_OVER) is (not over and reverberation.verdict not in ("below", "above")
                                                     and flutter.verdict != "above")


def test_seat_spread_and_flutter_figures_read_the_same_evaluation_and_alerts(result: SchemeResult) -> None:
    """座位間差異＝低頻評估的「座位穩定度」原值（逐聲道平均）；顫動回音＝結果頁那一份的牆間顫動警戒，一對牆一筆。"""
    targets = config_path("quality_targets.toml")
    view = build_result_view(result, quality_targets_path=targets)
    _, _, seats, _, flutter = build_summary(result, view, load_quality_targets(targets)).figures
    evaluation = next(item for item in result.candidate.evaluations
                      if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE)
    spread = next((item.value for item in evaluation.raw_quantities if item.name == "seat_rms_db"), None)
    around = sum(1 for point in result.scheme.receiver_set.points if point.role.value == "surrounding")
    assert (seats.value_text, seats.detail_text) == ("量不到" if spread is None else f"{spread:.1f} dB", f"主位與周圍 {around} 點")
    names = wall_words(result.scheme)
    pairs = [f"{names[first]}↔{names[second]}" for first, second in (group.walls for group in view.flutter_groups)]
    assert (flutter.value_text, flutter.detail_text) == (f"{len(pairs)} 對牆" if pairs else "沒有", "、".join(pairs))


def test_a_flutter_alert_is_in_the_first_sentence_and_no_data_is_not_none(result: SchemeResult) -> None:
    """抓有顫動警報時第一句仍說「沒有超過警戒線的地方」、沒有反射評估時顫動卡寫「沒有」（逐塊審主線第四步 Astra 高 4a-03）。"""
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    view = build_result_view(result, quality_targets_path=targets)
    alert = FlutterReviewAlert(category=QualityCategory.REFLECTIONS_AND_ECHO, walls=("x0", "xL"), nominal_center_hz=500,
                               center_frequency_hz=496.0, lower_hz=445.0, upper_hz=561.0, decay_duration_s=0.4,
                               room_t20_s=0.2, decay_db=60.0, note="警戒")
    flagged = view.model_copy(update={"flutter_groups": _flutter_groups((alert,), wall_words(result.scheme))})
    summary = build_summary(result, flagged, registry)
    assert summary.figures[-1].value_text == "1 對牆" and summary.figures[-1].verdict == "above"
    assert summary.issues_text != NOTHING_OVER and "1 對牆有顫動回音" in summary.issues_text.split("，")
    without = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        item for item in result.candidate.evaluations if item.category is not QualityCategory.REFLECTIONS_AND_ECHO)})})
    quiet = view.model_copy(update={"flutter_groups": ()})
    figure = build_summary(without, quiet, registry).figures[-1]
    assert (figure.value_text, figure.verdict) == ("量不到", "none")
    # 每一帶都判得了又沒有警報就是「沒有」，別的類還沒評完也一樣（#1843）：複審 M1 擋的是把「沒算過警報」當成沒有，
    # 那時結果頁那一份對沒評完的方案沒算；現在算了，照真的重評驗，沒有反射評估的那一格仍然是上面那個「量不到」。
    assert build_summary(result, quiet, registry).figures[-1].value_text == "沒有"
    unfinished = reevaluated(result, missing_reverberation=(125.0,))
    pending_view = build_result_view(unfinished, quality_targets_path=targets)
    assert pending_view.ranking_status == "not_evaluated"
    pending = build_summary(unfinished, pending_view, registry)
    assert (pending.figures[-1].value_text, pending.figures[-1].verdict) == ("沒有", "within")
    assert pending.issues_text == "有項目還沒評估"


def _plate(wall: ConstantImpedance, thickness_m: float) -> MountedOnWall:
    return MountedOnWall.model_validate({"kind": "mounted_on_wall", "layers": [
        {"kind": "perforated", "thickness_m": thickness_m, "hole_diameter_m": 0.010, "open_area": 0.31},
        {"kind": "air", "thickness_m": 0.05}], "wall": wall.model_dump(mode="json")})


def test_two_plates_of_different_thickness_are_two_rows_with_their_own_depth_and_area() -> None:
    """Astra 補審第十批 #1120 r2-N1：同一面牆兩區貼孔徑、開孔率一樣、厚度 6 mm 與 24 mm 的圓孔板，名字一樣就併成一行，
    面積全掛在第一塊的厚度底下。做法不一樣就各自一行，各自的總深與面積。"""
    wall = original_x0()
    scheme = with_x0(split_x0(_plate(wall, 0.006), _plate(wall, 0.024)))
    built = build_list(derive_baseline(scheme), scheme, builtin_entries())
    assert built is not None and built.lead_text == "貼 3.0 m² 以後"
    rows = [(row.depth_text, row.area_text) for row in built.rows]
    assert rows == [("7.4 cm", "2.0 m²"), ("5.6 cm", "1.0 m²")]


def _front_inset_scheme(cut_m: float) -> Scheme:
    """小房兩側牆前端各內移 0.6 m（前牆剩 y 0.6～1.4）；前牆切成 a（0～cut_m 貼棉）與 b（其餘照原牆）。"""
    wall = original_x0()
    scheme = with_x0((RectangleZone(area="rectangle", id="a", u_m=(0.0, cut_m), v_m=(0.0, 1.5), material=mounted(wall)),
                      RectangleZone(area="rectangle", id="b", u_m=(cut_m, 2.0), v_m=(0.0, 1.5), material=wall)))
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan = RoomPlan.model_validate({"front_wall": "x0", "left": {"front_inset_m": 0.6, "back_inset_m": 0.0},
                                    "right": {"front_inset_m": 0.6, "back_inset_m": 0.0}, "front_left": none,
                                    "front_right": none, "back_left": none, "back_right": none})
    document = scheme.model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document)


def test_a_zone_cut_away_by_the_plan_is_not_counted_and_a_partly_cut_one_counts_what_is_left() -> None:
    """Astra 補審第九批 #1140 r2-N1：兩側牆前端各內移 0.6 m，前牆 0～0.4 m 那一區整塊在平面外（平面圖上看不到），
    摘要卻說前牆貼了 1 塊、施工清單列 0.6 m²。整塊裁掉的不算；0～0.8 m 那一區只剩 0.6～0.8 m，照 0.3 m² 算。"""
    gone = _front_inset_scheme(0.4)
    assert build_list(derive_baseline(gone), gone, builtin_entries()) is None
    assert treated_words(gone) == "牆面都是原樣，沒貼吸音材料"
    assert [row.area for row in zone_rows(derive_baseline(gone), None, gone) if row.zone == "a"] == ["0.00 m²"]
    part = _front_inset_scheme(0.8)
    built = build_list(derive_baseline(part), part, builtin_entries())
    assert built is not None and [row.area_text for row in built.rows] == ["0.3 m²"] and built.lead_text == "貼 0.3 m² 以後"
    assert treated_words(part) == "貼了吸音材料：前牆 1 塊"


def test_the_same_layers_on_two_different_original_walls_are_one_build_row() -> None:
    """審查回合：做法的鍵只看貼上去的那幾層，原牆不同、貼的一樣照樣併成一行（名字與總深也都只看貼上去的層）。"""
    wall = original_x0()
    other = wall.model_copy(update={"impedance_pa_s_m": wall.impedance_pa_s_m * 3})
    scheme = with_x0(split_x0(mounted(wall), mounted(other)))
    built = build_list(derive_baseline(scheme), scheme, builtin_entries())
    assert built is not None and [(row.depth_text, row.area_text) for row in built.rows] == [("5 cm", "3.0 m²")]


def test_a_cut_corner_without_its_own_material_counts_with_its_side_wall() -> None:
    """審查回合：切出來的斜牆沒自己給材質就跟那一側的外框牆同一種材料，面積算進那一面整面一區；
    全部區加起來等於房間殼的總面積，一塊不漏、不重複。"""
    scheme = _front_inset_scheme(0.8)
    document = scheme.model_dump(mode="json")
    document["scene"]["plan"]["left"] = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    document["scene"]["plan"]["right"] = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    document["scene"]["plan"]["back_left"] = {"along_end_m": 0.5, "along_side_m": 0.5}
    cut = Scheme.model_validate(document)
    plan = cut.scene.plan
    assert plan is not None and not plan.corner_materials
    shell = PlanRoom.of(plan, cut.scene.room_m, cut.scene.surface_zones_by_wall).layer_areas_m2()
    assert any(plan_wall_of(layer) in CORNERS for layer in shell)
    assert sum(zone_areas(cut).values()) == pytest.approx(sum(shell.values()))


def test_reflection_path_view_keeps_unrounded_level_db(result: SchemeResult) -> None:
    """4a 17（Python 端）：build_result_view 產出的反射路徑直接帶未捨入的 level_db_raw，兩條都印 -10.0 dB 時分得出誰強。"""
    evaluations = []
    for item in result.candidate.evaluations:
        payload = item.payload
        if item.category is QualityCategory.REFLECTIONS_AND_ECHO and isinstance(payload, ReflectionsAndEchoPayload):
            channels = []
            for channel in payload.channels:
                if channel.is_primary:
                    inside = sorted((path for path in channel.reflections if path.within_window),
                                    key=lambda path: path.relative_direct_delay_s)
                    assert len(inside) >= 2
                    first_id, second_id = id(inside[0]), id(inside[1])
                    updated = tuple(
                        path.model_copy(update={"broadband_level_db": -10.04}) if id(path) == first_id
                        else path.model_copy(update={"broadband_level_db": -9.96}) if id(path) == second_id
                        else path
                        for path in channel.reflections
                    )
                    channel = channel.model_copy(update={"reflections": updated})
                channels.append(channel)
            item = item.model_copy(update={"payload": payload.model_copy(update={"channels": tuple(channels)})})
        evaluations.append(item)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})
    view = build_result_view(changed, quality_targets_path=config_path("quality_targets.toml"))
    paths = [path for path in view.reflections[0].paths if path.within_window][:2]
    assert [path.level_text for path in paths] == ["-10.0 dB", "-10.0 dB"]
    assert [path.level_db_raw for path in paths] == pytest.approx([-10.04, -9.96])


def test_flutter_group_excess_mentions_infinite_bands_when_mixed() -> None:
    """4a 15：同一對牆同時有有限帶與全反射無限帶時，「超出多少」摘要也要註明另有幾帶全反射、持續度無限長。"""
    walls = ("y0", "yL")

    def alert(nominal: int, duration: float | None, t20: float = 0.0687) -> FlutterReviewAlert:
        return FlutterReviewAlert(
            category=QualityCategory.REFLECTIONS_AND_ECHO, walls=walls,
            nominal_center_hz=nominal, center_frequency_hz=nominal * 0.992,
            lower_hz=nominal * 0.89, upper_hz=nominal * 1.12,
            decay_duration_s=duration, room_t20_s=t20, decay_db=60.0, note="原始字不可照印",
        )

    fields = dict(_flutter_groups((alert(400, 0.1072), alert(500, 0.15, t20=0.07), alert(630, None)))[0].fields)
    assert fields["超出多少"] == "38.5–80.0 毫秒；另有 1 帶全反射，持續度無限長"


def test_all_zero_plan_omits_polygon_m_and_matches_rectangular_build_list() -> None:
    """4a 07：帶全零 plan、幾何仍是長方形的方案，build_list 不多出 polygon_m，回覆跟無 plan 長方形逐位元組一致。"""
    rect = design_scheme()
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    zero_plan = RoomPlan.model_validate({
        "front_wall": "x0",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": none, "front_right": none, "back_left": none, "back_right": none,
    })
    doc = rect.model_dump(mode="json")
    doc["scene"]["plan"] = zero_plan.model_dump(mode="json")
    with_zero = Scheme.model_validate(doc)
    built_rect = build_list(derive_baseline(rect), rect, builtin_entries())
    built_zero = build_list(derive_baseline(with_zero), with_zero, builtin_entries())
    assert built_rect is not None and built_zero is not None
    assert "polygon_m" not in built_zero.model_dump_json()
    assert built_zero.model_dump_json() == built_rect.model_dump_json()
