"""#1092 分區結果頁的純函式：原牆基準怎麼推、逐區表、改善多少的正負號與缺分數；入口與畫面在 test_gui_zone_result_browser。"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast


import pytest
from pydantic import TypeAdapter, ValidationError
from starlette.responses import JSONResponse

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.shoebox import Point
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_result import (
    UNMATCHED_TABLE_NOTE, BaselineRefused, OriginalWalls, ZoneRow, _change, derive_baseline, improvement, original_walls, zone_rows)
from aosr.gui.zone_result_routes import ZoneResultDeps, ZoneResultView, _names, lock_refusal, same_content
from aosr.gui.material_editor import user_library_path
from aosr.gui.measured_view import APPROXIMATE_LINE, build_measured_view
from aosr.gui.problem_text import rounded_number
from aosr.materials.construction_models import ConstantImpedance, MeasuredImpedance, MountedOnWall
from aosr.materials.library import FixedEntry, OptimizableEntry, builtin_entries
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_zone_seams import ZoneSeamTable
from aosr.physics.report_surfaces import RectangleZone, WholeWallZone
from aosr.physics.zone_fill import wall_size_m
from aosr.reporting.compare import compare_results
from aosr.reporting.evaluation import LoadedResult
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import validate_scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._gui_best_cases import reevaluated
from tests.engine._zone_result_cases import design_scheme, lab_entry as _lab_entry, mounted, original_x0
from tests.engine._zoned_report_cases import small_scheme, split_x0, with_x0
from tests.engine.test_measured_impedance import measured
from tests.engine.test_scheme_pipeline import shared_control_result

OTHER = ConstantImpedance(impedance_pa_s_m=2000.0)
CAPABILITIES = load_capabilities(config_path("capabilities.toml"))


def test_a_zone_that_only_changes_scattering_is_marked_changed() -> None:
    plain = with_x0(split_x0(original_x0(), original_x0()))
    cells = (plain.scene.surface_zones_by_wall or {})["x0"]
    original = _with_wall(plain, "x0", (cells[0].model_copy(update={
        "scattering": MaterialScattering(value=0.2, source="考卷自填")}), cells[1]))
    design = _with_wall(plain, "x0", (cells[0].model_copy(update={
        "scattering": MaterialScattering(value=0.8, source="考卷自填")}), cells[1]))
    baseline = derive_baseline(design, _walls(original))
    row = next(row for row in zone_rows(baseline, None, design) if row.zone == "a" and row.wall == "前牆")
    assert row.changed
    assert "兩邊一樣" not in row.baseline_source
    assert "材料一樣、散射不一樣" in row.baseline_source


def _walls(original: Scheme) -> OriginalWalls:
    return original_walls(original, design_scheme(), capabilities=CAPABILITIES, directivity=DIRECTIVITY)


def _boxes(scheme: Scheme) -> dict[str, list[tuple[object, ...]]]:
    zones = scheme.scene.surface_zones_by_wall or {}
    return {wall: [(zone.area, zone.id, zone.u_m, zone.v_m) if isinstance(zone, RectangleZone) else (zone.area,)
                   for zone in items] for wall, items in zones.items()}


def _with_wall(scheme: Scheme, wall: str, zones: tuple[WholeWallZone | RectangleZone, ...]) -> Scheme:
    surfaces = dict(scheme.scene.surface_zones_by_wall or {})
    surfaces[wall] = zones
    scene = scheme.scene.model_copy(update={"surface_zones_by_wall": surfaces})
    return Scheme.model_validate(scheme.model_copy(update={"scene": scene}).model_dump())


def test_unwrap_baseline_keeps_every_zone_box_and_only_swaps_materials() -> None:
    """同一套切法：每一面牆的區代號、座標一字不動；只有 a 區拆掉加貼層換回原牆，其餘照抄（同網格才比得，#1088）。"""
    design = design_scheme()
    baseline = derive_baseline(design)
    assert _boxes(baseline.scheme) == _boxes(design)
    x0 = {zone.zone_id: zone for zone in baseline.zones if zone.wall == "x0"}
    assert x0["a"].baseline == original_x0() and x0["a"].source == "unwrapped" and x0["a"].design != x0["a"].baseline
    assert x0["b"].baseline == x0["b"].design == original_x0() and x0["b"].source == "unchanged"
    assert all(zone.design == zone.baseline for zone in baseline.zones if zone.wall != "x0")
    assert baseline.changed
    # 方案其餘每一欄都等於設計：換回設計的分區與代號就逐欄相等。
    restored = baseline.scheme.model_copy(update={"scheme_id": design.scheme_id, "scene": baseline.scheme.scene.model_copy(
        update={"surface_zones_by_wall": design.scene.surface_zones_by_wall})})
    assert restored == design


def test_baseline_id_is_stable_and_follows_baseline_content() -> None:
    """代號＝設計代號＋-orig-＋內容雜湊 8 碼：同內容同代號（舊基準結果可沿用），原牆一換代號就換（舊的不會被誤認）。"""
    design = design_scheme()
    first = derive_baseline(design).scheme.scheme_id
    assert first == derive_baseline(design).scheme.scheme_id
    prefix, digest = first.rsplit("-orig-", 1)
    assert prefix == design.scheme_id and len(digest) == 8 and all(char in "0123456789abcdef" for char in digest)
    thicker = _with_wall(design, "x0", split_x0(mounted(original_x0(), 0.1), original_x0()))
    assert derive_baseline(thicker).scheme == derive_baseline(design).scheme  # 加貼層怎麼改，原牆都一樣
    other_wall = _with_wall(design, "x0", split_x0(mounted(OTHER), original_x0()))
    assert derive_baseline(other_wall).scheme.scheme_id != first


def test_pointer_lays_the_original_schemes_materials_on_the_design_partition() -> None:
    design = design_scheme()
    original = _with_wall(small_scheme(zoned=True), "x0", (WholeWallZone(area="whole_wall", material=OTHER),))
    baseline = derive_baseline(design, _walls(original))
    assert _boxes(baseline.scheme) == _boxes(design)
    x0 = [zone for zone in baseline.zones if zone.wall == "x0"]
    assert [(zone.zone_id, zone.baseline, zone.source) for zone in x0] == [
        ("a", OTHER, "original_scheme"), ("b", OTHER, "original_scheme")]
    assert baseline.original_scheme_id == original.scheme_id


def test_pointer_refuses_when_an_original_cut_crosses_a_design_zone() -> None:
    """原方案 x0 在 u=1 切開：設計的 a（0～2/3）在左半裡、b（2/3～2）跨過切線，拒收並點名 b；不猜要取哪一邊。"""
    design = design_scheme()
    left = RectangleZone(area="rectangle", id="l", u_m=(0.0, 1.0), v_m=(0.0, 1.5), material=OTHER)
    right = RectangleZone(area="rectangle", id="r", u_m=(1.0, 2.0), v_m=(0.0, 1.5), material=original_x0())
    with pytest.raises(BaselineRefused, match="劃過設計的「b」"):
        derive_baseline(design, _walls(with_x0((left, right))))
    width, height = wall_size_m(design.scene.room_m, "floor")
    floor = tuple(RectangleZone(area="rectangle", id=name, u_m=u, v_m=(0.0, height), material=OTHER)
                  for name, u in (("p", (0.0, width / 2)), ("q", (width / 2, width))))
    with pytest.raises(BaselineRefused, match="地板的切線劃過設計的「整面」"):
        derive_baseline(design, _walls(_with_wall(small_scheme(zoned=True), "floor", floor)))
    room = design.scene.room_m
    bigger = small_scheme(zoned=True)
    bigger = Scheme.model_validate(bigger.model_copy(update={"scene": bigger.scene.model_copy(update={
        "room_m": type(room)(room.Lx + 0.5, room.Ly, room.Lz)})}).model_dump())
    with pytest.raises(BaselineRefused, match="房間尺寸跟設計不同"):
        derive_baseline(design, _walls(bigger))


def test_pointer_to_a_six_number_original_takes_its_walls_from_the_validated_inputs() -> None:
    """原方案六面都是整面固定阻抗（方案檔存成六個數字）：每面當整面一區，材料走計算同一條驗證拿，不在這裡重建。

    設計的 a 區是貼在原方案 x0 那個固定阻抗上的棉，所以照原方案鋪跟拆加貼層要得到逐欄相同的基準方案。
    """
    six = small_scheme()
    assert six.scene.surface_zones_by_wall is None and six.scene.impedance_pa_s_per_m_by_wall is not None
    walls = _walls(six)
    assert {wall: [zone.material for zone in zones] for wall, zones in walls.zones.items()} == {
        wall: [ConstantImpedance(impedance_pa_s_m=value)] for wall, value in six.scene.impedance_pa_s_per_m_by_wall.items()}
    pointed, unwrapped = derive_baseline(design_scheme(), walls), derive_baseline(design_scheme())
    assert pointed.scheme == unwrapped.scheme and pointed.original_scheme_id == six.scheme_id
    assert {zone.source for zone in pointed.zones} == {"original_scheme"}
    with pytest.raises(BaselineRefused, match="沒有分區"):
        derive_baseline(six)


def test_pointer_takes_only_the_walls_so_the_originals_own_placement_cannot_refuse_it() -> None:
    """複查第 1 條：原方案自己的喇叭擺壞了（對準點跟喇叭重合，計算驗證不收）也不擋——基準用的是設計的擺位。"""
    six = small_scheme()
    speakers = dict(six.speakers)
    speakers[next(iter(speakers))] = Point(*six.receiver_set.primary.position_m)
    odd = Scheme.model_validate(six.model_copy(update={"source_model": "product_default", "speakers": speakers}).model_dump())
    assert validate_scheme(odd, capabilities=CAPABILITIES, directivity=DIRECTIVITY)  # 原方案整份確實過不了
    assert derive_baseline(design_scheme(), _walls(odd)).scheme == derive_baseline(design_scheme()).scheme


def test_nothing_to_compare_when_no_zone_has_an_added_layer() -> None:
    assert not derive_baseline(small_scheme(zoned=True)).changed


def test_zone_rows_place_size_area_mode_and_where_the_original_comes_from() -> None:
    design = design_scheme()
    baseline = derive_baseline(design)
    settings = DesignSettings(scheme_id=design.scheme_id, zones={"x0": {"a": ZoneDesign(mode="search")}})
    rows = {(row.wall, row.zone): row for row in zone_rows(baseline, settings, design)}
    a, b = rows[("前牆", "a")], rows[("前牆", "b")]
    assert (a.place, a.size, a.area) == ("寬向 0.00–0.67、高度 0.00–1.50", "0.67 × 1.50 m", "1.00 m²")
    assert (a.mode, a.changed, a.baseline_source) == ("交給搜尋", True, "拆掉這一區加貼的層")
    # 先寫名字（#1119）：對不到材料庫就依層的參數組名、照實標；工程參數收在細節裡、同樣收位。
    impedance = rounded_number(original_x0().impedance_pa_s_m)
    assert a.design == f"多孔層 50 mm（流阻 19,100 Pa·s/m²）（依參數組名），貼在原牆上（原牆：固定阻抗 {impedance} Pa·s/m）"
    assert a.baseline == f"原牆（固定阻抗 {impedance} Pa·s/m）"
    # 白話一句（#1134）只給借得到材料庫名字的吸音材；這一區對不到（原名帶流阻才分得出兩種棉），照原名。
    assert a.design_plain == ""
    # 材料庫有一筆可最佳化材料跟它只差厚度：借它的名字，講幾公分厚、直接貼牆（原名仍在 design，頁面併進「參數」）。
    zones = design.scene.surface_zones_by_wall
    assert zones is not None
    porous = cast(MountedOnWall, zones["x0"][0].material).layers[0]
    template = next(item for item in builtin_entries() if isinstance(item, OptimizableEntry))
    named = (template.model_copy(update={"label": "試用棉", "porous": porous}),)
    plain = {(row.wall, row.zone): row for row in zone_rows(baseline, settings, design, library=named)}
    assert plain[("前牆", "a")].design_plain == "試用棉 5 公分厚，直接貼牆"
    assert plain[("前牆", "a")].design.startswith("試用棉 50 mm")
    assert a.design_detail.startswith("貼在原牆上的構造；第 1 層：多孔層；層厚度 0.05 m")
    assert a.baseline_detail == f"固定阻抗；阻抗 {impedance} Pa·s/m"
    assert (b.mode, b.changed, b.baseline, b.baseline_detail, b.baseline_source) == (
        "固定這一組材料", False, "同左", "", "兩邊一樣：這一區沒有加貼的層，當成沒動")
    assert rows[("地板", "整面")].place.startswith("長向 0.00–") and len(rows) == 5 + 2
    unknown = zone_rows(baseline, settings, design, baseline_known=False)
    assert {(row.baseline, row.baseline_source, row.changed) for row in unknown} == {("—", "—", False)}
    # 做法是保留原牆的區才寫「原牆（…）」（#1119）；固定這一組材料的區照材料名寫，不冒稱原牆。
    keep = DesignSettings(scheme_id=design.scheme_id, zones={"x0": {"b": ZoneDesign(mode="keep_original")}})
    kept = {row.zone: row for row in zone_rows(baseline, keep, design) if row.wall == "前牆"}
    assert kept["b"].design == f"原牆（固定阻抗 {impedance} Pa·s/m）" and not b.design.startswith("原牆")
    assert kept["b"].design_plain == "" and b.design_plain == ""
    stale = DesignSettings(scheme_id=design.scheme_id, zones={"x0": {"gone": ZoneDesign(mode="search")}})
    assert {row.mode for row in zone_rows(baseline, stale, design)} == {"—"}


SEEN, NEWER = "1" * 32, "2" * 32


@pytest.mark.parametrize(("seen", "latest", "allowed"), (
    (None, None, True),                                       # 查的時候沒有、現在也沒有：開
    (None, {"run_id": NEWER, "status": "done"}, False),        # 查完有人開了而且算好了
    (None, {"run_id": NEWER, "status": "running"}, False),
    (SEEN, {"run_id": SEEN, "status": "done"}, True),          # 查的時候那一筆舊版物理或讀不出：准重算
    (SEEN, {"run_id": SEEN, "status": "failed"}, True),
    (SEEN, {"run_id": NEWER, "status": "done"}, False),        # 審查第 2 條：查完到拿鎖之間別人的重算已經算好
    (SEEN, {"run_id": NEWER, "status": "failed"}, False),
    (SEEN, {"run_id": NEWER, "status": "running"}, False),
    (SEEN, None, False),                                       # 查的時候那一筆不見了：不猜，重新整理
))
def test_lock_only_starts_when_the_latest_baseline_run_is_still_the_one_looked_at(
        seen: str | None, latest: dict[str, object] | None, allowed: bool) -> None:
    view = ZoneResultView(zoned=True, state="none" if seen is None else "baseline_stale", can_start=True,
                          baseline_run_id=seen)
    refusal = lock_refusal(view, latest)
    assert (refusal is None) is allowed
    if latest is not None and latest["status"] == "running":
        assert refusal == {"error": "原牆基準已經在算了", "state": "running"}


@pytest.mark.parametrize(("name", "ok"), (
    ("a", True), ("A-b_9", True), ("a" * 200, True),
    ("", False), ("-a", False), ("_a", False), ("a/b", False), ("../a", False), ("a.json", False),
    ("a\n", False), ("a ", False), ("中文", False), ("a" * 201, False),
))
def test_original_scheme_id_is_an_anchored_scheme_name(name: str, ok: bool) -> None:
    if ok:
        assert DesignSettings(scheme_id="d", original_scheme_id=name).original_scheme_id == name
    else:
        with pytest.raises(ValidationError):
            DesignSettings(scheme_id="d", original_scheme_id=name)


@pytest.mark.parametrize(("baseline", "design", "text", "verdict"), (
    (2.0, 1.0, "改善 1.0000（少 50.0%）", "better"),
    (1.0, 1.25, "變差 0.2500（多 25.0%）", "worse"),
    (0.0, 0.1, "變差 0.1000（原牆是 0，不算百分比）", "worse"),
    (0.5, 0.5, "一樣", "same"),
    (1.0, 1.0 - 1e-6, "改善 1.00e-06（少 0.0%）", "better"),
    (None, 0.3, "缺分數，不比", "missing"),
    (0.3, None, "缺分數，不比", "missing"),
))
def test_change_is_design_minus_baseline_and_lower_is_better(baseline: float | None, design: float | None,
                                                             text: str, verdict: str) -> None:
    assert _change(baseline, design) == (text, verdict)


@pytest.fixture(scope="module")
def control_pair(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    return (shared_control_result(tmp_path_factory, worker_id, "wall-1"),
            shared_control_result(tmp_path_factory, worker_id, "wall-2"))


def _costs(result: SchemeResult) -> tuple[dict[str, float], float]:
    registry = load_quality_targets(config_path("quality_targets.toml"))
    row = compare_results((result,), quality_targets=registry, run_date=result.run_date).rankable[0]
    from aosr.gui.labels import LABELS
    return {LABELS[line.identity.category.value]: line.category_cost for line in row.categories}, row.total_cost


def test_improvement_numbers_equal_each_result_page_and_the_sign_flips_with_the_sides(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """逐類數字＝各自單獨排一次（結果頁同一個取法）；對調兩邊，改善變變差、一樣還是一樣。"""
    first, second = control_pair
    registry = load_quality_targets(config_path("quality_targets.toml"))
    view = improvement(first, second, registry)
    first_costs, first_total = _costs(first)
    second_costs, second_total = _costs(second)
    assert {row.category: (row.baseline, row.design) for row in view.rows} == {
        name: (f"{second_costs[name]:.4f}", f"{first_costs[name]:.4f}") for name in first_costs}
    assert view.total is not None and view.total_note == ""
    assert (view.total.baseline, view.total.design) == (f"{second_total:.4f}", f"{first_total:.4f}")
    assert view.total.verdict == ("better" if first_total < second_total else "worse")
    flipped = {"better": "worse", "worse": "better", "same": "same", "missing": "missing"}
    swapped = improvement(second, first, registry)
    assert [flipped[row.verdict] for row in view.rows] == [row.verdict for row in swapped.rows]
    assert {row.verdict for row in view.rows} >= {"better"} or {row.verdict for row in view.rows} >= {"worse"}


def test_total_sentence_says_who_wins_and_by_how_much(control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """#2163：04 第一句用的總分輸贏＝兩份總分相減（越低越好）；對調兩邊就換字。"""
    first, second = control_pair
    registry = load_quality_targets(config_path("quality_targets.toml"))
    gap = _costs(first)[1] - _costs(second)[1]
    assert abs(gap) >= 0.01
    word, other = ("好", "差") if gap < 0 else ("差", "好")
    assert improvement(first, second, registry).total_text == f"總分比原牆{word} {abs(gap):.2f}"
    assert improvement(second, first, registry).total_text == f"總分比原牆{other} {abs(gap):.2f}"


@pytest.mark.parametrize(("baseline", "design", "text"), [
    (6.342, 6.969, "總分比原牆差 0.63"), (6.314, 6.091, "總分比原牆好 0.22"), (6.0, 6.0, "總分跟原牆一樣"),
    (6.0, 6.001, "總分比原牆差（不到 0.01）"), (6.0, 5.999, "總分比原牆好（不到 0.01）")])
def test_total_sentence_never_prints_a_zero_gap(baseline: float, design: float, text: str) -> None:
    from aosr.gui.zone_result import total_words

    assert total_words(baseline, design) == text


def _verdict(design: SchemeResult, baseline: SchemeResult) -> tuple[str, str | None] | None:
    """04 第一句與最佳化材料頁照印的那一句，跟推薦哪一邊（#2166）。"""
    from aosr.gui.zone_result import wall_verdict

    registry = load_quality_targets(config_path("quality_targets.toml"))
    said = wall_verdict(design, baseline, improvement(design, baseline, registry), registry)
    return None if said is None else (said.text, said.recommend)


def test_2166_a_treatment_that_loses_to_the_original_wall_recommends_the_wall(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """總分輸給原牆就推薦維持原牆、贏了照常推薦這次貼法；差多少沿用 #2163 那一句。兩份一樣就不推薦哪一邊。"""
    first, second = control_pair
    worse, better = (first, second) if _costs(first)[1] > _costs(second)[1] else (second, first)
    gap = f"{_costs(worse)[1] - _costs(better)[1]:.2f}"
    assert _verdict(worse, better) == (f"總分比原牆差 {gap}，推薦維持原牆", "original")
    assert _verdict(better, worse) == (f"總分比原牆好 {gap}，推薦這次貼法", "design")
    twin = better.model_copy(update={"scheme": better.scheme.model_copy(update={"scheme_id": "twin"}),
                                     "candidate": better.candidate.model_copy(update={"candidate_id": "twin"})})
    assert _verdict(better, twin) == ("總分跟原牆一樣，先不推薦", None)


def test_2166_an_eliminated_treatment_keeps_its_reason_next_to_the_recommendation(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """超線被淘汰的沒有正式總分：不編差多少，淘汰原因排最前面、推薦維持原牆接在後面；原牆也被淘汰、或原牆缺類別就不推薦。"""
    first, second = control_pair
    out, clean = reevaluated(first, mismatch_db=8.0), reevaluated(second)
    assert _verdict(out, clean) == ("被淘汰（聲道音量差超線），推薦維持原牆", "original")
    assert _verdict(clean, out) == ("原牆被淘汰，總分不能比，先不推薦", None)
    assert _verdict(out, reevaluated(second, mismatch_db=8.0)) == ("被淘汰（聲道音量差超線），原牆也被淘汰，先不推薦", None)
    unjudged = reevaluated(second, missing_reverberation=(125.0,))
    assert _verdict(out, unjudged) == ("被淘汰（聲道音量差超線），總分不能比，先不推薦", None)
    assert _verdict(reevaluated(first), unjudged) == ("總分不能比，先不推薦", None)


@pytest.mark.parametrize(("state", "text", "waiting"), [
    ("running", "原牆還在算，先不推薦", True), ("none", None, False), ("failed", None, False),
    ("refused", "原牆比不出來，先不推薦", False), ("cannot_compare", "原牆比不出來，先不推薦", False), ("same", None, False)])
def test_2166_no_recommendation_while_there_is_no_original_wall_to_compare(state: str, text: str | None, waiting: bool) -> None:
    """原牆真的在算才講還在算、不推薦；還沒開始、沒算成的沒有這一句（原牆那一行自己講原因）；比不出來的不說成還在算；
    牆面跟原牆一樣就沒有這一句。"""
    from aosr.gui.zone_result_routes import with_verdict

    said = with_verdict(ZoneResultView.model_validate({"zoned": True, "state": state, "running": state == "running"}), "run").verdict
    assert (None if said is None else (said.text, said.recommend, said.waiting)) == (None if text is None else (text, None, waiting))


@pytest.mark.parametrize("state", ["none", "failed", "baseline_stale", "baseline_rejected"])
def test_2166_a_wall_that_could_be_started_again_is_not_said_to_be_computing(state: str) -> None:
    """可以由 04 自動開算，不等於已經在算：查附表本身不會開算，只開最佳化材料頁時那一句會一直掛著（審查）。"""
    from aosr.gui.zone_result_routes import with_verdict

    view = ZoneResultView.model_validate({"zoned": True, "state": state, "auto_start": True, "attempts": 1})
    assert with_verdict(view, "run").verdict is None


def test_2166_a_search_group_only_gives_way_to_the_original_wall() -> None:
    """擺位搜尋挑出來的那幾組另有自己的推薦（舊尺排的只供查閱，#2161）：輸給原牆才改推薦原牆，贏了或還在算不多推薦哪一組。"""
    from aosr.gui.zone_result import WallVerdict
    from aosr.gui.zone_result_routes import with_verdict

    def shown(verdict: WallVerdict | None, state: str) -> WallVerdict | None:
        view = ZoneResultView.model_validate({"zoned": True, "state": state, "running": state == "running", "verdict": verdict})
        return with_verdict(view, "search_candidate").verdict

    loses = WallVerdict(text="總分比原牆差 0.63，推薦維持原牆", recommend="original")
    assert shown(loses, "done") == loses
    assert shown(WallVerdict(text="總分比原牆好 0.22，推薦這次貼法", recommend="design"), "done") is None
    assert shown(None, "running") is None


def test_improvement_without_a_category_cost_shows_no_total_and_no_percent(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    first, second = control_pair
    kept = tuple(item for item in second.candidate.evaluations if item.category.value != "reverberation")
    missing = second.model_copy(update={"candidate": second.candidate.model_copy(update={"evaluations": kept})})
    view = improvement(first, missing, load_quality_targets(config_path("quality_targets.toml")))
    reverberation = next(row for row in view.rows if row.category == "殘響")
    assert (reverberation.baseline, reverberation.change, reverberation.verdict) == ("—", "缺分數，不比", "missing")
    assert view.total is None and view.total_note.startswith("總分不比：原牆基準")
    assert view.total_text == ""  # 沒有總分可比就不講輸贏


def test_improvement_refuses_results_from_different_physics(control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    first, second = control_pair
    older = second.model_copy(update={"physics_identity": "phys-v1:" + "0" * 64})
    with pytest.raises(ValueError, match="物理計算的程式或設定不同"):
        improvement(first, older, load_quality_targets(config_path("quality_targets.toml")))


def _seam(frequency_hz: float, real: float) -> dict[str, object]:
    values = {"real_pa_s_m": real, "imag_pa_s_m": -200.0, "normal_absorption": 0.5, "random_absorption": 0.4}
    return {"frequency_hz": frequency_hz, "measured": values, "base_assembly": values | {"real_pa_s_m": real + 1.0}}


def test_result_page_lists_zone_measured_seams_and_refuses_saved_ones_that_disagree(
        control_pair: tuple[SchemeResult, SchemeResult]) -> None:
    """分區的實測區也出接縫表（#1084 交下來的那一格；以前整節靜靜不出）：區對得上、端點等於表頭尾、各位置對一樣才顯示。"""
    base = control_pair[0]
    table = MeasuredImpedance.model_validate(measured())
    low, high = table.points[0].frequency_hz, table.points[-1].frequency_hz
    width, height = wall_size_m(base.scheme.scene.room_m, "x0")
    zones: dict[str, tuple[WholeWallZone | RectangleZone, ...]] = {
        wall: (WholeWallZone(area="whole_wall", material=ConstantImpedance(impedance_pa_s_m=value)),)
        for wall, value in (base.scheme.scene.impedance_pa_s_per_m_by_wall or {}).items()}
    zones["x0"] = (RectangleZone(area="rectangle", id="a", u_m=(0.0, width / 3), v_m=(0.0, height), material=table),
                   RectangleZone(area="rectangle", id="b", u_m=(width / 3, width), v_m=(0.0, height), material=OTHER))
    scene = base.scheme.scene.model_copy(update={"surface_zones_by_wall": zones, "impedance_pa_s_per_m_by_wall": None})
    seams = TypeAdapter(ZoneSeamTable).validate_python({"x0": {"a": [_seam(low, 400.0), _seam(high, 800.0)]}})

    def result_with(tables: Sequence[object]) -> SchemeResult:
        pairs = tuple(pair.model_copy(update={"measured_seams_by_zone": table_}) for pair, table_ in zip(base.pairs, tables))
        return base.model_copy(update={"scheme": base.scheme.model_copy(update={"scene": scene}), "pairs": pairs})

    view = build_measured_view(result_with([seams] * len(base.pairs)))
    assert view is not None and [item.wall_name for item in view] == ["前牆（a 區）"]
    assert view[0].header_lines[0].startswith(f"前牆 a 區：實測表涵蓋 {low:g}–{high:g} Hz")
    assert view[0].rows[0] == (f"{low:g} Hz", "阻抗實部（Pa·s/m）", "400", "401", "1")
    assert APPROXIMATE_LINE not in view[0].header_lines
    # 沒有虛部的表（材料庫轉物理補 0，#1082 段 2-3d 搜尋匯出的就是這一份）：表頭第二行標「近似」。
    real_only = table.model_copy(update={"points": tuple(point.model_copy(update={"imag_pa_s_m": 0.0}) for point in table.points)})
    zones["x0"] = (zones["x0"][0].model_copy(update={"material": real_only}), zones["x0"][1])
    scene = base.scheme.scene.model_copy(update={"surface_zones_by_wall": zones, "impedance_pa_s_per_m_by_wall": None})
    approximate = build_measured_view(result_with([seams] * len(base.pairs)))
    assert approximate is not None and approximate[0].header_lines[1] == APPROXIMATE_LINE
    moved = TypeAdapter(ZoneSeamTable).validate_python({"x0": {"a": [_seam(low + 1, 400.0), _seam(high, 800.0)]}})
    other = TypeAdapter(ZoneSeamTable).validate_python({"x0": {"a": [_seam(low, 401.0), _seam(high, 800.0)]}})
    wrong = TypeAdapter(ZoneSeamTable).validate_python({"x0": {"b": [_seam(low, 400.0), _seam(high, 800.0)]}})
    for tables, words in (([moved] * len(base.pairs), "端點與實測表不一致"),
                          ([seams] + [other] * (len(base.pairs) - 1), "各位置對保存的逐區接縫不一致"),
                          ([wrong] * len(base.pairs), "與方案的實測區不一致"),
                          ([None] * len(base.pairs), "與方案的實測區不一致")):
        with pytest.raises(ValueError, match=words):
            build_measured_view(result_with(tables))


def test_unreadable_user_library_falls_back_to_builtin_names_and_says_so_in_chinese(tmp_path: Path) -> None:
    """#1119：使用者材料庫讀不進來時，結果頁逐區表只比內建材料、附表照講一句（中文欄位），不讓整頁失敗。"""
    deps = cast(ZoneResultDeps, SimpleNamespace(data_dir=tmp_path))
    assert _names(deps) == (builtin_entries(), ())
    user_library_path(tmp_path).write_text("{", encoding="utf-8")
    entries, notes = _names(deps)
    assert entries == builtin_entries() and notes == ("使用者材料庫讀不進來，材料名字只比內建材料：使用者材料庫不是有效的 JSON",)
    user_library_path(tmp_path).write_text(json.dumps({"schema_version": "aosr.material_library.v1", "materials": [{}]}),
                                           encoding="utf-8")
    (note,) = _names(deps)[1]
    assert note.startswith("使用者材料庫讀不進來，材料名字只比內建材料：") and "Field required" not in note


# ---- 結果頁看得出實測還是模擬、出處在名字底下、實測表收起來（#1082 段 2-9）----

def _measured_rows(entry: FixedEntry) -> dict[str, ZoneRow]:
    material = entry.surface_material()
    design = with_x0(split_x0(material, mounted(original_x0())))
    return {row.zone: row for row in zone_rows(derive_baseline(design), None, design, library=(*builtin_entries(), entry))
            if row.wall == "前牆"}


def _tags(row: ZoneRow, side: Literal["design", "baseline"] = "design") -> list[tuple[str, str]]:
    facts = row.design_facts if side == "design" else row.baseline_facts
    return [(tag.code, tag.text) for tag in facts.tags]


def test_zone_rows_tag_measured_and_simulated_and_lift_the_source_out_of_the_table() -> None:
    """抓 109 示範的結果頁：實測表那一列沒有「實測」標語、出處埋在逐列數字最後（約第 32,000 px）；
    搜尋貼上去的層也看不出是模擬的。標語照材料頁同一條規則（``library.impedance_basis``）。"""
    entry = _lab_entry()
    assert entry.surface_material() == MeasuredImpedance.model_validate(measured())
    rows = _measured_rows(entry)
    a, b = rows["a"], rows["b"]
    assert _tags(a) == [("measured", "實測")]
    assert (a.design_facts.source, a.design_facts.links) == ("阻抗管實測（考卷），樣品 30 mm", ("https://example.org/lab-table",))
    assert a.design_facts.conditions == "阻抗管，垂直入射，樣品厚 30 mm"
    assert a.design_facts.table == "實測阻抗表 2 列，涵蓋 100–1000 Hz"
    assert len(a.design_facts.table_rows) == 2 and a.design_facts.table_rows[0].startswith("100 Hz：")
    # 參數那一格只留摘要與底構造，逐列數字搬到自己那一層。
    assert "100 Hz：" not in a.design_detail and "1000 Hz：" not in a.design_detail
    assert "100–1000 Hz，2 列" in a.design_detail and "底構造" in a.design_detail
    assert _tags(b) == [("simulated", "模擬")]
    assert b.design_facts.tags[0].title.startswith("模擬")
    assert _tags(b, "baseline") == [("approximate", "近似")]
    assert not b.design_facts.table_rows and b.design_facts.source == ""


def test_a_table_without_imaginary_part_is_also_tagged_approximate() -> None:
    """實測表沒有虛部（虛部當 0 算）：材料頁那一格寫「近似」，結果頁兩個都標（看得出是實測表、也看得出是近似）。"""
    assert _tags(_measured_rows(_lab_entry(imaginary=False))["a"]) == [("measured", "實測"), ("approximate", "近似")]


def test_a_table_the_library_no_longer_has_still_shows_its_own_conditions() -> None:
    """材料庫那一筆改了或刪了：出處與網址只住在材料庫那一筆，照方案裡那張表自己帶的量測出處與條件講，不冒稱材料庫的出處；
    缺不缺虛部也只有材料庫那一筆知道：只標「實測」、滑過去講看不出來，不猜「近似」。"""
    material = _lab_entry().surface_material()
    design = with_x0(split_x0(material, mounted(original_x0())))
    (a,) = [row for row in zone_rows(derive_baseline(design), None, design) if (row.wall, row.zone) == ("前牆", "a")]
    assert _tags(a) == [("measured", "實測")] and a.design_facts.tags[0].title.endswith(UNMATCHED_TABLE_NOTE)
    assert (a.design_facts.source, a.design_facts.links) == ("", ())
    assert a.design_facts.conditions == "阻抗管，垂直入射，樣品厚 30 mm"


def test_baseline_runs_are_shared_by_content_tail_only_when_this_entry_started_them() -> None:
    """#1128：同一份內容的原牆基準（代號尾巴相同）跨名字共用；但只收原牆基準入口開的那幾筆（記了 zone_baseline_for），
    名字剛好長得像基準的一般計算不算；尾巴不同、沒有尾巴、代號不是字串都不收。"""
    baseline = "room-part2d-orig-3d07ea99"
    entry = {"zone_baseline_for": "c" * 32}
    assert same_content({"scheme_id": baseline}, baseline)
    assert same_content({"scheme_id": "room-search-0123abcd-orig-3d07ea99"} | entry, baseline)
    assert same_content({"scheme_id": "scheme-orig-3d07ea99"} | entry, baseline)
    assert not same_content({"scheme_id": "room-search-0123abcd-orig-3d07ea99"}, baseline)  # 一般計算、名字像基準
    assert not same_content({"scheme_id": "room-orig-2e112e4e"} | entry, baseline)
    assert not same_content({"scheme_id": "room-part2d"} | entry, baseline)
    assert not same_content({"scheme_id": None, "zone_baseline_for": "c" * 32}, baseline)
    assert not same_content({"scheme_id": "room-orig-3d07ea99"} | entry, "plain-name")


def _wait_finished(jobs: JobManager, run_id: str) -> None:
    import time
    deadline = time.monotonic() + 60
    while jobs.get(run_id)["status"] == "running":
        assert time.monotonic() < deadline, "假計算程式一分鐘內沒結束"
        time.sleep(0.05)


def test_starting_or_rerunning_a_zoned_design_from_the_web_also_starts_its_baseline_once(tmp_path: Path) -> None:
    """原牆自動算（KKT 12-01）：結果頁「用現在的程式重算」、首頁開算分區設計，各自都同時開原牆基準（記上是哪一跑的）；
    同內容的那一份還在算就不開第二份；每一區都跟原牆一樣的方案只開設計那一跑。先考重算（那時還沒有別的一份可沿用），
    再考首頁開算（換一份內容不同的設計）。計算程式等放行檔才結束，只看開了幾筆。"""
    import sys
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    for name in ("runs", "results", "schemes"):
        (tmp_path / name).mkdir()
    waits = ("import sys, time; from pathlib import Path\n"
             "release = next(up for up in Path(sys.argv[1]).resolve().parents if (up / 'runs').is_dir()) / 'release'\n"
             "deadline = time.monotonic() + 60\n"
             "while not release.exists() and time.monotonic() < deadline: time.sleep(0.02)")
    design, unchanged = design_scheme(), small_scheme()
    harder = original_x0().model_copy(update={"impedance_pa_s_m": original_x0().impedance_pa_s_m * 2})
    other = Scheme.model_validate(with_x0(split_x0(mounted(harder), harder)).model_dump(mode="json")
                                  | {"scheme_id": "zone-design-other"})  # 原牆不同：基準內容不同，不共用
    for scheme in (other, unchanged):
        (tmp_path / "schemes" / f"{scheme.scheme_id}.json").write_text(scheme.model_dump_json(), encoding="utf-8")

    def baselines() -> list[dict[str, object]]:
        found = [json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / "runs").glob("*.json")]
        return [record for record in found if "zone_baseline_for" in record]

    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, runner=(sys.executable, "-c", waits)))
    try:
        with TestClient(app, base_url="http://localhost") as client:
            (tmp_path / "results" / f"{'d' * 32}.json").write_text(
                json.dumps({"scheme": design.model_dump(mode="json")}), encoding="utf-8")
            rerun = client.post(f"/api/results/{'d' * 32}/rerun", json={})
            assert rerun.status_code == 200, rerun.text
            (made,) = baselines()
            assert (made["scheme_id"], made["zone_baseline_for"]) == (derive_baseline(design).scheme.scheme_id,
                                                                      rerun.json()["run_id"])
            assert client.post(f"/api/results/{'d' * 32}/rerun", json={}).status_code == 200
            assert len(baselines()) == 1  # 還在算：不開第二份
            started = client.post("/api/runs", json={"scheme_id": other.scheme_id})
            assert started.status_code == 200, started.text
            assert [(record["scheme_id"], record["zone_baseline_for"]) for record in baselines()
                    if record["scheme_id"] != made["scheme_id"]] == [
                (derive_baseline(other).scheme.scheme_id, started.json()["run_id"])]
            assert client.post("/api/runs", json={"scheme_id": unchanged.scheme_id}).status_code == 200
            assert len(baselines()) == 2
    finally:
        (tmp_path / "release").touch()


def test_a_result_with_a_doctored_scheme_id_never_reads_settings_outside_the_designs_folder(tmp_path: Path) -> None:
    """結果檔裡的方案代號可能被動過（../）：設計設定只存給合格代號，這種代號當沒有設定，不拿它組路徑去讀（astra #3）。"""
    from aosr.gui.zone_result_routes import BaselineDeps, _settings
    (tmp_path / "designs").mkdir()
    (tmp_path / "evil.json").write_text("not json", encoding="utf-8")  # 真被讀到會因讀不出來而拒收
    deps = BaselineDeps(tmp_path, cast(JobManager, None), CAPABILITIES, DIRECTIVITY, "phys")
    doctored = design_scheme().model_copy(update={"scheme_id": "../evil"})
    assert _settings(deps, doctored) is None


@pytest.mark.parametrize(("state", "status", "attempts", "auto"), [
    ("none", None, 0, True), ("baseline_stale", "done", 0, True), ("baseline_stale", "done", 2, False), ("failed", "failed", 1, True),
    ("baseline_rejected", "done", 1, True), ("failed", "failed", 2, False), ("baseline_rejected", "done", 2, False),
    ("failed", "stopped", 1, False), ("running", "running", 1, False), ("done", "done", 1, False),
    ("design_stale", None, 0, False), ("refused", None, 0, False), ("same", None, 0, False)])
def test_the_page_starts_the_baseline_itself_only_while_it_has_not_failed_twice_or_been_stopped(
        state: str, status: str | None, attempts: int, auto: bool) -> None:
    """自己開的條件：還沒有、沒算成、拿不來比、舊版物理，而且這一版物理開過的次數（attempts_so_far）還沒到 2；
    使用者停掉的不開；其餘不開。"""
    from aosr.gui.zone_result_routes import Found, auto_allowed
    found = None if status is None else Found({"status": status})
    assert auto_allowed(cast(Literal["none"], state), found, attempts) is auto


def test_attempts_take_the_largest_count_over_every_record_of_the_same_content(tmp_path: Path) -> None:
    """頁面跟著較舊那筆算好的走時，較新那幾筆沒算成的次數照樣算進來（astra #1）；只算這一版物理開的（舊版物理、
    沒記物理身分的舊紀錄不算，物理換了重新數，astra 複查 B），沒記次數算 1、別份內容不算。"""
    from aosr.gui.zone_result_routes import BaselineDeps, attempts_so_far
    (tmp_path / "runs").mkdir()
    jobs = JobManager(tmp_path, (sys_executable(), "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    deps = BaselineDeps(tmp_path, jobs, CAPABILITIES, DIRECTIVITY, "phys")
    baseline_id = derive_baseline(design_scheme()).scheme.scheme_id
    assert attempts_so_far(deps, baseline_id) == 0
    for run_id, fields in (("a" * 32, {"scheme_id": baseline_id, "status": "done", "physics_identity": "phys"}),
                           ("b" * 32, {"scheme_id": baseline_id, "status": "failed", "attempt": 2, "physics_identity": "phys"}),
                           ("c" * 32, {"scheme_id": "other-orig-12345678", "status": "failed", "attempt": 5,
                                       "physics_identity": "phys"}),
                           ("d" * 32, {"scheme_id": baseline_id, "status": "failed", "attempt": 7, "physics_identity": "old"}),
                           ("e" * 32, {"scheme_id": baseline_id, "status": "failed", "attempt": 9})):
        (tmp_path / "runs" / f"{run_id}.json").write_text(json.dumps({"run_id": run_id} | fields), encoding="utf-8")
    assert attempts_so_far(deps, baseline_id) == 2
    (tmp_path / "runs" / f"{'b' * 32}.json").unlink()
    assert attempts_so_far(deps, baseline_id) == 1


def test_a_page_retry_records_the_next_attempt_and_the_cap_is_counted_again_inside_the_lock(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """頁面自己開（POST）：上一筆這一版物理開的第 1 次沒算成，新開的那一筆記 attempt 2 與物理身分（astra 複查考卷缺口）；
    鎖外看到的附表還說可以開、鎖裡數到已經 2 次就不開（兩個請求交錯，astra 複查 A）；舊版物理開的不算次數。"""
    from aosr.gui import zone_result_routes
    from aosr.gui.zone_result_routes import ZoneResultDeps, ZoneResultHandlers
    (tmp_path / "runs").mkdir()
    (tmp_path / "results").mkdir()
    jobs = JobManager(tmp_path, (sys_executable(), "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    deps = ZoneResultDeps(tmp_path, jobs, CAPABILITIES, DIRECTIVITY, "phys", lambda: False,
                          lambda: cast(JSONResponse, None), lambda *_: cast(LoadedResult, None))
    baseline = derive_baseline(design_scheme())
    failed = "f" * 32

    def record(run_id: str, **fields: object) -> None:
        (tmp_path / "runs" / f"{run_id}.json").write_text(json.dumps(
            {"run_id": run_id, "scheme_id": baseline.scheme.scheme_id, "status": "failed", "started_at": 1.0,
             "zone_baseline_for": "d" * 32, "exit_code": 1, "stderr_path": str(tmp_path / "runs" / f"{run_id}.stderr")}
            | fields), encoding="utf-8")

    record("0" * 32, attempt=5, physics_identity="old")
    record(failed, attempt=1, physics_identity="phys", started_at=2.0)
    view = ZoneResultView(zoned=True, state="failed", can_start=True, auto_start=True, attempts=1, baseline_run_id=failed)
    monkeypatch.setattr(ZoneResultHandlers, "_view", lambda _self, _run_id: (view, baseline))
    handlers = ZoneResultHandlers(deps)
    code, started = handlers._start("d" * 32, failed)
    assert code == 200, started
    made = jobs.read_state(str(started["run_id"]))
    assert (made["attempt"], made["physics_identity"], made["zone_baseline_for"]) == (2, "phys", "d" * 32)
    _wait_finished(jobs, str(started["run_id"]))
    # 鎖外那一份附表是開之前看的（還說可以開、還是跟著第 1 次那一筆）：鎖裡最新那一筆換了，就照過期請求拒收；
    # 就算最新那一筆剛好還是它（另一個請求看到的同一份），鎖裡數到 2 次也不開。
    monkeypatch.setattr(zone_result_routes, "lock_refusal", lambda _view, _latest: None)
    code, refused = handlers._start("d" * 32, failed)
    assert code == 409, refused
    assert len(list((tmp_path / "runs").glob("*.json"))) == 3


def sys_executable() -> str:
    import sys
    return sys.executable


def test_adopting_a_zoned_design_starts_its_baseline_once_and_not_for_an_unchanged_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第三階段「拿去算結果頁」同時開原牆基準：開一份、記上是哪一跑的基準；同內容的還在算、或有一筆算好可比就不開第二份；
    算完卻拿不來比（結果讀不出）要再開；壞掉的紀錄跳過不爆；每一區都跟原牆一樣（沒東西可比）的設計不開。
    計算程式等放行檔出現才寫一份空結果，只看開了幾筆、記了什麼。"""
    import sys

    from aosr.gui import zone_result_routes
    from aosr.gui.zone_result_routes import BaselineDeps, start_baseline_alongside
    for name in ("runs", "results", "schemes", "designs"):
        (tmp_path / name).mkdir()
    writes = ("import sys, time; from pathlib import Path; release = Path(sys.argv[1]).parents[2] / 'release'; "
              "deadline = time.monotonic() + 60\n"
              "while not release.exists() and time.monotonic() < deadline: time.sleep(0.02)\n"
              "Path(sys.argv[sys.argv.index('--out') + 1]).write_text('{}')")
    jobs = JobManager(tmp_path, (sys.executable, "-c", writes), "a" * 40, config_path("capabilities.toml"))
    deps = BaselineDeps(tmp_path, jobs, CAPABILITIES, DIRECTIVITY, "phys-v1:" + "0" * 64)
    design = design_scheme()
    first = start_baseline_alongside(deps, design, "d" * 32)
    assert first is not None
    state = jobs.read_state(first)
    assert state["scheme_id"] == derive_baseline(design).scheme.scheme_id and state["zone_baseline_for"] == "d" * 32
    assert start_baseline_alongside(deps, design, "e" * 32) is None
    assert [path.stem for path in (tmp_path / "runs").glob("*.json")] == [first]
    # 較晚開的同內容那筆失敗了，較早那筆還在算：頁面跟著還在算的那筆走（自動去重也是看它）。
    failed = {**jobs.read_state(first), "run_id": "b" * 32, "status": "failed", "exit_code": 1,
              "started_at": float(str(state["started_at"])) + 1.0}
    (tmp_path / "runs" / f"{'b' * 32}.json").write_text(json.dumps(failed), encoding="utf-8")
    baseline_id = derive_baseline(design).scheme.scheme_id
    assert (zone_result_routes._latest_run(deps, baseline_id) or {}).get("run_id") == first
    assert start_baseline_alongside(deps, design, "e" * 32) is None
    (tmp_path / "release").touch()
    _wait_finished(jobs, first)
    second = start_baseline_alongside(deps, design, "e" * 32)
    assert second is not None and second != first
    _wait_finished(jobs, second)
    monkeypatch.setattr(zone_result_routes, "_usable_result", lambda _deps, run_id, _baseline: run_id == first)
    assert start_baseline_alongside(deps, design, "e" * 32) is None
    monkeypatch.setattr(zone_result_routes, "_usable_result", lambda _deps, _run_id, _baseline: False)
    broken = {key: value for key, value in jobs.read_state(first).items() if key != "stderr_path"}
    (tmp_path / "runs" / f"{'c' * 32}.json").write_text(json.dumps({**broken, "run_id": "c" * 32}), encoding="utf-8")
    third = start_baseline_alongside(deps, design, "e" * 32)
    assert third is not None
    _wait_finished(jobs, third)
    unchanged = small_scheme()
    assert start_baseline_alongside(deps, unchanged, "f" * 32) is None
