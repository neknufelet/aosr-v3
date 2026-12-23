"""#1342 02「搜擺位結果」的資料（src/aosr/gui/placement_rows.py）：收斂、細算前幾組、選中那一組的座位頻響與早期反射，
每一個數字都要回到細算結果檔自己存的那一份（控制組結果，考卷用 _gui_best_cases 的搜尋樣本）。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, cast

import pytest

from aosr.gui.placement_rows import PlacementRefused, placement_detail, placement_rows
from aosr.gui.result_view import frequency_responses_for
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.contract import QualityCategory
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from tests.engine._gui_best_cases import best_result as best_result, best_store, reevaluated, run_in_page

Record = dict[str, object]


def _payload(result: SchemeResult, category: QualityCategory) -> object:
    return next(item.payload for item in result.candidate.evaluations if item.category == category)


def test_rows_and_convergence_come_from_the_ledgers(tmp_path: Path, best_result: SchemeResult) -> None:
    """抓前幾組沒照細算帳、三個距離沒照搜尋帳、低頻與反射數字不是結果檔存的那一份（兩支取較差）。"""
    store = best_store(tmp_path, best_result, refined=0)
    data = placement_rows(store.path)
    assert data["trials"] == [[0, 0.5]]
    assert data["best_trial"] == 0
    row, = cast(list[Record], data["rows"])
    assert row["trial"] == 0 and row["total"] == 0.25
    assert row["params"] == {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0}
    low = _payload(best_result, QualityCategory.LOW_FREQUENCY_RESPONSE)
    if isinstance(low, LowFrequencyResponsePayload):
        assert low.evaluation.payload is not None
        assert row["ripple_db"] == max(low.primary_ripple_rms_db)
        assert row["seats_db"] == max(curve.seat_rms_db for curve in low.evaluation.payload.curves)
    else:  # 控制組沒算低頻有限元素：這一類沒有酬載就空著，不補 0
        assert row["ripple_db"] is None and row["seats_db"] is None
    reflections = _payload(best_result, QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(reflections, ReflectionsAndEchoPayload)
    assert row["reflection_db"] == max(path.broadband_level_db for channel in reflections.channels if channel.is_primary
                                       for path in channel.reflections
                                       if path.within_window and path.broadband_level_db is not None)


def test_no_refinement_yet_lists_only_the_convergence(tmp_path: Path, best_result: SchemeResult) -> None:
    store = best_store(tmp_path, best_result)
    data = placement_rows(store.path)
    assert data["rows"] == [] and data["trials"] == [[0, 0.5]]
    with pytest.raises(PlacementRefused, match="還沒有細算結果"):
        placement_detail(store.path, 0)


@pytest.mark.parametrize(("refined", "trial", "wall"), [("baseline", None, "y0"), (0, 0, "x0")])
def test_detail_retains_the_front_wall_for_each_kind_of_placement(
    tmp_path: Path, best_result: SchemeResult, refined: int | Literal["baseline"], trial: int | None, wall: str,
) -> None:
    """原方案從存下的座位辨識前牆，候選帶回該場設定（這場選 x0）。"""
    document = best_result.scheme.model_dump(mode="json")
    room = document["scene"]["room_m"]
    room["Lx"], room["Ly"] = room["Ly"], room["Lx"]
    for speaker in document["speakers"].values():
        speaker["x"], speaker["y"] = speaker["y"], speaker["x"]
    for point in document["receiver_set"]["points"]:
        x, y, z = point["position_m"]
        point["position_m"] = (y, x, z)
    result = best_result.model_copy(update={"scheme": Scheme.model_validate(document)})
    store = best_store(tmp_path, result, refined=refined)
    placed = cast(Record, placement_detail(store.path, trial)["placed"])
    assert placed.get("front_wall") == wall


def test_detail_seat_curves_average_the_two_speakers_and_list_primary_reflections(tmp_path: Path, best_result: SchemeResult) -> None:
    """抓周圍座位沒列、主位不在第一條、左右兩支不是能量平均、超出 20～200 Hz 的點沒拿掉、反射混進周圍座位或窗外的。"""
    store = best_store(tmp_path, best_result, refined=0)
    detail = placement_detail(store.path, 0)
    curves = cast(list[Record], detail["curves"])
    scheme = best_result.scheme
    assert [curve["receiver"] for curve in curves][0] == scheme.receiver_set.primary.receiver_id
    assert {curve["receiver"] for curve in curves} == {point.receiver_id for point in scheme.receiver_set.points}
    responses = [item for item in frequency_responses_for(scheme, best_result.pairs) if item.receiver_id == curves[0]["receiver"]]
    first = cast(list[list[float]], curves[0]["points"])[0]
    levels = [point.level_db for item in responses for point in item.points
              if point.frequency_hz == first[0] and point.level_db is not None]
    assert first[0] >= 20 and math.isclose(first[1], 10 * math.log10(sum(10 ** (db / 10) for db in levels) / len(levels)))
    assert all(20 <= point[0] <= 200 for curve in curves for point in cast(list[list[float]], curve["points"]))
    reflections = cast(Record, detail["reflections"])
    payload = _payload(best_result, QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    expected = sum(1 for channel in payload.channels if channel.is_primary for path in channel.reflections
                   if path.within_window and path.broadband_level_db is not None)
    assert len(cast(list[Record], reflections["paths"])) == expected
    assert reflections["window_ms"] == payload.window_upper_ms
    assert isinstance(reflections["flutter"], list)
    with pytest.raises(PlacementRefused, match="沒有細算結果"):
        placement_detail(store.path, 5)


def test_detail_names_furniture_reflections_in_chinese(tmp_path: Path, best_result: SchemeResult) -> None:
    """老闆 12-06：02 早期反射圖把打到家具的那一條寫成英文「furniture」。家具那一面要寫「家具」（跟結果頁同一個叫法）。"""
    payload = _payload(best_result, QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    index = next(number for number, channel in enumerate(payload.channels) if channel.is_primary)
    channel = payload.channels[index]
    hit = next(number for number, path in enumerate(channel.reflections)
               if path.within_window and path.broadband_level_db is not None and path.order == 1)
    paths = list(channel.reflections)
    paths[hit] = paths[hit].model_copy(update={"wall_sequence": ("furniture",)})
    channels = list(payload.channels)
    channels[index] = channel.model_copy(update={"reflections": tuple(paths)})
    evaluations = tuple(item.model_copy(update={"payload": payload.model_copy(update={"channels": tuple(channels)})})
                        if item.category == QualityCategory.REFLECTIONS_AND_ECHO else item
                        for item in best_result.candidate.evaluations)
    result = best_result.model_copy(update={"candidate": best_result.candidate.model_copy(update={"evaluations": evaluations})})
    store = best_store(tmp_path, result, refined=0)
    walls = [wall for path in cast(list[Record], cast(Record, placement_detail(store.path, 0)["reflections"])["paths"])
             for wall in cast(list[str], path["walls"])]
    assert "家具" in walls
    assert "furniture" not in walls


def _b_unmeasurable_flutter(result: SchemeResult) -> SchemeResult:
    from aosr.scoring.contract import MetricState, ReasonCode
    from aosr.scoring.reflections_contract import MetricCell

    payload = _payload(result, QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    pair = payload.wall_pairs[0]
    band = next(band for band in pair.bands if band.nominal_center_hz == 500)
    missing = MetricCell(value=None, state=MetricState.UNAVAILABLE,
                         reason_codes=(ReasonCode.T20_BAND_UNAVAILABLE,))
    pair = pair.model_copy(update={"bands": (band.model_copy(update={"room_t20_s": missing}),)})
    payload = payload.model_copy(update={"wall_pairs": (pair,), "flutter_alert_band_centers_hz": (500,)})
    evaluations = tuple(item.model_copy(update={"payload": payload})
                        if item.category is QualityCategory.REFLECTIONS_AND_ECHO else item
                        for item in result.candidate.evaluations)
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": evaluations})})


def test_b_6_08_unmeasurable_flutter_is_reported(best_result: SchemeResult) -> None:
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui.placement_rows import _reflections

    changed = _b_unmeasurable_flutter(best_result)
    detail = _reflections({"candidate": changed.candidate, "scheme": changed.scheme},
                          load_quality_targets(config_path("quality_targets.toml")).purpose(changed.scheme.purpose))
    assert detail.get("flutter_unassessed_bands") == 1
    assert detail.get("flutter_evaluated") is False


def test_b_6_11_ties_keep_the_first_refined_winner(tmp_path: Path, best_result: SchemeResult) -> None:
    from aosr.search.refine import RefineLedger, RefineRow
    from aosr.search.refine_run import _progress, header_for
    from aosr.search.store import refine_result_name

    store = best_store(tmp_path, best_result)
    store.ensure_refine_dir()
    rows = tuple(RefineRow(round=1, trial_number=trial, result_file=refine_result_name(trial),
                           outcome="scored", total_cost=0.5, seconds=1.0) for trial in (9, 2))
    book = RefineLedger.create(store.refine_ledger_path, header_for(store))
    for row in rows:
        book.append(row)
        store.refine_result_path(row.trial_number).write_text(best_result.model_dump_json(), encoding="utf-8")
    first = cast(list[Record], placement_rows(store.path)["rows"])[0]
    assert first["trial"] == _progress(rows, 1).best == 9


def test_b_6_13_reflections_return_each_zone_threshold(best_result: SchemeResult) -> None:
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui.placement_rows import _reflections
    from aosr.scoring.direction_zones import DirectionZone

    purpose = load_quality_targets(config_path("quality_targets.toml")).purpose(best_result.scheme.purpose)
    thresholds = {"front": -10.0, "lateral": -15.0, "rear": -18.0, "vertical": -21.0}
    purpose = purpose.model_copy(update={"setting": tuple(entry.model_copy(update={"value": thresholds[zone]})
        if (zone := entry.key.removeprefix("reflections_and_echo.zone_threshold_db.")) in thresholds else entry
        for entry in purpose.setting)})
    payload = _payload(best_result, QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    channel = next(channel for channel in payload.channels if channel.is_primary)
    path = next(path for path in channel.reflections if path.within_window and path.broadband_level_db is not None)
    path = path.model_copy(update={"zone": DirectionZone.FRONT, "broadband_level_db": -12.0})
    payload = payload.model_copy(update={"channels": (channel.model_copy(update={"reflections": (path,)}),)})
    candidate = best_result.candidate.model_copy(update={"evaluations": tuple(item.model_copy(update={"payload": payload})
        if item.category is QualityCategory.REFLECTIONS_AND_ECHO else item for item in best_result.candidate.evaluations)})
    detail = _reflections({"candidate": candidate, "scheme": best_result.scheme}, purpose)
    assert cast(list[Record], detail["paths"])[0]["over"] is False
    assert detail.get("thresholds_db") == thresholds
    assert detail.get("threshold_db") is None


def test_b_6_17_silent_channel_stays_in_the_energy_average(best_result: SchemeResult) -> None:
    from aosr.gui.placement_rows import _seat_curves

    primary = best_result.scheme.receiver_set.primary.receiver_id
    pairs = []
    for pair in best_result.pairs:
        assert pair.report.points is not None
        points = (pair.report.points[0].model_copy(update={
            "frequency_hz": 100.0, "total_energy": 1.0 if pair.role == "left" else 0.0}),)
        pairs.append(pair.model_copy(update={"report": pair.report.model_copy(update={"points": points})}))
    responses = frequency_responses_for(best_result.scheme, tuple(pairs))
    assert any(point.level_db is None for row in responses for point in row.points)
    document = best_result.model_dump(mode="python") | {"pairs": tuple(pairs)}
    curves = _seat_curves(document)
    row = next(row for row in curves if row["receiver"] == primary)
    seat_points = cast(list[list[float]], row["points"])
    assert seat_points[0][0] == 100.0
    assert seat_points[0][1] == pytest.approx(10.0 * math.log10(0.5))


@pytest.mark.parametrize("same_threshold", [False, True])
def test_b_6_13_browser_draws_zone_threshold_lines(tmp_path: Path, same_threshold: bool) -> None:
    from playwright.sync_api import sync_playwright
    from aosr.gui.app import STATIC

    source = (STATIC / "search_results.js").read_text(encoding="utf-8")
    assert source.endswith("})();\n")
    exposed = source.removesuffix("})();\n") + "window.bReflectionChart = reflectionChart;\n})();\n"
    thresholds = {zone: -10.0 if same_threshold else value for zone, value in
                  zip(("front", "lateral", "rear", "vertical"), (-10.0, -15.0, -18.0, -21.0), strict=True)}
    with sync_playwright() as runner:
        with runner.chromium.launch() as browser:
            page = browser.new_page(viewport={"width": 900, "height": 360})
            page.set_content('<div id="pr-refl-sum"></div><div id="pr-refl"></div>')
            page.add_script_tag(content=exposed)
            page.evaluate("data => window.bReflectionChart(data)", {
                "error": "", "paths": [], "flutter": [], "window_ms": 20.0,
                "threshold_db": -10.0, "thresholds_db": thresholds,
                "threshold_labels": {"front": "前方", "lateral": "側向", "rear": "後方", "vertical": "上下方"}})
            lines = page.locator('#pr-refl line[stroke-dasharray]')
            assert lines.count() == (1 if same_threshold else 4)
            assert len(set(lines.evaluate_all("nodes => nodes.map(node => node.getAttribute('y1'))"))) == lines.count()
            page.screenshot(path=str(tmp_path / "thresholds.png"))


_FIX_PLOT_DOM = r"""
const fs = require("node:fs"), vm = require("node:vm");
class Element {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.textContent = ""; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this.textContent = ""; }
  addEventListener() {}
}
const boxes = Object.fromEntries(["pr-lf", "pr-refl", "pr-refl-sum"].map(id => [id, new Element("div")]));
globalThis.document = {getElementById: id => boxes[id], createElementNS: (_, tag) => new Element(tag),
  documentElement: new Element("html"), body: {dataset: {}}};
globalThis.window = {addEventListener() {}};
globalThis.getComputedStyle = () => ({getPropertyValue: () => ""});
const source = fs.readFileSync(process.argv[1], "utf8"), end = source.lastIndexOf("})();");
if (end < 0) throw new Error("找不到繪圖程式入口");
vm.runInThisContext(source.slice(0, end) + "window.fixCharts = {lowChart, reflectionChart};\n})();");
const data = JSON.parse(fs.readFileSync(0, "utf8"));
window.fixCharts[data.chart](data.input);
process.stdout.write(JSON.stringify(boxes));
"""


def _fix_render(chart: str, data: object) -> Record:
    import json
    import subprocess
    from aosr.gui.app import STATIC
    from aosr.runtime import child_process_env
    from tests.engine._cpu_pins import forward_cpu_pins

    done = subprocess.run(["node", "-e", _FIX_PLOT_DOM, str(STATIC / "search_results.js")],
        input=json.dumps({"chart": chart, "input": data}), env=forward_cpu_pins(child_process_env()),
        capture_output=True, text=True, check=True)
    parsed: object = json.loads(done.stdout)
    assert isinstance(parsed, dict)
    return cast(Record, parsed)


def _fix_zero_document(result: SchemeResult, mode: str) -> Record:
    primary = result.scheme.receiver_set.primary.receiver_id
    pairs = []
    for pair in result.pairs:
        assert pair.report.points is not None
        def energy(frequency: float) -> float:
            if mode == "primary-zero":
                return 0.0 if pair.receiver_id == primary else 1.0
            return 0.0 if mode == "all-zero" or frequency == 100.0 else 1.0
        points = tuple(pair.report.points[0].model_copy(update={"frequency_hz": f, "total_energy": energy(f)})
                       for f in (100.0, 125.0))
        pairs.append(pair.model_copy(update={"report": pair.report.model_copy(update={"points": points})}))
    return result.model_dump(mode="python") | {"pairs": tuple(pairs)}


@pytest.mark.parametrize("mode", ["all-zero", "primary-zero", "one-zero-point"])
def test_fix_6_17_zero_points_are_present_but_unmeasurable(best_result: SchemeResult, mode: str) -> None:
    from aosr.gui.placement_rows import _seat_curves

    curves = _seat_curves(_fix_zero_document(best_result, mode))
    primary = next(curve for curve in curves if curve["primary"])
    points = cast(list[list[float | None]], primary["points"])
    assert points[0] == [100.0, None]
    assert points[1] == [125.0, 0.0 if mode == "one-zero-point" else None]


def _fix_plot_nodes(node: Record) -> list[Record]:
    children = cast(list[Record], node["children"])
    return [node, *(part for child in children for part in _fix_plot_nodes(child))]


@pytest.mark.parametrize("mode", ["all-zero", "primary-zero", "one-zero-point"])
def test_fix_6_17_plot_does_not_invent_missing_data_or_nan(mode: str) -> None:
    import json

    primary = {"receiver": "main", "primary": True, "points": [[100.0, None], [125.0, None]]}
    around = {"receiver": "front", "primary": False, "points": [[100.0, 0.0], [125.0, 1.0]]}
    curves = [primary] if mode == "all-zero" else [primary, around]
    if mode == "primary-zero":
        primary["points"] = []
    elif mode == "one-zero-point":
        primary["points"] = [[100.0, None], [125.0, 0.0]]
    tree = cast(Record, _fix_render("lowChart", curves)["pr-lf"])
    serialized = json.dumps(tree)
    assert "沒有存頻響" not in serialized
    assert "NaN" not in serialized and "Infinity" not in serialized
    if mode != "one-zero-point":
        assert "量不到" in str(tree["textContent"])
    nodes = [node for node in _fix_plot_nodes(tree) if node["tag"] == "polyline"]
    primary_nodes = [node for node in nodes if cast(Record, node["attrs"]).get("data-seat") == "main"]
    drawn = sum(len(str(cast(Record, node["attrs"])["points"]).split()) for node in primary_nodes)
    assert drawn == (1 if mode == "one-zero-point" else 0)


def test_fix_6_08_plot_summary_really_says_unmeasurable() -> None:
    data = {"error": "", "paths": [], "flutter": [], "flutter_evaluated": False,
            "flutter_unassessed_bands": 1, "window_ms": 20.0, "threshold_db": -10.0}
    summary = cast(Record, _fix_render("reflectionChart", data)["pr-refl-sum"])
    assert "顫動回音 量不到" in str(summary["textContent"])


@pytest.mark.parametrize(("missing", "room_t20_s", "ending"), [
    ((), 10.0, "顫動回音 無"),
    ((1000,), 10.0, "顫動回音 部分未判（還有 1 個頻帶量不到）"),
    (None, 10.0, "顫動回音 量不到"),
    ((), 0.001, "{walls}"),
    ((1000,), 0.001, "{walls}（另有 1 個頻帶量不到）"),
])
def test_1843_page_02_shows_the_flutter_bands_not_judged(
        best_result: SchemeResult, missing: tuple[int, ...] | None, room_t20_s: float, ending: str) -> None:
    """後端早就回了幾帶量不到，前端卻只在全部量不到時講；部分量不到時寫「無」（#1843）。"""
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui.placement_rows import _reflections

    changed = reevaluated(best_result, missing_flutter=missing, third_octave_t20_s=room_t20_s)
    detail = _reflections({"candidate": changed.candidate, "scheme": changed.scheme},
                          load_quality_targets(config_path("quality_targets.toml")).purpose(changed.scheme.purpose))
    assert detail["flutter_unassessed_bands"] == (15 if missing is None else len(missing))  # 顫動警戒帶共 15 個
    flutter = cast(list[str], detail["flutter"])
    assert bool(flutter) is (room_t20_s < 1.0)
    summary = cast(Record, _fix_render("reflectionChart", detail)["pr-refl-sum"])
    assert str(summary["textContent"]).endswith(ending.format(walls="顫動回音 " + "、".join(flutter)))
    # 搜完的結果區藏掉上面那一行，改寫在「早期反射」分頁的標題列；沒事就不多出字（#2009 之後那裡完全沒講顫動）。
    note = run_in_page(("search_results.js", "placement_view.js"),
                       'tab = "refl"; legend({detail: {reflections: given}}, null, null); return byId("pv-chart-note").textContent;',
                       detail)
    words = str(summary["textContent"]).split("\u3000")[-1]
    assert str(note).endswith("門檻" if ending == "顫動回音 無" else f"門檻，{words}")
