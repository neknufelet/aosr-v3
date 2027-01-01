"""比較資料的差異、曲線與同表契約。"""
from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import BaseModel
from starlette.testclient import TestClient

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.shoebox import Point, Room
from aosr.gui.app import STATIC, GuiHandlers, GuiSettings, create_app
from aosr.gui.compare_view import (
    CompareView, _changed_keys, _ranked_status, _review_text, _table, build_compare_view, curves_csv,
    scheme_differences, summary_csv)
from aosr.gui.display_smoothing import WIDTHS, smoothed_document
from aosr.gui.labels import DIRECTIONS, LISTENING_POINTS, SPEAKERS
from aosr.gui.problem_text import field_name
from aosr.materials.construction_models import AirLayer, MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.reporting.calculation_fingerprint import short_fingerprint
from aosr.reporting.compare import compare_results, comparison_problems
from aosr.reporting.evaluation import LoadedResult, ResultStanding
from aosr.reporting.result import SchemeResult, save_result
from aosr.gui.result_view import LABELS, FrequencyPoint, FrequencyResponse, build_result_view
from aosr.reporting.scheme import Scheme
from aosr.scoring.contract import QualityCategory
from aosr.scoring.ranking_models import RankableRow
from aosr.scoring.recommendation import ReviewStatus
from aosr.scoring.timbre import _smooth_energy
from tests.engine._gui_best_cases import run_in_page
from tests.engine._zone_result_cases import mounted, original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0
from tests.engine.test_scheme_pipeline import (
    _scheme, shared_control_result, shared_control_scheme_result)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    return (shared_control_result(tmp_path_factory, worker_id, "wall-1"),
            shared_control_result(tmp_path_factory, worker_id, "wall-2"))


def moved_primary_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    """只把主位抬高 0.1 公尺、周圍點沒跟著搬：座位相對佈局變了，跟 wall-1 不同表。老闆最常這樣改。"""
    scheme = _scheme("wall-2")
    points = tuple(point.model_copy(update={"position_m": (*point.position_m[:2], point.position_m[2] + 0.1)})
                   if point.role.value == "primary" else point for point in scheme.receiver_set.points)
    changed = scheme.model_copy(update={"receiver_set": scheme.receiver_set.model_copy(
        update={"points": points})})
    return shared_control_scheme_result(tmp_path_factory, worker_id, "wall-2-primary-up",
                                        Scheme.model_validate(changed.model_dump(mode="json")))


def shorter_room_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    """wall-2 的房間三邊各短 10%：比較頁共用比例要取較大那間，兩間一樣大時考不出來。"""
    scheme = _scheme("wall-2")
    room = scheme.scene.room_m
    shorter = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={
        "room_m": Room(room.Lx * 0.9, room.Ly * 0.9, room.Lz * 0.9)})})
    return shared_control_scheme_result(tmp_path_factory, worker_id, "wall-2-shorter",
                                        Scheme.model_validate(shorter.model_dump(mode="json")))


@pytest.fixture(scope="module")
def moved(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return moved_primary_result(tmp_path_factory, worker_id)


def _renamed(result: SchemeResult, scheme_id: str) -> SchemeResult:
    return result.model_copy(update={
        "scheme": result.scheme.model_copy(update={"scheme_id": scheme_id}),
        "candidate": result.candidate.model_copy(update={"candidate_id": scheme_id})})


def _view(pair: tuple[SchemeResult, SchemeResult]) -> CompareView:
    a, b = pair
    targets = config_path("quality_targets.toml")
    return build_compare_view(
        a_run_id="a" * 32, a=a, view_a=build_result_view(a, quality_targets_path=targets),
        b_run_id="b" * 32, b=b, view_b=build_result_view(b, quality_targets_path=targets),
        quality_targets=load_quality_targets(targets), run_date=date(2026, 9, 27))


def test_pairs_pair_primary_by_role_and_others_by_seat_id(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    a, b = pair
    base = build_result_view(a, quality_targets_path=config_path("quality_targets.toml"))
    point = FrequencyPoint(frequency_hz=100, level_db=3, frequency_text="100 Hz", level_text="3 dB")
    def response(role: str, seat: str, seat_role: str, seat_label: str) -> FrequencyResponse:
        return FrequencyResponse(role=role, speaker_id=role, receiver_id=seat,
                                 receiver_role=seat_role, receiver_label=seat_label,
                                 points=(point,))
    # 座位標籤照結果頁真的給法（角色：主位／周圍點／其他座位）；按鈕上的方向要從方案的座位方向來。
    front = next(point for point in a.scheme.receiver_set.points
                 if point.direction_relative_to_primary == "front").receiver_id
    # 右聲道主位排第一：預設那一對（左聲道主位）要被排到按鈕第一個，不是照原順序。
    a_rows = (response("right", "a-main", "primary", "主位"),
              response("left", "a-main", "primary", "主位"),
              response("left", front, "other_seat", "其他座位"),
              response("left", "extra", "surrounding", "周圍點"),
              response("right", "trap", "surrounding", "周圍點"))
    b_rows = (response("left", "b-main", "primary", "主位"),
              response("right", "b-main", "primary", "主位"),
              response("left", front, "surrounding", "周圍點"),
              response("left", "trap", "surrounding", "周圍點"))
    result = build_compare_view(
        a_run_id="a" * 32, a=a, view_a=base.model_copy(update={"frequency_responses": a_rows}),
        b_run_id="b" * 32, b=b, view_b=base.model_copy(update={"frequency_responses": b_rows}),
        quality_targets=load_quality_targets(config_path("quality_targets.toml")),
        run_date=date(2026, 9, 27))
    overlay = result.overlay
    assert {(item.a_key, item.b_key) for item in overlay.pairs} == {
        ("a:left:a-main", "b:left:b-main"), ("a:right:a-main", "b:right:b-main"),
        (f"a:left:{front}", f"b:left:{front}")}
    assert overlay.default_keys == ("a:left:a-main", "b:left:b-main")
    assert (overlay.pairs[0].a_key, overlay.pairs[0].b_key) == overlay.default_keys
    # 按鈕上寫顯示名，不寫座位代號（front）。
    assert {item.label for item in overlay.pairs} == {
        "左聲道・主位", "右聲道・主位", "左聲道・主位前方"}
    # 聲道切換加位置按鈕：每一對都在兩張表的交叉上，表上每一格也都有用到；右聲道在前方沒有配對（那一格要不能按）。
    assert {(item.channel, item.position) for item in overlay.pairs} == {
        ("left", "primary"), ("right", "primary"), ("left", f"seat:{front}")}
    assert {(item.key, item.label) for item in overlay.channels} == {("left", "左聲道"), ("right", "右聲道")}
    assert [item.key for item in overlay.positions][0] == "primary"
    assert {(item.key, item.label) for item in overlay.positions} == {
        ("primary", "主位"), (f"seat:{front}", "主位前方")}
    assert ("right", f"seat:{front}") not in {(item.channel, item.position) for item in overlay.pairs}


def test_channel_switch_and_positions_reach_every_pair(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 聲道切換加位置按鈕要挑得到每一對，而且一個（聲道、位置）只對到一對，不然有一對永遠按不到。
    overlay = _view(pair).overlay
    combos = [(item.channel, item.position) for item in overlay.pairs]
    assert sorted(combos) == sorted(set(combos))
    assert {channel for channel, _ in combos} == {item.key for item in overlay.channels}
    assert {position for _, position in combos} == {item.key for item in overlay.positions}
    # 名字查顯示名稱表（跟 /api/labels 同一張）：主位與周圍點的方向全名、左右聲道。
    assert {item.label for item in overlay.positions} <= {LABELS["primary"], *LISTENING_POINTS.values()}
    assert {item.label for item in overlay.channels} == {LABELS[item.key] for item in overlay.channels}
    labels = {item.key: item.label for item in overlay.channels} | {
        item.key: item.label for item in overlay.positions}
    assert all(item.label == f"{labels[item.channel]}・{labels[item.position]}" for item in overlay.pairs)


def test_legends_name_channel_and_seat_without_codes(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 圖例寫「哪一份・哪個聲道・哪個位置」，位置用那一份自己的座位名，不再帶座位代號（main、front）。
    view = _view(pair)
    names = {"a": pair[0], "b": pair[1]}
    for series in view.overlay.series:
        point = next(item for item in names[series.side].scheme.receiver_set.points
                     if item.receiver_id == series.receiver_id)
        seat = ("主位" if point.role.value == "primary"
                else DIRECTIONS[str(point.direction_relative_to_primary)][1])
        assert series.legend_text == f"{series.side.upper()}・{LABELS[series.role]}・{seat}"
        assert series.receiver_id not in series.legend_text


def test_pair_label_shows_both_directions_when_sides_differ(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 按鈕上的座位方向兩邊都要看：B 同代號的座位方向不同時，只寫 A 的會讓人以為兩點同一處。
    b = pair[1]
    front = next(point for point in b.scheme.receiver_set.points
                 if point.direction_relative_to_primary == "front")
    points = tuple(point.model_copy(update={"direction_relative_to_primary": "left"})
                   if point is front else point for point in b.scheme.receiver_set.points)
    turned = b.model_copy(update={"scheme": b.scheme.model_copy(update={
        "receiver_set": b.scheme.receiver_set.model_copy(update={"points": points})})})
    labels = {item.label for item in _view((pair[0], turned)).overlay.pairs}
    # 兩邊方向不同時代號表上的名字（主位前方）會跟 B 矛盾，改寫座位代號並列出兩邊的方向。
    assert f"左聲道・座位 {front.receiver_id}（A：主位前方／B：主位左方）" in labels
    # 一邊沒設方向也算不同。
    points = tuple(point.model_copy(update={"direction_relative_to_primary": None})
                   if point is front else point for point in b.scheme.receiver_set.points)
    blank = b.model_copy(update={"scheme": b.scheme.model_copy(update={
        "receiver_set": b.scheme.receiver_set.model_copy(update={"points": points})})})
    assert f"左聲道・座位 {front.receiver_id}（A：主位前方／B：沒設方向）" in {
        item.label for item in _view((pair[0], blank)).overlay.pairs}
    assert "左聲道・主位前方" in {item.label for item in _view(pair).overlay.pairs}
    # 圖例各寫各的方向：B 那條線寫 B 自己的方向。
    legends = {item.legend_text for item in _view((pair[0], turned)).overlay.series}
    assert {"A・左聲道・主位前方", "B・左聲道・主位左方"} <= legends


def test_changes_name_each_changed_field(pair: tuple[SchemeResult, SchemeResult]) -> None:
    scheme = pair[0].scheme
    left = next(iter(scheme.speakers))
    original = scheme.speakers[left]
    speaker = Point(original.x + 0.1, original.y, original.z)
    speakers = {**scheme.speakers, left: speaker}
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    wall = next(iter(scheme.scene.impedance_pa_s_per_m_by_wall))
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    impedances = {**scheme.scene.impedance_pa_s_per_m_by_wall,
                  wall: scheme.scene.impedance_pa_s_per_m_by_wall[wall] + 1}
    scene = scheme.scene.model_copy(update={"impedance_pa_s_per_m_by_wall": impedances})
    receiver_set = scheme.receiver_set.model_copy(update={
        "points": scheme.receiver_set.points[:-1]})
    changed = scheme.model_copy(update={"speakers": speakers, "scene": scene,
                                        "receiver_set": receiver_set})
    rows = scheme_differences(scheme, changed)
    assert {row.path for row in rows} == {
        f"speakers.{left}.x", f"scene.impedance_pa_s_per_m_by_wall.{wall}",
        f"receiver_set.points.{scheme.receiver_set.points[-1].receiver_id}"}
    assert all(isinstance(row.a_text, str) and isinstance(row.b_text, str)
               and row.a_text != row.b_text for row in rows)
    seat = next(row for row in rows if row.path.startswith("receiver_set.points."))
    assert (seat.a_text, seat.b_text) == ("只有 A 有", "無")
    reverse = next(row for row in scheme_differences(changed, scheme)
                   if row.path.startswith("receiver_set.points."))
    assert (reverse.a_text, reverse.b_text) == ("無", "只有 B 有")


def test_change_labels_use_display_names(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 「改了哪裡」寫喇叭與座位的顯示名（左聲道喇叭、主位前方），不寫代號；表上沒有的代號才照原樣寫。
    scheme = pair[0].scheme
    channel = scheme.channel_group.channels[0]
    point = next(item for item in scheme.receiver_set.points if item.role.value == "surrounding")
    original = scheme.speakers[channel.speaker_id]
    speakers = {**scheme.speakers, channel.speaker_id: Point(original.x + 0.1, original.y, original.z),
                "spare": Point(original.x, original.y + 0.2, original.z)}
    points = tuple(item.model_copy(update={"position_m": (item.position_m[0] + 0.1, *item.position_m[1:])})
                   if item is point else item for item in scheme.receiver_set.points)
    added = point.model_copy(update={"receiver_id": "sofa-2"})
    changed = scheme.model_copy(update={"speakers": speakers, "receiver_set": scheme.receiver_set.model_copy(
        update={"points": (*points, added)})})
    labels = {row.path: row.label for row in scheme_differences(scheme, changed)}
    assert labels[f"speakers.{channel.speaker_id}.x"] == f"{SPEAKERS[channel.role]} x 座標"
    assert labels[f"receiver_set.points.{point.receiver_id}.position.x"] == (
        f"{LISTENING_POINTS[point.receiver_id]} x 座標")
    assert labels["speakers.spare.y"] == "喇叭 spare y 座標"
    assert labels["receiver_set.points.sofa-2"] == "座位 sofa-2"
    assert not [label for label in labels.values()
                if re.search(rf"\b({channel.speaker_id}|{point.receiver_id})\b", label)]


def _brief(a: Scheme, b: Scheme, library: Sequence[LibraryEntry] | None = None) -> list[str]:
    """簡要版印出來的樣子：「哪裡：改了什麼」。"""
    from aosr.gui.compare_brief import brief_changes

    return [f"{item.label}：{item.text}" for item in brief_changes(a, b, builtin_entries() if library is None else library)]


def _pasted(thickness_m: float, gap_m: float = 0.0, flow: float = 19100.0) -> MountedOnWall:
    """貼在小房原牆上的一層棉；流阻 19100 就是材料庫的 48K 玻璃棉。"""
    plain = mounted(original_x0(), thickness_m)
    porous = plain.layers[0].model_copy(update={"flow_resistivity_pa_s_m2": flow, "flow_resistivity_source": "density_table"})
    return plain.model_copy(update={"layers": (porous, *((AirLayer(thickness_m=gap_m),) if gap_m else ()))})


def _front(a: SurfaceMaterial, b: SurfaceMaterial) -> Scheme:
    """前牆切 a、b 兩區各貼什麼的小房。"""
    return with_x0(split_x0(a, b))


def test_the_brief_says_one_plain_sentence_per_changed_zone() -> None:
    """派工單的例子：原牆 → 玻璃棉 10 公分，離牆 2 公分；沒變的區不印，搜尋留下的浮點尾巴不印。"""
    wall = original_x0()
    before, after = _front(wall, wall), _front(_pasted(0.09999999999999998, 0.01999999999999999), wall)
    assert _brief(before, after) == ["前牆 a：原牆 → 48K 玻璃棉 10 公分，離牆 2 公分"]
    assert _brief(after, before) == ["前牆 a：48K 玻璃棉 10 公分，離牆 2 公分 → 原牆"]
    assert _brief(after, after) == []
    assert _brief(_front(_pasted(0.1), wall), _front(_pasted(0.1, 0.05), _pasted(0.05))) == [
        "前牆 a：48K 玻璃棉 10 公分，直接貼牆 → 48K 玻璃棉 10 公分，離牆 5 公分", "前牆 b：原牆 → 48K 玻璃棉 5 公分，直接貼牆"]
    # 對不到材料庫的寫種類與公分；自己材料庫的照自己取的名字；收位後看不出差別的照實說。
    assert _brief(before, _front(_pasted(0.08, flow=23456.0), wall)) == ["前牆 a：原牆 → 纖維棉 8 公分，直接貼牆"]
    assert _brief(_front(_pasted(0.05), wall), _front(_pasted(0.0500001), wall)) == [
        "前牆 a：48K 玻璃棉 5 公分，直接貼牆 → 48K 玻璃棉 5 公分，直接貼牆（只差細部參數，看技術細節）"]


def test_the_brief_covers_resplit_walls_zone_moves_and_points() -> None:
    wall = original_x0()
    split = _front(_pasted(0.1, 0.02), wall)
    document = split.model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["x0"] = [{"area": "whole_wall", "material": wall.model_dump(mode="json")}]
    assert _brief(Scheme.model_validate(document), split) == [
        "前牆：整面一區 → 分成 2 區（b 沒換材料）", "前牆 a：原牆 → 48K 玻璃棉 10 公分，離牆 2 公分"]
    speaker = next(iter(split.speakers))
    spot = split.speakers[speaker]
    moved = split.model_copy(update={"speakers": {**split.speakers, speaker: Point(spot.x + 0.1, spot.y + 0.3000000000000001, spot.z)}})
    line, = _brief(split, moved)
    assert re.fullmatch(r"\S+：x [0-9.]{1,5} → [0-9.]{1,5} 公尺、y [0-9.]{1,5} → [0-9.]{1,5} 公尺", line), line


def _table_rows(a: Scheme, b: Scheme) -> list[list[str]]:
    """「改了哪裡」那張對照表印出來的列：伺服器給的逐區改動，交給 compare.js 自己那幾支併列、縮寫。"""
    from aosr.gui.compare_brief import brief_changes

    changes = [item.model_dump(mode="json") for item in brief_changes(a, b, builtin_entries())]
    rows = run_in_page(("frequency_chart.js", "compare.js"),
                       "return mergedChanges(given).map((items) => [placesText(items), ...(items[0].a ? shortPair(items[0]) : [items[0].text])]);", changes)
    assert isinstance(rows, list)
    return rows


def _walls(**materials: tuple[SurfaceMaterial, SurfaceMaterial]) -> Scheme:
    """指名的幾面牆各切 a、b 兩區、各貼什麼的小房；切法都照前牆那一種（四面的寬不一樣，只看字，不拿去算）。"""
    base = _front(original_x0(), original_x0())
    zones = dict(base.scene.surface_zones_by_wall or {})
    for wall, (a, b) in materials.items():
        zones[wall] = split_x0(a, b)
    return base.model_copy(update={"scene": base.scene.model_copy(update={"surface_zones_by_wall": zones})})


def test_zones_changed_the_same_way_share_one_short_row() -> None:
    """改法一樣的幾區併成一列（後牆 a、b；左右牆 b），改法不同的各一列；兩邊只差離牆多遠時 B 寫「同款」。
    伺服器逐區給的那幾條一條都沒少：併列只在畫面上，逐區明細照原樣列。"""
    from aosr.gui.compare_brief import brief_changes

    wall = original_x0()
    thin, apart = _pasted(0.05), _pasted(0.05, 0.1)
    before = _walls(xL=(wall, wall), y0=(wall, thin), yL=(wall, thin))
    after = _walls(xL=(_pasted(0.1), _pasted(0.1)), y0=(wall, apart), yL=(wall, apart))
    assert _table_rows(before, after) == [
        ["後牆 a、b", "原牆", "48K 玻璃棉 10 公分，直接貼牆"],
        ["左右牆 b", "48K 玻璃棉 5 公分，直接貼牆", "同款，離牆 10 公分"]]
    changes = brief_changes(before, after, builtin_entries())
    assert [(item.label, item.place, item.zone) for item in changes] == [
        ("後牆 a", "後牆", "a"), ("後牆 b", "後牆", "b"), ("左牆 b", "左牆", "b"), ("右牆 b", "右牆", "b")]
    # 兩欄就是原句拆成兩半，水平範圍與高度是那一區自己的。
    assert all(f"{item.a} → {item.b}" == item.text and item.u_text and item.v_text for item in changes)
    assert changes[0].u_text != changes[1].u_text and changes[0].v_text == changes[1].v_text
    # 左右換的不是同一區就不併；改法不同也不併。
    lopsided = _walls(xL=(wall, wall), y0=(wall, apart), yL=(apart, thin))
    assert [row[0] for row in _table_rows(before, lopsided)] == ["左牆 b", "右牆 a"]


def test_rows_that_cannot_be_split_keep_the_whole_sentence() -> None:
    """一句裡不只一個箭頭（喇叭兩個座標都搬了）拆不成 A、B 兩欄：整句照印，不硬拆；同一種搬法也不跟別項併。"""
    split = _front(_pasted(0.1, 0.02), original_x0())
    speaker = next(iter(split.speakers))
    spot = split.speakers[speaker]
    moved = split.model_copy(update={"speakers": {**split.speakers, speaker: Point(spot.x + 0.1, spot.y + 0.3, spot.z)}})
    (place, sentence), = _table_rows(split, moved)
    assert f"{place}：{sentence}" == _brief(split, moved)[0]


def test_changed_keys_follow_position_changes(pair: tuple[SchemeResult, SchemeResult]) -> None:
    scheme = pair[0].scheme
    speaker_id = next(iter(scheme.speakers))
    original = scheme.speakers[speaker_id]
    speakers = {**scheme.speakers,
                speaker_id: Point(original.x + 0.1, original.y, original.z)}
    primary = scheme.receiver_set.primary
    moved = primary.model_copy(update={"position_m": (*primary.position_m[:2],
                                                    primary.position_m[2] + 0.1)})
    added = scheme.receiver_set.points[-1].model_copy(update={"receiver_id": "extra-seat"})
    points = tuple(moved if item.receiver_id == primary.receiver_id else item
                   for item in scheme.receiver_set.points) + (added,)
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    wall = next(iter(scheme.scene.impedance_pa_s_per_m_by_wall))
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    impedances = {**scheme.scene.impedance_pa_s_per_m_by_wall,
                  wall: scheme.scene.impedance_pa_s_per_m_by_wall[wall] + 1}
    changed = scheme.model_copy(update={
        "scheme_id": pair[1].scheme.scheme_id, "speakers": speakers,
        "scene": scheme.scene.model_copy(update={"impedance_pa_s_per_m_by_wall": impedances}),
        "receiver_set": scheme.receiver_set.model_copy(update={"points": points})})
    targets = config_path("quality_targets.toml")
    result = build_compare_view(
        a_run_id="a" * 32, a=pair[0], view_a=build_result_view(pair[0], quality_targets_path=targets),
        b_run_id="b" * 32, b=pair[1].model_copy(update={"scheme": changed}),
        view_b=build_result_view(pair[1], quality_targets_path=targets),
        quality_targets=load_quality_targets(targets), run_date=date(2026, 9, 27))
    assert set(result.changed_keys) == {
        f"speaker:{speaker_id}", f"receiver:{primary.receiver_id}", "receiver:extra-seat"}


def test_changed_keys_include_receiver_role_and_direction(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    scheme = pair[0].scheme
    point = next(point for point in scheme.receiver_set.points if point.role.value == "surrounding")
    for update in ({"role": point.role.__class__.OTHER_SEAT},
                   {"direction_relative_to_primary": (
                       "left" if point.direction_relative_to_primary != "left" else "right")}):
        changed_points = tuple(item.model_copy(update=update)
                               if item.receiver_id == point.receiver_id else item
                               for item in scheme.receiver_set.points)
        changed = scheme.model_copy(update={"receiver_set": scheme.receiver_set.model_copy(
            update={"points": changed_points})})
        assert set(_changed_keys(scheme_differences(scheme, changed))) == {
            f"receiver:{point.receiver_id}"}


def test_codes_are_named_in_chinese_by_their_own_table(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 座位方向走方向表（主位左方），不走結果頁的聲道表（左聲道）；聲源模型照輸入頁選單的字。
    scheme = pair[0].scheme
    front = next(point for point in scheme.receiver_set.points
                 if point.direction_relative_to_primary == "front")
    points = tuple(point.model_copy(update={"direction_relative_to_primary": "left"})
                   if point is front else point for point in scheme.receiver_set.points)
    changed = scheme.model_copy(update={
        "receiver_set": scheme.receiver_set.model_copy(update={"points": points}),
        "source_model": "product_default"})
    rows = {row.path: row for row in scheme_differences(scheme, changed)}
    direction = rows[f"receiver_set.points.{front.receiver_id}.direction"]
    assert (direction.a_text, direction.b_text) == ("主位前方", "主位左方")
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    options = dict(re.findall(r'<option value="(\w+)">([^<]+)</option>', page))
    source = rows["source_model"]
    assert (source.a_text, source.b_text) == (options[scheme.source_model], options["product_default"])


def test_wall_names_match_input_page(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 跟輸入頁同一套牆名（#1134 起輸入頁的牆名由 wall_words 跟著方案排前後左右，app.js 那張表只是定不出時的座標名）。
    scheme = pair[0].scheme
    walls = scheme.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    scene = scheme.scene.model_copy(update={"impedance_pa_s_per_m_by_wall": {
        wall: value * 10 for wall, value in walls.items()}})
    rows = scheme_differences(scheme, scheme.model_copy(update={"scene": scene}))
    from aosr.gui.wall_words import wall_words

    names = wall_words(scheme)
    assert names["x0"] == "前牆"
    assert {row.path: row.label for row in rows} == {
        f"scene.impedance_pa_s_per_m_by_wall.{wall}": f"{names[wall]}阻抗" for wall in walls}
    assert all("帕·秒／公尺" in row.a_text for row in rows)
    # 一萬以上也照一般寫法：1.04e+04 會被讀成 1.04。
    assert not [row for row in rows if "e+" in row.a_text + row.b_text]
    assert any(float(row.b_text.split()[0]) >= 10000 for row in rows)


def test_change_names_are_the_input_form_words(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 「改了哪裡」的項目名跟方案輸入頁表單、檢查不過的訊息同一套字：長 Lx（公尺）、方案用途、地板阻抗、
    # 左聲道喇叭 x 座標；以前比較頁寫「房間長度 Lx」「用途」，同一格在兩頁叫兩個名字。
    a = pair[0].scheme
    room, left = a.scene.room_m, a.speakers["left"]
    assert a.scene.impedance_pa_s_per_m_by_wall is not None
    b = a.model_copy(update={
        "purpose": "another_purpose",
        "scene": a.scene.model_copy(update={
            "room_m": Room(room.Lx + 1, room.Ly + 1, room.Lz + 1),
            "impedance_pa_s_per_m_by_wall": {
                wall: value * 2 for wall, value in a.scene.impedance_pa_s_per_m_by_wall.items()}}),
        "speakers": {**a.speakers, "left": Point(left.x + 0.5, left.y, left.z)}})
    changes = scheme_differences(a, b)
    rows = {row.path: row.label for row in changes}
    document = b.model_dump(mode="json")
    assert {"scene.room_m.Lx", "scene.room_m.Ly", "scene.room_m.Lz", "purpose",
            "scene.impedance_pa_s_per_m_by_wall.floor", "speakers.left.x"} <= set(rows)
    assert rows == {path: field_name(path, document) for path in rows}
    assert rows["scene.room_m.Lx"] == "長 Lx（公尺）" and rows["purpose"] == "方案用途"
    # 長寬高的欄名已經寫了（公尺）：A、B 兩格只放數字，不寫成「長 Lx（公尺）｜6 公尺」。
    lengths = {f"{row.path.rsplit('.', 1)[1]} {side}": float(text) for row in changes
               if row.path.startswith("scene.room_m.")
               for side, text in (("A", row.a_text), ("B", row.b_text))}
    assert lengths == pytest.approx({f"{axis} {side}": getattr(room, axis) + extra
                                     for axis in ("Lx", "Ly", "Lz")
                                     for side, extra in (("A", 0), ("B", 1))}, rel=1e-3)


def test_summary_csv_says_total_cost_once_per_row(
        pair: tuple[SchemeResult, SchemeResult], moved: SchemeResult) -> None:
    # 摘要 CSV 第一段那一列以前是「總代價｜總代價 1.367（越低越好）｜總代價 1.013（越低越好）」：
    # 列名寫一次「總代價（越低越好）」，格子只放數字；不列總代價時寫「不列」，排不上時寫狀態。
    targets = config_path("quality_targets.toml")
    only_b, _ = _table(_without(pair[0], QualityCategory.TIMBRE_BALANCE), pair[1],
                       load_quality_targets(targets), date(2026, 9, 27))
    views = {"ranked": _view(pair), "split": _view((pair[0], moved)),
             "same": _view((pair[0], _renamed(pair[0], "wall-1-copy")))}
    for name, view in views.items():
        rows = list(csv.reader(io.StringIO(summary_csv(view).removeprefix("\ufeff"))))
        assert ["總代價（越低越好）", view.table.a_cell, view.table.b_cell] in rows, name
        assert [row for row in rows if sum("總代價" in cell for cell in row) > 1] == [], name
    for table in (views["ranked"].table, views["same"].table):
        # 格子就是框裡印的那個數（頁面框寫「總代價 1.367（越低越好）」）。
        assert (table.a_text, table.b_text) == (
            f"總代價 {table.a_cell}（越低越好）", f"總代價 {table.b_cell}（越低越好）")
        assert Decimal(table.a_cell) >= 0 and Decimal(table.b_cell) >= 0
    assert (views["split"].table.a_cell, views["split"].table.b_cell) == ("不列", "不列")
    assert (only_b.a_cell, only_b.b_cell) == (only_b.a_text, only_b.b_text)
    assert all("總代價" not in cell for cell in (only_b.a_cell, only_b.b_cell))


def test_change_text_adds_digits_until_sides_differ(pair: tuple[SchemeResult, SchemeResult]) -> None:
    a = pair[0].scheme
    b = a.model_copy(update={"scene": a.scene.model_copy(update={"density_kg_m3": 1.30001})})
    a = a.model_copy(update={"scene": a.scene.model_copy(update={"density_kg_m3": 1.3})})
    row = next(row for row in scheme_differences(a, b) if row.path == "scene.density_kg_m3")
    assert row.a_text != row.b_text
    assert "1.30001" in row.b_text
    # 只差浮點尾巴時註明微小差異，不印 0.30000000000000004。
    tiny = b.model_copy(update={"scene": b.scene.model_copy(update={"density_kg_m3": 0.1 + 0.2})})
    base = a.model_copy(update={"scene": a.scene.model_copy(update={"density_kg_m3": 0.3})})
    tail = next(row for row in scheme_differences(base, tiny) if row.path == "scene.density_kg_m3")
    assert (tail.a_text, tail.b_text) == ("0.3 公斤／立方公尺", "0.3 公斤／立方公尺（微小差異）")


def test_default_pair_uses_channel_role_not_speaker_id(pair: tuple[SchemeResult, SchemeResult]) -> None:
    a, b = pair
    base = build_result_view(a, quality_targets_path=config_path("quality_targets.toml"))
    point = FrequencyPoint(frequency_hz=100, level_db=3, frequency_text="100 Hz", level_text="3 dB")
    left = FrequencyResponse(role="left", speaker_id="spk-a", receiver_id="seat-1",
                             receiver_role="primary", receiver_label="主位", points=(point,))
    trap = left.model_copy(update={"role": "right", "speaker_id": "left"})
    # 左聲道但不是主位、而且排第一：只看聲道不看主位的挑法會挑到它。
    beside = left.model_copy(update={"receiver_id": "seat-2", "receiver_role": "surrounding"})
    altered = base.model_copy(update={"frequency_responses": (beside, trap, left)})
    other = altered.model_copy(update={"frequency_responses": (beside, left, trap)})
    view = build_compare_view(a_run_id="a" * 32, a=a, view_a=altered,
                              b_run_id="b" * 32, b=b, view_b=other,
                              quality_targets=load_quality_targets(config_path("quality_targets.toml")),
                              run_date=date(2026, 9, 27))
    selected = [next(row for row in view.overlay.series if row.key == key)
                for key in view.overlay.default_keys]
    assert {(row.role, row.speaker_id, row.receiver_id) for row in selected} == {
        ("left", "spk-a", "seat-1")}
    # 圖例是疊圖上唯一分得出 A、B 的字；線的代號也不准重複。
    assert all(row.legend_text.startswith(f"{row.side.upper()}・") for row in view.overlay.series)
    keys = [row.key for row in view.overlay.series]
    assert sorted(keys) == sorted(set(keys))


def test_overlay_keeps_levels_on_union_axis(pair: tuple[SchemeResult, SchemeResult]) -> None:
    a, b = pair
    base = build_result_view(a, quality_targets_path=config_path("quality_targets.toml"))
    def response(axis: tuple[tuple[float, float], ...]) -> FrequencyResponse:
        return FrequencyResponse(role="left", speaker_id="spk-a", receiver_id="seat-1",
                                 receiver_role="primary", receiver_label="主位",
                                 points=tuple(FrequencyPoint(frequency_hz=f, level_db=v,
                                                              frequency_text=str(f), level_text=str(v))
                                              for f, v in axis))
    view = build_compare_view(a_run_id="a" * 32, a=a,
                              view_a=base.model_copy(update={"frequency_responses": (response(((100, 1), (300, 3))),)}),
                              b_run_id="b" * 32, b=b,
                              view_b=base.model_copy(update={"frequency_responses": (response(((200, 8), (300, 9))),)}),
                              quality_targets=load_quality_targets(config_path("quality_targets.toml")),
                              run_date=date(2026, 9, 27))
    assert view.overlay.frequency_hz == (100, 200, 300)
    assert {row.side: row.levels_db for row in view.overlay.series} == {
        "a": (1, None, 3), "b": (None, 8, 9)}
    # 匯出的頻響資料：聯集軸上缺的格子留空白，不寫 0（0 dB 是一個真的音量）。
    rows = list(csv.reader(io.StringIO(curves_csv(view).removeprefix("\ufeff"))))
    assert [[float(cell) if cell else None for cell in row] for row in rows[1:]] == [
        [100, 1, None], [200, None, 8], [300, 3, 9]]


def test_categories_pair_in_quality_category_order_and_match_joint_ranking(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    view = _view(pair)
    assert tuple(row.category for row in view.categories) == tuple(item.value for item in QualityCategory)
    assert all(row.a.category == row.b.category == row.category for row in view.categories)
    assert view.table.same_table
    ranking = compare_results(pair, quality_targets=load_quality_targets(
        config_path("quality_targets.toml")), run_date=date(2026, 9, 27))
    costs = {row.candidate_id: {line.identity.category.value: line.category_cost
                                for line in row.categories} for row in ranking.rankable}
    assert {row.category: row.a.cost for row in view.categories if row.a.cost is not None} == costs["wall-1"]
    assert {row.category: row.b.cost for row in view.categories if row.b.cost is not None} == costs["wall-2"]


def test_comparison_problems_lists_every_mismatch(pair: tuple[SchemeResult, SchemeResult]) -> None:
    first = pair[0]
    altered = first.model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
    problems = comparison_problems((first, altered))
    assert any("候選代號重複" in row for row in problems)
    assert any("物理身分" in row and short_fingerprint(first.physics_identity) in row
               and short_fingerprint(altered.physics_identity) in row
               for row in problems)


def test_split_tables_print_no_total_and_mark_categories(
        pair: tuple[SchemeResult, SchemeResult], moved: SchemeResult) -> None:
    # 不同表時哪一張算主表只看比較身分排序；落在主表那份的「名次 1」只是一個人的名次。
    for a, b in ((pair[0], moved), (moved, pair[0])):
        view = _view((a, b))
        table = view.table
        assert not table.same_table
        # 哪一份落在主表只看身分排序：兩邊寫一樣的字、不印任何數字，也不判哪一份比較好。
        assert table.a_text == table.b_text == "不列總代價"
        assert not re.search(r"\d", table.a_text + table.b_text)
        assert (table.verdict_text, table.better, table.review_text) == ("", "", "")
        # 不列總代價時校準那句不再說「看得出哪一份相對比較好」（跟不列總代價互相矛盾），只講各類代價。
        assert "各類代價" in table.calibration_text and "比較好" not in table.calibration_text
        marked = {row.category for row in view.categories if row.comparison_text}
        assert marked == {"channel_matching", "listening_area_stability"}
        assert all(row.comparison_text == "評分條件不同，這一類代價不能直接比"
                   and row.comparison_text in row.note_text and (row.better, row.better_text) == ("", "")
                   for row in view.categories if row.category in marked)
        # 條件相同的類照樣逐類判（兩份都有代價的才判）。
        assert all(row.better in {"a", "b", "same"} for row in view.categories
                   if row.category not in marked and row.a.cost is not None and row.b.cost is not None)
        assert table.reason_text.startswith("兩份不能直接比總代價：")
        assert "兩份都有但條件不同：" in table.reason_text
        assert "身分" not in table.reason_text
        assert not re.search(r"[a-z]+_[a-z_]+", table.reason_text)
        checks = {check.label: check.same for check in view.fingerprints}
        assert checks == {"座位組": False, "座位相對佈局": False, "聲道組": True}
        # 有一項不同：核對卡畫表，不用「兩份都相同」那一句。
        assert view.fingerprints_text == ""
        # 核對表只寫白話（不同時說哪一類改了），不印老闆看不懂的雜湊；前 7 碼只進摘要 CSV 那一欄。
        texts = {check.label: check.text for check in view.fingerprints}
        assert texts["聲道組"] == "相同"
        assert {texts["座位組"], texts["座位相對佈局"]} == {
            "不同（座位的位置或設定有改）", "不同（周圍點相對主位的擺法或設定有改）"}
        assert all(re.fullmatch(r"[0-9a-f]{7}／[0-9a-f]{7}", check.code_text) for check in view.fingerprints)
        csv_rows = list(csv.reader(io.StringIO(summary_csv(view).removeprefix("\ufeff"))))
        assert {(check.label, check.text, check.code_text) for check in view.fingerprints} <= {
            tuple(row) for row in csv_rows}


def test_equal_totals_print_no_rank(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 同內容換名字（另存新名字常見）：總代價一樣時名次只照代號排，不代表好壞，要寫分不出來。
    view = _view((pair[0], _renamed(pair[0], "wall-1-copy")))
    assert view.table.same_table
    assert view.table.a_text == view.table.b_text
    assert all(text.startswith("總代價 ") and text.endswith("（越低越好）") and "名次" not in text
               and "微小差異" not in text for text in (view.table.a_text, view.table.b_text))
    assert (view.table.verdict_text, view.table.better) == ("兩份總代價相同，分不出哪一份比較好", "same")
    assert all(row.better in {"same", ""} for row in view.categories)
    assert view.changes == ()
    assert view.summary_text == "兩份方案設定相同"


def _without(result: SchemeResult, category: QualityCategory) -> SchemeResult:
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={
        "evaluations": tuple(item for item in result.candidate.evaluations
                             if item.category is not category)})})


def test_unranked_sides_say_which_or_neither(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 少一類評估就排不上（未評估）：寫清楚是只有一份排得上，還是兩份都排不上，也都不印名次。
    targets = config_path("quality_targets.toml")
    missing = QualityCategory.TIMBRE_BALANCE
    only_b, _ = _table(_without(pair[0], missing), pair[1], load_quality_targets(targets),
                    date(2026, 9, 27))
    neither, _ = _table(_without(pair[0], missing), _without(pair[1], missing),
                     load_quality_targets(targets), date(2026, 9, 27))
    assert "只有 B 排得上" in only_b.reason_text
    assert "兩份都排不上" in neither.reason_text
    assert all("名次" not in table.a_text + table.b_text for table in (only_b, neither))


def test_ranked_sides_print_totals_lower_is_better_and_verdict(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 兩份都排得上：各印總代價並註明越低越好；伺服器判哪一份比較好、低多少（跟排名層的總代價對）。
    view = _view(pair)
    table = view.table
    # 能不能直接比寫白話；「同表」「身分」是老闆點名看不懂的字（釘白話本身，不跟模組自己的常數比）。
    assert table.same_table and "兩份可以直接比較" in table.reason_text
    assert all(word not in table.reason_text for word in ("同表", "身分"))
    # 三項設定核對都相同：一句話帶過，不畫三列「相同」的表。
    assert all(check.same for check in view.fingerprints)
    assert view.fingerprints_text == "座位組、座位相對佈局、聲道組：兩份都相同"
    assert all(text.startswith("總代價 ") and text.endswith("（越低越好）") and "名次" not in text
               for text in (table.a_text, table.b_text))
    assert table.a_text != table.b_text
    ranking = compare_results(pair, quality_targets=load_quality_targets(
        config_path("quality_targets.toml")), run_date=date(2026, 9, 27))
    totals = {row.candidate_id: row.total_cost for row in ranking.rankable}
    total_a, total_b = totals[pair[0].scheme.scheme_id], totals[pair[1].scheme.scheme_id]
    winner, loser = ("A", "B") if total_a < total_b else ("B", "A")
    match = re.fullmatch(rf"{winner} 比較好：總代價比 {loser} 低 ([0-9.]+)", table.verdict_text)
    assert match is not None, table.verdict_text
    # 差距等於框裡印出來的兩個數相減（老闆自己減得出同一個數），跟真的差距只差最後一位的進位。
    shown = [Decimal(text.removeprefix("總代價 ").removesuffix("（越低越好）"))
             for text in (table.a_text, table.b_text)]
    assert Decimal(match[1]) == abs(shown[0] - shown[1])
    last_digit = max(Decimal(1).scaleb(-len(str(value).partition(".")[2])) for value in shown)
    assert abs(float(match[1]) - abs(total_a - total_b)) <= float(last_digit)
    assert table.better == winner.lower()
    # 校準那句照排名層的校準狀態選白話，不再是「未校準，不是品質判決」。
    assert ("還沒正式校準" if ranking.header.calibration == "baseline" else "已正式校準") in (
        table.calibration_text)
    assert "哪一份相對比較好" in table.calibration_text or ranking.header.calibration != "baseline"
    assert "品質判決" not in table.calibration_text and "合格" in table.calibration_text


def test_verdict_gap_is_the_difference_of_the_printed_totals(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 1.3674 與 1.0126 印成 1.367、1.013：差距要寫 0.354（老闆自己減的數），不是原值相減進位成 0.355。
    row = compare_results(pair, quality_targets=load_quality_targets(
        config_path("quality_targets.toml")), run_date=date(2026, 9, 27)).rankable[0]
    table = _ranked_status(row.model_copy(update={"total_cost": 1.3674}),
                           row.model_copy(update={"total_cost": 1.0126}), "校準句")
    assert (table.a_text, table.b_text) == ("總代價 1.367（越低越好）", "總代價 1.013（越低越好）")
    assert table.verdict_text == "B 比較好：總代價比 A 低 0.354"


def test_only_a_real_winner_gets_the_bold_headline_and_the_marked_row() -> None:
    """分得出哪一份比較好，標題才加粗、那一份的整列才標記；總代價相同、或不能比時兩份都不標、標題是一般字，不像在報好消息。
    標記不只靠顏色：那一列自己的樣式是加粗字與粗底線。"""
    seen = run_in_page(("frequency_chart.js", "compare.js"), """
        const row = {scheme_id: "x", fingerprint_text: "", engine_text: ""};
        return given.map(([better, verdict]) => {
          view = {a: row, b: row, version_text: "", ideal_source_note: "", vpr_text: "", pending_text: "", ranking_approximation_text: "",
            table: {better, same_table: true, verdict_text: verdict, reason_text: "", review_text: "", calibration_text: "", a_cell: "1.5", b_cell: "1.5"}};
          drawIdentity(); drawSummary();
          return [$("table-verdict").textContent, ...["table-verdict", "table-a", "table-b"].map((id) => $(id).className)];
        });""", [["a", "A 比較好：總代價比 B 低 0.5"], ["same", "兩份總代價相同，分不出哪一份比較好"], ["b", "B 比較好：總代價比 A 低 0.5"], ["", ""]],
        page="/compare/aaaa/bbbb", html="compare.html")
    assert seen == [["A 的總代價低 0.5", "decided", "better", ""], ["兩份總代價相同，分不出哪一份比較好", "", "", ""],
                    ["B 的總代價低 0.5", "decided", "", "better"], ["不列總代價", "", "", ""]]
    styles = (STATIC / "compare.css").read_text("utf-8")
    marked = re.search(r"#compare-summary #totals p\.better\{([^}]*)\}", styles)
    assert marked is not None and {"border-bottom:3px solid var(--ink)", "font-weight:700"} <= set(marked[1].split(";"))


def test_category_rows_mark_lower_cost_and_ties_by_printed_text(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 每一類代價越低越好，伺服器判哪一份較好；印出來一樣（看不到的小數位不同）就寫相同，缺代價不判。
    targets = config_path("quality_targets.toml")
    view_a = build_result_view(pair[0], quality_targets_path=targets)
    costed = [(row, row.cost) for row in view_a.categories if row.cost is not None]
    (lower, lower_cost), (hidden, hidden_cost) = costed[0], costed[1]
    # B 的第一類低 0.5（印出來也不同）；第二類只多 1e-9，印出來跟 A 一樣。
    rows_b = tuple(
        row.model_copy(update={"cost": lower_cost - 0.5, "cost_text": f"{lower_cost - 0.5:.4f}"})
        if row is lower else row.model_copy(update={"cost": hidden_cost + 1e-9})
        if row is hidden else row for row in view_a.categories)
    view = build_compare_view(
        a_run_id="a" * 32, a=pair[0], view_a=view_a, b_run_id="b" * 32, b=pair[1],
        view_b=view_a.model_copy(update={"categories": rows_b}),
        quality_targets=load_quality_targets(targets), run_date=date(2026, 9, 27))
    rows = {row.category: row for row in view.categories}
    assert (rows[lower.category].better, rows[lower.category].better_text) == ("b", "B 較好")
    assert (rows[hidden.category].better, rows[hidden.category].better_text) == ("same", "相同")
    assert all((row.better, row.better_text) == ("", "") for row in view.categories
               if row.a.cost is None or row.b.cost is None)
    for row in _view(pair).categories:
        if row.a.cost is None or row.b.cost is None:
            continue
        side = ("same" if row.a.cost_text == row.b.cost_text
                else "a" if row.a.cost < row.b.cost else "b")
        assert row.better == side
        assert row.better_text == ("相同" if side == "same" else f"{side.upper()} 較好")


def test_identity_and_summary_texts_follow_their_side(pair: tuple[SchemeResult, SchemeResult]) -> None:
    other = pair[1].model_copy(update={
        "engine_commit": "e53bfae" + "f" * 33,
        "physics_identity": "phys-v1:" + "1" * 64})
    view = _view((pair[0], other))
    assert (view.a.engine_text, view.b.engine_text) == (pair[0].engine_commit[:7], "e53bfae")
    # 頁首的「物理」只看物理身分：指紋不同寫兩份不同；程式提交代號不同但指紋相同（只改了網頁）仍是兩份相同。
    assert view.version_text == "兩份不同"
    same_calculation = pair[1].model_copy(update={"engine_commit": "e53bfae" + "f" * 33})
    assert _view((pair[0], same_calculation)).version_text == "兩份相同"
    assert (view.a.scheme_id, view.b.scheme_id) == ("wall-1", "wall-2")
    assert not view.table.same_table
    assert (view.a.fingerprint_text, view.b.fingerprint_text) == (
        short_fingerprint(pair[0].physics_identity), short_fingerprint(other.physics_identity))
    assert "物理計算的程式或設定不同" in view.table.reason_text
    extra = f"另 {len(view.changes) - 5} 處"
    assert (extra in view.summary_text) == (len(view.changes) > 5)
    assert "等 " not in view.summary_text


def test_not_evaluated_categories_are_said_once_in_summary(
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 低頻拖尾「尚未評估」摘要寫一次（決策紙：摘要要標出來），分項表說明欄與說明區不再重複。
    view = _view(pair)
    pending = [row for row in view.categories
               if row.a.state == row.b.state == "not_evaluated"]
    assert "low_frequency_decay" in {row.category for row in pending}
    from aosr.reporting.display import LOW_FREQUENCY_DECAY_NOTE
    assert view.pending_text == (LOW_FREQUENCY_DECAY_NOTE + "；" +
        "、".join(row.label for row in pending if row.category != "low_frequency_decay") + "：兩份都尚未評估，不算進總代價")
    texts = [view.summary_text, view.pending_text, *view.notes,
             *(row.note_text for row in view.categories)]
    assert [text for text in texts if "低頻拖尾" in text] == [view.pending_text]
    assert all(not row.note_text for row in pending)
    # 校準那句只在摘要（calibration_text），說明區不再放一句「尚未正式校準」。
    assert not [note for note in view.notes if "校準" in note]


def test_better_or_worse_only_when_totals_are_comparable(
        pair: tuple[SchemeResult, SchemeResult], moved: SchemeResult) -> None:
    # 總代價能直接比才說哪一份比較好；不同表、固定身分對不上時一個字都不判，分項也不偷判。
    ranked = _view(pair)
    assert "比較好" in ranked.table.verdict_text
    other = pair[1].model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
    for view in (_view((pair[0], moved)), _view((pair[0], other))):
        text = " ".join((view.summary_text, view.pending_text, view.table.a_text, view.table.b_text,
                         view.table.reason_text, view.table.verdict_text))
        assert all(word not in text for word in ("較好", "較差", "更好", "比較好"))
        assert view.table.better == ""
    # 固定身分對不上（物理身分不同）：排名層不收，分項一類都不判，也不說不算進總代價。
    unmatched = _view((pair[0], other))
    assert all(row.better == "" for row in unmatched.categories)
    assert "不算進總代價" not in unmatched.pending_text


def _cleared(row: RankableRow) -> RankableRow:
    return row.model_copy(update={"review_status": ReviewStatus.CLEAR, "review_alerts": ()})


def test_verdict_carries_review_warning_and_not_final(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 決策紙：排名只看得到「比較好」會被當成已驗收的最終推薦。判勝負那句旁邊要寫哪一份還有複核警戒
    # 沒確認完（在哪幾類），而且兩份都還不能當最終推薦；沒有警戒只能說「目前沒有產生」，不能說通過。
    ranking = compare_results(pair, quality_targets=load_quality_targets(
        config_path("quality_targets.toml")), run_date=date(2026, 9, 27))
    rows = {row.candidate_id: row for row in ranking.rankable}
    row_a, row_b = rows[pair[0].scheme.scheme_id], rows[pair[1].scheme.scheme_id]
    assert {row_a.review_status, row_b.review_status} == {ReviewStatus.PENDING}
    view = _view(pair)
    text = view.table.review_text
    # 兩份警戒在同樣幾類時寫「都在…」，不同時各寫各的；括號裡是警戒所在的類（跟分項表同一套類名）。
    match = re.fullmatch(r"兩份都還有複核警戒沒確認完（(?:都在([^；）]+)|A：([^；）]+)；B：([^；）]+))）"
                         r"；兩份都還不能當最終推薦", text)
    assert match is not None, text
    where = {"A": match[1] or match[2], "B": match[1] or match[3]}
    for side, row in (("A", row_a), ("B", row_b)):
        assert set(where[side].split("、")) == {LABELS[alert.category.value] for alert in row.review_alerts}
    assert (match[1] is not None) == (where["A"] == where["B"])
    # 兩份警戒類別一樣（拿 B 跟自己比）：寫「都在…」，類名照分項表的類別順序。
    order = [LABELS[kind.value] for kind in QualityCategory
             if kind in {alert.category for alert in row_b.review_alerts}]
    assert _review_text(row_b, row_b) == (
        f"兩份都還有複核警戒沒確認完（都在{'、'.join(order)}）；兩份都還不能當最終推薦")
    only_b = _review_text(_cleared(row_a), row_b)
    assert only_b.startswith("B 還有複核警戒沒確認完（") and "A 目前沒有產生複核警戒" in only_b
    only_a = _review_text(row_a, _cleared(row_b))
    assert only_a.startswith("A 還有複核警戒沒確認完（") and "B 目前沒有產生複核警戒" in only_a
    neither = _review_text(_cleared(row_a), _cleared(row_b))
    assert neither.startswith("兩份目前都沒有產生複核警戒")
    assert all(text.endswith("兩份都還不能當最終推薦") for text in (only_a, only_b, neither))
    assert all(word not in text + neither for word in ("通過", "沒有問題", "pending", "review"))
    # 比較頁左欄把這幾種句型縮短（compare.js 的 shorter）：警戒在哪幾類、哪一份比較好、差多少都照原句，一個字不多判。
    names, gap = "、".join(order), re.fullmatch(r"([AB]) 比較好：總代價比 [AB] 低 (\S+)", view.table.verdict_text)
    assert gap is not None
    equal = "兩份總代價相同，分不出哪一份比較好"
    assert run_in_page(("frequency_chart.js", "compare.js"), "return given.map(shorter);", [
        view.table.verdict_text, _review_text(row_b, row_b), only_a, only_b, neither, view.table.calibration_text, equal, ""]) == [
        f"{gap[1]} 的總代價低 {gap[2]}", f"兩份都待複核，暫不能定案。{names}還有警戒。",
        f"A 待複核，暫不能定案。A 的{re.split('[（）]', only_a)[1]}還有警戒。", f"B 待複核，暫不能定案。B 的{re.split('[（）]', only_b)[1]}還有警戒。",
        "目前沒有產生複核警戒；還不能當最終推薦。", "評分標準尚未校準，只能比高低，不能判定合格。", equal, ""]
    # 摘要 CSV 也帶這一句；不列總代價（不同表）時不寫。
    csv_rows = list(csv.reader(io.StringIO(summary_csv(view).removeprefix("﻿"))))
    assert ["複核與推薦", text] in csv_rows


def test_dotted_speaker_and_seat_ids_are_kept_whole(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # #748：代號可含點。喇叭 spk.L、座位 side.a 用點切路徑會變成「喇叭 spk」「座位 side」：
    # 變更圈認不出是誰，只有 B 有的座位 extra.seat 被當成子欄位丟掉、只剩「其他設定」。
    scheme = pair[0].scheme
    channel = next(item for item in scheme.channel_group.channels if item.role == "left")
    seat = next(item for item in scheme.receiver_set.points if item.role.value == "surrounding")
    speakers = {("spk.L" if code == channel.speaker_id else code): point for code, point in scheme.speakers.items()}
    channels = tuple(item.model_copy(update={"speaker_id": "spk.L"}) if item is channel else item
                     for item in scheme.channel_group.channels)
    points = tuple(item.model_copy(update={"receiver_id": "side.a"}) if item is seat else item
                   for item in scheme.receiver_set.points)
    a = scheme.model_copy(update={"speakers": speakers,
                                  "channel_group": scheme.channel_group.model_copy(update={"channels": channels}),
                                  "receiver_set": scheme.receiver_set.model_copy(update={"points": points})})
    original = speakers["spk.L"]
    moved = tuple(item.model_copy(update={"position_m": (item.position_m[0] + 0.1, *item.position_m[1:])})
                  if item.receiver_id == "side.a" else item for item in points)
    extra = seat.model_copy(update={"receiver_id": "extra.seat"})
    b = a.model_copy(update={
        "speakers": {**speakers, "spk.L": Point(original.x + 0.1, original.y, original.z)},
        "receiver_set": a.receiver_set.model_copy(update={"points": (*moved, extra)})})
    rows = scheme_differences(a, b)
    assert {row.path: (row.label, row.a_text, row.b_text) for row in rows if "x 座標" not in row.label} == {
        "receiver_set.points.extra%2Eseat": ("座位 extra.seat", "無", "只有 B 有")}
    assert {row.path: row.label for row in rows if "x 座標" in row.label} == {
        "speakers.spk%2EL.x": f"{SPEAKERS['left']} x 座標",
        "receiver_set.points.side%2Ea.position.x": "座位 side.a x 座標"}
    assert set(_changed_keys(rows)) == {"speaker:spk.L", "receiver:side.a", "receiver:extra.seat"}


def test_path_ids_round_trip_percent_and_dots(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 代號本身就含 %2E 這種字樣也要拿回原樣：先換 % 再換點，取回用 unquote。
    scheme = pair[0].scheme
    code = next(iter(scheme.speakers))
    original = scheme.speakers[code]
    for odd in ("a%2Eb", "a.%25", "%"):
        a = scheme.model_copy(update={"speakers": {**scheme.speakers, odd: original}})
        b = a.model_copy(update={"speakers": {**a.speakers, odd: Point(original.x, original.y + 0.1, original.z)}})
        assert _changed_keys(scheme_differences(a, b)) == (f"speaker:{odd}",)


def test_one_sided_dotted_speaker_and_seat_direction_change(pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 審查員補題：只有 A 有的含點喇叭，三格各對「未設定」；含點、含 % 的座位只改相對方向，也要圈出來、拿回原代號。
    scheme = pair[0].scheme
    seat = next(item for item in scheme.receiver_set.points if item.role.value == "surrounding")
    turned = next(code for code in DIRECTIONS if code != seat.direction_relative_to_primary)
    original = next(iter(scheme.speakers.values()))
    a = scheme.model_copy(update={
        "speakers": {**scheme.speakers, "spare.1": original},
        "receiver_set": scheme.receiver_set.model_copy(update={"points": tuple(
            item.model_copy(update={"receiver_id": "side.a%"}) if item is seat else item
            for item in scheme.receiver_set.points)})})
    b = a.model_copy(update={
        "speakers": {code: point for code, point in a.speakers.items() if code != "spare.1"},
        "receiver_set": a.receiver_set.model_copy(update={"points": tuple(
            item.model_copy(update={"direction_relative_to_primary": turned}) if item.receiver_id == "side.a%" else item
            for item in a.receiver_set.points)})})
    rows = scheme_differences(a, b)
    assert {row.path: row.b_text for row in rows} == {
        "speakers.spare%2E1.x": "未設定", "speakers.spare%2E1.y": "未設定", "speakers.spare%2E1.z": "未設定",
        "receiver_set.points.side%2Ea%25.direction": DIRECTIONS[turned][1]}
    assert set(_changed_keys(rows)) == {"speaker:spare.1", "receiver:side.a%"}


@pytest.mark.parametrize("swapped", [False, True])
def test_b_l2_sampling_axis_difference_names_the_measurement(
    pair: tuple[SchemeResult, SchemeResult], swapped: bool,
) -> None:
    from aosr.config.frequency_axis import LowFrequencyAxis
    from tests.engine.test_low_frequency_comparison_identity import _costed

    changed = []
    for result, axis in zip(pair, (LowFrequencyAxis.SEARCH, LowFrequencyAxis.VERIFICATION), strict=True):
        evaluation = _costed(axis).model_copy(update={"candidate_id": result.scheme.scheme_id,
                                                    "scene_fingerprint": result.candidate.scene_fingerprint})
        evaluations = tuple(item for item in result.candidate.evaluations
                            if item.category is not QualityCategory.LOW_FREQUENCY_RESPONSE)
        changed.append(result.model_copy(update={"candidate": result.candidate.model_copy(
            update={"evaluations": (*evaluations, evaluation)})}))
    view = _view((changed[1], changed[0]) if swapped else (changed[0], changed[1]))
    assert not view.table.same_table
    assert "取樣軸" in view.table.reason_text
    assert "量法不同" in view.table.reason_text
    assert "壞掉" in view.table.reason_text


# ---- 顯示平滑：收得下的曲線，畫出來的一定是有限的數字（#2263） ----

ONE_STEP = [1024.0, 1024.0000000000002]  # 兩個不同的頻率，取對數後是同一個數


@pytest.mark.parametrize(("frequencies", "curve", "expected"), [
    ([100.0, 200.0], [0.0, -4000.0], [0.0, -4000.0]),  # 各自成窗，高低差大到整條一起扣會變成 0
    (ONE_STEP, [1.5, 1.5], [1.5, 1.5]),  # 整條沒有寬度
    (ONE_STEP, [0.0, -4000.0], [10.0 * math.log10(0.5)] * 2),  # 沒有寬度又高低差極大：一點一票
    ([*ONE_STEP, 2048.0], [0.0, -4000.0, -4000.0], [-4000.0] * 3),  # 視窗裡最大的那一點剛好沒有寬度
    ([*ONE_STEP, 2048.0], [None, -4000.0, 999_999.0], [None, -4000.0, 999_999.0]),
], ids=["wide-range", "one-step", "one-step-wide-range", "loudest-has-no-width", "gap-and-extremes"])
def test_the_drawn_smoothing_is_always_a_finite_number(tmp_path: Path, frequencies: list[float], curve: list[float | None],
                                                       expected: list[float | None]) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost",
                    raise_server_exceptions=False) as client:
        for width in WIDTHS:
            answer = client.post("/api/frequency-smoothing", json={"width": width, "frequencies_hz": frequencies, "curves": [curve]})
            assert answer.status_code == 200, (width, answer.text)
            assert answer.json()["curves"][0] == pytest.approx(expected, abs=1e-9), width


def test_ordinary_uneven_curves_are_smoothed_as_before() -> None:
    """一般的不等距曲線跟原本的算法（整條一起扣最大值、直接用計分那一支）差不到一兆分之一 dB。"""
    frequencies = np.cumsum(np.random.default_rng(2270).uniform(0.05, 9.0, 900)) + 18.0
    levels = 80.0 + 25.0 * np.sin(frequencies / 7.0) - 30.0 * np.exp(-((frequencies - 300.0) / 2.0) ** 2)
    for width, octave in WIDTHS.items():
        top = levels.max()
        before = top + 10.0 * np.log10(_smooth_energy(np.log2(frequencies), 10.0 ** ((levels - top) / 10.0), octave))
        now, = smoothed_document({"width": width, "frequencies_hz": frequencies.tolist(), "curves": [levels.tolist()]})
        assert np.abs(np.asarray(now, dtype=float) - before).max() < 1e-12, width


# ---- 共用的讀回結果：誰都改不到下一個人拿到的那一份（#2261） ----


def _loose(value: object, where: str = "") -> list[str]:
    """還能就地改的容器在哪幾格。"""
    if isinstance(value, BaseModel):
        return [found for name, item in value.__dict__.items() for found in _loose(item, f"{where}.{name}")]
    if type(value) in {dict, list, set}:
        return [where]
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in _loose(item, f"{where}[{key}]")]
    if isinstance(value, list | tuple):
        return [found for item in value for found in _loose(item, f"{where}[]")]
    return []


def test_the_stored_copy_and_the_shell_around_it_cannot_be_edited(tmp_path: Path, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """走網頁讀結果的那一條路：存檔那一份的方案、外層的 ``loaded`` 都改不動，下一次讀回跟檔案一模一樣。"""
    path, targets = tmp_path / "results" / f"{'a' * 32}.json", config_path("quality_targets.toml")
    path.parent.mkdir()
    save_result(pair[0], path)
    handlers = GuiHandlers(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, startup_physics_identity=pair[0].physics_identity))
    opened = handlers._open_result(path, targets)
    saved, standing, on_disk = opened.saved(), opened.loaded.standing, path.read_bytes()
    assert saved is not None and saved == SchemeResult.model_validate_json(on_disk)
    speakers = cast(dict[str, object], saved.scheme.speakers)
    edits: tuple[Callable[[], object], ...] = (speakers.clear, lambda: speakers.update(left=None), lambda: speakers.popitem())
    for edit in edits:
        with pytest.raises(TypeError, match="不能就地改"):
            edit()
    swapped = LoadedResult(pair[1], ResultStanding.NEEDS_PHYSICS, pair[1].candidate)
    for name, other in (("loaded", swapped), ("saved", lambda: pair[1]), ("view", None), ("extra", 1)):
        with pytest.raises(AttributeError):
            setattr(opened, name, other)
    assert _loose(saved) == []
    again = handlers._open_result(path, targets)
    assert again is opened and again.loaded.standing is standing and again.loaded.result.scheme == pair[0].scheme
    assert again.saved() == SchemeResult.model_validate_json(on_disk) and path.read_bytes() == on_disk
