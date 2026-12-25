"""#1982：第一階段統一 0.1 吸音空殼，以及結果檔補存複數聲壓與三項低頻尺。

房間、門窗、材料全是編的。空殼抓「原方案沒被動、只清材料、阻抗不手抄」；結果檔抓「存的就是求解器那一份、三項尺對得上
獨立硬算的答案、竄改就拒收、舊檔照樣讀得回」。真的跑有限元素的只有兩間很小的房（長方形、切角），其餘用造數分片。
"""
from __future__ import annotations

import cmath
import copy
import importlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.quality_targets import QualityTargets
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.catalog_absorption import normalized_impedance_from_random_incidence_absorption, random_incidence_absorption
from aosr.physics.fem_batch import FemEnergyValues
from aosr.reporting.evaluation import ResultStanding
from aosr.reporting.scheme import Scheme, plan_room
from aosr.reporting.stage_one_result import (
    StageOneComparisonIdentity, StageOneResult, check_stage_one_prerequisites, identity_differences, load_stage_one_result, reload_stage_one_result,
    run_stage_one, save_stage_one_result, stage_one_comparison_identity, uniform_walls, wall_assumption_text,
)
from aosr.reporting.stage_one_walls import own_walls_key
from aosr.scoring.low_frequency_input import low_frequency_input
from aosr.scoring.low_frequency_three_axis_contract import ThreeAxisScore
from aosr.scoring.low_frequency_three_axis_settings import PREFIX
from aosr.scoring.receiver_set import primary_cross
from aosr.scoring.stage_one_low_frequency_contract import StageOneSeatCurve
from aosr.search.run import ComputeFailed
from aosr.search.stage_one_real_walls import _same_ruler
from tests.engine import _low_frequency_three_axis_reference as ref
from tests.engine import _stage_one_cases as cases
from tests.engine.test_scheme_pipeline import _many_fem
from tests.engine.test_stage_one_reload import _shift_current_axis

NO_INSET = {"front_inset_m": 0.0, "back_inset_m": 0.0}
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
# 斜邊要有 0.5 m 才算真的切到（room_plan.toml 的最短牆長）；短了會被當成沒切、走長方形那一路。
CUT = {"along_end_m": 0.45, "along_side_m": 0.4}
BASE = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
DOOR = {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}
SLANTED = {"kind": "constant_impedance", "impedance_pa_s_m": 1500.0}
TOLERANCE_DB = 1e-9
# #1982 才有的格子：舊檔一格都沒有。
PRESSURE_KEYS = ("fem_pressure_real", "fem_pressure_imag")


def _module(name: str) -> ModuleType:
    """受測的新東西逐題才取：改動前的主線上每一題各自紅，不是整支檔收集失敗。"""
    return importlib.import_module(f"aosr.reporting.{name}")


def _shell(scheme: Scheme) -> Scheme:
    shell = _module("stage_one_walls").uniform_absorption_shell_scheme(scheme)
    assert isinstance(shell, Scheme)
    return shell


# ---- 造方案 ----

def _small_document(*, cut: bool) -> dict[str, object]:
    """2.4×2.1×2.0 m 的小房間（網格小、算得快）：側牆 y0 有一扇門，其餘整面初始材質；``cut`` 再切掉前面兩個角、斜牆自己一種材質。"""
    document = cases.scheme().model_dump(mode="json")
    scene = document["scene"]
    scene["room_m"] = {"Lx": 2.4, "Ly": 2.1, "Lz": 2.0}
    scene.pop("impedance_pa_s_per_m_by_wall")
    walls: dict[str, list[dict[str, object]]] = {
        wall.wall_name(): [{"area": "whole_wall", "material": BASE}] for wall in Wall.all()}
    walls["y0"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": v, "material": material} for name, u, v, material in (
        ("door", [1.2, 2.0], [0.0, 1.8], DOOR), ("auto1", [0.0, 1.2], [0.0, 2.0], BASE),
        ("auto2", [1.2, 2.0], [1.8, 2.0], BASE), ("auto3", [2.0, 2.4], [0.0, 2.0], BASE))]
    scene["surface_zones_by_wall"] = walls
    if cut:
        scene["plan"] = {"front_wall": "x0", "left": NO_INSET, "right": NO_INSET, "front_left": CUT, "front_right": CUT,
                         "back_left": NO_CUT, "back_right": NO_CUT,
                         "corner_materials": {"front_left": {"material": SLANTED}, "front_right": {"material": SLANTED}}}
    names = list(document["speakers"])
    document["speakers"] = {name: {"x": 0.6, "y": y, "z": 1.0} for name, y in zip(names, (0.55, 1.5), strict=True)}
    document["receiver_set"] = primary_cross(primary_position_m=(1.7, 1.05, 1.0), offset_m=0.1).model_dump(mode="json")
    return dict(document)


def own_walls_scheme(*, cut: bool) -> Scheme:
    return Scheme.model_validate(_small_document(cut=cut))


def _with_uniform(scheme: Scheme, multiple: float) -> Scheme:
    """同一間房六面同一個阻抗（幾倍 ρc）；舊的 30 ρc 那一種寫法。"""
    scene = scheme.scene
    value = multiple * scene.density_kg_m3 * scene.sound_speed_m_s
    plan = None if scene.plan is None else scene.plan.model_copy(update={"corner_materials": None})
    return Scheme.model_validate(scheme.model_copy(update={"scene": scene.model_copy(update={
        "surface_zones_by_wall": None, "plan": plan,
        "impedance_pa_s_per_m_by_wall": {wall.wall_name(): value for wall in Wall.all()}})}).model_dump())


# ---- 0.1 空殼 ----

@pytest.mark.parametrize("cut", [False, True], ids=["rectangle", "cut-corners"])
def test_shell_impedance_comes_from_the_paris_inversion_and_the_schemes_own_air(cut: bool) -> None:
    scheme = own_walls_scheme(cut=cut)
    air = scheme.scene.model_copy(update={"density_kg_m3": 1.17, "sound_speed_m_s": 337.4})
    for item in (scheme, scheme.model_copy(update={"scene": air})):
        scene = item.scene
        rho_c = scene.density_kg_m3 * scene.sound_speed_m_s
        shell = _shell(item)
        walls = shell.scene.impedance_pa_s_per_m_by_wall
        assert walls is not None and set(walls) == {wall.wall_name() for wall in Wall.all()}
        expected = normalized_impedance_from_random_incidence_absorption(0.1) * rho_c
        assert {value.hex() for value in walls.values()} == {expected.hex()}
        assert abs(random_incidence_absorption(walls["floor"] / rho_c) - 0.1) < 1e-12
        assert (shell.scene.density_kg_m3, shell.scene.sound_speed_m_s) == (scene.density_kg_m3, scene.sound_speed_m_s)


@pytest.mark.parametrize("cut", [False, True], ids=["rectangle", "cut-corners"])
def test_shell_only_clears_materials_and_leaves_the_original_alone(cut: bool) -> None:
    """分區、門窗、斜牆材質全清掉；其餘每一格（房間尺寸、平面形狀、喇叭、座位、空氣、軸、用途、代號）逐字不變。"""
    scheme = own_walls_scheme(cut=cut)
    before = scheme.model_dump_json()
    shell = _shell(scheme)
    assert scheme.model_dump_json() == before
    assert shell.scene.surface_zones_by_wall is None
    expected = json.loads(before)
    expected["scene"].pop("surface_zones_by_wall")
    if cut:
        expected["scene"]["plan"].pop("corner_materials")
        assert shell.scene.plan is not None and shell.scene.plan.corner_materials is None
        assert shell.scene.plan.front_left.along_end_m == CUT["along_end_m"]
    document = shell.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    assert document == expected
    assert Scheme.model_validate_json(shell.model_dump_json()) == shell
    assert _shell(shell) == shell


def test_uncut_plan_with_picked_corners_stays_on_the_rectangle_solver() -> None:
    """全零平面只因為挑了斜牆材質才當長方形算；空殼跟著不帶平面，照樣走長方形那一路（#1966），跟沒有平面的空殼同一份牆。"""
    document = cases.scheme().model_dump(mode="json")
    document["scene"]["plan"] = {"front_wall": "x0", "left": NO_INSET, "right": NO_INSET, "front_left": NO_CUT, "front_right": NO_CUT,
                                 "back_left": NO_CUT, "back_right": NO_CUT, "corner_materials": {"front_left": {"material": SLANTED}}}
    picked = Scheme.model_validate(document)
    shell = _shell(picked)
    assert not plan_room(picked.scene) and not plan_room(shell.scene) and shell.scene.plan is None
    assert own_walls_key(shell) == own_walls_key(_shell(cases.scheme()))


@pytest.mark.parametrize("cut", [False, True], ids=["rectangle", "cut-corners"])
def test_shell_is_its_own_wall_assumption(cut: bool) -> None:
    scheme = own_walls_scheme(cut=cut)
    shell, old = _shell(scheme), _with_uniform(scheme, 30.0)
    check_stage_one_prerequisites(shell)
    assert uniform_walls(shell) and not uniform_walls(scheme)
    assert "71.5 ρc" in wall_assumption_text(shell)
    assert len({own_walls_key(shell), own_walls_key(scheme), own_walls_key(old)}) == 3
    # 門窗的材料不再影響：換一扇門，空殼還是同一套牆。
    text = json.dumps(_small_document(cut=cut)).replace("9000.0", "7000.0")
    other = Scheme.model_validate_json(text)
    assert own_walls_key(other) != own_walls_key(scheme)
    assert own_walls_key(_shell(other)) == own_walls_key(shell)


def test_shell_never_shares_a_table_with_the_own_walls_or_the_old_thirty_rho_c(monkeypatch: pytest.MonkeyPatch) -> None:
    scheme = cases.scheme()
    results = [_run(monkeypatch, item) for item in (_shell(scheme), _with_uniform(scheme, 30.0))]
    shell, old = (stage_one_comparison_identity(item) for item in results)
    assert identity_differences(shell, old) == ("牆面與空氣假設",)
    own = results[0].model_copy(update={"scheme": own_walls_scheme(cut=False)})
    assert "牆面與空氣假設" in identity_differences(shell, stage_one_comparison_identity(own))


# ---- 造數分片：帶複數聲壓 ----

def _pressure(energy: float, speaker: str, frequency: float) -> complex:
    """大小照替身能量開根號，相位照喇叭與頻率轉：左右相加時有的頻率加強、有的抵消。"""
    turn = 0.031 if speaker == "left" else 0.047
    return cmath.rect(math.sqrt(energy), turn * frequency)


Slices = dict[str, dict[tuple[str, str], tuple[float, ...]]]


def pressure_slices(
    *, room: Room, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
    wall_impedances: Mapping[Wall, float], frequencies_hz: tuple[float, ...],
    density_kg_m3: float, sound_speed_m_s: float, frequency_indices: Sequence[int],
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    found: dict[str, dict[tuple[str, str], tuple[float, ...]]] = {}
    for name, (sources, receivers) in candidates.items():
        rows = _many_fem(room=room, sources=sources, receivers=receivers, wall_impedances=wall_impedances,
                         frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        found[name] = {}
        for pair, energies in rows.items():
            values = [_pressure(energies[index], pair[0], frequencies_hz[index]) for index in frequency_indices]
            found[name][pair] = FemEnergyValues((float(abs(value) ** 2) for value in values), values)
    return found


def _run(monkeypatch: pytest.MonkeyPatch, scheme: Scheme, *, pressures: bool = True) -> StageOneResult:
    parts = cases.shards(monkeypatch, scheme, solver=pressure_slices) if pressures else cases.shards(monkeypatch, scheme)
    return run_stage_one(scheme, shards=parts, **cases.run_kwargs())


def _seats(result: StageOneResult) -> dict[tuple[str, str], StageOneSeatCurve]:
    return {(speaker.speaker_id, seat.receiver_id): seat for speaker in result.curves
            for seat in (speaker.primary, *speaker.surrounding)}


def _seat_pressures(seat: StageOneSeatCurve) -> list[complex]:
    real, imag = (getattr(seat, key) for key in PRESSURE_KEYS)
    return [complex(a, b) for a, b in zip(real, imag, strict=True)]


def _answer(result: StageOneResult, *, summed: bool) -> dict[str, float]:
    """獨立硬算的答案（#1977 考卷那一支，不呼叫產品的量法）：從存下的曲線換成 dB；``summed`` 先把左右複數聲壓相加。"""
    frequencies = np.asarray(low_frequency_axis_frequencies(result.low_frequency_axis)[0])
    seats = _seats(result)
    names = {point.receiver_id: point.direction_relative_to_primary or "main" for point in result.scheme.receiver_set.points}
    ids = [speaker.speaker_id for speaker in result.curves]

    def level(values: Sequence[float | None]) -> ref.Curve:
        return np.asarray(10.0 * np.log10(np.asarray(values, dtype=np.float64)))

    if summed:
        return ref.expected(frequencies, [{name: level([abs(a + b) ** 2 for a, b in zip(
            *(_seat_pressures(seats[speaker, receiver]) for speaker in ids), strict=True)])
            for receiver, name in names.items()}])
    return ref.expected(frequencies, [{name: level(seats[speaker, receiver].fem_energy)
                                       for receiver, name in names.items()} for speaker in ids])


def _assert_numbers(score: ThreeAxisScore | None, want: Mapping[str, float]) -> None:
    assert score is not None and score.state == "scored"
    got: dict[str, float | None] = {item.name: item.value_db for item in score.components}
    got |= {"axis_low": score.axis_low, "axis_mid": score.axis_mid, "axis_seat": score.axis_seat, "sum3": score.sum3}
    assert set(got) == set(want)
    for name, value in got.items():
        assert value is not None and abs(value - want[name]) < TOLERANCE_DB, name


# ---- 存檔：複數聲壓與三項尺 ----

def test_result_keeps_the_solver_pressures_bit_by_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    item = cases.scheme()
    result = _run(monkeypatch, item)
    walls = item.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    frequencies = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)[0]
    solved = pressure_slices(
        room=item.scene.room_m, candidates={"x": (item.speakers, {p.receiver_id: Point(*p.position_m) for p in item.receiver_set.points})},
        wall_impedances={wall: walls[wall.wall_name()] for wall in Wall.all()}, frequencies_hz=frequencies,
        density_kg_m3=item.scene.density_kg_m3, sound_speed_m_s=item.scene.sound_speed_m_s,
        frequency_indices=range(len(frequencies)))["x"]
    seats = _seats(result)
    assert set(seats) == set(solved)
    for pair, seat in seats.items():
        values = solved[pair]
        assert isinstance(values, FemEnergyValues)
        assert _seat_pressures(seat) == list(values.pressures)
        assert [float(abs(value) ** 2) for value in _seat_pressures(seat)] == list(seat.fem_energy) == list(values)


def test_both_rulers_match_the_independent_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """左右各自量對存下的能量、左右疊加對存下的複數聲壓；兩份答案差很多，接反或拿能量相加都會紅。"""
    result = _run(monkeypatch, cases.scheme())
    pair, summed = _answer(result, summed=False), _answer(result, summed=True)
    assert abs(pair["wide_dip_rms_mid_db"] - summed["wide_dip_rms_mid_db"]) > 0.1
    _assert_numbers(getattr(result, "three_axis"), pair)
    _assert_numbers(getattr(result, "three_axis_coherent_sum"), summed)
    assert getattr(result, "three_axis").basis == "speaker_pair"
    assert getattr(result, "three_axis_coherent_sum").basis == "coherent_sum"


def test_new_result_round_trips_and_reloads_as_current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, cases.scheme())
    path = tmp_path / "result.json"
    save_stage_one_result(result, path)
    text = path.read_text(encoding="utf-8")
    assert all(f'"{key}"' in text for key in (*PRESSURE_KEYS, "three_axis", "three_axis_coherent_sum", "three_axis_settings"))
    back = load_stage_one_result(path)
    assert back == result and back.model_dump_json() == text
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=result.physics_identity)
    assert loaded.standing is ResultStanding.CURRENT
    assert loaded.result == loaded.stored == result


def test_shards_without_pressures_still_get_the_per_speaker_ruler(monkeypatch: pytest.MonkeyPatch) -> None:
    """舊分片沒有複數聲壓：左右各自量照算，疊加版留空、檔裡也沒有那幾格，不拿能量湊。"""
    result = _run(monkeypatch, cases.scheme(), pressures=False)
    _assert_numbers(getattr(result, "three_axis"), _answer(result, summed=False))
    assert getattr(result, "three_axis_coherent_sum") is None
    text = result.model_dump_json()
    assert not any(key in text for key in (*PRESSURE_KEYS, "three_axis_coherent_sum"))


# ---- 竄改 ----

def _part(data: dict[str, object], name: str) -> dict[str, object]:
    value = data[name]
    assert isinstance(value, dict)
    return value


def _rows(data: dict[str, object], name: str) -> list[dict[str, object]]:
    value = data[name]
    assert isinstance(value, list)
    return value


def _first_seat(data: dict[str, object]) -> dict[str, list[float]]:
    seat = _rows(data, "curves")[0]["primary"]
    assert isinstance(seat, dict)
    return seat


def _strip_pressures(data: dict[str, object]) -> None:
    for speaker in _rows(data, "curves"):
        for seat in (_part(speaker, "primary"), *_rows(speaker, "surrounding")):
            for key in PRESSURE_KEYS:
                del seat[key]


def _bump(name: str, key: str) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        value = _part(data, name)[key]
        assert isinstance(value, float)
        _part(data, name)[key] = value + 0.25
    return damage


def _break_component(name: str) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        value = _rows(_part(data, name), "components")[0]["value_db"]
        assert isinstance(value, float)
        _rows(_part(data, name), "components")[0]["value_db"] = value + 0.25
    return damage


def _set_point(key: str, change: Callable[[float], float]) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        _first_seat(data)[key][5] = change(_first_seat(data)[key][5])
    return damage


def _drop_from_first_seat(*keys: str) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        for key in keys:
            del _first_seat(data)[key]
    return damage


def _drop_last_point(data: dict[str, object]) -> None:
    for key in PRESSURE_KEYS:
        _first_seat(data)[key].pop()


def _set_setting(key: str, value: object) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        assert _part(data, "three_axis_settings")[key] != value
        _part(data, "three_axis_settings")[key] = value
    return damage


def _set_band(data: dict[str, object]) -> None:
    _part(_part(data, "three_axis_settings"), "measure")["low_band_hz"] = [30.0, 90.0]


def _set_weight(data: dict[str, object]) -> None:
    weights = _part(data, "three_axis_settings")["weights"]
    assert isinstance(weights, list)
    weights[0][1] += 1.0


def _set_axis_rows(keep: int, repeat: int) -> Callable[[dict[str, object]], None]:
    """三軸相加那張權重表只留前 ``keep`` 列、再重複最後 ``repeat`` 列。"""
    def damage(data: dict[str, object]) -> None:
        rows = _part(data, "three_axis_settings")["axis_weights"]
        assert isinstance(rows, list) and len(rows) == 3
        rows[:] = rows[:keep] + rows[keep - repeat:keep]
    return damage


def _set_evaluation(key: str, value: str) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        assert _part(data, "three_axis_evaluation")[key] != value
        _part(data, "three_axis_evaluation")[key] = value
    return damage


def _drop(name: str) -> Callable[[dict[str, object]], None]:
    def damage(data: dict[str, object]) -> None:
        del data[name]
    return damage


def _another_candidate(data: dict[str, object]) -> None:
    for name in ("three_axis_evaluation", "three_axis", "three_axis_coherent_sum_evaluation", "three_axis_coherent_sum"):
        _part(data, name)["candidate_id"] = "other"


def _set_in_payload(name: str, where: str, key: str, value: str) -> Callable[[dict[str, object]], None]:
    """量測裡引用的曲線、座位或喇叭換成這份結果沒有的；分數不受影響，只有引用核對擋得住。"""
    def damage(data: dict[str, object]) -> None:
        payload = _part(_part(data, name), "payload")
        worst_seat = _part(payload, "worst_seat")
        # 挑一個不是最差的座位來改，不然「最差座位要在清單裡」那一條會先擋下。
        owner = {"curve": lambda: _rows(payload, "curves")[0],
                 "seat": lambda: next(seat for seat in _rows(_rows(payload, "curves")[0], "seats") if seat != worst_seat),
                 "worst": lambda: _part(payload, "worst_raw_peak_low"), "worst-seat": lambda: worst_seat}[where]()
        assert owner[key] != value
        owner[key] = value
    return damage


def _copy_other_basis(data: dict[str, object]) -> None:
    data["three_axis_coherent_sum"] = copy.deepcopy(data["three_axis"])


DAMAGES: dict[str, Callable[[dict[str, object]], None]] = {
    "real-changed": _set_point("fem_pressure_real", lambda value: value + 1e-6),
    "imag-changed": _set_point("fem_pressure_imag", lambda value: value + 1e-6),
    "real-missing": _drop_from_first_seat("fem_pressure_real"),
    "imag-missing": _drop_from_first_seat("fem_pressure_imag"),
    "real-not-finite": _set_point("fem_pressure_real", lambda value: math.inf),
    "imag-not-finite": _set_point("fem_pressure_imag", lambda value: math.nan),
    "energy-changed": _set_point("fem_energy", lambda value: math.nextafter(value, math.inf)),
    "pressure-too-short": _drop_last_point,
    "one-seat-without-pressure": _drop_from_first_seat(*PRESSURE_KEYS),
    "axis-score": _bump("three_axis", "axis_low"),
    "axis-sum": _bump("three_axis", "sum3"),
    "component": _break_component("three_axis"),
    "coherent-axis-score": _bump("three_axis_coherent_sum", "axis_mid"),
    "coherent-component": _break_component("three_axis_coherent_sum"),
    "coherent-is-the-other-basis": _copy_other_basis,
    "settings-weight": _set_weight,
    "settings-measure": _set_band,
    "settings-purpose": _set_setting("purpose", "other_room"),
    "settings-fingerprint": _set_setting("fingerprint", "0" * 64),
    "settings-axis-row-missing": _set_axis_rows(2, 0),
    "settings-axis-row-twice": _set_axis_rows(3, 1),
    "evaluation-of-another-axis": _set_evaluation("low_frequency_axis", LowFrequencyAxis.SEARCH_48.value),
    "score-missing": _drop("three_axis"),
    "settings-missing": _drop("three_axis_settings"),
    "coherent-without-pressures": _strip_pressures,
    "evaluation-missing": _drop("three_axis_evaluation"),
    "coherent-evaluation-missing": _drop("three_axis_coherent_sum_evaluation"),
    "ruler-of-another-candidate": _another_candidate,
    "other-report": _set_in_payload("three_axis_evaluation", "curve", "primary_report_id", "fem-left-other"),
    "other-seat": _set_in_payload("three_axis_evaluation", "seat", "receiver_id", "other"),
    "worst-of-no-speaker": _set_in_payload("three_axis_evaluation", "worst", "speaker_id", "center"),
    "worst-seat-not-listed": _set_in_payload("three_axis_evaluation", "worst-seat", "receiver_id", "other"),
    "coherent-other-report": _set_in_payload("three_axis_coherent_sum_evaluation", "curve", "primary_report_id", "fem-left-main"),
}


@pytest.mark.parametrize("damage", sorted(DAMAGES))
def test_tampered_result_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str) -> None:
    """只改一格就拒收；嚴格讀法與讀回分級那一條路都一樣。"""
    document = json.loads(_run(monkeypatch, cases.scheme()).model_dump_json())
    StageOneResult.model_validate(document)
    assert document["three_axis"] and document["three_axis_coherent_sum"]
    DAMAGES[damage](document)
    with pytest.raises(ValidationError):
        StageOneResult.model_validate(document)
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=document["physics_identity"])


def test_pressures_on_only_some_curves_are_refused_even_without_the_summed_ruler(monkeypatch: pytest.MonkeyPatch) -> None:
    document = json.loads(_run(monkeypatch, cases.scheme()).model_dump_json())
    for name in ("three_axis_coherent_sum_evaluation", "three_axis_coherent_sum"):
        del document[name]
    StageOneResult.model_validate(document)
    _drop_from_first_seat(*PRESSURE_KEYS)(document)
    with pytest.raises(ValidationError, match="只有一部分帶複數聲壓"):
        StageOneResult.model_validate(document)


@pytest.mark.parametrize(("pressure", "reason"), [
    ({"fem_pressure_real": (3.0,)}, "同時存在或同時省略"), ({"fem_pressure_imag": (4.0,)}, "同時存在或同時省略"),
    ({"fem_pressure_real": (3.0, 3.0), "fem_pressure_imag": (4.0, 4.0)}, "等長"),
    ({"fem_pressure_real": (math.inf,), "fem_pressure_imag": (4.0,)}, "有限值"),
    ({"fem_pressure_real": (3.0,), "fem_pressure_imag": (math.nan,)}, "有限值"),
    ({"fem_pressure_real": (3.0,), "fem_pressure_imag": (5.0,)}, "逐位相等"),
    ({"fem_pressure_real": (1e200,), "fem_pressure_imag": (1e308,)}, "逐位相等"),
    ({"fem_pressure_real": (1e200,), "fem_pressure_imag": (0.0,), "fem_energy": (math.inf,)}, "fem_energy 都必須是有限值"),
    ({"fem_pressure_real": (3.0,), "fem_pressure_imag": (4.0,), "fem_energy": (None,)}, "fem_energy 都必須是有限值"),
])
def test_one_curve_names_what_is_wrong_with_its_pressure(pressure: dict[str, tuple[float | None, ...]], reason: str) -> None:
    """單獨一條曲線：3＋4i 配能量 25；每一種壞法各說各的原因，大到溢位也是拒收、不是程式當掉。"""
    curve = {"receiver_id": "main", "direction_relative_to_primary": None, "report_id": "fem-left-main",
             "frequencies_hz": (50.0,), "fem_energy": (25.0,)}
    good = StageOneSeatCurve.model_validate({**curve, "fem_pressure_real": (3.0,), "fem_pressure_imag": (4.0,)})
    assert _seat_pressures(good) == [3 + 4j]
    with pytest.raises(ValidationError, match=reason):
        StageOneSeatCurve.model_validate({**curve, **pressure})


@pytest.mark.parametrize("energy", [math.inf, math.nan, None, 0.0, -1.0])
def test_energy_without_pressure_still_takes_what_the_ruler_calls_unavailable(energy: float | None) -> None:
    """沒有複數聲壓的曲線照舊：量不了的能量留給評估器說不可估，建構時不擋。"""
    curve = StageOneSeatCurve(receiver_id="main", direction_relative_to_primary=None, report_id="fem-left-main",
                              frequencies_hz=(50.0,), fem_energy=(energy,))
    assert repr(curve.fem_energy) == repr((energy,)) and curve.pressures is None


def test_curve_order_is_not_part_of_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """左右兩支的曲線倒過來存是同一份結果，不當壞檔（第一階段評估那一半本來就這樣收）。"""
    document = json.loads(_run(monkeypatch, cases.scheme()).model_dump_json())
    document["curves"].reverse()
    assert getattr(StageOneResult.model_validate(document), "three_axis_coherent_sum") is not None


# ---- 引用要整串對上、設定的單位與鍵、最差點的頻率、不可估的喇叭（PR #1987 第 1 輪審查） ----

def _both_readers_refuse(document: dict[str, object], path: Path, reason: str) -> None:
    """嚴格讀法與讀回分級那一條路都要拒收，而且說的是同一個原因。"""
    with pytest.raises(ValidationError, match=reason):
        StageOneResult.model_validate(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=str(document["physics_identity"]))


def _fresh(monkeypatch: pytest.MonkeyPatch, solver: Callable[..., Slices] = pressure_slices) -> dict[str, object]:
    """一份剛算好、還沒動過手腳的結果檔內容。"""
    item = cases.scheme()
    result = run_stage_one(item, shards=cases.shards(monkeypatch, item, solver=solver), **cases.run_kwargs())
    document = json.loads(result.model_dump_json())
    assert isinstance(document, dict)
    StageOneResult.model_validate(document)
    return document


@pytest.mark.parametrize("pressures", [True, False], ids=["with-pressures", "energy-only"])
def test_primary_seat_may_have_a_plus_sign_in_its_name(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pressures: bool) -> None:
    """主位叫 ``A+B`` 是合法代號：算得出、存得下、讀得回，讀回還是現行。"""
    document = cases.scheme().model_dump(mode="json")
    main = next(point for point in document["receiver_set"]["points"] if point["role"] == "primary")
    main["receiver_id"] = "A+B"
    result = _run(monkeypatch, Scheme.model_validate(document), pressures=pressures)
    pair, summed = result.three_axis_evaluation, result.three_axis_coherent_sum_evaluation
    assert pair is not None and pair.payload is not None
    assert [curve.primary_report_id for curve in pair.payload.curves] == ["fem-left-A+B", "fem-right-A+B"]
    if pressures:
        assert summed is not None and summed.payload is not None
        assert [curve.primary_report_id for curve in summed.payload.curves] == ["fem-left-A+B+fem-right-A+B"]
    path = tmp_path / "plus.json"
    save_stage_one_result(result, path)
    assert load_stage_one_result(path) == result
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=result.physics_identity)
    assert loaded.standing is ResultStanding.CURRENT and loaded.result == loaded.stored == result


@pytest.mark.parametrize("name", ["three_axis_evaluation", "three_axis_coherent_sum_evaluation"], ids=["speaker-pair", "coherent-sum"])
def test_report_named_twice_over_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """報表代號改成「自己＋自己」：拆開去重後看起來一樣，整串比就不是同一份。"""
    document = _fresh(monkeypatch)
    curve = _rows(_part(_part(document, name), "payload"), "curves")[0]
    curve["primary_report_id"] = f"{curve['primary_report_id']}+{curve['primary_report_id']}"
    _both_readers_refuse(document, tmp_path / "twice.json", "引用的曲線、座位或方向")


def test_summed_report_may_name_the_two_speakers_either_way_round(monkeypatch: pytest.MonkeyPatch) -> None:
    document = _fresh(monkeypatch)
    curve = _rows(_part(_part(document, "three_axis_coherent_sum_evaluation"), "payload"), "curves")[0]
    assert curve["primary_report_id"] == "fem-left-main+fem-right-main"
    curve["primary_report_id"] = "fem-right-main+fem-left-main"
    StageOneResult.model_validate(document)


@pytest.mark.parametrize("row", range(7))
@pytest.mark.parametrize(("key", "reason"), [("unit", "單位必須是 dB"), ("key", "鍵必須是")])
def test_target_row_of_another_unit_or_key_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: int, key: str, reason: str) -> None:
    """指紋、量測、分數都沒動，只把一格目標的單位換成 Hz，或換成隔壁那一項的鍵。"""
    document = _fresh(monkeypatch)
    targets = _part(document, "three_axis_settings")["targets"]
    assert isinstance(targets, list) and len(targets) == 7
    targets[row][1][key] = "Hz" if key == "unit" else targets[(row + 1) % 7][1]["key"]
    _both_readers_refuse(document, tmp_path / "target.json", reason)


WORST_POINTS = {"worst_wide_dip_low": "low_band_hz", "worst_raw_peak_low": "low_band_hz",
                "worst_wide_dip_mid": "mid_band_hz", "worst_raw_peak_mid": "mid_band_hz"}


def _bounds(measure: dict[str, object], band: str) -> tuple[float, float]:
    value = measure[band]
    assert isinstance(value, list)
    low, high = value
    return float(low), float(high)


def _wrong_frequency(document: dict[str, object], measure: dict[str, object], band: str, where: str) -> float:
    """頻率軸上沒有的（軸外、段內兩點之間），或軸上有但不在那一段的；都從存下的軸與頻段現算，不寫死。"""
    if where == "far-away":
        return 99999.0
    axis = _first_seat(document)["frequencies_hz"]
    low, high = _bounds(measure, band)
    inside = [value for value in axis if low <= value <= high]
    if where == "between-points":
        return (inside[0] + inside[1]) / 2.0
    low, high = _bounds(measure, "mid_band_hz" if band == "low_band_hz" else "low_band_hz")
    return next(value for value in axis if low <= value <= high and value not in inside)


@pytest.mark.parametrize("where", ["far-away", "between-points", "other-band"])
@pytest.mark.parametrize("point", sorted(WORST_POINTS))
@pytest.mark.parametrize("name", ["three_axis_evaluation", "three_axis_coherent_sum_evaluation"], ids=["speaker-pair", "coherent-sum"])
def test_worst_point_must_be_a_stored_frequency_of_its_own_band(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, point: str, where: str) -> None:
    document = _fresh(monkeypatch)
    evaluation = _part(document, name)
    frequency = _wrong_frequency(document, _part(evaluation, "measure"), WORST_POINTS[point], where)
    assert (frequency in _first_seat(document)["frequencies_hz"]) == (where == "other-band")
    _part(_part(evaluation, "payload"), point)["frequency_hz"] = frequency
    _both_readers_refuse(document, tmp_path / "worst.json", "最差點的頻率")


def silent_slices(
    *, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]], frequency_indices: Sequence[int], **_: object,
) -> Slices:
    """整間房沒聲音：能量與聲壓都是 0，取不了 dB，每一份尺都不可估。"""
    quiet = FemEnergyValues((0.0,) * len(frequency_indices), (0j,) * len(frequency_indices))
    return {name: {(speaker, receiver): quiet for speaker in sources for receiver in receivers}
            for name, (sources, receivers) in candidates.items()}


@pytest.mark.parametrize(("name", "speaker"), [
    ("three_axis_evaluation", "center"), ("three_axis_evaluation", "coherent_sum"), ("three_axis_evaluation", None),
    ("three_axis_coherent_sum_evaluation", "center"), ("three_axis_coherent_sum_evaluation", "left"),
    ("three_axis_coherent_sum_evaluation", None)])
def test_unavailable_ruler_must_blame_a_speaker_of_this_result(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, speaker: str | None) -> None:
    """左右各自量只能點名這份結果的喇叭，左右疊加只能點名疊加那一條；方案一定剛好兩支，不點名也不收。"""
    document = _fresh(monkeypatch, silent_slices)
    blamed = {part: [item["speaker_id"] for item in _rows(_part(document, part), "unavailable")]
              for part in ("three_axis_evaluation", "three_axis_coherent_sum_evaluation")}
    assert blamed == {"three_axis_evaluation": ["left", "right"], "three_axis_coherent_sum_evaluation": ["coherent_sum"]}
    _rows(_part(document, name), "unavailable")[0]["speaker_id"] = speaker
    _both_readers_refuse(document, tmp_path / "blame.json", "不可估")


# ---- 舊檔與讀回分級 ----

def test_old_file_without_the_new_fields_reads_back_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """改動前存的檔：曲線只有能量、沒有三項尺那幾格。讀回不補寫成 null、不當壞檔、也不說要重量。"""
    full = json.loads(_run(monkeypatch, cases.scheme()).model_dump_json())
    assert full["three_axis"]
    _strip_pressures(full)
    document = {key: value for key, value in full.items() if not key.startswith("three_axis")}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    stored = load_stage_one_result(path)
    assert json.loads(stored.model_dump_json()) == document
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=stored.physics_identity)
    assert loaded.standing is ResultStanding.CURRENT
    assert loaded.result == loaded.stored == stored
    assert getattr(loaded.result, "three_axis") is None and getattr(loaded.result, "three_axis_coherent_sum") is None


THREE_AXIS_LABELS = ("三項低頻尺設定指紋", "三項低頻尺量測版本", "三項低頻尺分數版本")
UNSMOOTHED = Path(__file__).parent / "data" / "low_frequency_three_axis_v1_unsmoothed_difference.json"


def test_file_with_the_unsmoothed_difference_reads_back_and_is_remeasured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """左右差改成先平滑再相減之前存的檔（#2161）：分數照當時的版本核得過、讀得回；重新讀取改判重量，不能跟現在的同表。

    那五格是改之前的程式對同一個合成控制組實跑存下的。"""
    now = _run(monkeypatch, cases.scheme())
    old_part = json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["stage_one"]
    document = {**json.loads(now.model_dump_json()), **old_part}
    path = tmp_path / "unsmoothed.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    stored = load_stage_one_result(path)
    assert stored.three_axis is not None and stored.three_axis.score_version == "aosr.scoring.low_frequency_three_axis_score.v1"
    assert json.loads(stored.model_dump_json()) == document
    assert identity_differences(stage_one_comparison_identity(stored), stage_one_comparison_identity(now)) == THREE_AXIS_LABELS
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=now.physics_identity)
    assert loaded.standing is ResultStanding.REMEASURED
    assert loaded.stored == stored and loaded.result == now
    # 舊檔的分數照樣守：改一個數字、或把分數改成新版號都拒收。
    for change in ({"sum3": 0.125}, {"score_version": "aosr.scoring.low_frequency_three_axis_score.v2"}):
        path.write_text(json.dumps({**document, "three_axis": {**old_part["three_axis"], **change}}), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_stage_one_result(path)


@pytest.mark.parametrize("parts", [("three_axis_evaluation", "three_axis"),
                                   ("three_axis_coherent_sum_evaluation", "three_axis_coherent_sum")])
def test_two_versions_spliced_into_one_file_are_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: tuple[str, str]) -> None:
    """#2161 審查：同一條曲線的舊量測配現在的設定指紋，跟新的疊加版湊成一份，分數自己核得過；兩份量測版本不同就拒收。"""
    now = _run(monkeypatch, cases.scheme())
    assert now.three_axis is not None and identity_differences(*[stage_one_comparison_identity(now)] * 2) == ()
    document, old = json.loads(now.model_dump_json()), json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["stage_one"]
    for name in parts:
        document[name] = old[name]
    document[parts[1]]["settings_fingerprint"] = now.three_axis.settings_fingerprint
    _both_readers_refuse(document, tmp_path / "spliced.json", "版本")


def test_old_measurements_under_the_present_settings_never_share_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份量測都換成舊的、設定指紋寫成現在的（自己一致，讀得回）：同表核對與真牆並列都照量測與分數版本擋。"""
    now = _run(monkeypatch, cases.scheme())
    assert now.three_axis is not None
    document, old = json.loads(now.model_dump_json()), json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["stage_one"]
    for name in ("three_axis_evaluation", "three_axis", "three_axis_coherent_sum_evaluation", "three_axis_coherent_sum"):
        document[name] = old[name]
    for name in ("three_axis", "three_axis_coherent_sum"):
        document[name]["settings_fingerprint"] = now.three_axis.settings_fingerprint
    spliced = StageOneResult.model_validate_json(json.dumps(document))
    ours, other = stage_one_comparison_identity(now), stage_one_comparison_identity(spliced)
    assert identity_differences(ours, other) == THREE_AXIS_LABELS[1:]
    with pytest.raises(ComputeFailed, match="三項低頻尺"):
        _same_ruler(spliced, now)
    _same_ruler(now, now)


def test_a_comparison_identity_saved_before_versions_were_recorded_still_matches_its_own_results(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """舊的 01 細算摘要記過設定指紋、沒記版本：那時只有第一版，跟自己那場的舊結果照樣同表，跟現在量的不同表。

    連設定指紋都沒有的更舊摘要，版本也留空。"""
    now = _run(monkeypatch, cases.scheme())
    old = StageOneResult.model_validate_json(json.dumps(
        {**json.loads(now.model_dump_json()), **json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["stage_one"]}))
    adapter = TypeAdapter(StageOneComparisonIdentity)
    recorded = adapter.dump_python(stage_one_comparison_identity(old), mode="json")
    for name in [name for name in recorded if name.startswith("three_axis") and name.endswith("version")]:
        del recorded[name]
    read = adapter.validate_json(json.dumps(recorded))
    assert identity_differences(stage_one_comparison_identity(old), read) == ()
    assert identity_differences(stage_one_comparison_identity(now), read) == THREE_AXIS_LABELS
    del recorded["three_axis_settings_fingerprint"]
    assert identity_differences(stage_one_comparison_identity(old), adapter.validate_json(json.dumps(recorded))) == THREE_AXIS_LABELS


def _changed_registry(change: str) -> QualityTargets:
    """只動三項尺自己的登記格：``weights`` 換合分權重，``range`` 換量法頻段。"""
    registry = cases.run_kwargs()["registry"]
    section = registry.stage_one(cases.scheme().purpose)
    if change == "weights":
        section = section.model_copy(update={"weight": tuple(table.model_copy(update={"item": tuple(
            row.model_copy(update={"value": row.value * 3.0}) if row.name.startswith("wide_dip") else row for row in table.item)})
            if table.key.startswith(PREFIX) else table for table in section.weight)})
    else:
        section = section.model_copy(update={"setting": tuple(entry.model_copy(update={"value": (30.0, 90.0)})
            if entry.key == PREFIX + "low_band_hz" else entry for entry in section.setting)})
    return registry.model_copy(update={"stage_one_sections": tuple(
        section if old.name == section.name else old for old in registry.stage_one_sections)})


@pytest.mark.parametrize(("change", "standing"), [("weights", ResultStanding.RERANKED), ("range", ResultStanding.REMEASURED)])
def test_reload_rescores_the_ruler_with_the_current_registry(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, standing: ResultStanding) -> None:
    stored = _run(monkeypatch, cases.scheme())
    path = tmp_path / "result.json"
    save_stage_one_result(stored, path)
    loaded = reload_stage_one_result(path, registry=_changed_registry(change), physics_identity=stored.physics_identity)
    assert loaded.standing is standing
    for name in ("three_axis", "three_axis_coherent_sum", "three_axis_settings"):
        assert getattr(loaded.result, name) != getattr(stored, name), name
    assert loaded.result.score == stored.score and loaded.stored == stored


def test_reload_remeasures_the_per_speaker_ruler_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """沒有複數聲壓的檔只有左右各自量那一份：量法換了照樣要說重量，不能靠疊加版那一份代勞。"""
    stored = _run(monkeypatch, cases.scheme(), pressures=False)
    path = tmp_path / "result.json"
    save_stage_one_result(stored, path)
    loaded = reload_stage_one_result(path, registry=_changed_registry("range"), physics_identity=stored.physics_identity)
    assert loaded.standing is ResultStanding.REMEASURED
    assert getattr(loaded.result, "three_axis") != getattr(stored, "three_axis")


def test_flipped_phase_keeps_the_energy_but_reload_remeasures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一個座位整條反相：能量一個位元都沒變，能量核對看不出來；讀回從曲線重量，疊加版對不上就改判重量。"""
    stored = _run(monkeypatch, cases.scheme())
    document = json.loads(stored.model_dump_json())
    for key in PRESSURE_KEYS:
        _first_seat(document)[key] = [-value for value in _first_seat(document)[key]]
    path = tmp_path / "flipped.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity=stored.physics_identity)
    assert loaded.standing is ResultStanding.REMEASURED
    _assert_numbers(getattr(loaded.result, "three_axis_coherent_sum"), _answer(loaded.result, summed=True))
    assert getattr(loaded.result, "three_axis") == getattr(stored, "three_axis")


def test_axis_revision_keeps_the_stored_ruler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """低頻軸改版、物理身分跟著換的檔：舊軸曲線現在量不了，三項尺照存檔顯示，不當壞檔。"""
    stored = _run(monkeypatch, cases.scheme())
    path = tmp_path / "result.json"
    save_stage_one_result(stored, path)
    _shift_current_axis(monkeypatch)
    loaded = reload_stage_one_result(path, registry=cases.run_kwargs()["registry"], physics_identity="phys-v1:" + "f" * 64)
    assert loaded.standing is ResultStanding.NEEDS_PHYSICS
    for name in ("three_axis", "three_axis_coherent_sum"):
        assert getattr(stored, name) is not None
        assert getattr(loaded.result, name) == getattr(stored, name)


def test_assembly_refuses_pressures_for_only_some_pairs() -> None:
    """組輸入那一支：聲壓要嘛每一對都有、要嘛都沒有；不給時跟以前一樣，曲線上沒有那兩格。"""
    receivers = primary_cross(primary_position_m=(1.0, 1.0, 1.0), offset_m=0.1)
    frequencies = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)[0]
    pairs = [("L", point.receiver_id) for point in receivers.points]
    pressures = {pair: (1j,) * len(frequencies) for pair in pairs}

    def assemble(**extra: object) -> object:
        build: Callable[..., object] = low_frequency_input
        return build(candidate_id="a", speaker_ids=["L"], receiver_set=receivers, axis=LowFrequencyAxis.SEARCH,
                     energies={pair: (1.0,) * len(frequencies) for pair in pairs},
                     frequency_hex=tuple(float(value).hex() for value in frequencies), **extra)

    assert assemble() == assemble(pressures=None) != assemble(pressures=pressures)
    with pytest.raises(ValueError, match="複數聲壓"):
        assemble(pressures={pair: pressures[pair] for pair in pairs[:-1]})


# ---- 真的跑一次有限元素 ----

@pytest.mark.parametrize("cut", [False, True], ids=["rectangle", "cut-corners"])
def test_real_solver_runs_the_shell_and_stores_everything(tmp_path: Path, cut: bool) -> None:
    """不換替身：0.1 空殼從網格、求解到存檔讀回整條走一次；求解器的能量就是存下那一份聲壓的 ``float(abs(p) ** 2)``。"""
    shell = _shell(own_walls_scheme(cut=cut))
    result = run_stage_one(shell, **cases.run_kwargs())
    for seat in _seats(result).values():
        assert [float(abs(value) ** 2).hex() for value in _seat_pressures(seat)] == [
            float(value).hex() for value in seat.fem_energy if value is not None]
    _assert_numbers(getattr(result, "three_axis"), _answer(result, summed=False))
    _assert_numbers(getattr(result, "three_axis_coherent_sum"), _answer(result, summed=True))
    assert "71.5 ρc" in result.wall_assumption_text
    path = tmp_path / "shell.json"
    save_stage_one_result(result, path)
    assert load_stage_one_result(path) == result
