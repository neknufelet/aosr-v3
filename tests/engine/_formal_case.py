"""終點考卷共用（#2208）：公開合成的切角小房、一份正式 04、把同一份數字掛到別的方案上、把低頻換成編的。

房間、喇叭、座位與材料全部自己編。``unsolved`` 走完整的正式 04 管線，只把解聲壓那一步換成自由場公式：複數聲壓、相位隨頻率轉，
只是沒有真的解房間，一份大約十秒；真的解的那一種在 ``test_formal_04_real_report``。
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from aosr import runtime
from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.gradient import formal_04
from aosr.gradient.formal_records import FormalVersion
from aosr.gradient.start_config import presets_table
from aosr.physics import fem_batch
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme, pair_input_document, scheme_from_document
from tests.engine._corner_zoning_cases import plan_document
from tests.engine._old_job_case import Record
from tests.engine._zoned_report_cases import small_scheme

PURPOSE = "dedicated_two_channel_listening_room"
CAPABILITIES, TARGETS = config_path("capabilities.toml"), config_path("quality_targets.toml")
PRESET = "glass_wool_48k_50mm_gap50"
FACE = "xL"  # 換成吸音構造的那一面；其他每一面都保留原牆
SPEC, OTHER_SPEC = (0.05, 0.05), (0.05, 0.08)  # 規格：棉厚、空腔（公尺）
SIX = ("timbre_balance", "listening_area_stability", "reflections_and_echo", "reverberation", "channel_matching", "low_frequency_response")
ROOM = (2.4, 1.8, 1.2)
CUT: dict[str, dict[str, float]] = {name: {"along_end_m": 0.4, "along_side_m": 0.4}
                                    for name in ("front_left", "front_right", "back_left", "back_right")}

type Name = tuple[str, str]
Change = Callable[[str, float], float]


def material(thickness: float, cavity: float, wall: Record) -> Record:
    """手寫的「貼在原牆上」構造：內建那一份的棉照抄參數、只換厚度，後面一層空氣，再後面是原牆。不經產品的匯出。"""
    preset = next(item for item in presets_table() if item.id == PRESET)
    layers = [dict(layer) for layer in cast(dict[str, list[Record]], json.loads(json.dumps(preset.material)))["layers"]]
    for layer in layers:
        layer["thickness_m"] = cavity if layer["kind"] == "air" else thickness
    return {"kind": "mounted_on_wall", "layers": layers, "wall": wall}


def room(name: str, *, cut: bool = True, spec: tuple[float, float] | None = None, wall: float = 45_000.0, back: float = 60.0,
         every: Record | None = None) -> Scheme:
    """2.4 × 1.8 × 1.2 m 的小房，每面固定阻抗；``cut`` 四角各切掉 0.4 × 0.4 m；``spec`` 給了就把 :data:`FACE` 換成手寫構造；
    ``every`` 給了就六面都換成它。"""
    document = small_scheme(zoned=True).model_dump(mode="json")
    scene, (length, width, height) = document["scene"], ROOM
    scene |= {"low_frequency_axis": "search_octave_24", "room_m": {"Lx": length, "Ly": width, "Lz": height}}
    values = {"x0": wall} | {face: 411.6 * (back + 5 * index) for index, face in enumerate(("floor", "ceiling", FACE, "y0", "yL"))}
    walls: dict[str, Record] = {face: every or {"kind": "constant_impedance", "impedance_pa_s_m": value} for face, value in values.items()}
    if spec is not None:
        walls[FACE] = material(*spec, walls[FACE])
    scene["surface_zones_by_wall"] = {face: [{"area": "whole_wall", "material": item}] for face, item in walls.items()}
    if cut:
        scene["plan"] = plan_document(cuts=CUT)
    left, right = document["speakers"]
    document["speakers"] = {left: {"x": 0.35, "y": 0.35, "z": height / 2}, right: {"x": 0.35, "y": width - 0.35, "z": height / 2}}
    points = document["receiver_set"]["points"]
    first = list(points[0]["position_m"])
    for point in points:
        point["position_m"] = [centre + 0.6 * (at - start) for centre, at, start in
                               zip((0.62 * length, width / 2, height / 2), point["position_m"], first, strict=True)]
    return Scheme.model_validate(document | {"scheme_id": name, "purpose": PURPOSE})


@cache
def context() -> formal_04.FormalContext:
    return formal_04.formal_context(PURPOSE, capabilities_path=CAPABILITIES, engine_commit="test")


@contextmanager
def one_version() -> Iterator[None]:
    """考卷跑的途中原始碼不變：「現在這個程式的 04 是哪一版」（掃一遍閉包，一次約半秒）同一組參數只真的算一次。"""
    real = formal_04.formal_version
    kept: dict[tuple[object, ...], FormalVersion] = {}

    def shared(purpose: str, *, capabilities_path: Path, capabilities: CapabilityTable, directivity: DirectivityDefaults,
               quality_targets_path: Path) -> FormalVersion:
        key = (purpose, capabilities_path, quality_targets_path)
        if key not in kept:
            kept[key] = real(purpose, capabilities_path=capabilities_path, capabilities=capabilities, directivity=directivity,
                             quality_targets_path=quality_targets_path)
        return kept[key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(formal_04, "formal_version", shared)
        yield


def _free_field(change: Change) -> Callable[..., dict[tuple[Name, Name], tuple[complex, ...]]]:
    """自由場點聲源：複數聲壓、相位隨頻率變，只是沒有真的解房間。``change(喇叭, 頻率)`` 是另外乘上的倍數。"""
    def solve(operators: object, *, sources: Mapping[Name, Sequence[float]], receivers: Mapping[Name, Sequence[float]],
              frequencies_hz: Sequence[float], sound_speed_m_s: float, frequency_indices: Sequence[int] | None = None,
              **rest: object) -> dict[tuple[Name, Name], tuple[complex, ...]]:
        chosen = range(len(frequencies_hz)) if frequency_indices is None else frequency_indices
        found = {}
        for source, start in sources.items():
            for receiver, end in receivers.items():
                distance = float(np.linalg.norm(np.asarray(start) - np.asarray(end)))
                found[source, receiver] = tuple(change(source[1], frequencies_hz[index]) * complex(
                    np.exp(-2j * np.pi * frequencies_hz[index] * distance / sound_speed_m_s) / distance) for index in chosen)
        return found
    return solve


@contextmanager
def own_calculation() -> Iterator[None]:
    """父行程會交代的那兩格：低頻用處理器一核。結果檔才會記「用什麼算的」。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(cast(dict[str, object], os.environ), runtime.FEM_DEVICE_VAR, "cpu")
        patch.setitem(cast(dict[str, object], os.environ), runtime.FEM_CPU_CORES_VAR, "1")
        yield


def flat(speaker: str, frequency_hz: float) -> float:
    return 1.0


def unsolved(change: Change = flat) -> SchemeResult:
    """切角小房原牆的一份 04，只有聲壓是自由場公式。"""
    with own_calculation(), pytest.MonkeyPatch.context() as patch:
        patch.setattr(fem_batch, "solve_shell_responses_many", _free_field(change))
        return formal_04.formal_04(room("wall"), context())


@cache
def wall_result(change: Change = flat) -> SchemeResult:
    """原牆的那一份；同一支考卷檔裡同一種聲壓只算一次。"""
    return unsolved(change)


def as_scheme(result: SchemeResult, scheme: Scheme) -> SchemeResult:
    """同一份數字掛到另一份方案上：輸入文件照那份方案重組，過得了結果檔自己的一致核對。兩份方案的低頻軸要相同。"""
    where = {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}
    pairs = []
    for pair in result.pairs:
        source, seat = scheme.speakers[pair.speaker_id], where[pair.receiver_id]
        aim = where[scheme.receiver_set.primary.receiver_id]
        away = np.asarray(aim.as_tuple()) - np.asarray(Point(source.x, source.y, source.z).as_tuple())
        aimed = pair.report.scene.source_model.model_copy(update={
            "aim_m": aim, "axis_unit_vector": tuple((away / np.linalg.norm(away)).tolist())})
        placed = pair.report.scene.model_copy(update={
            "source_m": Point(source.x, source.y, source.z), "receiver_m": seat, "source_model": aimed})
        pairs.append(pair.model_copy(update={"input_document": pair_input_document(scheme, source, seat, pair.input_document["source_model"]),
                                             "report": pair.report.model_copy(update={"scene": placed})}))
    text = result.candidate.model_dump_json().replace(
        f'"candidate_id":"{result.scheme.scheme_id}"', f'"candidate_id":"{scheme.scheme_id}"')
    for before, after in ((result.scheme.receiver_set, scheme.receiver_set), (result.scheme.channel_group, scheme.channel_group)):
        text = text.replace(before.fingerprint, after.fingerprint)
    candidate = type(result.candidate).model_validate_json(text)
    return SchemeResult.model_validate(result.model_copy(update={"scheme": scheme, "pairs": tuple(pairs), "candidate": candidate}).model_dump())


def on_axis_of(result: SchemeResult, scheme: Scheme) -> SchemeResult:
    """低頻軸不同的方案：逐點表照那份方案的軸重排（除了頻率與低頻三格，每一點都是同一列的抄本），低頻聲壓照自由場公式重填；
    路徑表的軸也不同，拿掉（那一格本來就可以沒有，也讓考卷的報告小一半）。"""
    low, whole = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH)
    pairs = []
    for index, pair in enumerate(result.pairs):
        template, distance = (pair.report.points or ())[-1], 2.0 + 0.1 * index
        points = []
        for frequency in whole:
            pressure = complex(np.exp(-2j * np.pi * frequency * distance / 343.0) / distance)
            solved = (float(abs(pressure) ** 2), pressure.real, pressure.imag) if frequency in low else (None, None, None)
            points.append(template.model_copy(update={"frequency_hz": frequency, **dict(zip(formal_04.SOLVED_PARTS, solved, strict=True))}))
        pairs.append(pair.model_copy(update={"report": pair.report.model_copy(update={"points": tuple(points), "path_table": None})}))
    return as_scheme(result.model_copy(update={"pairs": tuple(pairs)}), scheme)


def changed_pressure(result: SchemeResult, change: Callable[[float, complex], tuple[float | None, float | None]], *,
                     energy_follows: bool = False) -> SchemeResult:
    """把每個低頻點的聲壓換成 ``change(頻率, 原來的聲壓)``；能量不動，``energy_follows`` 才照新的聲壓重算。"""
    pairs = []
    for pair in result.pairs:
        points = []
        for point in pair.report.points or ():
            if point.fem_energy is not None:
                real, imag = change(point.frequency_hz, complex(cast(float, point.fem_pressure_real), cast(float, point.fem_pressure_imag)))
                update: dict[str, float | None] = {"fem_pressure_real": real, "fem_pressure_imag": imag}
                if energy_follows and real is not None and imag is not None:
                    update["fem_energy"] = float(abs(complex(real, imag)) ** 2)
                point = point.model_copy(update=update)
            points.append(point)
        pairs.append(pair.model_copy(update={"report": pair.report.model_copy(update={"points": tuple(points)})}))
    return result.model_copy(update={"pairs": tuple(pairs)})


# ---- 頂替「另開行程跑 04」的那一步 ----

@cache
def report_for(scheme: str, change: Change = flat) -> str:
    """04 算完這份方案的整份報告：真的正式管線算出來的零件，低頻每一對照方案那條軸逐點帶複數聲壓與它的能量，更高的頻點三格都空。
    ``change`` 換掉聲壓的大小，六類評分照換過的聲壓算。"""
    return on_axis_of(wall_result(change), scheme_from_document(json.loads(scheme))).model_dump_json()


Tamper = Callable[[list[Record]], object]


class StageFour:
    """記下每一次的命令列，照方案檔寫一份報告；``changes`` 改報告裡的欄位，``tamper`` 就地改逐對的低頻，``code`` 是離開碼；
    ``sounds`` 換掉聲壓的大小（評分跟著變）。"""

    def __init__(self, *, code: int = 0, write: bool = True, then: Callable[[Path], None] | None = None, tamper: Tamper | None = None,
                 sounds: Change = flat, **changes: object) -> None:
        self.asked: list[tuple[str, ...]] = []
        self._code, self._write, self._then, self._tamper, self._changes, self._sounds = code, write, then, tamper, changes, sounds

    def __call__(self, arguments: Sequence[str]) -> tuple[int, str]:
        self.asked.append(tuple(arguments))
        scheme, report = Path(arguments[1]), Path(arguments[3])
        assert not report.exists()  # 上一次留下的報告先收掉
        if self._write:
            text = report_for(scheme.read_text(encoding="utf-8"), self._sounds)
            if self._tamper is not None or self._changes:
                document = cast(Record, json.loads(text))
                if self._tamper is not None:
                    self._tamper(cast(list[Record], document["pairs"]))
                text = json.dumps(document | self._changes)
            report.write_text(text, encoding="utf-8")
        if self._then is not None:
            self._then(scheme)
        return self._code, "它印的最後一句"
