"""第一階段有限元素結果：獨立格式、保留原始能量與理想聲源和牆面假設。"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Final, Literal, Self, TypedDict

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.quality_targets import QualityTargets
from aosr.geometry.gmsh_signals import keep_signal_handlers
from aosr.geometry.shoebox import Wall
from aosr.physics.fem_batch import FemEnergyValues
from aosr.reporting import fem_slices
from aosr.reporting.fem_slices import FemKey, FemShard
from aosr.reporting.evaluation import ResultStanding
from aosr.reporting.result import ResultOrigin
from aosr.reporting.scheme import FROZEN, Scheme
from aosr.reporting.stage_one_walls import OWN_WALLS_TEXT, own_walls_key
from aosr.scoring.low_frequency_input import low_frequency_input
from aosr.scoring.low_frequency_three_axis import (
    evaluate_coherent_sum, evaluate_three_axis, recompute_stored_score, score_three_axis,
)
from aosr.scoring.low_frequency_three_axis_contract import (
    AXIS_COMPONENTS, COHERENT_SUM_ID, SCORE_VERSIONS, Basis, PressureSeatCurve, SpeakerPressures, ThreeAxisEvaluation, ThreeAxisMeasureSettings,
    ThreeAxisPayload, ThreeAxisPressureInput, ThreeAxisScore,
)
from aosr.scoring.low_frequency_three_axis_settings import ThreeAxisSettings, three_axis_settings
from aosr.scoring.receiver_set import ReceiverRole
from aosr.scoring.stage_one_low_frequency import evaluate_stage_one_low_frequency
from aosr.scoring.stage_one_low_frequency_contract import (
    STAGE_ONE_SURROUNDING_DIRECTIONS, StageOneLowFrequencyEvaluation, StageOneLowFrequencyInput,
    StageOneSeatCurve, StageOneSpeakerCurves,
)
from aosr.scoring.stage_one_score import (
    StageOneScore, StageOneScoreSettings, score_stage_one, stage_one_score_settings,
)


def check_stage_one_prerequisites(scheme: Scheme) -> None:
    """第一階段的計算前提；驗七點的角色與方向字，以及座標對得上方向字，不另驗距離。"""
    _check_stage_one_layout(scheme)
    problem = _seat_position_problem(scheme)
    if problem:
        raise ValueError(problem)


def _check_stage_one_layout(scheme: Scheme) -> None:
    """前提裡不看座標的那幾條：聲源、擺法、家具、牆面、七點的角色與方向字。讀存檔時只驗這幾條（R丙 Fable L2）。"""
    if scheme.source_model != "omnidirectional":
        raise ValueError("第一階段只收全向聲源，請把聲源設成全向")
    if scheme.speaker_setup is not None and scheme.speaker_setup.mount == "desk":
        raise ValueError("第一階段只收落地模式，不收桌面模式")
    if scheme.furniture:
        raise ValueError("第一階段不放家具，請移除所有家具")
    if scheme.side_panels:
        raise ValueError("第一階段不放固定側反射板，請移除側板")
    # 牆面（老闆 12-04）：各面用這間房自己的初始材質與門窗；舊的「六面同一個阻抗」結果照樣收（舊檔要讀得回來）。
    walls = scheme.scene.impedance_pa_s_per_m_by_wall
    if walls is None and scheme.scene.surface_zones_by_wall is None:
        raise ValueError("第一階段要有六面的牆面材料")
    if walls is not None:
        if set(walls) != {wall.wall_name() for wall in Wall.all()}:
            raise ValueError("第一階段六面都要給牆面材料")
        if any(not isinstance(value, (int, float)) or value <= 0 for value in walls.values()):
            raise ValueError("第一階段牆面必須是正的頻率無關實數阻抗")
    points = scheme.receiver_set.points
    primary = [point for point in points if point.role == ReceiverRole.PRIMARY]
    surrounding = [point for point in points if point.role == ReceiverRole.SURROUNDING]
    directions = [point.direction_relative_to_primary for point in surrounding]
    if (len(primary) != 1 or primary[0].direction_relative_to_primary is not None
            or len(points) != len(STAGE_ONE_SURROUNDING_DIRECTIONS) + len(primary)
            or len(directions) != len(set(directions))
            or set(directions) != STAGE_ONE_SURROUNDING_DIRECTIONS):
        raise ValueError("第一階段座位必須剛好是一個主位，加前後左右上下六個方向，不可多也不可少")


def _seat_position_problem(scheme: Scheme) -> str:
    """座標要對得上方向字；對不上回拒收那一句，對得上回空字串（#1468 第四步 4-03：七點全疊在主位也曾得到穩健性 0 dB）。

    只比正負、不設距離門檻，各方案自己的周圍距離照留：六點都不跟主位重合；前後、左右、上下兩兩在主位兩側；
    上點在主位上方、下點在下方；左點在面向前點時的左手邊（跟 ``receiver_set.primary_cross`` 同一個慣例，
    前牆在哪一面都成立）。
    """
    primary = scheme.receiver_set.primary.position_m
    moves = {point.direction_relative_to_primary: tuple(a - b for a, b in zip(point.position_m, primary, strict=True))
             for point in scheme.receiver_set.points if point.role == ReceiverRole.SURROUNDING}
    front, left = moves["front"], moves["left"]
    if (any(not any(move) for move in moves.values())
            or any(sum(x * y for x, y in zip(moves[one], moves[other], strict=True)) >= 0
                   for one, other in (("front", "back"), ("left", "right"), ("up", "down")))
            or moves["up"][2] <= 0 or moves["down"][2] >= 0
            or front[0] * left[1] - front[1] * left[0] <= 0):
        return ("第一階段周圍點的實際位置要對得上方向：不可跟主位重合，前後、左右、上下各在主位兩側，"
                "上點在主位上方，左點在面向前點時的左手邊")
    return ""


def uniform_walls(scheme: Scheme) -> bool:
    """舊的第一階段牆面（老闆 11-30 選 B，12-04 改掉）：沒有分區、沒有斜牆材質（整面或分區）、六面同一個固定阻抗。"""
    scene = scheme.scene
    walls = scene.impedance_pa_s_per_m_by_wall
    return (scene.surface_zones_by_wall is None and not (scene.plan is not None and scene.plan.own_corner_materials())
            and walls is not None and len(set(walls.values())) == 1)


def _wall_multiple(scheme: Scheme) -> float:
    """六面同一個阻抗是幾倍 ρc；以方案自己的空氣條件現算，不在程式寫基準材料數值。只給 uniform_walls 成立的方案用。"""
    walls = scheme.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None  # uniform_walls 已保證
    return next(iter(walls.values())) / (scheme.scene.density_kg_m3 * scheme.scene.sound_speed_m_s)


def _wall_sentence(multiple_text: str) -> str:
    return f"在這個牆面假設下：六面同一個頻率無關實數阻抗 {multiple_text} ρc（ρc 是空氣特性阻抗）"


def wall_assumption_text(scheme: Scheme) -> str:
    """六面同一個阻抗照舊寫幾倍 ρc；其餘一律是這間房自己的牆。

    只驗跟牆面有關的那幾條前提、不看周圍點座標：座標擺反的舊檔讀回時也要重印這一句（R丙 Fable L2）。
    """
    _check_stage_one_layout(scheme)
    if not uniform_walls(scheme):
        return OWN_WALLS_TEXT
    multiple = _wall_multiple(scheme)
    # 一倍以上照舊印一位小數；不到一倍時多給小數位，留兩位有效數字（0.024ρc 不印成 0.0，#1468 第四步 4-09）。
    decimals = max(1, 1 - math.floor(math.log10(multiple)))
    return _wall_sentence(f"{multiple:.{decimals}f}")


def _accepted_wall_texts(scheme: Scheme) -> tuple[str, ...]:
    """存檔裡認得的牆面那一句：現在的印法；六面同一個阻抗時再加 4-09 以前固定一位小數的印法（那時存的結果照樣讀得回）。"""
    current = wall_assumption_text(scheme)
    if not uniform_walls(scheme):
        return (current,)
    return current, _wall_sentence(f"{_wall_multiple(scheme):.1f}")


def stage_one_input(
    scheme: Scheme, energies: Mapping[tuple[str, str], tuple[float, ...]], fem_key: FemKey,
) -> StageOneLowFrequencyInput:
    """補軸名字、座位方向與曲線代號；頻率逐位核對，能量原樣交給評估器。能量帶著複數聲壓（#434）就一起放進曲線。"""
    check_stage_one_prerequisites(scheme)
    pressures = {pair: values.pressures for pair, values in energies.items() if isinstance(values, FemEnergyValues)}
    return low_frequency_input(candidate_id=scheme.scheme_id, speaker_ids=tuple(scheme.speakers),
        receiver_set=scheme.receiver_set, axis=scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH,
        energies=energies, frequency_hex=fem_key.frequency_hex, pressures=pressures or None)


def _pressure_input(data: StageOneLowFrequencyInput) -> ThreeAxisPressureInput | None:
    """曲線自己存的複數聲壓換成疊加版要的輸入；任一條沒存就是 None，不拿能量湊。"""

    def seat(curve: StageOneSeatCurve) -> PressureSeatCurve | None:
        pressures = curve.pressures
        return None if pressures is None else PressureSeatCurve(
            receiver_id=curve.receiver_id, direction_relative_to_primary=curve.direction_relative_to_primary,
            report_id=curve.report_id, frequencies_hz=curve.frequencies_hz, pressure=pressures)

    speakers = []
    for speaker in data.speakers:
        primary, around = seat(speaker.primary), [seat(curve) for curve in speaker.surrounding]
        surrounding = tuple(curve for curve in around if curve is not None)
        if primary is None or len(surrounding) != len(around):
            return None
        speakers.append(SpeakerPressures(speaker_id=speaker.speaker_id, primary=primary, surrounding=surrounding))
    return ThreeAxisPressureInput(candidate_id=data.candidate_id, low_frequency_axis=data.low_frequency_axis,
                                  speakers=tuple(speakers))


class _ThreeAxisPart(TypedDict):
    """結果檔裡三項低頻尺那五格。"""

    three_axis_settings: ThreeAxisSettings
    three_axis_evaluation: ThreeAxisEvaluation
    three_axis: ThreeAxisScore
    three_axis_coherent_sum_evaluation: ThreeAxisEvaluation | None
    three_axis_coherent_sum: ThreeAxisScore | None


def _three_axis_part(data: StageOneLowFrequencyInput, settings: ThreeAxisSettings) -> _ThreeAxisPart:
    """左右各自量看能量曲線；左右疊加看複數聲壓，沒存聲壓那兩格留空。"""
    pair = evaluate_three_axis(data, settings.measure)
    pressures = _pressure_input(data)
    summed = None if pressures is None else evaluate_coherent_sum(pressures, settings.measure)
    return {"three_axis_settings": settings, "three_axis_evaluation": pair, "three_axis": score_three_axis(pair, settings),
            "three_axis_coherent_sum_evaluation": summed,
            "three_axis_coherent_sum": None if summed is None else score_three_axis(summed, settings)}


# 讀存檔用的驗證脈絡鍵：帶它驗的是「存下來的舊結果」，只拿現在的程式重印的東西（牆面那一句）不逐字比，
# 交給 ``reload_stage_one_result`` 用現在的印法重印；結構與代號照樣全驗（#1468 第四步 agy 2-01）。
STORED_FILE: Final = "stored_file"


def _stored_file(info: ValidationInfo) -> bool:
    return isinstance(info.context, dict) and info.context.get(STORED_FILE) is True


def _current_frequencies(axis: LowFrequencyAxis) -> tuple[str, ...]:
    """現行有限元素軸逐點的十六進位字串。"""
    return tuple(float(value).hex() for value in low_frequency_axis_frequencies(axis)[0])


def additions_round_once() -> bool:
    """這台機器的浮點加法是不是每一步只捨入一次（沒有先捨到延伸精度、再捨到雙精度的雙重捨入）。

    用 CPython 自己考卷偵測雙重捨入的那一組數（標準庫考卷 test_math 裡的 ``HAVE_DOUBLE_ROUNDING``）：
    1e16 + 2.9999 只捨一次是 1e16 + 2，雙重捨入會變成 1e16 + 4。``math.fsum`` 只在沒有雙重捨入時保證正確捨入。
    """
    x, y = 1e16, 2.9999
    return x + y != 1e16 + 4


class StageOneResult(BaseModel):
    """只跑有限元素的第一階段結果；與第二階段結果檔互相拒收。

    讀回時守三層：每份清單與代號都對回方案與存下的原始曲線；分數用存下的評估與設定逐位重算——
    計分只用 Python 浮點的乘除與 ``math.fsum``，在每步只捨入一次的機器上逐位相同，有雙重捨入的機器
    直接拒收、不判成壞檔；評估跟原始曲線的數值是否一致，由 ``reload_stage_one_result`` 從曲線重算判。存下的計分設定
    只守形狀（見 ``StageOneScoreSettings``），它是不是當時登記簿那一份，讀回時不查現行登記簿。
    三項低頻尺（#1982）照同樣三層：分數用存下的量測與設定逐位重算，量測對不對得上曲線由讀回判——量測用到對數與陣列加總，
    換一顆處理器或換數值函式庫版本最後一位可能不同，在這裡逐位比會把好檔判成壞檔。
    驗證脈絡帶 ``STORED_FILE`` 時是讀舊檔：牆面那一句是現在的程式印的字，印法改版不能讓舊檔變壞檔，不逐字比；
    曲線頻率只要求彼此同一組，要不要跟現行軸逐點相等由讀回照物理身分判（軸改版時物理身分跟著換）。
    """

    model_config = FROZEN
    schema_version: Literal["aosr.stage_one_result.v1"]
    scope: Literal["stage_one_fem_only"]
    scheme: Scheme
    origin: ResultOrigin
    engine_commit: str = Field(min_length=1)
    physics_identity: str = Field(pattern=r"^phys-v1:[0-9a-f]{64}$")
    program_fingerprint: str = Field(pattern=r"^calc-v1:[0-9a-f]{64}$")
    low_frequency_axis: LowFrequencyAxis
    curves: tuple[StageOneSpeakerCurves, ...] = Field(min_length=1)
    evaluation: StageOneLowFrequencyEvaluation
    score: StageOneScore
    score_settings: StageOneScoreSettings
    wall_assumption_text: str
    run_date: date
    # 低頻有限元素用哪個裝置算的（#1639）：分片記了才跟著記；不參與分數與身分。
    fem_device: Literal["cpu", "gpu"] | None = Field(default=None, exclude_if=lambda v: v is None)
    # 三項低頻尺（#1982，老闆 2026-12-16）：左右各自量、左右複數聲壓相加各一份，分數旁邊留著重算要用的量測（含最差那一點）。
    # #1966 起第一階段照左右各自量那一份的三項排，設定指紋進比較身分；#1982 以前的檔沒有這幾格，讀回來照樣沒有、不補算。
    three_axis_settings: ThreeAxisSettings | None = Field(default=None, exclude_if=lambda v: v is None)
    three_axis_evaluation: ThreeAxisEvaluation | None = Field(default=None, exclude_if=lambda v: v is None)
    three_axis: ThreeAxisScore | None = Field(default=None, exclude_if=lambda v: v is None)
    three_axis_coherent_sum_evaluation: ThreeAxisEvaluation | None = Field(default=None, exclude_if=lambda v: v is None)
    three_axis_coherent_sum: ThreeAxisScore | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _consistent(self, info: ValidationInfo) -> Self:
        # 讀存檔不因周圍點座標擺反拒收：讀回改標要重跑、白話講方向不對（R丙 Fable L2）；嚴格讀法照擋。
        (_check_stage_one_layout if _stored_file(info) else check_stage_one_prerequisites)(self.scheme)
        axis = self.scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH
        if self.low_frequency_axis != axis or self.evaluation.low_frequency_axis != axis:
            raise ValueError("結果低頻軸與方案不同")
        if not _stored_file(info) and self.wall_assumption_text not in _accepted_wall_texts(self.scheme):
            raise ValueError("結果牆面假設與方案不同")
        speakers = sorted(self.scheme.speakers)
        for part, ids in (("原始曲線", [item.speaker_id for item in self.curves]),
                          ("評估", [item.speaker_id for item in self.evaluation.speakers])):
            if sorted(ids) != speakers:
                raise ValueError(f"結果{part}的喇叭與方案不同（不可多、不可少、不可重複）")
        frequencies = (tuple(value.hex() for value in self.curves[0].primary.frequencies_hz) if _stored_file(info)
                       else _current_frequencies(axis))
        points = {point.receiver_id: point.direction_relative_to_primary for point in self.scheme.receiver_set.points}
        for speaker in self.curves:
            seats = (speaker.primary, *speaker.surrounding)
            if ({seat.receiver_id: seat.direction_relative_to_primary for seat in seats} != points
                    or speaker.primary.receiver_id != self.scheme.receiver_set.primary.receiver_id):
                raise ValueError("結果原始曲線的座位與方案不同")
            for seat in seats:
                if (seat.report_id != f"fem-{speaker.speaker_id}-{seat.receiver_id}"
                        or tuple(value.hex() for value in seat.frequencies_hz) != frequencies):
                    raise ValueError("結果原始曲線的代號或頻率與方案不同")
        primary_id = self.scheme.receiver_set.primary.receiver_id
        surrounding = {(point.receiver_id, point.direction_relative_to_primary)
                       for point in self.scheme.receiver_set.points if point.receiver_id != primary_id}
        for item in self.evaluation.speakers:
            payload = item.payload
            if payload is None:
                continue
            # 評估裡指的每一條曲線與方向都要指回這份結果自己存的曲線（代號規則同上）。
            if (payload.primary_report_id != f"fem-{item.speaker_id}-{primary_id}"
                    or any(entry.report_id != f"fem-{item.speaker_id}-{entry.receiver_id}" for entry in payload.directions)
                    or {(entry.receiver_id, entry.direction_relative_to_primary) for entry in payload.directions}
                    != surrounding or len(payload.directions) != len(surrounding)
                    or points.get(payload.worst_direction.receiver_id)
                    != payload.worst_direction.direction_relative_to_primary):
                raise ValueError("結果評估引用的曲線、座位或方向跟原始曲線對不上")
        if (self.evaluation.candidate_id != self.scheme.scheme_id or self.score.candidate_id != self.scheme.scheme_id
                or self.evaluation.primary_receiver_id != self.scheme.receiver_set.primary.receiver_id):
            raise ValueError("結果評估與分數的方案或主位代號不同")
        if self.score_settings.purpose != self.scheme.purpose:
            raise ValueError("結果存下的計分設定不是這個方案用途的")
        if not additions_round_once():
            raise ValueError("這台機器的浮點加法有雙重捨入，第一階段分數無法逐位重算核對；請在每步只捨入一次的機器上讀")
        # 狀態、原因、分項、小計、合計、最差聲道、設定指紋全部由評估與設定重算後逐位相等，不逐格各寫一條。
        if score_stage_one(self.evaluation, self.score_settings) != self.score:
            raise ValueError("結果分數跟存下的評估與計分設定逐位重算不同")
        return self

    @model_validator(mode="after")
    def _three_axis_consistent(self) -> Self:
        """三項低頻尺：該一起有的一起有，量測指回這份結果的曲線，分數由存下的量測與設定逐位重算。"""
        stored = [seat.pressures is not None for speaker in self.curves for seat in (speaker.primary, *speaker.surrounding)]
        if any(stored) and not all(stored):
            raise ValueError("結果原始曲線只有一部分帶複數聲壓；要嘛每一條都有、要嘛都沒有")
        settings, pair, summed = self.three_axis_settings, self.three_axis_evaluation, self.three_axis_coherent_sum_evaluation
        if len({part is None for part in (settings, pair, self.three_axis)}) != 1:
            raise ValueError("結果的三項低頻尺分數、量測與設定必須同時存在或同時省略")
        if (summed is None) != (self.three_axis_coherent_sum is None):
            raise ValueError("結果的左右疊加分數與量測必須同時存在或同時省略")
        if summed is not None and (settings is None or not all(stored)):
            raise ValueError("左右疊加的三項低頻尺要有複數聲壓與三項尺設定才算得出來")
        if settings is None or pair is None:
            return self
        if settings.purpose != self.scheme.purpose:
            raise ValueError("結果存下的三項低頻尺設定不是這個方案用途的")
        # 目標與分項權重的列由設定自己守；三軸相加那張表它不守，多一列少一列在這裡擋。
        if tuple(name for name, _ in settings.axis_weights) != tuple(AXIS_COMPONENTS):
            raise ValueError("結果存下的三項低頻尺設定，三軸相加的權重必須剛好是三軸各一次")
        # 兩份量測是同一次算出來的；分開核都對得上自己的分數，湊起來版本不同就是兩份檔拼的（#2161 審查）。
        if summed is not None and summed.evaluator_version != pair.evaluator_version:
            raise ValueError("結果的三項低頻尺，左右各自量與左右疊加的版本不同，不是同一次算的："
                             f"{pair.evaluator_version} 配 {summed.evaluator_version}")
        self._check_three_axis(pair, self.three_axis, settings, "speaker_pair")
        if summed is not None:
            self._check_three_axis(summed, self.three_axis_coherent_sum, settings, "coherent_sum")
        return self

    def _check_three_axis(self, evaluation: ThreeAxisEvaluation, score: ThreeAxisScore | None,
                          settings: ThreeAxisSettings, basis: Basis) -> None:
        if (evaluation.basis != basis or evaluation.candidate_id != self.scheme.scheme_id
                or evaluation.low_frequency_axis != self.low_frequency_axis):
            raise ValueError("結果三項低頻尺的量法、方案代號或低頻軸跟這份結果不同")
        reports = self._three_axis_reports(basis)
        # 量測契約准「沒有喇叭代號」（不是剛好兩支喇叭）；方案一定剛好兩支，這種檔裡不會有，所以每一筆都要點得到名。
        if any(item.speaker_id not in reports for item in evaluation.unavailable):
            raise ValueError("結果三項低頻尺說不可估的那支喇叭，不是這份結果的喇叭")
        if evaluation.payload is not None:
            self._check_three_axis_payload(evaluation.payload, evaluation.measure, reports)
        # 照存檔自己的版本核：左右差還沒平滑的舊檔（#2161 之前）照樣讀得回，要不要重量由 reload_stage_one_result 判。
        if recompute_stored_score(evaluation, settings) != score:
            raise ValueError("結果三項低頻尺的分數跟存下的量測與設定逐位重算不同")

    def _three_axis_reports(self, basis: Basis) -> dict[str, tuple[str, ...]]:
        """量測裡每條曲線的喇叭代號，配它准引用的主位報表代號。

        整串比、不拆字：主位可以叫 ``A+B``。疊加版是兩支喇叭的代號用加號相連；曲線前後順序不算
        （跟核評估同一個規矩），所以正反兩種都收。
        """
        if basis == "speaker_pair":
            return {speaker.speaker_id: (speaker.primary.report_id,) for speaker in self.curves}
        one, other = (speaker.primary.report_id for speaker in self.curves)
        return {COHERENT_SUM_ID: (f"{one}+{other}", f"{other}+{one}")}

    def _check_three_axis_payload(self, payload: ThreeAxisPayload, measure: ThreeAxisMeasureSettings,
                                  reports: Mapping[str, tuple[str, ...]]) -> None:
        """量到的東西都要指得回這份結果：曲線、座位、喇叭，以及最差點的頻率。"""
        around = {(seat.receiver_id, seat.direction_relative_to_primary) for seat in self.curves[0].surrounding}
        seats = [seat for curve in payload.curves for seat in curve.seats]
        worst = ((payload.worst_wide_dip_low, measure.low_band_hz), (payload.worst_wide_dip_mid, measure.mid_band_hz),
                 (payload.worst_raw_peak_low, measure.low_band_hz), (payload.worst_raw_peak_mid, measure.mid_band_hz))
        if (len(payload.curves) != len(reports) or {curve.speaker_id for curve in payload.curves} != set(reports)
                or any(curve.primary_report_id not in reports[curve.speaker_id] for curve in payload.curves)
                or any(len(curve.seats) != len(around) or any(seat.speaker_id != curve.speaker_id for seat in curve.seats)
                       or {(seat.receiver_id, seat.direction_relative_to_primary) for seat in curve.seats} != around
                       for curve in payload.curves)
                or any(point.speaker_id not in reports for point, _ in worst) or payload.worst_seat not in seats):
            raise ValueError("結果三項低頻尺引用的曲線、座位或方向跟原始曲線對不上")
        # 對的是這份檔自己存下的頻率軸，不是現行軸：軸改版以前的舊檔照樣讀得回。
        axis = self.curves[0].primary.frequencies_hz
        if any(point.frequency_hz not in axis or not lower <= point.frequency_hz <= upper for point, (lower, upper) in worst):
            raise ValueError("結果三項低頻尺最差點的頻率，必須是存下的頻率軸上、落在它那一段頻率範圍裡的點")


def run_stage_one(
    scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
    registry: QualityTargets, physics_identity: str, program_fingerprint: str,
    engine_commit: str, run_date: date, origin: ResultOrigin | None = None,
    shards: Sequence[FemShard] | None = None, fem_identity: str | None = None,
) -> StageOneResult:
    """無分片時在本行程一段解完整軸；有分片只合併，拒收不退回求解。"""
    check_stage_one_prerequisites(scheme)
    if shards is not None:
        parts = shards
    else:
        with keep_signal_handlers():
            parts = [fem_slices.solve_slice(
                [scheme], capabilities=capabilities, directivity=directivity, slices=1, slice_index=0,
                physics_identity=physics_identity, fem_identity=fem_identity)]
    if not parts:
        raise ValueError("分片不能為空")
    # 每一片的頻率由合併逐點對方案的軸核，不同就拒收；組輸入時再對 fem_key 核一次。
    energies = fem_slices.energies_from_shards(parts, scheme=scheme, capabilities=capabilities,
        directivity=directivity, physics_identity=physics_identity, fem_identity=fem_identity)
    data = stage_one_input(scheme, energies, parts[0].fem_key)
    settings = stage_one_score_settings(registry, scheme.purpose)
    evaluation = evaluate_stage_one_low_frequency(data, scoring_range_hz=settings.scored_range_hz)
    three_axis = _three_axis_part(data, three_axis_settings(registry, scheme.purpose))
    return StageOneResult(schema_version="aosr.stage_one_result.v1", scope="stage_one_fem_only",
        scheme=scheme, origin=origin or ResultOrigin(kind="run"), engine_commit=engine_commit,
        physics_identity=physics_identity, program_fingerprint=program_fingerprint,
        low_frequency_axis=data.low_frequency_axis, curves=data.speakers, evaluation=evaluation,
        score=score_stage_one(evaluation, settings), score_settings=settings, wall_assumption_text=wall_assumption_text(scheme), run_date=run_date,
        fem_device=fem_slices.shard_device(parts) if any(part.device is not None for part in parts) else None,
        **three_axis)


def save_stage_one_result(result: StageOneResult, path: Path) -> None:
    """同目錄完整寫入並同步後原子替換；失敗只清自己的暫存檔。"""
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(result.model_dump_json())
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_stage_one_result(path: Path) -> StageOneResult:
    """讀回第一階段獨立格式，不接受第二階段結果。"""
    return StageOneResult.model_validate_json(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class LoadedStageOneResult:
    """現行量法與合分重建的結果、讀回狀態，以及通過完整性檢查的存檔原件。"""

    result: StageOneResult
    standing: ResultStanding
    stored: StageOneResult
    # 給人看的一句：為什麼照存檔顯示、或為什麼要重跑；沒有就是空字串。
    note: str = ""
    # 能不能排進比較表：周圍點座標擺反的舊檔數字不可信，不進表（R丙 Fable L2）。
    comparable: bool = True


# 低頻軸改版後的舊結果（R丙 Fable M1）：現行評估器量不了舊軸的曲線，照存檔的評估與分數顯示。
AXIS_REVISED_NOTE: Final = "低頻軸改版了，這份的曲線是舊軸算的：照存檔的評估與分數顯示，要重跑物理才有現在的數字"
# 4-03 以前存下、周圍點座標跟方向字對不上的舊檔（R丙 Fable L2）。
SEATS_MISPLACED_NOTE: Final = "周圍點的實際位置跟方向對不上（例如左右或上下擺反），這份的數字不可信、不進比較表，要重跑物理"


def reload_stage_one_result(
    path: Path, *, registry: QualityTargets, physics_identity: str,
) -> LoadedStageOneResult:
    """只用存下的曲線重評，不重新求解；先判物理，再判量測、合分是否改變。"""
    document = json.loads(path.read_text(encoding="utf-8"))
    version = document.get("schema_version") if isinstance(document, dict) else None
    if version != "aosr.stage_one_result.v1":
        if isinstance(version, str) and version.startswith("aosr.scheme_result.v"):
            raise ValueError("這是第二階段結果檔，請用 compare")
        raise ValueError("認不得的結果檔格式")
    stored = StageOneResult.model_validate_json(path.read_text(encoding="utf-8"), context={STORED_FILE: True})
    misplaced = bool(_seat_position_problem(stored.scheme))
    seats_note = SEATS_MISPLACED_NOTE if misplaced else ""
    # 物理身分沒換，曲線就必須落在現行軸上；換了就是要重算物理，舊軸的曲線照樣讀回分級（#1468 第四步 4-10）。
    if (tuple(value.hex() for value in stored.curves[0].primary.frequencies_hz)
            != _current_frequencies(stored.low_frequency_axis)):
        if stored.physics_identity == physics_identity:
            raise ValueError("結果原始曲線的頻率跟現行低頻軸不同，物理身分卻相同")
        # 現行評估器只認現行軸，重評只會得到每支喇叭「頻率軸對不上」；評估、分數、計分設定三樣一起照存檔（R丙 Fable M1）。
        shown = StageOneResult.model_validate({**stored.model_dump(), "wall_assumption_text": wall_assumption_text(stored.scheme)},
                                              context={STORED_FILE: True})
        return LoadedStageOneResult(result=shown, standing=ResultStanding.NEEDS_PHYSICS, stored=stored,
                                    note="；".join(text for text in (AXIS_REVISED_NOTE, seats_note) if text),
                                    comparable=not misplaced)
    data = StageOneLowFrequencyInput(candidate_id=stored.scheme.scheme_id,
        low_frequency_axis=stored.low_frequency_axis, speakers=stored.curves)
    try:
        settings = stage_one_score_settings(registry, stored.scheme.purpose)
        # 舊檔沒有三項低頻尺就照樣沒有：不在讀回時補算，不然同一份檔會跟它自己的存檔不同。
        three_axis = (None if stored.three_axis is None
                      else _three_axis_part(data, three_axis_settings(registry, stored.scheme.purpose)))
    except KeyError as exc:
        raise ValueError(f"品質登記簿第一階段那一段找不到方案用途或設定：{stored.scheme.purpose}；{exc}") from exc
    evaluation = evaluate_stage_one_low_frequency(data, scoring_range_hz=settings.scored_range_hz)
    score = score_stage_one(evaluation, settings)
    if stored.physics_identity != physics_identity or misplaced:
        standing = ResultStanding.NEEDS_PHYSICS
    elif evaluation != stored.evaluation or (three_axis is not None and (
            three_axis["three_axis_evaluation"] != stored.three_axis_evaluation
            or three_axis["three_axis_coherent_sum_evaluation"] != stored.three_axis_coherent_sum_evaluation)):
        standing = ResultStanding.REMEASURED
    elif score != stored.score or (three_axis is not None and (
            three_axis["three_axis"] != stored.three_axis
            or three_axis["three_axis_coherent_sum"] != stored.three_axis_coherent_sum)):
        standing = ResultStanding.RERANKED
    else:
        standing = ResultStanding.CURRENT
    # 牆面那一句用現在的印法重印；存檔原件照樣留在 stored。
    result = StageOneResult.model_validate({**stored.model_dump(), **(three_axis or {}), "evaluation": evaluation,
        "score": score, "score_settings": settings, "wall_assumption_text": wall_assumption_text(stored.scheme)},
        context={STORED_FILE: True})
    return LoadedStageOneResult(result=result, standing=standing, stored=stored, note=seats_note, comparable=not misplaced)


# 比較身分還沒記三項低頻尺版本時唯一的那一版（#2161 之前）。
_FIRST_THREE_AXIS_VERSION: Final = "aosr.scoring.low_frequency_three_axis.v1"


@dataclass(frozen=True)
class StageOneComparisonIdentity:
    """同表必須固定的量法、聲道、相對座位與材料；房型與絕對擺位留給比較。"""

    physics_identity: str = field(metadata={"label": "物理身分"})
    score_version: str = field(metadata={"label": "合分版本"})
    evaluator_version: str = field(metadata={"label": "評估器版本"})
    settings_fingerprint: str = field(metadata={"label": "合分設定指紋"})
    channel_group_fingerprint: str = field(metadata={"label": "聲道組指紋"})
    receiver_layout_fingerprint: str = field(metadata={"label": "座位相對佈局"})
    low_frequency_axis: LowFrequencyAxis = field(metadata={"label": "低頻軸"})
    energy_column: str = field(metadata={"label": "能量欄"})
    wall_and_air_assumptions: tuple[str, ...] = field(metadata={"label": "牆面與空氣假設"})
    # 用途不同不准同表（第二階段 compare 也拒；#1468 第四步 agy 2-04）。這一格不進 ==：細算紀錄
    # stage_one_refine.json 存過比較身分、舊檔沒有這一格，進了 == 舊紀錄就全被判成身分不同；同一場搜尋用途本來固定。
    # 能不能同表一律走 identity_differences 逐欄比，含這一格。
    purpose: str = field(default="", compare=False, metadata={"label": "用途"})
    # 三項低頻尺的設定（#1966 起搜尋照它排）：換了頻段、平滑或權重就不是同一把尺。舊紀錄沒有這一格是空字串，跟任何一把尺
    # 都不同；不進 == 的理由同 purpose。
    three_axis_settings_fingerprint: str = field(default="", compare=False, metadata={"label": "三項低頻尺設定指紋"})
    # 量法改了（#2161 左右差先平滑）就不是同一個量；設定指紋是檔案自己寫的，量測與分數版本另外各比一次。不進 == 的理由同上。
    three_axis_evaluator_version: str = field(default="", compare=False, metadata={"label": "三項低頻尺量測版本"})
    three_axis_score_version: str = field(default="", compare=False, metadata={"label": "三項低頻尺分數版本"})

    def __post_init__(self) -> None:
        """記過設定指紋、沒記版本的舊細算摘要：那時只有第一版，照第一版讀。連指紋都沒有的更舊摘要照樣留空。"""
        if self.three_axis_settings_fingerprint and not self.three_axis_evaluator_version and not self.three_axis_score_version:
            object.__setattr__(self, "three_axis_evaluator_version", _FIRST_THREE_AXIS_VERSION)
            object.__setattr__(self, "three_axis_score_version", SCORE_VERSIONS[_FIRST_THREE_AXIS_VERSION])


def stage_one_comparison_identity(result: StageOneResult) -> StageOneComparisonIdentity:
    """只有六個固定阻抗（沒有分區、沒有斜牆材質）照舊：六面依牆面固定順序逐位取十六進位浮點字串；有分區或斜牆材質
    取 :func:`own_walls_key`（每面有哪幾種材料，不含門窗位置與房間尺寸）。空氣條件一律逐位取十六進位。"""
    scene = result.scheme.scene
    walls = scene.impedance_pa_s_per_m_by_wall
    plain = walls is not None and not (scene.plan is not None and scene.plan.own_corner_materials())
    wall_part = ((*(float(walls[wall.wall_name()]).hex() for wall in Wall.all()),)
                 if walls is not None and plain else (own_walls_key(result.scheme),))
    wall_and_air = (*wall_part, float(scene.density_kg_m3).hex(), float(scene.sound_speed_m_s).hex())
    return StageOneComparisonIdentity(
        physics_identity=result.physics_identity, score_version=result.score.score_version,
        evaluator_version=result.evaluation.evaluator_version, settings_fingerprint=result.score.settings_fingerprint,
        channel_group_fingerprint=result.scheme.channel_group.fingerprint,
        receiver_layout_fingerprint=result.scheme.receiver_set.layout_fingerprint,
        low_frequency_axis=result.low_frequency_axis, energy_column=result.evaluation.energy_column,
        wall_and_air_assumptions=wall_and_air, purpose=result.scheme.purpose,
        three_axis_settings_fingerprint="" if result.three_axis is None else result.three_axis.settings_fingerprint,
        three_axis_evaluator_version="" if result.three_axis_evaluation is None else result.three_axis_evaluation.evaluator_version,
        three_axis_score_version="" if result.three_axis is None else result.three_axis.score_version)


def identity_differences(a: StageOneComparisonIdentity, b: StageOneComparisonIdentity) -> tuple[str, ...]:
    """逐欄比身分，以白話欄名指出不能同表的原因；空清單代表可比。"""
    return tuple(str(item.metadata["label"]) for item in fields(a) if getattr(a, item.name) != getattr(b, item.name))
