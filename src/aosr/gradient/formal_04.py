"""終點的正式 04：選定規格與原牆各跑一份沒有塞過任何能量的完整 04，同一份內容只算一次（#2208）。

低頻由那一次 04 自己切網格、照真的厚度求解，複數聲壓也出自那一次。搜尋算出來的能量或聲壓一律不收：給了就丟
:class:`InjectedFem`；算完、從共用夾讀回、比較之前都再核一次（:func:`low_frequency_problem`，全案只有這一道關卡）。

- 同一份內容、同一版 04 是同一把鑰匙（:func:`formal_key`）；:func:`run_formal` 照鑰匙去重，:class:`FormalStore` 讓不同行程共用
  算好的那一份：兩份不同規格配同一份原牆，冷機恰好算 2＋1 次。
- 真的去算的那一步由呼叫端交（``compute``）：終點交的是另開行程跑 04 命令列的那一支（:mod:`aosr.gradient.direct_finish`），
  這裡的 :func:`formal_04` 在自己的行程裡算。

載入這一支不拉 JAX：網頁行程讀終點、比兩份都用得到它。
"""
from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from aosr import runtime
from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import DirectivityDefaults, load_directivity_defaults
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, TargetEntry, load_quality_targets
from aosr.gradient import folder_files
from aosr.gradient.formal_records import (
    FORMAL_CATEGORIES, LOW_BAND_HZ, FloorBreach, FormalComparisonIdentity, FormalReceipt, FormalScores, FormalVersion, PressureGap,
    content_digest,
)
from aosr.materials.construction_models import SurfaceMaterial
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.compare import compare_results
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import Scheme
from aosr.scoring.category_registry import EliminationReason
from aosr.scoring.contract import CandidateEvaluation, CategoryEvaluation, ChannelMatchingPayload
from aosr.scoring.ranking_models import RankingResult

_LOG = logging.getLogger(__name__)
# 報告逐點列裡有限元素那三格：能量、複數聲壓的實部與虛部。04 解的低頻點三格都有，更高的頻點三格都空。
SOLVED_PARTS: Final = ("fem_energy", "fem_pressure_real", "fem_pressure_imag")
# 聲道匹配四條硬底線的淘汰原因 → 量哪一個最差值；上限讀登記簿 ``channel_matching.<量>_worst``。
_CHANNEL_FLOORS: Final = {
    EliminationReason.CHANNEL_MATCHING_TILT_WORST_BEYOND_LIMIT: "tilt_difference",
    EliminationReason.CHANNEL_MATCHING_RIPPLE_WORST_BEYOND_LIMIT: "ripple_rms_difference",
    EliminationReason.CHANNEL_MATCHING_LEVEL_WORST_BEYOND_LIMIT: "broadband_level_difference",
    EliminationReason.CHANNEL_MATCHING_DIRECT_TIME_WORST_BEYOND_LIMIT: "direct_time_difference"}

FormalState = Literal["done", "failed", "stopped"]
_Part = Mapping[str, object]


class FormalRunFailed(RuntimeError):
    """正式 04 沒有算成；訊息帶它印的原因。"""


class InjectedFem(FormalRunFailed, ValueError):
    """正式 04 收到、或結果裡看得出外面塞進來的低頻能量或聲壓：一律拒收，不拿它評分、去重或排名。"""


class FormalContext(NamedTuple):
    """跑正式 04 要的設定；:func:`formal_context` 照正式入口同一組讀。``device`` 是低頻要用什麼算，沒指定就不核。"""

    capabilities: CapabilityTable
    directivity: DirectivityDefaults
    quality_targets_path: Path
    version: FormalVersion
    engine_commit: str
    device: runtime.FemDevice | None = None


class SearchPressure(NamedTuple):
    """一份低頻複數聲壓，``pressure`` 是（頻率, 喇叭, 座位）。搜尋的那一份只拿來跟正式 04 並列，絕不交給 04。"""

    frequencies_hz: tuple[float, ...]
    speaker_ids: tuple[str, ...]
    receiver_ids: tuple[str, ...]
    pressure: NDArray[np.complex128]


# 真的去算一份 04 的那一步。
Compute = Callable[[Scheme, FormalContext], SchemeResult]
# 呼叫端手上（例如 04 結果頁）同一份內容算好的結果；沒有就回 None。
Reuse = Callable[[Scheme, FormalVersion], SchemeResult | None]


# ---- 哪一版、哪一把鑰匙 ----

def formal_version(purpose: str, *, capabilities_path: Path, capabilities: CapabilityTable, directivity: DirectivityDefaults,
                   quality_targets_path: Path) -> FormalVersion:
    """現在這個程式的 04 是哪一版；三個指紋都跟正式入口寫進結果的同一支算法。"""
    return FormalVersion(program_fingerprint=calculation_fingerprint(capabilities_path=capabilities_path),
                         physics_identity=physics_identity(capabilities=capabilities, directivity=directivity),
                         purpose_settings_fingerprint=load_quality_targets(quality_targets_path).purpose(purpose).fingerprint)


def formal_context(purpose: str, *, capabilities_path: Path, engine_commit: str | None,
                   device: runtime.FemDevice | None = None) -> FormalContext:
    """讀正式 04 的設定並記下版本。"""
    capabilities = load_capabilities(capabilities_path)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    targets = config_path("quality_targets.toml")
    version = formal_version(purpose, capabilities_path=capabilities_path, capabilities=capabilities, directivity=directivity,
                             quality_targets_path=targets)
    return FormalContext(capabilities, directivity, targets, version, engine_commit or "未記錄", device)


def result_version(result: SchemeResult) -> FormalVersion:
    """一份算好的 04 是哪一版算的。"""
    return FormalVersion(program_fingerprint=result.program_fingerprint, physics_identity=result.physics_identity,
                         purpose_settings_fingerprint=result.purpose_settings.fingerprint)


def _without_name(scheme: Scheme) -> dict[str, object]:
    return {name: value for name, value in scheme.model_dump(mode="json").items() if name != "scheme_id"}


def formal_key(scheme: Scheme, version: FormalVersion) -> str:
    """一份正式 04 的鑰匙：方案內容（只扣掉方案代號）加上哪一版 04。內容或版本差一個字就是另一把，不准互相頂替。

    算在哪種裝置上不在鑰匙裡（結果檔自己的規定也是這樣），結果另記。"""
    return content_digest({"scheme": _without_name(scheme), "version": version.model_dump(mode="json")})


def _without_materials(cells: object) -> object:
    if not isinstance(cells, list):
        return cells
    return [{name: value for name, value in cell.items() if name not in ("material", "scattering")} for cell in cells]


def _setting(scheme: Scheme) -> dict[str, object]:
    """方案去掉代號與牆面分區的材料、散射；六個固定阻抗跟「每面整面一區」是同一種切法，寫成同一個樣子。"""
    scene = dict(scheme.scene.model_dump(mode="json"))
    whole, zones = scene.pop("impedance_pa_s_per_m_by_wall", None), scene.pop("surface_zones_by_wall", None)
    scene["walls"] = ({wall: _without_materials(cells) for wall, cells in zones.items()} if isinstance(zones, dict) else
                      {wall: [{"area": "whole_wall"}] for wall in whole} if isinstance(whole, dict) else None)
    plan = scene.get("plan")
    if isinstance(plan, dict) and isinstance(plan.get("corner_zones"), dict):
        scene["plan"] = {**plan, "corner_zones": {name: _without_materials(cells) for name, cells in plan["corner_zones"].items()}}
    return {**_without_name(scheme), "scene": scene}


def formal_comparison_identity(chosen: Scheme, original: Scheme, version: FormalVersion) -> FormalComparisonIdentity:
    """選定規格要跟自己的原牆只差牆面材料，才有比較身分；差了別的（房間、擺法、用途、分區）就拒收。"""
    setting = content_digest(_setting(chosen))
    if setting != content_digest(_setting(original)):
        raise ValueError("選定規格與原牆不只差牆面材料（房間、用途、喇叭、座位、分區或其他設定不同），不能互相比")
    return FormalComparisonIdentity(purpose=chosen.purpose, setting_digest=setting, original_key=formal_key(original, version),
                                    receiver_set_fingerprint=chosen.receiver_set.fingerprint,
                                    channel_group_fingerprint=chosen.channel_group.fingerprint, version=version)


# ---- 低頻是不是 04 自己解的 ----

def _energy(real: float, imag: float) -> float:
    """跟 04 寫 ``fem_energy`` 同一條純量公式，所以可以逐位比；大到溢位時回無限大，跟任何有限的能量都對不上。"""
    try:
        return float(abs(complex(real, imag)) ** 2)
    except OverflowError:
        return math.inf


def _wall_materials(scheme: Scheme) -> Iterator[SurfaceMaterial | float]:
    """方案裡每一片牆的材料，斜牆含整面一種的與分了區的；六面固定阻抗那一種寫法給的是阻抗數字。"""
    scene = scheme.scene
    yield from (scene.impedance_pa_s_per_m_by_wall or {}).values()
    whole, corners = ({}, {}) if scene.plan is None else (scene.plan.corner_materials or {}, scene.plan.corner_zones or {})
    yield from (corner.material for corner in whole.values())
    for cells in (*(scene.surface_zones_by_wall or {}).values(), *corners.values()):
        yield from (cell.material for cell in cells)


def _walls_lose_nothing(scheme: Scheme, axis: Sequence[float], limit: float) -> bool:
    """每一片牆在整條低頻軸上垂直入射吸掉的能量都不到 ``limit``：這種房間解出來的聲壓本來就幾乎是實數。

    幾乎每一間房都不會走到這裡（只有聲壓整條軸落在同一條線上才問），所以要算材料阻抗的那一支（會載入 JAX）用到才拿。"""
    import jax.numpy as jnp

    from aosr.materials.construction import surface_impedance

    air, ranges = construction_environment(density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s)
    with runtime.double_precision():
        for material in _wall_materials(scheme):
            impedance = (np.full(len(axis), complex(material)) if isinstance(material, int | float) else
                         np.asarray(surface_impedance(material, jnp.asarray(axis, dtype=jnp.float64), air=air, ranges=ranges)[0]))
            taken = 4.0 * impedance.real * air.rho_c / np.abs(impedance + air.rho_c) ** 2
            if not bool(np.all(taken < limit)):
                return False
    return True


def _phase_problem(pressure: NDArray[np.complex128], lossless: Callable[[float], bool]) -> str | None:
    """聲壓的相位像不像解出來的；像就回 None。

    真聲場靠牆的損耗，相位隨頻率在轉：相鄰兩頻差得出雙精度捨入，整條軸用單精度看也不會落在同一條過原點的線上（秩是二）。
    由能量開根號編出來的只有一個方向，兩條都過不了。六面全無損耗的房間是唯一的例外：解出來的本來就是實數，相位只有正負兩個方向，
    而且每過一個共振就換一次邊。所以落在一條線上時，方案的牆真的沒有損耗（``lossless``，看的是方案不是報告）而且兩個方向都有，
    才當真的；整排同一個方向（能量開根號、或再乘一個固定相位）在這種房間照樣是編的。「沒有損耗」的界線就是單精度判秩那一條界線
    （頻點數乘單精度捨入）：比它小的損耗本來就分不出是不是一條線，沒有另外的容差。"""
    if not np.all(pressure):
        return "聲壓的相位沒有隨頻率變"
    unit = pressure / np.abs(pressure)
    steps = np.abs((unit[1:] * unit[:-1].conj()).imag)
    line = np.stack((unit.real, unit.imag)).astype(np.float32)
    if bool(np.all(steps > np.finfo(np.float64).eps)) and int(np.linalg.matrix_rank(line)) == len(line):
        return None
    resolution = max(line.shape) * float(np.finfo(np.float32).eps)
    on_one_line = bool(np.all(np.abs((unit * unit[0].conj()).imag) < resolution))
    both_ways = bool(np.any((unit * unit[0].conj()).real < 0.0))
    if on_one_line and both_ways and lossless(resolution):
        return None
    return "聲壓的相位沒有隨頻率變"


def _pair_problem(points: Sequence[_Part], axis: Sequence[float], lossless: Callable[[float], bool]) -> str | None:
    """一對喇叭與座位的低頻哪裡不像 04 自己解的；沒問題回 None。三格有任何一格不是空的就算低頻點。"""
    solved = [point for point in points if any(point.get(name) is not None for name in SOLVED_PARTS)]
    if [point.get("frequency_hz") for point in solved] != list(axis):
        return "低頻點跟方案那條低頻軸對不上"
    rows = [[value for name in SOLVED_PARTS if isinstance(value := point.get(name), float) and math.isfinite(value)] for point in solved]
    if any(len(row) != len(SOLVED_PARTS) for row in rows):
        return "能量與複數聲壓有空的、或不是有限的數"
    if any(_energy(real, imag) != energy for energy, real, imag in rows):
        return "能量不是聲壓大小的平方"
    return _phase_problem(np.array([complex(real, imag) for _, real, imag in rows]), lossless)


def low_frequency_problem(pairs: Sequence[tuple[object, object, Sequence[_Part]]], scheme: Scheme) -> str | None:
    """一份 04 逐對的低頻（喇叭, 座位, 逐點列）哪裡不像它自己逐頻解出來的；都對就回 None。

    該有哪幾對、哪一條低頻軸由方案推出來，不看報告自己說有幾個。擋的是交錯東西：搜尋或別的規格的能量、只有能量開根號的聲壓、
    不是數的格子、缺對缺點。照樣編得出會轉的相位的人這裡擋不住，那一種靠 04 在另開的行程裡自己算、命令列不收別處的結果。"""
    wanted: Set[tuple[object, object]] = {(speaker, point.receiver_id) for speaker in scheme.speakers for point in scheme.receiver_set.points}
    found = [(speaker, receiver) for speaker, receiver, _ in pairs]
    if len(found) != len(wanted) or set(found) != wanted:
        return "沒有剛好交齊每支喇叭對每個座位"
    axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH)[0]  # 沒填時 04 用的那一條
    asked: dict[float, bool] = {}

    def lossless(limit: float) -> bool:
        if limit not in asked:
            asked[limit] = _walls_lose_nothing(scheme, axis, limit)
        return asked[limit]
    for speaker, receiver, points in pairs:
        if (problem := _pair_problem(points, axis, lossless)) is not None:
            return f"{speaker} 對 {receiver} 的{problem}"
    return None


def refuse_injected(result: SchemeResult) -> SearchPressure:
    """這份結果的低頻要是 04 自己逐頻解的（:func:`low_frequency_problem`），否則丟 :class:`InjectedFem`。回那份複數聲壓。"""
    names = ("frequency_hz", *SOLVED_PARTS)
    pairs = [(pair.speaker_id, pair.receiver_id, [{name: getattr(point, name) for name in names} for point in pair.report.points or ()])
             for pair in result.pairs]
    if (problem := low_frequency_problem(pairs, result.scheme)) is not None:
        raise InjectedFem(f"{result.scheme.scheme_id} 的低頻不是 04 自己逐頻解的，是別處交進來的能量或聲壓：{problem}")
    speakers = tuple(channel.speaker_id for channel in result.scheme.channel_group.channels)
    receivers = tuple(point.receiver_id for point in result.scheme.receiver_set.points)
    columns = {(speaker, receiver): [complex(cast(float, point["fem_pressure_real"]), cast(float, point["fem_pressure_imag"]))
                                     for point in points if point["fem_energy"] is not None] for speaker, receiver, points in pairs}
    axis = tuple(cast(float, point["frequency_hz"]) for point in pairs[0][2] if point["fem_energy"] is not None)
    pressure = np.asarray([[columns[speaker, receiver] for receiver in receivers] for speaker in speakers], dtype=np.complex128)
    return SearchPressure(axis, speakers, receivers, np.moveaxis(pressure, -1, 0))


def pressure_gap(search: SearchPressure, formal: SearchPressure) -> PressureGap:
    """搜尋的聲壓對正式 04 的聲壓；喇叭、座位照代號對，頻率要逐點相同。"""
    if tuple(search.frequencies_hz) != tuple(formal.frequencies_hz):
        raise ValueError("搜尋與正式 04 的低頻頻率不同，不能逐頻比")
    if set(search.speaker_ids) != set(formal.speaker_ids) or set(search.receiver_ids) != set(formal.receiver_ids):
        raise ValueError("搜尋與正式 04 的喇叭或座位不同，不能逐頻比")
    if search.pressure.shape != tuple(len(names) for names in search[:3]):
        raise ValueError("搜尋聲壓的形狀要是（頻率, 喇叭, 座位）")
    speakers = [search.speaker_ids.index(name) for name in formal.speaker_ids]
    receivers = [search.receiver_ids.index(name) for name in formal.receiver_ids]
    ours, theirs = search.pressure[:, speakers][:, :, receivers], formal.pressure
    if not (np.isfinite(ours).all() and (np.abs(ours) > 0.0).all() and (np.abs(theirs) > 0.0).all()):
        raise ValueError("聲壓要是有限而且不為零，才比得出音量差")
    levels = np.abs(20.0 * np.log10(np.abs(ours) / np.abs(theirs)))
    axis = np.asarray(formal.frequencies_hz)
    worst, low = int(np.argmax(levels.max(axis=(1, 2)))), levels[axis < LOW_BAND_HZ]
    return PressureGap(points=int(levels.size), mean_db=float(levels.mean()), max_db=float(levels.max()), max_at_hz=float(axis[worst]),
                       max_below_100_hz_db=float(low.max()) if low.size else None,
                       max_relative=float((np.abs(ours - theirs) / np.abs(theirs)).max()))


# ---- 算一份、讀它的結論 ----

def formal_04(scheme: Scheme, context: FormalContext, *, fem_energies: object = None) -> SchemeResult:
    """在自己的行程裡算一份正式 04：自己切網格、照真的厚度解低頻、組報表、評六類。``fem_energies`` 只為了講清楚拒收：給了就丟錯。"""
    if fem_energies is not None:
        raise InjectedFem("終點的正式 04 不收外面給的低頻能量或聲壓：要自己解一次")
    if scheme.purpose and load_quality_targets(context.quality_targets_path).purpose(scheme.purpose).fingerprint != (
            context.version.purpose_settings_fingerprint):
        raise ValueError("方案的用途跟這一次讀的評分設定不同")
    with runtime.double_precision():  # 正式 04 一律雙精度；呼叫端的行程開成單精度時不會默默算出另一份
        result = run_scheme(scheme, capabilities=context.capabilities, directivity=context.directivity,
                            quality_targets_path=context.quality_targets_path, engine_commit=context.engine_commit,
                            program_fingerprint=context.version.program_fingerprint, physics_identity=context.version.physics_identity,
                            run_date=date.today(), fem_energies=None)
    compute = runtime.fem_compute()
    checked = result.model_copy(update={"fem_device": compute.device}) if compute.explicit else result
    refuse_injected(checked)
    return checked


def _renamed(value: object, old: str, new: str) -> object:
    """評分包裡每一層的候選代號一起換（聆聽區每支喇叭另記一份），其他字一個不動。"""
    if isinstance(value, dict):
        return {key: new if key == "candidate_id" and item == old else _renamed(item, old, new) for key, item in value.items()}
    return [_renamed(item, old, new) for item in value] if isinstance(value, list) else value


def relabelled(result: SchemeResult, scheme: Scheme) -> SchemeResult:
    """同一份內容換成 ``scheme`` 的代號（去重共用時用）；內容不同就拒收，不替別人的結果掛名。"""
    version = result_version(result)
    if formal_key(result.scheme, version) != formal_key(scheme, version):
        raise ValueError(f"{result.scheme.scheme_id} 的正式 04 跟 {scheme.scheme_id} 不是同一份內容，不能共用")
    if result.scheme == scheme:
        return result
    renamed = _renamed(result.candidate.model_dump(mode="json"), result.scheme.scheme_id, scheme.scheme_id)
    return result.model_copy(update={"scheme": scheme, "candidate": CandidateEvaluation.model_validate(renamed, strict=False)})


def ranked_results(results: Sequence[SchemeResult], quality_targets_path: Path) -> RankingResult:
    """既有正式六類排名；這裡不另算、不另排。"""
    return compare_results(results, quality_targets=load_quality_targets(quality_targets_path), run_date=date.today())


def floor_breach(reason: EliminationReason, evaluations: tuple[CategoryEvaluation, ...], purpose: QualityPurpose) -> FloorBreach:
    """一條淘汰原因配上它的最差值與上限：最差值取各聲道對裡最大的那一個，上限只讀登記簿、不在這裡另寫。"""
    metric = _CHANNEL_FLOORS.get(reason)
    payload = next((item.payload for item in evaluations if isinstance(item.payload, ChannelMatchingPayload)), None)
    if metric is None or payload is None:
        return FloorBreach(reason=reason.value)
    target = purpose.entry(f"channel_matching.{metric}_worst")
    if not isinstance(target, TargetEntry) or isinstance(target.value, tuple):
        raise TypeError(f"{target.key} 不是單一數字的品質目標")
    pair, worst = max(((pair, summary) for pair in payload.aggregates if (summary := getattr(pair, metric)) is not None),
                      key=lambda found: float(found[1].worst_absolute_difference))
    return FloorBreach(reason=reason.value, worst=worst.worst_absolute_difference, limit=target.value, unit=target.unit,
                       roles=(pair.left_role, pair.right_role), receiver_id=worst.worst_receiver_id)


def formal_scores(result: SchemeResult, *, quality_targets_path: Path | None = None) -> FormalScores:
    """照既有正式排名讀一份 04 的結論；不另算、不另排。"""
    targets = quality_targets_path or config_path("quality_targets.toml")
    name = result.scheme.scheme_id
    ranked = ranked_results((result,), targets)
    evaluations = {item.category.value: item for item in result.candidate.evaluations}
    row = next((row for row in ranked.rankable if row.candidate_id == name), None)
    costs = {} if row is None else {line.identity.category.value: line.category_cost for line in row.categories}
    # 沒有名次的，排名那一支照樣把算得出的那幾類代價算好了。
    for settled in (*(out.evaluations for out in ranked.eliminated), *(out.evaluations for out in ranked.not_evaluated)):
        costs |= {item.category.value: item.category_cost.value for item in settled if item.category_cost is not None}
    purpose = load_quality_targets(targets).purpose(result.scheme.purpose)
    breaches = tuple(floor_breach(reason, out.evaluations, purpose) for out in ranked.eliminated if out.candidate_id == name
                     for reason in out.reasons)
    return FormalScores(
        status=ranked.status_of(name), total=None if row is None else row.total_cost,
        categories={key: costs.get(key) for key in FORMAL_CATEGORIES},
        states={key: evaluations[key].state.value if key in evaluations else "not_evaluated" for key in FORMAL_CATEGORIES},
        reasons={key: tuple(code.value for code in item.reason_codes) for key, item in evaluations.items() if item.reason_codes},
        floor_breaches=breaches)


# ---- 去重與共用 ----

class FormalStore:
    """算好的正式 04 放在哪、怎麼共用：一把鑰匙一個結果檔、一張收據、一把鎖。拿著鎖才算，拿到之後先再看一次有沒有別人算好。"""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def _receipt(self, key: str) -> Path:
        return self.root / f"{key}.receipt.json"

    @contextmanager
    def holding(self, key: str) -> Iterator[None]:
        """同一把鑰匙一次只有一個行程在算；舊流程的資料夾裡不准開共用夾。"""
        for place in (self.root, self.root.parent):
            folder_files.refuse_write_into(place)
        self.root.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.root / f"{key}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)

    def read(self, key: str) -> SchemeResult | None:
        """算好而且對得上的那一份；沒有、寫到一半、被改過、或內容不是這把鑰匙的都是 None（要重算）。"""
        try:
            receipt = FormalReceipt.model_validate_json(self._receipt(key).read_bytes())
            content = self.path(key).read_bytes()
            if receipt.key != key or hashlib.sha256(content).hexdigest() != receipt.result_sha256:
                raise ValueError("收據跟結果檔對不上")
            return checked_formal(SchemeResult.model_validate_json(content), key)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            _LOG.warning("共用的正式 04 不能用，重算：%s：%s", self.path(key), error)
            return None

    def write(self, key: str, result: SchemeResult) -> None:
        """先寫結果檔、再寫收據；都是整檔寫完才換名。"""
        self._receipt(key).unlink(missing_ok=True)
        save_result(checked_formal(result, key), self.path(key))
        receipt = FormalReceipt(key=key, version=result_version(result), finished_at=datetime.now(timezone.utc).isoformat(),
                                result_sha256=hashlib.sha256(self.path(key).read_bytes()).hexdigest())
        folder_files._write_new(self._receipt(key), receipt.model_dump_json())


def checked_formal(result: SchemeResult, key: str) -> SchemeResult:
    """這份結果真的是這把鑰匙的、低頻也真的是它自己解的，才准拿來用。"""
    if formal_key(result.scheme, result_version(result)) != key:
        raise ValueError("這份 04 的內容或版本跟要的不同，不能頂替")
    refuse_injected(result)
    return result


class FormalOutcome(NamedTuple):
    """一把鑰匙的下場：算好（``reused``：沿用算好的，這一次沒算）、失敗（``error``）、或停下沒算。"""

    key: str
    state: FormalState
    result: SchemeResult | None = None
    reused: bool = False
    error: str | None = None


def formal_plan(schemes: Sequence[Scheme], version: FormalVersion) -> dict[str, Scheme]:
    """要算哪幾份：同一把鑰匙只留第一份。兩份不同規格各帶同一份原牆是三把，同規格是兩把。"""
    plan: dict[str, Scheme] = {}
    for scheme in schemes:
        plan.setdefault(formal_key(scheme, version), scheme)
    return plan


def run_formal(schemes: Sequence[Scheme], context: FormalContext, *, compute: Compute = formal_04, store: FormalStore | None = None,
               reuse: Reuse | None = None, should_stop: Callable[[], bool] | None = None,
               started: Callable[[Scheme], None] | None = None) -> dict[str, FormalOutcome]:
    """照鑰匙去重後逐份算正式 04。``reuse`` 讓呼叫端交出別處（例如 04 結果頁）算好的同一份，照樣核過鑰匙與聲壓才收。
    一份失敗就記下原因、接著算其他份；收到停止之後不再開新的。注入一律往外丟，不當成一般失敗。"""
    outcomes: dict[str, FormalOutcome] = {}
    for key, scheme in formal_plan(schemes, context.version).items():
        if should_stop is not None and should_stop():
            outcomes[key] = FormalOutcome(key, "stopped")
            continue
        try:
            outcomes[key] = _one_formal(key, scheme, context, compute, store, reuse, started)
        except InjectedFem:
            raise
        except Exception as error:
            _LOG.warning("正式 04 沒算成：%s", scheme.scheme_id, exc_info=True)
            outcomes[key] = FormalOutcome(key, "failed", error=str(error) if isinstance(error, FormalRunFailed) else
                                          f"{type(error).__name__}：{error}")
    return outcomes


def _usable(result: SchemeResult, context: FormalContext) -> bool:
    """用另一種裝置算的不拿來頂替：終點紀錄要講得出這兩份是用什麼算的。"""
    return context.device is None or result.fem_device == context.device


def _one_formal(key: str, scheme: Scheme, context: FormalContext, compute: Compute, store: FormalStore | None,
                reuse: Reuse | None, started: Callable[[Scheme], None] | None) -> FormalOutcome:
    def shared() -> FormalOutcome | None:
        found = None if store is None else store.read(key)
        return None if found is None or not _usable(found, context) else FormalOutcome(key, "done", relabelled(found, scheme), reused=True)

    def fresh() -> FormalOutcome:
        given = None if reuse is None else reuse(scheme, context.version)
        if given is not None and (formal_key(given.scheme, result_version(given)) != key or not _usable(given, context)):
            _LOG.warning("%s：外面交來的 04 內容、版本或裝置不同，不頂替，自己算", scheme.scheme_id)
            given = None
        if given is not None:
            result = relabelled(checked_formal(given, key), scheme)
        else:
            if started is not None:
                started(scheme)
            result = checked_formal(compute(scheme, context), key)
        if store is not None:
            store.write(key, result)
        return FormalOutcome(key, "done", result, reused=given is not None)

    if store is None:
        return fresh()
    if (found := shared()) is not None:
        return found
    with store.holding(key):
        return shared() or fresh()
