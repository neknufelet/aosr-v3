"""分區裡沒有材料代號的裸構造：換料、限制檢查與開跑都照同位置的原方案辨認。"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import ValidationError

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room
from aosr.gui.problem_text import plain_problem, plain_problems
from aosr.gui.zone_design import NAME
from aosr.gui.zone_result import BaselineRefused, OriginalWalls, original_material, overlapping_zones
from aosr.materials.construction_models import Assembly, ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.physics.report_surfaces import OLD_WALL_FIELD
from aosr.physics.report_validation import FieldValueError, _wall_numbers
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import SchemeProblem

Bounds = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class OriginalProblem:
    reason: str
    status: int = 400


@dataclass(frozen=True)
class ImpedanceWalls:
    """原檔是六個阻抗數字；比較時照牆名取值，不另建物理材料。"""

    room_m: Room
    by_wall: Mapping[str, float]


ComparisonWalls = OriginalWalls | ImpedanceWalls | OriginalProblem
ComparisonMaterial = SurfaceMaterial | float | None
OriginalReader = Callable[[str], ComparisonWalls]
_Walls = TypeVar("_Walls", OriginalWalls, OriginalWalls | ImpedanceWalls)


def validate_original_walls(scheme: Scheme, *, capabilities: CapabilityTable | None = None) -> None:
    """分區由方案模型驗過；六面數字沿用報表的阻抗與散射驗證，只看原方案的牆。"""
    scene = scheme.scene
    if scene.surface_zones_by_wall is not None:
        return
    table = capabilities if capabilities is not None else load_capabilities(config_path("capabilities.toml"))
    for field, numbers, scattering in ((OLD_WALL_FIELD, scene.impedance_pa_s_per_m_by_wall, False),
                                       ("scattering_by_wall", scene.scattering_by_wall, True)):
        if scattering and numbers is None:
            continue
        try:
            _wall_numbers(numbers, where=field, allow_zero=scattering, table=table)
        except ValueError as exc:
            path = exc.field if isinstance(exc, FieldValueError) else field
            fields, reason = plain_problem(SchemeProblem(f"scene.{path}", str(exc)), scheme)
            label = "、".join(fields) + ("係數" if scattering else "")
            raise BaselineRefused(f"原方案「{scheme.scheme_id}」讀不進來：{label}：{reason}") from exc


def comparison_walls(scheme: Scheme) -> OriginalWalls | ImpedanceWalls:
    zones = scheme.scene.surface_zones_by_wall
    if zones is None:
        validate_original_walls(scheme)
        return ImpedanceWalls(scheme.scene.room_m, scheme.scene.impedance_pa_s_per_m_by_wall or {})
    return OriginalWalls(scheme.scheme_id, scheme.scene.room_m, zones)


def read_original(data_dir: Path, name: str, lock: AbstractContextManager[object],
                  resolve: Callable[[Scheme], _Walls]) -> _Walls | OriginalProblem:
    """只有整份原方案通過驗證，才能用它的牆辨認構造。"""
    if not NAME.fullmatch(name):
        return OriginalProblem("原方案代號只收英數字、底線與連字號")
    try:
        with lock:
            document = (data_dir / "schemes" / f"{name}.json").read_bytes()
    except FileNotFoundError:
        return OriginalProblem(f"指的原方案「{name}」不在了；在上面「原方案」重選", 404)
    except OSError:
        return OriginalProblem(f"原方案「{name}」讀不進來")
    try:
        scheme = Scheme.model_validate_json(document)
    except ValidationError as exc:
        try:
            fields = json.loads(document)
        except (ValueError, UnicodeError):
            return OriginalProblem(f"原方案「{name}」讀不進來：檔案格式不對")
        problems = [SchemeProblem(".".join(map(str, error["loc"])), error["msg"].removeprefix("Value error, "))
                    for error in exc.errors(include_input=False)]
        reasons = "、".join(str(row["text"]) for row in plain_problems(problems, fields))
        return OriginalProblem(f"原方案「{name}」讀不進來：{reasons}")
    try:
        return resolve(scheme)
    except BaselineRefused as exc:
        return OriginalProblem(str(exc))


def matching_construction(material: ComparisonMaterial, standalone: Mapping[str, object]) -> str | None:
    """只比材料庫裡剛背、空氣背的構造，含背後逐欄相同。重複的取材料庫順序第一筆。"""
    if isinstance(material, Assembly):
        return next((identifier for identifier, surface in standalone.items() if material == surface), None)
    return None


@dataclass(frozen=True)
class ConstructionComparison:
    state: Literal["picked", "unknown", "original"]
    original: SurfaceMaterial | None = None
    reason: str = ""


def _comparison_value(material: ComparisonMaterial) -> ComparisonMaterial:
    """固定阻抗以同一個數值相比，其餘材料沿用整份相等。"""
    return material.impedance_pa_s_m if isinstance(material, ConstantImpedance) else material


def different_from_original(original: ComparisonWalls | None, room: Room, wall: str, key: str,
                            box: Bounds | None, material: ComparisonMaterial) -> ConstructionComparison:
    """比較方案與蓋住這一區的原牆；原檔有分區時帶回原牆材料。"""
    if original is None:
        return ConstructionComparison("unknown", reason="沒指原方案")
    if isinstance(original, OriginalProblem):
        return ConstructionComparison("unknown", reason=original.reason)
    if original.room_m != room:
        return ConstructionComparison("unknown", reason="原方案的房間尺寸跟設計不同")
    if isinstance(original, ImpedanceWalls):
        return ConstructionComparison("original" if original.by_wall[wall] == _comparison_value(material) else "picked")
    if box is None:
        return ConstructionComparison("unknown", reason="這一區的座標讀不出來")
    try:
        base = original_material(original, wall, key, box)
    except BaselineRefused as exc:
        # 原方案的切線劃過這一區：沒有一區整個蓋住它，就看它蓋到的每一區。每一區都跟現在一樣才算原牆；有一區不一樣，
        # 這一區至少有一塊換過，照換過的量深度（Astra 再審 #1472 r2-N3：原方案整面同一個阻抗、只多一條切線，修前回
        # 「看不出」、深度上限降成提醒，超深的實測板放行）。
        covered = overlapping_zones(original, wall, box)
        if not covered:
            return ConstructionComparison("unknown", reason=str(exc))
        if all(_comparison_value(zone.material) == _comparison_value(material) for zone in covered):
            return ConstructionComparison("original", covered[0].material)
        return ConstructionComparison("picked", reason=str(exc))
    return ConstructionComparison("original" if _comparison_value(base) == _comparison_value(material) else "picked", base)


@dataclass(frozen=True)
class ConstructionPick:
    identifier: str | None
    comparison: ConstructionComparison
    mismatch: str = ""
    # 貼層背後那一塊是之前選上去的裸構造（不是原牆）：量深度要連它一起算。
    under_counts: bool = False


def construction_pick(material: ComparisonMaterial, standalone: Mapping[str, object], recorded: str | None,
                      original: Callable[[], ComparisonWalls | None], room: Room, wall: str, key: str,
                      box: Bounds | None) -> ConstructionPick | None:
    """先比原牆。舊檔沒有選料代號也能據此認出更換過的裸構造。"""
    if recorded is None and not isinstance(material, Assembly):
        return None
    if isinstance(material, MountedOnWall):
        # 舊代號記的是裸構造；現有加貼層一定要量。沒指原方案、貼層背後就是記的那一塊（那一筆刪了認不出，也照它算）：
        # 背後那一塊是選上去的，連它一起量，不是「對不上」（Fable 複審第 4 包 M1：修前只量貼上的 10 mm，63 mm 的那一塊
        # 降成一句提醒，超過 50 mm 上限照放）。指了原方案時換材料那一支會從原牆貼，背後照舊當原牆。
        under = material.wall
        if (recorded is not None and isinstance(under, Assembly) and standalone.get(recorded, under) == under
                and different_from_original(original(), room, wall, key, box, under).state == "unknown"):
            return ConstructionPick(None, ConstructionComparison("picked"), under_counts=True)
        return ConstructionPick(None, ConstructionComparison("picked"), recorded or "")
    identifier = matching_construction(material, standalone)
    comparison = different_from_original(original(), room, wall, key, box, material)
    if comparison.state == "unknown" and recorded is None and identifier is None:
        return None
    if comparison.state == "unknown" and recorded is not None:
        if isinstance(material, Assembly) and standalone.get(recorded) == material:
            return ConstructionPick(recorded, ConstructionComparison("picked", reason=comparison.reason))
        return ConstructionPick(identifier, comparison, recorded)
    if recorded is not None and isinstance(material, Assembly) and standalone.get(recorded) == material:
        # 材料庫有兩筆一樣的構造時，照設計設定記的那一筆叫，不照材料庫先後取第一筆。
        identifier = recorded
    return ConstructionPick(identifier, comparison)


def mismatch_words(label: str) -> str:
    return f"設計設定記的那一筆「{label}」跟這一區現在的材料對不上"
