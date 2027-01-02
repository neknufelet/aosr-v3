"""分區裡沒有材料代號的裸構造：換料、限制檢查與開跑都照同位置的原方案辨認。"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from pydantic import TypeAdapter, ValidationError

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room
from aosr.gui.problem_text import plain_problem, plain_problems
from aosr.gui.zone_design import NAME
from aosr.gui.zone_result import BaselineRefused, OriginalWalls, original_material, original_walls, overlapping_zones, plan_shape
from aosr.materials.construction_models import Assembly, ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.geometry.report_surfaces import OLD_WALL_FIELD, ZONE_WALL_FIELD
from aosr.geometry.report_validation import FieldValueError, wall_numbers
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from aosr.reporting.validation import SchemeProblem, SchemeValidationError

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
    # 原方案的平面（推牆、切角與斜牆材質）；長方體是 None。跟設計的平面不同就比不出這一區原本是什麼（5B-09）。
    plan: RoomPlan | None = None


ComparisonWalls = OriginalWalls | ImpedanceWalls | OriginalProblem
ComparisonMaterial = SurfaceMaterial | float | None
OriginalReader = Callable[[str], ComparisonWalls]
_Walls = TypeVar("_Walls", OriginalWalls, OriginalWalls | ImpedanceWalls)


def validate_original_walls(scheme: Scheme, *, capabilities: CapabilityTable | None = None) -> None:
    """分區由方案模型驗過；六面數字沿用報表的阻抗與散射驗證，只看原方案的牆。"""
    scene = scheme.scene
    if scene.impedance_pa_s_per_m_by_wall is None and scene.scattering_by_wall is None:
        return
    table = capabilities if capabilities is not None else load_capabilities(config_path("capabilities.toml"))
    for field, numbers, scattering in ((OLD_WALL_FIELD, scene.impedance_pa_s_per_m_by_wall, False),
                                       ("scattering_by_wall", scene.scattering_by_wall, True)):
        if numbers is None:
            continue
        try:
            wall_numbers(numbers, where=field, allow_zero=scattering, table=table)
        except ValueError as exc:
            path = exc.field if isinstance(exc, FieldValueError) else field
            message = "Field required" if path != field and path.removeprefix(f"{field}.") not in numbers else str(exc)
            fields, reason = plain_problem(SchemeProblem(f"scene.{path}", message), scheme)
            label = "、".join(fields) + ("係數" if scattering else "")
            raise BaselineRefused(f"原方案「{scheme.scheme_id}」讀不進來：{label}：{reason}") from exc


def comparison_walls(scheme: Scheme, *, capabilities: CapabilityTable | None = None) -> OriginalWalls | ImpedanceWalls:
    validate_original_walls(scheme, capabilities=capabilities)
    zones = scheme.scene.surface_zones_by_wall
    if zones is None:
        return ImpedanceWalls(scheme.scene.room_m, scheme.scene.impedance_pa_s_per_m_by_wall or {}, scheme.scene.plan)
    return OriginalWalls(scheme.scheme_id, scheme.scene.room_m, zones, None, scheme.scene.plan)


class _WallConverter(Protocol):
    def __call__(self, original: Scheme, design: Scheme, *, capabilities: CapabilityTable,
                 directivity: DirectivityDefaults) -> OriginalWalls: ...


def resolve_original_walls(original: Scheme, design: Scheme, *, capabilities: CapabilityTable,
                           directivity: DirectivityDefaults, convert: _WallConverter = original_walls) -> OriginalWalls:
    """用設計的場景與擺位驗原牆，保留原方案的房間尺寸與平面（推牆、切角、斜牆材質）供鋪牆前比對。

    平面也要換成原方案的：留著設計的平面，基準的斜牆就拿到設計改過的材質、切法不同也照比（逐塊審主線第一步 #1）。"""
    validate_original_walls(original, capabilities=capabilities)
    scene = design.scene.model_copy(update={"room_m": original.scene.room_m,
                                           OLD_WALL_FIELD: original.scene.impedance_pa_s_per_m_by_wall,
                                           ZONE_WALL_FIELD: original.scene.surface_zones_by_wall,
                                           "scattering_by_wall": original.scene.scattering_by_wall,
                                           "plan": original.scene.plan})
    placed = design.model_copy(update={"scene": scene, "scheme_id": original.scheme_id})
    try:
        return convert(placed, design, capabilities=capabilities, directivity=directivity)
    except BaselineRefused as exc:
        cause = exc.__cause__
        if isinstance(cause, SchemeValidationError):
            problems = cause.problems
        elif isinstance(cause, ValidationError):
            problems = _model_problems(cause)
        else:
            raise
        reasons = _problem_text(problems, placed)
        raise BaselineRefused(f"原方案「{original.scheme_id}」的牆放進設計的擺位過不了檢查：{reasons}") from exc
    except ValueError as exc:
        raise BaselineRefused(str(exc).partition("\n")[0]) from exc


def _model_problems(exc: ValidationError) -> tuple[SchemeProblem, ...]:
    return tuple(SchemeProblem(".".join(map(str, error["loc"])), error["msg"].removeprefix("Value error, "))
                 for error in exc.errors(include_input=False))


def _problem_text(problems: Sequence[SchemeProblem], document: object) -> str:
    return "、".join(str(row["text"]) for row in plain_problems(problems, document))


def read_original(data_dir: Path, name: str, lock: AbstractContextManager[object],
                  resolve: Callable[[Scheme], _Walls]) -> _Walls | OriginalProblem:
    """讀出原方案檔，檔案缺席與讀取失敗各帶原因。"""
    if not NAME.fullmatch(name):
        return OriginalProblem("原方案代號只收英數字、底線與連字號")
    try:
        with lock:
            document = (data_dir / "schemes" / f"{name}.json").read_bytes()
    except FileNotFoundError:
        return OriginalProblem(f"指的原方案「{name}」不在了；在上面「原方案」重選", 404)
    except OSError:
        return OriginalProblem(f"原方案「{name}」讀不進來")
    return read_original_document(document, name, resolve)


def read_original_document(document: bytes, name: str, resolve: Callable[[Scheme], _Walls]) -> _Walls | OriginalProblem:
    """將讀到的原方案驗成方案模型，再取原牆或回覆中文原因。"""
    try:
        scheme = Scheme.model_validate_json(document)
    except ValidationError as exc:
        try:
            fields = json.loads(document)
        except (ValueError, UnicodeError):
            return OriginalProblem(f"原方案「{name}」讀不進來：檔案格式不對")
        reasons = _problem_text(_model_problems(exc), fields)
        return OriginalProblem(f"原方案「{name}」讀不進來：{reasons}")
    # 檔名跟檔裡記的方案代號對不上（被換過或抄錯的檔）：不拿另一間房當原牆（逐塊審主線第五步 Astra 5b 5-17）。
    if scheme.scheme_id != name:
        return OriginalProblem(f"原方案「{name}」的檔案裡記的是另一份方案「{scheme.scheme_id}」，對不上；在上面「原方案」重選")
    try:
        return resolve(scheme)
    except BaselineRefused as exc:
        return OriginalProblem(str(exc))


def _without_notes(value: object) -> object:
    """構造的 JSON 拿掉只記帳、不進計算的出處註記（多孔層的 ``flow_resistivity_source``）。"""
    if isinstance(value, dict):
        return {key: _without_notes(item) for key, item in value.items() if key != "flow_resistivity_source"}
    if isinstance(value, list):
        return [_without_notes(item) for item in value]
    return value


def same_build(first: object, second: object) -> bool:
    """兩份材料算出來一樣嗎：換料與構造判定共用，只差流阻出處註記也算一樣（逐塊審主線第五步 agy 5B-08：
    修前這一支整份 ==，原牆註明流阻是實測、材料庫同一套沒註明，就認不出是同一筆、判成換過）。"""
    if first == second:
        return True
    dump = TypeAdapter(object).dump_python
    return bool(_without_notes(dump(first, mode="json")) == _without_notes(dump(second, mode="json")))


def matching_construction(material: ComparisonMaterial, standalone: Mapping[str, object]) -> str | None:
    """只比材料庫裡剛背、空氣背的構造，含背後逐欄相同（出處註記不算）。重複的取材料庫順序第一筆。"""
    if isinstance(material, Assembly):
        return next((identifier for identifier, surface in standalone.items() if same_build(material, surface)), None)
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
                            box: Bounds | None, material: ComparisonMaterial,
                            design_plan: RoomPlan | None = None) -> ConstructionComparison:
    """比較方案與蓋住這一區的原牆；原檔有分區時帶回原牆材料。``design_plan`` 是設計的平面（推牆、切角）：
    跟原方案的平面不同就比不出這一區原本是什麼（逐塊審主線第五步 agy 5B-09：修前只核外框尺寸）。"""
    if original is None:
        return ConstructionComparison("unknown", reason="沒指原方案")
    if isinstance(original, OriginalProblem):
        return ConstructionComparison("unknown", reason=original.reason)
    if original.room_m != room:
        return ConstructionComparison("unknown", reason="原方案的房間尺寸跟設計不同")
    if plan_shape(original.plan) != plan_shape(design_plan):
        return ConstructionComparison("unknown", reason="原方案的平面跟設計不同（推牆或切角），看不出這一區原本是什麼")
    if isinstance(original, ImpedanceWalls):
        if wall not in original.by_wall:  # 斜牆分區（#2026 第三棒）：六個數字的原方案沒有斜牆可比
            return ConstructionComparison("unknown", reason="原方案只有六面的數字，看不出這面斜牆原本是什麼")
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
        if all(same_build(_comparison_value(zone.material), _comparison_value(material)) for zone in covered):
            return ConstructionComparison("original", covered[0].material)
        return ConstructionComparison("picked", reason=str(exc))
    same = same_build(_comparison_value(base), _comparison_value(material))
    return ConstructionComparison("original" if same else "picked", base)


@dataclass(frozen=True)
class ConstructionPick:
    identifier: str | None
    comparison: ConstructionComparison
    mismatch: str = ""
    # 貼層背後那一塊是之前選上去的裸構造（不是原牆）：量深度要連它一起算。
    under_counts: bool = False


def construction_pick(material: ComparisonMaterial, standalone: Mapping[str, object], recorded: str | None,
                      original: Callable[[], ComparisonWalls | None], room: Room, wall: str, key: str,
                      box: Bounds | None, design_plan: RoomPlan | None = None) -> ConstructionPick | None:
    """先比原牆。舊檔沒有選料代號也能據此認出更換過的裸構造。"""
    if recorded is None and not isinstance(material, Assembly):
        return None
    if isinstance(material, MountedOnWall):
        # 舊代號記的是裸構造；現有加貼層一定要量。沒指原方案、貼層背後就是記的那一塊（那一筆刪了認不出，也照它算）：
        # 背後那一塊是選上去的，連它一起量，不是「對不上」（Fable 複審第 4 包 M1：修前只量貼上的 10 mm，63 mm 的那一塊
        # 降成一句提醒，超過 50 mm 上限照放）。指了原方案時換材料那一支會從原牆貼，背後照舊當原牆。
        under = material.wall
        if (recorded is not None and isinstance(under, Assembly) and same_build(standalone.get(recorded, under), under)
                and different_from_original(original(), room, wall, key, box, under, design_plan).state == "unknown"):
            return ConstructionPick(None, ConstructionComparison("picked"), under_counts=True)
        return ConstructionPick(None, ConstructionComparison("picked"), recorded or "")
    identifier = matching_construction(material, standalone)
    comparison = different_from_original(original(), room, wall, key, box, material, design_plan)
    if comparison.state == "unknown" and recorded is None and identifier is None:
        return None
    if comparison.state == "unknown" and recorded is not None:
        if isinstance(material, Assembly) and same_build(standalone.get(recorded), material):
            return ConstructionPick(recorded, ConstructionComparison("picked", reason=comparison.reason))
        return ConstructionPick(identifier, comparison, recorded)
    if recorded is not None and isinstance(material, Assembly) and same_build(standalone.get(recorded), material):
        # 材料庫有兩筆一樣的構造時，照設計設定記的那一筆叫，不照材料庫先後取第一筆。
        identifier = recorded
    return ConstructionPick(identifier, comparison)


def mismatch_words(label: str) -> str:
    return f"設計設定記的那一筆「{label}」跟這一區現在的材料對不上"
