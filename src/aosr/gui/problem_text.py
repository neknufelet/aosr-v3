"""方案檢查不過時給網頁看的問題：中文欄名與白話；直達被擋每對一行，其餘同一句只說一次。

檢查本身不歸網頁層管（它是計算指紋的一部分，網頁層不准動），這裡只把它回的
（欄位路徑, 訊息）翻成方案輸入頁表單上的字；原本的路徑與訊息另外留著，給考卷與技術細節。
認不得的訊息照原文留著、認不得的路徑寫成看得懂的樣子，一條都不丟。
不適用的擺法分支只從畫面濾掉，原路徑與原句仍附在同件家具的技術明細。
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import cast, get_args

from pydantic import BaseModel
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.materials.construction_models import AirLayer, Assembly, BoardLayer, ConstantImpedance, FabricLayer, MeasuredImpedance, MeasuredImpedancePoint, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer, SlottedLayer, SurfaceMaterial

from aosr.gui.labels import (
    LISTENING_POINTS, LOW_FREQUENCY_AXES, ROOM_LENGTHS, SOURCE_MODELS, SPEAKERS, SPEAKER_SETUP, WALLS)
from aosr.gui.wall_words import CORNER_WORDS, draft_wall_words
from aosr.reporting.display import FURNITURE_FIELDS, FURNITURE_KINDS, FURNITURE_MATERIALS, FURNITURE_ROOM_ANGLE
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import SchemeProblem, SchemeValidationError, validated_scheme

Document = dict[str, object]

AXES = ("x", "y", "z")
# 整份方案的問題：表單上沒有對應的一格，只印訊息；跟有欄名的同一句合併時寫成這幾個字。
WHOLE_SCHEME = frozenset({"", "scheme"})
WHOLE_SCHEME_LABEL = "整份方案"
# 一條路徑對一格的：用表單上的字；表單上沒有的（聲速、密度等）用比較頁「改了哪裡」的字。
NAMED_FIELDS = {
    "scheme_id": "方案代號", "purpose": "方案用途", "schema_version": "方案格式版本",
    "furniture": "家具",
    **{f"speaker_setup.{key}": SPEAKER_SETUP[key] for key in ("kind", "mount", "representative", "cabinet")},
    "speaker_setup": SPEAKER_SETUP["speaker_setup"],
    **{f"speaker_setup.cabinet.{key}": SPEAKER_SETUP[key] for key in (
        "width_m", "depth_m", "height_m", "acoustic_center_behind_front_m", "acoustic_center_above_bottom_m")},
    "source_model": "聲源模型", "speakers": "喇叭", "receiver_set": "座位清單", "scene": "房間與材料",
    "receiver_set.points": "座位清單", "channel_group.feature_match_tolerance_hz": "峰谷配對容差",
    "scene.room_m": "房間長寬高", "scene.sound_speed_m_s": "聲速", "scene.density_kg_m3": "密度",
    "scene.surface_zones_by_wall": "六面表面分區",
    "scene.impedance_pa_s_per_m_by_wall": "六面阻抗", "scene.scattering_by_wall": "六面散射",
    "scene.reflection_order_k": "反射階數", "scene.low_frequency_axis": "低頻軸",
    # 產品預設指向讓喇叭對準主位：這一格就是主位的座標。
    "scene.source_model.aim_m": "喇叭對準點（主位）",
}
WALL_FIELDS = {"impedance_pa_s_per_m_by_wall": "阻抗", "scattering_by_wall": "散射", "surface_zones_by_wall": "材料構造"}
# 貼層背後那一面原牆：照 01「換原本的牆」與 03 面板上的叫法。
ORIGINAL_WALL_WORD = "原本的牆"
SEAT_FIELDS = {"importance": "重要度", "direction_relative_to_primary": "相對方向",
               "role": "角色", "receiver_id": "代號"}
# 認不得的路徑：認得的段換中文、順序號寫第幾個，其餘照原樣，用「›」隔開。
PATH_WORDS = {"scene": "房間與材料", "room_m": "房間", "speakers": "喇叭", "receiver_set": "座位清單",
              "points": "座位", "channel_group": "聲道組", "channels": "聲道",
              "comparisons": "聲道比較", "position_m": "座標", "source_model": "聲源模型",
              "pairs": "喇叭與座位", "speaker_setup": SPEAKER_SETUP["speaker_setup"],
              "cabinet": SPEAKER_SETUP["cabinet"], **WALL_FIELDS}
# 模型按 kind（種類）分開，重名欄位不能互相蓋掉。
MATERIAL_MODELS: dict[str, type[BaseModel]] = {
    str(model.model_fields["kind"].default): model
    for model in (*get_args(get_args(SurfaceMaterial)[0]), PorousLayer, AirLayer, BoardLayer, FabricLayer, MicroPerforatedLayer, PerforatedLayer, SlottedLayer)}
MATERIAL_WORDS = {kind: {name: (field.description or name).split("（", 1)[-1].removesuffix("）")
                       for name, field in model.model_fields.items()}
                  for kind, model in MATERIAL_MODELS.items()}
PATH_WORDS.update({name: label.split("：", 1)[0] for words in MATERIAL_WORDS.values() for name, label in words.items()
                   if name not in ("kind", "thickness_m", "points")})
PATH_WORDS.update({"kind": "種類代號", "thickness_m": "層厚度，m", "method": "算法", "end_correction": "末端修正"})
PATH_WORDS.update({"material": "牆面材料", "area": "分區範圍", "assembly": "構造",
                   "air": "空氣層", "board": "薄板層", "porous": "多孔層", "fabric": "布層", "micro_perforated": "微孔板", "perforated": "一般圓孔板", "slotted": "長縫板"})


PATH_WORDS.update({name: (field.description or name).split("（", 1)[-1].removesuffix("）")
                   for name, field in MeasuredImpedancePoint.model_fields.items()})


def raw_number(value: float) -> str:
    """存檔原值的寫法（比較頁要分得出兩份不同的材料，不收位）。"""
    return str(value).removesuffix(".0")


def rounded_number(value: float) -> str:
    """只給人看：六位有效數字、千分位（0.04999999999999999 → 0.05、123479.99999999999 → 123,480）；存檔不經過這裡。"""
    shown = float(f"{value:.6g}")
    return f"{int(shown):,}" if shown.is_integer() and abs(shown) < 1e15 else f"{shown:,}"


def material_summary(material: SurfaceMaterial, number: Callable[[float], str] = raw_number) -> str:
    """逐層白話只從所屬模型的描述取欄名、單位與種類中文；``number`` 換數字寫法（預設照存檔原值）。"""
    return _summary(material, number, rows=True)


def material_brief(material: SurfaceMaterial, number: Callable[[float], str] = raw_number) -> str:
    """同 :func:`material_summary`，只是實測表不寫逐列數字（只寫範圍與列數；結果頁把逐列收在自己那一層，#1082 段 2-9）。"""
    return _summary(material, number, rows=False)


def measured_rows(material: MeasuredImpedance, number: Callable[[float], str] = raw_number) -> tuple[str, ...]:
    """實測表逐列一句：頻率、實部、虛部（欄名取模型描述，同 :func:`material_summary` 那一段）。"""
    real = PATH_WORDS["real_pa_s_m"].split("，", 1)[0]
    imag = PATH_WORDS["imag_pa_s_m"].split("，", 1)[0]
    return tuple(f"{number(point.frequency_hz)} Hz：{real} {number(point.real_pa_s_m)}、{imag} {number(point.imag_pa_s_m)} Pa·s/m"
                 for point in material.points)


def _summary(material: SurfaceMaterial, number: Callable[[float], str], *, rows: bool) -> str:
    if isinstance(material, MeasuredImpedance):
        kind = material.kind
        name = _enum_word(MATERIAL_WORDS[kind]["kind"], kind)
        source = material_field_text(kind, "source_and_conditions").split("，", 1)[0]
        base = material_field_text(kind, "base_assembly").split("；", 1)[0]
        table = f"{'／'.join(measured_rows(material, number))}；" if rows else ""
        return (f"{name}：{material.points[0].frequency_hz:g}–{material.points[-1].frequency_hz:g} Hz，"
                f"{len(material.points)} 列；{table}{source}：{material.source_and_conditions}；"
                f"{base}：{_summary(material.base_assembly, number, rows=rows)}")
    if isinstance(material, MountedOnWall):
        wall = material_field_text(material.kind, "wall")
        layers = _model_summary(MountedOnWall, lambda name: None if name == "wall" else getattr(material, name), number)
        return f"{layers}；{wall}：{_summary(material.wall, number, rows=rows)}"
    return _model_summary(type(material), lambda name: getattr(material, name), number)


def rectangle_zone_summary(zone: RectangleZone, *, exact: bool = False) -> str:
    """一區的白話：位置（公尺，平常六位有效數字；exact 印完整浮點數）與材料。"""
    edges = [repr(edge) if exact else f"{edge:g}" for edge in (*zone.u_m, *zone.v_m)]
    return f"u {edges[0]}–{edges[1]}、v {edges[2]}–{edges[3]} 公尺：{material_summary(zone.material)}"


def wall_zone_rows(zones: Sequence[SurfaceZone]) -> dict[str, str | RectangleZone]:
    """一面牆的材料：整面一區鍵是空字串、一句白話；分區一區一格（鍵是區代號、值是那一區本身），順序同方案。"""
    rectangles = [zone for zone in zones if isinstance(zone, RectangleZone)]
    if not rectangles:
        return {"": material_summary(zones[0].material)}
    return {zone.id: zone for zone in rectangles}


def _enum_word(description: str, value: object) -> str:
    """解析模型描述中的「代號 表示／是／為 中文」，不另建代號翻譯表。"""
    for match in re.finditer(r"(?:^|[：，])([^：，]+?)\s*(?:表示|是|為)\s*([^，；]+)", description):
        codes, word = match.group(1), match.group(2)
        if str(value) in {code.strip() for code in codes.split("、")}:
            return word.strip()
    raise ValueError(f"材料模型描述缺少 {value!r} 的中文說明")


# 貼在原牆上的構造（#990）的分支名也換中文；字從模型描述解析，不另寫對照。
PATH_WORDS["mounted_on_wall"] = _enum_word(MATERIAL_WORDS["mounted_on_wall"]["kind"], "mounted_on_wall")


def kind_word(kind: str) -> str:
    """材料與層的種類中文（多孔層、空氣層、固定阻抗……），從模型描述解析。"""
    return _enum_word(MATERIAL_WORDS[kind]["kind"], kind)


def material_field_text(kind: str, name: str) -> str:
    """枚舉只取欄名，其餘保留所屬模型的中文欄名與單位。"""
    description = MATERIAL_WORDS[kind][name]
    return description.split("：", 1)[0] if "：" in description else description.split("，", 1)[0] if name == "kind" else description


# 選單不列、舊檔照樣可讀可算的選項（Florian 2026-12-26，#2188）：``options`` 仍留著它，舊材料的名字從那裡查。
UNLISTED_OPTIONS: dict[tuple[str, str], tuple[str, ...]] = {("porous", "model"): ("miki",)}


def material_form_spec() -> dict[str, dict[str, object]]:
    """表單欄名、單位與選項全部執行期來自模型描述，不建立材料物件。"""
    specs: dict[str, dict[str, object]] = {}
    for kind, model in MATERIAL_MODELS.items():
        fields: dict[str, object] = {}
        for name, field in model.model_fields.items():
            description = MATERIAL_WORDS[kind][name]
            label, _, unit = material_field_text(kind, name).partition("，")
            annotation = next((part for part in get_args(field.annotation) if str(part).startswith("typing.Literal[")), field.annotation)
            choices = get_args(annotation) if str(annotation).startswith("typing.Literal[") else ()
            fields[name] = {"label": label, "unit": unit.split("；", 1)[0],
                            "options": {str(value): _enum_word(description, value) for value in choices},
                            "default": field.default if not field.is_required() else None}
            if kind in ("fabric", "micro_perforated", "perforated", "slotted"):
                cast(dict[str, object], fields[name])["required"] = field.is_required()
            if (kind, name) in UNLISTED_OPTIONS:
                cast(dict[str, object], fields[name])["unlisted"] = list(UNLISTED_OPTIONS[kind, name])
        specs[kind] = {"label": _enum_word(MATERIAL_WORDS[kind]["kind"], kind), "fields": fields}
    measured_fields = cast(dict[str, dict[str, object]], specs["measured_impedance"]["fields"])
    measured_fields["source_and_conditions"]["hint"] = MATERIAL_WORDS["measured_impedance"]["source_and_conditions"].partition("，")[2]
    specs["measured_impedance"]["point_fields"] = {
        name: {"label": description.split("，", 1)[0],
               "unit": description.split("，", 1)[1].split("；", 1)[0], "description": description}
        for name, field in MeasuredImpedancePoint.model_fields.items()
        for description in [(field.description or name).split("（", 1)[-1].removesuffix("）")]}
    return specs


def _plain_material_message(message: str, walls: Mapping[str, str] = WALLS) -> str:
    """核心原文只在顯示時替換代號；模型與其描述都不改。牆名照表單（``walls``，#1134 跟著方案排的前後左右）。"""
    words: dict[str, str] = dict(walls)
    message = re.sub(r"(種類代號)\s+kind(?=（種類）)", r"\1", message)
    for kind, spec in material_form_spec().items():
        words[kind] = str(spec["label"])
        for name, field in cast(dict[str, dict[str, object]], spec["fields"]).items():
            words[name] = str(field["label"])
            words.update(cast(dict[str, str], field["options"]))
    for code in sorted(words, key=len, reverse=True):
        message = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", lambda _match: words[code], message)
    return message


def _model_summary(model: type[BaseModel], read: Callable[[str], object],
                   number: Callable[[float], str] = raw_number) -> str:
    parts = []
    for name, field in model.model_fields.items():
        value = read(name)
        if value is None:
            continue
        description = (field.description or name).split("（", 1)[-1].removesuffix("）")
        if isinstance(value, tuple):
            parts.append("／".join(f"第 {index + 1} 層：{material_summary(item, number)}"
                                  for index, item in enumerate(value)))
        elif isinstance(value, str):
            word = _enum_word(description, value)
            parts.append(word if name == "kind" else f"{description.split('：', 1)[0]}：{word}")
        else:
            label, _, unit = description.partition("，")
            unit = unit.split("；", 1)[0]
            parts.append(f"{label} {number(value) if isinstance(value, float) else value}" + (f" {unit}" if unit else ""))
    return "；".join(parts)


def fixed_material_summary(impedance: float) -> str:
    """舊固定值只借模型描述做顯示，材料出生地仍只有正式轉換入口。"""
    model = MATERIAL_MODELS["constant_impedance"]
    fields = model.model_fields
    return _model_summary(model, lambda name: impedance if fields[name].is_required() else fields[name].default)

FURNITURE_PATH_WORDS = {**{key: label for key, (label, _unit) in FURNITURE_FIELDS.items()},
                        "furniture_id": "代號", "material": "材質", "placement": "擺法"}
PLACEMENT_BRANCHES = frozenset({"ListenerPlacement", "RoomPlacement"})

OUTSIDE_ROOM = ("座標超出房間（x、y、z 都要在 0 到房間的長、寬、高之間，貼牆也算）；"
                "請核對這組座標和房間長寬高")
FINITE_NUMBER = "要填一般的數字（不收無限大或非數值）"
MISSING = "空著沒填"


class SchemeProblemsError(SchemeValidationError):
    """方案檢查不過，另帶原文件：翻中文名時要從文件查喇叭接哪個聲道、第幾個座位是誰。"""

    def __init__(self, problems: tuple[SchemeProblem, ...], document: object) -> None:
        super().__init__(problems)
        self.document = document

    def first_fix(self) -> str:
        """簡短提示只點第一格；訊息列合在同一行的不同欄位也各算一處。"""
        rows = plain_problems(self.problems, self.document)
        first = rows[0]
        fields = cast(list[str], first["fields"])
        field = fields[0] if fields else WHOLE_SCHEME_LABEL
        count = sum(max(1, len(cast(list[str], row["fields"]))) for row in rows)
        return f"先改{field}：{first['message']}" + (f"等 {count} 處" if count > 1 else "")


def checked_scheme(document: object) -> Scheme:
    """跟檢查同一支驗方案；不過就丟帶著原文件的錯，讓回應能寫出表單上的中文名。"""
    try:
        return validated_scheme(document)
    except SchemeValidationError as exc:
        raise SchemeProblemsError(exc.problems, document) from exc


def _as_document(document: object) -> Document:
    if isinstance(document, Scheme):
        return document.model_dump(mode="json")
    return document if isinstance(document, dict) else {}


def _child(value: object, key: str) -> object:
    return value.get(key) if isinstance(value, dict) else None


def _items(value: object) -> list[Document]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def speaker_name(document: Document, speaker_id: str) -> str:
    """喇叭顯示名：先找它接哪個聲道，用顯示名稱表的名字；表上沒有就寫「喇叭 代號」。"""
    roles = [item.get("role") for item in _items(_child(document.get("channel_group"), "channels"))
             if item.get("speaker_id") == speaker_id]
    for code in (*roles, speaker_id):
        if isinstance(code, str) and code in SPEAKERS:
            return SPEAKERS[code]
    return f"喇叭 {speaker_id}"


def seat_name(document: Document, receiver_id: str) -> str:
    """座位顯示名：顯示名稱表有這個代號就用表上的名字；沒有的主位叫主位，其他寫「座位 代號」。"""
    if receiver_id in LISTENING_POINTS:
        return LISTENING_POINTS[receiver_id]
    points = _items(_child(document.get("receiver_set"), "points"))
    if any(item.get("receiver_id") == receiver_id and item.get("role") == "primary" for item in points):
        return "主位"
    return f"座位 {receiver_id}"


def _seat_at(document: Document, index: str) -> str:
    points = _items(_child(document.get("receiver_set"), "points"))
    if not index.isdigit():
        return f"座位 {index}"
    code = points[int(index)].get("receiver_id") if int(index) < len(points) else None
    return seat_name(document, code) if isinstance(code, str) else f"第 {int(index) + 1} 個座位"


def _join(name: str, tail: str) -> str:
    """中文接中文不空格，碰到英數字才空一格（主位座標、主位 x 座標、座位 sofa 座標）。"""
    edges = (name[-1:], tail[:1])
    return f"{name} {tail}" if any(edge.isascii() and edge.isalnum() for edge in edges) else f"{name}{tail}"


def _readable(path: str) -> str:
    return " › ".join(f"第 {int(part) + 1} 個" if part.isdigit() else PATH_WORDS.get(part, part)
                      for part in path.split("."))


def _material_path(rest: list[str], document: Document) -> str:
    """路徑有聯合分支時用該型別；缺分支則從原文件的材料或層取種類。"""
    kind = next((part for part in reversed(rest) if part in MATERIAL_MODELS), None)
    if kind is None:
        value: object = document.get("scene")
        for part in rest:
            if isinstance(value, dict):
                if part not in value:
                    break
                value = value[part]
            elif isinstance(value, (list, tuple)) and part.isdigit() and int(part) < len(value):
                value = value[int(part)]
            else:
                break
            # 種類代號不是字串（清單、字典）就不查名稱表：不能當鍵，查了會崩。
            if isinstance(value, dict) and isinstance(value.get("kind"), str) and value["kind"] in MATERIAL_MODELS:
                kind = cast(str, value["kind"])
    parts = []
    # 貼層背後的原牆（mounted_on_wall.wall）：先講是原本的牆，後面的第幾層數的是原牆自己的層，不是貼上去的層（丙丁 Fable M1）。
    behind = next((index + 2 for index, part in enumerate(rest[:-1]) if part == "mounted_on_wall" and rest[index + 1] == "wall"), 0)
    if behind:
        parts.append(ORIGINAL_WALL_WORD)
    if "points" in rest:
        tail = rest[rest.index("points") + 1:]
        if tail and tail[0].isdigit():
            parts.append(f"實測表第 {int(tail[0]) + 1} 列")
    if "base_assembly" in rest:
        parts.append(material_field_text("measured_impedance", "base_assembly").split("；", 1)[0])
    if "layers" in rest[behind:]:
        tail = rest[rest.index("layers", behind) + 1:]
        if tail and tail[0].isdigit():
            parts.append(f"第 {int(tail[0]) + 1} 層")
    leaf = rest[-1]
    if kind and leaf in MATERIAL_WORDS[kind]:
        parts.append(material_field_text(kind, leaf))
    elif leaf in MATERIAL_MODELS:
        parts.append(_enum_word(MATERIAL_WORDS[leaf]["kind"], leaf))
    elif leaf not in ("material", "layers") and not leaf.isdigit():
        parts.append(PATH_WORDS.get(leaf, leaf))
    return " › ".join(parts)


def _zone_word(document: Document, wall: str, index: str) -> str:
    """分區的牆要講是哪一區（#1083）：路徑只有第幾格，從原文件取那一區的代號；整面一區不加字。"""
    scene = document.get("scene")
    walls = scene.get("surface_zones_by_wall") if isinstance(scene, dict) else None
    zones = walls.get(wall) if isinstance(walls, dict) else None
    if not index.isdigit() or not isinstance(zones, list) or int(index) >= len(zones):
        return ""
    zone = zones[int(index)]
    if not isinstance(zone, dict) or zone.get("area") != "rectangle":
        return ""
    return f" › 分區 {zone.get('id') if isinstance(zone.get('id'), str) else int(index) + 1}"


def _scene_field(rest: list[str], document: Document) -> str | None:
    walls = draft_wall_words(document)
    if len(rest) >= 2 and rest[0] == "surface_zones_by_wall":
        wall = walls.get(rest[1], rest[1])
        tail = rest[2:]
        zone = _zone_word(document, rest[1], tail[0]) if tail else ""
        return f"{wall}材料構造{zone}" + (" › " + _material_path(rest, document) if tail else "")
    if len(rest) >= 3 and rest[:2] == ["plan", "corner_materials"]:
        # 切角房斜牆自己的材料：照結果頁施工清單的叫法（左後斜牆…），不寫英文鍵名（丙丁 Fable M1）。
        inside = _material_path(rest, document) if len(rest) > 3 else ""
        return f"{CORNER_WORDS.get(rest[2], rest[2])}材料構造" + (f" › {inside}" if inside else "")
    if len(rest) == 2 and rest[0] == "room_m":
        return ROOM_LENGTHS.get(rest[1], f"房間 › {rest[1]}")
    if len(rest) == 2 and rest[0] in WALL_FIELDS:
        return f"{walls.get(rest[1], f'{rest[1]} 牆')}{WALL_FIELDS[rest[0]]}"
    return None


def _known_prefixes(rest: list[str], codes: list[str]) -> list[tuple[str, list[str]]]:
    """路徑剩下的部分若以文件裡真的有的代號開頭（代號可含點），回每一種切法（代號, 後段）。"""
    joined = ".".join(rest)
    return [(code, joined[len(code) + 1:].split(".") if joined != code else [])
            for code in set(codes) if joined == code or joined.startswith(f"{code}.")]


def _tail_rank(tail: list[str], known: Callable[[str], bool]) -> int:
    """切法怎麼挑：後段是認得的欄位最先，後段空著其次，都不是最後；同一級再挑長的代號。
    代號跟欄位撞名時（喇叭 spk 與 spk.x，路徑 speakers.spk.x）才分得出是 spk 的 x 座標。"""
    return 0 if len(tail) == 1 and known(tail[0]) else 1 if not tail else 2


def _speaker_ids(document: Document) -> list[str]:
    speakers = document.get("speakers")
    return [code for code in speakers if isinstance(code, str)] if isinstance(speakers, dict) else []


def _seat_ids(document: Document) -> list[str]:
    return [code for item in _items(_child(document.get("receiver_set"), "points"))
            if isinstance(code := item.get("receiver_id"), str)]


def _speaker_field(document: Document, rest: list[str]) -> str | None:
    if not rest:
        return None
    speaker, tail = min(_known_prefixes(rest, _speaker_ids(document)),
                        key=lambda split: (_tail_rank(split[1], AXES.__contains__), -len(split[0])),
                        default=(rest[0], rest[1:]))
    name = speaker_name(document, speaker)
    if not tail:
        return name
    if len(tail) == 1:
        return f"{name} {tail[0]} 座標" if tail[0] in AXES else f"{name} › {tail[0]}"
    return None


def _seat_field(document: Document, rest: list[str]) -> str | None:
    if len(rest) < 2 or rest[0] != "points":
        return None
    seat, tail = _seat_at(document, rest[1]), rest[2:]
    if not tail:
        return seat
    if tail[0] == "position_m":
        axis = tail[1] if len(tail) == 2 else ""
        return _join(seat, f"{AXES[int(axis)]} 座標" if axis in ("0", "1", "2") else "座標")
    return _join(seat, SEAT_FIELDS[tail[0]]) if len(tail) == 1 and tail[0] in SEAT_FIELDS else None


def _pair_field(document: Document, rest: list[str]) -> str | None:
    """每一對喇叭與座位的問題：落在喇叭那邊的寫喇叭、座位那邊的寫座位，其他寫「喇叭 → 座位」。"""
    if len(rest) < 2:
        return None
    # 不用點切：代號可含點，pairs.spk.L.main 用點切會變成「喇叭 spk → 座位 L」；拿文件裡真的有的代號比對開頭。
    split = min(((speaker, seat, tail) for speaker, after in _known_prefixes(rest, _speaker_ids(document))
                 for seat, tail in _known_prefixes(after, _seat_ids(document))),
                key=lambda split: (_tail_rank(split[2][:1], _pair_side_field), -len(split[0]), -len(split[1])),
                default=(rest[0], rest[1], rest[2:]))
    speaker, seat = speaker_name(document, split[0]), seat_name(document, split[1])
    field = split[2][0] if split[2] else ""
    if field.startswith("source"):
        return speaker
    return seat if field == "receiver_m" else f"{speaker} → {seat}"


def _pair_side_field(field: str) -> bool:
    return field.startswith("source") or field == "receiver_m"


def _furniture_at(document: Document, index: int) -> Document:
    items = document.get("furniture")
    if isinstance(items, list) and 0 <= index < len(items) and isinstance(items[index], dict):
        return cast(Document, items[index])
    return {}


def _furniture_name(document: Document, index: int) -> str:
    item = _furniture_at(document, index)
    kind = item.get("kind")
    name = FURNITURE_KINDS.get(kind, "種類未明") if isinstance(kind, str) else "種類未明"
    identifier = item.get("furniture_id")
    identity = f"{name}，{identifier}" if isinstance(identifier, str) else name
    return f"第 {index + 1} 件家具（{identity}）"


def _furniture_fields(document: Document, *identifiers: str) -> tuple[str, ...]:
    items = document.get("furniture")
    names = tuple(_furniture_name(document, index) for index, item in enumerate(items)
                  if isinstance(item, dict) and item.get("furniture_id") in identifiers) if isinstance(items, list) else ()
    known = {item.get("furniture_id") for item in _items(items) if isinstance(item.get("furniture_id"), str)}
    return names + tuple(f"家具（{identifier}）" for identifier in identifiers if identifier not in known)


def _close_furniture_fields(match: re.Match[str], document: Document) -> tuple[str, ...]:
    # 代號本身可含「 與 」；每個分隔點都試，兩半都在文件裡才採用，否則維持原切法。
    known = {item.get("furniture_id") for item in _items(document.get("furniture"))
             if isinstance(item.get("furniture_id"), str)}
    identifiers = f"{match['first']} 與 {match['second']}"
    for separator in re.finditer(" 與 ", identifiers):
        first, second = identifiers[:separator.start()], identifiers[separator.end():]
        if first in known and second in known:
            return _furniture_fields(document, first, second)
    return _furniture_fields(document, match["first"], match["second"])


def _furniture_field(document: Document, rest: list[str]) -> str | None:
    if not rest or not rest[0].isdigit():
        return None
    index = int(rest[0])
    name = _furniture_name(document, index)
    branch = next((part for part in rest[1:] if part in PLACEMENT_BRANCHES), None)
    tail = [part for part in rest[1:] if part not in PLACEMENT_BRANCHES and part != "placement"]
    if not tail:
        return f"{name}・擺法" if "placement" in rest else name
    if tail[0] == "bottom_center_m":
        axis = tail[1] if len(tail) == 2 else ""
        label = f"底面中心 {AXES[int(axis)]}" if axis in ("0", "1", "2") else "底面中心"
    elif tail[0] == "yaw_deg" and (branch == "RoomPlacement" or
                                  (branch is None and _furniture_at(document, index).get("kind") == "ceiling_cloud")):
        label = FURNITURE_ROOM_ANGLE
    else:
        label = " › ".join(FURNITURE_PATH_WORDS.get(part, f"第 {int(part) + 1} 個" if part.isdigit() else part)
                           for part in tail)
    return f"{name}・{label}"


def _placement_branch_applies(path: str, document: Document) -> bool:
    parts = path.split(".")
    if len(parts) < 4 or parts[0] != "furniture" or not parts[1].isdigit() or parts[2] != "placement":
        return True
    kind = _furniture_at(document, int(parts[1])).get("kind")
    if not isinstance(kind, str) or kind not in FURNITURE_KINDS:
        return True
    wanted = "RoomPlacement" if kind == "ceiling_cloud" else "ListenerPlacement"
    return parts[3] not in PLACEMENT_BRANCHES or parts[3] == wanted


def field_name(path: str, document: object) -> str | None:
    """問題落在表單哪一格的中文名；整份方案的問題沒有對應的一格，回 None。"""
    if path in WHOLE_SCHEME:
        return None
    if path in NAMED_FIELDS:
        return NAMED_FIELDS[path]
    scheme = _as_document(document)
    head, *rest = path.split(".")
    found: str | None = None
    if head == "scene":
        found = _scene_field(rest, scheme)
    elif head == "speakers":
        found = _speaker_field(scheme, rest)
    elif head == "receiver_set":
        found = _seat_field(scheme, rest)
    elif head == "pairs":
        found = _pair_field(scheme, rest)
    elif head == "furniture":
        found = _furniture_field(scheme, rest)
    elif head == "channel_group":
        found = "聲道組"
    return found if found is not None else _readable(path)


@dataclass(frozen=True)
class Rule:
    """一種原文訊息：整句比對；message 寫白話，fields 有給就改寫落在哪幾格（原文點名的比路徑準）。"""

    pattern: re.Pattern[str]
    message: Callable[[re.Match[str]], str]
    fields: Callable[[re.Match[str], Document], tuple[str, ...]] | None = None


def _fixed(text: str) -> Callable[[re.Match[str]], str]:
    return lambda _match: text


def _quoted(text: str) -> list[str]:
    return re.findall(r"'([^']*)'", text)


# 喇叭類型與擺法的選項；desk、floor 這類字也出現在別的選項（家具種類），整組都是喇叭選項時才套喇叭的中文。
SPEAKER_SETUP_OPTIONS = frozenset({"bookshelf", "floorstanding", "stand", "desk", "floor"})


def _choices(match: re.Match[str]) -> str:
    values = _quoted(match["choices"])
    names = {**SOURCE_MODELS, **LOW_FREQUENCY_AXES, **FURNITURE_KINDS}
    if set(values) <= SPEAKER_SETUP_OPTIONS:
        names |= {value: SPEAKER_SETUP[value] for value in values}
    return "只能選" + "或".join(f"「{names.get(value, value)}」" for value in values)


def _height_message(match: re.Match[str]) -> str:
    # 喇叭名已在欄名；只在網頁重排公尺數字，驗證原文與技術明細完全不動。
    text = f"高度 {match['height']} m 跟擺法推出值不同：{match['reason']}"
    return re.sub(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?= m)",
                  lambda number: f"{float(number[0]):.12g}", text)


def _inside_fields(match: re.Match[str], document: Document) -> tuple[str, ...]:
    actor = (speaker_name(document, match["actor"]) if match["role"] == "喇叭"
             else seat_name(document, match["actor"]))
    return tuple(f"{actor} → {name}" for name in _furniture_fields(document, match["id"]))


def _rule(pattern: str, message: str | Callable[[re.Match[str]], str],
          fields: Callable[[re.Match[str], Document], tuple[str, ...]] | None = None) -> Rule:
    return Rule(re.compile(pattern, re.DOTALL), _fixed(message) if isinstance(message, str) else message,
                fields)


# 平面幾何牆代號（相對於方案前牆方向）對中文牆名：不改核心驗證原文（在計算指紋裡），只在網頁白話顯示時替換。
PLAN_WALL_WORDS: dict[str, str] = {
    "front": "前牆", "back": "後牆", "left": "左側牆", "right": "右側牆",
    "front_left": "前左角斜牆", "front_right": "前右角斜牆",
    "back_left": "後左角斜牆", "back_right": "後右角斜牆",
}


def _plan_wall_words(text: str) -> str:
    for code in sorted(PLAN_WALL_WORDS, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])",
                      lambda _match: PLAN_WALL_WORDS[code], text)
    return text


def corner_words(text: str) -> str:
    """一串斜牆角名代號（``front_left、back_right``）換成 03、04 的叫法（左前斜牆、右後斜牆）。"""
    for code in sorted(CORNER_WORDS, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", lambda _match: CORNER_WORDS[code], text)
    return text


def plain_plan_message(message: str) -> str:
    """把平面牆短於／斜牆材質等核心驗證句裡的英文牆代號換成中文牆名，其餘原樣。"""
    for pattern, formatter in (
        (r"房間平面有牆短於 (?P<min>\S+) m：(?P<listed>.+)",
         lambda m: f"房間平面有牆短於 {m['min']} m：{_plan_wall_words(m['listed'])}"),
        (r"牆太短（最短 (?P<min>\S+) m）：(?P<listed>.+)",
         lambda m: f"牆太短（最短 {m['min']} m）：{_plan_wall_words(m['listed'])}"),
        (r"這幾個角沒有切（或斜牆短於 (?P<min>\S+) m 當沒切），不能給斜牆材質：(?P<corners>.+)",
         lambda m: f"這幾個角沒有切（或斜牆短於 {m['min']} m 當沒切），不能給斜牆材質：{_plan_wall_words(m['corners'])}"),
        (r"側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：(?P<corners>.+)",
         lambda m: f"側牆分了區，那一側切出來的斜牆要自己給材質：{_plan_wall_words(m['corners'])}"),
        # 斜牆分區（#2026）那幾句照 03、04 的叫法（左前斜牆…），同下面 RULES 那幾條（#2063 R1 第 7 項）。
        (r"這幾面斜牆沒有真的切出來（沒切或斜邊短於最短牆長），不能分區（corner_zones）：(?P<corners>.+)",
         lambda m: f"這幾面斜牆沒有真的切出來（沒切或斜邊短於最短牆長），不能分區：{corner_words(m['corners'])}"),
        (r"斜牆不能同時給整面材質（corner_materials）與分區（corner_zones）：(?P<corners>.+)",
         lambda m: f"斜牆不能同時給整面材質又分區：{corner_words(m['corners'])}"),
        (r"斜牆 (?P<corner>front_left|front_right|back_left|back_right) ", lambda m: CORNER_WORDS[m["corner"]]),
    ):
        message = re.sub(pattern, formatter, message)
    return message


# 由上往下比，第一條對上的算數；「大於或等於」要排在「大於」前面。
RULES = (
    _rule(r"房間平面有牆短於 (?P<min>\S+) m：(?P<listed>.+)",
          lambda match: f"房間平面有牆短於 {match['min']} m：{_plan_wall_words(match['listed'])}"),
    _rule(r"牆太短（最短 (?P<min>\S+) m）：(?P<listed>.+)",
          lambda match: f"牆太短（最短 {match['min']} m）：{_plan_wall_words(match['listed'])}"),
    _rule(r"這幾個角沒有切（或斜牆短於 (?P<min>\S+) m 當沒切），不能給斜牆材質：(?P<corners>.+)",
          lambda match: f"這幾個角沒有切（或斜牆短於 {match['min']} m 當沒切），不能給斜牆材質：{_plan_wall_words(match['corners'])}"),
    _rule(r"側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：(?P<corners>.+)",
          lambda match: f"側牆分了區，那一側切出來的斜牆要自己給材質：{_plan_wall_words(match['corners'])}"),
    # 斜牆分區（#2026）的核心驗證句：角名代號換成 03、04 的叫法（左前斜牆…），英文欄名拿掉（#2063 R1 第 7 項）。
    _rule(r"這幾面斜牆沒有真的切出來（沒切或斜邊短於最短牆長），不能分區（corner_zones）：(?P<corners>.+)",
          lambda match: f"這幾面斜牆沒有真的切出來（沒切或斜邊短於最短牆長），不能分區：{corner_words(match['corners'])}"),
    _rule(r"(?:Value error, )?斜牆不能同時給整面材質（corner_materials）與分區（corner_zones）：(?P<corners>.+)",
          lambda match: f"斜牆不能同時給整面材質又分區：{corner_words(match['corners'])}"),
    _rule(r"(?:Value error, )?斜牆 (?P<corner>front_left|front_right|back_left|back_right) (?P<rest>.+)",
          lambda match: f"{CORNER_WORDS[match['corner']]}{match['rest']}"),
    _rule(r"家具 (?P<id>.+) 的材質 (?P<material>\S+) 不適用 (?P<kind>\S+)",
          lambda match: f"材質「{FURNITURE_MATERIALS.get(match['material'], match['material'])}」"
                        f"不適用「{FURNITURE_KINDS.get(match['kind'], match['kind'])}」"),
    _rule(r"家具材質必須是五種材質之一：.+",
          "家具材質必須是五種材質之一：" + "／".join(FURNITURE_MATERIALS.values())),
    _rule(r"furniture_id 不可為空白", "家具代號不可空白"),
    _rule(r"furniture_id 不可重複：(?P<id>.+)", "家具代號不可重複",
          lambda match, document: _furniture_fields(document, match["id"])),
    _rule(r"家具 (?P<id>.+)：(?P<reason>天雲必須用房間座標|沙發、座椅、茶几、書桌必須跟著主位)",
          lambda match: match["reason"]),
    _rule(r"家具 (?P<id>.+)：(?P<reason>貼地家具的底面必須在地板接觸界線內|懸空家具的底面必須高於地板並超過接觸界線)",
          lambda match: match["reason"], lambda match, document: _furniture_fields(document, match["id"])),
    _rule(r"家具 (?P<id>.+)：(?P<reason>.+)",
          lambda match: match["reason"].removeprefix("家具"),
          lambda match, document: _furniture_fields(document, match["id"])),
    _rule(r"家具 (?P<id>.+) 超出房間接觸界線", "超出房間接觸界線",
          lambda match, document: _furniture_fields(document, match["id"])),
    _rule(r"家具 (?P<first>.+) 與 (?P<second>.+) 的間隙必須超過接觸界線", "兩件家具的間隙必須超過接觸界線",
          _close_furniture_fields),
    _rule(r"(?P<role>座位|喇叭) (?P<actor>.+) 在家具 (?P<id>.+) 的內部超過接觸界線",
          "在家具內部超過接觸界線", _inside_fields),
    _rule(r"喇叭放桌面必須剛好一件茶几或書桌，現在有 (?P<n>\d+) 件",
          lambda match: f"喇叭放桌面必須剛好一件茶几或書桌，現在有 {match['n']} 件",
          lambda _match, _document: (SPEAKER_SETUP["speaker_setup"],)),
    # 欄名從原句的代號取，不從路徑切：代號可含點，pairs.left.side.a 用點切會變成座位 side。
    _rule(r"不符合擺位要求：喇叭 (?P<speaker>.+?) 到座位 (?P<seat>.+?) 的直達路徑被家具 (?P<ids>.+) 擋住",
          lambda match: f"不符合擺位要求：直達路徑被家具 {match['ids']} 擋住",
          lambda match, document: (f"{speaker_name(document, match['speaker'])} → {seat_name(document, match['seat'])}",)),
    # 欄名從原句的代號取，不從路徑切（代號可含點）；網頁數字用十二位有效數字。
    _rule(r"喇叭 (?P<id>.+) 的高度 (?P<height>\S+) m 跟擺法推出值不同：(?P<reason>.+)", _height_message,
          lambda match, document: (f"{speaker_name(document, match['id'])} z 座標",)),
    _rule(r"喇叭 (?P<id>.+) 必須在房間閉區間內", OUTSIDE_ROOM,
          lambda match, document: (speaker_name(document, match["id"]),)),
    _rule(r"座位 (?P<id>.+) 必須在房間閉區間內", OUTSIDE_ROOM,
          lambda match, document: (seat_name(document, match["id"]),)),
    _rule(r"source_model\.aim_m 必須在房間的閉區間內", OUTSIDE_ROOM),
    _rule(r"source_model\.aim_m 不可與 source_m 重合",
          "跟主位放在同一點（產品預設指向讓喇叭對準主位，兩者不能重合）"),
    _rule(r"scheme_id 與 purpose 不可為空白", "不可空白（這兩格至少有一格是空白）",
          lambda _match, _document: ("方案代號", "方案用途")),
    _rule(r"方案必須剛好兩個聲道角色與一個比較對", "方案要剛好兩個聲道，再加一組這兩個聲道之間的比較",
          lambda _match, _document: ("聲道組",)),
    _rule(r"方案必須有 left 與 right 兩個聲道角色", "方案必須有左、右兩個聲道",
          lambda _match, _document: ("聲道組",)),
    _rule(r"聲道組引用不存在的喇叭 (?P<id>.+)", lambda match: f"用到方案裡沒有的喇叭「{match['id']}」",
          lambda _match, _document: ("聲道組",)),
    _rule(r"未使用的喇叭 (?P<id>.+)", "這支喇叭沒有接到任何聲道",
          lambda match, document: (speaker_name(document, match["id"]),)),
    _rule(r"receiver_id 不可重複", "座位代號不可重複"),
    _rule(r"receiver_id 不可為空白", "座位代號不可空白"),
    _rule(r"接收點清單必須剛好有一個 primary", "要剛好一個主位"),
    _rule(r"接收點清單至少要有主位加一個 surrounding", "至少要有主位加一個周圍點"),
    _rule(r"surrounding 接收點必須帶相對主位方向", "周圍點要寫明它在主位的哪個方向"),
    _rule(r"方案各對報表的場景指紋不同",
          "每一組喇叭與座位拿到的房間設定對不上（程式內部的核對沒過，請告訴助理）"),
    _rule(r"必填", MISSING),
    _rule(r"Field required", "缺這一格"),
    _rule(r"Input should be a valid number.*", "要填數字"),
    _rule(r"Input should be a finite number", FINITE_NUMBER),
    _rule(r"Input should be a valid integer.*", "要填整數"),
    _rule(r"Input should be a valid string", "要填文字"),
    _rule(r"Input should be a valid boolean", "要填真假值"),
    _rule(r"Input should be a valid dictionary.*|Input should be an object", "格式不對：這裡要一組欄位"),
    _rule(r"Input should be a valid (?:list|tuple|array).*", "格式不對：這裡要一串數"),
    _rule(r"Input should be greater than or equal to (?P<n>\S+)", lambda match: f"不可小於 {match['n']}"),
    _rule(r"Input should be greater than (?P<n>\S+)", lambda match: f"要大於 {match['n']}"),
    _rule(r"Input should be less than or equal to (?P<n>\S+)", lambda match: f"不可大於 {match['n']}"),
    _rule(r"Input should be less than (?P<n>\S+)", lambda match: f"要小於 {match['n']}"),
    _rule(r"Input should be (?P<choices>'.*')", _choices),
    _rule(r"String should have at least 1 character", "不可空白"),
    _rule(r"Extra inputs are not permitted|Unexpected keyword argument", "多了不認識的欄位"),
    _rule(r"Tuple should have at most (?P<n>\d+) items? after validation, not (?P<m>\d+)",
          lambda match: f"最多 {match['n']} 個數，現在有 {match['m']} 個"),
    _rule(r"Tuple should have at least (?P<n>\d+) items? after validation, not (?P<m>\d+)",
          lambda match: f"至少要 {match['n']} 個數，現在有 {match['m']} 個"),
    _rule(r"\S+ 必須是有限正數", "要大於 0"),
    _rule(r"\S+ 必須是有限數字", FINITE_NUMBER),
    _rule(r"\S+ 必須是 JSON 物件", "格式不對：這裡要一組欄位"),
    _rule(r"\S+ 多了不認識的牆名 (?P<unknown>\[.*?\])；.*",
          lambda match: f"多了不認識的牆名 {'、'.join(_quoted(match['unknown']))}"
                        f"（只收{'、'.join(WALLS.values())}這六面）"),
    _rule(r"\S+ 多了不認識的鍵 (?P<unknown>\[.*?\])；這一格只收 (?P<allowed>\[.*?\])。.*",
          lambda match: f"多了不認識的欄位 {'、'.join(_quoted(match['unknown']))}"
                        f"（只收 {'、'.join(_quoted(match['allowed']))}）"),
    _rule(r"\S+ 必須是正實數阻抗；.*", "要大於 0（這一版只收一個正的實數阻抗）"),
    _rule(r"impedance_pa_s_per_m_by_wall\.\S+：.*",
          "固定阻抗欄只收正實數；隨頻率變的牆請填構造或實測阻抗表"),
    _rule(r"scattering_by_wall\.\S+：散射係數只收一個實數", "散射係數只收一個數"),
    _rule(r"\S+ 必須落在 \[0,1\]（散射係數）", "要在 0 到 1 之間"),
)


def plain_problem(problem: SchemeProblem, document: object) -> tuple[tuple[str, ...], str]:
    """一條問題的（落在哪幾格, 白話訊息）；原文沒有對上任何一條就照原文。"""
    scheme = _as_document(document)
    field = field_name(problem.path, scheme)
    for rule in RULES:
        match = rule.pattern.fullmatch(problem.message)
        if match:
            fields = rule.fields(match, scheme) if rule.fields else (field,) if field else ()
            return fields, rule.message(match)
    return ((field,) if field else ()), _plain_material_message(problem.message, draft_wall_words(scheme)) if "surface_zones_by_wall" in problem.path else problem.message


def plan_problems(problems: Sequence[SchemeProblem], document: object,
                  plan: dict[str, object]) -> list[dict[str, object]]:
    """驗證可能先停在出界；補列圖上已標紅的直達，保留原本所有拒收理由。"""
    paths = cast(list[dict[str, object]], plan.get("blocked_paths", []))
    blocked = tuple(SchemeProblem(
        f"pairs.{path['speaker_id']}.{path['receiver_id']}",
        f"不符合擺位要求：喇叭 {path['speaker_id']} 到座位 {path['receiver_id']} 的直達路徑被家具 "
        f"{'、'.join(cast(tuple[str, ...], path['furniture_ids']))} 擋住") for path in paths)
    return plain_problems(tuple(dict.fromkeys((*problems, *blocked))), document)


def plain_problems(problems: Sequence[SchemeProblem], document: object) -> list[dict[str, object]]:
    """給網頁的問題清單：直達被擋每對一行，其餘同一句合併欄名；原路徑與原文另外留著。

    每一條是 {text: 直接印的一行, message: 白話, fields: 表單中文欄名, paths: 原本的欄位路徑,
    details: 原本的「路徑：訊息」, short: 底列那一行的短句（見 :func:`_short_line`）}；頁面只印 text，技術細節要看時才用
    paths／details。只剩技術明細、畫面上沒有字的那一條（不適用的擺法分支）沒有 short。
    """
    scheme = _as_document(document)
    groups: dict[tuple[str, str], list[tuple[tuple[str, ...], SchemeProblem]]] = {}
    filtered: list[SchemeProblem] = []
    for problem in problems:
        if not _placement_branch_applies(problem.path, scheme):
            filtered.append(problem)
            continue
        fields, message = plain_problem(problem, scheme)
        # 直達被擋按每一對列出，不能把相同家具擋住的不同聆聽點合成一行。
        pair = problem.path if message.startswith("不符合擺位要求：直達路徑被家具 ") else ""
        groups.setdefault((message, pair), []).append((fields, problem))
    rows = [_merged(message, members) for (message, _), members in groups.items()]
    codes = _user_codes(scheme, problems)
    for row in rows:
        row["short"] = _short_line(cast(list[str], row["fields"]), message=cast(str, row["message"]), codes=codes)
    return _keep_filtered_details(rows, filtered)


def _keep_filtered_details(rows: list[dict[str, object]], filtered: list[SchemeProblem]) -> list[dict[str, object]]:
    if filtered and not rows:
        rows.append(_merged("", []))
    for problem in filtered:
        prefix = problem.path.split(".placement.", 1)[0] + "."
        row = next((row for row in rows if any(path.startswith(prefix)
                   for path in cast(list[str], row["paths"]))), rows[0])
        for key, value in (("paths", problem.path), ("details", str(problem))):
            values = cast(list[str], row[key])
            if value not in values:
                values.append(value)
    return rows


def _merged(message: str, members: list[tuple[tuple[str, ...], SchemeProblem]]) -> dict[str, object]:
    named = [field for fields, _ in members for field in fields]
    # 整份方案的問題跟有欄名的同一句合併：補寫「整份方案」，不讓它在那一行裡消失。
    if named and any(not fields for fields, _ in members):
        named.append(WHOLE_SCHEME_LABEL)
    fields = list(dict.fromkeys(named))
    return {"text": f"{'、'.join(fields)}：{message}" if fields else message, "message": message,
            "fields": fields, "paths": list(dict.fromkeys(problem.path for _, problem in members)),
            "details": list(dict.fromkeys(str(problem) for _, problem in members))}


# 底列那一行的短句（problems 每條的 short，check_state.js 照印、不再自己切；審查 #1459 第 5 條複查）：第一個「；」之前那一截、
# 拿掉句尾的括號說明；欄名裡「；」後面是填法說明（「量測頻率，Hz；有限正數…」），切在那裡、後面的欄名與白話不寫。
# 切點只認伺服器自己寫的字：使用者給的字（方案裡的代號、名字、鍵，問題路徑的每一段）可以有「；」與括號，先遮成不切的字才找切點，
# 等於在代入代號之前就切好（「直達路徑被家具 桌；左 擋住」不切成「…家具 桌」，「座位 側；後」不切成「座位 側」）。
CUT_MARKS = ("；", "（", "）")
OPAQUE = "￼"  # 遮代號用的字（物件替代字元）：不是切點，伺服器寫的字裡也沒有它
TAIL_NOTE = re.compile(r"（[^（）]*）$")


def _user_words(value: object) -> list[str]:
    """方案裡使用者給的每一個字串（鍵與值，逐層）。"""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [word for key, item in value.items() for word in (*_user_words(key), *_user_words(item))]
    if isinstance(value, (list, tuple)):
        return [word for item in value for word in _user_words(item)]
    return []


def _user_codes(document: Document, problems: Sequence[SchemeProblem]) -> frozenset[str]:
    """要遮的那幾個：使用者給的字與路徑每一段裡，帶「；」或括號的（不帶的遮不遮都不影響切點，不遮）。"""
    words = (*_user_words(document), *(part for problem in problems for part in problem.path.split(".")))
    return frozenset(word for word in words if any(mark in word for mark in CUT_MARKS))


def _opaque(text: str, codes: frozenset[str]) -> str:
    """一樣長的一份：代號佔的字換成 OPAQUE；切點在這一份上找，位置照搬回原字串。"""
    masked = list(text)
    for code in codes:
        start = text.find(code)
        while start >= 0:
            masked[start:start + len(code)] = [OPAQUE] * len(code)
            start = text.find(code, start + 1)
    return "".join(masked)


def _drop_tail_note(text: str, codes: frozenset[str]) -> str:
    found = TAIL_NOTE.search(_opaque(text, codes))
    return text[:found.start()] if found else text


def _short_line(fields: list[str], *, message: str, codes: frozenset[str]) -> str:
    """一條問題的短句；欄名之間、欄名接白話的寫法跟 text 一樣（「、」「：」）。"""
    names: list[str] = []
    for field in fields:
        # 欄名只看第一個括號之前的「；」（括號裡是家具的種類與代號）。
        hint = _opaque(field, codes).split("（", 1)[0].find("；")
        if hint >= 0:
            return _drop_tail_note("、".join([*names, field[:hint]]), codes)
        names.append(field)
    cut = _opaque(message, codes).find("；")
    words = _drop_tail_note(message[:cut] if cut >= 0 else message, codes)
    return (f"{'、'.join(names)}：" if names else "") + words


_RANGE_NUMBER = r"\d+(?:\.\d+)?(?:e[+-]?\d+)?"
_RANGE_CM = re.compile(rf"({_RANGE_NUMBER}(?:[～、]{_RANGE_NUMBER})*) cm\b")


def range_problem_mm(problem: str) -> str:
    """引擎的範圍拒絕句只在網頁改單位，含列舉的產品厚度與上下限。"""
    def in_mm(match: re.Match[str]) -> str:
        numbers = re.sub(_RANGE_NUMBER, lambda number: format(Decimal(number[0]).scaleb(1).normalize(), "f"), match[1])
        return f"{numbers} mm"

    return _RANGE_CM.sub(in_mm, problem)
