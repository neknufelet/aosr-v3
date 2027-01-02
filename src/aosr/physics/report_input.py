"""三路接合報表的輸入那一半（#2000 從 :mod:`aosr.physics.report_io` 搬出，那一支照舊轉出每一個同名符號）。

這裡放輸入 JSON 的欄位形狀與驗證規則（:class:`ReportInput`）、跨報表共用的場景指紋、讀檔入口，以及攤成求解輸入的
:func:`solver_inputs`（固定阻抗材料唯一的出生地）。欄位、說明與驗證一字未改，只是換了住處。

**為什麼分開住。** 低頻有限元素分片只吃輸入：輸出那一半帶著路徑表欄位（``report_path_output``）與鏡像路徑
（``room_paths``）。兩半住一支時，有限元素分片身分 ``fem-v1`` 的閉包會把路徑表與幾何反射一族一起收進去，
只改路徑表也讓已存的低頻分片作廢。四件事的詞彙與界限照舊住 :mod:`aosr.physics.report_facts`。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Final, NamedTuple, Self

from pydantic import (
    WithJsonSchema,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    ModelWrapValidatorHandler,
    field_validator,
    model_validator,
)

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults, curve_within_allowed_range
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.geometry.report_furniture import AbsoluteFurniture, normalized_furniture
from aosr.geometry.report_plan import RoomPlan, effective_plan, plan_input_text, plan_limits, plan_zone_text, room_dimension_text
from aosr.physics.reflection_orders import SUPPORTED_MAX_ORDER, SUPPORTED_MIN_ORDER
from aosr.geometry.report_facts import (
    FactsModel as _FactsModel, coordinate_object_facts, NO_BASIS_TEXT, NOT_MEASURED, POSITIVE_EXCLUSIVE_MINIMUM, facts,
    positive_facts, surface_zone_facts, wall_object_facts,
)
from aosr.physics.report_facts import ORDER_K
from aosr.geometry.report_source import (
    AnalyticAxisymmetricInput,
    SourceModelInput,
    SourceModelSpec,
    source_model_spec,
)
from aosr.geometry.report_surfaces import (
    RectangleZone, WallScattering, ZonesByWall, exclusive_wall_schema, normalized_surfaces, validate_surface_partition,
    wall_scattering, whole_wall_materials,
)
from aosr.geometry.report_validation import (
    FieldValueError, _checked_number, _number_is_finite,
    _table_of, _directivity_of, wall_numbers, _rejected,
)


# 房與座標那幾格的鍵名：驗證器與匯出的格式檔都讀這兩份，不各寫一次。
ROOM_LENGTHS: Final[tuple[str, ...]] = ("Lx", "Ly", "Lz")
POINT_COORDINATES: Final[tuple[str, ...]] = ("x", "y", "z")


class ReportInput(_FactsModel):
    """三路接合報表輸入 JSON 的迷你契約（房、聲源模型與座標、接收點、介質、六面材料）。

    驗證規則照命令列原本那一套：六個牆名固定、數字要有限、阻抗為正、散射落在 ``[0,1]``；
    新舊欄位恰好給一個：舊六個固定阻抗永遠照收，新表面分區每面只收整面一區或完整矩形分區、
    材料為構造或固定阻抗；實測阻抗表尚未拍板，全固定新寫法正規化成舊寫法。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, json_schema_extra=exclusive_wall_schema)

    @model_validator(mode="wrap")
    @classmethod
    def _normalized_surfaces(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        result = handler(normalized_surfaces(value, json_shape=True))
        validate_surface_partition(result.room_m, result.surface_zones_by_wall)
        return result

    room_m: Annotated[
        Room,
        WithJsonSchema(
            coordinate_object_facts(
                "長度", "m", "房間角落為原點", names=ROOM_LENGTHS, positive=True
            )
        ),
    ] = Field(description="鞋盒房間三軸長度（公尺），上下限含端點")
    source_m: Annotated[
        Point,
        WithJsonSchema(
            coordinate_object_facts(
                "長度", "m", "房間角落為原點", names=POINT_COORDINATES, positive=False
            )
        ),
    ] = Field(description="點聲源座標（公尺）")
    source_model: SourceModelInput = Field(
        description="必填聲源模型；解析近似的可調界限由呼叫端給的指向性登記簿驗證",
        json_schema_extra=facts("聲源模型", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )
    receiver_m: Annotated[
        Point,
        WithJsonSchema(
            coordinate_object_facts(
                "長度", "m", "房間角落為原點", names=POINT_COORDINATES, positive=False
            )
        ),
    ] = Field(description="接收點座標（公尺）")
    sound_speed_m_s: float = Field(
        description="聲速（公尺／秒），必須大於零",
        json_schema_extra=positive_facts(
            "聲速", "m/s", "絕對值（帕·秒／公尺那條阻抗換算用）"
        ),
    )
    density_kg_m3: float = Field(
        description="空氣密度（公斤／立方公尺），必須大於零",
        json_schema_extra=positive_facts("密度", "kg/m^3", "絕對值（與聲速相乘得 ρc）"),
    )
    impedance_pa_s_per_m_by_wall: dict[str, float] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="六面牆各一個與頻率無關的正實數阻抗（帕·秒／公尺）；六個牆名都必填",
        json_schema_extra=wall_object_facts(
            "表面阻抗", "Pa*s/m", "絕對值（不是無因次）", allow_zero=False
        ),
    )
    surface_zones_by_wall: ZonesByWall | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="六面表面分區清單；新舊恰好一個，每面整面一區或完整矩形分區，構造或固定阻抗；實測阻抗表不收",
        json_schema_extra=surface_zone_facts(),
    )
    scattering_by_wall: dict[str, float] | None = Field(
        default=None,
        description="六面牆各一個落在 [0,1] 的散射係數；整格可省略，給了就六個牆名都必填",
        json_schema_extra=wall_object_facts(
            "散射係數", "1", "相對於入射功率的比例（0 到 1）", allow_zero=True
        ),
    )
    reflection_order_k: int = Field(
        default=REFLECTION_ORDER_K,
        ge=SUPPORTED_MIN_ORDER,
        le=SUPPORTED_MAX_ORDER,
        description=(
            "幾何路與晚期混響的交接階數 K：K 階以內的鏡面留在鏡像法，散射掉的那一份與 K "
            "階以上交給晚期混響。整格可省略，省略時用產品設定 REFLECTION_ORDER_K"
        ),
        json_schema_extra=facts("反射階數", "1", ORDER_K, NOT_MEASURED),
    )
    low_frequency_axis: LowFrequencyAxis = Field(
        default=LowFrequencyAxis.SEARCH,
        description="低頻報表軸；search_octave_24 為舊搜尋軸（每八度 24 點，單方案省略時的預設），search_octave_48 為正式擺位搜尋軸（每八度 48 點），verification_linear_1hz 為驗證軸（20–300 Hz 每 1 Hz）",
        json_schema_extra=facts("頻率軸身分", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )
    furniture: tuple[AbsoluteFurniture, ...] | None = Field(
        default=None, description="共用場景的絕對家具清單；不含主位從屬關係，空清單等同省略",
        json_schema_extra=facts("家具清單", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )

    plan: RoomPlan | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="非長方形房間的平面（票 #1403）：room_m 是外框，平面說前牆是哪一面、每面牆怎麼推；省略就是長方體",
        json_schema_extra=facts("房間平面", "m", "外框角落為原點，從外框往內量", NOT_MEASURED),
    )

    @field_validator("furniture")
    @classmethod
    def _normalized_furniture(cls, value: tuple[AbsoluteFurniture, ...] | None) -> tuple[AbsoluteFurniture, ...] | None:
        return normalized_furniture(value)

    @field_validator("source_model")
    @classmethod
    def _source_model_supported(cls, value: object, info: ValidationInfo) -> object:
        # 收不收只看能力表 source_directivity 那一節裡這個種類自己那一列：標 unsupported 就拒收、
        # 訊息帶那一列的 note；表上沒有這一列也拒收。能力表是唯一的開關，
        # 可調參數界線則由同一次輸入脈絡內的指向性登記簿驗。
        if isinstance(value, AnalyticAxisymmetricInput):
            rows = [item for item in _table_of(info).for_entry("source_directivity").capability
                    if item.materials == value.kind.value]
            if not rows:
                raise ValueError(f"source_model {value.kind.value} 不在能力表 source_directivity 入口裡")
            for item in rows:
                if item.status == "unsupported":
                    raise ValueError(f"source_model {value.kind.value} 不支援：{item.note}")
            try:
                curve_within_allowed_range(value.parameters.to_curve(), _directivity_of(info).allowed_range)
            except ValueError as exc:
                raise ValueError(f"source_model.parameters.{exc}") from exc
        return value

    @field_validator("room_m", "source_m", "receiver_m", mode="before")
    @classmethod
    def _objects_need_a_json_object(cls, value: object, info: object) -> object:
        """點與房只收 JSON 物件；訊息跟原本一樣指名是哪一格。

        ``Room``／``Point`` 是普通凍結 dataclass，Pydantic 會把 ``True`` 靜靜轉成 1.0，
        所以座標那一層要在這裡自己驗：布林不算數字、非有限值不收。
        """
        where = str(getattr(info, "field_name", "?"))
        if not isinstance(value, dict):
            raise ValueError(f"{where} 必須是 JSON 物件")
        coordinates = ROOM_LENGTHS if where == "room_m" else POINT_COORDINATES
        unknown = sorted(str(key) for key in value if str(key) not in coordinates)
        if unknown:
            raise ValueError(
                f"{where} 多了不認識的鍵 {unknown}；這一格只收 {list(coordinates)}。"
                "多打的那一個會被靜靜忽略，改的人會以為改生效了，所以這裡直接擋"
            )
        for coordinate in coordinates:
            if coordinate in value:
                _checked_number(value[coordinate], f"{where}.{coordinate}")
        return value

    @field_validator("sound_speed_m_s", "density_kg_m3", mode="before")
    @classmethod
    def _scalars_need_a_finite_number(cls, value: object, info: object) -> object:
        """聲速與密度要有限數字；布林不算數字。"""
        return _checked_number(value, str(getattr(info, "field_name", "?")))

    @field_validator("impedance_pa_s_per_m_by_wall", mode="before")
    @classmethod
    def _impedance_cells(cls, value: object, info: ValidationInfo) -> object:
        """阻抗六面：物件、六個固定牆名、複數或逐頻形式當場拒收。"""
        if value is None:
            return None
        return wall_numbers(
            value,
            where="impedance_pa_s_per_m_by_wall",
            allow_zero=False,
            table=_table_of(info),
        )

    @field_validator("scattering_by_wall", mode="before")
    @classmethod
    def _scattering_cells(cls, value: object, info: ValidationInfo) -> object:
        """散射係數是另一種材料形式：逐面一個落在 [0,1] 的係數，可以等於 0。"""
        if value is None:
            return None
        return wall_numbers(
            value,
            where="scattering_by_wall",
            allow_zero=True,
            table=_table_of(info),
        )

    @model_validator(mode="after")
    def _medium_must_be_physical(self) -> Self:
        """聲速與密度都必須是有限正數。"""
        for where, value in (
            ("sound_speed_m_s", self.sound_speed_m_s),
            ("density_kg_m3", self.density_kg_m3),
        ):
            if value <= POSITIVE_EXCLUSIVE_MINIMUM:
                raise FieldValueError(where, f"{where} 必須是有限正數")
        return self

    @model_validator(mode="after")
    def _room_must_be_a_box(self) -> Self:
        """房的三軸長都必須是有限正數。"""
        for name, length in (
            ("Lx", self.room_m.Lx),
            ("Ly", self.room_m.Ly),
            ("Lz", self.room_m.Lz),
        ):
            if not _number_is_finite(length) or length <= POSITIVE_EXCLUSIVE_MINIMUM:
                raise FieldValueError(f"room_m.{name}", f"room_m.{name} 必須是有限正數")
        dimensions = room_dimension_text(self.room_m)
        if dimensions is not None:
            raise FieldValueError("room_m", dimensions)
        return self

    @model_validator(mode="after")
    def _plan_walls_long_enough(self) -> Self:
        """平面每面牆都要夠長；牆面上的矩形分區照外框那一面的座標切（第四刀 d），規則見 :func:`plan_zone_text`。

        沒有側牆內推、沒有任何一面斜牆真的被切且帶了 ``corner_materials`` 時當成沒有平面（全零平面帶預選斜牆照長方形算）；
        沒帶 ``corner_materials`` 的全零平面照舊走平面那一路；其餘只留切到的角的 ``corner_materials``，沒切的角一律略過。"""
        if self.plan is None:
            return self
        short = plan_input_text(self.plan, self.room_m) or plan_zone_text(
            self.plan, self.room_m, self.surface_zones_by_wall)
        if short is not None:
            raise FieldValueError("plan", short)
        normalized = effective_plan(self.plan, self.room_m)
        if normalized != self.plan:
            object.__setattr__(self, "plan", normalized)
        return self

    @model_validator(mode="after")
    def _analytic_aim_is_inside_room_and_not_source(self) -> Self:
        if not isinstance(self.source_model, AnalyticAxisymmetricInput):
            return self
        aim = self.source_model.aim_m.as_tuple()
        lengths = (self.room_m.Lx, self.room_m.Ly, self.room_m.Lz)
        if any(not 0.0 <= coordinate <= length for coordinate, length in zip(aim, lengths, strict=True)):
            raise FieldValueError("source_model.aim_m", "source_model.aim_m 必須在房間的閉區間內")
        if self.source_model.aim_m == self.source_m:
            raise FieldValueError("source_model.aim_m", "source_model.aim_m 不可與 source_m 重合",
                                  pair_specific=True)
        return self

    @model_validator(mode="after")
    def _source_and_receiver_are_inside_room(self) -> Self:
        """報表入口拒收房外與平面外的聲源、接收點，錯誤保留座標欄位身分。

        聲源與接收點重合不在這裡擋：畫面刻意讓喇叭疊在周圍座位上照畫、標出重疊（test_gui_browser
        的 plan_collision 那題），入口一擋就整張圖畫不出來；要不要擋、畫面怎麼講，另開票定（#1468 六戊）。"""
        lengths = (self.room_m.Lx, self.room_m.Ly, self.room_m.Lz)
        for field, point in (("source_m", self.source_m), ("receiver_m", self.receiver_m)):
            if any(not 0.0 <= coordinate <= length
                   for coordinate, length in zip(point.as_tuple(), lengths, strict=True)):
                raise FieldValueError(field, f"{field} 必須在房間的閉區間內", pair_specific=True)
            if self.plan is not None:
                limits = plan_limits()
                xy = self.plan.frame(self.room_m).to_plan((point.x, point.y))
                if self.plan.plan_walls(self.room_m).inside_distance(xy, limits) < -limits.tolerance_m:
                    raise FieldValueError(field, f"{field} 必須在房間平面內", pair_specific=True)
        return self


# 報表輸入的每一格只准屬於下面兩張清單之一；考卷守「兩張加起來等於全部欄位」，
# 所以替 ``ReportInput`` 新增一格的人一定得回答：它是整個場景共用的，還是每一份報表自己的。
SCENE_FINGERPRINT_FIELDS: Final[tuple[str, ...]] = (
    "room_m",
    "source_model",
    "sound_speed_m_s",
    "density_kg_m3",
    "impedance_pa_s_per_m_by_wall",
    "surface_zones_by_wall",
    "scattering_by_wall",
    "reflection_order_k",
    "low_frequency_axis",
    "furniture",
    "plan",
)


def scene_fingerprint(inputs: ReportInput) -> str:
    """回傳跨報表共用場景輸入的 SHA-256 十六進位指紋。

    空的牆面欄位在模型輸出時省略；全固定新寫法正規化為舊阻抗，既有指紋不變。
    納入 ``room_m``、``sound_speed_m_s``、``density_kg_m3``、
    ``impedance_pa_s_per_m_by_wall`` 或 ``surface_zones_by_wall``、``scattering_by_wall`` 與
    ``reflection_order_k``；也就是 :class:`ReportInput` 除座標外的每一格。
    ``low_frequency_axis`` 也納入；省略與明寫搜尋軸經模型預設值正規化後同指紋。
    ``source_model`` 整格也納入：模型種類、解析參數與共同對準點都是場景身分。
    不納入 ``source_m`` 與 ``receiver_m``：同一候選的各份報表可有不同聲源／接收點，
    兩座標由 :class:`SceneSection` 逐份另帶，不能拆散共享場景的身分。
    ``furniture``（換算後的絕對家具清單）也納入；沒有家具時只拿掉這一個鍵、其他欄位的
    ``null`` 照舊，所以沒有家具的場景指紋跟加家具以前逐位相同（#559 第四支）。
    ``plan``（非長方形房間的平面）同理：長方體拿掉這一個鍵，指紋跟加平面以前逐位相同；外框一樣、平面不同的
    兩間房指紋不同（#1403）。
    """
    shared = inputs.model_dump(mode="json", include=set(SCENE_FINGERPRINT_FIELDS))
    if inputs.scattering_by_wall is not None and all(
        value == MATERIAL_SCATTERING_DEFAULT_S for value in inputs.scattering_by_wall.values()
    ):
        shared["scattering_by_wall"] = None
    if inputs.furniture is None:
        shared.pop("furniture", None)
    if inputs.plan is None:
        shared.pop("plan", None)
    canonical = json.dumps(
        shared, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()



def load_input_document(
    document: object, table: CapabilityTable, directivity: DirectivityDefaults,
) -> ReportInput:
    """把一份已經讀進來的 JSON 文件驗成 :class:`ReportInput`。

    能力表由呼叫端必給：拒收訊息的那一句 hint 要跟命令列 ``--capabilities`` 指定的
    **同一張**表算，這裡不再自己去載第二張（同一句話不准有兩個來源）。
    """
    context = {"table": table, "directivity": directivity}
    try:
        return ReportInput.model_validate(document, context=context)
    except ValidationError as exc:
        raise _rejected(exc) from exc


def load_input(path: Path, table: CapabilityTable, directivity: DirectivityDefaults) -> ReportInput:
    """從路徑讀一份輸入 JSON 並驗成 :class:`ReportInput`；能力表由呼叫端必給。"""
    with path.open(encoding="utf-8") as handle:
        loaded: object = json.load(handle)
    return load_input_document(loaded, table, directivity)


class SolverInputs(NamedTuple):
    """已驗輸入與六面材料；所有物理下游共用這份材料。"""

    room: Room
    source: Point
    source_model: SourceModelSpec
    receiver: Point
    sound_speed_m_s: float
    density_kg_m3: float
    impedance_by_wall: dict[Wall, float] | None
    scattering_by_wall: dict[Wall, WallScattering] | None
    reflection_order_k: int
    low_frequency_axis: LowFrequencyAxis
    materials_by_wall: dict[Wall, SurfaceMaterial]
    furniture: tuple[AbsoluteFurniture, ...] | None = None
    surface_zones_by_wall: ZonesByWall | None = None


def solver_inputs(inputs: ReportInput) -> SolverInputs:
    """把 :class:`ReportInput` 攤成求解輸入，在此唯一建立固定阻抗材料；構造直接帶出已驗物件。

    牆名那兩格在這裡翻成 :class:`~aosr.geometry.shoebox.Wall`；散射那一格同時併進整面分區材料自己帶的散射係數
    （:func:`~aosr.geometry.report_surfaces.wall_scattering`，#1400），兩邊都沒有就照舊是 None。
    （``three_lane_report._wall_impedances`` 收的是 ``Mapping[Wall, …]``）。
    ``reflection_order_k`` 原樣帶過去：輸入檔沒給那一格時模型本來就填了產品設定
    ``REFLECTION_ORDER_K``，所以這裡不必再判一次「有沒有給」。
    ``low_frequency_axis`` 同理原樣帶過去（#435）：漏帶的話，從這裡算的報表會悄悄落回搜尋軸。
    ``furniture`` 原樣帶出；家具接觸界線由各報表入口另讀並明給物理核心。
    方案、搜尋與物理命令列各自守其入口的家具範圍。
    """
    zones, fixed = inputs.surface_zones_by_wall, inputs.impedance_pa_s_per_m_by_wall
    merged_scattering = wall_scattering(inputs.scattering_by_wall, zones)
    rectangles = zones is not None and any(isinstance(cell, RectangleZone) for cells in zones.values() for cell in cells)
    if rectangles:
        materials = {}
    elif zones is not None:
        by_name = whole_wall_materials(zones)
        materials = {wall: by_name[wall.wall_name()] for wall in Wall.all()}
    else:
        assert fixed is not None
        materials = {wall: ConstantImpedance(impedance_pa_s_m=fixed[wall.wall_name()]) for wall in Wall.all()}
    return SolverInputs(
        room=inputs.room_m,
        source=inputs.source_m,
        source_model=source_model_spec(inputs.source_model),
        receiver=inputs.receiver_m,
        sound_speed_m_s=inputs.sound_speed_m_s,
        density_kg_m3=inputs.density_kg_m3,
        impedance_by_wall=None if inputs.impedance_pa_s_per_m_by_wall is None else {
            wall: inputs.impedance_pa_s_per_m_by_wall[wall.wall_name()]
            for wall in Wall.all()
        },
        scattering_by_wall=None if merged_scattering is None else {
            Wall.from_name(name): value for name, value in merged_scattering.items()},
        reflection_order_k=inputs.reflection_order_k,
        low_frequency_axis=inputs.low_frequency_axis,
        materials_by_wall=materials,
        furniture=inputs.furniture,
        surface_zones_by_wall=zones if rectangles else None,
    )
