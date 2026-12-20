"""三路接合報表的最小輸入／輸出契約（票 #316）：欄位形狀與每一欄的四件事。

**為什麼住物理層。** 輸入那一半要用 :mod:`aosr.geometry.shoebox` 的 ``Room``／``Point``／``Wall``
把 JSON 收成求解層吃得下的形狀，而 ``config`` 那一層在 ``geometry`` 下面、拿不到它們
（規矩卡 ``layers-import-downward-only``）。

**每一欄記四件事。** 報表今天是一堆沒有單位標記的浮點數：能量是相對量還是絕對量、時間的
單位、這個指標這一跑算不算得出來，只有讀過程式與決策紙的人知道。這一份契約把四件事寫進
``Field(json_schema_extra=...)``，於是 ``model_json_schema()`` 匯出的正式 schema 檔也帶著它們，
而 :func:`quantity_table` 另外回一份「欄名 → 四件事」的對照表給人與考卷用：

* ``quantity`` 物理量（能量／時間／頻率／權重／計數／狀態／欄名）
* ``unit`` 單位（``1``＝無因次、``Hz``、``s``、``m``、``m/s``、``kg/m^3``、``Pa*s/m``、``m^3``）
* ``reference`` 參考基準（相對於什麼，或「絕對值」；**不是**單位。字串欄、計數欄、欄名欄
  與能力表上宣告的頻率範圍走同一族寫法「沒有基準（只是⋯⋯，不是量測值）」，中間那一段各自
  說自己是哪一種——四個字面在 ``NO_BASIS_TEXT``／``NO_BASIS_COUNT``／``NO_BASIS_NAMES``／
  ``NO_BASIS_RANGE``，這裡不抄全文。每一條回得到程式或決策紙）
* ``validity`` 有效狀態。**只有真的「估出來的數值欄」才寫「可估」**；不是數值的那些格子
  （文字、狀態旗標、計數、收據、欄名、以及 ``scene``／``capability``／``top``／``bands``／``points``
  這種本身不是量測值的容器欄）各自寫實話「不是估出來的量測值」。三族「空」另外分開寫：
  ``fem_energy`` 空＝這一帶沒有有限元素頻點，不必帶原因；``t20_s``／``t30_s`` 空＝值算不出來，
  必須帶原因；聲源軸線與離軸角空＝全向聲源沒有軸線，不必帶原因。說明與 validity 寫在同一句裡，不讓兩處各說各話）

**四件事的詞彙與界限住 :mod:`aosr.physics.report_facts`**（搬出去的直接原因是這一支頂到
寫法警衛的行數上限；分工是那一支放詞彙與界限、這一支放欄位形狀與驗證規則）（每一條的出處、界限常數
與寫進 schema 的小工具都在那一支；這裡只放欄位形狀與驗證規則）。

**輸入那一半住 :mod:`aosr.physics.report_input`**（#2000）：``ReportInput``、場景指紋、讀檔與 ``solver_inputs``
一字未改搬過去，這一支照舊轉出同名；低頻有限元素分片只匯入那一支，路徑表與幾何反射改了不會換它的身分。
"""

from __future__ import annotations


import json
import re
from pathlib import Path
from typing import Annotated, Final, Self

from aosr.materials.construction_models import ConstructionNote

from pydantic import (
    WithJsonSchema,
    Field,
    model_validator,
)
from pydantic.config import JsonDict

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import ZONE_ID_CHARS, ZONE_SEPARATOR
from aosr.geometry.shoebox import Point, Wall
from aosr.physics.report_measured import MeasuredSeam
from aosr.physics.report_furniture import AbsoluteFurniture
from aosr.physics.room_paths import SUPPORTED_MAX_ORDER, SUPPORTED_MIN_ORDER
from aosr.physics.report_path_output import (
    PathFurnitureMaterial as PathFurnitureMaterial,
    PathDirectionAngles as PathDirectionAngles,
    PathRow as PathRow,
    PathTableSection as PathTableSection,
)
from aosr.physics.report_facts import (
    FactsModel as _FactsModel,
    EMPTY_UNLESS,
    coordinate_object_facts,
    EMPTY_WHEN,
    F_S_REFERENCE,
    FEM,
    FRACTION,
    INTERFERENCE,
    LATE,
    MIXED,
    MIXED_TOTAL,
    ORDER_K,
    REFLECTED,
    NO_BASIS_COUNT,
    NO_BASIS_NAMES,
    NO_BASIS_RANGE,
    NO_BASIS_TEXT,
    NOT_MEASURED,
    RELATIVE,
    FieldFacts,
    facts,
)
from aosr.physics.report_source import (
    SourceCurveParameters,
    SourceModelSection,
)
from aosr.physics.source_directivity import speaker_axis
from aosr.physics.report_validation import (
    _reason_or_value,
)


# 輸入那一半住 :mod:`aosr.physics.report_input`（#2000）；這裡轉出同名，呼叫端與 schema 產生器照舊從這一支取。
from aosr.physics.report_input import (
    POINT_COORDINATES as POINT_COORDINATES,
    ROOM_LENGTHS as ROOM_LENGTHS,
    SCENE_FINGERPRINT_FIELDS as SCENE_FINGERPRINT_FIELDS,
    ReportInput as ReportInput,
    SolverInputs as SolverInputs,
    load_input as load_input,
    load_input_document as load_input_document,
    scene_fingerprint as scene_fingerprint,
    solver_inputs as solver_inputs,
)


class SceneSection(_FactsModel):
    """共享場景指紋、聲源模型，以及這一份報表自己的聲源與接收點座標。"""

    scene_fingerprint: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
        description="排除聲源與接收點座標後，共享場景輸入的 SHA-256 十六進位指紋",
        json_schema_extra=facts("場景指紋", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )
    source_m: Annotated[
        Point,
        WithJsonSchema(
            coordinate_object_facts(
                "長度", "m", "房間角落為原點", names=POINT_COORDINATES, positive=False
            )
        ),
    ] = Field(description="這一份報表的點聲源座標（公尺）")
    source_model: SourceModelSection = Field(
        json_schema_extra=facts("聲源模型", "1", NO_BASIS_TEXT, NOT_MEASURED)
    )
    receiver_m: Annotated[
        Point,
        WithJsonSchema(
            coordinate_object_facts(
                "長度", "m", "房間角落為原點", names=POINT_COORDINATES, positive=False
            )
        ),
    ] = Field(description="這一份報表的接收點座標（公尺）")

    @model_validator(mode="after")
    def _axis_matches_source_and_aim(self) -> Self:
        model = self.source_model
        if isinstance(model, SourceModelSection) and model.aim_m is not None:
            if model.axis_unit_vector != speaker_axis(self.source_m, model.aim_m):
                raise ValueError("scene.source_model.axis_unit_vector 與 source_m、aim_m 不符")
        return self


class CapabilitySection(_FactsModel):
    """能力表那一條本人：範圍、輸出欄、狀態與收據（``capability_line`` 的四格）。"""

    frequency_hz: tuple[float, float] | tuple[()] = Field(
        description="這一條宣告的頻率範圍：空（沒查表）或剛好兩個端點",
        json_schema_extra=facts("頻率", "Hz", NO_BASIS_RANGE, NOT_MEASURED),
    )
    outputs: tuple[str, ...] = Field(
        description="這一條宣告的輸出欄名",
        json_schema_extra=facts("欄名", "1", NO_BASIS_NAMES, NOT_MEASURED),
    )
    status: str = Field(
        min_length=1,
        description="能力表三個狀態之一；unchecked 代表這一跑沒查表",
        json_schema_extra=facts("能力狀態", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )
    evidence: tuple[str, ...] = Field(
        description="這一條指名的收據；沒查表時是空的",
        json_schema_extra=facts("收據", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )


class TopFields(_FactsModel):
    """頂層那幾格；宣告順序不是印出來的順序（JSON 照字母排，文字表由 ``_top_table`` 自己排）。

    這三個列類別跟其他模型一樣是凍結的 Pydantic 模型，**不是** NamedTuple：JSON 出去
    的是有欄名的物件（``{"f_s_hz": …}``），不是位置陣列——前端不必數到第幾格才知道
    那一格是什麼，加一欄也不會靜靜改掉既有消費者讀到的意思。
    """

    f_s_hz: float = Field(json_schema_extra=facts("頻率", "Hz", F_S_REFERENCE))
    crossover_lower_hz: float = Field(
        json_schema_extra=facts("頻率", "Hz", "絕對值：交接區間下端的頻率")
    )
    crossover_upper_hz: float = Field(
        json_schema_extra=facts("頻率", "Hz", "絕對值：交接區間上端，等於有限元素上限")
    )
    capped_by_upper_limit: bool = Field(
        json_schema_extra=facts("狀態", "1", NO_BASIS_TEXT, NOT_MEASURED)
    )
    reflection_order_k: int = Field(
        # 界線跟輸入那一格同一份（``physics.room_paths`` 那兩格）：抄成字面量的話，上限哪天
        # 動了輸入會跟、輸出不會，輸出契約就會收下一個輸入契約已經拒收的 K。
        ge=SUPPORTED_MIN_ORDER,
        le=SUPPORTED_MAX_ORDER,
        description="這一跑幾何路與晚期混響的交接階數 K；K 階以內的鏡面留在鏡像法",
        json_schema_extra=facts("反射階數", "1", ORDER_K, NOT_MEASURED),
    )
    eyring_t60_by_band_s: dict[str, float] = Field(
        json_schema_extra=facts("時間", "s", "絕對值：Eyring 公式、面積加權平均吸音率算出的秒數；有家具時含家具整件吸音量")
    )
    room_volume_m3: float = Field(
        json_schema_extra=facts("體積", "m^3", "絕對值：房三軸長相乘的立方公尺數")
    )
    schroeder_band_count: int = Field(
        ge=0,
        json_schema_extra=facts("計數", "1", NO_BASIS_COUNT, NOT_MEASURED),
    )
    low_frequency_axis: LowFrequencyAxis = Field(
        description="這份完整報表使用的低頻軸身分",
        json_schema_extra=facts("頻率軸身分", "1", NO_BASIS_TEXT, NOT_MEASURED),
    )


class BandRow(_FactsModel):
    """頻帶表一列。**宣告順序不等於印出來的順序**（這一張表是凍結的，順序不會自己漂，
    但三條路各有自己的順序）：

    * ``--format json`` 印的是 ``json.dumps(…, sort_keys=True)`` 的結果
      （``three_lane_report_cli.py``），所以鍵照**字母**排，不是宣告順序。
    * 人看的文字表由 ``_band_table`` 自己排，欄位集合與這一張**不同**：文字那一路沒有
      ``f_s_hz``、``capped_by_upper_limit`` 與兩個原因欄，而且印的是
      ``direct_energy_all_points`` 這一類欄名。
    * 兩族「空」在這一張表上分得開：``fem_energy`` 的 ``None`` 代表這個帶內一個有限元素
    頻點都沒有（``fem_point_count`` 是 0），意思是「這一帶沒有有限元素頻點」，**不必**
    帶原因；``t20_s``／``t30_s`` 的 ``None`` 是「值算不出來」，**必須**帶原因
    （``t20_unavailable_reason``／``t30_unavailable_reason``）。
    """

    center_frequency_hz: float = Field(json_schema_extra=facts("頻率", "Hz", "絕對值：八度帶中心頻率"))
    fem_energy: float | None = Field(
        json_schema_extra=facts("能量", "1", FEM, EMPTY_WHEN)
    )
    fem_point_count: int = Field(
        ge=0, json_schema_extra=facts("計數", "1", NO_BASIS_COUNT, NOT_MEASURED)
    )
    direct_energy: float = Field(json_schema_extra=facts("能量", "1", RELATIVE))
    reflected_energy: float = Field(json_schema_extra=facts("能量", "1", REFLECTED))
    interference_energy: float = Field(
        json_schema_extra=facts("能量", "1", INTERFERENCE)
    )
    late_energy: float = Field(json_schema_extra=facts("能量", "1", LATE))
    geometric_energy: float = Field(json_schema_extra=facts("能量", "1", MIXED))
    fem_contribution: float = Field(json_schema_extra=facts("能量", "1", FEM))
    geometric_contribution: float = Field(json_schema_extra=facts("能量", "1", MIXED))
    total_energy: float = Field(json_schema_extra=facts("能量", "1", MIXED_TOTAL))
    w_fem: float = Field(json_schema_extra=facts("權重", "1", FRACTION))
    w_geo: float = Field(json_schema_extra=facts("權重", "1", FRACTION))
    f_s_hz: float = Field(json_schema_extra=facts("頻率", "Hz", "絕對值：整個報表共用同一個交接頻率"))
    capped_by_upper_limit: bool = Field(
        json_schema_extra=facts("狀態", "1", NO_BASIS_TEXT, NOT_MEASURED)
    )
    t20_s: float | None = Field(
        json_schema_extra=facts(
            "時間", "s", "絕對值：由同一條晚期衰減曲線的 −5～−25 dB 視窗擬合", EMPTY_UNLESS
        )
    )
    t20_unavailable_reason: str | None = Field(
        json_schema_extra=facts("不可估原因", "1", NO_BASIS_TEXT, NOT_MEASURED)
    )
    t30_s: float | None = Field(
        json_schema_extra=facts(
            "時間", "s", "絕對值：由同一條晚期衰減曲線的 −5～−35 dB 視窗擬合", EMPTY_UNLESS
        )
    )
    t30_unavailable_reason: str | None = Field(
        json_schema_extra=facts("不可估原因", "1", NO_BASIS_TEXT, NOT_MEASURED)
    )

    @model_validator(mode="after")
    def _empty_decays_carry_a_real_reason(self) -> Self:
        """值空要帶原因、有值不准帶原因——這條掛在**列**上，不只掛在整份輸出上。

        只掛在 :class:`ReportOutput` 的話，誰單獨造一列（前端的假資料、別支程式的中間值）
        就繞得過去；一份說不出為什麼的空值，讀的人分不出是「算不出來」還是「忘了填」。
        """
        _reason_or_value(self.t20_s, self.t20_unavailable_reason, where="t20_s")
        _reason_or_value(self.t30_s, self.t30_unavailable_reason, where="t30_s")
        return self


class PointRow(_FactsModel):
    """細軸逐點表一列。宣告順序**不等於**印出來的順序：``--format json`` 那一路照字母排鍵，
    文字那一路（``_point_table``）自己排。

    ``fem_energy`` 的 ``None`` 意思跟頻帶表那一欄同一族：這個頻點沒有有限元素值
    （``w_fem`` 是 0），不必帶原因——它不是「算不出來」，這一張表也沒有原因欄。
    """

    frequency_hz: float = Field(json_schema_extra=facts("頻率", "Hz", "絕對值：當次報表逐點軸上的頻點"))
    fem_energy: float | None = Field(
        json_schema_extra=facts("能量", "1", FEM, EMPTY_WHEN)
    )
    direct_energy: float = Field(json_schema_extra=facts("能量", "1", RELATIVE))
    reflected_energy: float = Field(json_schema_extra=facts("能量", "1", REFLECTED))
    interference_energy: float = Field(
        json_schema_extra=facts("能量", "1", INTERFERENCE)
    )
    late_energy: float = Field(json_schema_extra=facts("能量", "1", LATE))
    scattering: float = Field(
        json_schema_extra=facts("散射係數", "1", "相對於入射功率的比例（0 到 1）")
    )
    geometric_energy: float = Field(json_schema_extra=facts("能量", "1", MIXED))
    w_fem: float = Field(json_schema_extra=facts("權重", "1", FRACTION))
    w_geo: float = Field(json_schema_extra=facts("權重", "1", FRACTION))
    total_energy: float = Field(json_schema_extra=facts("能量", "1", MIXED_TOTAL))
    fem_pressure_real: float | None = Field(
        default=None,
        json_schema_extra=facts(
            "聲壓",
            "1",
            FEM + "。這一欄是同一頻點有限元素複數聲壓的實部；虛部在另一欄，兩欄平方和"
            "等於 fem_energy（同一條 float(abs(value) ** 2) 公式）",
            EMPTY_WHEN,
        ),
    )
    fem_pressure_imag: float | None = Field(
        default=None,
        json_schema_extra=facts(
            "聲壓",
            "1",
            FEM + "。這一欄是同一頻點有限元素複數聲壓的虛部；實部在另一欄，兩欄平方和"
            "等於 fem_energy（同一條 float(abs(value) ** 2) 公式）",
            EMPTY_WHEN,
        ),
    )
    geometric_pressure_real: float | None = Field(
        default=None,
        json_schema_extra=facts(
            "聲壓",
            "1",
            RELATIVE + "。這一欄是鏡像法早期總壓力（直達＋逐階散射留存後的反射同調和）"
            "的實部；虛部在另一欄，兩欄平方和等於 direct_energy＋reflected_energy＋"
            "interference_energy，不含晚期那一欄",
            "可估（舊報表沒有這一欄時是空的，不必帶原因）",
        ),
    )
    geometric_pressure_imag: float | None = Field(
        default=None,
        json_schema_extra=facts(
            "聲壓",
            "1",
            RELATIVE + "。這一欄是鏡像法早期總壓力（直達＋逐階散射留存後的反射同調和）"
            "的虛部；實部在另一欄，兩欄平方和等於 direct_energy＋reflected_energy＋"
            "interference_energy，不含晚期那一欄",
            "可估（舊報表沒有這一欄時是空的，不必帶原因）",
        ),
    )

    @model_validator(mode="after")
    def _pressure_components_pair_up(self) -> Self:
        """兩路複數聲壓的實部與虛部要同時有值或同時是空的；半個複數沒有意義。"""
        for name in ("fem_pressure", "geometric_pressure"):
            real = getattr(self, f"{name}_real")
            imag = getattr(self, f"{name}_imag")
            if (real is None) != (imag is None):
                raise ValueError(f"{name} 的實部與虛部必須同時有值或同時是空的")
        return self


# 構造註記與接縫兩格的鍵（#2026 R1 第 1 條）：六面牆名、四個角名，或斜牆分區的子圖層名「角名.區代號」（區代號同矩形分區，
# 見 :data:`~aosr.geometry.plan_zones.ZONE_ID_CHARS`）。外框牆的分區不在這兩格（註記併回外框牆名、接縫另走逐區那一格）。
# 結構描述與驗證器同一條：結構描述照 JSON 正則（``$`` 不放過結尾換行），驗證器用 ``re.fullmatch``。
_CORNER_ZONE_KEY: Final[str] = f"^(?:{'|'.join(CORNERS)}){re.escape(ZONE_SEPARATOR)}{ZONE_ID_CHARS}$"
_OUTPUT_KEY_NAMES: Final[JsonDict] = {
    "anyOf": [{"enum": [*Wall.wall_names(), *CORNERS]}, {"pattern": _CORNER_ZONE_KEY}]}


def _is_output_key(name: str) -> bool:
    return name in {*Wall.wall_names(), *CORNERS} or re.fullmatch(_CORNER_ZONE_KEY, name) is not None


class ReportOutput(_FactsModel):
    """三路接合報表的場景一節、三張表與 capability 那一行，收成一個可驗的結構。

    這一層只負責形狀與三條規則：頻帶列的中心頻率要遞增不重複、交接下端不准超過上端、
    以及不可估的欄位一定要帶原因（值空必須有原因、有值又不准給原因）。
    """

    scene: SceneSection = Field(
        description="這份報表的共享場景身分與逐份聲源／接收點座標",
        json_schema_extra=facts(
            "場景", "1", "見底下每一欄自己的基準", NOT_MEASURED
        ),
    )
    capability: CapabilitySection = Field(
        description="能力表那一條本人",
        json_schema_extra=facts(
            "能力", "1", "沒有基準（是能力表整條記錄，不是量測值）", NOT_MEASURED
        ),
    )
    top: TopFields = Field(
        description="頂層那幾格",
        json_schema_extra=facts(
            "頂層總量", "1", "見底下每一欄自己的基準", NOT_MEASURED
        ),
    )
    bands: tuple[BandRow, ...] = Field(
        description="頻帶表；七個八度帶各一列",
        json_schema_extra=facts("頻帶列", "1", "見底下每一欄自己的基準", NOT_MEASURED),
    )
    points: tuple[PointRow, ...] | None = Field(
        default=None,
        description="細軸逐點表；沒有 --points 時整塊省略",
        json_schema_extra=facts("逐點列", "1", "見底下每一欄自己的基準", NOT_MEASURED),
    )
    path_table: PathTableSection | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="逐路徑表；沒有要求時整塊省略",
        json_schema_extra=facts("路徑表", "1", "見底下每一欄自己的基準", NOT_MEASURED),
    )

    construction_notes_by_wall: dict[str, Annotated[tuple[ConstructionNote, ...], Field(min_length=1)]] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="三路當次求值的逐牆構造註記；同面同層同代號合併外推頻點。鍵是六面牆名、斜牆自己給材料時的角名，"
                    "或斜牆分區的「角名.區代號」",
        json_schema_extra=facts("構造註記", "1", "沒有基準（材料模型適用範圍說明，不是量測值）", NOT_MEASURED) | {
            "propertyNames": _OUTPUT_KEY_NAMES, "minProperties": 1,
        },
    )

    measured_seams_by_wall: dict[str, Annotated[tuple[MeasuredSeam, ...], Field(min_length=2, max_length=2)]] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="實測表格兩端的接縫報告；實測與底構造各自保存，不存差值。鍵是六面牆名，或斜牆自己給實測表時的角名，"
                    "或斜牆分區用實測表時的「角名.區代號」",
        json_schema_extra=facts("接縫資料", "1", "沒有基準（兩組端點資料的容器，不是量測值）", NOT_MEASURED) | {
            "propertyNames": _OUTPUT_KEY_NAMES, "minProperties": 1},
    )

    @model_validator(mode="after")
    def _measured_seams_are_canonical(self) -> Self:
        seams = self.measured_seams_by_wall
        if seams is not None:
            if not seams or not all(_is_output_key(name) for name in seams):
                raise ValueError("接縫報告必須使用六面牆名（或斜牆的角名、斜牆分區的「角名.區代號」），且不可為空物件")
            if any(rows[0].frequency_hz >= rows[-1].frequency_hz for rows in seams.values()):
                raise ValueError("接縫報告須依低、高端點排列")
        return self

    @model_validator(mode="after")
    def _construction_notes_are_canonical(self) -> Self:
        """只收已合併的真牆註記；缺省表示沒有註記，空物件不混作另一種形狀。非長方形房間的斜牆自己給的材料記在角名下（#1403），
        斜牆分區每一區記在「角名.區代號」下（#2026 R1）。"""
        notes = self.construction_notes_by_wall
        if notes is None:
            return self
        if not notes or not all(_is_output_key(name) for name in notes):
            raise ValueError("構造註記必須使用六面牆名（或斜牆的角名、斜牆分區的「角名.區代號」），且不可為空物件")
        for wall, items in notes.items():
            keys = [(note.layer_index, note.code) for note in items]
            if not items or len(set(keys)) != len(keys):
                raise ValueError(f"{wall} 構造註記不可為空或重複同層同代號")
            if any(note.frequencies_hz != tuple(sorted(set(note.frequencies_hz))) for note in items):
                raise ValueError(f"{wall} 外推頻點必須遞增且不重複")
        return self

    @model_validator(mode="after")
    def _decay_values_carry_reasons(self) -> Self:
        """T20／T30：值空必須有原因，有值又不准再給原因（兩個方向都報錯）。"""
        for index, band in enumerate(self.bands):
            _reason_or_value(
                band.t20_s, band.t20_unavailable_reason, where=f"bands[{index}].t20_s"
            )
            _reason_or_value(
                band.t30_s, band.t30_unavailable_reason, where=f"bands[{index}].t30_s"
            )
        return self

    @model_validator(mode="after")
    def _bands_are_the_frozen_octave_centers(self) -> Self:
        """頻帶列的中心頻率遞增、不重複、而且不是空的。"""
        centers = tuple(band.center_frequency_hz for band in self.bands)
        if not centers:
            raise ValueError("bands 不可為空：報表一定有七個八度帶")
        if tuple(sorted(centers)) != centers or len(set(centers)) != len(centers):
            raise ValueError("bands 的中心頻率必須遞增且不重複")
        return self

    @model_validator(mode="after")
    def _crossover_range_ascends(self) -> Self:
        """交接下端不准超過上端。"""
        if self.top.crossover_lower_hz > self.top.crossover_upper_hz:
            raise ValueError("crossover_lower_hz 不准大於 crossover_upper_hz")
        return self


# Pydantic 出廠的 JSON Schema 就是 draft 2020-12；宣告出來，讀 schema 檔的工具才知道
# 要按哪一版解（``$ref`` 旁邊那四件事是兄弟鍵，只有 2020-12 認得，見檔頭）。
JSON_SCHEMA_DRAFT: Final[str] = "https://json-schema.org/draft/2020-12/schema"


def _declared_schema(schema: dict[str, object]) -> dict[str, object]:
    """在匯出的 schema 最前面補上 draft 宣告；模型現算的內容一格不動。"""
    return {"$schema": JSON_SCHEMA_DRAFT, **schema}


def input_schema() -> dict[str, object]:
    """輸入模型現算出來的 JSON schema（``blueprint/schemas`` 那一份就是它）。"""
    return _declared_schema(ReportInput.model_json_schema())


def output_schema() -> dict[str, object]:
    """輸出模型現算出來的 JSON schema（``blueprint/schemas`` 那一份就是它）。"""
    return _declared_schema(ReportOutput.model_json_schema())


def quantity_table() -> dict[str, FieldFacts]:
    """回傳「欄名 → 四件事」的對照表（輸入、輸出與兩種列都攤平進來）。

    列的欄名用 ``bands.``／``points.`` 當前綴；``top`` 的欄位直接用 ``top.`` 前綴。
    兩種列與 ``top`` 跟其他模型一樣是 Pydantic 模型，所以走同一條 ``model_fields``
    的路——不再有第二種讀欄位的方式（NamedTuple 的 ``_fields`` 那一套）。
    """
    table: dict[str, FieldFacts] = {}
    for model in (ReportInput, CapabilitySection, ReportOutput):
        table.update(model.quantity_table())
    table.update(_prefixed_facts("bands", BandRow))
    table.update(_prefixed_facts("points", PointRow))
    table.update(_prefixed_facts("top", TopFields))
    table.update(_prefixed_facts("scene", SceneSection))
    table.update(_prefixed_facts("furniture", AbsoluteFurniture))
    table.update(_prefixed_facts("scene.source_model", SourceModelSection))
    table.update(_prefixed_facts("scene.source_model.parameters", SourceCurveParameters))
    table.update(_prefixed_facts("path_table", PathTableSection))
    table.update(_prefixed_facts("path_table.rows", PathRow))
    table.update(_prefixed_facts("path_table.furniture_materials", PathFurnitureMaterial))
    table.update(_prefixed_facts("path_table.rows.direction_angles", PathDirectionAngles))
    return table


def _prefixed_facts(prefix: str, model: type[_FactsModel]) -> dict[str, FieldFacts]:
    """把一個列模型的欄位四件事攤成 ``prefix.欄名``。"""
    return {
        f"{prefix}.{name}": facts for name, facts in model.quantity_table().items()
    }


# ── 重匯 schema 檔 ────────────────────────────────────────────────────────────
# ``blueprint/schemas/`` 那兩份檔是**產品**（前端與別的 repo 照它寫），模型改了沒重匯，
# 考卷 ``test_schema_files_match_the_models`` 就紅。這一區是那題紅掉之後的出口。
#
# 檔案放哪裡：要寫哪個目錄由呼叫端明示（`directory` 必給）。進版控的那一份位址
# （``blueprint/schemas``）由這裡算，不受 cwd 影響，考卷拿它對「版控那份」在哪。
_SCHEMA_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "blueprint" / "schemas"
)
SCHEMA_FILES: Final[dict[str, str]] = {
    "three_lane_report_input.schema.json": "input",
    "three_lane_report_output.schema.json": "output",
}


def regenerate_schema_files(directory: Path) -> tuple[Path, ...]:
    """把兩份 JSON schema 檔重寫成模型現算出來的樣子；回傳寫了哪幾個檔。

    ``directory`` **必給**（票 #316 第四刀非必修第 4 條）：先前省略時會寫進版控裡的
    ``blueprint/schemas/``，而那一條路是產品程式代寫版控檔、``tests-isolated-from-real-env``
    的靜態掃描看不見，誰在考卷裡喊一聲就能把契約洗掉。要覆寫版控那兩份，呼叫端得自己把
    那個路徑寫出來；不帶目錄的呼叫在型別那一關就進不來。

    寫法是逐位元組決定性的（同一份模型跑兩次得到同一個檔），縮排與鍵序跟原本手上那份一致；
    「跑兩次」這件事由考卷 ``test_regenerating_schema_files_reproduces_them_byte_for_byte``
    真的跑兩次比出來（第七刀非必修 9 補的，先前只跑一次、只跟版控那一份比）。

    **這一支不對人說話**（不印任何東西）：對人報告寫了哪幾個檔是命令列那一層的事
    （``three_lane_report_cli --regenerate-schemas <目錄>``，那是 style-guard 的輸出層），
    物理層這一支只把檔寫對。
    """
    target = directory
    target.mkdir(parents=True, exist_ok=True)
    computed: dict[str, dict[str, object]] = {
        "input": input_schema(),
        "output": output_schema(),
    }
    written: list[Path] = []
    for file_name, which in SCHEMA_FILES.items():
        path = target / file_name
        path.write_text(
            json.dumps(computed[which], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return tuple(written)
