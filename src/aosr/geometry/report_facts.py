"""報表契約每一欄的四件事：詞彙、界限，與把它們寫進 schema 的小工具（票 #316；#2206 第二批從物理夾下移到幾何）。

**為什麼獨立一支。** 契約模型那一支（:mod:`aosr.physics.report_io`）長到頂著寫法警衛的
行數上限；這一段是**詞彙**——參考基準怎麼說、哪一族算「不是量測值」、數值界限是哪幾個
數字——跟欄位形狀是兩件事，分開放讀的人才找得到。

**界限只有一份數字。** 下面那三個常數同時餵驗證函式與 ``model_json_schema()`` 匯出的
格式檔：格式檔說得出的允許範圍，就是後端真的擋的那一份。兩邊各寫一次，就是「前端說
合法、送到後端被拒收」的開始。守到哪幾格不是靠這裡宣告，是靠考卷逐欄列舉——
``tests/engine/test_report_io_bounds.py::test_every_input_field_declares_its_limits_in_the_schema``
走過輸入的每一欄，說不出限制的要在那支考卷的名單裡寫出理由（兩個座標點是因為座標本來就
允許負值；聲源模型是聯合型別，形狀與各欄界限住在 ``oneOf``／``$defs``，由
``test_report_source_model.py`` 逐欄對登記簿核）。

**能量欄的參考基準不在這裡。** 每一種能量是相對哪個點源、哪幾路相加，屬於物理：那十段文字與判法住
:mod:`aosr.physics.report_facts`。這一支只有房間、牆面、家具、聲源這些輸入型別也要用的通用詞彙。

**列類別是有欄名的物件（票 #316 第二刀）。** ``TopFields``／``BandRow``／``PointRow``
是凍結的 Pydantic 模型，不是 ``NamedTuple``：``--format json`` 印出來是有欄名的物件，
加一欄不會靜靜改掉既有消費者讀到的意思；四件事也跟其他模型走同一條 ``model_fields``
的路。

**schema 檔的 draft。** 兩份匯出的 schema 檔都宣告
``"$schema": "https://json-schema.org/draft/2020-12/schema"``（Pydantic 出廠的就是這一版）。
``$ref`` 與它旁邊的四件事（``quantity``／``unit``／``reference``／``validity``）是**兄弟鍵**：
只有 draft 2020-12 認得兄弟鍵，舊版（draft-07）工具會整段忽略它們。這一版不改寫法，
前端真的踩到再改——改法會是「把四件事收進一個被 ``$ref`` 指到的定義」，不是拆掉兄弟鍵。

**改了模型，schema 檔要重匯。** ``blueprint/schemas/`` 那兩份檔是模型現算結果的存檔，
考卷 ``test_schema_files_match_the_models`` 逐格比對，忘了重匯就紅。重匯的入口是既有那支
命令列（物理層這一支只寫檔、不對人說話）：

.. code-block:: shell

   uv run python -m aosr.physics.three_lane_report_cli --regenerate-schemas blueprint/schemas

它會把兩份檔寫成模型現算出來的內容（目錄必給：覆寫版控那兩份要自己把
``blueprint/schemas`` 寫出來，手滑不帶目錄只會被 argparse 擋下來），並印出寫了哪幾個檔。
考卷紅掉的那一句訊息裡也寫著同一行命令。
"""
from __future__ import annotations

from typing import Final, NamedTuple

from aosr.config.room_plan import room_input_bounds
from aosr.geometry.shoebox import Wall
from pydantic import BaseModel, ConfigDict
from pydantic.config import JsonDict


# 後端會擋什麼、格式檔說得出什麼，共用這一份界限數字；考卷
# ``test_schema_bounds_are_the_same_numbers_the_validators_use`` 咬住兩邊同一個數。
POSITIVE_EXCLUSIVE_MINIMUM: Final[float] = 0.0
SCATTERING_MINIMUM: Final[float] = 0.0
SCATTERING_MAXIMUM: Final[float] = 1.0


class FieldFacts(NamedTuple):
    """一欄的四件事：物理量、單位、參考基準、有效狀態。"""

    quantity: str
    unit: str
    reference: str
    validity: str


def facts(
    quantity: str,
    unit: str,
    reference: str,
    validity: str = "可估",
) -> JsonDict:
    """組出 ``json_schema_extra``；四格一個都不能少。

    預設那一格是「可估」（這一欄有值就是量到的東西）；不是數值的那些格子自己指名
    ``NOT_MEASURED``（那一格根本不是估出來的東西）；會出現空值的三族另外指名
    ``EMPTY_UNLESS``（值算不出來）、``EMPTY_WHEN``（這一格沒有有限元素頻點）或
    ``EMPTY_FOR_OMNIDIRECTIONAL``（全向聲源沒有軸線）。
    預設值必須等於 :data:`ESTIMABLE`（同一件事不准有兩個字面）；
    ``test_facts_default_validity_is_the_estimable_constant`` 咬住「兩處同一個字串」。
    """
    return JsonDict(
        {
            "quantity": quantity,
            "unit": unit,
            "reference": reference,
            "validity": validity,
        }
    )


# ── 「不是量測值」那一族的文字 ──────────────────────────────────────────────
NO_BASIS_TEXT: Final[str] = "沒有基準（只是文字或狀態，不是量測值）"
NO_BASIS_COUNT: Final[str] = "沒有基準（只是計數，不是量測值）"
NO_BASIS_NAMES: Final[str] = "沒有基準（只是欄名清單，不是量測值）"
NO_BASIS_RANGE: Final[str] = "沒有基準（只是能力表上宣告的頻率範圍兩個端點，不是量測值）"
# 可估的那一格與不是量測的那一格各自實話；值空時誰帶原因跟在後面。
def positive_facts(quantity: str, unit: str, reference: str) -> JsonDict:
    """四件事加上「必須大於零」——那一格在格式檔裡就說得出來，不必讀後端才知道。"""
    extra = facts(quantity, unit, reference)
    extra["exclusiveMinimum"] = POSITIVE_EXCLUSIVE_MINIMUM
    return extra


def coordinate_object_facts(
    quantity: str,
    unit: str,
    reference: str,
    *,
    names: tuple[str, ...],
    positive: bool,
) -> JsonDict:
    """房與座標那幾格加上形狀：座標名都必填、不認識的鍵不收，房間尺寸帶登記的上下限。

    ``Room``／``Point`` 是普通的凍結 dataclass，Pydantic 生出來的是一個 ``$ref``、身上沒有
    界限也沒有「不准多給鍵」。這一支把形狀寫出來，配上 :class:`WithJsonSchema` 換掉那個
    ``$ref``，格式檔才說得出房間三軸的尺寸範圍（含端點）及允許的鍵。
    """
    cell: JsonDict = {"type": "number"}
    if positive:
        bounds = room_input_bounds()
        cell["minimum"] = bounds.min_dimension_m
        cell["maximum"] = bounds.max_length_m
    extra = facts(quantity, unit, reference)
    extra["type"] = "object"
    extra["properties"] = {name: dict(cell) for name in names}
    extra["required"] = list(names)
    extra["additionalProperties"] = False
    return extra


def wall_object_facts(
    quantity: str, unit: str, reference: str, *, allow_zero: bool
) -> JsonDict:
    """六面牆那一格的四件事加上形狀：六個牆名都必填、值有上下界、不認識的牆名不收。

    牆名從 :meth:`Wall.all` 來、界限從上面那幾個常數來，所以格式檔說的跟
    :func:`wall_numbers` 擋的是同一份東西，不是另外手寫的第二份規格。
    """
    cell: JsonDict = {"type": "number"}
    if allow_zero:
        cell["minimum"] = SCATTERING_MINIMUM
        cell["maximum"] = SCATTERING_MAXIMUM
    else:
        cell["exclusiveMinimum"] = POSITIVE_EXCLUSIVE_MINIMUM
    names = [wall.wall_name() for wall in Wall.all()]
    extra = facts(quantity, unit, reference)
    extra["properties"] = {name: dict(cell) for name in names}
    extra["required"] = list(names)
    extra["additionalProperties"] = False
    return extra


# ``ESTIMABLE`` 就是 ``facts`` 的預設值那一個字面，而 ``facts`` 定義在上面那一區、
# 拿不到這裡的常數，所以預設值寫字面、兩處靠考卷
# ``test_facts_default_validity_is_the_estimable_constant`` 咬住。
ESTIMABLE: Final[str] = "可估"
# 不是量測值的那些格子：文字、狀態旗標、計數、收據、欄名、表上宣告的值（頻率範圍），
# 以及本身只是容器的那幾欄（``capability``／``top``／``bands``／``points``）。
# 它們的「有效狀態」不是「估不估」，寫「可估」等於說這些格子是量出來的。
NOT_MEASURED: Final[str] = (
    "不是估出來的量測值（這一格是文字、狀態、容器、表上宣告的值或計數，不是估出來的量）"
)
# 「空」的三族之二：fem_energy 空＝這一帶沒有有限元素頻點（不必帶原因）；
# T20／T30 空＝值算不出來（必須帶原因）。第三族在下面。說明與 validity 同一句話。
EMPTY_WHEN: Final[str] = (
    "這一格可能是空的：空＝這一格沒有有限元素頻點，不必帶原因"
)
EMPTY_UNLESS: Final[str] = "可估（空＝值算不出來，必須帶原因；有值就不准再給原因）"
# 聲源指向那幾格（軸線、離軸角）是算出來的量；全向聲源沒有軸線，那時一律是空的，不必帶原因。
EMPTY_FOR_OMNIDIRECTIONAL: Final[str] = "可估（空＝全向聲源，沒有軸線可比，不必帶原因）"


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def declared_schema_of(field: object) -> object:
    """一欄的 schema 宣告：多數欄寫在 ``json_schema_extra``，換掉 ``$ref`` 的那幾欄寫在
    :class:`WithJsonSchema` 裡（房、兩個座標點與聲源模型的對準點）。兩種都是同一份四件事，讀的地方只有這一個。
    """
    extra = getattr(field, "json_schema_extra", None)
    if isinstance(extra, dict):
        return extra
    for item in getattr(field, "metadata", ()):
        declared = getattr(item, "json_schema", None)
        if isinstance(declared, dict):
            return declared
    return None


class FactsModel(BaseModel):
    """把「欄名 → 四件事」從 schema 額外欄位收成對照表的共用實作。"""

    model_config = FROZEN

    @classmethod
    def quantity_table(cls) -> dict[str, FieldFacts]:
        """回傳這一層每一欄的四件事。

        四件事寫在欄位宣告上（``json_schema_extra``），不是另外抄一份表；schema 檔與這張
        對照表因此永遠說著同一件事，而改了一邊忘了另一邊的那種漂不可能發生。
        """
        table: dict[str, FieldFacts] = {}
        for name, field in cls.model_fields.items():
            extra = declared_schema_of(field)
            if not isinstance(extra, dict):
                raise ValueError(
                    f"{cls.__name__}.{name} 沒有宣告四件事（json_schema_extra 或 WithJsonSchema）"
                )
            table[name] = FieldFacts(
                quantity=str(extra["quantity"]),
                unit=str(extra["unit"]),
                reference=str(extra["reference"]),
                validity=str(extra["validity"]),
            )
        return table


def surface_zone_facts() -> JsonDict:
    """構造清單四項 facts（物理量資訊）；六面與分區界限由共用格式匯出。"""
    return facts("牆面構造", "1", NO_BASIS_TEXT, NOT_MEASURED)
