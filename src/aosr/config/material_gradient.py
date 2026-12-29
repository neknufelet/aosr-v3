"""第三階段牆面材料梯度搜尋設定的唯讀載入（#561）：連續下降、重調、候選確認迴圈、換樣板、樣板家族。

路徑必給（``docs/decisions/config-loaders-keep-path-required.md``）；正式檔是
``config_path("material_gradient.toml")``。數字全是工程暫定，依據紙
``stage-three-gradient-objective-low-frequency-lane.md`` 代價段；這裡只守形狀與彼此一致，不給預設值；
數字欄位一律嚴格：整數欄只收整數，浮點欄只收寫成浮點的數（字串、整數都拒收）。

兩個指紋（庚三，#561）：:attr:`MaterialGradientSettings.fingerprint` 只算庚二以前就有的欄位（不含 ``[templates]``
與家族的換樣板三欄），值跟加欄之前逐位相同——庚二帳本標頭、``project.json`` 與資料夾名都綁它，換樣板設定改了
不讓已收尾的庚二帳本變成接續不上；:attr:`MaterialGradientSettings.full_fingerprint` 算全部欄位，綁在換樣板帳本的標頭。
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Sequence
from decimal import Decimal
from math import inf, nextafter
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, StrictInt, StrictStr, model_validator


_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
# 「不貼」（保留方案原本那面的牆）的保留目標代號：換樣板的目標是家族代號或它，所以家族不准叫這個名字。唯一一份來源。
NONE_TARGET: Final = "none"
# 安裝方式（#990）：每次搜尋一個值（命令列 ``--mount``、``project.json``、兩本帳本標頭）。rigid＝樣板照原樣（剛背）；
# on_wall＝貼在原牆上（新增層背後接方案原本那面牆）。唯一一份來源。
Mount = Literal["rigid", "on_wall"]
MOUNT_RIGID: Final = "rigid"
MOUNT_ON_WALL: Final = "on_wall"
MOUNTS: Final[tuple[Mount, ...]] = (MOUNT_RIGID, MOUNT_ON_WALL)
# 固定面的保留字：那一面（或那一區）用方案檔自己寫的材料、不帶變數、不換樣板（#1093）。含連字號，構造預設與
# 使用者材料庫的 id（小寫英數與底線）撞不到；住設定層是為了讓網頁不必 import 會拉 JAX 的搜尋模組。
SCHEME_MATERIAL: Final = "scheme-material"
# 換樣板的「整塊換成某個固定材料」目標（#1082 段 2-3b）：``fixed:<材料代號>``，只從每區准用清單進來（沒有清單的區照舊
# 只換家族與不貼）。冒號不在材料代號允許的字元裡，跟家族代號、構造預設代號、不貼都撞不到；面的配置裡也用同一個字串。
FIXED_TARGET_PREFIX: Final = "fixed:"


def is_fixed_target(value: str | None) -> bool:
    """是不是「整塊換成固定材料」的目標字串。"""
    return value is not None and value.startswith(FIXED_TARGET_PREFIX)


def fixed_target(material_id: str) -> str:
    return f"{FIXED_TARGET_PREFIX}{material_id}"


def fixed_target_id(target: str) -> str:
    """``fixed:<代號>`` 的代號；不是這個形狀就拒收。"""
    if not is_fixed_target(target) or not target[len(FIXED_TARGET_PREFIX):]:
        raise ValueError(f"{target!r} 不是 {FIXED_TARGET_PREFIX}<材料代號>")
    return target[len(FIXED_TARGET_PREFIX):]


def stack_total(thickness: float, cavity: float, plates: Sequence[float], fixed: float) -> float:
    """一面的總深（#1564），全專案同一個加法順序：「棉厚＋空腔」先加，再依序加給程式調的板厚，最後加不調的層。
    材料庫、家族設定與搜尋（上限扣不調的層用 :func:`room_under_fixed`）照同一條判，放不放得下才不會兩邊說法不同。"""
    total = thickness + cavity
    for value in plates:
        total = total + value
    return total + fixed if fixed else total


def room_under_fixed(max_total: float, fixed: float) -> float:
    """加上不調的層 ``fixed`` 不超過 ``max_total`` 的最大值（float64）：「x ≤ 它」跟「x ＋ fixed ≤ 上限」是同一件事。
    直接相減會差一個捨入（0.043 − 0.018 ＝ 0.024999999999999998，把剛好塞滿的 2.5 cm 棉判成放不下）。
    這個值只拿來產生數值（切空腔、投影、重調盒界），照嚴格比算；收不收不拿它比，把不調的層加回去
    （:func:`stack_total`）交 :func:`exceeds_depth_cap` 對原上限判（#1468 審查 M1）。"""
    if not fixed:
        return max_total
    guess = max_total - fixed
    fits, over = guess, guess
    step = abs(max_total - nextafter(max_total, -inf))
    while fits + fixed > max_total:
        fits, step = fits - step, step * 2
    step = abs(max_total - nextafter(max_total, -inf))
    while over + fixed <= max_total:
        over, step = over + step, step * 2
    while fits < (middle := fits + (over - fits) / 2) < over:
        if middle + fixed <= max_total:
            fits = middle
        else:
            over = middle
    return fits


def _exact_float(value: object) -> object:
    """浮點欄只收浮點數：字串 "0.05"、整數 1、布林都拒收（pydantic 的嚴格浮點仍會收整數）。"""
    if type(value) is not float:
        raise ValueError(f"必須寫成浮點數（帶小數點），收到 {type(value).__name__} {value!r}")
    return value


ExactFloat = Annotated[float, BeforeValidator(_exact_float)]


class DescentSettings(BaseModel):
    """投影梯度下降＋回溯線搜尋（Armijo）的步數、步長與兩個停止值。

    ``warm_start``（暖啟動，#1050）為真：每一步第一個試探步長取「上一步接受的步長 ÷ ``backtrack_ratio``」、以
    ``initial_step`` 封頂（每一段的第一步仍從 ``initial_step`` 起）；為假照舊每一步都從 ``initial_step`` 起。
    開著才進兩個指紋（:func:`_drop_warm_start_off`）：關著的找法跟加欄之前逐位相同，指紋也跟加欄之前逐位相同；
    開著指紋就變，用舊找法開始的資料夾接續不上。
    """

    model_config = _FROZEN

    max_steps: StrictInt = Field(ge=1)
    initial_step: ExactFloat = Field(gt=0.0)
    backtrack_ratio: ExactFloat = Field(gt=0.0, lt=1.0)
    armijo_constant: ExactFloat = Field(gt=0.0, lt=1.0)
    gradient_norm_stop: ExactFloat = Field(gt=0.0)
    min_step: ExactFloat = Field(gt=0.0)
    warm_start: StrictBool

    @model_validator(mode="after")
    def _min_below_initial(self) -> Self:
        if self.min_step >= self.initial_step:
            raise ValueError("min_step 必須小於 initial_step")
        return self

    def backtracked(self, trial: float) -> float:
        """回溯一次的下一個試探步長：乘 ``backtrack_ratio``；浮點乘完沒有嚴格變小（次正規數乘了不變）就回 0，
        讓「不小於 ``min_step`` 才試」的迴圈結束。求值預算（``line_search_trials``）與實際回溯（下降的線搜尋）共用這一把
        （#1468 第三步 3b 13）；一般大小的步長逐位等於直接相乘。"""
        smaller = trial * self.backtrack_ratio
        return smaller if smaller < trial else 0.0


class RetuneSettings(BaseModel):
    """空腔聯合重調的步數上限與單步改善早停的門檻（線搜尋退到步長下限也提早停）。

    ``improvement_stop``（#2176）：某一步的目標改善（上一步的值減這一步的值）小於或等於它，這一段重調就停在那一步。
    沒寫是 None＝沒有這條規則、不傾印，找法與兩個指紋都跟加欄之前逐位相同（舊設定檔照讀）；有寫就進兩個指紋，
    用舊找法開始的資料夾接續不上。
    """

    model_config = _FROZEN

    steps: StrictInt = Field(ge=1)
    improvement_stop: ExactFloat | None = Field(default=None, gt=0.0, exclude_if=lambda value: value is None)


class CandidateSettings(BaseModel):
    """候選確認迴圈：每輪最多確認幾個候選、改善門檻（合分絕對差）、最多幾輪、求值次數上限。

    求值次數算次數不算秒數：值＋梯度算一次，線搜尋的每一個試探都算一次。求值次數上限限的是帳本記的求值次數（不含前段、不含接續時丟掉的半輪與重播）；機器實際算的次數可以更多。
    """

    model_config = _FROZEN

    max_per_round: StrictInt = Field(ge=1)
    improvement_threshold: ExactFloat = Field(gt=0.0)
    max_rounds: StrictInt = Field(ge=1)
    max_evaluations: StrictInt = Field(ge=1)


class TemplateSettings(BaseModel):
    """換樣板的候選確認迴圈（庚三）：每輪最多幾個單牆替換進重調、最多幾輪、求值次數上限、總時間上限（秒）。

    總時間只在一輪寫完決定列之後比帳本記的各輪秒數加總，不看牆鐘；改善門檻沿用 ``[candidates]``。
    """

    model_config = _FROZEN

    max_per_round: StrictInt = Field(ge=1)
    max_rounds: StrictInt = Field(ge=1)
    max_evaluations: StrictInt = Field(ge=1)
    max_seconds: StrictInt = Field(ge=1)


def centimeters(value: float, *, digits: int = 6) -> str:
    """範圍那幾句給人看的數字（#1199）：公尺換成公分、照 ``:g`` 去掉多餘的零（第 2 支的範圍格子是公分）。
    住設定層（#1234）：材料庫接成搜尋家族那一步（``materials`` 層）寫空腔下限那一句也用這一支。"""
    return f"{value * 100:.{digits}g}"


class ExportSettings(BaseModel):
    """終點把六面規格匯出成材料：空腔小於 ``min_cavity_m``（公尺）就整層拿掉、不放空氣層。"""

    model_config = _FROZEN

    min_cavity_m: ExactFloat = Field(gt=0.0)

    def cavity_floor_problem(self, low_m: float, *, adjustable: bool = True) -> str | None:
        """空腔範圍的下限合不合匯出規則（#1234）：0（可以沒有空腔）或至少 ``min_cavity_m`` 才收，介於中間回一句白話（公分）。

        下限介於中間時，搜尋落在下限附近、匯出照規則整層拿掉，交出去的構造違反範圍；下限 0 本來就是「可以沒有空腔」，
        拿掉不違反。判法只有這一份：分區範圍（``depth_fit.range_problem``）、材料庫接成家族（``search_library``）、
        材料頁存檔、搜尋設定的家族都叫這裡；句子只講空腔本身，哪一區、哪一份材料由呼叫端加。
        ``adjustable`` 只換字、不換判法：材料頁上不能調的空腔（上下限相等）那一格只有「深度」，句子照那一格的字面講
        「空腔深度…要至少…，或取消勾選「有空腔這一格」」（``materials.js`` 那一個勾選的名字）；能調的與分區範圍講下限。"""
        if not 0.0 < low_m < self.min_cavity_m:
            return None
        # 從原本的六位有效數字開始，直到兩數分得開，且照提示換回公尺恰好是下限。
        for digits in range(6, 18):
            low = centimeters(low_m, digits=digits)
            floor = centimeters(self.min_cavity_m, digits=digits)
            if low != floor and float(floor) / 100 == self.min_cavity_m:
                break
        else:
            # 十七位已能還原公分浮點數。換回仍偏低就把提示抬一格，兩數仍相同則把拒收值的顯示降一格。
            floor_cm = float(floor)
            if floor_cm / 100 < self.min_cavity_m:
                floor = f"{nextafter(floor_cm, inf):.17g}"
            elif low == floor:
                low = f"{nextafter(float(low), 0.0):.17g}"
        reason = f"因為比 {floor} cm 薄的空腔匯出時會整層拿掉"
        if not adjustable:
            return f"空腔深度 {low} cm 要至少 {floor} cm，或取消勾選「有空腔這一格」，{reason}"
        return f"空腔下限 {low} cm 要寫 0（可以沒有空腔）或至少 {floor} cm，{reason}"


def exceeds_depth_cap(depth: float, cap: float) -> bool:
    """總深超過總深度上限（#1202-1）：各層照寫下來的數字相加，合起來剛好等於上限時可能多出一格浮點尾數
    （0.0015＋0.05 得 0.051500000000000004），只放過這一格（``nextafter``，上限往上的下一個浮點數），不另加容差數字。
    住設定層（材料庫、搜尋都在它上面）：材料庫（``materials.library`` 的可最佳化材料與可調多層構造）、接成搜尋家族
    （:class:`FamilySettings`）、搜尋的放不放得進與可行判準（``gradient.depth_fit`` 的 ``_snap_fits``／``fitting_thicknesses``、
    ``gradient.material_gradient`` 的 ``thickness_fits``／``is_feasible``／``project_to_limits`` 沒有交集那一格）同一個比法，
    存得進的材料接家族、開跑核材料、起跑與換樣板都不會被拒；材料頁前端（``material-tuning.js`` 的 ``exceedsDepthCap``）照同一條寫。
    只判收不收，不產生數值：搜尋把空腔切到上限的那幾支（``_depth_room`` 等）照舊嚴格算，已經放得下的搜尋逐位不變。
    θ 是單精度時這一格比單精度的間距小得多，等於照舊嚴格比。
    #1564 接上的多層家族（前層、其他可調參數或不調的層：帶前層的可最佳化材料、可調 VPR）也是這一把（#1468）：材料庫、
    家族設定、搜尋（``gradient.extra_depth`` 的放不放得進與 ``project_sum`` 最淺那一角、``depth_fit._snap_fits``、``is_feasible``）
    都把不調的層加回去（:func:`stack_total`）對原上限判。扣掉不調的層的頂（:func:`room_under_fixed`）只產生數值、照嚴格比算，
    不拿來判收不收（審查 M1：拿共用比法推頂，切出來的總深會多上限一格）。"""
    return depth > nextafter(cap, inf)


# 棉厚與空腔以外，搜尋還能調的參數（#1564）：每一格都是長度（公尺），板重由板厚換（同一種板，面密度照板厚等比例）。
# 板厚算進總深度；槽寬、槽距、孔徑、孔距不算。唯一一份清單；這一格是哪一層的欄位、那一層有沒有它，由組設計那一步對樣板核。
EXTRA_FIELDS: Final[tuple[str, ...]] = ("thickness_m", "slot_width_m", "slot_spacing_m", "hole_diameter_m", "hole_spacing_m")
DEPTH_FIELD: Final = "thickness_m"
# 給人看的名字（報告、網頁）；跟 EXTRA_FIELDS 一一對應。
EXTRA_LABELS: Final[dict[str, str]] = {"thickness_m": "板厚", "slot_width_m": "縫寬", "slot_spacing_m": "縫距",
                                       "hole_diameter_m": "孔徑", "hole_spacing_m": "孔距"}
# 棉那一層能調的欄位（#2208）：幾何不動，只換棉的規格。設定檔與材料庫都寫不出來，只有直接求解開跑時在程式裡組。
WOOL_FIELDS: Final[tuple[str, ...]] = ("flow_resistivity_pa_s_m2",)


class ExtraVariableSettings(BaseModel):
    """家族裡棉厚、空腔以外的一個可調參數（#1564）：樣板第幾層（從房間側的一起算，同樣板變數名的層號）的哪一格、
    範圍（公尺）、可空的產品規格（由小到大；有就取規格、沒有就是連續量）與初值（要等於樣板那一格寫的值，組設計時核）。

    老闆 12-03：每個參數都有下限、**不准到零**（最薄的板、最窄的槽、最小的孔），梯度走到下限就停。"""

    model_config = _FROZEN

    layer: StrictInt = Field(ge=1)
    field: StrictStr
    range_m: tuple[ExactFloat, ExactFloat]
    choices_m: tuple[ExactFloat, ...] | None = None
    initial_m: ExactFloat
    fields: ClassVar[tuple[str, ...]] = EXTRA_FIELDS

    def words(self) -> str:
        return f"第 {self.layer} 層的 {self.field}"

    @property
    def counts_depth(self) -> bool:
        """這一格算不算進總深度（只有板厚算）。"""
        return self.field == DEPTH_FIELD

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.field not in self.fields:
            raise ValueError(f"{self.words()}：搜尋能另外調的只有 {list(self.fields)}（棉厚與空腔是家族本來那兩格），收到 {self.field}")
        low, high = self.range_m
        if not 0.0 < low:
            raise ValueError(f"{self.words()}：下限要大於 0，不准到零（最薄的板、最窄的槽、最小的孔），收到 {self.range_m}")
        if not low < high:
            raise ValueError(f"{self.words()}：可調範圍要下限 < 上限，收到 {self.range_m}；不調的參數不要列")
        choices = self.choices_m
        if choices is not None:
            if len(choices) < 2 or list(choices) != sorted(set(choices)):
                raise ValueError(f"{self.words()}：產品規格至少兩個、由小到大、不重複，收到 {choices}")
            if (choices[0], choices[-1]) != self.range_m:
                raise ValueError(f"{self.words()}：有產品規格時，範圍就是最小到最大 {(choices[0], choices[-1])}，收到 {self.range_m}")
        if not low <= self.initial_m <= high or (choices is not None and self.initial_m not in choices):
            raise ValueError(f"{self.words()}：初值 {self.initial_m} 要在範圍 {self.range_m} 內（有規格要是其中一個）")
        return self


class WoolVariableSettings(ExtraVariableSettings):
    """棉那一層的可調參數（#2208）：格子同上，但三個數照那一格自己的單位（流阻率是 Pa·s/m²），不是公尺。
    從設定檔讀進來的一律是上面那一類、收不到棉的欄位；這一類只由直接求解的開跑程式組。"""

    fields: ClassVar[tuple[str, ...]] = WOOL_FIELDS


class StackedBoards(BaseModel):
    """一個合法厚度在現場怎麼疊（#2162）：沒有這麼厚的單片時，用幾片產品厚度貼成（例如 150 mm ＝ 100＋50 兩層）。
    同一種棉緊貼著疊，計算照單一厚度；這一份只給施工清單寫字用，不進搜尋、不進設定指紋。
    家族與厚度對不對得上由讀檔那一步核（:func:`load_material_gradient_settings`）。"""

    model_config = _FROZEN

    families: tuple[StrictStr, ...] = Field(min_length=1)
    thickness_m: ExactFloat = Field(gt=0.0)
    boards_m: tuple[Annotated[ExactFloat, Field(gt=0.0)], ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        if sum(Decimal(repr(value)) for value in self.boards_m) != Decimal(repr(self.thickness_m)):
            raise ValueError(f"疊層 {list(self.boards_m)} m 加起來不是 {self.thickness_m} m")
        return self


class FamilySettings(BaseModel):
    """一個樣板家族：哪些 preset、合法棉板厚度、空腔範圍、每面總深度上限（公尺），與換樣板用的構造和合法初值。

    ``template_preset`` 要在 ``presets`` 裡；``initial_thickness_m`` 要恰是合法厚度；``initial_cavity_m`` 有寫就不可為負、
    厚度加它不超過總深度上限（:func:`exceeds_depth_cap`，跟材料庫同一個比法：剛好等於上限多出的那一格浮點尾數照收，#1202-1），而且要在
    ``cavity_range_m`` 裡（#1468 第三步 3b 14：原本留給換樣板那一步的盒界核，搜尋後段第一次換入才整場失敗）。樣板沒有空氣層的家族不寫空腔初值（缺欄是 None，
    這一格是「沒有這一層」，不是預設值）；樣板有沒有空氣層要對照構造預設清單，由換樣板那一步核。
    """

    model_config = _FROZEN

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    presets: tuple[StrictStr, ...] = Field(min_length=1)
    thicknesses_m: tuple[ExactFloat, ...] = Field(min_length=1)
    cavity_range_m: tuple[ExactFloat, ExactFloat]
    max_total_depth_m: ExactFloat = Field(gt=0.0)
    template_preset: StrictStr
    initial_thickness_m: ExactFloat
    initial_cavity_m: ExactFloat | None = None
    # 棉厚、空腔以外的可調參數（#1564）；沒有就不寫出來，舊家族的兩個指紋逐位不變。
    extra: tuple[ExtraVariableSettings, ...] = Field(default=(), exclude_if=lambda value: not value)
    # 構造裡不是變數的層佔的深度（公尺，例如不調板厚的開縫板、可調 VPR 不調板重時的鋼板）：總深度上限要扣掉它；
    # 組設計時對樣板核（#1564）。舊家族只有棉與空腔，是 0、不寫出來。
    fixed_depth_m: ExactFloat = Field(default=0.0, ge=0.0, exclude_if=lambda value: value == 0.0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.id == NONE_TARGET:
            raise ValueError(f"家族代號不能用 {NONE_TARGET}：{NONE_TARGET} 是「不貼」的保留代號，家族不能用")
        if len(set(self.presets)) != len(self.presets):
            raise ValueError(f"家族 {self.id} 的 preset 重複")
        thicknesses = self.thicknesses_m
        if any(value <= 0.0 for value in thicknesses) or list(thicknesses) != sorted(set(thicknesses)):
            raise ValueError(f"家族 {self.id} 的合法厚度必須是正數、由薄到厚、不重複")
        low, high = self.cavity_range_m
        if not 0.0 <= low <= high:
            raise ValueError(f"家族 {self.id} 的空腔範圍必須 0 ≤ 下限 ≤ 上限")
        if exceeds_depth_cap(thicknesses[0], self.max_total_depth_m):
            raise ValueError(f"家族 {self.id} 最薄的合法厚度已超過總深度上限，取規格無處可退")
        if self.template_preset not in self.presets:
            raise ValueError(f"家族 {self.id} 的換樣板構造 {self.template_preset} 不在它的 preset 清單裡")
        if self.initial_thickness_m not in thicknesses:
            raise ValueError(f"家族 {self.id} 的換樣板初始厚度 {self.initial_thickness_m} 不是合法厚度")
        cavity = self.initial_cavity_m
        if cavity is not None and cavity < 0.0:
            raise ValueError(f"家族 {self.id} 的換樣板初始空腔 {cavity} 不可為負")
        if cavity is not None and not low <= cavity <= high:
            raise ValueError(f"家族 {self.id} 的換樣板初始空腔 {cavity} 不在它的空腔範圍 {self.cavity_range_m} 裡")
        if exceeds_depth_cap(self.initial_thickness_m + (0.0 if cavity is None else cavity), self.max_total_depth_m):
            raise ValueError(f"家族 {self.id} 的換樣板初值厚度加空腔超過總深度上限")
        if self.extra:
            places = [(item.layer, item.field) for item in self.extra]
            if len(set(places)) != len(places):
                raise ValueError(f"家族 {self.id} 的其他可調參數同一格列了兩次")
            if len(self.presets) != 1:
                raise ValueError(f"家族 {self.id} 有其他可調參數，只能有一個構造（換樣板那一個）")
            plates = [item.initial_m for item in self.extra if item.counts_depth]
            if exceeds_depth_cap(stack_total(self.initial_thickness_m, 0.0 if cavity is None else cavity, plates, self.fixed_depth_m),
                                 self.max_total_depth_m):
                raise ValueError(f"家族 {self.id} 的換樣板初值厚度、空腔加板厚超過總深度上限")
        elif exceeds_depth_cap(stack_total(self.initial_thickness_m, 0.0 if cavity is None else cavity, (), self.fixed_depth_m),
                               self.max_total_depth_m):
            raise ValueError(f"家族 {self.id} 的換樣板初值厚度、空腔加不調的層超過總深度上限")
        return self


class MaterialGradientSettings(BaseModel):
    """六節：下降、重調、候選確認、換樣板、匯出、家族；一個 preset 最多屬於一個家族。另有施工清單用的疊層登記（``stacked``，#2162）。"""

    model_config = _FROZEN

    descent: DescentSettings
    retune: RetuneSettings
    candidates: CandidateSettings
    templates: TemplateSettings
    export: ExportSettings
    family: tuple[FamilySettings, ...] = Field(min_length=1)
    stacked: tuple[StackedBoards, ...] = Field(default=(), exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _distinct_families(self) -> Self:
        ids = [item.id for item in self.family]
        presets = [preset for item in self.family for preset in item.presets]
        if len(set(ids)) != len(ids) or len(set(presets)) != len(presets):
            raise ValueError("家族代號不可重複，一個 preset 最多屬於一個家族")
        return self

    @model_validator(mode="after")
    def _cavity_floors(self) -> Self:
        """每個家族的空腔下限照匯出規則核（:meth:`ExportSettings.cavity_floor_problem`，#1234）：家族的範圍跟最小空腔
        只在這一份設定裡碰得到面，設定檔的家族在這裡擋；使用者材料接成家族那一步先點名材料擋過。"""
        for item in self.family:
            problem = self.export.cavity_floor_problem(item.cavity_range_m[0])
            if problem is not None:
                raise ValueError(f"家族 {item.id} 的{problem}")
        return self

    def family_of(self, preset_id: str) -> FamilySettings | None:
        """這個 preset 屬於哪個家族；不在任何家族回 None。"""
        return next((item for item in self.family if preset_id in item.presets), None)

    def family_by_id(self, family_id: str) -> FamilySettings:
        """家族代號 → 家族；不認識就拒收。"""
        found = next((item for item in self.family if item.id == family_id), None)
        if found is None:
            raise ValueError(f"家族代號不認識：{family_id}")
        return found

    @property
    def fingerprint(self) -> str:
        """庚二以前的欄位（扣掉 ``[templates]`` 與家族的換樣板三欄）驗證後內容的正規化 JSON SHA-256 十六進位指紋，
        寫進庚二步驟帳本標頭與 ``project.json``；跟加欄之前同一份設定算出來逐位相同（``warm_start`` 加欄之後只在關著時成立，
        開著指紋就變，#1050）。"""
        content = self.model_dump(mode="json", exclude={"templates", "stacked"})
        _drop_warm_start_off(content)
        content["family"] = [{key: value for key, value in family.items() if key not in _TEMPLATE_FIELDS}
                             for family in content["family"]]
        return _digest(content)

    @property
    def full_fingerprint(self) -> str:
        """全部欄位（含 ``[templates]`` 與家族的換樣板三欄）的指紋，寫進換樣板帳本標頭；施工清單寫字用的 ``stacked`` 不影響搜尋，不算。"""
        content = self.model_dump(mode="json", exclude={"stacked"})
        _drop_warm_start_off(content)
        return _digest(content)


_TEMPLATE_FIELDS: Final = frozenset(("template_preset", "initial_thickness_m", "initial_cavity_m"))


def _drop_warm_start_off(content: dict[str, object]) -> None:
    """指紋用的內容就地改：暖啟動關著就拿掉 ``descent.warm_start``（#1050），關著的設定跟加欄之前算出同一個指紋。"""
    descent = content["descent"]
    if not isinstance(descent, dict):
        raise TypeError("descent 必須傾印成表")
    if descent["warm_start"] is False:
        content["descent"] = {key: value for key, value in descent.items() if key != "warm_start"}


def _digest(content: object) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_material_gradient_settings(path: str | Path) -> MaterialGradientSettings:
    """讀 ``[descent]``、``[retune]``、``[candidates]``、``[templates]``、``[export]``、``[[family]]``、``[[stacked]]``；缺節、多欄或數字不合就報錯。"""
    with Path(path).open("rb") as config_file:
        data = tomllib.load(config_file)
    settings = MaterialGradientSettings.model_validate(data)
    _check_stacks(settings)
    return settings


def _check_stacks(settings: MaterialGradientSettings) -> None:
    """設定檔的疊層登記要對得上家族（#2162）：每一個家族都在這一份的家族表裡、疊成的厚度與每一片都是那一族的
    合法厚度、同一族同一厚度只列一次；有一項不合就整份拒收，不悄悄少寫疊法。完全沒有 ``[[stacked]]`` 的舊設定檔照收。"""
    legal = {family.id: family.thicknesses_m for family in settings.family}
    seen: set[tuple[str, float]] = set()
    for item in settings.stacked:
        for family_id in item.families:
            if family_id not in legal:
                raise ValueError(f"疊層 {item.thickness_m} m 列的家族 {family_id!r} 不在這份設定檔的家族表 {list(legal)} 裡")
            unknown = [value for value in (item.thickness_m, *item.boards_m) if value not in legal[family_id]]
            if unknown:
                raise ValueError(f"疊層 {item.thickness_m} m：{unknown} 不是家族 {family_id} 的合法厚度")
            if (family_id, item.thickness_m) in seen:
                raise ValueError(f"家族 {family_id} 的疊層 {item.thickness_m} m 列了兩次")
            seen.add((family_id, item.thickness_m))


def with_max_steps(settings: MaterialGradientSettings, max_steps: int) -> MaterialGradientSettings:
    """開跑時另外指定的往下走步數上限（#1073）：其餘照原設定；步數照 :class:`DescentSettings` 的檢查（整數、至少 1）。"""
    descent = DescentSettings.model_validate({**settings.descent.model_dump(), "max_steps": max_steps})
    return settings.model_copy(update={"descent": descent})


def target_order(settings: MaterialGradientSettings) -> tuple[str, ...]:
    """目標的固定順序：設定檔家族的順序，最後是不貼。

    住在設定這一層、不在換樣板那一支：網頁行程核綁定也要這一份，換樣板那一支一載入就帶進 JAX（#1213 審查）。
    """
    return (*(family.id for family in settings.family), NONE_TARGET)
