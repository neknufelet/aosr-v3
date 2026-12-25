"""個案深度上限跟材料組自己的限制取較嚴（#1082 段 2-4）：一個換樣板目標（家族、固定材料或不貼）在一面的個案上限下
能不能用、生效上限多少、是哪一條定的。判法只有這一份：命令列開跑前、換樣板候選、搜尋報告與網頁（立面圖標紅、開跑預覽）
都叫這裡。純函式、只讀設定與材料資料，不載入 JAX（網頁行程也匯入它）。

每一區自己的可調範圍（#1199，:class:`ZoneRange`）：一區替一種可最佳化材料寫「棉厚從哪個產品厚度到哪個、空腔從幾公尺到幾公尺」，
只准收窄（:func:`range_problem`；家族代號不變，替身訓練過的範圍照舊涵蓋）。收窄後那一族放不放得進上限也是這裡判
（:func:`target_fit` 給了 ``ranges`` 就拿 :func:`narrowed_family` 判）：網頁標紅與命令列開跑同一把。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.material_gradient import (
    NONE_TARGET, ExportSettings, FamilySettings, MaterialGradientSettings, centimeters, exceeds_depth_cap, is_fixed_target, stack_total,
)
from aosr.gradient.extra_depth import fits_with_extras
from aosr.materials.construction_models import Assembly, BoardLayer, MeasuredImpedance, layer_depth_m
from aosr.materials.library import MeasuredTable

DEPTH_SLACK_M = 1e-6
"""總深跟上限比時放過的浮點尾數（公尺）：同網頁切牆面的 ``zone_edit.EDGE_MERGE_TOL``（考卷釘兩邊相等）。搜尋把空腔切到
上限減厚度，存回方案的那幾層照寫下來相加可能多出 1e-17 量級，不放過這一點，搜尋結果帶著上限重開就會自己標紅。"""

FitReason = Literal["fits", "shallower_than_family", "fixed_too_deep", "fixed_not_comparable", "fixed_board_thickness_unknown"]


class ZoneRange(BaseModel):
    """一區一種可最佳化材料自己的可調範圍（#1199）：棉厚的下、上（公尺，要是那一種材料的產品厚度）與空腔的下、上
    （公尺；選填，沒給照材料頁）。這裡只守形狀（有限、不為負、下不大於上）；對材料頁那一份合不合由 :func:`range_problem` 判。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    porous_m: tuple[float, float]
    cavity_m: tuple[float, float] | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("porous_m", "cavity_m", mode="before")
    @classmethod
    def _no_booleans(cls, pair: object) -> object:
        """布林不是公尺：寬鬆轉型會把 ``false`` 當 0、``true`` 當 1（Astra 補審 #1224 第 8 條），轉型前先拒收；整數 ``0`` 照收。"""
        if isinstance(pair, list | tuple) and any(isinstance(value, bool) for value in pair):
            raise ValueError("範圍要填公尺數字，不能填「是」或「否」")
        return pair

    @field_validator("porous_m", "cavity_m", mode="after")
    @classmethod
    def _positive_zero(cls, pair: tuple[float, float] | None) -> tuple[float, float] | None:
        """負零統一成正零（加 0.0 只改零的符號、其他數字逐位不變）：``-0`` 與 ``0`` 用 ``==`` 相等、位元不同，綁定面範圍比對
        放行、投影卻留著符號，下降起點就判綁定斷掉（Astra 補審 #1224 第 7 條）。"""
        return None if pair is None else (pair[0] + 0.0, pair[1] + 0.0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        for words, pair in (("棉厚", self.porous_m), ("空腔", self.cavity_m)):
            if pair is None:
                continue
            if pair[0] < 0.0:
                raise ValueError(f"{words}範圍不能是負的，收到 {list(pair)}")
            if pair[0] > pair[1]:
                raise ValueError(f"{words}範圍的下限要不大於上限，收到 {list(pair)}")
        return self


def range_thicknesses(thicknesses: Sequence[float], given: ZoneRange) -> tuple[float, ...]:
    """產品厚度裡落在範圍下～上的那幾個（取原本那幾個數字本身，合法厚度逐位比得到）。"""
    low, high = given.porous_m
    return tuple(value for value in thicknesses if low <= value <= high)


def narrowed_family(family: FamilySettings, given: ZoneRange) -> FamilySettings:
    """收窄後的那一族（判放不放得下、畫面用）：產品厚度切成範圍裡那幾個，空腔範圍換成這一區給的（沒給照原樣）；
    代號、初值與總深度上限不動（初值可能不在範圍裡，所以不重驗：起點照換樣板那一把投影進範圍，``material_gradient.project_initial``）。"""
    update: dict[str, object] = {"thicknesses_m": range_thicknesses(family.thicknesses_m, given)}
    if given.cavity_m is not None:
        update["cavity_range_m"] = given.cavity_m
    return family.model_copy(update=update)


def _centimeter_list(values: Sequence[float]) -> str:
    return "、".join(centimeters(value) for value in values)


def range_problem(family: FamilySettings, given: ZoneRange, export: ExportSettings) -> str | None:
    """一區的範圍對那一種材料（材料頁那一份，也就是這一場的家族）合不合；不合回一句白話（區名、材料名由呼叫端加），合回 None。

    只准收窄：超出材料頁的範圍拒收、叫人到材料頁改；棉厚兩端要是產品厚度之一；空腔要在材料的空腔範圍裡，材料搜尋不調空腔
    （樣板沒有空氣層，同 :func:`family_shallowest_m` 的判法）時不准給；空腔下限要是 0 或至少這一場的最小空腔（``export``，
    設定檔 ``[export]``，:meth:`~aosr.config.material_gradient.ExportSettings.cavity_floor_problem`，#1234：比它薄的匯出時整層拿掉，
    交出去的構造會違反範圍）；收窄後的最淺排法要放得進材料自己的總深度上限。
    句子裡的數字是公分（:func:`~aosr.config.material_gradient.centimeters`）；命令列 ``--range`` 拒收也是這一句。"""
    thicknesses = family.thicknesses_m
    low, high = given.porous_m
    page = f"材料頁的產品厚度是 {_centimeter_list(thicknesses)} cm"
    if low < thicknesses[0] or high > thicknesses[-1]:
        return f"棉厚 {centimeters(low)}～{centimeters(high)} cm 超出材料頁的範圍（{page}）；這裡只准收窄，要放寬請到材料頁改那份材料"
    off = [value for value in dict.fromkeys((low, high)) if value not in thicknesses]
    if off:
        return f"棉厚的下、上要是產品厚度之一，{_centimeter_list(off)} cm 不是（{page}）"
    if given.cavity_m is not None:
        if family.initial_cavity_m is None:
            return "這種材料搜尋不調空腔（樣板沒有空氣層），不能給空腔範圍"
        (cavity_low, cavity_high), (page_low, page_high) = given.cavity_m, family.cavity_range_m
        if cavity_low < page_low or cavity_high > page_high:
            return (f"空腔 {centimeters(cavity_low)}～{centimeters(cavity_high)} cm 超出材料頁的範圍"
                    f"（{centimeters(page_low)}～{centimeters(page_high)} cm）；"
                    "這裡只准收窄，要放寬請到材料頁改那份材料")
        floor = export.cavity_floor_problem(cavity_low)
        if floor is not None:
            return floor
    narrowed = narrowed_family(family, given)
    if not _snap_fits(narrowed, family.max_total_depth_m):
        return (f"收窄後的最淺排法 {centimeters(family_shallowest_m(narrowed))} cm（最薄棉加空腔下界）放不進材料自己的總深度上限 "
                f"{centimeters(family.max_total_depth_m)} cm；請把下限調小")
    return None


@dataclass(frozen=True)
class TargetFit:
    """一個目標（家族、固定材料或不貼）在一面的個案上限下能不能用、生效上限多少、是哪一條定的。

    ``blocker``：``case`` 是個案上限（使用者給的那一面的上限）定的或擋的，``material`` 是材料組自己的上限定的；
    ``material_m`` 家族是它自己的總深上限、固定材料是它的總深（量不出來是 None）；``shallowest_m`` 是家族排得出的最淺總深。
    ``thickest_m`` 是家族在生效上限下放得下的最厚合法規格（棉厚，#2162），也就是搜尋連續厚度走得到的最厚；
    固定材料、不貼與放不下的家族是 None。
    ``reach_m`` 是照規格組得出來、又不超過生效上限的最深總深（棉＋空腔＋板＋不調的層，:func:`family_reach_m`），
    ``own_reach_m`` 是沒有個案上限時的那一個：沒有空腔的棉做不出上限那麼深時會比 ``effective_m`` 小。只給厚度尺畫，不拿來判
    收不收；只有 :func:`target_fit` 判得下的家族有，其餘是 None。
    """

    target: str
    usable: bool
    reason: FitReason
    effective_m: float | None
    blocker: Literal["case", "material"] | None
    material_m: float | None = None
    shallowest_m: float | None = None
    thickest_m: float | None = None
    reach_m: float | None = None
    own_reach_m: float | None = None


def _has_cavity(family: FamilySettings, cavity: bool | None) -> bool:
    """這一組構造有沒有空氣層：``cavity`` 給了照它（起跑那一份構造自己有沒有，#1118 r1-2），沒給照家族的換樣板構造。"""
    return family.initial_cavity_m is not None if cavity is None else cavity


def family_shallowest_m(family: FamilySettings, *, cavity: bool | None = None) -> float:
    """家族排得出的最淺總深（公尺）：最薄棉加空腔下界（沒有空氣層的構造不加）。``cavity`` 同 :func:`family_fit`。"""
    shallowest = family.thicknesses_m[0] + (family.cavity_range_m[0] if _has_cavity(family, cavity) else 0.0)
    if family.extra or family.fixed_depth_m:  # #1564：最薄的板（板厚下限）與不調的層也佔深度，加法順序同 stack_total
        shallowest = stack_total(shallowest, 0.0, [item.range_m[0] for item in family.extra if item.counts_depth], family.fixed_depth_m)
    return shallowest


def family_fit(family: FamilySettings, cap: float, *, cavity: bool | None = None) -> TargetFit:
    """家族對個案上限：最淺排法放不進就不可用（個案擋）；放得下時生效上限取兩邊較嚴的那一個，一樣大算個案定的。

    「放得進」照搜尋取規格的同一條算式判（``material_gradient.thickness_fits``：最薄棉＋空腔下界不超過生效上限，
    跟可行判準 ``is_feasible`` 同一條加法），在 θ 的精度（float64）下算——十進位剛好貼上限的邊界判可用
    （Astra 補審第十二批 #1101 第 1 條；相加多出一格浮點尾數也照材料庫同一條比法收，#1202-1），取規格與換樣板不會一邊收一邊拒。

    ``cavity`` 沒給時判的是家族的換樣板構造（換過去會用的那一份）；起跑那一面已經有自己的構造，要照它有沒有空氣層判
    （Astra 補審第十一批 #1118 r1-2：起跑是無空腔 50 mm 棉板、換樣板有空腔，上限 60 mm 被判成至少 80 mm 拒收；
    反過來起跑有空腔、換樣板沒有，入口放行、取規格才報放不下）。"""
    shallowest = family_shallowest_m(family, cavity=cavity)
    blocker: Literal["case", "material"] = "case" if cap <= family.max_total_depth_m else "material"
    effective = cap if blocker == "case" else family.max_total_depth_m
    if not _snap_fits(family, effective, cavity=cavity):
        return TargetFit(family.id, False, "shallower_than_family", None, "case", family.max_total_depth_m, shallowest)
    return TargetFit(family.id, True, "fits", effective, blocker, family.max_total_depth_m, shallowest,
                     fitting_family(family, effective, cavity=cavity).thicknesses_m[-1])


def fitting_thicknesses(legal: Sequence[float], max_total: float, cavity_low: float, plates: Sequence[float] = (),
                        fixed: float = 0.0) -> tuple[float, ...]:
    """合法厚度裡放得進總深度上限的那幾格：「厚度＋空腔下界＋最薄的板 ``plates``＋不調的層 ``fixed``」不超過上限。

    判法就是搜尋取規格那一支 :func:`~aosr.gradient.extra_depth.fits_with_extras`（float64；不調的層加回去對原上限比，
    不先把板厚下限從上限扣掉再判，#1468 審查 M2）。#2162 起「搜尋最厚走到哪」只有這一份：搜尋的厚度上界
    （``fixed_surfaces.depth_fitted_design``）、替身抽樣盒界與涵蓋說明、網頁預覽都取這幾格的最後一格——連續厚度停在
    放得下的最厚規格，不走到買不到的厚度。放在這裡是因為網頁行程不能載入 JAX。"""
    low, front = np.float64(cavity_low), [np.float64(value) for value in plates]
    return tuple(value for value in legal
                 if fits_with_extras(np.float64(max_total), np.float64(value), low, front, fixed, float(max_total)))


def fitting_family(family: FamilySettings, cap: float, *, cavity: bool | None = None) -> FamilySettings:
    """這一族在總深度上限 ``cap`` 下搜尋走得到的樣子：產品厚度切到放得下的那幾格（:func:`fitting_thicknesses`），其餘不動。
    最薄也放不下就是空的，呼叫端先用 :func:`family_fit` 判過。``cavity`` 同 :func:`family_fit`。"""
    low = family.cavity_range_m[0] if _has_cavity(family, cavity) else 0.0
    plates = [item.range_m[0] for item in family.extra if item.counts_depth]
    legal = fitting_thicknesses(family.thicknesses_m, min(cap, family.max_total_depth_m), low, plates, family.fixed_depth_m)
    return family.model_copy(update={"thicknesses_m": legal})


def family_reach_m(family: FamilySettings, cap: float, min_cavity_m: float) -> float | None:
    """這一族照規格組得出來、又不超過 ``cap`` 跟自己總深上限的最深總深（公尺）；一種都放不下是 None。

    每一個產品厚度配空腔（連續；薄於 ``min_cavity_m`` 的匯出時整層拿掉，照 0 算）、算進深度的板（有規格的逐一配，連續的取一段）
    與不調的層，各是一段「最淺～最深」：最淺那一頭放得下就取這一段在上限以內的最深處。收不收照共用比法
    （:func:`exceeds_depth_cap`），十進位剛好等於上限的照收。"""
    top = min(cap, family.max_total_depth_m)
    low, high = family.cavity_range_m if _has_cavity(family, None) else (0.0, 0.0)
    gaps = [(max(low, min_cavity_m), high)] if high >= min_cavity_m else []
    if low < min_cavity_m:
        gaps.append((0.0, 0.0))
    plates = [[(value, value) for value in item.choices_m] if item.choices_m is not None else [item.range_m]
              for item in family.extra if item.counts_depth]
    spans = ((stack_total(wool, gap[0], [plate[0] for plate in chosen], family.fixed_depth_m),
              stack_total(wool, gap[1], [plate[1] for plate in chosen], family.fixed_depth_m))
             for wool in family.thicknesses_m for gap in gaps for chosen in itertools.product(*plates))
    return max((min(deepest, top) for shallowest, deepest in spans if not exceeds_depth_cap(shallowest, top)), default=None)


def _snap_fits(family: FamilySettings, max_total: float, *, cavity: bool | None = None) -> bool:
    """最薄棉放得進 ``max_total``：最薄棉＋空腔下界不超過上限（樣板沒有空氣層的家族下界當 0）。
    算法逐字同 ``material_gradient.thickness_fits``（取規格那一條加法判準，Astra 補審第十二批 #1101 第 1 條），在 θ 的精度
    float64 下算（``baseline_theta`` 建 float64、取規格與換樣板都跟著 θ 的型別；顯卡只在評分 kernel 裡轉單精度）。
    那支在載入 JAX 的模組裡，網頁行程不能匯入；考卷核兩邊同答案。「不超過」兩邊都照材料庫同一條比法
    （``config.material_gradient.exceeds_depth_cap``，#1202-1：十進位剛好等於上限、相加多出的那一格浮點尾數照收）。"""
    total, thickness = np.float64(max_total), np.float64(family.thicknesses_m[0])
    low = np.float64(family.cavity_range_m[0]) if _has_cavity(family, cavity) else np.float64(0.0)
    if not family.extra and not family.fixed_depth_m:
        return not exceeds_depth_cap(float(thickness + low), float(total))
    # #1564：同 material_gradient.fits_with——加法照「厚度＋空腔下界」再依序加最薄的板、最後加不調的層（stack_total），
    # 照共用比法對原上限判（#1468 審查 M1：不拿扣掉不調的層的頂比，頂只產生數值）。
    plates = [item.range_m[0] for item in family.extra if item.counts_depth]
    return not exceeds_depth_cap(stack_total(float(thickness), float(low), plates, family.fixed_depth_m), float(total))


def fixed_material_depth_m(material: object) -> float | None:
    """固定材料整塊的總深（公尺）：多層構造是每一層厚度加總（:func:`layer_depth_m`：薄板填了板厚照板厚、沒填與布當 0，同網頁 ``zone_limits.added_depth``）；
    實測表（物理用的或材料庫那一份都一樣）一定附底構造（段 2-1），總深照底構造算（#1082 段 2-3d）；
    固定阻抗直接給阻抗、看不出多深，回 None。"""
    total = _written_depth(material)
    return None if total is None else float(total)


def _written_depth(material: object) -> Decimal | None:
    """照寫下來的十進位數字逐層相加（0.05＋0.1 就是 0.15，不帶浮點尾數），只拿來印。"""
    assembly = depth_assembly(material)
    return None if assembly is None else _layers_depth(assembly.layers)


def depth_assembly(material: object) -> Assembly | None:
    """拿來量總深的那一份構造：多層構造是它自己；實測表是它的底構造（量測時樣品就是那一份構造，表外也照它補值）；
    其餘（固定阻抗）回 None。"""
    if isinstance(material, Assembly):
        return material
    if isinstance(material, MeasuredImpedance | MeasuredTable):
        return material.base_assembly
    return None


def _layers_depth(layers: Sequence[object]) -> Decimal:
    return sum((Decimal(repr(layer_depth_m(layer))) for layer in layers), Decimal(0))


def layers_total_m(layers: Sequence[object]) -> float:
    """這幾層厚度加總（公尺，``math.fsum``）。每一層都有限、不為負，加起來超過浮點能表示的範圍時當無限大（一定超過任何
    有限上限），不讓 ``fsum`` 的溢位例外變成伺服器錯誤（Astra 補審 #1285 第 7 條）。"""
    try:
        return math.fsum(layer_depth_m(layer) for layer in layers)
    except OverflowError:
        return math.inf


def layers_exceed(layers: Sequence[object], cap: float) -> bool:
    """這幾層加起來比上限深（:func:`layers_total_m`，放過 :data:`DEPTH_SLACK_M`）。逐字同網頁固定區那一把
    （``zone_limits.added_depth`` 加總、``depth > cap + EDGE_MERGE_TOL``），同一份材料兩邊不會判得不一樣。"""
    return layers_total_m(layers) > cap + DEPTH_SLACK_M


def unmeasured_boards(layers: Sequence[object]) -> bool:
    """這幾層裡有沒填板厚的薄板（板厚選填，總深照 0 算，Astra 補審第十一批 #1118 r1-1）：有上限時量不出真正多深。"""
    return any(isinstance(layer, BoardLayer) and layer.thickness_m is None for layer in layers)


def material_boards_unmeasured(material: object) -> bool:
    """一筆材料（多層構造、實測表照底構造；貼層量不出多深，照不認）裡有沒填板厚的薄板：背後換上去的那一筆也要照這條量（#1118 r1-1）。"""
    assembly = depth_assembly(material)
    return assembly is not None and unmeasured_boards(assembly.layers)


def fixed_fit(target: str, material: object, cap: float) -> TargetFit:
    """固定材料對個案上限：總深超過就不可用；量不出多深也不可用（限制是硬的，判不了放不放得下就不放）。
    實測表用底構造的總深比（:func:`depth_assembly`），比法同多層構造這一把。有上限時，沒填板厚的薄板也算量不出多深
    （#1118 r1-1：照 0 算會把放不下的放行；不算板就已經超過的照舊算超過）；``material_m`` 照寫下來的算（少算了板），只拿來印。"""
    written, assembly = _written_depth(material), depth_assembly(material)
    if written is None or assembly is None:
        return TargetFit(target, False, "fixed_not_comparable", None, "case")
    if layers_exceed(assembly.layers, cap):
        return TargetFit(target, False, "fixed_too_deep", None, "case", float(written))
    if math.isfinite(cap) and unmeasured_boards(assembly.layers):
        return TargetFit(target, False, "fixed_board_thickness_unknown", None, "case", float(written))
    return TargetFit(target, True, "fits", cap, "case", float(written))


def target_fit(target: str, cap: float, settings: MaterialGradientSettings,
               fixed_materials: Mapping[str, object], ranges: Mapping[str, ZoneRange] | None = None) -> TargetFit:
    """一個換樣板目標在個案上限 ``cap`` 下的判法；不貼不加層、一定可用。``fixed_materials`` 鍵是 ``fixed:<代號>``。
    ``ranges`` 是這一面每一種材料自己的可調範圍（#1199，家族代號 → 範圍）：有範圍的家族照收窄後的那一族判。"""
    if target == NONE_TARGET:
        return TargetFit(target, True, "fits", None, None)
    if is_fixed_target(target):
        material = fixed_materials.get(target)
        if material is None:
            raise ValueError(f"固定材料 {target} 不在這一場的材料清單裡，判不了放不放得進深度上限")
        return fixed_fit(target, material, cap)
    family = settings.family_by_id(target)
    given = None if ranges is None else ranges.get(target)
    chosen = family if given is None else narrowed_family(family, given)
    fit, floor = family_fit(chosen, cap), settings.export.min_cavity_m
    return fit if not fit.usable else replace(fit, reach_m=family_reach_m(chosen, cap, floor),
                                              own_reach_m=family_reach_m(chosen, chosen.max_total_depth_m, floor))


def fit_words(fit: TargetFit, cap: float) -> str:
    """命令列與報告用的一句（面名由呼叫端加）。"""
    if fit.reason == "shallower_than_family":
        return (f"深度上限 {cap:g} m 淺於家族 {fit.target} 最淺排法 {fit.shallowest_m:g} m（最薄棉加空腔下界），"
                "這一組在這一面放不下")
    if fit.reason == "fixed_too_deep":
        return f"固定材料 {fit.target} 總深 {fit.material_m:g} m 超過深度上限 {cap:g} m"
    if fit.reason == "fixed_not_comparable":
        return f"固定材料 {fit.target} 直接取代牆面、看不出多深，有深度上限 {cap:g} m 的面不能用（限制是硬的）"
    if fit.reason == "fixed_board_thickness_unknown":
        return (f"固定材料 {fit.target} 有薄板沒填板厚、看不出總深，有深度上限 {cap:g} m 的面不能用"
                "（限制是硬的；到材料設計補「板厚」）")
    if fit.effective_m is None:
        return "不貼：不加層"
    if fit.blocker == "material":
        return f"{fit.target} 生效 {fit.effective_m:g} m（材料組自己的上限，比個案上限 {cap:g} m 嚴）"
    return f"{fit.target} 生效 {fit.effective_m:g} m（個案上限" + (
        f"，比材料組自己的 {fit.material_m:g} m 嚴）" if fit.material_m is not None and fit.material_m > cap else "）")


def ranged_misfits(fits: Sequence[TargetFit], ranges: Mapping[str, ZoneRange] | None) -> list[TargetFit]:
    """寫了範圍、收窄後放不進上限的那幾組（#1199）：這一區點名要這種材料、還自己定了範圍，放不下就擋（分區頁標紅、
    開跑拒收同一把），不像沒寫範圍的組只是不換過去。``fits`` 要是照 ``ranges`` 判的（:func:`target_fit`）。"""
    return [fit for fit in fits if ranges and fit.target in ranges and not fit.usable]


def family_fits(family: FamilySettings, cap: float | None) -> bool:
    """沒有個案上限一律放得下；有上限時同 :func:`family_fit`。"""
    return cap is None or family_fit(family, cap).usable
