"""結果頁的警語登記表：一條一個代號、一句短話，頁面只拿代號來查，字不散在各支程式裡。

老闆 2026-11-29（「一開始全攤開來看，打牌都不這樣打」）定的三層：第一層只放結果；第二層說有幾處不確定、一處一句；
第三層才說哪裡、為什麼。這張表是第二層的字源（``short``）。每一條標它是哪一種（``kind``）：

- ``uncertainty``（不確定）：結果可能不準的地方，進第二層。
- ``finding``（發現）：結果本身說的事（例如某個方向的反射超線），跟分數一起看，不算不確定。
- ``detail``（技術細節）：量法或算法的範圍說明，收進技術細節，不進第二層。

各類結果主表「注意事項」那一欄今天印的整句也住這裡（``text``）；沒有整句的旗標退回 ``LABELS`` 的短名，跟原本一樣。
整句是給今天的畫面用的，逐字沒改；第二層還沒上畫面，``short`` 先隨結果頁回覆送出（``caveats`` 那一格）。

旗標以外、整份結果一條的警語（理想聲源、VPR 低頻、小松纖維模型範圍、材料外推）整句仍住原處（各自的契約或判斷那一支），
這裡只登記代號、種類與短句，由 :func:`result_caveats` 收在一起。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

CaveatKind = Literal["uncertainty", "finding", "detail"]
# 第二層的排序：不確定先、發現次之、技術細節最後；同一種照登記表的順序。
KIND_ORDER: Final[tuple[CaveatKind, ...]] = ("uncertainty", "finding", "detail")


@dataclass(frozen=True)
class Caveat:
    """一條警語：哪一種、第二層那一句；``text`` 是主表今天印的整句（沒有就退回 LABELS 的短名）。"""

    kind: CaveatKind
    short: str
    text: str | None = None


# 評分程式的每一個旗標（src/aosr/scoring/contract_base.py::Flag）都要在這裡有一條；考卷逐一對。
FLAG_CAVEATS: Final[Mapping[str, Caveat]] = {
    "unvalidated": Caveat("uncertainty", "有一部分計算尚未驗證", "有一部分計算尚未驗證"),
    "baseline_settings": Caveat("uncertainty", "評分的標準線是暫定的", "用的線是暫定的，尚未正式校準"),
    "analytic_directivity_unvalidated": Caveat("uncertainty", "喇叭指向性是近似值", "喇叭指向性用解析近似，尚未獨立驗證"),
    "no_directivity": Caveat("uncertainty", "沒有喇叭指向資料", "沒有喇叭指向資料"),
    "furniture_model_approximate": Caveat("uncertainty", "家具用簡化模型"),
    "furniture_parallel_flutter_not_assessed": Caveat("uncertainty", "家具造成的平行面顫動沒算"),
    "data_coverage_short": Caveat("uncertainty", "頻率範圍不夠寬或有缺口", "資料的頻率範圍不夠寬或中間有缺口"),
    "partial_frequency_overlap": Caveat("uncertainty", "有幾個位置的頻率範圍沒對齊"),
    "listening_area_peer_group_missing": Caveat("uncertainty", "周圍點彼此比較缺資料"),
    "crossover_band": Caveat("uncertainty", "有頻帶跨過施羅德頻率"),
    "feature_narrower_than_axis": Caveat("uncertainty", "有峰谷窄於兩個取樣間距", "有峰谷比頻率取樣點的間距還窄"),
    "reflection_front_above_threshold": Caveat("finding", "前方反射超線"),
    "reflection_lateral_above_threshold": Caveat("finding", "側向反射超線"),
    "reflection_rear_above_threshold": Caveat("finding", "後方反射超線"),
    "reflection_vertical_above_threshold": Caveat("finding", "上下反射超線"),
    "feature_boundary_incomplete": Caveat("detail", "有峰谷寬度量不到", "有峰谷找不到完整邊緣，寬度量不到"),
    "feature_too_narrow": Caveat("detail", "有峰谷太窄不計", "有峰谷窄於設定的最小寬度"),
    "window_only_delay_screen": Caveat("detail", "反射只看直達音後一段時間", "反射只看直達音後的時間窗"),
    "geometry_material_conservative_screen": Caveat("detail", "反射用保守篩選", "反射用幾何與材料做保守篩選"),
}

# 整份結果一條的警語。短句裡的 {band}、{lower} 由呼叫端填（數字從設定檔現讀，這裡不寫數字）。
RESULT_CAVEATS: Final[Mapping[str, Caveat]] = {
    # 整句：src/aosr/scoring/stage_one_low_frequency_contract.py::IDEAL_SOURCE_ASSUMPTION_TEXT（老闆原話，逐字不動）。
    "ideal_source": Caveat("uncertainty", "沒算喇叭本身的低頻衰減"),
    # 整句：src/aosr/gui/reference_only.py::result_block。
    "vpr_low_frequency": Caveat("uncertainty", "VPR 構造在 {band} Hz 以下只能參考"),
    # 整句：src/aosr/physics/report_research_text.py::komatsu_research_notice。
    "komatsu_range": Caveat("uncertainty", "小松纖維模型原論文只量到 {lower} Hz 以上"),
    # 整句：src/aosr/gui/construction_notes_view.py::construction_notes（「牆面材料計算提醒」那一段，每面牆、每一層一句）。
    "construction_notes": Caveat("uncertainty", "有牆面材料的計算提醒"),
}

# 主表「注意事項」那一欄的整句（今天的畫面用）；沒列的旗標退回 LABELS 的短名。
FLAG_TEXTS: Final[Mapping[str, str]] = {code: item.text for code, item in FLAG_CAVEATS.items() if item.text is not None}


class CaveatItem(BaseModel):
    """結果頁回覆裡的一條：代號、種類、第二層那一句、影響哪幾類（品質類別代號；空＝整份結果）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    kind: CaveatKind
    short: str
    categories: tuple[str, ...]


def result_caveat(code: str, categories: Iterable[str] = (), **fields: str) -> CaveatItem:
    """整份結果一條的警語；``fields`` 填短句裡的空格。代號不在登記表就報錯，不靜靜漏掉。"""
    item = RESULT_CAVEATS[code]
    return CaveatItem(code=code, kind=item.kind, short=item.short.format(**fields), categories=tuple(categories))


def result_caveats(rows: Iterable[tuple[str, Iterable[str]]], extra: Iterable[CaveatItem] = ()) -> tuple[CaveatItem, ...]:
    """把各類結果的旗標收成一份：同一個旗標出現在好幾類只留一條，類別照表上順序併起來；再接上整份結果那幾條。

    ``rows``：每一類（品質類別代號, 這一類的旗標）。旗標不在登記表就報錯（考卷守每一個旗標都有一條）。
    ``extra``：整份結果那幾條；同一個代號給兩次只留一條（類別併起來、有一邊是整份就是整份，短句取第一次的）。
    排序：不確定、發現、技術細節；同一種照登記表的順序，整份結果那幾條排在同一種的旗標後面。"""
    seen: dict[str, list[str]] = {}
    for category, flags in rows:
        for flag in flags:
            if flag not in FLAG_CAVEATS:
                raise ValueError(f"旗標 {flag} 在警語登記表裡沒有一條")
            touched = seen.setdefault(flag, [])
            if category not in touched:
                touched.append(category)
    order = list(FLAG_CAVEATS)
    items = [CaveatItem(code=flag, kind=FLAG_CAVEATS[flag].kind, short=FLAG_CAVEATS[flag].short,
                        categories=tuple(categories))
             for flag, categories in sorted(seen.items(), key=lambda pair: order.index(pair[0]))]
    merged: dict[str, CaveatItem] = {}
    for item in extra:
        if item.code not in RESULT_CAVEATS:
            raise ValueError(f"整份結果的警語 {item.code} 在登記表裡沒有一條")
        first = merged.get(item.code)
        # 空的類別＝整份結果都適用：任一邊是空的，併起來照樣是整份，不縮成某幾類。
        merged[item.code] = item if first is None else first.model_copy(update={
            "categories": () if not first.categories or not item.categories
            else tuple(dict.fromkeys((*first.categories, *item.categories)))})
    extras = list(RESULT_CAVEATS)
    items.extend(sorted(merged.values(), key=lambda item: extras.index(item.code)))
    return tuple(sorted(items, key=lambda item: KIND_ORDER.index(item.kind)))
