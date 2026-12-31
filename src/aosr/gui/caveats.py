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

「不確定」那一種再分兩層（#2263，老闆「這麼多東西我們沒有辦法讓他改善嗎」）：``attention`` 是這一間、這一份實際觸發的
（曲線、頻帶、牆上貼的材料），排第一層、算進表頭的數字；``assumption`` 是模型或設定本身的假設，換方案也消不掉，收在
「每次都適用的計算假設」。每一條自己的原因、影響、改善方向住 :data:`CAVEAT_GUIDES`，一條都不能少（考卷逐條對）。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from aosr.reporting.display import FURNITURE_FLUTTER_NOTE, FURNITURE_REASON
from aosr.scoring.stage_one_low_frequency_contract import IDEAL_SOURCE_ASSUMPTION_TEXT

CaveatKind = Literal["uncertainty", "finding", "detail"]
# 第二層的排序：不確定先、發現次之、技術細節最後；同一種照登記表的順序。
KIND_ORDER: Final[tuple[CaveatKind, ...]] = ("uncertainty", "finding", "detail")
# 不確定那一種分的兩層：這一份自己觸發的、每一份都有的計算假設。
CaveatLayer = Literal["attention", "assumption"]


@dataclass(frozen=True)
class Caveat:
    """一條警語：哪一種、第二層那一句；``text`` 是主表今天印的整句（沒有就退回 LABELS 的短名）。"""

    kind: CaveatKind
    short: str
    text: str | None = None


@dataclass(frozen=True)
class CaveatGuide:
    """一條「不確定」點開看到的：住哪一層、原因、影響範圍、改善方向。``why`` 空的那幾條，整句由呼叫端帶進來。"""

    layer: CaveatLayer
    why: tuple[str, ...]
    impact: str
    advice: str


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

_FIXED_ASSUMPTION: Final = "換方案消不掉這一條。"
# 分層看觸發條件，不看代號：
# - crossover_band 只在某一個頻帶真的跨過這間房的施羅德頻率時才掛（src/aosr/scoring/reverberation.py）；
# - feature_narrower_than_axis 只在這一份的曲線真的有窄峰谷時才掛（src/aosr/scoring/timbre.py）；
# - komatsu_range 只在這一份的牆上真的貼了用小松模型的材料時才出（src/aosr/physics/report_research_text.py）。
CAVEAT_GUIDES: Final[Mapping[str, CaveatGuide]] = {
    "unvalidated": CaveatGuide(
        "assumption", ("這幾類用到的計算還沒有跟實際量測核對完。",),
        "數字跟實際房間可能有差，差多少目前不知道。",
        f"{_FIXED_ASSUMPTION}先拿來比同一間房的不同做法；完工後用實際量測核對。"),
    "baseline_settings": CaveatGuide(
        "assumption", ("評分用的線是暫定的，尚未正式校準。",),
        "合格不合格、扣多少會跟著那條線變。",
        f"{_FIXED_ASSUMPTION}看原牆跟貼後差多少，比單看合不合格可靠。"),
    "analytic_directivity_unvalidated": CaveatGuide(
        "assumption", ("喇叭指向性用解析近似，尚未獨立驗證。",),
        "喇叭往側面、上下與背後發出的聲音是估的，反射強弱與頻響可能跟這支喇叭的實際表現不同。",
        f"{_FIXED_ASSUMPTION}選喇叭時對照廠商的指向性量測。"),
    "no_directivity": CaveatGuide(
        "assumption", ("這一份沒有喇叭指向資料。",),
        "喇叭往側面、上下與背後的聲音跟實際喇叭不同，反射強弱與頻響跟著不同。",
        "聲源模型選「產品預設指向」再計算一次。"),
    "furniture_model_approximate": CaveatGuide(
        "assumption", (f"{FURNITURE_REASON}。",),
        "有家具參與的反射、頻響與殘響是近似值。",
        f"{_FIXED_ASSUMPTION}家具不動、只比不同的牆面做法，差別比單看數字可靠。"),
    "furniture_parallel_flutter_not_assessed": CaveatGuide(
        "assumption", (f"{FURNITURE_FLUTTER_NOTE}。",),
        "家具大平面跟牆、地板、天花之間如果有顫動，這裡不會提醒。",
        f"{_FIXED_ASSUMPTION}擺家具時留意大平面有沒有跟牆或天花正對著。"),
    "data_coverage_short": CaveatGuide(
        "attention", ("這一份資料的頻率範圍不夠寬或中間有缺口。",),
        "缺的那一段沒有完整資料，這幾類的數字可能不準。",
        "再計算一次完整數據；還在的話，這幾類的數字先當參考。"),
    "partial_frequency_overlap": CaveatGuide(
        "attention", ("有幾個位置的頻率點對不上，對不上的點沒有拿來比。",),
        "聆聽區裡位置之間的差異少算了那幾個頻率點。",
        "再計算一次完整數據；還在的話，位置之間的差異先當參考。"),
    "listening_area_peer_group_missing": CaveatGuide(
        "attention", ("周圍點彼此之間沒有可以比的資料。",),
        "聆聽區只比了主位跟周圍點，沒有比周圍點彼此。",
        "周圍點放兩個以上再計算一次，才比得起來。"),
    "crossover_band": CaveatGuide(
        "attention", ("有頻帶剛好跨過這間房的施羅德頻率（低頻個別共振與高頻均勻聲場的交界，由房間大小與吸音決定）。",),
        "跨過的那幾帶，殘響時間可能不準。",
        "加減吸音會移動這個交界，但不保證離開頻帶；跨過的那幾帶先當參考，看旁邊沒跨過的頻帶。"),
    "feature_narrower_than_axis": CaveatGuide(
        "attention", ("這一份的曲線有峰谷窄於兩個取樣間距，峰頂可能沒抓準；照樣列出、照樣計分。",),
        "那幾個峰谷的高低與寬度可能不準，頻響相關的扣分跟著受影響。",
        "先處理強的早期反射、或挪動喇叭與座位再計算一次，看那幾個峰谷還在不在。"),
    "ideal_source": CaveatGuide(
        "assumption", (f"{IDEAL_SOURCE_ASSUMPTION_TEXT}。",),
        "低頻的音量，與不同方案的排名。",
        f"{_FIXED_ASSUMPTION}決定喇叭或加超低音之前，對照那支喇叭的低頻規格。"),
    "vpr_low_frequency": CaveatGuide(
        "attention", (), "計分範圍涵蓋這段低頻的幾類。",
        "要保留這種構造，低頻以實測資料核對；要消掉這一條，把那幾面換成別種構造再計算一次。"),
    "komatsu_range": CaveatGuide(
        "attention", (), "貼了這種材料的牆，低於量測範圍的低頻吸音可能不準。",
        "換成有低頻實測資料的材料再計算一次，看差多少。"),
    "construction_notes": CaveatGuide(
        "attention", (), "上面點名的那幾面牆的吸音，連帶影響整份結果。",
        "換成在模型量測範圍內的材料、或改用實測資料，再計算一次。"),
}

# 主表「注意事項」那一欄的整句（今天的畫面用）；沒列的旗標退回 LABELS 的短名。
FLAG_TEXTS: Final[Mapping[str, str]] = {code: item.text for code, item in FLAG_CAVEATS.items() if item.text is not None}


class CaveatItem(BaseModel):
    """結果頁回覆裡的一條：代號、種類、第二層那一句、影響哪幾類（品質類別代號；空＝整份結果）。

    「不確定」那一種另帶住哪一層與點開看的原因、影響範圍、改善方向；別種沒有（``layer`` 是 None）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    kind: CaveatKind
    short: str
    categories: tuple[str, ...]
    layer: CaveatLayer | None = None
    why: tuple[str, ...] = ()
    impact: str = ""
    advice: str = ""


def _item(code: str, caveat: Caveat, short: str, categories: Iterable[str], lines: Iterable[str]) -> CaveatItem:
    """一條警語；``lines`` 是只有這一份結果才知道的句子（哪幾面牆、哪幾帶），接在登記的原因後面。"""
    guide = CAVEAT_GUIDES[code] if caveat.kind == "uncertainty" else None
    if guide is None:
        return CaveatItem(code=code, kind=caveat.kind, short=short, categories=tuple(categories))
    return CaveatItem(code=code, kind=caveat.kind, short=short, categories=tuple(categories), layer=guide.layer,
                      why=(*guide.why, *lines), impact=guide.impact, advice=guide.advice)


def result_caveat(code: str, categories: Iterable[str] = (), lines: Iterable[str] = (), **fields: str) -> CaveatItem:
    """整份結果一條的警語；``fields`` 填短句裡的空格，``lines`` 是點開看的整句。代號不在登記表就報錯，不靜靜漏掉。"""
    item = RESULT_CAVEATS[code]
    return _item(code, item, item.short.format(**fields), categories, lines)


def result_caveats(rows: Iterable[tuple[str, Iterable[str]]], extra: Iterable[CaveatItem] = (),
                   lines: Mapping[str, Iterable[str]] | None = None) -> tuple[CaveatItem, ...]:
    """把各類結果的旗標收成一份：同一個旗標出現在好幾類只留一條，類別照表上順序併起來；再接上整份結果那幾條。

    ``rows``：每一類（品質類別代號, 這一類的旗標）。旗標不在登記表就報錯（考卷守每一個旗標都有一條）。
    ``extra``：整份結果那幾條；同一個代號給兩次只留一條（類別併起來、有一邊是整份就是整份，短句取第一次的）。
    ``lines``：旗標代號 → 只有這一份結果才知道的句子，接在那一條的原因後面。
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
    items = [_item(flag, FLAG_CAVEATS[flag], FLAG_CAVEATS[flag].short, categories, (lines or {}).get(flag, ()))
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
