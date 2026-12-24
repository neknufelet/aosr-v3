"""「鋼板直接貼在棉上」的構造（VPR 這一類）：界線頻率以下的數字只能參考（#1208 第 1 支）。

判斷只有這一支，材料庫頁、分區頁、開跑計畫共用：構造裡任何一層是多孔層而且 ``bonded()`` 成立（填了骨架兩格＝整面黏在
前面薄板上的背襯，#1171）就算。看構造，不看名字。多層構造看每一層；貼在原牆上的構造看貼上去的每一層，再看原牆
（原牆是多層構造或實測表時）；實測表看底構造；固定阻抗沒有層，一律不算。前面再加開槽板、吸音棉的一樣算。
可調 VPR（``TunableLayersEntry``）的材料庫那一筆不歸 :func:`entry_reference_only` 管（它只認固定材料）；搜尋調出來貼上去的
構造照樣有黏住的背襯，結果頁照存的方案材料判（#1564 第 3 支起搜尋收它）。

界線從品質登記簿第一階段那一段的 ``stage_one_low_frequency.scored_range_hz`` 上界讀（有限元素算到哪裡），這裡不另寫數字；
每次現讀，字句跟著設定檔走。登記簿每一個用途的第一階段那一段上界要一樣（材料沒有用途可問），不一樣就報錯、不挑一個。

畫面上的字只住這裡：網頁從介面回覆拿（``/api/materials`` 的 ``reference_only``、``/api/material-curve`` 命中時的同名那一格），
腳本不另寫一份。這一支不載入 JAX，不算物理，數字一個都不改。

結果頁（第 2 支）：存的方案裡有這類構造時，「各類結果」表上方多一句、頻率範圍含界線以下的那幾列多一個小標籤
（:func:`result_block`）。各類量測的登記範圍寫在 :data:`RESULT_RANGES`，再依各類的計分方式取用並換算範圍下界。

第三階段頁與「逐區表與改善多少」（第 3 支）：哪幾面命中一律看方案每一區的材料（:func:`scheme_walls`；第三階段的設計設定
不存材料，固定、保留原牆、交給搜尋的區的材料都住在方案裡）。交給搜尋的區不分裝法都看：貼在原牆上時搜尋貼的層背後接它
（src/aosr/gradient/surface_design.py::_backing），貼在硬底上時「不貼」那個候選保留的也是它
（src/aosr/gradient/surface_design.py 的保留原牆設計 ``kept_material``，src/aosr/gradient/material_gradient.py::kept_impedance_rows 算它）。
貼在硬底上、准用清單又沒有「不貼」時，起跑設計與換樣板都碰不到它，但終點那一步照樣用每一面的原牆完整解一次當基準
（src/aosr/gradient/endpoint_run.py::run_endpoint 呼叫 ``_baseline_for``，終點檔的基準與改善數字從它來），所以一樣算。
第三階段頁的句子在 :func:`stage_three_block`，改善表的在 :func:`improvement_block`。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal

from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CORNERS
from aosr.config.quality_targets import QualityPurpose, QualityTargets, SettingEntry, load_quality_targets
from aosr.gui.room_words import FOUR_WALLS
from aosr.gui.zone_areas import zone_areas, zone_has_area
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.physics.report_surfaces import RectangleZone
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.materials.construction_models import Assembly, Layer, MeasuredImpedance, MountedOnWall, PorousLayer
from aosr.materials.library import ConstructionEntry, LibraryEntry, MeasuredTable, fixed_surface
from aosr.reporting.display import LABELS
from aosr.reporting.scheme import Scheme, effective_scene_plan

SCORED_RANGE_KEY: Final = "stage_one_low_frequency.scored_range_hz"
# 第三階段搜尋目標裡低頻頻響那一類的計分範圍：三項低頻尺三軸各自的頻段（#2142 起跟正式評分同一把尺，終點報告印的也是這三段的
# 聯集）；不是整個第三階段的範圍，另外五類各讀各的（#1235）。
GRADIENT_RANGE_KEYS: Final = ("low_frequency_three_axis.low_band_hz", "low_frequency_three_axis.mid_band_hz",
                              "low_frequency_three_axis.seat_range_hz")
# 換尺之前搜的那一場，低頻頻響那一類算的是登記簿這一段（#2142）。
OLD_GRADIENT_RANGE_KEYS: Final = ("stage_three_gradient.scored_range_hz",)
type SearchRuler = Literal["current", "old"]
_KIND: Final = "這類「鋼板直接貼在棉上」的構造"
_WHY: Final = ("程式算這類構造用的是簡化算法（一維、鋼板當成整塊一起動）。跟 Fraunhofer 的實測比，算出來的共振偏高、頻寬偏窄。"
               "數字沒有改，照舊算")
_WHY_PICK: Final = "「指定材料」照舊能選、能貼，「最佳化材料」不會挑它。"


def _bonded(layers: Iterable[Layer]) -> bool:
    return any(isinstance(layer, PorousLayer) and layer.bonded() for layer in layers)


def reference_only(material: object) -> bool:
    """這一份牆面材料是不是「鋼板直接貼在棉上」的構造；不是牆面材料的東西一律不算。"""
    if isinstance(material, Assembly):
        return _bonded(material.layers)
    if isinstance(material, MountedOnWall):
        return _bonded(material.layers) or reference_only(material.wall)
    if isinstance(material, MeasuredImpedance | MeasuredTable):
        return reference_only(material.base_assembly)
    return False


def entry_reference_only(entry: LibraryEntry) -> bool:
    """材料庫的一筆：只認固定材料（可最佳化材料的多孔層不准黏板；可調 VPR 不歸這一支）。"""
    if isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall":
        return _bonded(entry.layers)
    return reference_only(fixed_surface(entry))


def band_hz() -> float:
    """界線頻率（Hz）：第一階段計分範圍的上界，每次從設定檔現讀。"""
    return registry_band_hz(load_quality_targets(config_path("quality_targets.toml")))


def registry_band_hz(registry: QualityTargets) -> float:
    """同一條界線，從已經載入的那一份登記簿讀（結果頁用它自己那一份）。"""
    found: set[float] = set()
    for section in registry.stage_one_sections:
        entry = section.entry(SCORED_RANGE_KEY)
        if not isinstance(entry, SettingEntry) or not isinstance(entry.value, tuple) or len(entry.value) != 2:
            raise TypeError(f"{SCORED_RANGE_KEY} 不是一段頻率範圍")
        found.add(float(entry.value[1]))
    if len(found) != 1:
        raise ValueError(f"品質登記簿第一階段各段的 {SCORED_RANGE_KEY} 上界要剛好一個值，讀到 {sorted(found)}")
    return found.pop()


def _format_hz(frequency: float) -> str:
    return repr(frequency).removesuffix(".0")


def _band(edge: float | None = None) -> str:
    return _format_hz(band_hz() if edge is None else edge)


def sentence(*, edge: float | None = None) -> str:
    return f"VPR（鋼板共振吸音）{_KIND}：{_band(edge)} Hz 以下的數字只能參考。"


def search_why(where: str = "在上面「背後」選它", *, edge: float | None = None) -> str:
    # #1340：分區頁「最佳化材料」有「背後」那一格（#1330），這類構造可以在那裡選成固定背牆；先講那一條路。
    # listed_why 也出現在清單卡，那時右欄可能還沒選區、「背後」不在畫面上，所以先講「選了這一區」。
    return f"{_KIND} {_band(edge)} Hz 以下的數字只能參考，程式不調它；要當固定背牆，{where}；要整塊貼，把這一區改成「指定材料」。"


def plan_refused(zone: str, name: str) -> str:
    """開跑計畫拒收那一句；``zone`` 是 ``zone_limits.zone_words`` 的寫法（好幾區共用同一份清單時用「、」接起來），
    ``name`` 是材料庫顯示名。"""
    return (f"{zone}的准用清單裡有{name}：{_KIND} {_band()} Hz 以下的數字只能參考，所以不進程式最佳化；"
            "請在分區頁取消它，或把這一區改成「指定材料」")


def words() -> dict[str, object]:
    """畫面要的每一句（鍵名就是用在哪）：材料庫頁與分區頁都從這一份拿。"""
    edge = band_hz()
    band = _band(edge)
    return {
        "band_hz": edge,
        "sentence": sentence(edge=edge),
        "band_words": f"{band} Hz 以下只能參考",
        "map_words": [f"{band} Hz 以下", "數字只能參考"],
        "map_line": f"{band} Hz 以下數字只能參考",
        "why": f"{_WHY}；{_WHY_PICK}",
        "why_only": f"{_WHY}。",
        "kind_words": f"；這一筆 {band} Hz 以下的數字只能參考，所以「最佳化材料」不會挑，要用就在分區頁「指定材料」。",
        "search_why": search_why(edge=edge),
        "listed_why": f"這一區的清單裡本來有它，程式不會挑。{search_why('選了這一區，在右欄「背後」選它', edge=edge)}",
    }


def reset_blocked(name: str) -> str:
    """分區頁「改回跟其他牆面一樣」改不回去時講的那一句；``name`` 是材料庫顯示名。"""
    return f"其他牆面的清單裡有{name}（不進程式最佳化）：先在「其他牆面」取消它，才能改回跟其他牆面一樣。"


def listing_block(entries: Iterable[LibraryEntry]) -> dict[str, object] | None:
    """材料庫清單回覆旁邊那一格：命中的代號（照清單順序）、字句、每一筆「改不回去」的那一句（``reset_blocked``：代號 → 句子）。
    旗標不塞進每一筆材料裡——分區頁會把材料那一筆原樣送回曲線介面，材料頁會把它存回材料庫檔。
    一筆都沒有就回 None，而且不讀界線：沒有這類構造的材料庫不靠品質登記簿那一格。"""
    hits = [entry for entry in entries if entry_reference_only(entry)]
    if not hits:
        return None
    return {"ids": [entry.id for entry in hits], **words(), "reset_blocked": {entry.id: reset_blocked(entry.label) for entry in hits
                                                                             if not isinstance(entry, ConstructionEntry)}}


# ---- 結果頁「各類結果」（第 2 支） ----

# 一格怎麼讀：``range`` 是一段 [下界, 上界]（剛好兩個數）；``centers`` 是一串遞增的八度帶中心。
_Read = Literal["range", "centers"]
# 那一格住登記簿哪一段：``purpose`` 是用途那一段，``stage_one`` 是同一個用途的第一階段那一段。
_Section = Literal["purpose", "stage_one"]
_TILT_RANGE_KEY: Final = "timbre_balance.tilt_fit_range_hz"
_FEATURE_RANGE_KEY: Final = "timbre_balance.feature_range_hz"
_SMOOTHING_WIDTHS: Final = {
    _TILT_RANGE_KEY: "smoothing_width_octave_tilt",
    "timbre_balance.ripple_range_hz": "smoothing_width_octave_ripple",
    _FEATURE_RANGE_KEY: "smoothing_width_octave_ripple",
    "channel_matching.ripple_range_hz": "smoothing_width_octave_ripple",
}
# 類別（``QualityCategory`` 的值）→ 量測設定的原始頻率範圍（段、鍵名、讀法）。跨類依賴與純診斷範圍在標記時處理。
# 不計分、尚未評估的類寫空的＝不標。少一類、多一類都報錯（:func:`marked_categories`）。
RESULT_RANGES: Final[dict[str, tuple[tuple[_Section, str, _Read], ...]]] = {
    "timbre_balance": (
        ("purpose", "timbre_balance.coverage_range_hz", "range"),   # src/aosr/scoring/timbre.py::load_timbre_settings
        ("purpose", _TILT_RANGE_KEY, "range"),                     # 同上
        ("purpose", "timbre_balance.ripple_range_hz", "range"),     # 同上
        ("purpose", _FEATURE_RANGE_KEY, "range"),                  # 同上
    ),
    "listening_area_stability": (
        # 位置之間的整體音量差：src/aosr/reporting/evaluation.py::read_registry_settings（BROADBAND_KEY）
        # → src/aosr/scoring/listening_area.py::evaluate_listening_area
        ("purpose", "channel_matching.broadband_range_hz", "range"),
        # 位置之間的斜率差、起伏差、峰谷對不對得上，拿的是逐點音色評估的結果：src/aosr/scoring/timbre.py::load_timbre_settings
        ("purpose", _TILT_RANGE_KEY, "range"),
        ("purpose", "timbre_balance.ripple_range_hz", "range"),
        ("purpose", _FEATURE_RANGE_KEY, "range"),
    ),
    # 三項低頻尺：src/aosr/scoring/low_frequency_three_axis_settings.py::three_axis_settings_from_section（第一階段那一段）
    "low_frequency_response": tuple(("stage_one", f"low_frequency_three_axis.{name}_hz", "range") for name in (
        "line_fit_range", "low_band", "mid_band", "bass_range", "bass_reference_range", "seat_range")),
    "low_frequency_decay": (),  # 不計分：不標
    # src/aosr/scoring/reflections_cost.py::_checked_payload
    "reflections_and_echo": (("purpose", "reflections_and_echo.frequency_range_hz", "range"),),
    # src/aosr/scoring/reverberation_cost.py::target_intervals（逐帶目標的中心頻率）
    "reverberation": (("purpose", "reverberation.target_band_centers_hz", "centers"),),
    "channel_matching": (
        ("purpose", "channel_matching.ripple_range_hz", "range"),      # src/aosr/scoring/channel_matching_settings.py::_load_settings
        ("purpose", "channel_matching.broadband_range_hz", "range"),   # 同上
    ),
    "spatial_impression": (),  # 尚未評估：不標
}
# 有算出代價的狀態（``EvaluationState`` 的值）：已量、已算代價。
_COSTED: Final = ("measured", "costed")


def _lower_hz(section: QualityPurpose, key: str, read: _Read) -> float:
    """那一格的下界（Hz）；登記簿沒有這一格（KeyError）、不是量法設定、或讀不出一段頻率就報錯，不當成沒有。"""
    from aosr.scoring import reverberation, timbre

    entry = section.entry(key)
    value = entry.value if isinstance(entry, SettingEntry) else None
    if not isinstance(value, tuple) or not value or (read == "range" and len(value) != 2):
        raise TypeError(f"{key} 讀不出一段頻率範圍")
    lower = float(value[0])
    if read == "centers":
        # 八度帶下緣照評分那一支算（src/aosr/scoring/reverberation.py::octave_band_range），不在這裡再寫一次帶寬（#1523-r2）；
        # 報表選取帶內衰減頻點也是同一種八度帶（src/aosr/physics/three_lane_report.py::_select_band）。
        return reverberation.octave_band_range(lower)[0]
    width_key = _SMOOTHING_WIDTHS.get(key)
    if width_key is None:
        return lower
    # 音色實際依賴頻段的下緣照評分那一支算（平滑半窗含捨入護欄），只走公開名（#1523-r1）。
    return timbre.smoothed_lower_edge_hz(section, lower, width_key)


def marked_categories(states: Mapping[str, str], registry: QualityTargets, purpose: str, band: float) -> list[str]:
    """哪幾類要標「含界線以下」：有算出代價，而且它計分讀的範圍裡有一段的下界嚴格小於界線（剛好等於的不標）。
    ``states`` 是結果頁每一類的狀態（照表上的順序）。範圍只讀登記簿現行的值，照這份結果的用途取。"""
    from aosr.scoring.contract import QualityCategory

    if set(RESULT_RANGES) != {category.value for category in QualityCategory}:
        raise ValueError("RESULT_RANGES 要剛好列出每一個品質類別")
    sections: dict[str, QualityPurpose] = {"purpose": registry.purpose(purpose), "stage_one": registry.stage_one(purpose)}
    ranges = dict(RESULT_RANGES)
    # listening_area_cost._listening_area_components（聆聽區偏差代價）只算斜率、起伏和音量。
    ranges["listening_area_stability"] = tuple(span for span in ranges["listening_area_stability"] if span[1] != _FEATURE_RANGE_KEY)
    # channel_matching._measured_point（單點比較）還讀取左右聲道各自的音色斜率。
    ranges["channel_matching"] += (("purpose", _TILT_RANGE_KEY, "range"),)
    lowest = {category: [_lower_hz(sections[section], key, read) for section, key, read in spans]
              for category, spans in ranges.items()}
    return [category for category, state in states.items()
            if state in _COSTED and any(lower < band for lower in lowest[category])]


def result_block(walls: Sequence[str], states: Mapping[str, str], registry: QualityTargets, purpose: str) -> dict[str, object] | None:
    """結果頁回覆旁邊那一格。``walls``：存的方案裡哪幾面有這類構造（給人看的牆名，照面序）。一面都沒有就回 None，
    而且不讀界線、不讀範圍。有：表上方那一句（``sentence``）、「為什麼」（``why_label``、``why``）、小標籤的字（``tag``）、
    要標的類別（``categories``）。"""
    if not walls:
        return None
    edge = registry_band_hz(registry)
    band = _band(edge)
    return {
        "sentence": (f"{'、'.join(walls)}有 VPR（鋼板共振吸音）{_KIND}：{band} Hz 以下的數字只能參考；"
                     f"下表標了「含 {band} Hz 以下」的幾列，計分範圍涵蓋這段低頻。"),
        "why_label": "為什麼",
        "why": f"{_WHY}。",
        "tag": f"含 {band} Hz 以下",
        "categories": marked_categories(states, registry, purpose, edge),
    }


# ---- 第三階段頁與「改善多少」（第 3 支） ----

def scheme_walls(*schemes: Scheme) -> list[str]:
    """這幾份方案裡哪幾面有「鋼板直接貼在棉上」的構造：看那一面每一區的材料（整面一區、矩形分區都是區；貼在原牆上的
    與原牆本身由 :func:`reference_only` 自己看）。只寫牆名、一面一次，面序同結果頁開頭那一句（room_words.treated_words）；
    好幾份取聯集，牆名照第一份。六面只給固定阻抗的方案沒有構造，一面都不算。"""
    # 整塊在房間殼外的區（已確認面積 0）不算數：那一截不存在，不會貼到那種構造（5-09）；算不出時照舊算數。
    hit = {wall for scheme in schemes for areas in (zone_areas(scheme),)
           for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items()
           if any(reference_only(zone.material) for zone in zones
                  if zone_has_area(areas, wall, zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY))}
    # 非長方形房間真正切到的斜牆自己給的材料才算（#1445 審查、H7 #1446），沒切的角略過，排在六面後面。
    hit |= {str(corner) for scheme in schemes if (plan := effective_scene_plan(scheme.scene)) is not None
            for corner, item in (plan.corner_materials or {}).items() if reference_only(item.material)}
    # 斜牆分區（#2026 第三棒）：那一角任一區是這種構造就算那面斜牆。
    hit |= {str(corner) for scheme in schemes if (plan := effective_scene_plan(scheme.scene)) is not None
            for corner, cells in (plan.corner_zones or {}).items() if any(reference_only(cell.material) for cell in cells)}
    names = wall_words(schemes[0]) | CORNER_WORDS
    return [names[wall] for wall in (*FOUR_WALLS, "ceiling", "floor", *CORNERS) if wall in hit]


def stage_three_block(walls: Sequence[str], registry: QualityTargets, purpose: str,
                      ruler: SearchRuler | None = "current") -> dict[str, object] | None:
    """第三階段頁（開跑前的預覽、每一跑的「注意」）那一格；一面都沒有就回 None，而且不讀界線、不讀範圍。
    搜尋比的合分是六類加起來的（src/aosr/scoring/six_category_jax.py::category_totals 的 ``objective_total``），
    登記簿那三段（:data:`GRADIENT_RANGE_KEYS`，取最低到最高）只是其中低頻頻響那一類的範圍（#1235）。那一類有一段在界線以下（下界嚴格小於
    界線，跟 :func:`marked_categories` 同一條），合分就含著界線以下的數字，所以不論上界有沒有超過界線，都講這一跑的數字
    都只能參考；只差那一類是整段（上界不超過界線）還是有一段在界線以下。一段都不在時這個理由不成立：報錯，不印。
    ``ruler``：這一跑用哪把低頻尺；換尺之前搜的寫當時那一段，認不出（``None``）就不寫頻段（#2142 審查）。"""
    if not walls:
        return None
    if ruler is None:
        return _stage_three_words(walls, f"有一段在 {_band(registry_band_hz(registry))} Hz 以下")
    spans: list[tuple[float, float]] = []
    for key in GRADIENT_RANGE_KEYS if ruler == "current" else OLD_GRADIENT_RANGE_KEYS:
        entry = registry.stage_one(purpose).entry(key)
        if not isinstance(entry, SettingEntry) or not isinstance(entry.value, tuple) or len(entry.value) != 2:
            raise TypeError(f"{key} 不是一段頻率範圍")
        spans.append((float(entry.value[0]), float(entry.value[1])))
    low, high = min(lower for lower, _ in spans), max(upper for _, upper in spans)
    edge = registry_band_hz(registry)
    span = f"{_format_hz(low)}～{_format_hz(high)} Hz"
    band = _band(edge)
    if low >= edge:
        raise ValueError(f"低頻頻響那一類的範圍 {span} 沒有一段在 {band} Hz 以下，"
                         "第三階段那一句的理由不成立")
    where = "整段在" if high <= edge else "有一段在"
    return _stage_three_words(walls, f"算 {span}，{where} {band} Hz 以下")


def _stage_three_words(walls: Sequence[str], low_frequency: str) -> dict[str, object]:
    """畫面上只留結論一句（老闆 11-29「這麼多字要幹嘛」）；推理整段收進「為什麼」。"""
    reason = (f"{'、'.join(walls)}有 VPR（鋼板共振吸音）{_KIND}：第三階段的合分是六類加起來的，"
              f"其中「低頻頻響」那一類{low_frequency}，所以這一跑的數字都只能參考。")
    sentence = f"{'、'.join(walls)}有 VPR：這一跑的分數只能參考"
    return {"sentence": sentence, "why_label": "為什麼", "why": f"{reason}{_WHY}。"}


class PurposeNotRegistered(ValueError):
    """方案用途不在品質登記簿第一階段那幾段裡（方案模型只要求非空，#1223-a）：查不到低頻頻響那一類算到哪裡，第三階段
    那一句判斷不了。訊息是預覽拒收那一句；``block`` 是每一跑「注意」改講的那一格（鍵同 :func:`stage_three_block`）。"""

    def __init__(self, walls: Sequence[str], registered: Sequence[str]) -> None:
        # 畫面上的字不講內部用語、不叫人手改檔（#1468 結果頁線審查第 1 條）：只白話列出登記過的用途。用途的名字照比較頁
        # 那樣印（src/aosr/gui/compare_view.py 的 ``LABELS.get(purpose, purpose)``：有給人看的名字印名字，沒有印用途本身）。
        names = "、".join(f"「{LABELS.get(name, name)}」" for name in registered)
        reason = (f"{'、'.join(walls)}有 VPR（鋼板共振吸音）{_KIND}，但這份方案的「方案用途」沒有登記，"
                  f"查不到「低頻頻響」那一類算到哪裡，判斷不了這一跑的分數能不能信。登記過的用途只有：{names}。")
        super().__init__(reason)
        self.block: dict[str, object] = {"sentence": f"{'、'.join(walls)}有 VPR：判斷不了這一跑的分數能不能信",
                                         "why_label": "為什麼", "why": reason}


def scheme_stage_three_block(scheme: Scheme, ruler: SearchRuler | None = "current") -> dict[str, object] | None:
    """一份方案的第三階段那一格（預覽、每一跑共用；預覽還沒跑，照這一版的尺）；沒命中回 None，而且不讀品質登記簿。用途沒登記丟
    :class:`PurposeNotRegistered`（看得懂的拒收），不讓查登記簿的 KeyError（查無鍵）一路變成 500。"""
    walls = scheme_walls(scheme)
    if not walls:
        return None
    registry = load_quality_targets(config_path("quality_targets.toml"))
    registered = [section.name for section in registry.stage_one_sections]
    if scheme.purpose not in registered:
        raise PurposeNotRegistered(walls, registered)
    return stage_three_block(walls, registry, scheme.purpose, ruler)


def improvement_block(walls: Sequence[str], costed: Mapping[str, bool], in_total: Mapping[str, str], registry: QualityTargets,
                      purpose: str, labels: Mapping[str, str]) -> dict[str, object] | None:
    """「改善多少」表旁邊那一格：句子、「為什麼」、標籤都是結果頁那一份（:func:`result_block`），不另寫字。
    ``costed``：類別 → 這一列有沒有受影響的數字（照表上的順序；同一邊既有這類構造又有數字才算，#1223-b，由呼叫端
    :func:`aosr.gui.zone_result.improvement` 算好）；``in_total``：算進總分的類別 → 總分那一列印的名字
    （沒有總分列就是空的）；``labels``：類別 → 那一列印的名字。``rows`` 是要標的列（列上印的名字）：被標的類別，
    其中有任何一類算進總分，總分那一列也標。一面都沒有就回 None，而且不讀界線。"""
    block = result_block(walls, {category: "costed" if has else "unavailable" for category, has in costed.items()},
                         registry, purpose)
    if block is None:
        return None
    marked = block.pop("categories")
    assert isinstance(marked, list)
    totals = list(dict.fromkeys(in_total[category] for category in marked if category in in_total))
    return {**block, "rows": [*(labels[category] for category in marked), *totals]}
