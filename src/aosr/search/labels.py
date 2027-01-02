"""搜尋報告與網頁共用的中文對照；報告既有文字不變。"""

from collections.abc import Mapping
from typing import Literal

from aosr.geometry.plan_walls import BACK_LEFT, FRONT_LEFT
from aosr.geometry.shoebox import Room
from aosr.search.layout import PLAN_QUANTITIES, plan_from_cells
from aosr.search.sampler import RankingZone
from aosr.scoring.scheme import SpeakerSetup
from aosr.geometry.report_plan import plan_limits
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.three_lane_crossover import CROSSOVER_LOWER_FLOOR_HZ
from aosr.reporting.display import (
    FURNITURE_FACES as FURNITURE_FACES, LISTENING_POINTS as LISTENING_POINTS, SPEAKERS as SPEAKERS,
)

STAGE_ONE_REFINE_STATES = {"not_started": "未開始", "selected": "進行中", "done": "完成",
                          "interrupted": "中斷", "failed": "失敗"}

# 喇叭設定的欄名與選項只有這一份；輸入頁、比較頁、搜尋頁與報告共用。
SPEAKER_SETUP = {
    "speaker_setup": "喇叭類型與擺法", "kind": "喇叭類型", "mount": "喇叭擺法",
    "cabinet": "喇叭箱體", "representative": "代表模型",
    "bookshelf": "書架喇叭", "floorstanding": "落地喇叭",
    "stand": "腳架", "desk": "桌面", "floor": "地面",
    "representative_model": "代表模型，非實際型號", "actual_model": "實際型號",
    "width_m": "箱寬", "depth_m": "箱深", "height_m": "箱高",
    "acoustic_center_behind_front_m": "聲學中心離前面板",
    "acoustic_center_above_bottom_m": "聲學中心離箱底",
}


FLOORSTANDING_DATA_NOTE = "資料只有 KEF 與 Arendal 兩家公開高音高度"
SEAT_LOCKED_NOTE = "座位：鎖定在原方案主位，只搜離前牆與間距，聆聽距離由座位推出"


def speaker_setup_text(setup: SpeakerSetup) -> str:
    """主對話定的搜尋喇叭一行；尺寸只讀方案自己的五格。"""
    cabinet = setup.cabinet
    model = SPEAKER_SETUP["representative_model" if setup.representative else "actual_model"]
    return (f"喇叭：{SPEAKER_SETUP[setup.kind]}、放{SPEAKER_SETUP[setup.mount]}（{model}）；"
            f"箱體 寬 {cabinet.width_m} × 深 {cabinet.depth_m} × 高 {cabinet.height_m} m，"
            f"聲學中心離箱底 {cabinet.acoustic_center_above_bottom_m} m"
            + (f"；{FLOORSTANDING_DATA_NOTE}" if setup.kind == "floorstanding" and setup.representative else ""))

# 家具決策紙第 12 條原文；不算原方案，但 B4 搜尋照跑。
BASELINE_BLOCKED_TEXT = "原方案不符合擺位要求"
BASELINE_BLOCKED = "direct_path_blocked"

STABILITY_SHIFTS = {
    "speakers_forward": "喇叭向前", "speakers_backward": "喇叭向後",
    "speakers_outward": "喇叭各向外", "speakers_inward": "喇叭各向內",
    "seat_forward": "座位向前", "seat_backward": "座位向後",
    "seat_left": "座位向左", "seat_right": "座位向右",
    "ear_up": "耳高向上", "ear_down": "耳高向下",
    "acoustic_center_up": "聲學中心向上", "acoustic_center_down": "聲學中心向下",
}
STABILITY_OUTCOMES = {
    "unplaceable": "擺不出來", "placement_requirement_failed": "移位後不符合擺位要求",
    "excluded": "淘汰", "not_evaluated": "未評估", "not_comparable": "不能同表", "scored": "有分數",
    "ready": "可以算",
}
STABILITY_FACING_MISMATCH = "面向不同"
STABILITY_FLAGS = {"model_discontinuity": "家具反射變化大", "out_of_spec": "超出規格",
                   "outside_search": "超出搜尋範圍", "search_range_not_checked": "未判搜尋範圍"}
STABILITY_EVENTS = {"appeared": "這條反射變強", "disappeared": "這條反射變弱"}
STABILITY_CROSSOVERS = {"hard": f"{FEM_GEOMETRIC_CROSSOVER_CAP_HZ:g} Hz 硬切", "legacy": "上一代接法",
                       "wide": f"{CROSSOVER_LOWER_FLOOR_HZ:g}～{FEM_GEOMETRIC_CROSSOVER_CAP_HZ:g} Hz 平滑"}
IDENTICAL_CROSSOVER_REASON = "與正式接法逐點權重相同，不算另一種比較"
STABILITY_CROSSOVER_INCOMPLETE = "交接敏感度摘要未完成，各接法第一名不能用"
STABILITY_MINIMAX_INCOMPLETE = "最差情況不完整"
STABILITY_STATES = {"running": "進行中", "done": "完成", "skipped": "跳過", "failed": "失敗", "stopped": "停止"}
STABILITY_IDENTITIES = {"physics_identity": "物理身分", "program_fingerprint": "整支程式指紋",
                        "purpose_settings": "評分設定"}
PARAM_LABELS = {"front_distance": "喇叭離前牆", "spacing": "兩支喇叭間距", "listening_distance": "聆聽距離",
                "room_Lx": "房間長（x 向）", "room_Ly": "房間寬（y 向）", "room_Lz": "房間高",
                "plan_side_front_inset": "側牆前端內推", "plan_side_back_inset": "側牆後端內推",
                "plan_front_corner_end": "前角斜牆沿前牆", "plan_front_corner_side": "前角斜牆沿側牆",
                "plan_back_corner_end": "後角斜牆沿後牆", "plan_back_corner_side": "後角斜牆沿側牆",
                "cloud_tilt": "天雲前後傾角（靠喇叭那端往下為正）"}
STABILITY_LIMITATION = "只移單一個量（單軸），不證明整個 ±2 公分範圍都穩；±2 公分是穩定性測試範圍，不是施工公差；喇叭跟著移位後的主位重新對準"
STABILITY_MODEL_NOTE = "家具反射變化大：挪 ±2 公分時，某條家具反射的振幅（相對直達、八度平均）變化達一成；板邊照頻率漸變，仍是近似，不直接當成真實聲音的變化"


def trial_label(number: int | None) -> str:
    return "原方案" if number is None else f"試算 {number}"

SEARCH_STATES = {
    "running": "進行中", "converged": "達到停止條件", "budget_exhausted": "因預算停止",
    "user_stopped": "使用者停止", "failed": "失敗", "interrupted": "中斷",
    "paused_time_limit": "因單題時間上限暫停",
}
REFINE_STATES = {
    "not_started": "未開始", "running": "進行中", "stopped": "已停",
    "failed": "失敗", "interrupted": "中斷",
}
REFINE_STOP_REASONS = {
    "stable": "細算第一名連續一段沒被換掉", "refine_budget": "用完細算上限",
    "candidates_exhausted": "沒有候選可以再細算", "user_stopped": "使用者停止",
}
COUNT_REASONS = {
    "floor_area_below_minimum": "地板面積不足", "plan_wall_too_short": "房型有牆太短",
    "plan_wall_too_long": "房型有牆太長",
    "openings_do_not_fit": "門窗放不進這間房", "seat_too_close_to_rear_wall": "座位離後牆太近",
    "cabinet_outside_room": "箱體越界", "wall_gap": "離牆間隙不足",
    "cabinets_overlap": "箱體重疊", "cabinet_in_keep_out": "箱體進入禁區",
    "seat_in_keep_out": "座位進入禁區", "seat_outside_room": "座位越界",
    "receiver_in_cabinet": "座位點在喇叭箱體裡", "receiver_ahead_of_speakers": "座位點在喇叭連線前方",
    "outside_speaker_area": "喇叭超出可用區", "listening_distance_out_of_range": "型號適用聆聽距離超出範圍",
    # 「不符合擺位要求」是家具決策紙第 12 條原文；冒號後半句與家具擺放錯整句是主對話定（#559 第七支第一步），老闆可改。
    "direct_path_blocked": "不符合擺位要求：直達路徑被家具擋住",
    "furniture_placement_invalid": "家具擺放不合法：超出房間、間隙不足，或喇叭、座位在家具裡",
    # 主對話定，老闆可改；腳架柱體是第 8 條「箱體下方保留空間」的主對話判讀。
    "cabinet_in_furniture": "箱體穿入家具", "cabinet_off_table": "箱體超出桌面",
    "stand_space_occupied": "腳架下方有家具",
    # 主對話定，老闆可改；共用搜尋紙二.1 延伸到跟著主位走的家具，固定天雲不判。
    "furniture_in_keep_out": "家具進入禁區",
    # 三個區名的鍵拿排名區的列舉值，不另打字串（#615 就是鍵對不上把區數全算成未辨識）。
    "base_angle_out_of_range": "水平夾角超出範圍", RankingZone.ELIMINATED.value: "淘汰",
    RankingZone.UNASSESSED.value: "未評估", RankingZone.INCOMPARABLE.value: "不能同表",
}


def counts_text(counts: dict[str, int]) -> str:
    """原因或區的數量：不認得的保留代碼，不能冒充已辨識。"""
    return "、".join(f"{COUNT_REASONS.get(key, f'未辨識原因（{key}）')}：{value}"
                    for key, value in counts.items()) or "沒有"


def plan_cells_text(meters: Mapping[str, float], front_wall: Literal["x0", "xL", "y0", "yL"] | None) -> str:
    """報告裡一題的房型（#1403）：帳本記了房型六格才寫，左右對稱只寫一邊；六格全零寫長方形，其餘只列不是零的格（公尺）。

    有給格、幾何卻當沒切的角（只給一條腿、或斜牆短於最短牆長）照實註明，不讓報告把沒切的角寫成切了；
    判角要知道前牆是哪一面（``front_wall``），不知道（None）就不註。
    """
    if not all(name in meters for name in PLAN_QUANTITIES):
        return ""
    cells = [f"{PARAM_LABELS[name]} {meters[name]:.3f}" for name in PLAN_QUANTITIES if meters[name]]
    if not cells:
        return "；房型（左右對稱，公尺）：長方形"
    return "；房型（左右對稱，公尺）：" + "、".join(cells) + (_uncut_text(meters, front_wall) if front_wall else "")


def _uncut_text(meters: Mapping[str, float], front_wall: Literal["x0", "xL", "y0", "yL"]) -> str:
    room = Room(meters["room_Lx"], meters["room_Ly"], meters["room_Lz"])
    try:
        plan = plan_from_cells(meters, front_wall)
        drawn = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} if plan is not None else set()
    except ValueError:
        return ""  # 牆太短的題不會進報告的名次；量不出來就不加註
    given = {FRONT_LEFT: ("前角", "plan_front_corner_end", "plan_front_corner_side"),
             BACK_LEFT: ("後角", "plan_back_corner_end", "plan_back_corner_side")}
    uncut = [label for corner, (label, *names) in given.items()
             if any(meters[name] for name in names) and corner not in drawn]
    return f"（{'、'.join(uncut)}只給一邊或斜牆太短，當沒切）" if uncut else ""

