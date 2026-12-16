"""網頁幾個頁面共用的中文字樣：只是顯示用的對照表，不含任何判斷。"""
from __future__ import annotations

from aosr.reporting.display import (
    LABELS as _REPORT_LABELS, DIRECTIONS as DIRECTIONS, LISTENING_POINTS as LISTENING_POINTS, SPEAKERS as SPEAKERS,
    FURNITURE_KINDS as FURNITURE_KINDS, FURNITURE_FIELDS as FURNITURE_FIELDS,
    FURNITURE_MATERIALS as FURNITURE_MATERIALS,
    listening_point_label as listening_point_label, speaker_label as speaker_label,
)
from aosr.reporting.low_frequency_display import LOW_FREQUENCY_LABELS
from aosr.search.labels import SPEAKER_SETUP as SPEAKER_SETUP
# 各類結果主表的旗標白話：字住警語登記表（src/aosr/gui/caveats.py），這裡只是轉手給原本的使用者。
from aosr.gui.caveats import FLAG_TEXTS as FLAG_TEXTS
# 報表共用的字加上低頻頻響那一類自己的字（三項低頻尺，#1986）。
LABELS = {**_REPORT_LABELS, **LOW_FREQUENCY_LABELS}
# 聲源模型：跟輸入頁下拉選單的字一樣。
SOURCE_MODELS = {"product_default": "產品預設指向", "omnidirectional": "全向"}
# 低頻取樣軸。
LOW_FREQUENCY_AXES = {"search_octave_24": "舊搜尋軸（每八度 24 點）",
                      "search_octave_48": "搜尋軸（每八度 48 點）",
                      "verification_linear_1hz": "驗證軸（每 1 Hz）"}
# 喇叭：用聲道代號叫它。喇叭的 left 跟座位的 left（主位左方）是兩回事，名字要分得開。
# 六面牆：跟方案輸入頁表單上阻抗、散射兩排的牆名一樣（比較頁「改了哪裡」也用這一張）。
# 座標本身沒有前後左右：這張是座標名；畫面上跟著方案換成前後左右的由 wall_words 排（#1134），定不出前牆時退回這張。
WALLS = {"floor": "地板", "ceiling": "天花", "x0": "x 起點牆", "xL": "x 終點牆",
         "y0": "y 起點牆", "yL": "y 終點牆"}
# 房間長寬高：跟方案輸入頁表單上的欄名一樣。
ROOM_LENGTHS = {"Lx": "長 Lx（公尺）", "Ly": "寬 Ly（公尺）", "Lz": "高 Lz（公尺）"}
# 座位：主位加上周圍點方向的全名。代號沿用範例方案的座位代號（周圍點代號就是它的方向），
# 網頁只改座標、不改代號。


# 結果產物的計算狀態：清單字句、比較摘要裡的短名、頁首診斷警語只住這張表。
RESULT_RUN_LABELS = {
    "done": ("完成", "完成", ""),
    "none": ("完成（沒有計算紀錄）", "完成（沒有計算紀錄）", ""),
    "failed": ("失敗：內容可能不完整", "失敗",
               "這一筆計算回報失敗{exit_text}，結果檔雖然寫出來了，內容可能不完整；留著供診斷，不是正常完成的結果"),
    "stopped": ("已停止：內容可能不完整", "已停止",
                "這一筆計算被停止，結果檔雖然寫出來了，內容可能不完整；留著供診斷，不是正常完成的結果"),
    "running": ("計算中：結果檔還可能再變", "計算中",
                "這一筆還在計算中，結果檔還可能再變；不是正常完成的結果"),
}
RUN_EXIT_TEXT = "（離開碼 {code}）"
# 別頁、舊頁直接打模態工作的停止：不是開它的那一頁就拒收（審查 4a 06）。
MODAL_STOP_REFUSED_TEXT = "這份低頻模態診斷是另一份結果頁開的，這一頁不能停它；要停請回開它的那一頁"
# 停止請求的內文不是 JSON、沒帶或帶錯 result_id：白話拒收，不回解析器的技術字（審查 4a 06 補 B2）。
MODAL_STOP_UNSAID_TEXT = "停止請求沒說是哪一份結果頁送的，不能停；請在結果頁按停止"
# 一般計算還在跑、結果檔還沒寫出來時，結果頁那一行（2026-11-29 老闆按了「看結果頁」看到「伺服器回應 404」）。
RESULT_WAITING_TEXT = "還在算，算完這一頁會自己出來"
# 計算行程已經不在、結果檔也沒寫出來（伺服器或電腦重開過，收不到離開碼）：結果頁說這次計算狀態不明時的原因（審查 4a 19）。
RESULT_RUN_GONE_TEXT = "計算行程已經不在（伺服器或電腦重開過），結果檔沒有寫出來"
# 計算失敗、收得到離開碼、結果檔沒寫出來：結果頁那一句；代號與離開碼只進伺服器日誌（審查 4a 19 補）。
RESULT_RUN_FAILED_TEXT = "這次計算失敗了，沒有寫出結果"
# 使用者按了停止、結果檔沒寫出來：結果頁那一句；代號只進伺服器日誌（審查 4a 19 補）。
RESULT_RUN_STOPPED_TEXT = "這次計算被停掉了，沒有寫出結果"
# 結果頁按「回 01 改方案」時，現在存著的同名方案已經不是算這份結果的那一版（審查 4a 21）。
RESULT_SCHEME_CHANGED_TEXT = ("現在存著的「{name}」已經不是算這份結果的那一版（改過，或封存後另建了同名方案）；"
                              "01 會打開現在存著的那一份。確定要去就再按一次「回 01 改方案」")


def label_tables() -> dict[str, dict[str, str]]:
    """給網頁的顯示名稱表（/api/labels）：頁面只查表，查不到就顯示原代號。"""
    return {"speakers": dict(SPEAKERS), "listening_points": dict(LISTENING_POINTS),
            "speaker_setup": dict(SPEAKER_SETUP), "furniture_kinds": dict(FURNITURE_KINDS),
            "furniture_materials": dict(FURNITURE_MATERIALS),
            "furniture_fields": {key: f"{name}（{unit}）" if unit else name
                                 for key, (name, unit) in FURNITURE_FIELDS.items()}}
