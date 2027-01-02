"""報表能量欄的參考基準文字：每一種能量相對哪個點源、哪幾路相加（票 #316）。

四件事的通用詞彙、數值界限與寫進 schema 的小工具住 :mod:`aosr.geometry.report_facts`（#2206 第二批），這裡不轉手。

**參考基準怎麼判的（每一條都回得到程式或決策紙；沒把握的照實寫在值裡）。**

* 幾何路的**早期**能量欄是相對量：``docs/decisions/engine-stages-three-to-ten-then-three-optimization-stages.md`` 定
  「直達能量是直達那一條壓力的模平方」，而 ``path_pressure`` 沒有音源強度因子
  （``src/aosr/physics/amplitude.py``：``(1/dist)·refl·exp(−iωτ)``），距離單位是公尺
  －－所以是「單位振幅點源、距離 1 公尺處壓力為 1」的相對基準，不是帕（Pa）。
* 反射／干涉是同一條基準上的**分項**（反射為交接階數 K 以內、逐階乘過 ``(1−s)^{k/2}`` 的
  壓力同調和的模平方，干涉為直達與那個同調和的交叉項），可以為負；不是各自的絕對值。
  **散射留存已經在這兩欄裡面**（票 #337 逐階分工），讀的人不要再乘一次 ``1−s``。
* 有限元素欄是 ``4π`` 點音源的同一個 ``|p(1 m)| = 1`` 家族：``blueprint/fem_fenics_problem.json``
  的 ``physics.source_strength = "4*pi"``，與 ``src/aosr/physics/fem_helmholtz.py`` 的
  ``POINT_SOURCE_STRENGTH`` 同值。整包的共用基準寫在 ``src/aosr/config/source_reference.py``
  的檔頭（單位振幅點源、``|p(1 m)| = 1``）。**它與幾何路的逐位對齊沒有機器在守、這一版
  沒有對過**（交接檔「要查」那一條記著同一件事），所以欄上寫的是「對齊未驗」——**不是**
  說兩路的基準定義不同。
* 晚期能量帶 ``4π``，而那個 4π 是**換算到共用基準**的因子（``source_reference`` 檔頭：
  手冊的擴散場密度 ``4/R`` 以單位聲源功率為基準，換到單位振幅點源要乘 4π），不是另一把尺：``src/aosr/physics/late_energy.py`` 的 ``_raw_energy_and_orders``
  **回傳的是** ``DIFFUSE_MONOPOLE_4PI · 4 · mean_reflected``；但欄上**不是那個值本人**——
  ``solve_late_energy`` 那條路再乘一次 ``_eyring_ratio(alpha_bar)`` 才得到
  ``late_reverberant_energy``（``guarded / -log1p(-guarded)``，只有 ``alpha_bar`` 趨近 0
  時才等於 1）。逐階分工之後（票 #337）這一欄又不是那個總量本人：
  ``solve_late_energy_by_order`` 把同一份解按反射階數拆成 ``A_k`` 與 K 階以上的尾巴
  （正規化與 Eyring 比值同一條），``geometric_lane._late_share_energy`` 取的是
  ``Σ_{k≤K}[1−(1−s)^k]·A_k + (E_late − Σ_{k≤K}A_k)``——晚期混響**交給幾何路的那一份**，
  頻帶表再對帶內細軸點取平均。
* ``geometric_energy``／``geometric_contribution``／``total_energy`` 是**混合基準**：
  ``geometric_lane._geometric_energy`` 是報表四欄相加（直達＋反射＋干涉＋晚期，逐階分工
  之後這四欄相加就是 ``E_geo``）——含帶 4π 的晚期項；
  ``three_lane_report._band_contributions`` 的 ``geometric_contribution`` 同樣把
  ``w_geo·晚期`` 加進去；``total_energy``（``three_lane_report.py``：
  ``fem_contribution + geometric_contribution``）再把有限元素那一路加進來。三路名義上
  共用同一個基準，**但跨方法的數值對齊沒有機器在守、這一版沒有對過**，所以這三欄寫的是
  「相加而來、對齊未驗」，也不是已校準的絕對聲壓級。
* ``top.reflection_order_k`` 是這一跑幾何路與晚期混響的交接階數 K（決策紙要求報表把當次
  用的 K 印出來）；票 #341 之後它可以由輸入檔那一格 ``reflection_order_k`` 給，沒給才是
  產品設定 ``config.three_lane_crossover.REFLECTION_ORDER_K``。兩種來源都不是量出來的數。
* 權重、散射無因次；聲速、密度、阻抗、體積、時間與頻率是絕對值（有量綱）；計數與欄名、
  狀態、原因這些格子走上面那一族「沒有基準（只是⋯⋯，不是量測值）」。
* ``f_s_hz`` 是 ``2000·sqrt(mean(T60 at 500/1000 Hz)/V)``（``src/aosr/physics/crossover.py``）；
  那兩個中頻帶的頻率值從產品設定 ``config/three_lane_crossover.SCHROEDER_T60_BANDS_HZ`` 讀，
  這個檔不抄一份（會漂進 schema 檔）。
* ``room_volume_m3`` 是房三軸長相乘；``schroeder_band_count`` 是餵進 Eyring 的中頻帶數
  （``SCHROEDER_T60_BANDS_HZ``）——這一格是「用了幾個帶」，不是哪兩個帶。
* capability 那四格照 ``capability_report.capability_line`` 的四格原樣收：頻率範圍兩端、
  輸出欄清單、狀態、收據。``status`` 是表上那一條本人，不是抽出來的字串。
* ``surface_zones_by_wall`` 是每面整面一區的構造設定；與舊六個固定阻抗恰好給一個，
  全固定時正規化成舊欄位。材料各層有量綱參數，清單本身屬非量測設定。
* ``construction_notes_by_wall`` 是三路實際求值留下的材料適用範圍說明；不是量測值。
* ``description`` 這一類文字格只是把「上面那些數字在什麼基準上」寫成人話帶出去，
  不是另一套數字；四件事本身住在 ``json_schema_extra``。

**失敗分三種（票上的原話；這一版做到前兩種）。**

1. 求解失敗整份往上冒：這一層不攔任何求解例外，命令列照樣回 2。
2. 某個指標算不出來就保留其他結果並帶原因：T20／T30 今天已經是這個形狀，輸出模型把它寫成
   規則－－值空必須有原因、有值又不准給原因（:meth:`ReportOutput._decay_values_carry_reasons`）。
3. 最佳化目標缺值：最佳化還沒進來，這一版不做。**缺值不准變成分數**：目標欄缺值時不准當 0 分、
   也不准沿用上一個值，形狀等最佳化真的進來再定。
"""
from __future__ import annotations

from typing import Final


# ── 參考基準的文字；每一條的出處寫在檔頭，沒把握的照實寫 ────────────────────────
RELATIVE: Final[str] = (
    "單位振幅點源、距離 1 公尺處壓力為 1 的相對能量（|p(1 m)|=1；路徑壓力不含音源強度"
    "因子，欄位不是帕）；全向時 D=1，解析近似時每條路徑複數聲壓先乘離軸倍率 D，"
    "正前方仍為 1；交接下緣以下的幾何欄位也帶 D"
)
FEM: Final[str] = (
    "4π 點音源、|p(1 m)|=1 的同一家族（題目檔 source_strength=\"4*pi\"）；與幾何路的逐位"
    "對齊沒有機器在守，這一版沒有對過"
)
# 逐階分工（票 #337）之後，反射與干涉兩欄已經含散射留存：讀的人不要再乘一次 1−s。
REFLECTED: Final[str] = (
    RELATIVE
    + "。這一欄是交接階數 K 以內、逐階乘過 (1−s)^(k/2) 的鏡面同調和模平方 "
    "|Σ_{k≤K}(1−s)^(k/2)·p_k|²；解析近似時 p_k 已逐路徑乘 D 再相加；"
    "散射留存已經在裡面"
)
INTERFERENCE: Final[str] = (
    RELATIVE
    + "。這一欄是直達與那個逐階縮放同調和的交叉項 "
    "2·Re(p_direct·conj(Σ_{k≤K}(1−s)^(k/2)·p_k))，可以為負；解析近似時直達"
    "與反射的複數聲壓都先逐路徑乘 D；散射留存已經在裡面"
)
LATE: Final[str] = (
    "晚期混響交給幾何路的那一份（不是晚期混響總量）："
    "Σ_{k≤K}[1−(1−s)^k]·A_k + (E_late − Σ_{k≤K}A_k)，也就是 K 階以內被散射掉的那一份"
    "加上 K 階以上那一整段尾巴。A_k 來自 late_energy.solve_late_energy_by_order，"
    "正規化與 Eyring 比值跟總量同一條：raw_energy（＝4π × 4 × 平均反射場）再乘一次"
    " _eyring_ratio(alpha_bar) 比值（late_energy.py 的 late_reverberant_energy），"
    "頻帶欄再對帶內細軸點取平均——不是 raw_energy 本人。全向時 g=1；解析近似時"
    "整份晚期能量只乘一次 g，正前方固定時 4π 換算的有效功率是 4π·g；"
    "K 階以內被散射掉的那一份按房間平均 g 近似，不是逐路徑 D²"
)
ORDER_K: Final[str] = (
    "沒有基準（只是這一跑宣告的交接階數：輸入檔給了 reflection_order_k 就是那一個，沒給"
    "就是產品設定 three_lane_crossover.REFLECTION_ORDER_K，不是量測值）"
)
# 混合基準：掛這一格的三個欄位（頻帶表的 geometric_energy 與 geometric_contribution、
# 逐點表的 geometric_energy）都不是單一幾何基準，而是把兩路各自基準的東西加在一起。
# 各路名義上按同一個基準正規化（單位振幅點源、|p(1 m)|=1，見 src/aosr/config/source_reference.py）：
# 晚期擴散場本來以單位聲源功率表示，乘 4π 正是換算到那個共用基準的因子，不是另一把尺。
# 真正還沒有的是跨方法的數值對齊，所以下面兩句寫的是「意圖一致、對齊未驗」。
MIXED: Final[str] = (
    "幾何路報表四欄相加（直達＋反射＋干涉＋晚期，逐階分工之後四欄相加就是幾何能量）；"
    "兩路名義上同一個單位振幅點源基準（晚期那一路的 4π 是換算到該基準的因子），"
    "跨方法的數值對齊沒有機器在守、這一版沒有對過。全向照原值；解析近似時早期"
    "逐路徑複數聲壓乘 D、晚期能量乘 g，交接下緣以下的幾何欄位也帶 D；有限元素仍全向"
)
MIXED_TOTAL: Final[str] = (
    "有限元素那一路與幾何那一路相加；三路名義上同一個單位振幅點源基準，跨方法的數值"
    "對齊沒有機器在守、這一版沒有對過。全向照原值；解析近似時幾何路的早期複數聲壓"
    "乘 D、晚期能量乘 g；有限元素段仍全向。交接下緣以下的幾何欄位也帶 D，但"
    "總量的幾何權重為零。這一欄不是已校準的絕對聲壓級"
)
FRACTION: Final[str] = "無因次；功率互補權重，兩欄相加為 1"
# 交接頻率那一格的說明要把「哪兩個中頻帶」從產品設定讀，不把那些數字抄進這個檔。
F_S_REFERENCE: Final[str] = (
    "絕對值：由產品設定 ``three_lane_crossover.SCHROEDER_T60_BANDS_HZ`` 那兩個中頻帶的"
    "Eyring T60 與房間體積算出的交接頻率"
)
