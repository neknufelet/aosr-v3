"""網頁開搜尋、建替身交給命令列的那一份方案快照，與 03 頁底問「要不要重建計算資料」用的那一份，同一套補法（#2010 第 1 輪 F2）。

補兩樣（方案檔本身不改）：沒填低頻軸的補正式擺位搜尋軸；切了角、斜牆沒自己給材質的照這一刻側牆的初始材質寫上。
格子代號吃這兩樣（:func:`aosr.gui.surrogate_slots.slot_document`），草稿不照這一套補，就跟存好的那一份算出不同的格子。
"""
from __future__ import annotations

from pathlib import Path

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_three_plan import pinned_corner_materials


def snapshot_scheme(scheme: Scheme, capabilities: Path) -> Scheme:
    """補好的那一份；兩樣都不用補就原樣交回同一個物件（呼叫的人照這一點判斷要不要重寫快照文字，原檔位元組不動）。"""
    if scheme.scene.low_frequency_axis is None:
        # 方案輸入頁沒有低頻軸這一格，網頁新存的方案是空的；網頁開的搜尋與替身一律用正式擺位搜尋軸（每八度 48 點，
        # 決策紙 shared-search-flow-v1-stage-two-subset.md 第四節），交給命令列的快照也寫上它（#1348）。方案檔本身不改。
        # 那張紙「拍板」一節老闆另說第三階段材料最佳化要另外列一項驗證、不直接套用擺位搜尋的結論；第三階段先沿用同一條軸
        # （替身頻率軸照舊從方案的低頻軸起算），換不換軸等那一項驗證。#831 追的是細算發現漏峰或名次翻轉後怎麼回頭修
        # （實驗二暫緩），不是選軸本身。
        scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(
            update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})})
    # 非長方形房間（#1403 第四刀 e3）：沒自己給材質的斜牆照這一刻側牆的初始材質寫進快照，第三階段換側牆時斜牆不跟著換。
    # 建替身與開搜尋都從 GradientJobs.inputs 拿快照，兩邊同一份；03 頁底的草稿也走這裡，才跟存好的那一份算出同一個格子。
    return pinned_corner_materials(scheme, capabilities=load_capabilities(capabilities),
                                   directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
