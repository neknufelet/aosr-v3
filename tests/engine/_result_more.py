"""這台瀏覽器記住的看法，舊考卷先記成改版前的樣子（#1342）：
結果頁的明細（第二層以下）一開始收著（04），考明細內容的舊考卷記成打開；
01 房間開頁先看 3D（設計稿 v45），考平面圖的舊考卷記成平面圖（只在還沒記過時寫，考卷自己切過的照它切的）。"""
from __future__ import annotations

RESULT_MORE_OPEN = "try { localStorage.setItem('aosr-result-more', 'open'); } catch { /* 記不住就照預設收著 */ }"
PLAN_VIEW_PLAN = ("try { if (!localStorage.getItem('aosr-plan-view')) localStorage.setItem('aosr-plan-view', 'plan-xy'); }"
                  " catch { /* 記不住就照預設 3D */ }")
