"""結果頁的明細（第二層以下）一開始收著（#1342 04）；考明細內容的舊考卷先記成打開（同一台瀏覽器記住的看法）。"""
from __future__ import annotations

RESULT_MORE_OPEN = "try { localStorage.setItem('aosr-result-more', 'open'); } catch { /* 記不住就照預設收著 */ }"
