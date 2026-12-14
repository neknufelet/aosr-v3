# 相關考卷建議

先提交要比較的改動，再從倉庫執行。

```sh
uv run --locked python -m governance.test_picker --base origin/main --head HEAD
```

這是建議清單，不取代推前必跑。輸出列出考卷本身、相關考卷與慢速考卷，並逐支列出改到的檔案與選入理由；同一種關係只印一條最短的經由路徑。推前必跑照 [五席流程](../../docs/decisions/five-seats.md) 執行。慢速考卷由驗收者照該流程處理。

- 離開碼 0 表示每條提交差異都有判斷。
- 離開碼 1 表示本機建議清單不夠，交雲端全套。全域檔與找不到關係的檔都會逐一列出。若目標是目前檢出的提交，未提交路徑也會列出。
- 離開碼 2 表示工具自壞，例如 Git 參照找不到、人工對照無效或程式沒料到的錯誤。

工具讀取共同祖先與目標兩棵 Git 樹。Python 匯入、考卷與輔助檔、探針字串、資料路徑、決策紙行號、資源檔名及檔名相近的關係每次重建。底線開頭的輔助檔整條往下追；被別支考卷匯入的 `test_*.py` 也往下追，但經過它之後只再收考卷樹裡的 Python 檔，它匯入的程式、資源與資料不算到匯入者頭上（那支考卷自己會因直接關係入選）。刪除與改名可以沿差異起點的關係找到目標仍存在的考卷。版控的 [人工對照表](mapping.toml) 補上共用頁面、間接讀檔與掃描整棵樹等關係。每個樣式都要個別命中現存檔。寫 `scan = true` 的列是「掃描整棵樹」的考卷：照樣列入清單，但不算替改到的檔找到使用者，沒有其他關係的檔仍判不認得。內建表以工具所在工作樹驗證，指定 `--mapping` 時以比較兩端的檔案聯集驗證。樣式區分大小寫，`*` 可以跨目錄。

明列可忽略的說明文件有 `README.md` 和 `docs/archive/`、`docs/cairn/` 下的 Markdown。已對到考卷的說明文件仍照關係列入。靜態判讀能辨識寫出來的關係。執行時才拼出的路徑或模組名，可在人工表補上。

## 估時

`--timing <檔案>` 讀取 `verify` 的 `timing-history` 工作輸出的 `snapshot` JSON，或直接沿用環境中的 `AOSR_TIMING_SNAPSHOT`。同一份快照可重跑及比較，輸出附來源跑號與提交。題秒是歷史雲端逐題時間的加總。本機排隊、啟動、測試收集與平行執行會影響實際用時。沒有時間資料的檔案會標「無估時」。

可用現有的 `governance.status.shard_history` 取得相同格式。以下在已用 `gh` 登入的 AOSR 工作樹執行，事件檔使用欲參考的主線推送事件（讀取 `before`）或合併請求事件（讀取 `pull_request.base.sha`）。

```sh
tmp=$(mktemp -d)   # 先把事件 JSON 寫進 "$tmp/event"
GITHUB_REPOSITORY=neknufelet/aosr-v3 AOSR_DEFAULT_BRANCH=main \
  GITHUB_EVENT_PATH="$tmp/event" GITHUB_OUTPUT="$tmp/output" \
  uv run --locked python -m governance.status.shard_history
sed -n 's/^snapshot=//p' "$tmp/output" | tail -n 1 > "$tmp/snapshot"
uv run --locked python -m governance.test_picker --timing "$tmp/snapshot"
```
