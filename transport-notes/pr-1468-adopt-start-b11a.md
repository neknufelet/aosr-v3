<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468

## 做了什麼

Astra 往前補審第十一批記下的高風險問題，修第三階段頁的「拿去算結果頁」（採用）與開跑：重按採用、別的分頁同時改存、匯出檔被換掉，都會讓結果頁算到另一份東西或丟掉使用者存的設定。每一題先寫考題在主線上重現（紅），修完轉綠；修法經另一個模型審過（一輪審查、一輪修補、修補差異再複查一次）。

| 代號 | 主線上的樣子 | 修完 |
| --- | --- | --- |
| #1108 r1-1 | 採用中斷後重按，只照方案名挑最晚的一般計算；使用者中間從首頁把同名方案改了數字再算，那一筆被永久記成這一跑的終點結果 | 一般計算的狀態檔記下「由哪一跑的採用開的」，重按只接回這種 |
| #1108 r1-3 | 重按採用把開跑那一刻的設計設定整份蓋回去，中斷之後存好的設計設定不見 | 設計設定只在這份新方案還沒有時才帶過去 |
| #1108 r2-N1 | 別的分頁另存同名方案剛成功，採用隨後整份換上，使用者存的內容不見 | 新方案用「目的檔必須不存在」的建法（跟一般存檔同一招），已經有人先建就核內容、不同就拒收 |
| #1108 r2-N2 | 採用直接讀匯出檔，不核終點檔記的 SHA-256；匯出檔事後被換，存成方案的就是另一份 | 對不上不收，什麼都不存、不開計算；終點檔沒記摘要另講原因 |
| #1108 r2-N3 | 這一跑的設計快照不見了，採用照樣成功，結果頁拿終點的牆當原牆、判成沒東西可比 | 缺快照就不收（網頁開的每一跑一定寫了快照） |
| #1108 r1-2 | 預覽只搜天花，另一分頁改成只搜地板並存檔，原分頁表單沒動、按開始就照開，搜的是地板 | 預覽回傳輸入版本（方案快照＋設計設定的 SHA-256），開跑帶回來核，對不上 409 不開；頁面照新內容重新預覽，拒收的原因留著，再按一次才開 |

## 怎麼驗

- 新考題（修前紅、修後綠）：
  - `tests/engine/test_gui_gradient_adopt_retry.py` 五題（r1-1、r1-3、r2-N1、r2-N2、r2-N3）
  - `tests/engine/test_gui_gradient_start_checked.py`（伺服器）、`tests/engine/test_gui_gradient_start_checked_browser.py`（頁面：拒收原因在重新預覽之後還在）
- 跟著改的考卷：終點檔假資料補上匯出方案的 SHA-256（`test_gui_gradient_follow.py`、`test_gui_gradient_browser.py`）；預覽回覆多一格 `input_version`（`test_gui_vpr_stage3.py`）；攔開跑的網址樣式要帶得到 `?checked=`（`test_gui_gradient_browser.py`、`test_gui_gradient_switch_browser.py`）。
- 相關考卷本機全過：第三階段工作、頁面、採用、VPR 第三階段。`test_gui_zone_backing_browser.py` 有一題在這台雲端機器上主線也紅（`/plan` 回錯），雲端 verify 為準。

## 留給 #1468 的（審查記下、低風險）

- 這版上線之前就中斷的採用，重按時認不得當時開的那一筆，會多開一筆一般計算（不會算錯數字）。

## 畫面

開跑被拒：開始鈕旁寫「方案或每一區的做法在預覽之後改過了（可能是別的分頁存的），這次沒有開跑；已照現在的內容重新預覽，看過再按一次」，房間圖照新內容改成「程式挑 1 區」（考題 `test_start_after_another_tab_changed_the_search_zones_is_refused_and_the_preview_redrawn`）。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
