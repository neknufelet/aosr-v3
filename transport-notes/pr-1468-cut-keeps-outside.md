<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468.

## 修了什麼（Astra 再審記下、還沒人修的高風險項；每一條都先寫修前紅的考卷）

**切框不准動到框外（#1473 r1-1、r1-2、r2-N1）**
- 切牆重補時，新補的一塊跨過切之前兩個自動區，只認中心那一區：另一半默默換了材料、散射係數，或網頁記的做法與深度上限。
- 現在沿切之前自動區的邊切開，兩側材料、散射、做法不同就分兩塊（`zone_edit._kept_apart`）。
- 頁面把每一區記的做法一起送去切（`zone_settings`，只在有記的時候送，關掉時請求逐位不變）。
- 離邊不到最小邊的界線不切，免得剩一條窄條、整個框切不下去（審查第 1 條）。
- 考卷：`tests/engine/test_gui_zone_cut_keeps_outside.py`

**門窗被「選整面」選進去（#1473 r1-3、r1-4）**
- 內建的門窗歸在「牆面地面本身」那一組，現在照名稱、代號認成門、窗。
- 設計器做的窗要等限制檢查回來才認得出：判決還在路上時，「選整面」先等判決回來，等到最新的才算整面。
- 考卷：`tests/engine/test_gui_zone_opening_rename_browser.py` 末兩題

**材料頁存檔與刪除（#1472 r1-4、r1-5、r1-6、r2-N1＝#1473 r2-N2、#1473 r1-5）**
- 刪除帶清單那一列的版本（If-Match）。別的分頁刪了又用同一個代號建新的，舊清單按刪除回 409、不刪。
- 存檔途中又改了字，或存檔途中重開同一筆再改，回覆回來不再拿存好的那一份蓋掉草稿。
- 回覆 200 但內文斷掉：照按下去那一刻的代號找清單那一列的版本。找不到就記一個一定對不上的版本，下一次存會被擋、叫人重開，不會不帶版本整筆蓋過去。
- 設計器新增的回覆丟了、檔裡又找不到那一筆時，照講、不默默再建一次；人再按一次才建。
- 考卷：`test_gui_material_store_guards.py`、`test_gui_material_save_races_browser.py`、`test_gui_material_designer_recover_browser.py` 末一題

**存成方案重按蓋掉深度上限（#1471 r2-N1）**
- 新方案已經有設計設定，就不再拿這一跑的快照覆寫。
- 考卷：`test_gui_gradient_follow.py` 末一題

## 查證後不修
- **#1472 r2-N2「兩個網頁行程同時寫材料庫」是誤報**：網頁開機就獨占鎖住資料夾（`gui/__main__.py` 的 `hold_data_folder`，考卷 `test_gui_folder_lock.py`），第二個行程起不來。Astra 是在同一個行程裡開兩個 store 交錯重放出來的。
- **#1473 r1-6「25 cm 變 30 cm」**：要不要記住使用者填了跟材料庫一樣的數字，是產品決定，已請老闆選，這支不動。

## 留給 #1468
- 審查第 2 條：搬小一個畫的框，空出來的那塊中心落在舊框裡時，照舊框的材料補（主線就是這樣，不是這支帶進來的）。
- 審查第 3 條的另一半：限制檢查本身失敗時，設計器做的窗認不出來，「選整面」仍會選進去。

## 本機驗證（雲端 verify 才算數）
- 受影響的 24 支考卷檔（分區切框、鏡像、對稱、分區頁、材料頁、設計器、存成方案）：修補輪後 391 題全過（修補前 390 題全過）；最後一個小修（選整面等完再核一次頁面）後，選整面相關 15 題再跑一次全過。
- 規矩檢查：除了這台環境本身做不到的幾支（淺 clone、不能用 GraphQL、沒有全套收據），其餘全綠；型別、ruff 綠。
- 審查：獨立一位審了一輪，找到 1 條中、3 條低；3 條已修並複查差異，1 條是主線原本就有的，記在上面。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
