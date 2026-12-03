<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHNDGTEXFPgAtimwMAdJcpyJ)_

Closes #1612
Refs #1590、#1591

## 做了什麼
建替身每次完整解都要組一份完整模型矩陣（K − k²M ＋ Σ 面片係數 × 邊界質量）。長方體（含分區）原本每次用稀疏矩陣一項一項相加，每加一項就重排一次非零位置。現在改成：
- 非零位置只排一次（K、M 與用到的每一項邊界質量的聯集），每一項先記好它每一格落在第幾格，之後每次只填數值。新模組 `src/aosr/physics/fem_full_pattern.py`，`FullSolver.system` 長方體那一條改走它。
- 非長方形房間（房間殼）本來就是固定非零位置，沒改。

## 數值與身分
- 矩陣逐位相同：非零位置、每一格實部與虛部的位元都一樣。每一格的加法順序照原本：先 K − k²M，再整面牆照 `Wall.all()`，再分區照面片清單的順序；係數算式照原本那一行。
- 唯一不同：某一格加起來剛好是 0 時，原本會把那一格丟掉，非零位置跟著變，解法器的錨定核對就報錯；現在留一格 0、位置不變。
- 輸入矩陣同一格存兩次就拒收（產品的矩陣都是每格一筆，核過）。
- 物理、模態、有限元素三份身分的引入閉包不含改到的模組，身分不變。固定材料核對的程式身分會換，這是改到那一支都會換的。
- 不動任何尺、不動殘差上限。

## 為什麼
#1590 實量（109 房分區 2×2，105,462 自由度）：顯卡一次完整解 0.53 s，CPU 組裝佔 0.24 s。雲端實量 82,531 自由度、不分區：一次組裝 0.14 s → 0.03 s。

## 驗
- 新考卷 `tests/engine/test_fem_full_pattern.py`：
  - 六面牆與分區房間、有剛性牆、純實數與複數阻抗、幾個頻率，都跟原本的組裝逐位比。把加法順序反過來，5 題就紅（本機做過變異）。
  - 非零位置只排一次，每次回的陣列不共用記憶體。
  - 阻抗檢查與「分區沒材料」照樣報錯。
  - CPU 解法器與平行工人的錨定核對：非零位置換了照樣擋下。
- `_parallel_full_solves_probe.py` 的 `errors()`：以前靠「零頻加起來是 0 被丟掉、位置換了」觸發錨定錯誤，現在不會再發生，改成考工人裡丟的 ValueError 原樣傳回。錨定核對本身改由上面兩題新考卷考。
- 相關考卷 `test_fem_full_gpu.py`、`test_fem_reduced*.py`、`test_parallel_full_solves.py`、`test_parallel_full_repairs.py`、`test_surrogate_fixed_build.py` 綠；ruff 與規矩檢查除了要上網或要雲端收據的幾支以外都是 0。
- 審查：另一個模型唯讀審一輪，沒有高風險。中風險兩條已修：CPU 錨定核對沒人考；「加起來剛好是 0」的例外要寫明。低風險已修三條：同一格存兩次要拒收、核對順序照原本、記憶體少存一份。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVpNNMWdD6Wmj91FkBU
