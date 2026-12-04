<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHNDGTEXFPgAtimwMAdJcpyJ)_

Refs #1612、#1625

疊在 #1625 上面（分支從 #1625 的 head 長出來）：#1625 先合，這一支的差異才只剩下面這幾行。

> **數值只差捨入：** 尺、門檻、殘差上限一個都沒動。物理、模態、有限元素三份身分的引入閉包不含 `fem_reduced`，身分不變；固定材料核對的程式身分會換（改到它閉包裡的 `fem_reduced`），舊替身下次開跑會重核一次固定材料，這是改到那一支都會換的。

## 做了什麼
替身每算一個頻點都要組 `K − k²M + Σ c_w B_w`。係數 `c` 是複數、邊界矩陣 `B` 是實數，原本直接 `np.tensordot(c, B)`：numpy 會先把整份邊界矩陣（面片 × 秩²）升成一份複數副本，109 房秩 2811 時每次多配 1.6 GB。

新函式 `boundary_sum`（`src/aosr/physics/fem_reduced.py`）改成實部、虛部各乘一次實數矩陣，跟顯卡那條（`fem_reduced_jax`）早就用的做法一樣。用在兩處：
- `reduced_pressure`：留出驗證、固定材料核對、各處用 numpy 算替身聲壓都走這裡。
- `_Build.residual`：建模貪婪量候選殘差。

## 為什麼
#1625 的 109 房重現跑抓到：固定材料核對每組從約 100 秒變成 300～600 秒，py-spy 式堆疊三次都停在 `reduced_pressure` 的 `np.tensordot`。機器記憶體零碎時，每次配那 1.6 GB 核心都停下來整理記憶體（10 秒內 3,546 次、全失敗）。同樣狀態下改動之前的替身也一樣慢，跟 #1625 無關。單點實測：當下狀態同一個 `tensordot` 1.4～2.7 s，關掉大分頁要求 1.0～1.1 s。雲端實測（不零碎）秩 2000、13 面片：0.246 s → 0.064 s。

## 驗
- 新考卷 `tests/engine/test_fem_reduced_boundary_sum.py`：
  - `boundary_sum` 對原本的複數 `tensordot` 只差捨入（13 面片、1 面片、0 面片）。
  - `reduced_pressure`（牆面＋斜牆兩份邊界矩陣）與整支小建模（會量候選殘差的設定，長方體分區與有斜牆的房間各一題）跑完，`tensordot` 一次都沒拿到複數；聲壓對原本的算式只差捨入。
  - 故意改回複數 `tensordot`（聲壓、建模殘差、建模殘差的斜牆那一項，三處各一次），對應的考卷都紅。
- 相關考卷 `test_fem_reduced*.py`、`test_fem_zones.py`、`test_frequency_batch*.py`、`test_dense_threads.py`、`test_shared_readback_bitwise.py`、`test_surrogate_*.py`、`test_material_gradient*.py`、`test_zone_range_search.py`、`test_holdout_score*.py`、`test_parallel_full_solves.py` 綠（含建模起點控制組逐點相同、留出驗證逐位對照組）；ruff 與規矩檢查除了要上網或要雲端收據的幾支以外都是 0。
- 審查：另一個模型唯讀審一輪，沒有高風險。低風險已修：係數給串列也收（先 `np.asarray`）、單面片那一題原本把唯一的係數設成 0 等於沒考、建模殘差的斜牆那一項補考卷。說明、沒改：非有限係數的 NaN／inf 分布跟原本不同（阻抗檢查已擋 Z=0，走不到）；邊界矩陣不連續時 `tensordot` 會複製一份實數的（兩個來源都是連續的）。
