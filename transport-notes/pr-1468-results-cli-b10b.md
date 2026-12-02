<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468

## 做了什麼

Astra 往前補審第九、十批記下的高風險問題，第二包：結果頁與施工清單的面積、命令列代號檔、替身涵蓋閘門、01 頁牆名預覽失敗。每一題先寫考題在主線上重現（紅），修完轉綠；修法經另一個模型審過（一輪審查、一輪修補、修補差異再複查一次）。

| 代號 | 主線上的樣子 | 修完 |
| --- | --- | --- |
| #1129 r1-3 | 命令列 `start --id-file` 指到方案檔或設定檔本身，整份方案 JSON 被換成一行代號 | 代號檔跟輸入同一個檔（含捷徑、符號連結）就拒收，什麼都不寫 |
| #1129 r2-N1 | 代號檔旁已經有同名暫存檔，被拿來寫再刪掉 | 暫存檔用不撞名的新檔（`mkstemp`），權限照 umask |
| #1120 r2-N1 | 施工清單照顯示名合併，6 mm 與 24 mm 圓孔板併成一行，面積全列在第一塊厚度底下 | 名字一樣、做法不一樣分兩行，各自的深度與面積；只看貼上去的層，同一做法貼在不同原牆照舊一行 |
| #1140 r2-N1 | 非長方形房間平面裁掉的區照樣算進摘要、逐區面積、施工清單 | 面積照裁過的算，裁光的區不算貼了東西；沒給材質的斜牆算進它那一側的牆；房間殼建不起來時照矩形算 |
| #1123 r1-2 | 命令列固定面只核它的家族範圍，10 cm 空腔或 10 cm 棉的成員照樣放行，替身在沒訓練過的地方評分 | 固定面那一份構造本身也要在訓練過的盒子裡：棉厚、空腔（沒有空氣層算 0）、棉加空腔總深度；舊替身路徑同樣核 |
| #1123 r2-N1 | 訓練說明寫 v2 卻缺涵蓋一節，被當舊替身放行 | v2 缺這一節是壞掉的說明，拒收 |
| #1135 r1-1 | 喇叭換位後牆名預覽沒拿到，欄位還寫著舊的「前牆」，填的值落到另一面牆 | 預覽失敗就退回中性牆名（x0、xL…），不留上一個房間的名字 |

#1129 r1-2（兩個網頁行程共用資料夾，舊停止請求抹掉接續步驟）判為誤報：資料夾鎖讓第二個網頁行程開不起來，同一行程裡停止與接續共用同一把鎖。

## 怎麼驗

- 新考題（修前紅、修後綠）：
  - `tests/engine/test_gui_search_jobs.py::test_cli_start_refuses_an_id_file_that_is_its_own_input`、`::test_cli_start_id_file_leaves_a_neighbouring_temporary_file_alone`
  - `tests/engine/test_result_first_layer.py` 四題：兩種厚度的板分兩行、裁掉的區、同一做法貼兩面原牆、沒給材質的斜牆
  - `tests/engine/test_surrogate_coverage.py::test_a_fixed_surface_construction_outside_the_trained_ranges_is_refused`、`::test_a_fixed_surface_construction_outside_the_trained_box_is_refused`、`::test_a_v2_note_without_its_coverage_section_is_refused`
  - `tests/engine/test_gui_wall_names_preview_failed_browser.py`
- 相關考卷本機全過：結果頁、施工清單、搜尋工作、替身涵蓋與建模、01 頁瀏覽器考題。

## 留給 #1468 的（審查記下、低風險）

- 不屬於任何家族的固定構造（例如慢考卷用的 `slotted_wood_typ9_absorber40_gap98`）不在涵蓋閘門裡核。
- 側牆切成矩形區時，沒給材質的斜牆面積掛在一個沒人讀的整面鍵上（這種方案本來就被拒收）。
- 房間殼建不起來改照矩形算時，整個被裁掉的區仍算面積。
- 固定構造剛好落在總深度上限（例如 0.1＋0.2 對 0.3）會因浮點差一格被拒，訊息印成「總深 0.3 m 超出上限 0.3 m」；跟訓練抽樣同一條規則，產品構造沒有踩到。
- 牆名預覽失敗退回中性名時，游標還停在牆面表單裡，畫好的標籤要等離開表單才換（跟預覽成功那條路一樣）。

## 畫面

施工清單：同一面牆兩區貼 6 mm 與 24 mm 圓孔板，修前併成一行、面積全在 6 mm 底下；修後兩行，各自的深度與面積（考題 `test_two_plates_of_different_thickness_are_two_rows_with_their_own_depth_and_area`）。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
