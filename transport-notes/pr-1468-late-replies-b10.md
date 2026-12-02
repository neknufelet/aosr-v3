<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468

## 做了什麼

Astra 往前補審第九、十批記下的高風險問題，修 02 搜尋開跑頁、第三階段「建替身」那一格、搜擺位結果的晚到回覆，以及「不細算」整場判失敗。每一題先寫考題在主線上重現（紅），修完轉綠；修法經另一個模型審兩眼（一輪審查、一輪修補、修補差異再複查一次）。

| 代號 | 主線上的樣子 | 修完 |
| --- | --- | --- |
| #1130 r1-1 | 檢查之後別的分頁改存同名方案，開跑用另一組房間尺寸 | 檢查回傳方案版本（sha256），開跑帶 `?checked=`，對不上就 409 不開跑、重讀方案讓人再按一次 |
| #1130 r1-2 | 開跑成功後看著 B 按停止，停掉剛開的 A | 動作照畫著的那一份工作 |
| #1130 r1-3 | 重讀先失敗再成功，清掉剛填的表單 | 讀失敗不清掉已讀的方案 |
| #1130 r1-4 | 連讀同名方案，較早回覆晚到蓋掉新版房間 | 讀方案帶序號，舊回覆丟掉 |
| #1130 r2-B | A 等存檔時切到 B，直接開跑 B | 等完存檔發現換了方案就不開跑 |
| #1130 r2-C | 歷史設定晚到，清掉剛加的禁區 | 方案讀到之前「＋禁區」不給按 |
| #1130 r2-A | 「細算上限」留白＝不細算，auto 照排細算、整場判失敗 | 搜尋停下就收尾，外圈結論「沒設細算」 |
| #1126 r1-1 | 甲按建替身、回覆晚到時已換到乙，乙的預算格被換成甲的數字並鎖住 | 換了方案就丟掉甲的回覆，乙的格子不動 |
| #1143 r2-N1（第九批） | 換到沒建過替身的乙，甲的進度與停止鈕看起來像乙的 | 寫明「方案「甲」的建模」，乙的預算格放開 |
| #1126 r2-新1 | 甲的舊輪詢回覆晚到，停止鈕打到別份 | 輪詢回覆只給還在看的那一份（瀏覽器裡重現不出來，考題守著） |
| #1126 r2-新2 | 已放進格子之後，較早的「建模中」回覆晚到，倒回建模中、鎖住預算 | 同一份建模畫過做完就不倒回 |
| #1137 r2-N1（第九批） | 最新一份的落點清單讀不到，畫面留著上一份的落點可以套用 | 換了最新那一份就丟掉舊落點、重畫按鈕與平面圖 |

## 怎麼驗

- 新考題：`tests/engine/test_gui_search_start_late_replies_browser.py`、`tests/engine/test_gui_gradient_build_replies_browser.py`、`tests/engine/test_search_outer_auto.py::test_auto_without_refine_settings_concludes_instead_of_failing`。修前紅、修後綠（#1126 r2-新1 例外，見上表）。
- 相關考卷本機全過：開跑頁、第三階段、外圈與搜尋工作。開跑頁 ia02 雲朵自動存檔那一題偶發紅，單獨重跑過，已交給處理不穩考題的那一條線。

## 留給 #1468 的（審查記下、低風險）

- 開跑頁：上一場設定還在讀時打的雲朵傾角會被蓋掉；清單更新先到時，選取的回覆被丟掉。
- 建替身：較舊的 `surrogate/plan` 回覆可能讓剛開的建模不被跟著；兩份方案切法一樣時共用格位，自己的建模被標成別份的；「停止中」之後晚到的「建模中」回覆讓停止鈕回來，直到下一次輪詢。
- 搜擺位結果：`follow()` 沒有序號，重疊的幾次呼叫可能亂序。
- 不細算的那一場收尾時，02 頁的進度字還寫「細算前 5 組中」，結束後也沒寫原因。

## 畫面

建替身那一格換到乙時寫明「方案「room」的建模：…」，乙的預算格放開（考題 `test_switching_to_a_scheme_without_a_build_names_whose_build_is_still_shown`）。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
