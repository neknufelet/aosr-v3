<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468

## 做了什麼

Astra 往前補審第十、十一批記下的兩題高風險，都是第三階段搜尋把數字算錯：原牆是實測表時單精度把表的端點判成表外、起跑深度上限照錯的構造判。每一題先寫考題在主線上重現（紅），修完轉綠；修法經另一個模型審過（一輪審查、一輪修補、修補差異再複查一次）。

| 代號 | 主線上的樣子 | 修完 |
| --- | --- | --- |
| #1121 r1-1 | 原牆是實測阻抗表、新材料「貼在原牆上」時，梯度搜尋與六類搜尋在單精度（顯卡）求值，表的端點頻率捨入到表外，原牆換成底構造：端點那一點阻抗實部 944，產品入口（雙精度）是 1399 | 樣板綁上「這條軸在雙精度下哪幾點在表外」的遮罩（`construction_diff.on_axis`），跟頂層實測表早就用的同一條規則；梯度搜尋綁在替身的頻率軸，六類搜尋有限元素軸、報表軸、無規入射軸各綁各的；綁了的樣板拿到別條長度的軸就拒算，不會默默套錯 |
| #1118 r1-2 | 起跑入口照家族「換樣板」那份構造判空腔：起跑是無空腔 50 mm 棉板、上限 60 mm，被判成至少 80 mm 拒收；反過來起跑有空腔、換樣板沒有，入口放行，取規格才報放不下 | 起跑那一面照它自己的構造有沒有空腔判（換樣板候選照舊用家族樣板）；報告每面生效上限也改成同一條，不然放行的那一面報告會當掉 |

## 怎麼驗

- 新考題（修前紅、修後綠）：
  - `tests/engine/test_mounted_on_wall.py::test_single_precision_search_chains_keep_a_measured_wall_endpoint_inside_the_table`（子行程 `search_axes`：梯度搜尋那一條、六類那一條的有限元素軸、報表軸、無規入射，兩個端點都對雙精度產品入口照單精度的尺）
  - `tests/engine/test_depth_fit.py::test_start_depth_is_judged_from_the_start_construction_not_the_family_template`（兩個方向）
  - `tests/engine/test_depth_fit.py::test_report_judges_the_face_by_its_own_construction`
- 相關考卷本機全過：貼在原牆上、可微構造、六類鏈與實測表、六類顯卡、梯度搜尋顯卡與准用清單、深度上限、固定材料核對沿用；物理身分釘值不受影響。兩份六類重考卷在整批並行時子行程被擠掉，單獨重跑 32 題全過。

## 留給 #1468 的（審查記下、低風險）

- 新考題沒蓋到斜入射那一路、保留原牆本身就是「貼在實測表上」的那一路、有限元素軸與聯集軸相同的情況、軸長不同時拒算那一句。
- 報告裡「個案上限放不下這一份構造」那一行（構造清單讀不到時才會走到）沒有考題。
- 報告「放不下、不換過去」那一句照家族換樣板構造列，起跑是無空腔款時會把自己那一族也列進去（換樣板確實換不過去，只是讀起來怪）。

## 畫面

數字修正、沒有畫面改動。考題輸出：原牆實測表上端 29.11 Hz，修前單精度 944＋307j，雙精度產品入口 1399＋101j；修後兩者相對差在 4×10⁻⁷ 內。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
