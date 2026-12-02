<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468

## 做了什麼

Astra 往前補審第九、十一批記下的三題高風險，修第三階段命令列開跑與建替身：開跑途中方案檔或替身格子被換、建替身量程式身分量到的不是自己載入的那一份，都會讓專案記的東西跟實際算數字的那一份對不上。每一題先寫考題在主線上重現（紅），修完轉綠；修法經另一個模型審過（一輪審查、一輪修補、修補差異再複查一次）。

| 代號 | 主線上的樣子 | 修完 |
| --- | --- | --- |
| #1103 r2-N1 | 開跑讀方案、核固定材料、寫專案摘要各自按路徑讀檔；途中同路徑改指方案 B，核過的是 A、專案卻記 B，工作行程照專案記的摘要核磁碟也會接受 | 開頭讀一次方案檔（`StartInputs`），解析、摘要都用這一份；寫 project.json 之前再量一次，不同就不開、不留資料夾 |
| #1146 r1-2 | 沿用建替身時的核對紀錄，比的是再讀一次的 manifest；另一個行程用 `--replace` 換了替身，比對與專案記的可能不是同一份 | 格子的 manifest、manifest 記的摘要、驗證收據都在開頭讀一次（manifest 只讀一次、兩個摘要從同一份算），沿用判斷與專案都用這一份；寫專案前再量，換過就不開 |
| #1146 r1-1 | 建替身在載入核對程式之後才量「核對程式身分」；載入後、量之前主線換了程式，數字是舊版算的、紀錄記新版身分，開跑就沿用舊版的判決 | 身分搬到核對閉包外的 `check_identity.py`，建替身一開頭、載入核對那幾支之前先量；量的那一刻已載入的閉包模組由考題釘成一份清單（套件入口檔、`runtime`、`config.material_gradient`、掃描工具） |

另外：方案檔位元組照嚴格 UTF-8 解析（跟工作行程讀法一樣），帶 BOM 的檔在開跑就擋，不會開出一個工作行程讀不了的資料夾。

注意：核對程式身分的值會變一次（`check_code_identity` 搬了檔，閉包的程式摘要跟著變），這版上線後第一次開跑會照舊重核一次固定材料，之後照常沿用。

## 怎麼驗

- 新考題（修前紅、修後綠）：
  - `tests/engine/test_material_gradient_carryover.py::test_start_that_sees_the_scheme_or_slot_swapped_before_writing_the_project_does_not_start`（真走 `cli.main(["start", …])`，准用閘門核過之後換方案檔或驗證收據；修前照開）
  - `tests/engine/test_gradient_start_inputs.py` 三題（開頭讀一次、格子讀不到也過不了最後一道、BOM）
  - `tests/engine/test_fixed_checks_reuse.py::test_start_compares_the_record_with_the_slot_it_read_at_the_start`
  - `tests/engine/test_fixed_check_identity_first.py`（乾淨子行程，量身分那一刻核對閉包已載入的模組等於登記清單）
- 跟著改的：`test_fixed_checks_reuse.py`、`_surrogate_fixed_extension_probe.py` 改樁 `check_identity.check_code_identity`。
- 相關考卷本機全過：固定材料沿用、建替身固定材料、區域範圍搜尋、命令列開跑、沿用開始。

## 留給 #1468 的（審查記下、低風險）

- `_reusable` 的 `manifest_file_sha256=None` 退路（再讀一次 manifest）還在，只剩一題舊考卷走它；可改成必填。
- 開頭格子讀不到、最後一道擋下時，訊息說「換過」，實際是「開頭沒讀到」。

## 畫面

命令列：開跑途中方案檔被改，標準錯誤寫「方案檔 …/scheme.json 在開跑途中被改過（SHA-256 跟開頭讀的不同），這次不開；照現在的方案再開一次」，離開碼 1，沒有建出搜尋資料夾（考題 `test_start_that_sees_the_scheme_or_slot_swapped_before_writing_the_project_does_not_start`）。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
