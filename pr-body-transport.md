<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHPxrQtkSgvBCaguumPjRZP9)_

## 這支修什麼

Astra（Codex gpt-6.2-astra）再審 #1480 的兩條高風險（票 #1468 的帳），都在自訂房間高音那一路「早期反射扣掉的散射，晚期怎麼接手」：

| 審查編號 | 問題 | 修前（主線 cd1c6cf，雲端實跑） | 修後 |
|---|---|---|---|
| r1-3 | 鏡像法路徑打到一塊裸牆，晚期取樣卻漏掉那一塊：那一塊散射 0→1，早期反射不變；那一塊改成跟整面牆同一個圖層名，反射又會散掉 | 那條反射的聲壓 s=0 與 s=1 一樣 | s=1 那條反射散掉、s=0.5 剩 √0.5；自己一個圖層或跟整面牆同名，早期結果逐位相同 |
| r1-4 | 阻抗剛好 ρc 與 ρc±1e-6，反射整條出現或消失 | 只有地板散射 1：六面都 413 時幾何能量 0.2065 對 0.1656；只有地板 413 時 0.0629 對 0.0551（250 Hz、一階） | 兩邊差 1.4e-9（相對） |

## 設計（先想清楚帳怎麼記）

報表四欄的晚期那一欄是 `Σ_{k≤K}[1−(1−s̄)^k]·A_k + 尾巴`：早期鏡像法每條路徑扣掉的散射，由晚期照一個房間合成散射 `s̄` 接手。`A_k` 是整間房平均的逐階能量，分不出是哪幾面，所以只能用一個 `s̄`。

**原本的帳**：`s̄` 照長方體那一路用「面積 × 垂直入射反射能量 `|R(0°)|²`」加權；#1319-2 為了「早期扣了、晚期沒接」，把權重是 0 的圖層在早期當成不散射。問題在權重是 0 的理由跟反射無關：

- 阻抗等於 ρc 的面垂直入射不反射，斜入射照樣反射。權重是 0，早期就不扣；差 1e-6 權重不是 0，早期就整份扣 → r1-4 的跳動。
- 晚期取樣看不到的面，面積是 0，權重也是 0；早期打到它卻不扣，而且要看同名的別塊看不看得到 → r1-3。

**新的帳（只動 `retention="per_face"`，自訂房間那一頁用的那一種）**：

1. 早期：每一次反彈照打到那一面自己的散射係數扣，只看路徑碰到哪幾面。開關拿掉。
2. 晚期：`s̄` 改照「晚期看得到的面積 × 無規入射反射能量 `1−α`」加權，`α` 就是晚期那一欄自己用的 Paris 無規入射吸音率。晚期是漫射場模型（決策紙 `late-energy-random-incidence-reciprocal-air-absorption.md`，票 #306 老闆回 A），每一面在漫射場裡反射出去多少能量，就佔多少份量。有限阻抗的 `α` 一定小於 1，所以權重不會是 0，對阻抗連續。#1319-2 要守的「早期扣了、晚期整份沒接」也就不會再發生：六面都是 ρc、散射 1 時，`s̄` 是 1，晚期整份接手。
3. 晚期看不到的面（面積 0）在漫射場裡本來就不反射，它的散射不進 `s̄`。早期剛好打到它的那幾條路徑，扣掉的那一份晚期不另外補。這跟「某一面的 s 比平均高或低」是同一類近似，寫在 `_late_scattering` 的說明裡。

**不動的**：三路報表的非長方形房間（`retention="room"`）早期、晚期共用同一個 `s̄`，照舊跟長方體那一路同一條加權，兩路逐位對得上。所以那一種跟長方體那一路一樣，在「每一面阻抗都剛好等於 ρc」時 `s̄` 仍會從 0 跳到面積平均（0.2065 對 0.1991）。這時早期、晚期一起跳，能量帳對得上；要改就得連長方體那一路與它的決策紙一起改，留給 #1468 的帳另題。

## 數字動不動

- **每一面散射都一樣時（材料沒填散射＝全部 0.1，目前所有內建材料都是這樣）數字不變**：`s̄` 照舊回那個共同值（逐位），早期開關只在阻抗剛好等於 ρc 或晚期看不到的面才有作用。
- 各面散射不同時，自訂房間頁的晚期那一欄會小幅移動：權重從垂直入射換成無規入射。審查用測試材料量到 `s̄` 0.4065 → 0.4025。
- 既有考卷：`test_shell_lane.py`、`test_room_shell.py`、`test_geometric_lane.py`、非長方形房間第二階段、分區、斜牆材質、家具、自訂房間頁、物理身分，共 180＋34 題全過，沒有釘住的數字要改。

## 物理變更

`shell_geometric_lane` 在物理身分的閉包裡：`tests/engine/_physics_identity_answers.py` 的 CODE_DIGEST 重錄（閉包與資料清單不變；模態身分不受影響）。**物理變更**：原因見上；各面散射都一樣時數字不變，但照規矩存下的結果要重跑物理。#1468 另一支（`1468-shell-late-volume`）也重錄這一格，後合的那一支照主線重算一次。

## 考卷（`tests/engine/test_shell_lane.py`）

新增或改寫的 7 題在主線上都紅、這支綠：

- `test_scattering_handover_does_not_jump_when_the_impedance_crosses_rho_c`（六面、只有地板兩種）：r1-4。
- `test_bare_wall_the_late_sampling_misses_still_scatters_its_reflection`：r1-3。Astra 的房（板背離牆 5 mm、喇叭與座位 y=0.025）晚期分格平衡要算好幾分鐘，雲端兩次都卡在平衡那一步，所以改成把那一塊在晚期的面積記成 0 重現同一件事。真的 5 mm 夾縫房沒重跑：**未驗，推測**。
- `test_late_column_weights_scattering_by_diffuse_reflected_energy`：`s̄` 照新公式逐頻對到 1e-12；早期密軸那一支（`solve_shell_early_lane`）報的 `s̄` 與反射跟細軸那一支一樣。
- `test_scattering_off_faces_that_do_not_reflect_at_normal_incidence_goes_to_the_late_column`、`test_one_face_that_does_not_reflect_at_normal_incidence_hands_its_scattering_to_the_late_column`：改寫 #1319-2 的兩題。舊題守的是「早期不扣」這個修法本身，正是 r1-4 的原因；改成守 #1319-2 真正要守的事：早期扣掉的那一份要由晚期接手。
- `test_fully_absorbing_room_scattering_is_zero_like_the_box_lane`：跟長方體對照的那一半改成 `retention="room"`（三路報表那一種，照舊逐位相同），另加逐面那一種回 0.7。

沒有放寬任何容差。

## 驗證

- 雲端容器：上面那些考卷全過；ruff、mypy 改到的檔過；`governance.run_checks` 紅的是 check-exit-code-honest、identity-strings-generated、rule-card-required-fields（1），issues-closed-only-by-merged-pr、secrets-never-committed（2）。這五支在乾淨主線 cd1c6cf 上一樣紅，原因是淺 clone、不能用 GraphQL、沒有全套收據。
- florian-coder：推送前跑改到的考卷與規矩檢查；全套以雲端 `verify` 為準。

## 審查

Fable 唯讀一輪（審修補前的第一版；707c90a6 是修補後）：沒有高，3 中、4 低。測了 5 種變異程式，4 種被考卷抓到。這一輪修了：

- （中）早期那一支的說明寫「不會憑空不見」，跟晚期那一支寫的已知近似矛盾：改寫成一致。
- （中）模組說明的「連續」只對逐面那一種成立：寫明；`room` 那一種的退化跳動照上面「不動的」記進 #1468。
- （中）早期密軸那一支逐面那一種沒有考卷（變異 C 沒被抓到）：補了。
- （低）裸牆考卷只比 s=1（零比零）：加 s=0.5。

沒照改的低：

- 呼叫端另給 `late_result`（含空氣、家具吸音）時，權重只用牆面吸音率。空氣、家具不是會散射的面，所以這是刻意的；目前沒有呼叫端這樣用，說明已寫明。
- 早期密軸那一支逐面那一種，碰到 Re(Z)≤0 的阻抗會報錯：晚期那一支本來就拒收這種阻抗，所以算同一條規矩。

照「一輪審查、一輪修補」，修補沒有再送審查。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVtnzZXqTWpuwz6tMZX
