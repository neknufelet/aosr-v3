---
title: 不立的候選卡：五張砍掉、身分字串那張收窄改寫（四張舊紙合成一張）
date_created: 2026-09-21
date_modified: 2026-12-10
status: accepted
kind: governance
supersedes: "drop-handoff-replayable-card.md, drop-review-findings-card.md, drop-text-format-consistent-card.md, drop-two-ticket-cards-keep-identity-strings.md"
superseded_by: ""
summary: "五張候選卡不立（文字格式一致、交接單可重播、審查發現可追溯、兩張票務卡），各自的牙歸哪裡記在這裡；identity-strings-generated 收窄改寫後立卡；單字母標籤改為命名慣例。2026-10-29 加一條：兩張已立的卡退掉（斷言不准鎖死數量、產品與測試同支落地），牙歸哪裡同樣記在這裡。"
---

# 不立的候選卡：五張砍掉、身分字串那張收窄改寫

> **現在的決定**：五張候選卡不立（文字格式、交接可重播、審查可追溯、兩張票務）；identity-strings 收窄改寫後立卡，2026-10-29 再退兩張已立的卡。
> **拍板**：老闆 2026-10-29：「補、關、退兩張。」
> **以這幾張為準**：`governance/rules/identity-strings-generated.toml`

## 問題

2026-09-09 到 09-10 老闆分四次拍了「哪幾張候選卡不立」，一次一張紙。2026-09-21 決策紙份數滿了（票 #412），老闆拍板讓一張新紙合併取代好幾張舊紙（`docs/decisions/docs-classes-decision-papers-and-entry-files.md`）。這四張同一族：都在回答「這張候選卡有沒有牙、沒有的話它的牙歸誰」。這一張把四張仍然有效的決定搬過來，句子重新組過、**決定的內容沒有改**；四張舊紙在封存區，當時的原文、選項與完整理由看那裡。

## 選項

四張各有各的選項（整張砍掉、砍到只剩一條仍立卡、併進既有的卡當一條窄規則、改用 GitHub 平台的設定、收窄改寫後立卡），逐張的選項在封存區的舊紙，這裡不重抄。

## 決定

**一、`text-format-consistent`（文字格式一致）不立卡。**（2026-09-09）換行一律 LF、不准繁簡混用、不准字母加數字當代號，這三條在 v2 的 66 筆事故裡零血債，第三條還會誤咬正常文件（lint 規則編號、聲學指標 T20 這一類）。單字母標籤只剩慣例價值，寫成命名慣例、不當會回紅的檢查：**標籤、選項、席位不用單字母（A／B／C、E／F／G），用能自解釋的短詞。** 這一句慣例就住在這張紙，之後有寫作規範再搬。換行符號若真的出問題，用 `.gitattributes` 一行設定處理，不佔卡。

**二、`handoff-must-be-replayable`（交接單可重播）不立卡。**（2026-09-10，issue #54）它的三顆牙：「引用得到真的產物」已由 `refs-and-links-resolve` 在守（路徑要解析得到、絕對路徑與家目錄一律紅、備份路徑具名放行）；「不准長成帳本」已由 `status-page-computed-not-typed` 在守（`handoff.md` 放行但限 60 行、不准像待辦檔）；「run id 要解析得到」當時要上網、違反檢查不上網（後來由下面第四條的卡用本機收據鏡像守住）。通則：兩支檢查掃同一個對象會互相遮蔽（v2 事故 `guard-teeth-shadow-each-other`），沒有新牙的卡不立——立卡判準（`docs/decisions/card-admission-threshold.md`）就是從這一條歸納出來的。

**三、`review-findings-traceable`（審查發現可追溯）不立卡。**（2026-09-10，issue #52）審查紀錄是過程紀錄，走 issue 與 PR、不進 repo，卡沒有對象可掃。改用平台的設定：主線 ruleset `22615925` 的 `pull_request` 規則打開 `required_review_thread_resolution`（審查意見的討論串沒標「已處理」不准合），2026-09-10 已開。病根是 v2 事故 `review-findings-not-tracked-redone-twice`：處置沒有落點；GitHub 的討論串 resolve 就是落點，由平台強制。只管 PR 上的審查意見；對話裡口頭講的審查要落成 PR 意見或 issue 才算數（`docs/decisions/issue-lifecycle-backlog-status-and-closing.md`）。

**四、兩張票務卡不立，`identity-strings-generated` 收窄改寫後立卡。**（2026-09-10，issue #11，老闆原話「留一張改寫」）
- `ticket-open-preflight`（一票一棵乾淨工作樹、身分先驗）與 `ticket-stage-gate`（沒收據不准關票、停止條件）標 dropped：對象（票務工具、工作樹、關票）全在 repo 外，卡守的是空氣——真樹永遠回綠，卡面看起來有人守。
- `identity-strings-generated` 立卡，人話是「版控裡的文件出現的 commit sha 與雲端 run id 必須解析得到」：完整 sha 與夠長的短 sha 用本機物件庫查（不上網），run id 在收據鏡像裡找（`run.run_id` 或 `written_by.run_id`）；網址與 UUID 裡的十六進位段不算 sha。清空前舊歷史的 sha 解析不到是對的，那種引用改寫成「清空前的歷史」。血債是 `hand-copied-identity-strings-drift`。短 sha 誤咬時改文件寫法或在卡上具名放行，不放寬判準。立卡當天文件裡一個真的 sha、一個 run id 都沒有，卡先立起來等對象出現——沒有對象時的綠是「掃了文件、沒有 sha」，不是「有 sha 而且都對」。
- 停止條件那顆牙歸 delivery skill（派工流程那套工具）：issue #59 加一條「現用的 v4 帳本要有停止條件的測試」，由 skill 自己的測試守；「關掉的票對不對得到綠收據」歸狀態頁當一格，是給人看的紅字、不是擋合併的卡。
  2026-10-16 依老闆同日拍板就地補正（`ticket-stage-gate` 照舊不立卡）：#59 以不採用舊派工工具結案，上一句那條 v4 帳本停止條件測試沒做、也不做，「由 skill 自己的測試守」不再成立。現在守停止條件的只有現行停止規則（2026-12-13，見 `docs/decisions/five-seats.md`「決定」節），靠人守、沒有機器在守；這條規則不取消。日後要在這個 repo 重新用那套工具，先重新評估。
- 藍圖 `blueprint/cards-38.json` 裡這幾張卡的 feasibility_v2_reason 指到這張紙。

**五、兩張已立的卡退掉：`assertions-not-pinned-to-counts`（斷言不准鎖死數量）與 `tests-land-with-code`（產品與測試同支落地）。**（2026-10-29，票 #977；老闆原話「補、關、退兩張」）
- 退的理由：考卷減量（#972）之後老闆要的是「低價值規矩可以連規矩與考卷一起退掉」。第一張守的是寫法（數量對死一個數字），沒有 v2 血債、咬的多半是正當的守門斷言，派工單裡那條禁令反而讓工人繞成不等式；第二張判的是同行不是覆蓋，只改一行註解也要動考卷，代價比牙大。兩張都不在四條防線（數值正確性、結果身分、模型准用、重要操作）上。
- 牙歸哪裡：「斷言不鎖死數量」降成派工單慣例——數量是需求才能鎖，不是需求就比具名的集合；「產品變更要有考卷」靠審查與 green-must-be-real-green 的兩籃收集數地板（題數低於登記地板才會紅；掉一點沒低於地板、或加無關的題抵銷，都不紅），同行本身沒有機器在守。
- 搬走不退的：`tests-land-with-code` 檢查程式裡量一段提交範圍差異的零件（範圍怎麼定、`-z` 差異怎麼讀）被 `precision-contracts-live-in-one-registry` 借用，搬到 `governance/git_range.py`，考卷只留零件那兩組。
- 其餘四張原本一起被點名的卡（thresholds-live-only-in-registry、scan-scope-has-no-holes、check-exit-code-honest、exemptions-need-expiry）不動。

## 為什麼

一張卡要有牙、要有對象。沒東西可咬的卡立了就是 v2「規矩多但沒人守」的重演；對象不在掃描面上的卡連必紅樣本都只能對假的寫。各張的完整理由在封存區的舊紙。

四張合成一張的理由：份數上限的用意是逼舊事合併下沉，不是到了就加（票 #412）。

## 代價

- 照舊的：「交接單引用的雲端那一跑還在不在」沒人守，要看狀態頁；PR 描述與 issue 留言裡手抄的 id 在 repo 外、沒人守；兩張票務卡的牙分散到 repo 外與不擋合併的狀態頁，不是這個 repo 的機器在守。
- 退兩張卡帶來的：把 `len(x) == 3` 寫死進考卷不再有機器咬；只改產品不動考卷的 PR 不再被擋，剩審查在看。
- 合併帶來的：這五張卡在機器眼裡變成同一題，之後其中任何一張要翻案（例如某張候選卡重新要立），就得開一張新紙取代這整張、把其餘仍有效的決定再搬一次。

## 拍板

老闆：2026-09-09 對話「砍」（文字格式）；2026-09-10 對話「照你的意見」（issue #54、#52）；2026-09-10「留一張改寫」（issue #11）。四張合成一張：老闆 2026-09-21 對話「我想要B」（票 #412）。
2026-10-29 老闆主對話原話「補、關、退兩張。」（票 #977）：退兩張已立的卡，決定第五條。
2026-10-16 老闆主對話原話「#59 以不採用舊工具關閉，不取消現行停止規則，日後重新引入前重新評估」；決定第四條第三點依此就地補正：那條工具考卷不做，停止條件現在只剩人守的現行停止規則——這是主對話照現況記下，不是老闆另拍的歸屬。
