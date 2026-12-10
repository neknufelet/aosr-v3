---
title: 封存歷史摘要 2026 第三季
date_created: 2026-12-10
date_modified: 2026-12-10
status: superseded
kind: archive-history
supersedes: ""
superseded_by: ""
summary: "2026 第三季建立、後來被取代的 72 份決策紙，每份一節：原本的標頭與全文所在的提交；全文用 git show 讀。"
---

# 封存歷史摘要 2026 第三季

每一節是一份已被取代的決策紙，節名就是它原本的檔名；全文在主線提交 `d2ac541f76c3` 的 docs 封存區，用 `git show <提交>:docs/archive/<檔名>` 讀。#1787 併入的節，全文在該提交的 `docs/decisions/` 底下。

## agents-md-is-a-pointer.md
- title: AGENTS.md 只是指路牌，內容住 CLAUDE.md
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "entry-files-generated-rules-pointer-line-cap.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "兩份入口檔不再逐字相同：CLAUDE.md 放內容（規矩節由卡生成、手寫段短），AGENTS.md 只放固定幾行指到 CLAUDE.md；指路牌文本登記在卡上，多一字少一字都紅。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 agents-md-is-a-pointer.md

## aggregate-identity-includes-upstream-and-layout.md
- title: 彙總類的比較身分要含上游量法與接收點的相對佈局
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-envelope-and-comparison-identity.md"
- date_created: 2026-09-21
- date_modified: 2026-10-06
- summary: "聆聽區與聲道匹配這種疊在別的評估上面的類，對外的設定指紋必須含上游設定指紋、上游評估器版本與接收點清單的相對佈局指紋；任何一格不同就分表，接收點不鎖絕對座標。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 aggregate-identity-includes-upstream-and-layout.md

## assessed-support-is-comparison-identity.md
- title: 實際拿什麼算了代價算進比較身分；點少的類缺一點就整類不可估
- status: superseded
- kind: governance
- supersedes: "reverberation-assessed-bands-are-comparison-identity.md"
- superseded_by: "candidate-envelope-and-comparison-identity.md"
- date_created: 2026-09-21
- date_modified: 2026-10-06
- summary: "比較身分有一格「評估支撐」由各類自己說：殘響是有 T20 值的頻帶與算得出的相鄰配對，缺得不同就分表；聲道匹配任何一個該量的接收點不可估就整類不可估，支撐只記寬頻音量實際用了哪一段頻率。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 assessed-support-is-comparison-identity.md

## backlog-in-github-issues.md
- title: 待辦全走 GitHub issue，repo 不放手寫待辦檔
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "backlog-in-issues-status-page-computed.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "還沒做的事一件一張 issue；暫緩的規矩卡照「在等什麼」分組開票；要拍板的事標 decision；repo 內不再有 next-intent 這類手寫待辦檔。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 backlog-in-github-issues.md

## backlog-in-issues-status-page-computed.md
- title: 待辦走票，狀態由機器現算並掛固定頁面
- status: superseded
- kind: governance
- supersedes: "backlog-in-github-issues.md, status-page-not-in-main.md, status-page-on-github-pages.md"
- superseded_by: "issue-lifecycle-backlog-status-and-closing.md"
- date_created: 2026-09-21
- date_modified: 2026-10-05
- summary: "待辦一律放 GitHub issue，進度與檢查狀態由機器現算到 status 分支，再由 GitHub Pages 提供固定網址；主線不收手寫狀態檔。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 backlog-in-issues-status-page-computed.md

## candidate-envelope-checks-scene-not-report.md
- title: 候選包認「場景」不認「同一份報表」；各類自己帶自己的出身
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-envelope-and-comparison-identity.md"
- date_created: 2026-09-21
- date_modified: 2026-10-06
- summary: "候選包外層留候選代號與場景指紋；每一類評估帶物理報表給的場景指紋與自己的出身，候選包只檢查場景指紋一致，不再要求每一類的出身逐字相同。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 candidate-envelope-checks-scene-not-report.md

## cloud-run-is-the-only-authority.md
- title: 雲端那一跑是唯一權威，本機收據只是宣稱
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "cloud-run-authority-and-receipts.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "算數的收據只有 GitHub Actions 那一跑產的；工人與找碴席在本機跑出來的結果可以記，但標為宣稱、沒有裁決權；終審不重跑，因為它信的是雲端那一跑，不是任何自報。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 cloud-run-is-the-only-authority.md

## compute-strategy-three-stages-three-lanes-fem-300hz.md
- title: 三個最佳化階段與三路計算的找法、裝置、精度和解析度
- status: superseded
- kind: governance
- supersedes: "compute-strategy-three-stages-three-lanes.md"
- superseded_by: "optimization-stages-room-with-positions-then-layout-then-zoned-materials.md"
- date_created: 2026-09-15
- date_modified: 2026-09-30
- summary: "房間形狀與喇叭座位用中央處理器搜尋，表面材料用圖形處理器梯度；有限元素上限改為 300 Hz，幾何路改用細頻率軸。沒有自動退回，圖形處理器規格進版本庫前另拍版本與考卷。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 compute-strategy-three-stages-three-lanes-fem-300hz.md

## compute-strategy-three-stages-three-lanes.md
- title: 三個最佳化階段與三路計算的找法、裝置、精度和解析度
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "compute-strategy-three-stages-three-lanes-fem-300hz.md"
- date_created: 2026-09-14
- date_modified: 2026-09-15
- summary: "房間形狀與喇叭座位用中央處理器搜尋，表面材料用圖形處理器梯度；有限元素、鏡像法與晚期混響各自固定算法、精度和解析度。沒有自動退回，圖形處理器規格進版本庫前另拍版本與考卷。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 compute-strategy-three-stages-three-lanes.md

## dense-band-axis-half-hertz-is-converged.md
- title: 帶內密軸 0.5 Hz 已收斂，所有報表帶一視同仁
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "frequency-axes-to-8khz-band-and-dense-half-hertz.md"
- date_created: 2026-09-22
- date_modified: 2026-10-06
- summary: "帶內密軸維持 0.5 Hz；六帶量測顯示已收斂，不按頻帶分級，也不以細軸取代。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 dense-band-axis-half-hertz-is-converged.md

## docs-four-classes-archive-for-superseded.md
- title: docs/ 加第四類封存區：被取代的決策紙必須搬過去，活的目錄只放還算數的決定
- status: superseded
- kind: governance
- supersedes: "docs-three-classes.md"
- superseded_by: "docs-classes-decision-papers-and-entry-files.md"
- date_created: 2026-09-15
- date_modified: 2026-10-28
- summary: "docs/ 從三類變四類：多一個 docs/archive/ 封存區，只收標了 superseded 的決策紙；標了 superseded 的紙不准留在 docs/decisions/，開新紙取代舊紙的那支合併請求就得把舊紙搬走，機器守；取代鏈跨兩層找、檔名共用一個空間；決策紙上限 60 數的是活的那一層，封存區另設上限、總量跟著提。三類的其餘決定（平行不分層、限種類、算得出來的不存檔）照舊。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 docs-four-classes-archive-for-superseded.md

## docs-three-classes.md
- title: docs/ 只准三類，平行不分層，三道柵欄
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "docs-four-classes-archive-for-superseded.md"
- date_created: 2026-09-09
- date_modified: 2026-09-15
- summary: "docs/ 底下只有 decisions/、design/、cairn/ 三個平行目錄；過程紀錄一律不進 repo；三類各設數量上限；算得出來的東西不存檔。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 docs-three-classes.md

## drop-handoff-replayable-card.md
- title: 砍掉「交接單可重播」卡，牙齒已被兩張卡蓋住
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-cards-not-built.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "handoff-must-be-replayable 不立卡：路徑要解析得到、不准指 repo 外歸 refs-and-links-resolve；不准長成帳本、限 60 行歸 status-page-computed-not-typed；剩下的 run id 解析要上網。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 drop-handoff-replayable-card.md

## drop-review-findings-card.md
- title: 砍掉「審查發現可追溯」卡，改開 GitHub 的審查意見必須處理完才能合
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-cards-not-built.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "review-findings-traceable 不立卡：審查紀錄照 docs 三類決策紙走 issue／PR 不進 repo，卡沒有對象；改在主線 ruleset 開 required_review_thread_resolution，審查意見沒處理完不准合。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 drop-review-findings-card.md

## drop-text-format-consistent-card.md
- title: 砍掉「文字格式一致」這張卡，單字母標籤改為命名慣例
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-cards-not-built.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "text-format-consistent 不立卡。換行、繁簡、字母數字代號三條 v2 零血債且會誤咬；單字母標籤只剩慣例價值，寫成命名慣例不當回紅的檢查。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 drop-text-format-consistent-card.md

## drop-two-ticket-cards-keep-identity-strings.md
- title: 砍掉兩張票務卡，身分字串那張改寫成「文件裡的 sha 與 run id 必須解析得到」
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-cards-not-built.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "ticket-open-preflight 與 ticket-stage-gate 不立卡：對象（票務工具、工作樹、關票）全在 repo 外，改寫成看收據也沒有東西可看。identity-strings-generated 收窄改寫：版控裡的文件出現 commit sha 與雲端 run id，必須在本機物件庫與收據鏡像裡解析得到。兩顆值得留的牙各歸 delivery skill（停止條件）與狀態頁（關掉的票對不對得到綠收據）。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 drop-two-ticket-cards-keep-identity-strings.md

## early-reflections-window-15ms-threshold-minus-10db.md
- title: 早期反射以 15 毫秒窗和四區負 10 分貝門檻評估
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "early-reflections-window-cost-flutter-and-left-right.md"
- date_created: 2026-09-24
- date_modified: 2026-10-14
- summary: "凍結兩聲道早期反射的時間窗、四區門檻與原始輸出，角度和顫動衰減仍為基線，覆蓋不足時不可估。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 early-reflections-window-15ms-threshold-minus-10db.md

## engine-not-imported-new-home-grows-block-by-block.md
- title: 舊引擎不搬進來，新家 src/aosr 一塊一塊重新長
- status: superseded
- kind: governance
- supersedes: "engine-tree-lands-unwatched-then-rules-bite-one-by-one.md"
- superseded_by: "engine-grows-by-room-workflow.md"
- date_created: 2026-09-11
- date_modified: 2026-09-12
- summary: "同一天早上那張紙（引擎樹先搬進來、七張卡先別看）被推翻：上一代的引擎程式碼不進 v3，v3 裡從頭到尾只有新家 src/aosr 與它的測試。一塊＝上一代引擎底下一個子套件＝一張票，帶那一塊的測試與標準答案進來，數值要一樣、結構隨便改；上一代那棵樹鎖在記號 v3-donor，只准開唯讀工作樹讀原料。七張卡的 !src 排除在這個 PR 拿掉，根層白名單與 pytest 的模組搜尋路徑留著給新家用。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 engine-not-imported-new-home-grows-block-by-block.md

## engine-stage-order-three-to-ten.md
- title: 引擎第三到第十段的順序、邊界與交付
- status: superseded
- kind: governance
- supersedes: "stage-three-higher-order-reflections-first.md, stage-five-ism-totals-and-energy.md, roadmap-stages-six-to-ten.md"
- superseded_by: "engine-stages-three-to-ten-then-three-optimization-stages.md"
- date_created: 2026-09-21
- date_modified: 2026-09-21
- summary: "第三段到第十段依序完成高階反射、振幅與吸收、鏡像法總量、有限元素、晚期混響、三路接合、頻率域報表、分格材料與多接收點；上一代計分不接，新的計分另排。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 engine-stage-order-three-to-ten.md

## engine-tree-lands-unwatched-then-rules-bite-one-by-one.md
- title: 引擎樹先搬進來、規矩先別看，再一條一條放進去咬
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "engine-not-imported-new-home-grows-block-by-block.md"
- date_created: 2026-09-11
- date_modified: 2026-09-11
- summary: "把上一代的引擎程式碼搬進 src/ 分兩步：第一步只搬樹，七張會咬到它的規矩卡先在掃描面上宣告「這棵樹別看」；第二步一張卡一個 PR、一條一條放進去咬，紅了知道是誰在叫。src/ 是上一代 repo 根層的鏡像，import 路徑與路徑錨點零改動。排除寫成掃描面宣告，沒有到期日，解除靠七張票。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 engine-tree-lands-unwatched-then-rules-bite-one-by-one.md

## entry-file-line-cap-120.md
- title: 入口檔行數上限改成 120 行
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "entry-files-generated-rules-pointer-line-cap.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "入口檔的全檔行數上限從第一版那個數字改成 120 行；上限的用途是逼人留白，不是給人填滿；數字只住在規矩卡的登記簿裡。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 entry-file-line-cap-120.md

## entry-files-generated-rules-pointer-line-cap.md
- title: 入口原稿只生成規矩節，第二份入口是指路牌，全檔上限 120 行
- status: superseded
- kind: governance
- supersedes: "rules-section-generated-rest-handwritten.md, entry-file-line-cap-120.md, agents-md-is-a-pointer.md"
- superseded_by: "docs-classes-decision-papers-and-entry-files.md"
- date_created: 2026-09-21
- date_modified: 2026-10-28
- summary: "CLAUDE.md 的規矩節由卡片生成、其餘手寫；AGENTS.md 只由同一產生器寫固定指路牌；兩份入口檔各自不得超過 120 行。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 entry-files-generated-rules-pointer-line-cap.md

## fem-contract-compat-regular-mesh-plus-p2-path.md
- title: 有限元素精度契約補強：規則網格一次元素相容路與正式二次元素路徑
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "fem-contract-fenics-frozen-answers.md"
- date_created: 2026-09-14
- date_modified: 2026-09-14
- summary: "上一代規則網格加 P1（一次元素）作為只給考卷用的相容設定，原契約兩層不變；gmsh（產生網格的工具）加 P2（二次元素）的正式路徑由剛性九點與暫時只記錄的自我收斂把關，對上一代只留相容紀錄。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 fem-contract-compat-regular-mesh-plus-p2-path.md

## fem-numerical-tools-scikit-fem-p2-pydiso.md
- title: 第七段有限元素採 scikit-fem 組裝、P2 原網格與 pydiso-MKL 雙精度
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "fem-numerical-tools-pydiso-cpu-cudss-gpu.md"
- date_created: 2026-09-14
- date_modified: 2026-12-04
- summary: "第七段有限元素採 scikit-fem 組裝、P2 二次元素與 gmsh 每波長六格的原網格，中央處理器只用 pydiso-MKL 雙精度稀疏直接解，不設退回；spineax 只記為材料最佳化候選，這一段不進版本庫。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 fem-numerical-tools-scikit-fem-p2-pydiso.md

## fork-results-return-via-issue.md
- title: fork 出去的結論先開 issue 帶回，討論後不做就關掉
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "issue-lifecycle-backlog-status-and-closing.md"
- date_created: 2026-09-09
- date_modified: 2026-10-05
- summary: "在外面（另一個對話、別的模型、外部報告）產生的結論，帶回時先開一張 issue 放一句意圖與原文連結；討論後不做就關掉、什麼都不進 repo；做了才變成決策紙、cairn 或規矩卡。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 fork-results-return-via-issue.md

## fresh-git-history.md
- title: git 歷史重來，GitHub repo 刪掉重建
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "reset-from-v2-fresh-history-own-rulebook.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "用無父節點的 initial commit 重開歷史；為了清掉舊 PR 把 GitHub repo 整個刪掉同名重建；ruleset 照原樣重設，required check 等第一張卡的 CI 綠了才加回。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 fresh-git-history.md

## geometric-axis-ceiling-is-8khz-band-upper-edge.md
- title: 幾何路細軸上限是 8000 Hz 八度帶上緣，與報表帶清單脫鉤
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "frequency-axes-to-8khz-band-and-dense-half-hertz.md"
- date_created: 2026-09-22
- date_modified: 2026-10-06
- summary: "幾何路共用的 1/24 八度細軸延伸到 8000 Hz 八度帶上緣；報表八度帶清單當時仍到 4000 Hz（自 report-bands-include-8khz-octave.md 起加 8000 帶），傾斜擬合段仍是 80–4000 Hz。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 geometric-axis-ceiling-is-8khz-band-upper-edge.md

## hand-closed-issues-block-merge.md
- title: 人手關的票超過零張就擋合併，立卡 issues-closed-only-by-merged-pr，第二個准上網的例外
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "issues-closed-only-by-merged-pr-hand-closed-blocks.md"
- date_created: 2026-09-10
- date_modified: 2026-11-13
- summary: "「票只准由合進主線的 PR 關」從守衛重開與狀態頁紅字，升成一張擋合併的規矩卡：檢查上網讀 GitHub 自己記的關票來源，人手關的超過零張就回 1；這是第二支准上網的檢查，放行到期日原對齊 2026-12-08；#1014 起准上網改成卡上的資料、沒有到期日。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 hand-closed-issues-block-merge.md

## issues-closed-only-by-merged-pr-hand-closed-blocks.md
- title: 票只由合進主線的合併請求關，人手關票會被重開並擋合併
- status: superseded
- kind: governance
- supersedes: "issues-closed-only-by-merged-pr.md, hand-closed-issues-block-merge.md"
- superseded_by: "issue-lifecycle-backlog-status-and-closing.md"
- date_created: 2026-09-21
- date_modified: 2026-11-13
- summary: "票只准由合進主線的 PR 關；守衛即時重開人手關票，規矩卡每跑重數並擋合併，狀態頁另守關票到綠收據的長鏈。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 issues-closed-only-by-merged-pr-hand-closed-blocks.md

## issues-closed-only-by-merged-pr.md
- title: 票只准由合進主線的 PR 關，人手關的由機器重開
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "issues-closed-only-by-merged-pr-hand-closed-blocks.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "GitHub 的票只准被合進主線的 PR 關掉（PR 內文寫 Closes #n）；人手關的由 workflow 當場重開並留一句人話；問不出答案就不動手、那一跑紅。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 issues-closed-only-by-merged-pr.md

## late-decay-t20-legacy-record-property-contract.md
- title: 晚期衰減 T20 上一代答案改為相容紀錄，改由精確常數 Eyring 性質擋合併
- status: superseded
- kind: governance
- supersedes: "precision-contract-late-decay-t20-2pow20-corrected.md"
- superseded_by: "late-decay-t20-t30-property-contracts.md"
- date_created: 2026-09-15
- date_modified: 2026-09-21
- summary: "晚期混響改用無規入射吸音率後，T20 不再與上一代算法相同；上一代 T20 答案降為照量、照留、不擋合併，改由均勻材料房間 T20 與 T30 等於精確常數 Eyring 公式的性質擋合併，界線 2^-30。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 late-decay-t20-legacy-record-property-contract.md

## late-decay-t20-t30-property-contracts.md
- title: 晚期衰減 T20 與 T30 的獨立性質契約
- status: superseded
- kind: governance
- supersedes: "late-decay-t20-legacy-record-property-contract.md, late-decay-t30-property-tolerance-2pow30.md"
- superseded_by: "late-decay-t20-t30-property-contracts-512-orders.md"
- date_created: 2026-09-21
- date_modified: 2026-11-10
- summary: "上一代 T20 答案只作相容紀錄；均勻材料房間的 T20、T30 對精確常數 Eyring 公式，以及 12 組已知斜率合成衰減的 T20、T30，都以 2^-30 的獨立性質契約擋合併。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 late-decay-t20-t30-property-contracts.md

## late-decay-t30-property-tolerance-2pow30.md
- title: 晚期衰減 T30 獨立性質考卷容差採 2^-30
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "late-decay-t20-t30-property-contracts.md"
- date_created: 2026-09-15
- date_modified: 2026-09-21
- summary: "晚期衰減 T30 對已知斜率合成衰減的獨立性質考卷，最大相對差容許 2^-30。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 late-decay-t30-property-tolerance-2pow30.md

## late-energy-random-incidence-reciprocal-form-factors.md
- title: 晚期混響改用無規入射吸音率、形狀因子守互易，上一代答案改為相容紀錄
- status: superseded
- kind: governance
- supersedes: "precision-contract-art-late-energy-exact-solve.md"
- superseded_by: "late-energy-random-incidence-reciprocal-cpu-double-reference.md"
- date_created: 2026-09-15
- date_modified: 2026-10-16
- summary: "晚期混響（ART）的牆面吸收率由垂直入射改為 Paris 無規入射，形狀因子改成對稱交換矩陣再對稱縮放以守面積加權互易；上一代答案降為照量、照留、不擋合併的相容紀錄，改由互易、列和、Sabine 擴散場、吸收功率守恆、分格等於整牆五項獨立性質擋合併，界線 2^-30。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 late-energy-random-incidence-reciprocal-form-factors.md

## main-branch-locked-gate-read-back.md
- title: 主線鎖死，合併門口由機器回讀平台設定
- status: superseded
- kind: governance
- supersedes: "main-branch-locked.md, merge-gate-check-may-read-github.md"
- superseded_by: "main-branch-two-required-checks.md"
- date_created: 2026-09-21
- date_modified: 2026-11-13
- summary: "公開版本庫的主線只收全綠 PR、禁刪與改寫且無人可繞；merge-gate-read-back 只讀回查平台規則組，放行具名且有到期日。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 main-branch-locked-gate-read-back.md

## main-branch-locked.md
- title: 主線鎖死
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "main-branch-locked-gate-read-back.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "repo 改公開，主線只收 PR、檢查全綠才併、禁改歷史，管理員也不能繞。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 main-branch-locked.md

## merge-gate-check-may-read-github.md
- title: 合併門口那一支檢查准上網回讀 GitHub 的 ruleset，只准這一支、只准讀、放行有到期日
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "main-branch-locked-gate-read-back.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "規矩卡 merge-gate-read-back 的檢查程式准在 CI 裡用 gh 讀 GitHub 上主線的 ruleset，跟卡上登記的期望值逐格比對；這是唯一准上網的檢查，放行登記在那張卡的 [[settings.allow]]、到期日對齊第一批放行那一天一起審；讀不到回 2 不回 0。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 merge-gate-check-may-read-github.md

## one-decision-one-paper-may-merge-many.md
- title: 決定一題一張紙，一張新紙可以合併取代好幾張舊紙
- status: superseded
- kind: governance
- supersedes: "one-decision-one-paper.md"
- superseded_by: "docs-classes-decision-papers-and-entry-files.md"
- date_created: 2026-09-21
- date_modified: 2026-10-28
- summary: "決策放 docs/decisions/，一題一檔、固定段落、同題只一份有效（沿用）；新增：取代誰那一格可以列好幾個檔名，同族舊紙合併成一張、舊紙同一支合併請求搬去封存，份數上限不調。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 one-decision-one-paper-may-merge-many.md

## one-decision-one-paper.md
- title: 決定一題一張紙
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "one-decision-one-paper-may-merge-many.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "決策放 docs/decisions/，一題一檔五段；同題只一份有效；動核心的 PR 必須引用；cairn 只留經驗、不再手寫流水帳。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 one-decision-one-paper.md

## one-id-one-position-within-a-candidate.md
- title: 同一個候選裡，同一個代號只能指到同一個座標
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "candidate-envelope-and-comparison-identity.md"
- date_created: 2026-09-21
- date_modified: 2026-10-06
- summary: "每一類評估帶自己實際用到的「喇叭代號對聲源座標、接收點代號對接收點座標」；彙總類批內衝突就整類不可估，候選包跨類衝突就拒收；座標逐位元比、不設容差；擺位不進排名的比較身分。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 one-id-one-position-within-a-candidate.md

## only-cloud-checks-count.md
- title: 只有雲端檢查算數
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "cloud-run-authority-and-receipts.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "規矩的執行者只能是 GitHub Actions；本機 hook 只是加速，不得申報。測試分合併必過層與 GPU 長測試層。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 only-cloud-checks-count.md

## precision-contract-amplitude-phase-scaled.md
- title: 振幅的精度契約：容差跟著相位角長，常數取單精度四格
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contracts-geometry-energy-amplitude-fem.md"
- date_created: 2026-09-12
- date_modified: 2026-09-21
- summary: "上一代的振幅是單精度算的，逐位元相同做不到。第四段起 v3 的反射乘積每分量絕對差不超過 2^-21；每條路徑的壓力相對差不超過 2^-21·(ωτ+1) 加 2^-21 除以反射乘積的大小；直達反射乘積恰等於 1。不准之後放寬；總壓力與能量的比法另訂。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-amplitude-phase-scaled.md

## precision-contract-art-late-energy-exact-solve.md
- title: 晚期混響能量的精度契約：v3 精確解，每頻帶相對差不超過兩倍的截尾容差
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "late-energy-random-incidence-reciprocal-form-factors.md"
- date_created: 2026-09-13
- date_modified: 2026-09-13
- summary: "第八段起，v3 的晚期混響能量（上一代的 ART 那一路）在雙精度直接解線性系統，不照抄上一代的截尾級數；跟上一代每頻帶的相對差不超過 2·1e-4。參考材料三組（flat、varied、lowabs），輸出帶平均吸收率與是否在上一代的適用域內。網格固定每面六格。不准之後放寬。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-art-late-energy-exact-solve.md

## precision-contract-direct-energy-2pow20.md
- title: 直達能量的契約常數改為 2^-20：原本的 2^-23 漏算了單精度相位因子與距離的捨入
- status: superseded
- kind: governance
- supersedes: "precision-contract-totals-root-sum-square.md"
- superseded_by: "precision-contracts-geometry-energy-amplitude-fem.md"
- date_created: 2026-09-13
- date_modified: 2026-09-21
- summary: "第五段的總量契約只改直達能量那一條：相對差上限從 2^-23 改為 2^-20；總壓力與反射能量的平方和開根界線照舊。原因是 2^-23 只算了距離平方一次的捨入，漏了單精度算 |exp(−iωτ)|² 不恰為 1 與距離本身的捨入，換到別的接收點就被超出。不准之後放寬。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-direct-energy-2pow20.md

## precision-contract-fem-two-layers.md
- title: 低頻有限元素的精度契約：有阻尼案例對上一代 2^-12，加剛性牆二十赫茲以下對解析解 2^-10 的物理健檢
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contracts-geometry-energy-amplitude-fem.md"
- date_created: 2026-09-13
- date_modified: 2026-09-21
- summary: "第六段起，v3 的低頻有限元素跟上一代比兩層：有阻尼的 flat 案例每個頻點複數壓力相對差不超過 2^-12；剛性牆二十赫茲以下離共振的九個點，v3 對解析模態解相對差不超過 2^-10。網格、元素、頻率軸照上一代。兩層都擋合併，不准之後放寬。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-fem-two-layers.md

## precision-contract-geometry-bit-exact.md
- title: 幾何量的精度契約：跟參考答案逐位元相同
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contracts-geometry-energy-amplitude-fem.md"
- date_created: 2026-09-12
- date_modified: 2026-09-21
- summary: "第二段起 v3 算出的鏡像座標、路徑距離、到達時間，必須跟參考答案檔的 hex 字串逐字相等；不設容差。等不了的時候另立決策，不調數字。只管幾何量，振幅、材料、多次反射另訂。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-geometry-bit-exact.md

## precision-contract-late-decay-t20-2pow20-corrected.md
- title: 晚期衰減 T20 的精度契約：每頻帶相對差不超過 2^-20（改正依據）
- status: superseded
- kind: governance
- supersedes: "precision-contract-late-decay-t20-2pow20.md"
- superseded_by: "late-decay-t20-legacy-record-property-contract.md"
- date_created: 2026-09-15
- date_modified: 2026-09-15
- summary: "改正晚期衰減 T20 契約的量測依據；界線維持每頻帶相對差不超過 2^-20。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-late-decay-t20-2pow20-corrected.md

## precision-contract-late-decay-t20-2pow20.md
- title: 晚期衰減 T20 的精度契約：每頻帶相對差不超過 2^-20
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contract-late-decay-t20-2pow20-corrected.md"
- date_created: 2026-09-15
- date_modified: 2026-09-15
- summary: "第九段報表的 T20 用雙精度照上一代衰減擬合定義計算；三組材料六頻帶對上一代答案的每頻帶相對差不得超過 2^-20，擬合無效就報錯，不准自動退回。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-late-decay-t20-2pow20.md

## precision-contract-thresholds-live-in-one-registry.md
- title: 精度契約的門檻只住一份登記簿，改值要新紙，公式與案例由變異考卷守
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contract-rulers-live-in-one-registry.md"
- date_created: 2026-09-15
- date_modified: 2026-10-06
- summary: "十個精度契約的門檻常數從產品程式搬到 blueprint/precision_contracts.toml 一份登記簿，每條指名設定它的決策紙；產品程式不准再定義契約常數；改值要同一支合併請求帶新紙；每個契約配一支變異考卷守比對公式與受驗案例。型錄吸音率紙第 7 條「常數住在換算模組」與晚期能量無規入射紙第 5 條「常數住在晚期混響模組」只換住處、物理不動。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-thresholds-live-in-one-registry.md

## precision-contract-totals-root-sum-square.md
- title: 總壓力與能量的精度契約：每條路徑的界線平方相加再開根，直達能量取單精度一格平方
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contract-direct-energy-2pow20.md"
- date_created: 2026-09-12
- date_modified: 2026-09-13
- summary: "第五段起，v3 把 63 條路徑加起來的總壓力跟上一代比，容許差是每條路徑的契約界線乘該條壓力大小、平方相加再開根；反射能量的相對差是那個數的兩倍除以反射總和的大小再加 2^-23；直達能量相對差不超過 2^-23。不准之後放寬；被超出要另立決策。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contract-totals-root-sum-square.md

## precision-contracts-third-tooth-by-collection-and-green.md
- title: 精度契約卡的第三顆牙：「跑過且過」由收集考卷加綠卡合起來守，卡只守存在
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "precision-contract-rulers-live-in-one-registry.md"
- date_created: 2026-09-15
- date_modified: 2026-10-06
- summary: "補強 precision-contract-thresholds-live-in-one-registry 第 5 條、不取代：規矩卡 precision-contracts-live-in-one-registry 的第三顆牙只判登記簿每條指名的紙找得到、變異考卷的函式真的定義了（用程式結構找）；「指名的變異考卷跑過且過」由考卷 test_every_registered_mutant_node_collects（每條指名的節點收集得到）加綠卡（收據沒有 failures、沒有 skip）合起來守，不由卡去讀 junit 收據。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 precision-contracts-third-tooth-by-collection-and-green.md

## receipts-two-layers-cloud-on-status-branch.md
- title: 收據分兩層——雲端那一跑產機器收據推 status 分支，本機派工收據算宣稱
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "cloud-run-authority-and-receipts.md"
- date_created: 2026-09-10
- date_modified: 2026-09-21
- summary: "算數的收據由雲端 verify 那一跑機器打包（每支檢查的離開碼、報告行、junit、run id），跟狀態頁一樣推到機器分支 status，不進主線；本機派工收據留在 repo 外，PR 描述只貼摘要與雜湊，算宣稱。三張等收據的卡改掃 status 分支。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 receipts-two-layers-cloud-on-status-branch.md

## reflection-cost-is-zone-excess-mean-flutter-is-review-alert.md
- title: 反射代價取四區非負超標平均，顫動回音是複核警戒不是淘汰線
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "early-reflections-window-cost-flutter-and-left-right.md"
- date_created: 2026-09-25
- date_modified: 2026-10-14
- summary: "反射類代價只看主位兩支、四區各自先判成非負超標再平均；逐區超標標記與顫動回音警戒獨立掛、平均解不掉；顫動踩到只待複核、不淘汰。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 reflection-cost-is-zone-excess-mean-flutter-is-review-alert.md

## reflection-left-right-difference-is-diagnostic-one-sided-listed.md
- title: 反射左右差只做診斷，單側有反射另列清單，雙側都沒有與缺資料分開記
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "early-reflections-window-cost-flutter-and-left-right.md"
- date_created: 2026-09-25
- date_modified: 2026-10-14
- summary: "聲道匹配多一節反射左右差：逐接收點、逐方向區、逐頻點拿左右各自最強單條反射的相對直達聲級相減，只做診斷、不進代價；一邊有反射另一邊確認沒有記單側、差值留空、另列清單；雙側都沒有與資料缺失各記一種狀態；這一節的狀態不改聲道匹配整類。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 reflection-left-right-difference-is-diagnostic-one-sided-listed.md

## report-bands-include-8khz-octave.md
- title: 報表八度帶納入 8000 Hz
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "frequency-axes-to-8khz-band-and-dense-half-hertz.md"
- date_created: 2026-09-22
- date_modified: 2026-10-06
- summary: "三路報表新增 8000 Hz 八度帶；殘響目標同步生效，鏡像法帶內密軸維持 0.5 Hz。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 report-bands-include-8khz-octave.md

## reset-from-v2-lessons.md
- title: 清空重來，規矩從 v2 事故資料重新長
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "reset-from-v2-fresh-history-own-rulebook.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "2026-09-09 把 v3 治理層整個清空，只留 v2 事故資料與規則藍圖；規矩從 v2-audit/ 重新長，不遷就舊半成品。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 reset-from-v2-lessons.md

## reverberation-assessed-bands-are-comparison-identity.md
- title: 殘響實際評了哪幾帶算進比較身分，評的集合不同就分表
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "assessed-support-is-comparison-identity.md"
- date_created: 2026-09-21
- date_modified: 2026-09-21
- summary: "逐帶平均的類把「實際拿來算代價的頻帶與相鄰配對」當成比較身分的一格；兩個候選評的集合不同就不同表，登記簿有、資料裡整列沒送來的帶算不可估。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 reverberation-assessed-bands-are-comparison-identity.md

## roadmap-stages-six-to-ten.md
- title: 第六到第十段一次排好：有限元素、晚期混響、三路接合與物理量報表、分格材料；計分不接上一代
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "engine-stage-order-three-to-ten.md"
- date_created: 2026-09-13
- date_modified: 2026-09-21
- summary: "第五段之後的路一次排定，之後不再每段開票問做哪個：第六段低頻有限元素的參考解與契約（另加剛性牆子案例對解析解）、第七段有限元素的 v3、第八段晚期混響能量、第九段三路接合加物理量報表、第十段分格材料與多接收點。上一代的計分不接，計分另起；報表只做頻率域。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 roadmap-stages-six-to-ten.md

## rules-section-generated-rest-handwritten.md
- title: 規矩節生成，其餘手寫，上限 200 行
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "entry-files-generated-rules-pointer-line-cap.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "一條規矩一張帶檢查與必紅樣本的卡；CLAUDE.md 的規矩節由卡片生成、CI 比對，其他區塊手寫；全檔上限 200 行寫成常數。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 rules-section-generated-rest-handwritten.md

## stage-five-ism-totals-and-energy.md
- title: 第五段做鏡像法的總壓力與能量，有限元素排第六段、分格材料等有人要
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "engine-stage-order-three-to-ten.md"
- date_created: 2026-09-12
- date_modified: 2026-09-21
- summary: "第四段（每條路徑帶振幅）做完後，第五段把 63 條路徑加起來：每個頻帶的總壓力、直達能量與反射能量，照上一代的定義，先量證據再拍總量的精度契約、才寫 v3。低頻有限元素排第六段獨立開；分格材料等有人真的需要再做。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-five-ism-totals-and-energy.md

## stage-nine-geometric-late-split-by-order.md
- title: 第九段三路接合、細頻率軸與物理量報表（幾何與晚期混響逐階分工）
- status: superseded
- kind: governance
- supersedes: "stage-nine-three-lane-stitch-and-report-random-incidence.md"
- superseded_by: "stage-nine-reflection-order-is-a-setting.md"
- date_created: 2026-09-17
- date_modified: 2026-09-17
- summary: "有限元素與幾何路在最高 300 Hz 交接；幾何路與晚期混響改成按反射階數分工——一到三階的鏡面部分留在鏡像法、每階壓力乘散射留存的平方根，被散射掉的那一份與四階以上全部交給晚期混響，四階以上鏡面不再消失；報表分項、權重、T20 與 T30、無規入射吸音率照前一張紙。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-nine-geometric-late-split-by-order.md

## stage-nine-three-lane-stitch-and-report-random-incidence.md
- title: 第九段三路接合、細頻率軸與物理量報表（幾何干涉項、晚期混響無規入射）
- status: superseded
- kind: governance
- supersedes: "stage-nine-three-lane-stitch-and-report-with-interference.md"
- superseded_by: "stage-nine-geometric-late-split-by-order.md"
- date_created: 2026-09-15
- date_modified: 2026-09-15
- summary: "有限元素與幾何路在最高 300 Hz 交接，幾何路保留三階反射相位並按頻帶平均能量；報表列出三路分項、權重、總和、交接頻率，以及由晚期衰減擬合的 T20 與 T30；幾何能量含直達與反射之間的干涉項；Eyring、f_s 與晚期混響用無規入射吸音率。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-nine-three-lane-stitch-and-report-random-incidence.md

## stage-nine-three-lane-stitch-and-report-with-interference.md
- title: 第九段三路接合、細頻率軸與物理量報表（幾何能量補直達與反射干涉項）
- status: superseded
- kind: governance
- supersedes: "stage-nine-three-lane-stitch-and-report.md"
- superseded_by: "stage-nine-three-lane-stitch-and-report-random-incidence.md"
- date_created: 2026-09-15
- date_modified: 2026-09-15
- summary: "有限元素與幾何路在最高 300 Hz 交接，幾何路保留三階反射相位並按頻帶平均能量；報表列出三路分項、權重、總和、交接頻率，以及由晚期衰減擬合的 T20 與 T30；幾何能量含直達與反射之間的干涉項。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-nine-three-lane-stitch-and-report-with-interference.md

## stage-nine-three-lane-stitch-and-report.md
- title: 第九段三路接合、細頻率軸與物理量報表
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "stage-nine-three-lane-stitch-and-report-with-interference.md"
- date_created: 2026-09-15
- date_modified: 2026-09-15
- summary: "有限元素與幾何路在最高 300 Hz 交接，幾何路保留三階反射相位並按頻帶平均能量；報表列出三路分項、權重、總和、交接頻率，以及由晚期衰減擬合的 T20 與 T30。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-nine-three-lane-stitch-and-report.md

## stage-three-higher-order-reflections-first.md
- title: 第三段先長二階以上的反射，振幅與吸收排第四段
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "engine-stage-order-three-to-ten.md"
- date_created: 2026-09-12
- date_modified: 2026-09-21
- summary: "第二段（直達與一次反射）做完後，第三段先把鏡像法長到二階、三階，仍走逐位元的幾何契約；振幅與材料吸收排第四段，開工前先跑上一代有振幅的參考答案、再拍振幅的精度契約。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 stage-three-higher-order-reflections-first.md

## status-page-not-in-main.md
- title: 狀態頁不進主線
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "backlog-in-issues-status-page-computed.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "「做到哪」由指令從 git 與 GitHub 現算，開工與併入主線各算一次；歷史推到專門分支；唯一手寫的是 20 行以內的下一步意圖。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 status-page-not-in-main.md

## status-page-on-github-pages.md
- title: 機器算出來的狀態頁掛 GitHub Pages
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "backlog-in-issues-status-page-computed.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "「狀態頁不進主線」算出來的那一頁，用 GitHub Pages 從機器專用分支掛成固定網址，每次併主線自動更新。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 status-page-on-github-pages.md

## timbre-gap-inside-scored-range-is-unavailable.md
- title: 音色在實際計分的頻率範圍裡缺一段就是不可估
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "timbre-needs-scored-range-plus-half-smoothing-window.md"
- date_created: 2026-09-21
- date_modified: 2026-09-21
- summary: "音色評估的資料在傾斜擬合範圍或起伏範圍裡面有缺段（含兩端接不到範圍邊界）時回不可估；只有比計分範圍更寬的診斷覆蓋範圍不足時才只掛旗標。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 timbre-gap-inside-scored-range-is-unavailable.md

## timbre-target-tilt-is-flat-from-standards.md
- title: 音色平衡的目標傾斜採平坦標準原文
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "timbre-tilt-target-tolerance-worse-reference.md"
- date_created: 2026-09-19
- date_modified: 2026-09-21
- summary: "音色平衡的目標傾斜採 0 dB／八度，出處標為標準原文——標準給的是以平坦為中心的容許帶，0 是那個形狀換算來的，原文沒有印這個數字。容許帶與較差參考仍是佔位，因此整條維持 baseline。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 timbre-target-tilt-is-flat-from-standards.md

## timbre-tilt-tolerance-and-worse-reference.md
- title: 音色傾斜的容許帶 1.0 與較差參考 2.0（這一條同時升成正式數字）
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "timbre-tilt-target-tolerance-worse-reference.md"
- date_created: 2026-09-20
- date_modified: 2026-09-21
- summary: "傾斜的容許帶取 1.0 dB／八度（標準 ±3 dB 容許帶換算到 80–4000 Hz 擬合段），較差參考取 2.0 dB／八度（沒有原文，產品選擇）；三個數字都拍完，這一條從測試基線升成正式數字，整條出處標產品選擇並逐項寫明。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 timbre-tilt-tolerance-and-worse-reference.md

## v3-own-rulebook-then-promote.md
- title: v3 自建規矩本，跑順再上提
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "reset-from-v2-fresh-history-own-rulebook.md"
- date_created: 2026-09-09
- date_modified: 2026-09-21
- summary: "v3 在 governance/ 自建規矩本從 3.0.0 起，不動舊 BASELINE 2.1.1；skills 留在 AI_TOOLS 不複製；跑順後 governance/ 搬到 standards 成新版；各專案釘版本、手動升。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 v3-own-rulebook-then-promote.md

## verification-report-is-a-whole-second-report.md
- title: 驗證報表是另一份完整報表：300 Hz 以下每 1 Hz，只給最後入選的候選
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "shared-search-flow-v1-stage-two-subset.md"
- date_created: 2026-09-23
- date_modified: 2026-10-01
- summary: "兩階段計算：搜尋報表照正式細軸；最後入選的候選另算一份驗證報表，300 Hz 以下每 1 Hz、整份一次算完、不拼接；報表註明用哪條軸並進場景指紋；頻帶摘要改每八度等權；誰進驗證是前五名加淘汰線兩側、另設總預算。"
- 全文：d2ac541f76c35a007300965704fabcab944db102 版的 verification-report-is-a-whole-second-report.md

## ascii-filenames.md
- title: 檔名、路徑、參數一律英文
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "docs-classes-decision-papers-and-entry-files.md"
- date_created: 2026-09-09
- date_modified: 2026-12-10
- summary: "檔名、目錄名、CLI 參數、欄位名全部 ASCII 英文；內文（人話、決策紙、錯誤訊息）維持中文。"
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 ascii-filenames.md

### 問題

清空前 86 個版控檔案有 42 個是中文檔名。`git ls-files` 預設把中文印成 `"\344\270\273..."` 這種逃逸碼，要加 `-c core.quotePath=false` 才看得懂；macOS 的檔名正規化（NFC／NFD，同一個中文字有兩種位元組寫法）是已知地雷。

### 選項

1. 中文檔名，工具設定去配合。
2. 檔名、路徑、參數、欄位名全部英文 ASCII，內文維持中文。

### 為什麼

機器要碰的名字用機器最不會出錯的字元集；人要讀的內容用人最快讀懂的語言。兩件事分開，不互相妥協。

### 代價

檔名不再一眼看出中文題目，靠 frontmatter 的 `title` 與內文標題補。macOS 那條地雷未實測（目前全在 Linux），是推測。

### 拍板

> **拍板**：老闆 2026-09-09 對話拍板，紙上沒留逐字原話（見拍板段）

老闆，2026-09-09 對話。
