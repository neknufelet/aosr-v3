---
title: 封存歷史摘要 2026 第三季
date_created: 2026-12-10
date_modified: 2027-01-01
status: superseded
kind: archive-history
supersedes: ""
superseded_by: ""
summary: "2026 第三季建立、後來被取代的 77 份決策紙，每份一節：原本的標頭與全文所在的提交；全文用 git show 讀。另收活紙搬出來的舊段落。"
---

# 封存歷史摘要 2026 第三季

每一節是一份已被取代的決策紙，節名就是它原本的檔名；全文在主線提交 `d2ac541f76c3` 的 docs 封存區，用 `git show <提交>:docs/archive/<檔名>` 讀。#1787 併入的節，全文在該提交的 `docs/decisions/` 底下。

後面的「舊段落：<檔名>」節不是被取代的紙，是活紙搬出來的舊段落原文；全文用 `git show <提交>:docs/decisions/<檔名>` 讀。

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

## ranking-row-separates-rank-acceptance-review-recommendation.md
- title: 排名列把名次、外部驗收、複核狀態、推薦狀態分成四格
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "ranking-always-recosts-from-raw-quantities.md"
- date_created: 2026-09-23
- date_modified: 2026-12-10
- summary: "有未解除複核警戒的候選照樣排名、外部驗收的意思不動；可排名列多三格：複核狀態 clear／pending、推薦狀態（今天只有 not_final）、非最終的受控原因清單。"
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 ranking-row-separates-rank-acceptance-review-recommendation.md

### 問題

#445 之後，踩到峰谷警戒的候選不淘汰、照樣排名。排名表只看得到「第 1 名」，讀的人會把它當成已經驗收完的最終推薦；可是那根 +12 dB 的峰還沒加密確認。另一頭，如果把警戒塞進外部驗收，噪音、預算、施工都通過的方案會被說成驗收沒過，也是錯的。

### 選項

1. A：第一名帶警戒時，整體驗收不回「通過」（票身原本寫的做法）。
2. B：不動外部驗收；三個問題拆開各記一格——排名第幾、有沒有已知問題直接不合格（外部驗收）、還有沒有事情沒確認完（複核狀態）——再加一格推薦狀態。

### 為什麼

- 外部驗收回答的是「有沒有已知問題直接不合格」；待加密的峰是「還沒確認完」，不是不合格。混成一個狀態，兩個問題都答錯。
- 狀態用受控字串不用布林值：以後加「已解除」「經認可放行」之類的狀態不必重做契約。
- 原因列清單而不是只給一格：讀的人要知道這一列為什麼還不是最終推薦，而且原因可以同時好幾個。

### 代價

- 今天每一列都是 `not_final`，連沒有警戒的那一列也是；推薦狀態這一格暫時分不出列與列，區分靠 `review_status` 與原因清單。
- 誰可以解除警戒、要什麼證據、加密到多密、人工能不能蓋過，都還沒有；等 #435 與嚴重峰谷判準成熟再開一張票。
- 前台畫面那句人話（「目前排名第 1 ⚠ 峰值警戒尚未解除……尚不能列為最終推薦」）不在這一刀；這一刀只給機器讀的資料，畫面文字等前台那一題。
- 排名輸出多三格。沿用 #445 的處理：同類契約變更不升版本字串，交換格式版本另由 #411 決定。

### 拍板

> **拍板**：老闆 2026-09-23 在 #449 的看法，紙上只記要點、沒留逐字原話（見拍板段）

2026-09-23，老闆在 #449 的看法（摘要，原話要點）：不要動外部驗收的意思——噪音、預算、施工都通過而音色有一個待加密的 +12 dB 峰時，外部驗收沒有失敗。三個問題拆開、不混成一個狀態；輸出四格 `Ranking: Rank 1`／`External acceptance: Passed`／`Review status: pending`／`Recommendation status: not final`。資料結構不要只做布林值：`review_status` 一開始就是受控狀態 `clear | pending`。解除機制晚一張票。

## listening-axis-is-the-loudspeaker-base-bisector.md
- title: 聆聽軸由兩支喇叭連線的垂直平分線決定
- status: superseded
- kind: governance
- supersedes: ""
- superseded_by: "listening-area-channels-mean-and-worst-deviations-are-review-alerts.md"
- date_created: 2026-09-24
- date_modified: 2026-12-10
- summary: "兩聲道擺位自動決定同一候選所有接收點共用的水平前方；幾何退化或非兩聲道時明確不可定。"
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 listening-axis-is-the-loudspeaker-base-bisector.md

### 問題

反射方向分區、聲道比對與空間印象都需要同一個前方。如果周圍接收點各自重選前方，同一候選的方向結果便不能直接比較。房間座標的原始水平角與仰角仍須保留，分區只是相對聆聽軸的視圖。

### 選項

1. 前方＝兩支喇叭連線的垂直平分線，朝喇叭那一側（只看水平方向）；同一個候選方案裡，主位和周圍每一點都用同一個前方；前方跟著喇叭擺位自動算，不用另外填設定。
2. 固定用房間某一面牆當前方，由輸入另外給一格。

### 為什麼

EBU Tech 3276 第 2 版附錄 1 原句為「The monitor loudspeakers should be located symmetrically with respect to the perpendicular passing through the centre of the stereo base」。這提供了幾何旁證；朝向由主位選定、所有點共用，則是票 #351 的產品決定。契約與幾何實作見 `src/aosr/scoring/direction_zones.py`，凍結輸出見 `src/aosr/scoring/reflections_contract.py`。

### 代價

老闆目前只拍了兩支喇叭；單喇叭與多喇叭沒有推定規則。主位落在喇叭連線上時，垂線兩側無法取捨，不能偷用房間牆面或聲道順序補方向。這項前方約定只決定相對角度，不改房間座標原始方向。

### 拍板

> **拍板**：老闆 2026-09-24：「A」

2026-09-24，主對話在對話裡提「前方＝兩支喇叭連線的垂直平分線，朝喇叭那一側（只看水平方向）；同一個候選方案裡，主位和周圍每一點都用同一個前方；前方跟著喇叭擺位自動算，不用另外填設定」，另列「固定用房間某一面牆當前方，由輸入另外給一格」，老闆回「A」。原話記在票 #351 的留言。

同日另問「聆聽軸要不要現在改成多聲道也適用」（兩個選項：不改，第一版只做兩聲道；要改，講一句改成什麼），老闆回「A」，主對話讀成不改並記在票 #351。當時提的延伸（未拍）：多聲道時改成「前方左、右那一對喇叭的垂直平分線」。

## reset-from-v2-fresh-history-own-rulebook.md
- title: 從 v2 事故重長，歷史清空，v3 先自建規矩本
- status: superseded
- kind: governance
- supersedes: "reset-from-v2-lessons.md, fresh-git-history.md, v3-own-rulebook-then-promote.md"
- superseded_by: "engine-first-block-config-shape.md"
- date_created: 2026-09-21
- date_modified: 2026-12-10
- summary: "v3 治理層從 v2 事故與藍圖重新長，遠端版本庫以無父節點歷史重建，規矩本先在 v3 自用驗證，跑順後才上提共用標準。"
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 reset-from-v2-fresh-history-own-rulebook.md

### 問題

三張舊紙處理同一次重啟的三個面向：工作樹留下什麼、版本歷史是否也清掉、以及新規矩先在本專案試還是直接改共用總本。拆開後容易只刪檔卻保留舊歷史，或一開始就讓其他專案一起承受尚未跑過的新規矩。

### 選項

逐張的完整選項在舊提交裡的原紙；`docs/archive/` 的歷史檔只留摘要與全文來源（#1774 壓縮後）。清空紙比較逐份整理半成品與只留事故資料、藍圖後重長；歷史紙比較保留歷史並在新提交刪檔，與用無父節點初始提交且刪除遠端版本庫後同名重建；規矩本紙比較直接升共用總本讓四個專案一起跟，與先在 v3 自建自測、跑順才上提。

### 為什麼

半成品的維護成本已超過價值，保留又會讓後來的規矩不斷遷就舊形狀。若舊歷史仍在，5 個提交與 3 張 PR 仍會被拿來當參考，清空就不完整；但沒有任何會咬的檢查時先鎖 `verify`，只會造出永遠過不了的門。共用總本當時連一支檢查都沒有，直接讓四個專案一起跟是紙上談兵；先在 v3 跑順、各專案釘版本，才能避免抄三份、漂三份。

### 代價

- 清空紙的代價：舊 13 張卡與檢查程式消失，只剩規格描述在 `blueprint/convergence-result.json`；repo 外的備份（`~/aosr-v3-blueprint-2026-09-09/`，含完整 git 歷史 bundle）2026-10-14 已刪除、找不到副本（#822）。
- 歷史紙的代價：舊歷史原本只剩備份 bundle（`~/aosr-v3-blueprint-2026-09-09/aosr-v3-full-history.bundle`），GitHub 上找不到；這份備份 2026-10-14 已刪除，兩顆硬碟與備份區都找不到副本，老闆確認別處也沒有，9/9 以前的歷史救不回來（#822）。
- 規矩本紙的代價：試驗期 v3 與其他專案規矩不一致，上提時要做一次遷移；流程技能不在 repo 內，換機器要先裝共用工具庫。
- 合併帶來的代價：清空內容、清空歷史與先自建後上提在機器眼裡成為同一題；之後其中一題要翻案，得取代整張並重帶其餘仍有效的決定。

### 拍板

> **拍板**：老闆 2026-09-09：「一點點就東西，然後 agent 為了要保留一直遷就被影響。」

- 清空重來：老闆，2026-09-09 對話，原話「一點點就東西，然後 agent 為了要保留一直遷就被影響。」舊紙未記票號。
- 新歷史：老闆，2026-09-09 對話；舊紙未記原話與票號。
- 自建規矩本：老闆，2026-09-09 對話；舊紙未記原話與票號。該紙清空時被清掉，2026-09-10 照原文補回。
- 三張合成一張：老闆 2026-09-21 對話「我想要B」（票 #412），以及同日「決策紙收得太少」的要求。

## engine-grows-by-room-workflow.md
- title: 引擎依可操作的房間流程逐步重建
- status: superseded
- kind: governance
- supersedes: "engine-not-imported-new-home-grows-block-by-block.md"
- superseded_by: "engine-first-block-config-shape.md"
- date_created: 2026-09-12
- date_modified: 2026-12-10
- summary: "交付單位改為可操作功能，不再要求先補齊整個舊子套件。下一階段先建立一個凍結 v2 參考房間，再重建 v3 的輸入、計算與結果對照流程。保留來源隔離、既有成果與測試契約，以及現行雲端驗收。"
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 engine-grows-by-room-workflow.md

### 問題

按舊子套件逐包對齊，能完成個別函式，卻沒有把「輸入房間、計算、看到結果」列為近期交付。
使用者希望改從一個可重跑的參考房間開始，依功能逐步重建、重構或重寫。

### 選項

1. 繼續以舊子套件為交付單位，補齊其公開函式與相容測試。
2. 以可操作功能為交付單位，只實作該功能需要的部分，逐階段擴充。

### 為什麼

每階段都對應使用者看得到的能力，能用少量明確案例建立完整計算路徑，
避免舊資料夾邊界持續擴大相容性工作。參考重跑與獨立幾何核對分別回答
「是否保留指定行為」與「簡單物理關係是否成立」，兩者不能互相代替。

### 代價

不承諾完整覆蓋舊子套件；每階段必須明列尚未支援的功能。
單一參考房間只能支持其案例範圍，後續新增功能與輸入範圍須補相應驗收。
第一階段交付資料與證據，尚不是可操作的 v3 計算器。

### 拍板

> **拍板**：老闆 2026-09-12：「恩」（同意執行交接；階段邊界是助理具體化，不是老闆逐字指示）

2026-09-12，使用者提出回到基本房間流程、依功能逐步重建；助理建議先完成
決策、工作票與交接的轉向，再做 v2 參考房間，使用者回覆「恩」同意執行交接。
上述階段邊界是本次交接的具體化，不把助理的執行細節冒稱為使用者逐字指示。

## 舊段落：engine-first-block-config-shape.md
- 全文：1e899798c6af95f98b0cdc45495912001cbc0982 版的 engine-first-block-config-shape.md

（原第 31～37 行，「選項」段）

1. **範圍**——甲：這一塊只做自己家的 21 支，另外 5 支跟著各自的塊長。乙：這一塊把 26 支一起
   做完，順便長出材料與 scoring 的「最小一角」。
2. **型別**——甲：共用的型別全部沉到第 2 層。乙：不碰 JAX 的沉到第 2 層，碰 JAX 的留第 3 層，
   第 2 層不准載入 JAX。
3. **考卷**——甲：跟治理層同一個工作、同一次執行、一個題數。乙：另開一個擋合併的工作。丙：同一
   個工作、分開跑兩次、兩個題數。丁：同一個工作、**一次**執行、**一份**成績單，但成績單裡按
   資料夾分兩個籃子、各自一個題數（沒進籃子的測試一律紅）。

（原第 64～77 行，「為什麼」段）

- **範圍**：一塊一塊長的意思就是每一塊只碰自己的樓層。第一塊就伸手到另外兩層，等於把三塊揉在
  一起，之後誰都切不開。而且那 21 支彼此不依賴（唯一一條線是 `experiment_schema` 指向
  `receiver_grid`，而前者不在這一批），一張票做得完。仍切兩刀，是因為 `fem_lane` 與
  `stereo_layout` 一載入就開檔：把「路徑怎麼算」跟其餘邏輯混在同一支合併請求裡，路徑算錯的錯會
  被埋住；按讀檔切，這類錯就集中在後半那一刀。
- **型別**：共用型別住第 2 層，因為第 3 層以上每一層都要用它（第 1 層 `runtime` 只放機器開關、
  不拿型別）。真正的限制是**一條路**、不是一層：`zoning` 那一塊要跑在沒有 JAX 的箱子裡，它偏偏
  要拿第 2 層的一個型別；所以第 2 層不准載入 JAX，碰 JAX 的型別只能住第 3 層。封住第 2 層只堵住
  `zoning` 那條路上的一段，整條路碰不到 JAX 才是要守的東西——驗它的是 #136 那張考卷。
- **考卷**：一次跑到底，是因為**收據那一層今天只認一份**（檔名寫死、四個數是整份加總）。分兩個
  籃子是為了兩邊各有一個「最少題數」，引擎長大的時候不會把治理層那條網稀釋掉；沒進籃子的判紅、
  再加一條「載入 `aosr.` 的考卷必須住 `tests/engine/`」的守門，是為了不留沒人守的題。實測兩套
  加起來不到兩分鐘（治理層 295 題、引擎這一塊 160 題），但每次跑其實是兩遍（見代價），所以那個
  數字只是下限。

（原第 81～117 行，「代價」段）

- 那 5 支要靠開票才不會掉（3 支在 #134、2 支在 #135）；`config` 從 26 支變 21 支，全引擎共用的
  頻率格與材料讀取器搬進第 3 層，名字跟內容對不上。第 6 支（`perceptual`）留在第 2 層，靠
  `zoning` 的「早期反射門檻」那個型別沉下來解。
- 「第 2 層不准載入 JAX」是自加的規定，卡上沒有；而且它只堵住 `zoning` 那條路上的一段。整條路
  碰不到 JAX 才是要守的東西，今天沒有機器在驗——擋 JAX 的那張考卷是 #136。在它生出來之前靠人
  守，而且違規只會在那個沒裝 JAX 的容器裡爆，雲端看不到。
- 引擎那批依賴（JAX 等）進來會讓擋合併那個工作變慢，慢多少還沒量。而且**每次跑其實是跑兩遍**：
  「交成績單」那一步會用子程序再跑一次完整全套（不帶任何路徑參數），所以「加起來不到兩分鐘」
  只算了一遍。
- **那個「最少題數」（今天 295）已經含新家最底層那 5 支測試**。換成兩個籃子之後：治理層那個
  籃子的地板要從 295 調成 290（扣掉那 5 支），引擎那個籃子填它自己的實跑數；而總題數也會超過
  今天「地板太舊」那條線，所以這幾個數字要由第一個引擎 PR 一起改。
- **要改的是登記簿的形狀，不只是填兩個數字**：`[junit]` 今天只塞得下一個地板，`governance/loader.py`
  的欄位表要跟著改；判分程式今天是把整份成績單加總成一個數，要改成逐題分籃；還要新增一份
  「有測試不屬於任何籃子」的必紅樣本。三件都要做。
- **「沒進籃子一律紅」擋不到真正會發生的那種**：引擎的考卷寫進治理層那個資料夾，它照樣進籃子、
  照樣不紅，還會把治理層的題數灌大。所以決定 3 多那條守門。
- **那兩個數字進不了收據**：收據只讀一個固定檔名、`pytest` 那一格是一顆物件、四個數是整份加總，
  所以事後回查任何一跑只看到一個總數。門口有兩籃、帳本只有一個數字——這是先接受的限制，兩份
  真成績單在 #140。2026-10-16 依老闆同日拍板就地補正：#140 只放棄另外拆兩份成績單、結案，這條限制照舊接受；兩籃各自的地板、零跳過，以及載入引擎套件 aosr 的考卷要住引擎那一籃，照舊由 `green-must-be-real-green` 在門口判，不撤。雲端收據現在記的是各片各自的題數、失敗、錯誤、跳過四個數與 junit（考卷結果檔）的雜湊、大小，仍不記每一籃幾題。
- 逾時不是「紅一下」：整個工作被砍掉的話，上傳收據片段那一步不跑，**那一跑的收據整條不算數**
  （查不到原因）。而產成績單那一跑的看門狗是 900 秒，剛好等於整個工作的上限——雲端上它永遠
  來不及喊（只在本機有用）。
  2026-12-10 核對補記（#1779）：現在每片上限 30 分鐘、收尾 10 分鐘；雲端看門狗讀那個工作的上限、提前一分鐘喊停（#1439），不再是 900 秒。
- 選項乙（另開一個擋合併的工作）沒被選：它要嘛也得擋合併（要改 GitHub 的 ruleset，只有管理員能
  改），要嘛不擋——那就多一個「只會回綠」的工作。照這一塊的密度往上推（未驗，推測），做到上一代
  那個規模會超過十五分鐘的上限；那時候的出路是拉高上限或換一條跑道，兩條都還沒拍。
- **這次沒有拿掉「每次跑兩遍」**：那是 #140 的事，也是十五分鐘真正的壓力來源。兩個籃子是在現有
  機制上先落地，不碰收據線。（2026-09-14 已由 #270 在 #140 底下拿掉預跑，全套只跑一次。）
- 兩個「最少題數」是手填的數字，鬆緊是 25%——洞的大小跟著題數長。想改成機器自己數的是 #137，
  但那一條以前被否過一次（票 #35，理由是靜態算出來的會跟實跑對不上），#137 要先回答那個理由。
  2026-10-26 依老闆同日拍板就地補正：#137 選 A，綠燈卡加一條「版控裡每支考卷檔都要在收據裡收到
  至少一題」，比的是檔案與 classname 兩份名單、不推數字，以此回答 #35；兩個手填數字與 25% 照留，
  同一支檔少幾題但沒少光仍只靠它們。
- 排除開關不帶，所以上一代那 19 支檔、305 個測試在新家要一題一題決定：改寫成不看環境的版本，
  或者明說不帶。
- 這一輪量到的數字有一部分是估的（全引擎真的要拆的 10 支、約兩千三百行），標未驗。

## 舊段落：five-seats.md
- 全文：8cbfcc0ef5b106ae8c4c1629f9fe82dbcc20ce83 版的 five-seats.md

2027-01-01（#2278）瘦身時搬出來的原文，一字未改。「決定」段只收日期、出處、事故或舊寫法沒留在活紙的那幾條；現行條文以活紙為準。

（原第 15 行，文首「拍板」）

> **拍板**：老闆 2026-09-09 對話拍五席（紙上沒留逐字原話）；2026-10-30 流程分級原話「#992：先試那八條」，11-10 起流程改由指揮自定；派工規則 Florian 2026-12-10 定、12-11 放寬、12-13 同意搬進本紙；新考卷防膨脹紀律（60 秒門檻）Florian 2026-12-22 拍板（#2072）；0～3 級分流 Florian 2026-12-24 核准（#2143）；合併前後程式一模一樣時不等主線第二次就更新 8765，Florian 2026-12-25 核准（#2152）；大功能分段驗收與大包輕審，Florian 2026-12-27 核准（#2207）；整套在跑時下一段可以先開工，Florian 2026-12-27 核准；審查判準與考卷併檔，Florian 2026-12-30 核准（#2232）

（原第 30 行，「角色」指揮）

- 指揮：現在開著的視窗。拆票、派工、收結果、寫決策紙；兼架構、寫單、文件、排程。派工單會比要改的程式還長時，指揮自己改；審不審照下面的分流表，要審的照樣交另一家審（2026-12-09）。

（原第 32 行，「角色」驗收）

- 驗收：以雲端檢查為主；指揮只親自重跑票上具名的高風險斷言。改寫 v2「終審要親跑、不採信任何報告」。2026-12-09 起：引擎、數字、存檔的改動，驗收者先照派工單的目標與驗收條件自己寫驗收案例（輸入、邊界、預期），寫完才看改動；介面改動不另寫案例，先給老闆定案才送審（見下面「作業順序」）。結論只有三種：通過、不通過、證據不夠（寫出缺哪一項驗證）。

（原第 50 行，「作業順序」第 4 條）

4. 雲端怎麼跑：第二步（#269，雲端依檔案自動分檔位）上線前，0～3 級都照跑現有的全部檢查；上線後才依檔位跑。兩個階段都一樣：合進主線後照跑十二片全套，全綠才更新 8765；只有合併前已過全套、合併前後程式一模一樣時不等這一次（條件見「機器與合併」第 2 條，#2152）。

（原第 102～103 行，「證據」第 4、5 條）

4. 新寫的考卷一定要先在沒改的舊程式上跑出紅、再在新程式上跑出綠，兩次輸出都附上；舊程式上沒紅過的考卷不算數（2026-12-09）。
5. 不是指揮派出去的審查（例如 Florian 另外找的）抓到的問題，也跟收回來的審查一樣自己核：先回程式碼核對、能重現就先重現，才開票派工（Florian 2026-12-12 糾正，指揮轉述）。

（原第 120～122 行，「要先問 Florian 的事」標題與第 1、2 條）

**要先問 Florian 的事**（指揮定，以 Florian 2026-12-11 的事前確認清單為準，#1888）
1. 數字與品味：需求、錢、品味，以及分數、權重、門檻、精度、改哪個計算裝置。問精度、計算裝置的題時，四格先寫現在怎麼做、各選項差多少時間與誤差（指揮定，2026-12-14，#1894）。
2. 改規則：決策紙、規矩卡、入口檔、交接檔。改規則的合併請求要 Florian 本人核准才合（Florian 2026-12-12，#1875）；合併請求由 Florian 的帳號開、GitHub 不讓他核准自己開的，所以他在工作項目上回覆核准就算數，合併前把原話與日期貼到合併請求留言（Florian 2026-12-13「在這裡回就算數」，指揮轉述）。

（原第 127 行，同一節末句）

其餘技術與流程由指揮自己定，做完回報結果與實際分鐘數（Florian 2026-11-10）；真的卡住照「卡關找誰」。

（原第 129 行，「畫面流程」標題）

**畫面流程**（指揮定：交接檔 11-24 版加「先自己上預覽實測」，#1888；2026-12-24 起定案移到送審之前，#2143）

（原第 132～133 行，「流程分級」標題與第 1 條）

**流程分級（#992 八條，指揮自定）**
1. 整套考卷交給雲端 `verify` 跑，本機不跑全套（Florian 2026-12-11，見「機器與合併」第 1 條）；修補之後中間只跑紅的與改到的考卷，推之前跑規矩檢查、ruff（寫法檢查器）與改到的考卷。下面四種情況原本要在推前跑本機全套，現在改由雲端 `verify` 當全套，派工單要寫明「讀這份設定的考卷檔整檔跑、不准只挑幾題」：

（原第 143 行，「流程分級」第 7 條）

7. 合併照下面「機器與合併」第 4 條。計算量不准悄悄膨脹（#461）：新的精細度預設只進驗證；每項改動記每個候選多幾秒，明顯變慢先問；逾時紅了先保留並判讀紀錄，有依據確認是環境問題才重跑，不反覆跑到綠（老闆 10-22）。

（原第 149～151 行，「新考卷防膨脹紀律」三條）

1. **優先共用既有底座，併回同功能原檔**：新功能補測與退修先找同功能既有考卷檔直接補在原檔，不另開只有 1～3 題的碎檔或冷啟動新檔（如 `*_r1_*.py`）；只有原檔逼近寫法警衛單檔行數上限、60 秒警戒線、會把純邏輯塞進慢檔或瀏覽器檔，或原檔屬分片設定認定的共用底座時，才可說明原因另開。〔誰會發現違反：派工單明載＋審查看差異見無合法例外卻新開 3 題以下碎檔直接退回；事後靠主線檔案清單盤點查到，非自動擋合併守衛〕
2. **純邏輯不開瀏覽器**：只驗 API、後端邏輯或文字訊息、沒測排版／圖形／真實瀏覽器互動的題目，改用不開瀏覽器的呼叫端。〔誰會發現違反：每次載入＋審查把關，非自動擋合併守衛〕
3. **單檔耗時警戒線（60 秒）**：單支新考卷檔在雲端超過 60 秒（或既有檔因本支改動暴增超過 60 秒），須在合併請求說明無法再共用底座的理由，否則退回減重。〔誰會發現違反：每次載入＋審查對照雲端收據把關，非自動擋合併守衛〕

（原第 154～162 行，「機器與合併」第 1～9 條）

1. 本機最多同時 3 個測試行程，經工作區（`~/aosr-v3-work/`）的 testslot 排隊腳本排隊；老闆在算時降回 1 個（Florian 2026-12-11 放寬）。只跑有改到的考卷和相關的 `slow_*`，整套考卷交給雲端跑。測試要設 `XLA_PYTHON_CLIENT_PREALLOCATE=false`（或 `JAX_PLATFORMS=cpu`）。
2. 老闆在算的時候：不重開 8765、不跑重的工作、一次只跑一個效能量測。要動 8765（含 `src/` 合併後重開）前先確認沒有人在算，沒人在算才用工作區的 restart-only 重開（指揮定，#1888）；`src/` 合併後的重開預設還要等主線那一跑十二片全綠（#2143）。三件都查到就不等（#2152）：①合併前那一跑十二片全綠，而且同一跑 `timing-history` 印的是「檔位 full」（輕量檔位也會十二片全綠）；②同一跑 `verify` 的 checkout 緊接著 `git log -1 --format=%H` 印出的完整 40 碼，跟要上線的主線提交，兩顆的樹雜湊（`gh api repos/neknufelet/aosr-v3/git/commits/<40 碼> -q .tree.sha`）相同；③重開前再看一次，主線沒有再前進。任一件不成立或查不到，照舊等。主線那一跑照舊在背景跑完，產收據、更新狀態頁與戰情頁。
3. 提交用 Florian 的 GitHub 身分推；預設在 florian-coder，Florian 許可時可以從其他機器推（Florian 2026-12-11）。repo 是公開的，不准放 Florian 的真實資料或截圖。
4. 合併條件（2026-12-09 起）：分流表要的審查或定案做完、雲端 `verify` 綠、驗收行綠就合，不另問老闆；由指揮自己合（Florian 2026-12-11）。0～2 級一班車一支合併請求，獨立開的照舊 5 到 7 支一批；大功能整個只合一支功能合併請求。改規則的合併請求例外，照「要先問 Florian 的事」第 2 條。雲端重跑要整個流程一起重跑。一支合併請求只寫做完的票的 `Closes`，合併前確認都連上（做法見 `docs/decisions/issue-lifecycle-backlog-status-and-closing.md`）。
5. 家目錄保護清單。家目錄 10-14 清過（只刪裝得回來的）：`aosr-v2`（含 `.venv`，重產答案用它）、兩棵唯讀樹、`~/room-acoustic-data` 不准動。（2026-10-14，#824）
6. 重的程式（吃記憶體或跑很久）開獨立隔間：`systemd-run --user --scope` 加記憶體上限與 `OOMPolicy=continue`。10-15 一支 30 GB 被砍，系統把整個終端分頁連對話、工人、網頁一起收掉。要撐過對話換段的長計算改用 `systemd-run --user --unit=<名>`（使用者服務、不加 `--scope`）：11-11 換段時 `--scope` 開的三支一起被收掉。背景跑的東西要定時查：輸出停了、某個行程一直滿載超過預期，就去看，不要等它自己回報。
7. 客戶資料三句底線（#314，現在就生效，機器偵測等第一個客戶專案才立卡）：私有資料只住本機工作目錄或私有 repo，不進這個公開 repo；公開 repo 只放參考房與合成資料；收據、票、決策紙不准帶客戶名、地址、量測原檔。
8. 驗收行的順序是先提交、拿到新 head、驗過、改好合併請求內文，最後才推（先推後改的話，推觸發的那一跑讀到舊的驗收行會紅，是規矩在做事；新開的合併請求就在建立時把驗收行帶進去）；改內文用 `gh api -X PATCH`（`gh pr edit` 在這台會失敗，有時還不報錯），不管用哪一種，改完都要回讀內文確認。等合併的期間主線往前走了，要用一顆 merge 提交跟上、再驗一次新 head。（2026-09-19）
9. 判紅綠一律讀 junit 收據（植錯腳本靠「N failed」那行會判錯）。（2026-10-01）

（原第 165～171 行，「為什麼」段）

- v2 施工者自己改測試過關記七次；找碴者有寫權限就自己修掉再說沒事；派工工具把逾時當成功九次；每票走凍結鏈累積 636 份過程紀錄。指揮不寫程式，兼任其他角色沒有利益衝突。
- 派工單只帶原話與計畫：施工與驗收的人看不到指揮的設定與對話，單上沒寫就不知道；夾帶指揮的猜測會把審查帶偏。
- 流程分級：10-28 到 10-30 量到時間大頭在開合併請求之前；那兩天雲端紅 5 次，本機全套只抓得到 1 次，另外 3 次只在雲端機器或映像上出現，每支都跑本機全套換到的安全不多（#992 10-30 兩則留言）。試行期間（#992 逐支記錄）照第 1 條跑了全套的支，本機抓得到的錯都在推前抓到；#1024、#1025 兩支該跑全套卻因本機在跑搜尋沒跑，雲端各紅一次，所以第 1 條補了「改由雲端當全套」那一句與派工單的寫法。
- 0～3 級分流：舊條文前半寫每一支都審，純前端免審只補在後面，條文前後打架，結果改一個介面文字也走完整審查；所以改成一張表，輕的併車、重的不鬆。
- 大功能分段與大包輕審：一次審完整個大功能會漏，每個小步都審又拖慢；所以骨架先審、完整計算集中審一次。搬家與退役的行數多但沒有新行為，比位元組與讀者比重看一遍更準。
- 邊跑邊往下做：整套跑一趟二十幾分鐘，每一段都停著等，時間花在等而不是做；只准往前一段，紅了要重做的最多就是那一段。
- 審查判準與交件攔截（2026-12-30）：2026-12-29～30 三支 3 級加速票耗時約一半花在退修循環，源頭包含派工單寫列不完的保證、交件自述與驗收條件矛盾仍送複審、各審查單對擋合併與另票標準不一，以及重複建立已驗收據；明確入口失敗點、先核殘留風險矛盾、統一三版比對判準並共用已核收據，可在不鬆任何物理、精度、04 身分與資料底線下減少無效往返。

（原第 174～181 行，「代價」段）

- 驗收信任 CI 收據，CI 沒涵蓋的高風險項要在票上點名，否則沒人跑。
- 流程分級：少跑本機全套，換來雲端偶爾多紅一次（一趟十幾到二十幾分鐘）。八條沒有前後數字撐，要收緊或放寬之前得先重量一次時間線。
- 派工規則：八格派工單每張都要寫滿，小改動也一樣。
- 新考卷防膨脹紀律：三條皆靠載入與審查把關、非自動擋合併守衛，若審查時沒核對雲端逐檔秒數仍可能漏網。
- 0～3 級分流：0、1 級沒有獨立 AI 審查，少一雙眼睛，靠相關考卷與合進主線後的十二片全套兜底，偶爾會主線先紅再補修；分級目前靠人判，判低了機器不會響（等 #269）；合批車裡一張票卡住會拖到同車的票。不等主線第二次就更新 8765，少了換一批雲端機器再考一次，只在那一次才紅的問題要等 8765 換好之後才看得到。
- 大功能分段與大包輕審：草稿期間 `acceptance` 一直是紅的，看燈的人要知道那是預期；輕審判錯了機器不會響，靠上面兩張清單與「缺一件就升級」擋。
- 邊跑邊往下做：這一段後來紅了，下一段先做的可能要改或重做；有沒有超過一段靠指揮看，機器不會響。
- 審查判準與交件攔截：擋或另票、交件矛盾核對與不設行數的微修邊界皆靠審查者與指揮把關，機器不會自動響；另票所依「正式路徑走不到」的前提可能隨日後改動失效，靠票面明記前提與重查時機、合併前必填票號、歧見不得由指揮降級放行，以及 5 支核心票試行後回看控管。

（原第 184～198 行，「拍板」段）

- 老闆，2026-09-09 對話。
- 2026-10-30，流程分級試行：老闆原話「#992：先試那八條，一週後（11-06）……比一次，看三個數：每支從第一筆提交到合併多久、雲端紅幾次、多跑了幾趟雲端。紅的次數明顯變多就退回原做法。」（#992 留言 6514052147）。11-10 老闆把技術與流程改成指揮自定（交接檔記的原意）。2026-11-26 指揮把八條寫進本紙當現行做法，第 1、3 條補的那兩句是指揮的判斷；同一支合併請求關 #992。
- 2026-12-10 Florian 定派工規則（派工單、驗收、證據、卡關、停止、機器與合併、試行）；12-11 放寬本機測試行程數、整套交給雲端、由指揮合併、許可時可從其他機器推；12-13 停止規則定案（原話見「停止條件」）；12-13 Florian 同意派工規則只放倉庫、指揮的設定只留一行指過來（指揮轉述）。
- 2026-12-13 Florian 看衝突清單時問「這邊是在講甚麼　是我要決定的？」，流程類由指揮定、以 Florian 最近一次講的版本為準（#1888）：「要先問 Florian 的事」照 12-11 清單、「畫面流程」用交接版加先自己上預覽實測、本機全套交雲端（12-11）、8765 有人在算不重開、一支合併請求只關做完的票並確認連上。
- 2026-12-13（#1886）流水帳改成標題清單時，「機器與合併」第 5～7 條及第 8、9 條、流程分級第 7 條的「新的精細度預設只進驗證」（#461，2026-09-23）從流水帳 `docs/cairn/lessons-and-standing-context-2026-10.md` 原文照搬（出處日期與票號照原文），不是新的拍板。
- 2026-12-15 Florian 定規則統一放倉庫、指揮的記憶不再抄一份（指揮轉述）；記憶裡倉庫還沒有的兩條搬進本紙：「證據」第 5 條與「要先問 Florian 的事」第 1 條的後一句，出處日期照記憶原文。
- 2026-12-22 Florian 於 Orca 工作項目 115（事件 e3969）核准新考卷防膨脹紀律三條與 60 秒單檔警戒線（原話：「照這三條寫進流程決策紙（60 秒門檻，不動 CI 規矩卡）」），由 #2072 寫入本紙。
- 2026-12-23 Florian 核准純前端改動看過預覽就算驗收、一天併一批、雲端只跑一次：指揮在工作項目上提這個改法，他回「可以，就這樣」；起因是介面重整 8 棒拖了三天，他說改前端不該用算 FEM 那一套（指揮轉述），寫入「機器與合併」第 4 條（#2114）。
- 2026-12-24 Florian 核准 0～3 級分流與合批車（#2143）。起因（指揮轉述的原話）：「我能不能一些東西一起坐在去合併審查 改一個就又要等審查」「不是 我是說像隔壁改文字,就又要跑一趟全餐,很蠢」「……如何可以降地審查的頻率,或是合併審查 並且確實落實……」；09:18 看完改動清單回「1.先做這個要不然我受不了」。
- 2026-12-24 這次取代的舊條文：12-09「每一支都審，只改考卷的也審」改成照級別審，只改考卷的歸 2 級併批審；12-23 純前端免審改住分流表，並收窄成只有 1 級免審，畫面背後的狀態判斷改歸 2 級、要審；12-23「引擎、數字、存檔照舊完整審」改以 3 級清單為準，不碰那份清單的一般小修歸 2 級。
- 2026-12-25 01:30 Florian 核准（#2152，工作項目 130 確認卡，事件 `e4832`）：問「合併前後程式一模一樣時，要改成不等雲端第二次就直接更新 8765 嗎？」，回「要改，以後都這樣（建議）」。取代 12-24（#2143）「合進主線後跑十二片全套，全綠才更新 8765」一律都等的做法；條件不成立時照舊等。
- 2026-12-27 Florian 核准大功能分段驗收與已審舊碼大包輕審（#2207）：02:04（工作項目 146，事件 `e5375`）「採路 D 全套（改粗棘輪＋先打通小房骨架＋先驗真房再刪替身＋舊碼大包輕審，並放寬行數／考卷地板上限）（推薦）」。
- 2026-12-27 03:15（工作項目 148，事件 `e5413`）Florian 對六項確認清單回「1～5 全核准 ＋ 升 GCP 32 核開機，直接開專屬新對話開工（推薦）」；清單第 1 項含四關審查與清單內大包輕審，第 4 項是骨架凍結就開草稿、每波收尾推一次、必要時保留舊地板先量。條文細節是核准計畫的內容，不是逐字原話（原話由派工單轉錄，施工者沒看到原始對話）。
- 2026-12-27 Florian 核准大功能分段時邊跑邊往下做：先說「重寫我們的範圍切乾淨不就可以分開考考卷」；再被問「先邊跑邊往下做，同時把放錯位置的共用檔提前搬好，切乾淨後再分塊考，可以嗎？」，選「可以（建議）」。寫入「大功能分段驗收」第 8 條，並改掉同節第 4 條與「流程分級」第 2 條會讓人以為要停著等的句子。搬共用檔與分塊考還在調查，這次沒有改規則。原話與條文大意由派工單轉錄，施工者沒看到原始對話。
- 2026-12-30 16:55（工作項目 159，事件 `e6014`）Florian 核准整合審查加速定案（派工寫明入口與失敗點並先核退修殘留風險、停止條件明訂擋合併／先問／另票與不設行數微修邊界、複審分工共用已核收據、修正指揮重跑矛盾，維持既有四類輕審不擴大至搬家）與新考卷併回同功能原檔防膨脹紀律第 1 條（#2232），原話「好，就照這 5 件改（建議）」（原話由派工單轉錄，施工者沒看到原始對話）。
