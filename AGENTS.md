# 這個 repo 怎麼工作

平常開工只讀這份，按工作查索引。`CLAUDE.md` 只指到這裡。
- 分數、權重、門檻、精度與計算裝置只有 Florian 能改。要改先問，不准為了變綠放寬標準、刪考卷或改鬆考卷（`docs/decisions/five-seats.md` 第 30 行）。
- 新考卷先在舊程式跑出紅，再在新程式跑出綠，兩次輸出都附上（`docs/decisions/five-seats.md` 第 36 行）。
- 停止條件 → `handoff.md` 的 #245 停止規則、`docs/decisions/five-seats.md` 第 37 行的審修輪次，兩版待 Florian 定案。
- 公開 repo 不放客戶真實資料（#314）。
## 座標
- 引擎在 `src/aosr/`，舊引擎不搬。每段交付一個跑得起來的小功能，從第一行起遵守全部規矩（`docs/decisions/engine-first-block-config-shape.md`）。
- 拍板過的決定一題一張紙，在 `docs/decisions/`：要動契約、裁判或門檻，先去那裡找那張紙。
- 規矩節是機器印的，不要手改。改卡後跑 `uv run python -m governance.render_entry` 重生。
## 驗證
推之前一行跑完全部規矩檢查（每張卡一支，加 ruff 寫法檢查器；約一分鐘）：`uv run python -m governance.run_checks`；測試綠燈那一支要先 `uv run pytest --junitxml=governance/receipts/pytest.junit.xml` 產收據，沒有收據時標「本機不算」。本機跑出來的只是宣稱，雲端 `verify`（程式與完整測試）與 `acceptance`（核合併請求驗收行）兩個必要檢查都綠才算數。
跑真搜尋、真終點的重考卷住 `tests/engine/slow_*.py`，雲端不收，合併前由驗收者在本機跑。
## 做什麼事讀哪份
- 查狀態與待辦 → 狀態頁 <https://neknufelet.github.io/aosr-v3/> 與 GitHub 票 <https://github.com/neknufelet/aosr-v3/issues>
- 要拍板的題：GitHub issue 標籤 `decision`；還在等條件才立得起來的卡：標籤 `deferred-cards`。
- 接手整個專案才讀 → `handoff.md`
- 派工、審查、驗收與重跑 → `docs/decisions/five-seats.md`
- 一票一棵工作樹，開、列、拆只走 `uv run python -m governance.worktrees`（`new`／`list`／`remove`） → `docs/decisions/worktrees-live-with-the-work-folder.md`
- 開票、關票 → `docs/decisions/issue-lifecycle-backlog-status-and-closing.md`
- 合併門口與雲端流程 → `docs/decisions/main-branch-two-required-checks.md`、`docs/decisions/cloud-run-authority-and-receipts.md`、`.github/workflows/`
- 雲端紅了、查跨機器容差 → `docs/decisions/verification-split-stand-in-wiring-and-cross-cpu-tolerance.md`
- 使用或重錄上一代答案 → `docs/decisions/legacy-answers-three-roles.md`，先查下方踩過的坑裡的家目錄保護清單
- 立卡、退卡 → `docs/decisions/card-admission-threshold.md`（提案）、`docs/decisions/card-admission-criterion-three-machine-form.md`、`docs/decisions/candidate-cards-not-built.md`
- 查立卡、退卡的來歷 → `DIRECTION.md`、`v2-audit/lessons.json`（事故）、`blueprint/cards-38.json`（候選規格）
- 查卡的檢查與必紅樣本 → `governance/checks/`、`governance/fixtures/`
- 寫決策紙 → `docs/decisions/docs-classes-decision-papers-and-entry-files.md`
- 改精度、分數或排名（先停，Florian 的數字） → `docs/decisions/precision-contracts-geometry-energy-amplitude-fem.md`、`docs/decisions/quality-evaluation-seven-categories-three-layers.md`、`docs/decisions/ranking-always-recosts-from-raw-quantities.md`、`docs/decisions/candidate-envelope-and-comparison-identity.md`
- 改房型或搜尋流程 → `docs/decisions/optimization-stages-room-with-positions-then-layout-then-zoned-materials.md`、`docs/decisions/shared-search-flow-v1-stage-two-subset.md`
- 改第三階段或顯卡精度 → `docs/decisions/stage-three-gradient-search-objective-findings-and-template-rounds.md`、`docs/decisions/stage-three-objective-jax-rulers.md`、`docs/decisions/stage-three-six-category-gpu-single-precision-ruler.md`、`docs/cairn/fem-stage3-reduced-model-vs-direct-2026-10.md`
- 查踩過的坑、家目錄保護與長計算 → `docs/cairn/lessons-and-standing-context-2026-10.md` 的「踩過的坑」
- 查封存決定 → `docs/archive/history-2026-q3.md`、`docs/archive/history-2026-q4.md`
## 七條習慣（沒有機器在守，踩過才寫下來的）
1. 大包資料不塞進派給工人的指示裡，寫成檔案只給路徑。
2. 每個數字都要帶證據，沒真的跑過就標「未驗，推測」。
3. 交叉引用的代號都要回原始檔對一次——工人會編出很像真的代號。
4. 寫的人先自己測但不能自行宣布通過；審的跟寫的不同家，一般一位、高風險兩個角度並行；審一輪修一輪，修補只複查差異。
5. 手寫的狀態檔一定會過期，寫進版控前先問機器算不算得出來。
6. 跟老闆一次一題、四格白話（發生什麼事／結果／我建議／你回什麼）。
7. 每個英文名詞旁邊同一句要有中文說它在做什麼。
<!-- rules:begin generated from governance/rules - do not edit -->
## 規矩
所有規矩都有機器檢查，除標「只提醒」外都擋合併。紅了再讀對應的卡 `governance/rules/<id>.toml`。

- acceptance-verdict-points-at-head：合併請求的驗收結論要指到要合的那顆提交
- answer-files-carry-provenance：上一代答案檔要帶來源與環境紀錄
- capability-table-backed-by-evidence：能力與驗證範圍表要有證據
- check-exit-code-honest：檢查程式的離開碼要誠實
- child-process-tests-forward-cpu-pins：開子行程的考卷要帶三格處理器釘選
- ci-jobs-cannot-die-quietly：雲端工作不准無聲失敗
- commit-author-allowlisted：進主線的每一筆提交，身分都要在名單裡
- decision-paper-structure：決策紙的結構與取代鏈
- doc-frontmatter-and-dates：文件標頭要齊全，份數與篇幅有上限
- doc-numbers-match-config：文件標記的設定值要與設定表一致
- entry-files-rendered-from-registry：入口檔的規矩節由登記簿生成，手改即紅
- exemptions-need-expiry：放行要有理由與到期日，過期即紅
- fenics-answers-carry-provenance：FEniCS 凍結答案要能追溯來源與重錄紀錄
- file-placement-allowlist：檔案位置走白名單，路徑只用 ASCII 字元
- four-roles-different-actors：收據不准由被查的那一跑或人手寫
- green-must-be-real-green：測試綠燈要有真實收據
- identity-strings-generated：文件裡的提交與雲端執行編號要能查到
- issues-closed-only-by-merged-pr：票只能由合進主線的合併請求關閉
- layers-import-downward-only：引擎下層不准引用上層
- merge-gate-read-back：合併門口的設定要從伺服器回讀比對
- no-model-names-in-entry-files：入口檔與決策紙避開模型相關禁詞
- physics-constants-single-source：基礎物理量只用一份來源
- precision-contracts-live-in-one-registry：精度契約的門檻只住一份登記簿
- receipt-authority-is-the-cloud-run：收據以雲端執行結果為準，自報的離開碼不算
- receipt-schema-complete：雲端收據欄位要齊全，每個數字要有證據
- refs-and-links-resolve：文件路徑與連結要能解析，不能指向專案外
- rule-card-required-fields：規矩卡的必填欄位要齊全
- scan-scope-has-no-holes：宣告的掃描範圍要與實際列舉的檔案一致
- secrets-never-committed：密碼、金鑰與 .env 不進版控，歷史也要掃
- status-page-computed-not-typed：進度、待辦與狀態由機器現算
- style-guard：寫法警衛
- tests-isolated-from-real-env：測試不依賴環境現況，也不寫進真實專案
- thresholds-live-only-in-registry：門檻數字只住在卡的登記簿
- tmm-answers-carry-provenance：TMM 凍結答案要能追溯來源與重錄紀錄
- type-guard：型別警衛
- uv-single-entrypoint：環境由 uv 管理，uv run 是唯一入口
<!-- rules:end -->
