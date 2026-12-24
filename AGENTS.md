# 開工只讀這份
`CLAUDE.md` 只指向這裡。動契約、裁判或門檻先查[決策紙總目錄](docs/decisions/index.markdown)。
- 分數、權重、門檻、精度與計算裝置只有 Florian 能改。要改先問，不准為過關放寬。
- 新考卷先在舊程式跑紅，再在新程式跑綠，附兩次輸出。
- 公開專案不放客戶真實資料（#314）。
- 停止條件 → `docs/decisions/five-seats.md`「決定」節。
- 引擎在 `src/aosr/`，舊引擎不搬。每段交付可跑的小功能，從第一行起遵守全部規矩。
- 一票一樹，開、列、拆只走 `uv run python -m governance.worktrees`。
- 規矩節與決策紙總目錄由程式產生。改卡、增刪決策紙或改標題與摘要後，跑 `uv run python -m governance.render_entry`。
## 驗證
- 推前跑 `uv run python -m governance.run_checks`。整套測試交雲端 `verify`，本機不跑（Florian 2026-12-11）；本機沒有全套收據 `governance/receipts/pytest.junit.xml` 時，`green-must-be-real-green` 那支算本機不算。
- 本機只是宣稱，雲端 `verify`（程式與完整測試）和 `acceptance`（驗收行）都綠才算。
- `tests/engine/slow_*.py` 雲端不收，改到相關的由驗收者合併前在本機跑（排隊與行程數見 `docs/decisions/five-seats.md`「機器與合併」）。
- 審查與合併分 0～3 級，一張票照動到的最高那級走，細則以 `docs/decisions/five-seats.md`「審查與合併 0～3 級分流表」為正本：
  - 0 級純文件：免獨立 AI 審查，指揮自核差異；改規則照舊要 Florian 核准。
  - 1 級純改字、純樣式、純視覺：Florian 看預覽或改前改後截圖定案，免獨立 AI 審查。
  - 2 級一般功能與修補、畫面判斷邏輯、只改考卷：併批一次審。
  - 3 級高風險核心（物理計算、分數、權重、門檻、精度、存檔格式、幾何與材料模型、共用考卷底座、鎖檔、規矩卡、檢查程式、雲端工作流程）與認不出類型的檔：維持完整獨立審查與慢速考卷。
  - 工人只推分支，不自己開 PR；畫面與用字先定案再送審；0～2 級搭合批車。
## 索引（決策紙一題一檔）
- 狀態 <https://neknufelet.github.io/aosr-v3/>
- 待辦 <https://github.com/neknufelet/aosr-v3/issues>
- [全案交接](handoff.md)
- 待拍板、暫緩卡看票標籤 `decision`、`deferred-cards`
- 引擎交付 `docs/decisions/engine-first-*.md`
- 派工、審查、驗收、重跑 `docs/decisions/five-seats.md`
- 工作樹 `docs/decisions/worktrees-*.md`
- 開票、關票 `docs/decisions/issue-lifecycle-*.md`
- 合併與雲端 `docs/decisions/main-branch-*.md`、`docs/decisions/cloud-run-*.md`、[工作流程](.github/workflows/)
- 雲端紅燈、跨機容差 `docs/decisions/verification-split-*.md`
- 踩坑、長計算的舊紀錄（只剩標題，全文去 git 查）`docs/cairn/lessons-*.md`
- 使用或重錄舊答案前先查家目錄保護（`docs/decisions/five-seats.md`「機器與合併」第 5 條），再讀 `docs/decisions/legacy-answers-*.md`
- 立卡、退卡 `docs/decisions/card-admission-threshold.md`、`docs/decisions/card-admission-criterion-*.md`、`docs/decisions/candidate-cards-*.md`
- 立卡、退卡來歷 [方向](DIRECTION.md)、`v2-audit/lessons.json`、`blueprint/cards-38.json`
- [規矩檢查](governance/checks/)與[必紅樣本](governance/fixtures/)
- 寫決策紙 `docs/decisions/docs-classes-*.md`
- 改精度、分數或排名前先停問 Florian → `docs/decisions/precision-contracts-*.md`、`docs/decisions/quality-evaluation-*.md`、`docs/decisions/ranking-*.md`、`docs/decisions/candidate-envelope-*.md`
- 房型或搜尋 `docs/decisions/optimization-stages-*.md`、`docs/decisions/shared-search-*.md`
- 第三階段或顯卡精度 `docs/decisions/stage-three-*.md`、`docs/cairn/fem-stage3-*.md`
- 封存決定 `docs/archive/history-2026-q*.md`
## 習慣（靠人守）
- 大包資料寫檔，派工只給路徑。代號回原檔核對。
- 數字附證據，沒跑標「未驗，推測」。狀態入版控前先問能否現算。
- 作者先自測。高風險審查並行。
- 跟老闆一次一題，四格白話（發生什麼事／結果／我建議／你回什麼）。英文名詞同句用中文說明用途。
<!-- rules:begin generated from governance/rules - do not edit -->
規矩共 37 張，擋合併 37 張，只提醒 0 張，都有機器檢查。紅了讀 `governance/rules/<id>.toml`。
<!-- rules:end -->
