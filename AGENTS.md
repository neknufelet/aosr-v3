# 開工只讀這份
`CLAUDE.md` 只指向這裡。動契約、裁判或門檻先查決策紙。
- 分數、權重、門檻、精度與計算裝置只有 Florian 能改。要改先問，不准為過關放寬。
- 新考卷先在舊程式跑出紅，再在新程式跑出綠，附兩次輸出。
- 公開專案不放客戶真實資料（#314）。
- 停止條件 → `handoff.md` 的 #245 停止規則、`docs/decisions/five-seats.md`「決定」節的審修輪次，兩版待 Florian 定案。
- 引擎在 `src/aosr/`，舊引擎不搬。每段交付能跑的小功能，從第一行起遵守全部規矩。
- 一票一樹，開、列、拆只走 `uv run python -m governance.worktrees`。
- 規矩節不手改。改卡後跑 `uv run python -m governance.render_entry`。
## 驗證
- 推前跑 `uv run python -m governance.run_checks`。要計入本機全套測試，先用 `uv run pytest --junitxml=governance/receipts/pytest.junit.xml` 產收據。
- 本機只是宣稱，雲端 `verify`（程式與完整測試）和 `acceptance`（驗收行）都綠才算。
- `tests/engine/slow_*.py` 雲端不收，合併前由驗收者在本機跑。
## 做什麼事讀哪份
決策紙在 `docs/decisions/`，一題一檔，`*` 省略檔名後段。
- 查狀態 → <https://neknufelet.github.io/aosr-v3/>
- 查待辦 → <https://github.com/neknufelet/aosr-v3/issues>
- 待拍板、暫緩卡 → 票標籤 `decision`、`deferred-cards`
- 接手全案 → `handoff.md`
- 引擎交付 → `engine-first-*`
- 派工、審查、驗收與重跑 → `five-seats.md`
- 工作樹 → `worktrees-*`
- 開票、關票 → `issue-lifecycle-*`
- 合併與雲端 → `main-branch-*`、`cloud-run-*`、`.github/workflows/`
- 雲端紅燈、跨機器容差 → `verification-split-*`
- 使用或重錄舊答案前先查家目錄保護 → `docs/cairn/lessons-*`
- 使用或重錄舊答案 → `legacy-answers-*`
- 立卡、退卡 → `card-admission-threshold.md`、`card-admission-criterion-*`、`candidate-cards-*`
- 查立卡、退卡來歷 → `DIRECTION.md`、`v2-audit/lessons.json`、`blueprint/cards-38.json`
- 查規矩檢查與必紅樣本 → `governance/checks/`、`governance/fixtures/`
- 寫決策紙 → `docs-classes-*`
- 改精度、分數或排名前先停問 Florian → `precision-contracts-*`、`quality-evaluation-*`、`ranking-*`、`candidate-envelope-*`
- 改房型或搜尋 → `optimization-stages-*`、`shared-search-*`
- 改第三階段或顯卡精度 → `stage-three-*`、`docs/cairn/fem-stage3-*`
- 查踩過的坑與長計算 → `docs/cairn/lessons-*`
- 查封存決定 → `docs/archive/history-2026-q*`
## 習慣（靠人守）
- 大包資料寫檔，派工只給路徑。代號回原檔核對。
- 數字附證據，沒跑標「未驗，推測」。狀態入版控前先問能否現算。
- 作者先自測。高風險審查並行。
- 跟老闆一次一題，四格白話（發生什麼事／結果／我建議／你回什麼）。英文名詞同句用中文說明用途。
<!-- rules:begin generated from governance/rules - do not edit -->
規矩共 36 張，擋合併 36 張，只提醒 0 張，都有機器檢查。紅了讀 `governance/rules/<id>.toml`。
<!-- rules:end -->
