# Handoff

只在接手整個專案時讀。平常開工只讀 `AGENTS.md`。進度看 GitHub 票 <https://github.com/neknufelet/aosr-v3/issues> 與狀態頁 <https://neknufelet.github.io/aosr-v3/>。
要老闆拍板的題看 GitHub 票的 `decision` 標籤。現行規則以決策紙與 `docs/decisions/five-seats.md` 為準；引擎背景、分工沿革與踩過的坑的舊紀錄在流水帳 `docs/cairn/lessons-and-standing-context-2026-10.md`，只剩標題、全文去 git 查，不再往裡加。

## 派工者用（專案外的工作區）

- 自己定的事逐列記在工作區 `material-system/` 的決定表；派工、審查、量測範本在工作區 `_templates/`。
- 已拍板（照做，不重問）：#309、#557、#558、#461、#705 這幾題 10 月拍的細節，原話在各票；cairn 那份的「10 月拍板摘要」是當時的摘要，只剩標題、全文去 git 查。

## 動手前要知道（現行規則住 `docs/decisions/five-seats.md`，這裡只指路）

- 畫面流程 → `docs/decisions/five-seats.md`「決定」節的「畫面流程」。
- 施工與審查：派誰照主對話的記憶（公開 repo 不寫工具與模型名）；誰自己寫照 `docs/decisions/five-seats.md`「角色」的指揮那一條（派工單比程式長就自己改）。流程分級（整套交雲端、審查幾位、植錯）照同一張的「流程分級」；派工單、證據、卡關、機器與合併也在同一張。
- 停止規則 → `docs/decisions/five-seats.md`「決定」節的「停止條件」（Florian 2026-12-13 定案）
- 老闆不打指令：網頁在 `http://florian-coder:8765`；什麼時候能重開照 `docs/decisions/five-seats.md`「機器與合併」第 2 條（有人在算不重開；restart-only 在工作區 `585-search-sampler/`）；物理身分變了老闆結果才要重算；工作樹：一票一資料夾 `~/aosr-v3-work/<票號>-<短名>/tree`，開拆只走 `uv run python -m governance.worktrees`；留著不拆的舊樹與理由是 cairn 那份的舊紀錄（全文去 git 查）。
- 哪些事要先問、其餘自己做：`docs/decisions/five-seats.md`「要先問 Florian 的事」；什麼時候停：同一張的「停止條件」。沒有退回機制，CPU 只用 pydiso、出錯就報錯看原文（2026-09-13）；轉貼的覆核不是老闆原話也不是拍板，照做就記成主對話的判斷。客戶資料不進這個公開 repo（#314）。

## 備查

- 立卡見 `DIRECTION.md` 的「鐵律」，必紅樣本含控制樣本。加考卷的合併請求順手把 `green-must-be-real-green.toml` 那一籃的地板調到實跑數；外部模型走 calling-other-models 並留收據，主對話逐條重跑；派工單、終審與合併照 `docs/decisions/five-seats.md`；工人沙箱沒網路、看不到 GPU；共用零件：`governance/loader.py`、`governance/exit_codes.py`、`tests/test_fixture_runner.py`。

## 這份怎麼寫

- 只留接手整個專案需要的指路與未定案的原文，不寫進度或待辦。指路每行一件事、兩百字以內。是規則的寫進決策紙，不是規則的留在票與提交說明。
- 有題要問就開決策票，照 `AGENTS.md` 的四格回報，每格兩三句，最多兩個選項並說選哪個。
- 給機器看的代號只出現在接手指路與備查。全篇用日常講法，英文名詞同一句配中文。
- 超過 60 行就砍；repo 外的路徑只寫到目錄、不寫帶副檔名的檔案（refs 卡會咬）；不寫 commit 與雲端 run 編號（identity 卡會咬）。
