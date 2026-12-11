# 這個 repo 怎麼工作

開工先讀這一份。「規矩」那一節由規矩卡生成、被標記包住，手改雲端即紅；標記外四節手寫，改完跑 `uv run python -m governance.render_entry` 重生（它同時寫 `CLAUDE.md` 那一行指路）。這一份有行數上限，所以每一節都不留閒話：空行也算一行。
## 座標
- 這個 repo 是 v3 的治理層——規矩本身；每一條規矩都從 v2 的事故長出來，不從舊 repo 搬。
- 產品程式（引擎）的新家是 `src/aosr/`：舊引擎**不搬進來**，一段一段長——一段＝一個跑得起來的小功能，從第一行起就被全部規矩咬；決定見 `docs/decisions/engine-first-block-config-shape.md`。
- 一條規矩一張卡：卡在 `governance/rules/`、檢查程式在 `governance/checks/`、必紅樣本在 `governance/fixtures/`。
- 拍板過的決定一題一張紙，在 `docs/decisions/`：要動契約、裁判或門檻，先去那裡找那張紙。
- 一張票一個資料夾 `~/aosr-v3-work/<票號>-<短名>/`，worktree（第二個工作目錄）住它底下的 `tree/`、分支同名；開樹、列樹、拆樹只走 `uv run python -m governance.worktrees`（`new`／`list`／`remove`），不手打 `git worktree add`；決定見 `docs/decisions/worktrees-live-with-the-work-folder.md`。
- 來源資料：v2 的事故在 `v2-audit/lessons.json`，候選規則與每張卡的規格在 `blueprint/cards-38.json`。
## 驗證
推之前一行跑完全部規矩檢查（每張卡一支，加 ruff 寫法檢查器；約一分鐘）：`uv run python -m governance.run_checks`；測試綠燈那一支要先 `uv run pytest --junitxml=governance/receipts/pytest.junit.xml` 產收據，沒有收據時標「本機不算」。本機跑出來的只是宣稱，雲端 `verify`（程式與完整測試）與 `acceptance`（核合併請求驗收行）兩個必要檢查都綠才算數。
跑真搜尋、真終點的重考卷住 `tests/engine/slow_*.py`，雲端不收，合併前由驗收者在本機跑。
## 去哪裡看
- 機器算出來的那一頁（開著的票、每支檢查最近的結果）：https://neknufelet.github.io/aosr-v3/
- 拍板過的決定：`docs/decisions/`，一題一檔。
- 要拍板的題：GitHub issue 標籤 `decision`；還在等條件才立得起來的卡：標籤 `deferred-cards`。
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
一條規矩一張卡，卡住在 `governance/rules/`，每張卡自帶檢查程式與必紅樣本。下面一行是一張卡人話的第一句（整段住在卡上），括號裡是它擋不擋合併。

- **acceptance-verdict-points-at-head**（擋合併）：合併請求的內文必須有一行「驗收：通過 <完整提交 id>」，而且那顆提交要等於這支合併請求此刻的 head：驗收之後又推了新提交，head 變了、那一行就對不上，紅——這正是「修完沒再驗就合」的形狀。
- **answer-files-carry-provenance**（擋合併）：從上一代唯讀樹抓來的答案檔必須把「哪一顆提交、哪一天量的、乾不乾淨」寫在檔頭、而且要跟登記簿裡那一顆一樣：一份答案檔要帶出身，出身就是 donor 記號與 env 兩塊，字串等於 [settings] 登記的那一顆 commit（四十位）與那個 tag。
- **capability-table-backed-by-evidence**（擋合併）：能力與驗證範圍表 `src/aosr/config/data/capabilities.toml`（一個入口一節、一個條件組合一條，每條標 validated 驗過／experimental 試驗中／unsupported 不支援）要有證據撐，三條：①標 validated 的每一條，evidence（證據）至少要指名一個考卷節點「考卷檔::測試函式」（考卷住 tests/engine 底下、檔名與函式名都以 test_ 開頭、用程式結構在最外層找得到），答案檔（blueprint 底下真的存在的）可以加、單獨不算證據——資料沒有考卷去比它就不算驗過；②每一節入口的 module（模組點記法）在 src 底下要有對應的 .py（單檔或套件），表寫了程式沒有就紅；③status 只認三個值，自創的等於沒有狀態。
- **check-exit-code-honest**（擋合併）：每支檢查的離開碼要誠實：0 是真的掃過而且乾淨、1 是抓到違規、2 是這一跑不算數。
- **child-process-tests-forward-cpu-pins**（擋合併）：開子行程的考卷要把雲端設好的三格處理器釘選帶進子行程：`tests/` 底下呼叫 `child_process_env(...)`（建計算子行程的環境，只繼承白名單）的每一處，都必須直接寫成共用小工具的第一個引數 `forward_cpu_pins(child_process_env(...))`（小工具住 `tests/engine/_cpu_pins.py`）。
- **ci-jobs-cannot-die-quietly**（擋合併）：雲端那一跑不准無聲死掉，九條：紅了不准不擋、離開碼不准被吞掉、job 不准漂綠也不准沒有上限、不准有只會回綠的空 job、擋得住合併的那幾個 job 每一步都要留得下離開碼、推機器分支的重試次數要跟卡上登記的一樣、必要檢查的 job 不准被跳過、冒名或過濾、同一層不准有重複的鍵、每一步要有 run 或 uses。
- **commit-author-allowlisted**（擋合併）：本次 PR 整段提交範圍（base..head，不只 HEAD）的每一筆，author 與 committer 兩個 email 都必須在 `governance/authors.txt` 名單裡，否則紅。
- **decision-paper-structure**（擋合併）：決策紙一題一檔，格式與取代關係由機器守，封存歷史摘要的舊紙節也納入同一條取代鏈。
- **doc-frontmatter-and-dates**（擋合併）：docs 底下的設計文件與知識文件要有齊全的標頭，份數逐類有上限、全部加起來另有一個總量上限，docs 各類與兩份入口檔的每一行都有字元上限，各類裡面不准再分層，登記類別的單份決策紙另有行數上限。
- **doc-numbers-match-config**（擋合併）：docs 文件裡用行內程式碼標記的設定值，必須跟指名的 TOML 設定表相等，否則擋合併。
- **entry-files-rendered-from-registry**（擋合併）：入口檔的規矩節由登記簿生成，不是手寫的：標記之間的內容必須等於用 `governance/rules/` 底下每一張卡重生一次的結果，手改即紅、加了卡沒重生也紅；標記缺一個、多一個、或前後顛倒即紅（界線量不出來就不知道哪一段是產物）；卡宣告的每一份入口檔都要在，而且第二份起是**指路牌**——內容必須逐字等於卡上登記的 `pointer_text`，多一字少一字都紅（規矩與手寫段只住在原稿裡，指路牌只負責把人指去原稿）；標記之間出現卡上 `placeholder_markers` 列的那幾種佔位字樣即紅，標記外面的手寫段不管（那是人的地方）；任何一份的行數超過這張卡登記的上限即紅——歷史往決策紙與知識區沉，不往入口檔堆。
- **exemptions-need-expiry**（擋合併）：每一筆「放行」都要寫得出為什麼、以及什麼時候失效。
- **fenics-answers-carry-provenance**（擋合併）：FEniCS 凍結答案檔要帶出身，而且紅了不准只換數字重錄：`blueprint/` 底下任意深度的 .json，schema 命中登記前綴，或檔名命中登記樣式，就是受管答案；出身欄位要齊且非空、映像 digest 要等於登記值、題目檔的 SHA-256 要由機器重算相等。
- **file-placement-allowlist**（擋合併）：檔案放哪裡走白名單，名字一律 ASCII，兩條：①repo 根層與 docs 根只准出現這張卡列出的檔名與目錄名，多一個檔、多一個目錄（含隱藏目錄）就紅——清單寫在這張卡自己的 [[allowlist]]，不寫死在檢查程式裡，改寬清單要走 PR；②git ls-files 全集（含未被忽略的未追蹤檔）的每一個路徑都必須是純 ASCII，非 ASCII 只准出現在卡宣告的必紅樣本樹底下，那是刻意的壞樣本、由後設測試單獨餵。
- **four-roles-different-actors**（擋合併）：收據不准由被查的那一跑寫，也不准由人寫：每一份雲端收據的 written_by.run_id 不准等於 run.run_id（被判的那一跑自己寫自己的收據，就是施工者自審自報），而且來源檔裡它最後一筆提交的 author 與 committer 都必須是卡上登記的機器身分（人手推上 status 分支的收據一律紅）。
- **green-must-be-real-green**（擋合併）：測試那盞綠燈要是真的綠：pytest 產的 junit 收據按 `classname` 前綴分成卡上登記的幾個籃子（治理層的考卷住 `tests/`、引擎的住 `tests/engine/`，各籃各自一個最少題數），而且 `tests/` 底下載入了引擎的套件 `aosr` 的考卷必須住卡上指名的引擎那一籃目錄（放錯籃子不算放外面）；`skipped` 必須等於 0（資源缺席就 fail，不准 skip 成非紅）、每一籃的收集數不准低於那一籃登記的地板、收集到零個測試（pytest 說「沒收到測試」的那個離開碼）一律紅不是綠、沒有 `classname`（收集期就爆掉的檔）或沒落進任何籃子的 `<testcase>` 也紅、收據自己的 `tests` 屬性跟實際的 `<testcase>` 個數對不上也紅（雲端收據抄的是屬性那一格）、收據裡有 failures／errors 也不准當綠。
- **identity-strings-generated**（擋合併）：版控裡的文件出現的 commit sha 與雲端 run id 必須解析得到：docs 底下的 .md 與幾份根層檔（清單在這張卡的 [settings]）裡，完整的 sha 與夠長、同時有數字與字母的短 sha，必須在本機物件庫解析得到（不上網）；卡上登記位數的純數字串當雲端 run id，必須是收據鏡像裡某一份的 run id。
- **issues-closed-only-by-merged-pr**（擋合併）：人手關的票超過零張就紅：每一張關掉的票（issue，GitHub 上的待辦票）都必須有一個**合進主線**的關票 PR（合併請求），沒有的就是人手關的，一張都不准有。
- **layers-import-downward-only**（擋合併）：新引擎的資料夾有高低順序，底下的不准去拿上面的東西，也不准繞成一圈；只有最底下那一層 `runtime` 可以動 JAX（算數用的函式庫）的全域設定和環境變數（開機前給程式的設定）。
- **merge-gate-read-back**（擋合併）：合併門口的設定要從伺服器回讀比對：主線的 ruleset 必須是登記的那一個、還在生效、掛在預設分支上、沒有人能繞過（這一格 GitHub 只交給 admin 看，雲端的 token 看不到；看得到就比、看不到就在輸出明說「這一格這一跑沒守」），而且四條規則都在——不准刪、不准非快進、走 PR 且候選一改舊核准就作廢、必要檢查含 `verify`（程式與完整測試）及 `acceptance`（驗收行），而且分支要跟上主線才准合。
- **no-model-names-in-entry-files**（擋合併）：每次開工都會載入的檔——兩份入口檔，加上 `docs/decisions/` 底下每一份決策紙——**全文**不准出現卡上字典列的那些字：`model_words`（各家模型的名字）、`cli_words`（模型家那幾支 CLI 的名字）、`quota_words`（講「用得完／用不完」那類字樣）三張清單，比對不分大小寫、只咬整個詞——前後不准是英文字母或底線，所以名字後面接版本數字一樣咬，`.` 與 `-` 兩邊算斷開（名字被寫進網址、檔名、複合詞裡照樣咬）。
- **physics-constants-single-source**（擋合併）：基礎物理量（聲速、空氣密度、參考聲壓、黏度、ρc 即空氣的特性阻抗＝密度乘聲速）只有一份來源：產品設定檔 `src/aosr/config/data/physics_constants.toml`，凍結案例用案例自己的條件。
- **precision-contracts-live-in-one-registry**（擋合併）：精度契約的尺（門檻數字）只准住在一份登記簿 `blueprint/precision_contracts.toml`，產品程式不准再開第二個家、改值要帶新紙、每一條要指得到紙與變異考卷。
- **receipt-authority-is-the-cloud-run**（擋合併）：算數的收據來自雲端那一跑，自報的離開碼不算：每一份收據的 authority 必須是卡上登記的那個值、run id 是整數而且寫在回查得到的網址裡；GitHub 記的 job 結論是綠而收據裡任何一支檢查的離開碼非零就紅——這一條從 raw 重算，不信收據自己的 consistency 欄，因為中間有一層把離開碼吞掉正是要抓的事；每一支檢查要有 signal 欄，被訊號殺掉（逾時）的離開碼必須是基底加訊號號碼，被記成 0 就紅——被殺掉不是完成；收據的 schema 比卡登記的還新就回 2、比卡舊的按它自己那版判——新規矩不准回頭把舊收據判成無效。
- **receipt-schema-complete**（擋合併）：雲端收據的欄位要齊全、每個數字要有證據：頂層、run、written_by、每一支檢查的必填欄位都在（欄位名按收據的 schema 版本住在這張卡的登記簿），checks 不准是空的；pytest 那一格不是 null 時四個數都是整數，而且登記了證據的版本要帶 junit 的雜湊與大小——數字是從那一份算的，沒有雜湊就是一個沒有證據的數字；每一支檢查的離開碼是整數、判決收據那一行是字串，只有卡上登記「本來就不印那一行」的那幾步准是 null；檔名裡的 run id 與第幾次嘗試要等於內文，head_sha 要是完整的 commit id。
- **refs-and-links-resolve**（擋合併）：文件裡的路徑與連結都要解析得到，也不准指到 repo 外。
- **rule-card-required-fields**（擋合併）：規矩卡必填「怎麼查、壞樣本在哪、擋得住還是只會叫、裝在哪個 job」四欄，缺一欄、掛載點寫不滿四段、執行者填人或本機 hook、或宣告的 job 沒真的接到 CI，一律紅。
- **scan-scope-has-no-holes**（擋合併）：每張卡宣告的掃描面（scope）必須等於那支檢查實際列舉出來的檔案集合，兩者不等即紅——宣告了沒掃到是洞（卡面看起來有人守，那些檔實際上沒人看），掃了沒宣告是越權（卡面看不出它會咬到那裡）。
- **secrets-never-committed**（擋合併）：密碼、金鑰、`.env` 一進版控就紅，現在的樹與**全部歷史**都要掃。
- **status-page-computed-not-typed**（擋合併）：進度、待辦、狀態一律由機器現算，不准手寫進版控。
- **style-guard**（擋合併）：寫法警衛，掃版控裡的每一支 .py（扣掉必紅樣本樹與本機工具目錄），五條。
- **tests-isolated-from-real-env**（擋合併）：測試不准依賴環境現況，也不准寫進真的 repo。
- **thresholds-live-only-in-registry**（擋合併）：門檻數字只准住在卡的登記簿，檢查程式與卡的人話裡不准再寫一次。
- **tmm-answers-carry-provenance**（擋合併）：TMM 凍結答案要帶齊出身、對上登記的原套件提交與機器重算的題目雜湊，改答案數字時也要留下重錄身分變更。
- **type-guard**（擋合併）：型別警衛，掃版控裡的每一支 `.py`（Python 程式檔）與 `.pyi`（型別存根檔）（扣掉必紅樣本樹與本機工具目錄），兩層，第二層刻意獨立於 `mypy`（型別檢查器）。
- **uv-single-entrypoint**（擋合併）：環境交給 uv 管，`uv run` 是唯一入口，三條。
<!-- rules:end -->
