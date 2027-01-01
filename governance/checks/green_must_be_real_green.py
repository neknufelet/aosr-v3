#!/usr/bin/env python3
"""測試那盞綠燈要是真的綠：只讀 pytest 產的 junit 收據，不讀人抄的數字。

收據路徑、地板過期的倍數與**籃子表**寫在卡自己的 ``[junit]`` 表裡（``path`` ＋
``floor_stale_ratio`` ＋ ``[[junit.bucket]]``），**這支檢查沒有預設值**：掃描根底下沒有
任何一張卡宣告 ``[junit]``，就回 2 說「沒東西可判」，不會自己挑一個路徑去看。

**一份成績單、兩個籃子（決策紙 docs/decisions/engine-first-block-config-shape.md 的第三題）**

一次 pytest 只交一份 junit 收據（``tests/conftest.py`` 的規矩），但收據裡按 **``classname``
的前綴**分成幾個籃子：治理層的考卷住 ``tests/``、引擎的住 ``tests/engine/``，於是
``classname`` 長成 ``tests.test_build_status`` 與 ``tests.engine.test_aosr_runtime``。
每個籃子各自一個「最少題數」與一條「地板過期」線，引擎長大的時候不會把治理層那條網稀釋掉。

**逐個 ``<testcase>`` 分籃，不把 ``<testsuite>`` 屬性加總。** 一個 ``testcase`` 的
``classname`` 命中卡上登記的哪一個前綴就落進那一籃；**取最長符合的前綴**（``tests.`` 與
``tests.engine.`` 同時符合時算 ``tests.engine.``）。**沒命中任何前綴的 ``testcase`` 一律紅**
——沒被分進任何籃子的考卷就是沒有人守的題，加了新目錄卻忘了登記籃子會在這裡亮燈。

**分籃只有一份判準**（票 #149）：核心是 :func:`_bucket_of_module`——一串模組段**逐段**比前綴、
取最長符合。收據那邊餵 ``classname``（:func:`_bucket_of_classname`）、原始碼那邊餵考卷的檔案
路徑（:func:`_bucket_of_source`），兩邊只各自做自己的正規化，改一個籃子前綴只有卡上那一處要動。
逐段比不是講究：拿字串前綴比的話，籃子前綴少寫尾巴那一點（``tests.engine``）就會把
``tests.engineering.…`` 吞進引擎那一籃，兩籃的地板同時算錯。

**第一組 收據本身（v2 事故 skips-disguise-red-as-green 的形狀）**

1. 收據不存在 → 紅。沒有收據就是沒有綠。這一條刻意不是 2 也不是 0：「檔不存在就當乾淨」
   正是 v2 的病根，而「檔不存在所以我沒法判」在這張卡的語境下也是假話——收據該由卡宣告的
   那個 job 產出來，它不在就是那一跑沒跑測試。
2. ``classname`` 是空的 → 紅，而且訊息要說得出**這是收集期爆掉，不是分籃分錯**。pytest 收到
   collection error 時交出來的 ``testcase`` 就長這樣（``classname=""``、通常裡面一個
   ``<error>``），那一題根本沒跑到；把它當成「不屬於任何籃子」會誤導人去改籃子表。
   這一條刻意不看有沒有 ``<error>``：空 ``classname`` 自己就是「這個 testcase 講不出它屬於
   哪一籃」，有沒有那個元素都要紅。
3. 沒落進任何籃子的 ``classname`` → 紅。分籃分錯跟收集期爆掉是兩件事，訊息分開寫。
4. 收據自己的 ``<testsuite tests="…">`` 屬性加起來不等於實際數到的 ``<testcase>`` 個數 → 紅。
   收集數改成逐個 testcase 數之後，屬性那一格就沒有人讀了，而雲端收據
   （``governance/status/build_receipt.py``）抄的正是那個屬性：一份 ``tests`` 寫 9999、實際只有
   幾個 ``testcase`` 的收據，門口判綠、帳本卻記下一個沒人驗過的數字。這一條把兩邊對起來，
   那張收據自相矛盾就紅。
5. ``skipped == 0``。屬性與 ``<skipped>`` 元素數取大的那個，所以把屬性改成 0 也躲不掉。
   v2 那一跑是 3,311 collected／12 skipped／failures 0／離開碼 0，當年這就算「綠」；
   D5 併入後那 12 支真跑起來，露出 5 條本來就存在的紅。
6. 收集數 0 → 紅（pytest 離開碼 5「沒收到測試」就是這個形狀；v2 的 REPO-5 還撞過 cwd 錯、
   離開碼 4、SKIPPED 0 次而測試一次都沒跑）。收集數為 0 的時候只報這一條，不再重複報
   「低於地板」，省得看不出真正的病。
7. **每一個籃子**的收集數 ``>=`` 那一籃的 ``collected_floor``。地板是登記在卡上的數字，
   某籃掉下去就是那一籃有測試不見了。
8. **每一個籃子**的收集數 ``<=`` 那一籃的 ``collected_floor × floor_stale_ratio``。地板離
   實跑數太遠等於沒有地板：地板 16、實跑 74 的時候掉掉一半測試也還在地板上面，離開碼照樣
   是 0。所以「地板過期」本身就是一條紅，訊息直接寫該怎麼修（加卡的 PR 順手把那一籃的
   ``collected_floor`` 調到實跑數）。倍數寫在卡上不寫死在程式裡；跟上一條互斥，同一籃不會
   兩邊都報。刻意不改成「地板 = 卡數 × 回合數」由機器算：回合數今天是 6，明天多一回合就要
   改程式，而且 ``tests/`` 底下不只後設測試那幾支，算出來的數字會跟實跑數對不上（issue #35）。
9. ``failures``／``errors`` 都必須是 0。真綠的定義裡沒有「有紅但我當它綠」這一種。
9-2. 版控掃描面上 ``tests/`` 任意深度、檔名符合 pytest 預設 ``test_*.py`` 或
   ``*_test.py`` 的每支考卷檔，都要在收據裡收到至少一題；整支沒收到就紅。比的是檔案名單與
   ``classname`` 名單，不是 #35 否掉的推算總題數。檔案路徑換成模組段後，沿用
   :func:`_segments` 逐段比 ``classname`` 的前綴，取最長符合；巢狀類別算同一支檔，
   ``tests.test_ab`` 不算 ``tests/`` 裡的 ``test_a.py``，空 ``classname`` 不算任何檔。零 testcase
   時這一條不報，只留原本的零收集判準。**抓得到**整支檔沒題（全改名、刪光、被排除或漏收）；
   **抓不到**同一支檔少幾題但沒少光，仍靠地板；地板與過期倍數照留。輔助檔與
   ``conftest.py`` 不算考卷。``pyproject.toml`` 若宣告 ``python_files``（``[tool.pytest]`` 那一層或
   ``ini_options`` 那一層都算），回 2：考卷檔的檔名樣式被改了，這條規則的名單跟著改之前不判。
   **抓不到**把 ``-o python_files=…`` 寫進 ``addopts`` 或 ``PYTEST_ADDOPTS`` 那一種改法。
   一支考卷檔的模組路徑是另一支的前綴（``tests/`` 裡的 ``test_a.py`` 與 ``test_a/`` 底下的考卷檔）也回 2：
   那時類別底下的題講不出是哪一支檔的，取最長會讓空檔冒領；兩支檔換成同一條模組路徑（資料夾名字帶點，
   資料夾 ``a.b`` 與 ``a`` 的子資料夾 ``b`` 各一支 ``test_x.py``）同樣回 2。
   單機與分片合併收據共用同一份名單。

``skipped``、收集數 0、``failures``／``errors`` 這三條刻意留在**整份收據**這一層（不逐籃報），
因為它們判的是 v2 那幾筆事故的形狀——整份收據的 skip／collect error／紅；逐籃報會讓同一筆病依
籃子數量重複印好幾次。逐籃算出來的 ``failures``／``errors``／``skipped`` 三格只是順手數出來，
**判定不在那裡**。

**第二組 收據的來源與跑法（不然收據可以是任何一跑留下的）**

10. 卡宣告的那個 job 裡（含它 ``run:`` 呼叫的、進得了版控的腳本）必須真的有一步在跑 pytest。
    測試步驟整個被拿掉、收據卻還在，綠燈就跟這一跑的程式碼沒有關係了。
11. 那些跑 pytest 的地方必須把 junit 寫到卡宣告的那個路徑（``--junitxml=<path>``），
    路徑不一樣也算沒綁上。
12. 正式跑法只有一種：不准 ``--deselect``／``--ignore``／``-k`` 排除清單，不准 ``--collect-only``
    冒充跑過，不准把離開碼吞掉（``continue-on-error: true`` 與吞掉失敗的 shell 字樣）。
    v2 的 deselect 邏輯藏在 ``nightly_hermetic.sh`` 裡，所以第 10～12 條都要遞迴進 workflow
    ``run:`` 呼叫的腳本一起掃，光看 yaml 看不出來。
13. pytest 設定只准寫在 ``pyproject.toml``。另一份 ``pytest.ini``／帶 pytest 段的 ``tox.ini``
   ／``setup.cfg`` 就是第二套跑法，裸 pytest 跟 CI 跑的不再是同一套。

**第三組 考卷住哪裡（放錯籃子不算放外面）**

14. **掃描面上的一支考卷如果載入了 ``aosr.``（＝它是引擎的考卷），它就必須住那一籃的目錄。**
    **哪一籃是引擎那一籃由卡自己說**（``[junit]`` 的 ``engine_bucket``，票 #148），檢查程式
    不再從籃子表猜「最深的那幾籃」——猜法兩個方向都失守過：那一籃被刪掉就回空集合、整條守門
    靜靜關掉；卡上多一籃就多一個合法的家。那一籃換成目錄的方式不變（一個 ``classname`` 前綴
    就是一條點分開的模組路徑，``tests.engine.`` → ``tests/engine``），只有一支考卷住在那個
    目錄裡才算住對。**卡指到籃子表裡沒有的籃子一律回 2**（這一跑不算數）：讀不到判準不准
    變成「沒有違規」；把那一格從卡上刪掉則是卡壞掉（``governance/loader.py`` 判）。
    這一條要擋的不是「沒進籃子」——那有第 3 條。沒進籃子會被擋下；**放錯籃子不會**：一支引擎
    的考卷寫進治理層那個資料夾，它照樣進治理層那一籃、照樣不紅，而下一張卡又會被要求把治理層
    的地板往上調，那個數字就被引擎的題灌大了。之後治理層真的掉了考卷，還在那個被灌大的地板
    之上，離開碼照樣是 0。

    判準是 ``ast`` 解析出來的，不是正則猜的。**抓得到與抓不到逐條列出來**，不讓這一條聽起來
    比實際強：

    * 抓得到——``import aosr``／``import aosr.x``／``from aosr import …``／``from aosr.x import …``；
      以及把**字面字串**交給 ``import_module``／``__import__`` 這兩個名字（位置參數或
      ``name=`` 關鍵字都算，``from importlib import import_module`` 之後的 ``import_module(…)``
      一樣算）。
    * 抓不到——相對 import（``from . import aosr``，那指的是同一棵套件樹裡的名字，不是引擎套件，
      刻意跳過）；用變數／``+``／f-string 拼出來的模組名字；把 ``import_module``／``__import__``
      **改名**之後呼叫的（``from importlib import import_module as im`` 之後的 ``im(…)``）；
      ``getattr(importlib, "import_module")(…)``；``exec``／``eval``。

    後面這幾種的成本都是零，靜態解析拿不到，這一條今天就是抓不到，不是漏寫。規則改寬之前
    不許把抓不到的說成抓得到。

**沒做的那一條，以及為什麼**

卡的第 2 版規格還要求「收據的 mtime 必須晚於 job 開始時間，否則回 2」，這支檢查沒做：
沒有可靠、可重現的「job 開始時間」來源——``git checkout`` 會把整棵樹的 mtime 設成同一時刻，
所以進版控的樣本表達不出「這是上一跑留下的舊檔」，寫了也證明不了它會咬。改用同效而且驗得到
的綁定：收據路徑進 ``.gitignore``（雲端每一跑都是新鮮檔案，舊檔搭不了便車），而且第 10～11 條
要求同一個 job 裡真的有一步在產它。「拿舊收據冒充」這一條今天靠的是這個組合，不是時間戳。

**後設測試第 1 回為什麼沒有收據**

收據不進版控，主控開跑還會把卡宣告路徑上的舊收據丟掉。後設測試遇到宣告 ``[junit]`` 的卡，
第 1 回固定斷言收據不存在、檢查回 1；真的收據由 CI 的 pytest 步驟產生，下一步才拿來判完整全套。
**這支檢查既不把缺檔當 0，也絕不自己補一份**——兩種都是 v2 的病。
"""
from __future__ import annotations

import ast
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from fnmatch import fnmatchcase
from pathlib import Path

from governance.checks.green_finalizer_mode import JudgeReceipt, finalizer_problems, read_settings
from governance.checks.green_shard_evidence import direct_cases
from governance.exit_codes import ToolBroken, run
from governance.loader import RULES_DIR, Card, card_problems, load_card

WORKFLOW_DIR = ".github/workflows"
PYTEST_CONFIG_HOME = "pyproject.toml"

# 第二套 pytest 設定會住在哪。marker 是空字串代表「這個檔存在就算」。
RIVAL_CONFIGS = (
    ("pytest.ini", ""),
    ("tox.ini", "[pytest]"),
    ("setup.cfg", "[tool:pytest]"),
)

# 整份收據這一層的三個計數：屬性名與對應的元素標籤。**收集數（tests）不在這裡**——
# 收集數改成逐個 <testcase> 數，屬性可以被改，所以那三個還是屬性與元素取大的那個。
COUNT_PAIRS = (("skipped", "skipped"), ("failures", "failure"), ("errors", "error"))
# 一個籃子的四個數字。收集數是逐個 <testcase> 數出來的。
#
# ``failures``／``errors``／``skipped`` 這三格**刻意不逐籃判**：那三條規矩判的是整份收據有
# 沒有把紅當綠（v2 事故的形狀），逐籃報只會讓同一筆病依籃子數量重複印；判定留在第一組那一段
# （整份收據），這裡逐籃算只是順手把它們一起數出來。**不要以為逐籃的 skip 有在守**——真的
# 在守的是第一組那三條。逐籃真正拿來判的只有 ``tests``（地板與地板過期）。
BUCKET_COUNTS = ("tests", "failures", "errors", "skipped")

# 第三組（考卷住哪裡）用的零件。
#
# 引擎的套件名：一支考卷的 import 命中它（或它的子模組）就是「引擎的考卷」。這不是門檻、
# 也不是可以調的路徑，是這個 repo 新家的名字，跟 ``pyproject.toml`` 的 ``pythonpath`` 同一
# 件事。
ENGINE_PACKAGE = "aosr"
# 那一種動態載入要算：``importlib.import_module("aosr.…")`` 與 ``__import__("aosr.…")``
# （兩個都是**字面字串**，靜態 ast 拿得到）。用變數拼出來的不算——靜態解析拿不到執行期的值，
# 這條限制照實寫在模組說明與卡的人話裡。``__import__`` 收在裡面是因為它跟 ``import_module``
# 一樣直覺、而且一樣靜態可見：不放進來就等於留一條零成本的繞法。
DYNAMIC_IMPORT_FUNCTIONS = ("import_module", "__import__")
# 那兩個函式的正式參數名（``import_module(name, package=None)``／``__import__(name, ...)``）。
# 關鍵字參數只看這一個名字，理由寫在 :func:`_literal_module_name`。
MODULE_NAME_KEYWORD = "name"
# 一個 ``classname`` 前綴的點分開來就是一條模組路徑（``tests.engine.`` → ``tests/engine``）。
MODULE_SEPARATOR = "."
PYTHON_SUFFIX = ".py"
# 考卷樹在掃描根底下的哪一層。第三組要讀的就是這裡底下的 ``.py``（由 pytest 的 ``testpaths``
# 決定、寫在 ``pyproject.toml``）。這不是門檻，是這棵樹的座標。
TEST_DIR = "tests"
# 這是 pytest 的預設 python_files，不是門檻；設定改過就回 2，不拿舊名單判。
PYTEST_DEFAULT_PYTHON_FILES = ("test_*.py", "*_test.py")


def _segments(dotted: str) -> tuple[str, ...]:
    """把一條點分開的名字切成段（``tests.engine.`` → ``("tests", "engine")``）。

    空段一律丟掉，所以尾巴那一點寫不寫都是同一組段——籃子前綴寫成 ``tests.engine`` 還是
    ``tests.engine.``，分籃的答案不該改變。
    """
    return tuple(part for part in dotted.split(MODULE_SEPARATOR) if part)


def _module_dir(prefix: str) -> str:
    """把一個 ``classname`` 前綴換成它對應的目錄（``tests.engine.`` → ``tests/engine``）。"""
    return "/".join(_segments(prefix))


def _bucket_of_module(segments: tuple[str, ...], buckets: tuple[tuple[str, int], ...]) -> str:
    """**分籃唯一的那一份判準**：一串模組段落在哪一籃，取最長符合的前綴。沒命中回空字串。

    逐段比，不是比字串前綴：前綴 ``tests.`` 的段是 ``("tests",)``，命中 ``tests`` 這一層與
    它底下每一段；``tests.engine.`` 的段是 ``("tests", "engine")``，只命中那一層與底下，
    取最長的那個。

    為什麼不能用字串前綴（票 #149）：前綴少了尾巴那一點的時候，``tests.engineering.test_x``
    拿去比 ``tests.engine`` 是**符合**的，那一題會被算進引擎那一籃，兩籃的地板同時算錯。
    模組邊界只有段才量得出來。

    收據那邊（:func:`_bucket_of_classname`）與原始碼那邊（:func:`_bucket_of_source`）都走這一支，
    兩邊只各自做自己的正規化——改一個籃子前綴，只有卡上那一處要動。
    """
    hit = ""
    depth = 0
    for prefix, _floor in buckets:
        wanted = _segments(prefix)
        if wanted and segments[: len(wanted)] == wanted and len(wanted) > depth:
            hit = prefix
            depth = len(wanted)
    return hit


def _container_segments(dotted: str) -> tuple[str, ...]:
    """一個模組名字住在哪一層：去掉最後一段（模組自己的名字）剩下的那幾段。

    ``tests.engine.test_aosr_runtime`` → ``("tests", "engine")``。
    這一步是分籃的正規化：分籃問的是「它住在哪個資料夾」，不是「它自己叫什麼」——
    少了這一步，考卷樹底下叫 ``engine`` 的那**一支檔**（模組，不是資料夾）會被算進
    ``tests.engine.`` 那一籃，而它明明住在上一層。
    """
    return _segments(dotted)[:-1]


def _bucket_of_classname(classname: str, buckets: tuple[tuple[str, int], ...]) -> str:
    """收據那邊：一個 ``<testcase>`` 的 ``classname`` 落在哪一籃。

    ``classname`` 是 pytest 給的模組路徑，**類別底下的題後面還會多一段類別名**
    （``tests.engine.test_x.TestThing``，巢狀類別還會更多段）。正規化就是去掉最後一段、
    拿剩下的**前面幾段**去比，所以類別名叫什麼、大小寫怎麼寫、巢狀幾層都不影響分籃
    ——這一支不猜哪一段是類別。

    支援契約（由 :func:`_bucket_prefix_collision` 守著，違反就回 2）：籃子前綴指的是
    **資料夾**，不准跟同名的模組檔撞名。撞名的時候 ``tests.engine.TestThing`` 講不出它是
    「考卷樹底下那支叫 ``engine`` 的**模組檔**裡的類別」還是「``tests/engine/`` 這個**資料夾**
    底下的模組」，兩邊就會各自解讀。
    """
    return _bucket_of_module(_container_segments(classname), buckets)


def _bucket_prefix_collision(card: Card, scan_root: Path, files: list[Path]) -> str:
    """籃子前綴（含它**每一段祖先**）撞上同名的模組檔了嗎；撞上就回那一支檔的路徑，沒撞回空字串。

    只比路徑、不讀檔案內容（所以掃描面沒有變寬，拿的是外殼已經列舉好的那份清單）。

    為什麼要有這一條：分籃的兩邊各自正規化——收據那邊拿 ``classname``、原始碼那邊拿檔案
    路徑。籃子前綴的每一段都指到資料夾的時候兩邊必定同答案；其中**任何一段**是一支模組檔
    的時候就不是了。考卷樹底下那支叫 ``engine`` 的模組檔裡一個類別底下的題，pytest 給的
    ``classname`` 是 ``tests.engine.TestThing``——收據那邊去掉最後一段剩 ``tests.engine``，
    會落進 ``tests.engine.`` 那一籃；原始碼那邊它住的是 ``tests`` 那一層。同一支考卷兩個答案，
    而 ``classname`` 本身講不出最後那一段是類別還是模組（猜大小寫就是在猜命名習慣）。

    **逐段查，不只查最後一段。** 前綴寫得比模組檔還深的時候撞的是祖先：籃子寫
    ``tests.test_engine.TestThing.``，``tests/test_engine/TestThing`` 那支 ``.py`` 不存在，
    可是 ``tests/test_engine`` 那支存在——巢狀類別的 ``classname``
    （``tests.test_engine.TestThing.TestInner``）照樣落進那一籃，兩邊照樣各自解讀。
    只查最後一段就漏掉這一整族。

    判不出來就不判：回 2，不是挑一邊當答案。
    """
    listed = set(files)
    for prefix, _floor in card.junit_buckets:
        segments = _segments(prefix)
        for depth in range(1, len(segments) + 1):
            collision = scan_root / ("/".join(segments[:depth]) + PYTHON_SUFFIX)
            if collision in listed:
                return collision.relative_to(scan_root).as_posix()
    return ""


def _assert_buckets_name_directories(card: Card, scan_root: Path, files: list[Path]) -> None:
    """籃子前綴撞名就 raise :class:`ToolBroken`（外殼回 2）。判準見 :func:`_bucket_prefix_collision`。"""
    collision = _bucket_prefix_collision(card, scan_root, files)
    if collision:
        raise ToolBroken(
            f"卡 {card.id} 的籃子前綴有一段指到 {collision} 這**一支模組檔**，不是一個資料夾"
            "——那支檔裡類別底下的題，classname 會長得跟「那個資料夾底下的模組」一模一樣，"
            "收據那邊與原始碼那邊就會各自解讀同一支考卷。判不出來就不判：這一跑不算數。"
            "籃子前綴只准指資料夾（改掉那個前綴，或把那支檔搬成資料夾底下的模組）"
        )


def _bucket_of_source(rel: str, buckets: tuple[tuple[str, int], ...]) -> str:
    """原始碼那邊：一支考卷（``.py``）落在哪一籃。

    檔案路徑與 ``classname`` 的關係是 pytest 自己定的：``tests/engine/test_aosr_runtime.py``
    的 ``classname`` 是 ``tests.engine.test_aosr_runtime``，所以正規化就是把 ``/`` 換成
    ``.``、去掉副檔名，剩下的跟收據那邊走同一支。
    """
    dotted = rel.removesuffix(PYTHON_SUFFIX).replace("/", MODULE_SEPARATOR)
    return _bucket_of_module(_container_segments(dotted), buckets)


def _engine_dir(card: Card) -> str:
    """引擎的考卷該住哪個目錄：**卡自己指名**的那一籃換出來的目錄。

    檢查程式不再猜（票 #148）。以前拿的是籃子表裡最深的那幾籃，兩個方向都失守過：
    那一籃被刪掉就回空集合、整條守門靜靜關掉；卡上多一籃就多一個合法的家。

    卡指到籃子表裡沒有的籃子就 raise :class:`ToolBroken`（外殼回 2，這一跑不算數）——
    「讀不到判準」不准變成「沒有違規」。指名整棵考卷樹（``tests.``）是合法的宣告：
    那代表這張卡底下考卷只有一籃，哪裡都算住對，這一條沒有對象。
    """
    wanted = card.junit_engine_bucket
    prefixes = [prefix for prefix, _floor in card.junit_buckets]
    if wanted not in prefixes:
        raise ToolBroken(
            f"卡 {card.id} 宣告引擎那一籃是 {wanted!r}，但它的籃子表裡沒有這一籃"
            f"（實際有 {prefixes}）——引擎考卷該住哪裡讀不出來，這一跑不算數。"
            "刪籃子要連同那一格一起改，不然守門會靜靜關掉"
        )
    return _module_dir(wanted)


def _called_name(func: ast.expr) -> str:
    """一個呼叫對象攤平後的名字（``import_module``／``importlib.import_module`` → 最後一段）。"""
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _literal_module_name(call: ast.Call) -> str:
    """這個呼叫交給動態載入的模組名字是不是字面字串；是就回那個字串，不是就回空字串。

    位置參數與關鍵字參數都看：``import_module("aosr.runtime")`` 與
    ``import_module(name="aosr.runtime")`` 一樣是靜態看得見的字面值，只讀位置參數會漏掉後者
    （找碴實測：關鍵字那一種放 `tests/` 根層回 0）。關鍵字只認名叫 ``name`` 的那一個
    （``import_module`` 與 ``__import__`` 的正式參數名都是它）；別的關鍵字不看——那不是模組名。
    """
    candidates: list[ast.expr] = list(call.args[:1])
    candidates += [kw.value for kw in call.keywords if kw.arg == MODULE_NAME_KEYWORD]
    for candidate in candidates:
        if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str):
            return candidate.value
    return ""


def _import_targets(tree: ast.AST) -> Iterator[str]:
    """這支考卷載入了哪些模組（``ast`` 解析出來的，不是正則猜的）。

    抓得到：``import aosr``、``import aosr.x``、``from aosr import …``、``from aosr.x import …``
    （相對 import 不算，見下），以及把**字面字串**交給 ``import_module``／``__import__``
    這兩個名字（位置參數或 ``name=`` 關鍵字都算）。
    抓不到：用變數／``+``／f-string 拼出來的、把 ``import_module``／``__import__`` 改名之後
    呼叫的、``getattr`` 現抓函式的、``exec``／``eval``。這幾種成本都是零，模組說明與卡面
    逐條照實寫出來，不讓這支檢查聽起來比實際強。
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            # 相對 import（``from . import aosr``、``from .. import aosr``）指的是同一棵套件樹裡
            # 的那個名字，不是引擎套件——``node.level`` 大於零一律跳過。這不是「剛好漏掉」：
            # 跳過是刻意的，理由是它與 ``aosr`` 這個套件無關。
            if node.level == 0 and node.module:
                yield node.module
        elif isinstance(node, ast.Call) and _called_name(node.func) in DYNAMIC_IMPORT_FUNCTIONS:
            literal = _literal_module_name(node)
            if literal:
                yield literal


def _loads_engine_module(name: str) -> bool:
    """這個模組名字是不是 ``aosr`` 或它的子模組（``aosr``、``aosr.runtime``、``aosr.x.y``）。"""
    return name == ENGINE_PACKAGE or name.startswith(ENGINE_PACKAGE + MODULE_SEPARATOR)


def _placement_group_problems(
    card: Card, scan_root: Path, sources: Iterable[Path]
) -> list[str]:
    """第三組：載入 ``aosr.`` 的考卷必須住在卡指名的那一籃的目錄裡。

    ``sources`` 是掃描面上的考卷（``.py``）。落點由 :func:`_bucket_of_source` 算出來——
    那一支跟收據那邊分籃走同一份判準；目的地由 :func:`_engine_dir` 從卡上讀出來，不是猜的。
    """
    buckets = card.junit_buckets
    owned = _engine_dir(card)
    bad: list[str] = []
    for path in sorted(sources):
        rel = path.relative_to(scan_root).as_posix()
        text = _read(path, rel)
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            raise ToolBroken(
                f"{rel} 剖不開（{exc}）——這一條是 ast 判的，看不懂的檔我不出結論"
            ) from exc
        if not any(_loads_engine_module(name) for name in _import_targets(tree)):
            continue
        own = _bucket_of_source(rel, buckets)
        if not own:
            bad.append(
                f"{rel} 載入了 {ENGINE_PACKAGE}.（它是引擎的考卷），可是它的 classname 沒命中"
                f"卡 {card.id} 上任何一個籃子前綴（{list(buckets)}）——沒進籃子由第 3 條紅，"
                "這裡不重複報"
            )
            continue
        own_dir = _module_dir(own)
        if own_dir == owned:
            continue
        bad.append(
            f"{rel} 載入了 {ENGINE_PACKAGE}.（它是引擎的考卷），可是它住在籃子 {own!r}"
            f"（目錄 {own_dir}）底下——卡 {card.id} 指名的引擎那一籃是 "
            f"{card.junit_engine_bucket!r}（目錄 {owned}）。"
            "放錯籃子不算放外面：它會進錯籃子、不紅，還會把那一籃的地板灌大，"
            "以後那一籃真的掉了考卷也還在那個被灌大的地板之上、離開碼照樣是 0"
        )
    return bad


def _card_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：所有規矩卡（收據路徑與地板只寫在卡上，所以每一張都要打開）。"""
    return sorted(f for f in files if f.parent == scan_root / RULES_DIR and f.suffix == ".toml")


def _workflow_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：``.github/workflows/`` 底下進得了版控的 workflow。"""
    return sorted(
        f for f in files if f.parent == scan_root / WORKFLOW_DIR and f.suffix in (".yml", ".yaml")
    )


def _test_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：考卷樹底下的 ``.py``。

    第三組（考卷住哪裡）讀的是考卷自己的原始碼，所以這一組要進列舉面。
    """
    base = scan_root / TEST_DIR
    return sorted(f for f in files if f.suffix == PYTHON_SUFFIX and f.is_relative_to(base))


def targets(scan_root: Path, files: list[Path]) -> list[Path]:
    """這支檢查真的會讀的檔：所有規矩卡 ＋ workflow ＋ 對手設定檔
    ＋ 考卷樹底下的 ``.py`` ＋ 卡宣告的分片登記簿。

    收據自己（卡的 ``[junit]`` path）不在裡面：它刻意不進版控（被 .gitignore 蓋住），
    所以列舉集合裡本來就沒有它，宣告那一邊也不會有。這一條是照實記，不是漏掉。
    """
    picked = [*_card_files(scan_root, files), *_workflow_files(scan_root, files)]
    picked += _test_files(scan_root, files)
    for card in _junit_cards(scan_root, files):
        settings = read_settings(card)
        if settings is not None and scan_root / settings.shard_registry in files:
            picked.append(scan_root / settings.shard_registry)
    for name, _ in RIVAL_CONFIGS:
        rival = scan_root / name
        if rival in files:
            picked.append(rival)
    home = scan_root / PYTEST_CONFIG_HOME
    if home in files:
        picked.append(home)
    return sorted(set(picked))


def _junit_cards(scan_root: Path, files: list[Path]) -> list[Card]:
    """掃描根底下宣告了 ``[junit]`` 的卡。卡自己壞掉是第一張卡的事，這裡跳過。"""
    cards: list[Card] = []
    for path in _card_files(scan_root, files):
        if card_problems(path, scan_root):
            continue
        card = load_card(path, scan_root)
        if card.junit:
            cards.append(card)
    return cards


def _read(path: Path, rel: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolBroken(f"讀不到 {rel}：{exc}") from exc


def _receipt_root(target: Path, rel: str) -> ET.Element:
    """把收據剖成 XML 樹。解不開、或找不到任何 ``<testsuite>``，一律回 2，不猜。"""
    text = _read(target, rel)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ToolBroken(f"{rel} 不是解得開的 XML（{exc}）——我沒看懂就不出結論") from exc
    if not list(root.iter("testsuite")):
        raise ToolBroken(f"{rel} 裡找不到任何 <testsuite>，這份收據我看不懂")
    return root


def _empty_counts() -> dict[str, int]:
    return {name: 0 for name in BUCKET_COUNTS}


def _suite_attr_totals(root: ET.Element, rel: str) -> dict[str, int]:
    """整份收據的 testsuite 屬性加總（只有 skipped／failures／errors 三個）。

    每一格先單獨核非負整數再加：負數會抵掉另一個 testsuite（收尾合併時是另一片）的跳過與失敗。
    """
    totals = {attr: 0 for attr, _tag in COUNT_PAIRS}
    for suite in root.iter("testsuite"):
        for attr, _tag in COUNT_PAIRS:
            raw = suite.get(attr, "0")
            if re.fullmatch(r"[0-9]+", raw) is None:
                raise ToolBroken(f"{rel} 的 <testsuite {attr}={raw!r}> 不是非負整數")
            try:
                totals[attr] += int(raw)
            except ValueError as exc:
                raise ToolBroken(f"{rel} 的 <testsuite {attr}={raw!r}> 不是整數") from exc
    return totals


def _suite_tests_total(root: ET.Element, rel: str) -> int:
    """整份收據的 ``<testsuite tests="…">`` 屬性加總。

    這一格逐籃分籃之後就沒人讀了，而雲端收據（``governance/status/build_receipt.py``）抄的
    正是它——所以要拿它跟實際數到的 ``<testcase>`` 個數對帳，不然收據可以自己說一個沒人驗過
    的收集數。
    """
    total = 0
    for suite in root.iter("testsuite"):
        raw = suite.get("tests", "0")
        try:
            total += int(raw)
        except ValueError as exc:
            raise ToolBroken(f"{rel} 的 <testsuite tests={raw!r}> 不是整數") from exc
    return total


def _placement_problems(
    card: Card,
    rel: str,
    unassigned: list[str],
    unlabelled: list[str],
) -> list[str]:
    """每個 ``<testcase>`` 都必須落進某一籃，而且 classname 不能是空的。"""
    bad: list[str] = []
    prefixes = [prefix for prefix, _floor in card.junit_buckets]
    if unassigned:
        bad.append(
            f"{rel} 裡有 {len(unassigned)} 個 <testcase> 的 classname 沒命中任何一個籃子前綴"
            f"（卡 {card.id} 登記的籃子：{prefixes}）——沒被分進任何籃子的考卷一律紅，"
            "不然它會變成沒有人守的題。像是：" + "、".join(unassigned[:3])
        )
    if unlabelled:
        bad.append(
            f"{rel} 裡有 {len(unlabelled)} 個 <testcase> 沒有 classname（例如 "
            + "、".join(unlabelled[:3])
            + "）——這是**收集期就爆掉**的檔，不是分籃分錯：pytest 收到 collection error 時"
            "交出來的 testcase 就是這個形狀（classname 空；通常還帶一個 <error>，但沒有那個"
            "元素一樣是空的），那一題根本沒跑到。先修那個收集錯誤，再看它修好之後的 classname"
            " 該落進哪一籃"
        )
    return bad


def _floor_problems(card: Card, rel: str, counts: dict[str, dict[str, int]]) -> list[str]:
    """每一個籃子各自比地板與地板過期倍數（第一組的第 7、8 條）。"""
    bad: list[str] = []
    for prefix, floor in card.junit_buckets:
        got = counts[prefix]["tests"]
        if got < floor:
            bad.append(
                f"{rel} 的籃子 {prefix!r} 只收集到 {got} 個測試，卡 {card.id} 上登記的地板是 "
                f"{floor}——這一籃有測試不見了，離開碼卻還是 0"
            )
        elif got > floor * card.junit_stale_ratio:
            bad.append(
                "地板過期，加卡的 PR 要順手把那一籃的 collected_floor 調到實跑數："
                f"{rel} 的籃子 {prefix!r} 實際收集到 {got} 個測試，卡 {card.id} 上登記的地板還是 "
                f"{floor}（超過 {floor} × {card.junit_stale_ratio} = "
                f"{floor * card.junit_stale_ratio:g}）"
                "——地板離實跑數太遠等於沒有地板：掉掉一大半測試也還在地板上面，離開碼照樣是 0"
            )
    return bad


def _split_testcases(
    root: ET.Element, card: Card
) -> tuple[dict[str, dict[str, int]], list[str], list[str], list[ET.Element]]:
    """逐個 ``<testcase>`` 分籃。

    回傳 ``(每一籃的計數, 沒命中任何前綴的 classname, 沒有 classname 的名字, 全部 testcase)``。

    沒有 classname 的 testcase 先在這裡挑出來，跟「有 classname 但沒命中前綴」分開。這一支
    就是「收集期爆掉」那一條規矩：它一被拿掉，那些 testcase 只會被下面的 guard 跳過、沒有
    任何一條咬得到，對應的必紅樣本（``case-empty-classname-without-error``）當場變綠
    ——規則死了後設測試看得到。
    """
    cases = direct_cases(root, card.junit_path)[0]
    counts = {prefix: _empty_counts() for prefix, _floor in card.junit_buckets}
    unassigned: list[str] = []
    unlabelled = [
        case.get("name") or "<沒有 name>" for case in cases if not (case.get("classname") or "")
    ]
    for case in cases:
        classname = case.get("classname") or ""
        if not classname:
            # 空 classname 由上面那一支負責歸類與回報；這裡只是不讓它掉進「沒命中任何前綴」
            # 那一條——收集期爆掉跟分籃分錯是兩件事，訊息要分得開。
            continue
        prefix = _bucket_of_classname(classname, card.junit_buckets)
        if not prefix:
            unassigned.append(classname)
            continue
        bucket = counts[prefix]
        bucket["tests"] += 1
        for attr, tag in COUNT_PAIRS:
            bucket[attr] += len(case.findall(tag))
    return counts, unassigned, unlabelled, cases


def _collection_files(scan_root: Path, sources: list[Path]) -> tuple[str, ...]:
    """從已列舉的考卷樹 Python 檔挑 pytest 預設檔名；不額外擴大掃描面。"""
    return tuple(
        path.relative_to(scan_root).as_posix() for path in sources
        if any(fnmatchcase(path.name, pattern) for pattern in PYTEST_DEFAULT_PYTHON_FILES)
    )


def _assert_default_python_files(scan_root: Path, files: list[Path]) -> None:
    """改過 python_files 就沒有可用的固定名單，判收據之前回 ToolBroken。"""
    home = scan_root / PYTEST_CONFIG_HOME
    if home not in files:
        return
    try:
        options = tomllib.loads(_read(home, PYTEST_CONFIG_HOME))
    except tomllib.TOMLDecodeError as exc:
        raise ToolBroken(f"{PYTEST_CONFIG_HOME} 不是解得開的 TOML（{exc}）") from exc
    tables: list[dict[str, object]] = []
    for key in ("tool", "pytest", "ini_options"):
        section = options.get(key, {})
        if not isinstance(section, dict):
            raise ToolBroken(f"{PYTEST_CONFIG_HOME} 的 {key} 不是設定表，考卷檔的名單判不出來")
        options = section
        tables.append(options)
    # pytest 9 起 [tool.pytest] 那一層本身也收原生設定，跟 ini_options 那一層同一批鍵，所以兩層都看。
    if any("python_files" in table for table in tables[1:]):
        raise ToolBroken(
            f"{PYTEST_CONFIG_HOME} 設了 python_files：考卷檔的檔名樣式被改了，"
            "這條規則的名單跟著改之前不判（這一跑不算數）"
        )


def _file_modules(test_files: tuple[str, ...]) -> dict[tuple[str, ...], str]:
    """考卷檔路徑換成模組段（``tests/engine/test_reverberation_cost.py`` → ``("tests", "engine", "test_reverberation_cost")``）。"""
    return {
        _segments(path.removesuffix(PYTHON_SUFFIX).replace("/", MODULE_SEPARATOR)): path
        for path in test_files
    }


def _assert_test_files_do_not_nest(test_files: tuple[str, ...]) -> None:
    """兩支考卷檔換算出同一串模組段，或一支的模組段是另一支的前綴，就回 ToolBroken。

    相同：資料夾名字帶點時（``tests/`` 底下資料夾 ``a.b`` 與 ``a`` 的子資料夾 ``b`` 各一支 ``test_x.py``）兩支都換成
    ``tests.a.b.test_x``，查表會蓋掉其中一支，把有題的檔誤報成沒題（#137 第二輪審查實測）。
    前綴：``tests/`` 裡的 ``test_a.py`` 與 ``test_a/`` 底下的考卷檔——``tests.test_a.TestThing_test`` 講不出
    是 ``test_a.py`` 裡的類別，還是 ``test_a/`` 底下那支 ``TestThing_test.py``：取最長會讓空檔冒領別支檔
    的題，取最短會把有題的檔誤報成沒題（#137 第一輪審查實測）。
    判不出來就不判，跟籃子前綴撞上模組檔（:func:`_bucket_prefix_collision`）同一個處理。
    """
    seen: dict[tuple[str, ...], str] = {}
    for path in test_files:
        segments = _segments(path.removesuffix(PYTHON_SUFFIX).replace("/", MODULE_SEPARATOR))
        twin = seen.setdefault(segments, path)
        if twin != path:
            raise ToolBroken(
                f"考卷檔 {twin} 與 {path} 換成模組路徑都是 {MODULE_SEPARATOR.join(segments)}——"
                "收據裡的 classname 講不出是哪一支檔收到的。判不出來就不判：這一跑不算數。"
                "改掉其中一支的名字或位置（資料夾名字不要帶點）"
            )
    modules = _file_modules(test_files)
    for segments, inner in modules.items():
        for depth in range(1, len(segments)):
            outer = modules.get(segments[:depth])
            if outer is not None:
                raise ToolBroken(
                    f"考卷檔 {outer} 的模組路徑是 {inner} 的前綴——收據裡 {outer} 的類別底下的題，"
                    f"classname 可能跟 {inner} 的題長得一模一樣，講不出是哪一支檔收到的。"
                    "判不出來就不判：這一跑不算數。改掉其中一支的名字或位置"
                )


def _file_collection_problems(rel: str, root: ET.Element, test_files: tuple[str, ...]) -> list[str]:
    """整支檔在收據裡沒題才報；逐段比 classname 前綴，一題只歸最長符合的檔。

    考卷檔換算出相同模組段或互相巢狀時查表會蓋掉或冒領，那兩種樹由 :func:`_assert_test_files_do_not_nest`
    先回 2；排除之後一個 classname 至多命中一支檔，取最長只是查表的寫法。
    """
    cases = direct_cases(root, rel)[0]
    if not cases:
        return []
    modules = _file_modules(test_files)
    missing = set(test_files)
    for case in cases:
        segments = _segments(case.get("classname") or "")
        for depth in range(len(segments), 0, -1):
            matched = modules.get(segments[:depth])
            if matched is not None:
                missing.discard(matched)
                break
    return [
        f"{rel} 裡 {path} 一題都沒有——這支考卷檔在版控裡，收據裡卻沒有它的題；"
        "可能是檔裡的測試全被改名或刪光、被 conftest 排掉、或收集清單沒收它。"
        "修法是讓它真的有題；若它不是考卷，就改名成非 test_ 開頭且不符合 *_test.py 的輔助檔。"
        "同一支檔少幾題但沒少光，這一條抓不到，靠的是地板"
        for path in sorted(missing)
    ]


def _receipt_problems(card: Card, scan_root: Path, judge_receipt: JudgeReceipt) -> list[str]:
    """第一組：這裡只讀檔，判樹交給 check() 組好的共用判官，不能漏傳檔案名單。"""
    rel = card.junit_path
    target = scan_root / rel
    if not target.is_file():
        return [
            f"卡 {card.id} 宣告的收據 {rel} 不存在——沒有收據就是沒有綠。"
            "「檔不存在就當乾淨」是 v2 假綠的病根，這支檢查也不准自己補一份"
        ]
    return judge_receipt(card, rel, _receipt_root(target, rel), None)


def _judge_receipt(card: Card, rel: str, root: ET.Element, collected_root: ET.Element | None = None) -> list[str]:
    """判一棵已剖開的收據樹：逐個 ``<testcase>`` 分籃，再各籃各自判；``rel`` 只用在訊息裡。

    ``collected_root`` 只有窄檔位給：收據少跑是照計畫，地板改看同一跑的全套清點，數字一樣是卡上那兩格。

    讀檔與判樹分開，分片收尾才能把各片的樹在記憶體裡串起來交給同一套判準（#595），不另寫一份正式收據。
    """
    counts, unassigned, unlabelled, cases = _split_testcases(root, card)
    bad = direct_cases(root, rel)[1] + _placement_problems(card, rel, unassigned, unlabelled)
    collected = sum(bucket["tests"] for bucket in counts.values()) + len(unassigned) + len(unlabelled)
    # 對帳刻意用「實際有幾個 <testcase> 元素」而不是上面那個 collected：collected 是分籃之後
    # 算出來的，空 classname 那一支有沒有在跑會改變它；拿它對帳會讓兩條規矩互相遮蔽
    # （空 classname 那一支一關掉，collected 就少一個，對帳那條反而亮起來）。
    declared = _suite_tests_total(root, rel)
    if declared != len(cases):
        bad.append(
            f"{rel} 自己跟自己打架：<testsuite tests=…> 那幾格加起來是 {declared}，實際數到 "
            f"{len(cases)} 個 <testcase>——收集數改成逐個 testcase 數之後，屬性那一格就沒有人讀了，"
            "而雲端收據（governance/status/build_receipt.py）抄的正是那個屬性：不把兩邊對起來，"
            "一份屬性寫很大、實際題數很少的收據會門口判綠、帳本卻記下一個沒人驗過的數字"
        )

    attrs = _suite_attr_totals(root, rel)
    for attr, tag in COUNT_PAIRS:
        # 屬性可以被改，元素不會憑空消失：兩邊取大的那個。
        attrs[attr] = max(attrs[attr], sum(1 for _ in root.iter(tag)))
    if attrs["skipped"] > 0:
        bad.append(
            f"{rel} 的 skipped={attrs['skipped']}，必須是 0"
            f"（收集 {collected} 個）——資源缺席要 fail，不准 skip 成非紅。"
            "v2 事故 skips-disguise-red-as-green 當下就是 3,311 collected／12 skipped／離開碼 0，"
            "那 12 支後來真跑起來露出 5 條紅"
        )
    if collected == 0:
        bad.append(
            f"{rel} 收集到 0 個測試卻被當成綠"
            "——pytest 離開碼 5「沒收到測試」就是這個形狀，一個測試都沒跑就沒有綠可言"
        )
    else:
        whole = counts if collected_root is None else _split_testcases(collected_root, card)[0]
        bad += _floor_problems(card, rel, whole)
    if attrs["failures"] > 0 or attrs["errors"] > 0:
        bad.append(
            f"{rel} 裡 failures={attrs['failures']}、errors={attrs['errors']}，"
            "卻被當成綠——真綠的定義裡沒有「有紅但我當它綠」這一種"
        )
    return bad


def _source_problems(card: Card, scan_root: Path, files: list[Path]) -> list[str]:
    """卡的 job 帶 needs 走分片拓撲的來源判決；沒有 needs 只判第二套 pytest 設定（跟拓撲無關）。

    單機的靜態來源檢查（測試步驟在不在、帶不帶 --junitxml、排除旗標與吞錯）在 #595 切換時刪了：
    真 repo 的 verify 一定有 needs（ci 卡 finalizer_jobs 要求 needs 等於登記的兩片），它永遠跑不到；
    各片考卷的命令與結果改由執行期片段與 junit 綁定判。"""
    from governance.checks.green_finalizer_mode import Policy, rival_problems, source_problems
    policy = Policy(RIVAL_CONFIGS, PYTEST_CONFIG_HOME)
    sharded = source_problems(card, scan_root, files, _workflow_files(scan_root, files), policy)
    return rival_problems(scan_root, files, policy) if sharded is None else sharded


def check(scan_root: Path, files: list[Path]) -> list[str]:
    cards = _junit_cards(scan_root, files)
    if not cards:
        raise ToolBroken(
            f"{scan_root}/{RULES_DIR} 底下沒有任何一張讀得出來的卡宣告 [junit]"
            "——收據路徑與地板只寫在卡上，這支檢查沒有預設值，所以這一跑沒東西可判"
        )
    _assert_default_python_files(scan_root, files)
    sources = _test_files(scan_root, files)
    test_files = _collection_files(scan_root, sources)
    _assert_test_files_do_not_nest(test_files)

    def judge_receipt(card: Card, rel: str, root: ET.Element, collected: ET.Element | None) -> list[str]:
        whole = root if collected is None else collected
        return _judge_receipt(card, rel, root, collected) + _file_collection_problems(rel, whole, test_files)

    bad: list[str] = []
    for card in cards:
        # 分籃講不出唯一答案的時候先停：判不出來就不判（回 2），不是挑一邊當答案。
        _assert_buckets_name_directories(card, scan_root, files)
        finalized = finalizer_problems(card, scan_root, judge_receipt, test_files)
        bad += _receipt_problems(card, scan_root, judge_receipt) if finalized is None else finalized
        bad += _source_problems(card, scan_root, files)
        bad += _placement_group_problems(card, scan_root, sources)
    return bad


if __name__ == "__main__":
    sys.exit(
        run(
            check,
            description="測試的綠燈要是真的綠：junit 收據不准有 skip，每一籃的收集數不准低於卡上的地板，"
            "載入了引擎套件的考卷必須住在那一籃的目錄裡",
            targets=targets,
        )
    )
