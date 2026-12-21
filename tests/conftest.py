"""全套正式跑開跑時丟掉舊 junit 收據（清點與局部跑不碰），不預跑整套 pytest，並且不寫 .pyc。

**為什麼以前預跑、現在不用。** `green-must-be-real-green` 判的是 pytest 產的 junit 收據；
收據不進版控，剛 clone 的樹裡不存在。以前為了讓這張卡在後設測試第 1 回拿到收據，conftest
先跑一次真的全套，代價是每次把全套考兩遍。現在宣告了 `[junit]` 的卡在第 1 回固定證明
「收據不在就必須回 1」；真的收據本來就由 `.github/workflows/verify.yml` 的 pytest 步驟產生，
並在下一步「綠必須是真的綠」判，所以不需要為一張卡的第 1 回預跑整套。兩條禁令照舊：不是
「檔不存在就回 0」，也不是檢查自己造收據。全套正式跑（``--junitxml`` 指到卡宣告的路徑、
從 repo 根照 ``testpaths`` 收集、設定檔是 ``pyproject.toml``、沒帶任何只跑一部分的旗標）的主控
開跑仍先丟掉那個路徑上的舊收據，不准沿用上一跑的檔；清點與局部跑一律不碰；局部跑卻指名
那個路徑就拒跑（#520）。守不到的：關掉 conftest 的跑法（``--noconftest``、``--confcutdir``）
這裡攔不到，靠收集數地板兜底；``--help``、``--version``、``--markers`` 不開 session，本機
留著的舊收據不會被丟（雲端每跑都是新 checkout，沒有舊收據）。

**第二段：測試不准碰真環境（規矩卡 tests-isolated-from-real-env 的動態那半）。**

1. ``git_sandbox``——唯一准 spawn 版控工具的 fixture。它把 ``GIT_DIR``／``GIT_WORK_TREE``／
   ``GIT_INDEX_FILE`` **主動指到**暫存樹（不是只 unset）、``GIT_CONFIG_GLOBAL=/dev/null``
   ＋``GIT_CONFIG_NOSYSTEM=1``、身分走 ``GIT_AUTHOR_*``／``GIT_COMMITTER_*`` 環境變數而不是
   ``git config`` 寫檔，開樹之後先做負控制（``git rev-parse --show-toplevel`` 不等於暫存樹
   就 fail），跑完把樹刪掉。這一段逐條照 v2 事故 ``worktree-hook-writes-into-real-repo``
   自己寫的對策做。
2. session 起始的守衛——那三個變數只要已經被注入就直接停跑（hook 底下跑測試就是這個形狀），
   然後記下真 repo 的 ``git status --porcelain``。
3. session 收尾的守衛——再量一次。多一個未追蹤檔、少一個、或有檔被改，就是一筆 teardown
   error（收據上看得到，離開碼非零）。量測的呼叫收在 ``governance/repo_residue.py``，
   接線由 ``tests/test_repo_residue_guard.py`` 咬。

**第三段：這一跑為什麼跑得快（issue #44）。**

1. ``-n logical --dist worksteal``（設定寫在 ``pyproject.toml`` 的 ``addopts``，#520 從
   ``-n auto`` 換過來）——xdist（pytest 的平行外掛）把後設測試分給「跟邏輯核心數一樣多」的
   工人（worker，平行跑測試的子程序），做完的工人去分沒做完的。可以平行的理由是後設測試
   每一回合本來就是一個獨立子程序、掃描根是唯讀的樣本樹，回合之間不共用狀態。
   ``pytest_sessionstart`` 在主控（controller，分派測試的那個程序）與每個工人身上各跑一次，
   所以下面兩件「整跑只做一次」的事靠 xdist 自己的判法（config 上有沒有 ``workerinput``）
   認出自己是不是主控：鏡收據、（全套正式跑才）丟掉舊 junit 收據。主控的
   ``pytest_sessionstart`` 跑完才生工人，所以工人開始收集時鏡像已經在了，舊 junit 收據也已經不在。
2. ``AOSR_GH_REPLAY_DIR``——兩張准上網的卡（``merge-gate-read-back``、
   ``issues-closed-only-by-merged-pr``）的六回合裡有三回合真的會問 GitHub，同一句問題一次
   ``uv run pytest`` 仍會問很多次。這一格指到一個暫存的錄音目錄（不是版控樹裡），同一句只
   真的問一次，其餘重播；環境變數跟著傳給工人，所以整跑共用同一份錄音。
   **只有這裡設它**：CI 上跑檢查那幾步身上沒有這一格，雲端那一跑每一句都真的去問伺服器。
   重播不會讓判準變寬——它一樣要求那支工具真的在 ``PATH`` 上，所以第 4 回合（抽掉外部工具
   必須回 2）在快取是熱的時候照樣回 2。這兩句話由 ``tests/test_gh_replay.py`` 咬。

**第四段：共用慢夾具與重型探針的檔排在收集順序最前面（#972、#2031）。**

牆面梯度的命令列與迴圈考卷、以及使用 ``heavy_probe_slot``／重型 ``shared_json`` 探針的考卷，
各有一個 module 級夾具，整跑只算一次、寫進工人共用的暫存檔（``_scheme_cache.shared_json``，拿 flock 排隊）；
後到的工人不是重算，是**停在鎖上等**。worksteal 開跑時把收集順序切成連續幾段、一人一段，之後只從別人
佇列的**尾端**偷；這些檔原本落在字母序中段，段界切在它們身上時多個工人同時到、等的那幾個就空轉（雲端 #971
那一跑的 junit 量得到：命令列那檔 455 秒裡 130 秒是等、迴圈那檔 703 秒裡 441 秒是等；#2031 雲端 run
50617531352 的 ``test_fixed_scattering_replacement_rectangle.py`` 四個工人合計 920 秒裡 290 秒是等鎖）。
把這些檔挪到最前面，它們整段落在第一個工人的段頭，別人只會在最後偷到尾端、那時暫存檔早就在了。只改順序，
不改任何一題；``pytest_collection_modifyitems`` 在主控與每個工人身上都跑、結果一樣，xdist 要求各工人收集順序
一致這一條照舊成立。``test_heavy_probes_take_turns.py`` 只是排隊鎖的單元考卷（非重型探針），刻意不列入。
"""
from __future__ import annotations

import ctypes
import importlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

# 不寫 .pyc：上一張卡撞過「改了程式，子程序卻拿 __pycache__ 裡的舊位元碼」的坑。
sys.dont_write_bytecode = True

# 數值函式庫（OpenMP、MKL、OpenBLAS）與 OpenXLA CPU 執行緒池（PJRT_NPROC）每個行程只准單緒。
# 平行設定已經開了跟核心數一樣多的工人，每個工人裡的函式庫再各自開滿緒就是互相搶 CPU：2026-09-21 在 16 核本機實量全套
# 2276 題，不限緒 2388 秒、單緒 126 秒（票 #381）。要排在任何會載入 numpy／jax 的 import 之前——
# 函式庫只在載入那一刻讀這幾格；用 setdefault，呼叫端自己指定的值照樣算數。
NUMERIC_THREAD_ENVS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC")
for _thread_env in NUMERIC_THREAD_ENVS:
    os.environ.setdefault(_thread_env, "1")

import pytest

REPO = Path(__file__).resolve().parents[1]

from governance import gh_replay, repo_residue
from governance.exit_codes import TEMP_REPO_QUIET_CONFIG, ToolBroken
from governance.loader import load_all_cards
from governance.status import mirror_receipts
from tests import _worker_crash as worker_crash

MIRROR_TIMEOUT = 60


# 會讓這一跑「不是全套」或「根本不跑考卷」的選項：pytest 的 option dest 名 → 人看的旗標。
# 指名正式收據路徑卻帶了其中任何一個，就是拿局部跑冒充全套收據，拒跑。
PARTIAL_RUN_OPTIONS = (
    ("file_or_dir", "位置參數"),
    ("keyword", "-k"),
    ("markexpr", "-m"),
    ("deselect", "--deselect"),
    ("ignore", "--ignore"),
    ("ignore_glob", "--ignore-glob"),
    ("lf", "--lf"),
    ("stepwise", "--sw"),
    ("maxfail", "-x／--maxfail"),
    ("collectonly", "--collect-only"),
    ("setuponly", "--setup-only"),
    ("setupplan", "--setup-plan"),
    ("showfixtures", "--fixtures"),
    ("show_fixtures_per_test", "--fixtures-per-test"),
    ("cacheshow", "--cache-show"),
    ("override_ini", "-o"),
    ("inifilename", "-c"),
)

# 這一跑的 gh（GitHub 的命令列工具）錄音目錄。兩張准上網的卡的後設測試每張六回合裡有三回合
# 真的會問伺服器，同一句問題一次 `uv run pytest` 會問很多次；設了這一格之後同一句只真的問
# 一次，其餘重播。目錄由主控開在暫存區（不是版控樹裡），環境變數跟著傳給工人，所以整跑共用
# 同一份錄音。
# 只有這裡設它：CI 上跑檢查那幾步沒有這一格，雲端那一跑每一句都真的去問伺服器。
REPLAY_PREFIX = "aosr-gh-replay-"

# 這個程序是不是那個開錄音目錄的人（開的人才負責收尾刪掉）。
_OWNS_REPLAY_DIR = False

# 唯一准 spawn 版控工具、准對真樹寫檔的那支 fixture 的名字。這個字串同時寫在規矩卡
# governance/rules/tests-isolated-from-real-env.toml 的 [settings] sandbox_fixture，
# 靜態那半的判準讀的是卡上那一份，不是這裡。
SANDBOX_FIXTURE = "git_sandbox"
# 收尾守衛的名字。tests/test_repo_residue_guard.py 用 request.fixturenames 驗它真的 autouse。
GUARD_FIXTURE = "real_repo_left_untouched"

SANDBOX_IDENTITY = {
    "GIT_AUTHOR_NAME": "aosr sandbox",
    "GIT_AUTHOR_EMAIL": "sandbox@aosr.invalid",
    "GIT_COMMITTER_NAME": "aosr sandbox",
    "GIT_COMMITTER_EMAIL": "sandbox@aosr.invalid",
}

# 跑前那一份 git status --porcelain。session 起始記下來，收尾比對。
_BASELINE: str | None = None


def junit_paths() -> list[str]:
    """所有卡宣告的 junit 收據路徑（去重）。"""
    return sorted({card.junit_path for card in load_all_cards(REPO) if card.junit})


def _open_replay_dir() -> None:
    """開一個這一跑共用的 gh 錄音目錄。已經有人開過（工人）就沿用那一份。"""
    global _OWNS_REPLAY_DIR
    if os.environ.get(gh_replay.REPLAY_DIR_ENV):
        return
    os.environ[gh_replay.REPLAY_DIR_ENV] = tempfile.mkdtemp(prefix=REPLAY_PREFIX)
    _OWNS_REPLAY_DIR = True


def machine_lines() -> list[str]:
    """只讀不寫：這一跑分到哪一種機器、numpy 實際用到哪一級向量指令（#720）。

    雲端分到有 AVX-512 的機器時，float64 的 exp／expm1／power 等會改走另一套實作、差在最後一位；
    錄答案的控制組照決策紙改比容差（替身那題與已四捨五入的判決字串照舊逐字），紅的時候用這兩行判斷換了哪種機器。
    """
    cpuinfo = Path("/proc/cpuinfo")
    lines = cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines() if cpuinfo.exists() else []
    model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), "未知")
    flags = next((line.split(":", 1)[1].split() for line in lines if line.startswith("flags")), [])
    umath = importlib.import_module("numpy._core._multiarray_umath")
    dispatch: list[str] = list(getattr(umath, "__cpu_dispatch__"))
    features: dict[str, bool] = dict(getattr(umath, "__cpu_features__"))
    found = [name for name in dispatch if features.get(name)]
    return [f"機器：{model}；avx512f：{'有' if 'avx512f' in flags else '沒有'}",
            f"numpy 實際用到的向量指令：{', '.join(found) or '只有基線'}；OpenBLAS 核心：{_openblas_cores()}；"
            + "；".join(f"{name}={os.environ.get(name, '')!r}"
                       for name in ("NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE", "XLA_FLAGS"))]


def _openblas_cores() -> str:
    """問這個行程載入的每一份 OpenBLAS 實際挑了哪一種核心（numpy 與 scipy 各帶一份）。"""
    numpy = importlib.import_module("numpy")
    numpy.ones((2, 2)) @ numpy.ones((2, 2))
    paths = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                    if "openblas" in line.lower() and line.split()[-1].startswith("/")})
    names: list[str] = []
    for path in paths:
        library = ctypes.CDLL(path)
        for symbol in ("scipy_openblas_get_corename64_", "scipy_openblas_get_corename", "openblas_get_corename"):
            corename = getattr(library, symbol, None)
            if corename is not None:
                corename.restype = ctypes.c_char_p
                value: bytes = corename()
                names.append(f"{Path(path).name.split('-')[0]}={value.decode()}")
                break
    return "、".join(names) or "未載入"


def keep_sigpipe_ignored() -> None:
    """寫到對方已經關掉的連線時，只丟 BrokenPipeError，不准砍掉整個行程（Python 開機時本來就這樣設）。

    網格程式庫 gmsh 第一次 ``gmsh.initialize()`` 會在作業系統層把 SIGPIPE 改回預設（砍行程），Python 的
    ``signal.getsignal`` 看不出來（它只記自己設過的值），要看 ``/proc/self/status`` 的 SigIgn。工人先跑過在行程內切網格的
    考卷，之後介面考卷的伺服器寫到瀏覽器已經斷掉的連線，整個工人就被砍掉：雲端 11-29 起好幾次「node down」，每次死在不同的
    介面考卷，#1650 的紀錄印出是訊號 13。``signal.signal`` 每次都真的呼叫作業系統，所以每一題前、夾具準備好之後、跑完都再設一次
    就蓋回去（夾具在準備時第一次切網格，那一題本身也照樣護到）。gmsh 只在同一個行程第一次啟動時改，之後不再改
    （tests/engine/test_sigpipe_stays_ignored.py 驗這兩件事）。同一題裡先第一次切網格、再寫到斷掉的連線，這裡護不到。"""
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def pytest_runtest_setup(item: pytest.Item) -> None:
    keep_sigpipe_ignored()


def pytest_runtest_call(item: pytest.Item) -> None:
    keep_sigpipe_ignored()


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    keep_sigpipe_ignored()


_CRASH_NOTES: list[str] = []


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object | None) -> None:
    """xdist 的主控在工人下線時叫這一支；error 不是 None 就是工人死掉（不是做完收工）。
    當場記下記憶體與系統紀錄（`tests/_worker_crash.py`），摘要時跟失敗清單排在一起印。"""
    if error is None:
        return
    gateway = getattr(node, "gateway", None)
    # 這裡丟錯會從 xdist 換工人那一段往外冒，整跑變 INTERNALERROR、離開碼與收據都變：診斷自己出錯只記一行。
    try:
        # 離開碼從 execnet 開的那個子程序拿（不是公開介面，拿不到就照講拿不到）：負數是被哪一個訊號砍掉。
        # 管線先斷、行程晚一點才收得回來：最多等 2 秒；之後 execnet 自己再 wait 拿到的是同一個值。
        popen = getattr(getattr(gateway, "_io", None), "popen", None)
        wait = getattr(popen, "wait", None)
        returncode = wait(timeout=2) if callable(wait) else None
    except Exception:  # 拿不到離開碼照講，不讓這一跑變內部錯誤
        returncode = None
    try:
        _CRASH_NOTES.extend(worker_crash.crash_note(str(getattr(gateway, "id", "?")),
                                                    returncode if isinstance(returncode, int) else None))
    except Exception as broken:  # 同上
        _CRASH_NOTES.append(f"工人 {getattr(gateway, 'id', '?')} 整個死掉；記死因的診斷本身失敗：{broken!r}")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """設定檔帶 -q，表頭會被藏起來；摘要那一段 -q 也照印，紅的時候跟失敗清單排在一起。"""
    for line in _CRASH_NOTES:
        terminalreporter.write_line(line)
    for line in machine_lines():
        terminalreporter.write_line(line)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """收尾：把自己開的那個錄音目錄刪掉。錄音是這一跑的東西，不留給下一跑。"""
    if not _OWNS_REPLAY_DIR:
        return
    shutil.rmtree(os.environ[gh_replay.REPLAY_DIR_ENV], ignore_errors=True)


def writes_formal_receipt(config: pytest.Config, formal: str) -> bool:
    """這一跑的 --junitxml 是不是正式收據那個檔。

    先照 pytest 自己寫檔時的算法整理路徑：從開跑目錄接上去、字面消掉 ``..``（``os.path.normpath``），
    **不先跟著符號連結走**——先 resolve 再套 ``..`` 會跟 pytest 真正開的檔不一樣（#520 審查實測：
    經過一個符號連結再 ``..`` 回來的路徑，局部跑就能改寫正式收據）。整理完再跟著符號連結找到實體檔
    來比——pytest 開檔時作業系統本來就會跟著連結走，只比字串的話，經過連結的絕對路徑（真的工作區
    目錄本身就是連結）會被判成「不是正式路徑」，全套跑就不丟舊收據（#520 複審實測）。``~``／``$`` 由 pytest 展開，
    這裡不展開家目錄（規矩卡不准拿家目錄當答案來源），判不出就拒跑。
    """
    raw: object = getattr(config.option, "xmlpath", None)
    if not isinstance(raw, str) or not raw:
        return False
    if "~" in raw or "$" in raw:
        raise pytest.UsageError(f"--junitxml={raw} 帶了 ~ 或 $，判不出它會不會落在正式收據 {formal}——請給展開後的路徑")
    written = Path(os.path.normpath(config.invocation_params.dir / raw))
    return written.resolve() == (REPO / formal).resolve()


def partial_run_flags(config: pytest.Config) -> list[str]:
    """這一跑有哪些地方「不是全套」。dest 不在 option 上（外掛被關）就判不出來，拒跑。

    旗標之外還看兩件事：收集清單是不是從 repo 根照 ``testpaths`` 來的（從子目錄開跑、給了
    位置參數都不是），設定檔是不是 repo 根的 ``pyproject.toml``（另放一份 pytest.toml 之類
    就能改收集範圍）。
    """
    known = vars(config.option)
    missing = [dest for dest, _flag in PARTIAL_RUN_OPTIONS if dest not in known]
    if missing:
        raise pytest.UsageError(
            f"判不出這一跑是不是全套（option 上沒有 {missing}，外掛可能被 -p no: 關掉）——"
            "判不出來就不准寫正式收據"
        )
    flags = [flag for dest, flag in PARTIAL_RUN_OPTIONS if known[dest]]
    if config.args_source is not pytest.Config.ArgsSource.TESTPATHS:
        flags.append("收集清單不是從 repo 根照 testpaths 來的")
    if config.inipath is None or os.path.normpath(config.inipath) != os.path.normpath(REPO / "pyproject.toml"):
        flags.append(f"設定檔是 {config.inipath}，不是 repo 根的 pyproject.toml")
    return flags


def must_discard_formal_receipt(config: pytest.Config, formal: str) -> bool:
    """全套正式跑回 True；不寫正式收據的跑法回 False；局部跑冒充正式收據就拒跑。"""
    if not writes_formal_receipt(config, formal):
        return False  # 清點、局部、開發跑：一律不碰正式收據
    partial = partial_run_flags(config)
    if partial:
        raise pytest.UsageError(
            f"這一跑帶了 {partial}，卻把 junit 寫到正式收據 {formal}——局部跑不准冒充全套收據。"
            "要局部跑就把 --junitxml 指到別處（例如系統暫存目錄）"
        )
    return True


def pytest_sessionstart(session: pytest.Session) -> None:
    """開跑前：擋注入環境、記真 repo 狀態；主控先判收據、再鏡收據並丟掉舊 junit。"""
    global _BASELINE
    injected = repo_residue.injected_env(os.environ)
    if injected:
        raise pytest.UsageError(
            f"環境裡已經被注入 {injected}——這幾個變數會把每一個 git 呼叫指到別棵樹去。"
            "v2 事故 worktree-hook-writes-into-real-repo 就是這個形狀：hook 底下跑測試，"
            "GIT_DIR 指回真 repo，暫存樹裡建的兩顆 fixture commit 全部落進真 repo。"
            "要在 hook 底下跑測試就先把它們 unset"
        )
    # 認工人用 xdist 自己的判法（config 上有 workerinput）：工人只記跑前狀態，
    # 判收據、鏡收據、丟舊 junit 都只由主控做一次。
    is_worker = hasattr(session.config, "workerinput")
    paths = [] if is_worker else junit_paths()
    if paths:
        _first, *extra = paths
        if extra:  # 不用 len 對數字：規矩卡 assertions-not-pinned-to-counts 連守門的 if 也咬，這裡要的是「不准第二條」不是「幾條」
            raise pytest.UsageError(
                f"有卡各自宣告了不同的 junit 收據路徑 {paths}——一跑 pytest 只產得出一份 junit。"
                "要嘛統一成同一個路徑，要嘛這裡改成一條路徑跑一次"
            )
    # 只有「全套、寫到正式收據」的那一跑才丟舊收據；清點、局部跑一律不碰；局部跑卻指名正式收據就拒跑。
    # 拒跑要排在開錄音目錄與鏡收據之前：sessionstart 丟 UsageError 之後 pytest 不呼叫
    # sessionfinish，開了的錄音目錄就沒人收。
    discard = bool(paths) and must_discard_formal_receipt(session.config, paths[0])
    try:
        _BASELINE = repo_residue.porcelain(REPO)
    except repo_residue.ResidueError as exc:
        raise pytest.UsageError(
            f"量不到真 repo 跑前的狀態（{exc}）——量不到就不知道跑完有沒有留殘留，這一跑不算數"
        ) from exc

    _open_replay_dir()

    if is_worker:
        # 我是工人不是主控：跑前狀態已經記下（收尾守衛在每個工人身上都要能比對），
        # 但鏡收據與丟掉舊 junit 只由主控做一次。主控的 sessionstart 跑完才生工人，
        # 所以工人開始收集的時候鏡像已經在，舊 junit 也已經不在。
        return
    if session.config.option.collectonly:
        # 只清點不跑考卷：用不到雲端收據，不鏡（鏡一次要十幾秒；考卷裡另開的清點子程序也會走到這裡）。
        return

    # 三張收據卡讀的是 status 分支上的機器收據；開跑前先鏡到被忽略的目錄（不上網，只讀本機的 ref）。
    # 鏡不成就停：讀鏡像的檢查與考卷會拿不到收據而回 2——與其在那裡紅，不如在這裡說清楚。
    try:
        mirror_receipts.mirror(REPO, mirror_receipts.DEFAULT_REF, REPO / mirror_receipts.DEFAULT_OUT, MIRROR_TIMEOUT)
    except ToolBroken as exc:
        raise pytest.UsageError(f"鏡不到 status 分支上的收據（{exc}）——先 git fetch origin status") from exc

    if not discard:
        return
    target = REPO / paths[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)  # 舊收據一律丟掉：不准拿上一跑的檔當這一跑的綠


@dataclass(frozen=True)
class GitSandbox:
    """暫存目錄裡的一棵樹，加一個只打在那棵樹上的版控指令。"""

    root: Path
    git: Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def git_sandbox(tmp_path: Path) -> Iterator[GitSandbox]:
    """唯一准 spawn 版控工具的 fixture。要碰版控就跟它要一棵暫存樹。

    照 v2 事故 worktree-hook-writes-into-real-repo 自己寫的對策做：三個 GIT_* 主動指到
    暫存路徑（不是只 unset）、全域與系統設定檔關掉、身分走環境變數而不是 config 寫檔、
    任何寫入前先做負控制、跑完把樹刪掉。
    """
    root = tmp_path / "sandbox"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()

    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(SANDBOX_IDENTITY)
    env.update(
        {
            "HOME": str(home),
            "GIT_DIR": str(root / ".git"),
            "GIT_WORK_TREE": str(root),
            "GIT_INDEX_FILE": str(root / ".git" / "index"),
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        """在暫存樹上跑一個版控指令。非零退出直接炸，不吞。"""
        proc = subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"sandbox 裡 git {' '.join(args)} 回 {proc.returncode}：{proc.stderr.strip()[:300]}"
            )
        return proc

    git("init", "-q", "-b", "main")
    # 負控制：任何寫入之前先確認頂層就是這棵暫存樹。事故當下缺的就是這一步。
    top = Path(git("rev-parse", "--show-toplevel").stdout.strip()).resolve()
    if top != root.resolve():
        raise AssertionError(f"sandbox 負控制不過：頂層是 {top}，不是 {root}——不准往下寫")
    if top.is_relative_to(REPO):
        raise AssertionError(f"sandbox 負控制不過：{top} 落在真 repo（{REPO}）裡面")
    # 雲端 git 2.55 在 commit 之後會在背景自動維護（重新打包、寫點陣圖暫存檔），跟收尾刪樹搶同一個目錄，
    # 偶發 FileNotFoundError（#778）。只關這顆沙盒 repo 自己的設定，負控制過了才寫；兩格跟檢查的暫存 repo 同一份（#810）。
    for key, value in TEMP_REPO_QUIET_CONFIG:
        git("config", key, value)

    yield GitSandbox(root=root, git=git)
    shutil.rmtree(root)


@pytest.fixture(scope="session", autouse=True)
def real_repo_left_untouched() -> Iterator[None]:
    """收尾守衛：全部跑完，真 repo 的 git status --porcelain 必須跟跑前一模一樣。

    寫成 session 級的 autouse fixture 而不是 sessionfinish 鉤子，是為了讓殘留在 junit
    收據上留下一筆 error——在鉤子裡改離開碼，收據上會看起來全綠，那就是這個 repo 最恨的
    「收據不誠實」。
    """
    yield
    if _BASELINE is None:
        raise AssertionError("跑前的狀態沒被記下來，這一跑的「沒有殘留」不算數")
    left = repo_residue.residue(_BASELINE, repo_residue.porcelain(REPO))
    if left:
        raise AssertionError(
            "測試跑完把真 repo 弄髒了：\n  "
            + "\n  ".join(left)
            + "\n測試不准在版控樹裡留東西。要寫檔就跟 git_sandbox 要暫存樹；真的非寫真樹不可，"
            "就在規矩卡 tests-isolated-from-real-env 的 [[settings.allow]] 開一條，"
            "而且那個路徑要被 .gitignore 蓋住"
        )


# 第四段：共用慢夾具與重型探針的檔，照這個順序排在整份收集的最前面（相對順序照寫的）。
# 共 52 支：前 6 支為 #972 原清單；其後補齊 17 支 heavy_probe_slot 重型探針檔（含共用
# six-category-measure 夾具的 test_six_category_jax_review.py 與 #2028 新增的
# test_gpu_memory_merge_and_late_decay_2024.py；不含排隊鎖本身單元考卷
# test_heavy_probes_take_turns.py）、9 支牆面梯度／六類搜尋重型 shared_json 子行程考卷、
# 其餘 7 支直接呼叫 shared_json() 的考卷檔、#2042 補齊的 4 支共用重夾具考卷檔、
# #2048 補齊的 7 支瀏覽器／三軸共用夾具考卷檔，以及 #2054 補齊的 2 支共用搜尋模板考卷檔。
SHARED_FIXTURE_FIRST = (
    # #972 原清單
    "tests/engine/test_material_gradient_cli.py",
    "tests/engine/test_material_gradient_loop.py",
    "tests/engine/test_material_gradient_templates.py",
    "tests/engine/slow_material_gradient_cli.py",
    "tests/engine/slow_material_gradient_endpoint_cli.py",
    "tests/engine/slow_material_gradient_templates_cli.py",
    # #2031：heavy_probe_slot／重型散射與六類探針
    "tests/engine/test_fixed_scattering_replacement_rectangle.py",
    "tests/engine/test_fixed_scattering_replacement_whole.py",
    "tests/engine/test_fixed_candidate_scattering.py",
    "tests/engine/test_side_panel_jax.py",
    "tests/engine/test_six_category_chain.py",
    "tests/engine/test_six_category_endpoint.py",
    "tests/engine/test_six_category_external_review.py",
    "tests/engine/test_six_category_gpu.py",
    "tests/engine/test_six_category_gpu_split_review.py",
    "tests/engine/test_six_category_gpu_trace.py",
    "tests/engine/test_six_category_jax.py",
    "tests/engine/test_six_category_jax_review.py",
    "tests/engine/test_six_category_measured.py",
    "tests/engine/test_six_category_plan.py",
    "tests/engine/test_endpoint_six_numeric.py",
    "tests/engine/slow_six_category_endpoint.py",
    "tests/engine/test_gpu_memory_merge_and_late_decay_2024.py",
    # #2031：牆面梯度／六類搜尋的重型 shared_json 子行程考卷
    "tests/engine/test_material_gradient.py",
    "tests/engine/test_material_gradient_endpoint_cli.py",
    "tests/engine/test_material_gradient_mount.py",
    "tests/engine/test_material_gradient_ties.py",
    "tests/engine/test_six_category_search.py",
    "tests/engine/test_six_search_review_fixes.py",
    "tests/engine/slow_material_gradient_fixed_surface_cli.py",
    "tests/engine/slow_material_gradient_mount.py",
    "tests/engine/slow_six_search_review_fixes.py",
    # #2031 補齊：其餘直接呼叫 shared_json() 的考卷檔
    "tests/engine/test_timbre_cost_jax.py",
    "tests/engine/test_stage_one_objective_jax.py",
    "tests/engine/test_reflections_jax.py",
    "tests/engine/test_gradient_objective_jax.py",
    "tests/engine/test_low_frequency_response_reload.py",
    "tests/engine/test_scheme_pipeline.py",
    "tests/engine/test_furniture_wiring_end_to_end.py",
    # #2042：減速第 5 棒補齊的 4 支共用重夾具考卷（test_corner_zone_measured_report_2026.py 四案各僅一題使用，R1 退回）
    "tests/engine/test_late_family_jax.py",
    "tests/engine/test_gui_surrogate_builds.py",
    "tests/engine/test_surrogate_receipt_scoring_identity.py",
    "tests/engine/test_plan_corner_materials.py",
    # #2048：減速第 6 棒補齊的 7 支瀏覽器／三軸共用夾具考卷
    "tests/engine/test_gui_vpr_stage3_browser.py",
    "tests/engine/test_gui_zone_result_browser.py",
    "tests/engine/test_gui_vpr_results_browser.py",
    "tests/engine/test_gui_room_search_visual_browser.py",
    "tests/engine/test_gui_room_search_three_axis_browser.py",
    "tests/engine/test_gui_room_search_three_axis.py",
    "tests/engine/test_gui_furniture_drawings_browser.py",
    # #2054：減速階段 2A-2 共用 adopt-search-template-b3-t1-v1 搜尋模板的 2 支考卷檔
    "tests/engine/test_gui_room_search_adopt.py",
    "tests/engine/test_gui_stage_one_handoff.py",
)


def _shared_fixture_rank(item: pytest.Item) -> int:
    """在 SHARED_FIXTURE_FIRST 裡的檔回它的位置，其餘回清單長度（排在後面、彼此順序不動）。"""
    try:
        relative = item.path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return len(SHARED_FIXTURE_FIRST)
    if relative in SHARED_FIXTURE_FIRST:
        return SHARED_FIXTURE_FIRST.index(relative)
    return len(SHARED_FIXTURE_FIRST)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """把共用慢夾具的檔挪到最前面；sort 是穩定的，其餘題目相對順序不變。"""
    items.sort(key=_shared_fixture_rank)
