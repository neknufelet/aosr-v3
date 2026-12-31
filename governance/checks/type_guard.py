#!/usr/bin/env python3
"""型別警衛：型別對不上就紅、公開函式一律要有標註、逃生門一律紅。

掃描面是版控裡卡上登記後綴的每一支 Python 程式檔與型別存根檔
（扣掉卡上登記的前綴：必紅樣本樹與本機 agent 工具目錄），
加上所有規矩卡（門檻與放行清單住在卡上，這支檢查要打開每一張去找自己那一張），
以及卡上登記的那個設定檔——第①層真的會讀它，讀了就要宣告。

**第①層 mypy 嚴格模式**

把掃描面上那一整組程式檔與存根檔一次餵給 ``mypy``，設定檔用卡上登記的那個（今天是
``pyproject.toml`` 的 ``[tool.mypy]``）。這支程式自己不帶任何嚴格度旗標：嚴格度只有一個家，
它被改寬了要在那個 diff 上看得見，不是藏在檢查程式裡。

三種情況 raise :class:`ToolBroken` 讓外殼回 2，不回 0：設定檔不在（沒有尺）、``mypy``
不在 PATH 上（第①層整層沒跑）、``mypy`` 回一個既不是「乾淨」也不是「找到錯誤」的離開碼
（它自己崩掉了，這一跑量不到型別）。刻意叫裸的 ``mypy`` 走 PATH（``uv run`` 會把它放進來），
不走直譯器的 ``-m``：後者抽不掉，「抽掉外部工具就要回 2」那一關會變成空話。

快取刻意放在系統的暫存目錄、跑完刪掉。mypy 預設在 cwd 底下開快取目錄，而 cwd 是掃描根
——必紅樣本樹也是掃描根，那些目錄會變成版控樹裡的殘留（測試收尾的守衛會抓到）。
唯一的例外（#2252）：環境變數 ``AOSR_MYPY_CACHE_DIR`` 指名一個掃描根以外的目錄時，從頭跑出乾淨的那份快取
存在那裡給下一跑用，存了就不再改。mypy 每次拿的是暫存目錄裡的副本。

* **接著快取跑，只有「乾淨」這個答案算數**；回紅、崩掉、跑太久，或那個目錄讀不到、寫不進，一律從頭跑，
  以那一次為準——快取不准把乾淨的樹判紅，也不准讓這一步回 2。
* **內容變了就不准當沒變。** mypy 2.3 只看「修改時間的整數秒＋位元組數」，兩格都一樣就不核內容（它的
  ``--skip-cache-mtime-checks`` 管的是快取檔自己的時間，治不了這個）。所以快取旁邊另存一張清單，記下建快取時
  每支原始檔與第三方套件檔的內容摘要；有哪一支騙得過 mypy，就整份快取不用。
* 主線那一跑仍然永遠不還原快取、從頭跑再存新的（``verify.yml`` 的步驟條件，由規矩卡
  ``ci-jobs-cannot-die-quietly`` 守）：還有沒想到的誤判，一進主線也會紅，壞快取不會一跑傳一跑。

**第②層 逃生門掃描（完全不看 mypy 的旗標與輸出）**

用 :mod:`ast` 與 :mod:`tokenize` 判三件事：

1. 標註位置（參數、回傳、變數標註、型別別名）出現 ``Any``。巢狀的也算——
   ``dict[str, Any]`` 一樣咬。准許有兩種寫法：本來就該這樣的（讀進來的資料型別本來就未知）
   寫進卡**頂層**的 ``[[by_design]]``，一筆一個檔、``anys`` 寫死「哪幾個函式各准幾個標註位置」
   （函式用點連起來的全名，類別裡的方法寫 ``類別.方法``，模組層寫 ``<module>``），沒有到期日；
   同一支檔裡沒登記的函式出現 ``Any``、登記的函式多一處或少一處、登記的檔不在了，都紅（#1154，
   照 #1014 老闆 2026-11-13 拍的 B）。暫時的才在卡的 ``[[settings.allow]]`` 具名放行整個檔，
   帶理由與到期日。
2. ``cast(Any, …)`` 這個呼叫本身。沒有放行的寫法。
3. 程式檔裡，抑制型別檢查的行尾註解沒帶錯誤碼（方括號裡沒寫明是哪一種錯）；型別存根檔
   裡出現任何抑制型別檢查的註解，不論帶不帶錯誤碼都紅。沒有放行的寫法。

**名字是解析出來的，不是比字面。** 第 1、2 條先讀這份檔的 import 綁定（見
:class:`Bindings`）：``from typing import Any as X`` 之後 ``X`` 就是 ``Any``、
``import typing as t`` 之後 ``t.Any`` 是 ``Any``、``MyAny = Any`` 這種用賦值做出來的
別名接力幾手也追得到，``cast`` 的別名同一套判準。
``from typing import *`` 直接判違規——那一行之後看不見綁定，量不到就不准當乾淨。
只比字面是不行的：協調席在 PR #46 上實測，``from typing import Any as X`` 在只比字面的
版本底下 hits=0（第①層也不響），改個名字就整條繞過去。那個洞的迴歸是必紅樣本
``case-any-renamed-on-import``。

**解析那一段住在 :mod:`governance.names`**，不住在這個檔。issue #47 實測：同一族的洞
``style-guard`` 的 print 那一條與 ``uv-single-entrypoint`` 的 sys.path 那一條也有
（``p = print``、``import sys as s`` 之後 ``s.path.insert(...)`` 之類，實測全部 hits=0）。
三張卡走同一份解析：哪一種寫法追不到是那一份的事，不是三支程式各自漏一種。

**為什麼第②層不能靠 mypy。** 嚴格模式那一包不含 ``disallow_any_explicit``，所以
``-> Any`` 在純嚴格模式底下合法通過；``warn_unused_ignores`` 也只抓「多餘的抑制」，
抓不到「真的在壓一個錯誤」的那種。這兩件事各有一份必紅樣本盯著：那兩棵樹餵給 mypy 是
乾淨的，第②層要是偷懶靠旗標，它們會靜靜回綠。

抑制註解的**理由與到期日不歸這張卡管**——那兩格由規矩卡 ``exemptions-need-expiry`` 判；
這裡只判程式檔有沒有錯誤碼，以及存根檔能不能出現抑制。兩張卡看同一行的不同格，刻意不重疊：兩張卡去判同一格，改壞了
不知道是哪一張在咬、改對了也不知道是誰放的，那是 v2 事故 ``guard-teeth-shadow-each-other``
的形狀。

**沒掃到東西就回 2**

讀不到卡的 ``[settings]``、``[settings]`` 形狀壞掉、掃描面上一支程式檔或存根檔都沒有、
某支檔案剖不開，一律 raise :class:`ToolBroken`。這一跑沒量到東西，
「沒問題」這句話就不算數。

血債：沒有。這張卡是好習慣卡，理由寫在 ``governance/rules/type-guard.toml`` 的檔頭，
它刻意沒管的八件事也在那張卡的檔尾。
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from governance import names
from governance.exit_codes import ToolBroken, make_temp_dir, note, remove_temp_dir, run
from governance.loader import (
    EXEMPTION_KEYS,
    RULES_DIR,
    by_design_entries,
    setting_int,
    setting_strings,
    setting_tables,
    setting_text,
)

# 這張卡的 id。門檻與放行清單只從「id 是這個」的那張卡讀。為什麼靠 id 認卡而不靠 check 欄：
# 必紅樣本是一棵棵獨立的迷你掃描根，每棵樹裡都得放一張卡（門檻在卡上），而樣本樹裡沒有
# governance/checks/ 底下那支程式——寫了 check 欄，refs-and-links-resolve 會把它當引用去解析。
CARD_ID = "type-guard"

CARD_SUFFIX = ".toml"

# 卡上 [settings] 的形狀。打錯字的門檻等於沒有門檻，所以多一個鍵、少一個鍵、型別不對，一律回 2。
TEXT_KEYS = ("config_file", "stub_suffix")
INT_KEYS = ("mypy_timeout_seconds",)
LIST_KEYS = ("scan_exempt_prefixes", "scan_suffixes")
ALLOW_KEY = "allow"
# 一筆放行三格：放行哪個檔（path），加上放行條目共用的兩格（reason ＋ expires，形狀定義在
# governance/loader.py 的 EXEMPTION_KEYS，由規矩卡 exemptions-need-expiry 統一）。
ALLOW_ENTRY_KEYS = ("path", *EXEMPTION_KEYS)
SETTINGS_KEYS = (*TEXT_KEYS, *INT_KEYS, *LIST_KEYS, ALLOW_KEY)
# 卡頂層 [[by_design]] 一筆的欄位（名字→型別），外加共用的 reason；不准帶 expires。
# anys：哪幾個函式各准幾個標註位置出現 Any（函式全名用點連起來，模組層寫 MODULE_SCOPE）。
BY_DESIGN_KEYS = {"path": "text", "anys": "counts"}
MODULE_SCOPE = "<module>"

# ① 怎麼叫 mypy。裸的名字走 PATH（理由見模組說明）。
MYPY_ARGV = ("mypy",)
MYPY_CONFIG_FLAG = "--config-file"
MYPY_CACHE_FLAG = "--cache-dir"
# 只調輸出的形狀，不調嚴格度（嚴格度全部住在卡上登記的設定檔裡）。
MYPY_OUTPUT_FLAGS = ("--show-error-codes", "--no-color-output", "--no-error-summary")
CACHE_PREFIX = "aosr-mypy-cache-"
# 指名一個留得下來的快取目錄（掃描根以外的絕對路徑）；沒設就照舊每次開暫存目錄、跑完刪掉。
CACHE_DIR_ENV = "AOSR_MYPY_CACHE_DIR"
# 快取旁邊那張清單：建快取時每支檔的 [修改時間整數秒, 位元組數, 內容摘要]。
CACHE_MANIFEST = "aosr-sources.json"
Snapshot = dict[str, list[int | str]]

# mypy 自己的離開碼協定：乾淨／找到錯誤。別的值一律當「它自己崩掉」。
# 這兩個數字剛好跟離開碼約定重疊，但它們是 mypy 的協定不是我們的，所以另外命名、不共用。
MYPY_EXIT_CLEAN = 0
MYPY_EXIT_ERRORS_FOUND = 1

# mypy 的一行錯誤：`路徑:行號[:欄號]: error: 訊息  [錯誤碼]`。note: 那幾行不算違規。
MYPY_ERROR_RE = re.compile(r"^[^:]+:\d+(?::\d+)?: error: ")

# ② Any 與 cast 的正規名字。
ANY_NAME = "Any"
CAST_NAME = "cast"
# 這兩個名字出得自哪幾個模組。typing_extensions 一起列：它今天在版控裡零對象，
# 但它跟 typing 是同一組名字的另一道門，只列一個等於留一扇門沒關。
TYPING_MODULE = "typing"
TYPING_MODULES = (TYPING_MODULE, "typing_extensions")
# `from typing import *` 的那個 *。名字解析那一份的常數，這裡只是給訊息用。
STAR_IMPORT = names.STAR_IMPORT
# 交給名字解析器的「不必 import 就成立的名字」：一份檔裡叫 `Any`／`cast` 的名字只可能是
# 這兩件事，而「沒 import 就不算」會讓 `if TYPE_CHECKING:` 底下的 import 變成一個現成的繞法。
# 真的有 import 的話 import 贏（那才是這份檔的實況）。
ASSUMED_NAMES = {
    ANY_NAME: names.Origin(TYPING_MODULE, ANY_NAME),
    CAST_NAME: names.Origin(TYPING_MODULE, CAST_NAME),
}
# 字串形式的標註（`def f(x: "dict[str, Any]")`）裡的每一個識別字。整詞比對，
# 所以 `AnyStr`／`MyAny` 不會被誤讀成 Any。
WORD_RE = re.compile(r"[A-Za-z_][0-9A-Za-z_]*")

# ② 抑制型別檢查的行尾註解。比對的是 mypy 自己認得的每一種寫法（冒號前後的空白可有可無），
# 不是一個固定字面值——只認一種拼法的話，少打一個空白就整條繞過去了。
IGNORE_MARKER_RE = re.compile(r"#\s*type:\s*ignore")
# 帶錯誤碼＝那個標記後面緊接一個方括號。
IGNORE_CODE_RE = re.compile(IGNORE_MARKER_RE.pattern + r"\s*\[")

# 自己一個作用域、以及「有簽章」的那些節點。
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


# ── 卡上的門檻與名單 ────────────────────────────────────────────────────────


def _read_text(path: Path, rel: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolBroken(f"讀不到 {rel}：{exc}") from exc


def _card_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：所有規矩卡（門檻與放行清單住在其中一張上）。"""
    return sorted(f for f in files if f.parent == scan_root / RULES_DIR and f.suffix == CARD_SUFFIX)


def _card_settings(scan_root: Path, files: list[Path]) -> dict[str, object]:
    """從掃描根自己的 ``governance/rules/`` 讀這張卡的門檻與放行清單。

    找不到、找到多張、或形狀不對，一律 raise ToolBroken——沒有尺就不出結論。
    """
    return _card(scan_root, files)[0]


def _card(scan_root: Path, files: list[Path]) -> tuple[dict[str, object], dict[str, dict[str, int]], str]:
    """這張卡的 ``[settings]``（形狀驗過）、頂層 ``[[by_design]]``（檔→{函式: 處數}）、卡的相對路徑。"""
    mine: list[tuple[str, dict[str, object]]] = []
    for path in _card_files(scan_root, files):
        rel = path.relative_to(scan_root).as_posix()
        try:
            data = tomllib.loads(_read_text(path, rel))
        except tomllib.TOMLDecodeError as exc:
            raise ToolBroken(f"{rel} 解不開（{exc}）——我沒看懂就不出結論") from exc
        if data.get("id") == CARD_ID:
            mine.append((rel, data))
    if len(mine) != 1:
        raise ToolBroken(
            f"{scan_root}/{RULES_DIR} 底下 id={CARD_ID} 的卡有 {len(mine)} 張，要剛好 1 張"
            "——門檻與放行清單只寫在卡上，讀不到這一跑就不算數"
        )
    rel, data = mine[0]
    settings = data.get("settings")
    if not isinstance(settings, dict):
        raise ToolBroken(f"{rel} 沒有 [settings] 表（看門狗秒數、設定檔位置與放行清單都寫在那裡）")
    _assert_settings(settings, rel)
    designed: dict[str, dict[str, int]] = {}
    for entry in by_design_entries(data, BY_DESIGN_KEYS, rel):
        name = str(entry["path"])
        if name in designed or name in _allow_paths(settings):
            raise ToolBroken(f"{rel} 把 {name} 准許了不只一次（放行與 [[by_design]] 合起來算）")
        designed[name] = _pinned(entry["anys"])
    return settings, designed, rel


def _pinned(raw: object) -> dict[str, int]:
    """``anys`` 那一格收窄成具體型別（形狀已由 by_design_entries 驗過，這裡是第二道）。"""
    if not isinstance(raw, dict):
        raise ToolBroken(f"[[by_design]] 的 anys 必須是「函式→處數」的表，實際是 {raw!r}")
    return {str(name): setting_int(raw, str(name)) for name in raw}


def _allow_problems(settings: dict[str, object]) -> list[str]:
    if ALLOW_KEY not in settings:
        return [
            f"缺 {ALLOW_KEY}（{ANY_NAME} 放行清單，沒有也要明寫 {ALLOW_KEY} = []）"
            "——省略跟「空的」不是同一件事：省略讀起來像忘了寫，這一條就不知道自己有沒有清單"
        ]
    allow = settings[ALLOW_KEY]
    if not isinstance(allow, list) or not all(isinstance(x, dict) for x in allow):
        return [
            f"{ALLOW_KEY} 必須是 [[settings.{ALLOW_KEY}]] 表陣列"
            f"（沒有也要明寫 {ALLOW_KEY} = []），實際是 {allow!r}"
        ]
    bad: list[str] = []
    for index, entry in enumerate(allow):
        where = f"[[settings.{ALLOW_KEY}]] 第 {index + 1} 條"
        missing = [k for k in ALLOW_ENTRY_KEYS if k not in entry]
        if missing:
            bad.append(f"{where} 缺 {missing}——放行要說清楚是哪個檔、為什麼、到什麼時候")
        odd = [k for k in entry if k not in ALLOW_ENTRY_KEYS]
        if odd:
            bad.append(f"{where} 多了不認識的鍵 {sorted(odd)}，只認 {list(ALLOW_ENTRY_KEYS)}")
        for key in ALLOW_ENTRY_KEYS:
            value = entry.get(key)
            if key in entry and (not isinstance(value, str) or not value.strip()):
                bad.append(f"{where} 的 {key} 必須是非空字串，實際是 {value!r}")
    return bad


def _assert_settings(settings: dict[str, object], rel: str) -> None:
    """[settings] 的形狀。任何一格不對就 raise ToolBroken——尺壞掉的時候不出結論。"""
    bad: list[str] = []
    extra = sorted(k for k in settings if k not in SETTINGS_KEYS)
    if extra:
        bad.append(f"多了不認識的鍵 {extra}，只認 {list(SETTINGS_KEYS)}（打錯字的門檻等於沒有門檻）")
    for key in TEXT_KEYS:
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}（第①層的尺住在哪，相對掃描根的路徑）")
        elif not isinstance(value, str) or not value.strip():
            bad.append(f"{key} 必須是非空字串，實際是 {value!r}")
    for key in INT_KEYS:
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}（看門狗秒數，正整數）")
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            bad.append(f"{key} 必須是 1 以上的整數，實際是 {value!r}——看門狗寫 0 等於沒有看門狗")
    for key in LIST_KEYS:
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}（沒有也要明寫 {key} = []）")
        elif not isinstance(value, list) or not all(isinstance(s, str) and s.strip() for s in value):
            bad.append(f"{key} 必須是字串 list，實際是 {value!r}")
    bad += _allow_problems(settings)
    if bad:
        raise ToolBroken(f"{rel} 的 [settings] 形狀不對：" + "；".join(bad))


def _allow_paths(settings: dict[str, object]) -> list[str]:
    """放行清單上的那幾個檔（相對掃描根）。"""
    return sorted({str(entry["path"]) for entry in setting_tables(settings, ALLOW_KEY)})


# ── 掃描面 ──────────────────────────────────────────────────────────────────


def _scanned_sources(
    scan_root: Path, files: list[Path], suffixes: list[str], exempt: list[str]
) -> list[Path]:
    return sorted(
        f
        for f in files
        if f.suffix in suffixes
        and not any(f.relative_to(scan_root).as_posix().startswith(prefix) for prefix in exempt)
    )


def targets(scan_root: Path, files: list[Path]) -> list[Path]:
    """這支檢查真的會讀／會判的檔：規矩卡、設定檔與卡上登記後綴的程式來源。

    ``check()`` 自己也是叫這一支拿掃描面，所以 ``--list-files`` 印出來的清單就是真的被掃的
    那一組——不是第二份會各自漂的宣告。
    """
    settings = _card_settings(scan_root, files)
    sources = _scanned_sources(
        scan_root,
        files,
        setting_strings(settings, "scan_suffixes"),
        setting_strings(settings, "scan_exempt_prefixes"),
    )
    picked = {*_card_files(scan_root, files), *sources}
    config = scan_root / setting_text(settings, "config_file")
    if config in files:
        picked.add(config)
    return sorted(picked)


# ── 第①層：mypy 嚴格模式 ───────────────────────────────────────────────────


def _tail(proc: subprocess.CompletedProcess[str]) -> str:
    rows = (proc.stdout + proc.stderr).strip().splitlines()
    return " ／ ".join(row.strip() for row in rows[-3:])


def _run_mypy(
    scan_root: Path, config: Path, rels: list[str], timeout: int
) -> subprocess.CompletedProcess[str]:
    """跑一次 mypy。快取放系統的暫存目錄、跑完刪掉（不准在被掃的樹裡留東西）；開不了暫存目錄回 2（#318）。

    指名了留得下來的快取目錄時：裡面的快取核得過才拿一份副本接著跑，乾淨才算數，其餘一律從頭跑；
    從頭跑出乾淨就存一份給下一跑。mypy 只碰暫存目錄裡的副本，那個目錄讀不到、寫不進都不影響判決。"""
    kept = _kept_cache(scan_root)
    if kept is not None:
        proc = _run_from_kept(kept, scan_root, config, rels, timeout)
        if proc is not None:
            return proc
    before = _snapshot(scan_root, config, rels) if kept is not None else None
    cache = make_temp_dir(CACHE_PREFIX)
    try:
        proc = _spawn_mypy(scan_root, config, rels, timeout, cache)
        if kept is not None and before is not None and proc.returncode == MYPY_EXIT_CLEAN:
            _keep(cache, kept, before, _snapshot(scan_root, config, rels))
        return proc
    finally:
        remove_temp_dir(cache)


def _run_from_kept(
    kept: Path, scan_root: Path, config: Path, rels: list[str], timeout: int
) -> subprocess.CompletedProcess[str] | None:
    """拿留下來的快取接著跑；只有「乾淨」會回傳，其餘（沒有、讀不到、核不過、跑出別的答案）回 None 讓外層從頭跑。"""
    cache = make_temp_dir(CACHE_PREFIX)
    try:
        try:
            if not kept.exists() or (kept.is_dir() and not any(kept.iterdir())):
                return None
            why = _stale(kept, _snapshot(scan_root, config, rels), config.relative_to(scan_root).as_posix())
            if why:
                note(f"留下來的快取不能用，從頭跑：{why}")
                return None
            try:
                shutil.copytree(kept, cache, dirs_exist_ok=True)
            finally:
                _own(cache)
        except OSError as exc:
            note(f"留下來的快取讀不到，從頭跑：{exc}")
            return None
        try:
            proc = _spawn_mypy(scan_root, config, rels, timeout, cache)
        except ToolBroken as exc:
            note(f"用留下來的快取跑 mypy 沒有結果，丟開快取從頭再跑：{exc}")
            return None
        if proc.returncode != MYPY_EXIT_CLEAN:
            note(f"用留下來的快取跑 mypy 回 {proc.returncode}，不算數，丟開快取從頭再跑")
            return None
        note("第①層用了留下來的快取，回乾淨")
        return proc
    finally:
        remove_temp_dir(cache)


def _own(folder: Path) -> None:
    """副本連權限一起抄了過來，來源可能是唯讀的：改成自己寫得進、跑完刪得掉。抄到一半失敗也要改，不然收尾刪不掉。"""
    folder.chmod(0o700)
    for path in folder.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)


def _keep(cache: Path, kept: Path, before: Snapshot | None, after: Snapshot | None) -> None:
    """把這一次從頭跑、判乾淨的快取存起來，清單最後寫（存到一半就沒有清單，下一跑不會用它）。存不成只印原因。"""
    if before is None or before != after:
        note("跑 mypy 的時候檔案有變動或讀不到，這一份快取不留")
        return
    try:
        if kept.exists() and any(kept.iterdir()):
            note(f"快取目錄 {kept} 裡已經有東西，不蓋掉，這一份快取不留")
            return
        shutil.copytree(cache, kept, dirs_exist_ok=True)
        (kept / CACHE_MANIFEST).write_text(json.dumps(before), encoding="utf-8")
    except OSError as exc:
        note(f"快取存不進 {kept}，下一跑照樣從頭跑：{exc}")


def _environment_sources() -> list[Path]:
    """mypy 會去讀、但不在掃描面的檔：PATH 上那支 mypy 所屬環境裡的第三方套件（含它自帶的標準庫存根檔）。"""
    found = shutil.which(MYPY_ARGV[0])
    if found is None:
        return []  # 沒有 mypy 的那句話由 _spawn_mypy 說
    library = Path(found).resolve().parent.parent / "lib"
    return sorted(
        path
        for packages in library.glob("python*/site-packages")
        for path in packages.rglob("*.py*")
        if path.suffix in (".py", ".pyi") and path.is_file()
    )


def _snapshot(scan_root: Path, config: Path, rels: list[str]) -> Snapshot | None:
    """每支檔的「整數秒、位元組數、內容摘要」；前兩格就是 mypy 判斷檔沒變時看的那兩格。讀不到就回 None。

    檔名照 mypy 快取裡記的那一種寫：被掃的檔是相對路徑（整棵樹換了資料夾，它照樣當同一支），第三方套件是絕對路徑。"""
    rows: Snapshot = {}
    named = {config.relative_to(scan_root).as_posix(): config, **{rel: scan_root / rel for rel in rels},
             **{str(path): path for path in _environment_sources()}}
    try:
        for name, path in named.items():
            stat = path.stat()
            rows[name] = [int(stat.st_mtime), stat.st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
    except OSError as exc:
        note(f"核不了檔案內容，不用快取：{exc}")
        return None
    return rows


def _module_paths(rows: Snapshot) -> dict[str, set[str]]:
    """同一個模組可以住在 ``x.py``、``x.pyi`` 或 ``x/__init__.py``：模組 → 它住在哪幾支檔。"""
    modules: dict[str, set[str]] = {}
    for name in rows:
        modules.setdefault(name.rpartition(".")[0].removesuffix("/__init__"), set()).add(name)
    return modules


def _stale(kept: Path, now: Snapshot | None, config: str) -> str:
    """留下來的快取為什麼不能用；空字串＝可以用。只挑 mypy 自己認不出來的三種，其餘的變動 mypy 會重核內容摘要。

    mypy 看「整數秒＋位元組數」一樣就當檔沒變、不看內容；檔名換了但位元組相同也當沒變（#2252）。"""
    manifest = kept / CACHE_MANIFEST
    if now is None:
        return "這一跑的檔案內容核不了"
    if not manifest.is_file():
        return f"沒有 {CACHE_MANIFEST}，不知道它是照哪些內容建的"
    try:
        then = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError:
        return f"{CACHE_MANIFEST} 解不開"
    if not isinstance(then, dict) or not all(isinstance(row, list) and len(row) == len(now[config]) for row in then.values()):
        return f"{CACHE_MANIFEST} 的格式不對"
    if config not in then or then[config][-1] != now[config][-1]:
        return "mypy 設定檔不是建快取時的那一份"
    for name, row in now.items():
        if name in then and then[name][:-1] == row[:-1] and then[name] != row:
            return f"{name} 的時間與長度都沒變、內容變了"
    modules = _module_paths(now)
    for module, paths in _module_paths(then).items():
        if module in modules and modules[module] != paths:
            return f"{module} 這個模組換了住的檔"
    return ""


def _kept_cache(scan_root: Path) -> Path | None:
    """環境變數指名的快取目錄；相對路徑或落在掃描根裡面都回 2——那會在被掃的樹裡留東西。"""
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() or path.resolve().is_relative_to(scan_root.resolve()):
        raise ToolBroken(f"{CACHE_DIR_ENV}={raw!r} 必須是掃描根以外的絕對路徑，不准在被掃的樹裡留快取")
    return path


def _spawn_mypy(
    scan_root: Path, config: Path, rels: list[str], timeout: int, cache: Path
) -> subprocess.CompletedProcess[str]:
    """用指定的快取目錄叫一次 mypy；叫不動或跑超過看門狗都是「這一跑不算數」。"""
    argv = [
        *MYPY_ARGV,
        MYPY_CONFIG_FLAG,
        str(config),
        MYPY_CACHE_FLAG,
        str(cache),
        *MYPY_OUTPUT_FLAGS,
        *rels,
    ]
    try:
        return subprocess.run(
            argv, cwd=scan_root, capture_output=True, text=True, timeout=timeout
        )
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise ToolBroken(
            f"mypy 跑不起來（{exc}）——第①層整層就是它在判，它不在的時候「型別沒問題」"
            "這句話不算數。它登記在 pyproject.toml 的 dev 群組，`uv sync --locked` 之後"
            "走 uv run 就在 PATH 上"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolBroken(
            f"mypy 跑超過卡上登記的看門狗秒數（{timeout}）還沒跑完"
            "——量到一半死掉，這一跑不算數。看門狗刻意比 job 那一層的分鐘上限早"
            "，不然整個 job 會被硬砍，收據上看不出是誰卡住的"
        ) from exc


def _mypy_hits(scan_root: Path, settings: dict[str, object], picked: list[Path]) -> list[str]:
    """第①層：整組程式來源一次餵給 mypy，把它印的每一行錯誤轉成一筆違規。"""
    config = scan_root / setting_text(settings, "config_file")
    if not config.is_file():
        raise ToolBroken(
            f"卡上登記的 mypy 設定檔不在：{config}"
            "——第①層的嚴格度只住在那個檔，讀不到就不知道自己拿的是哪一把尺，這一跑不算數"
        )
    rels = [p.relative_to(scan_root).as_posix() for p in picked]
    proc = _run_mypy(scan_root, config, rels, setting_int(settings, "mypy_timeout_seconds"))
    if proc.returncode == MYPY_EXIT_CLEAN:
        suffixes = setting_strings(settings, "scan_suffixes")
        note(
            f"第①層：{len(rels)} 支 {suffixes} 程式來源餵給 mypy"
            f"（設定檔 {config.name}），嚴格模式回乾淨"
        )
        return []
    if proc.returncode != MYPY_EXIT_ERRORS_FOUND:
        raise ToolBroken(
            f"mypy 回 {proc.returncode}，既不是「乾淨」也不是「找到錯誤」——它自己崩掉了，"
            f"這一跑量不到型別，不出結論：{_tail(proc)}"
        )
    hits = [
        f"{line.strip()}（第①層 mypy 嚴格模式）"
        for line in proc.stdout.splitlines()
        if MYPY_ERROR_RE.match(line.strip())
    ]
    if not hits:
        raise ToolBroken(
            f"mypy 說它找到錯誤（回 {proc.returncode}），但它的輸出裡一行錯誤都剖不出來"
            f"——我沒看懂就不出結論：{_tail(proc)}"
        )
    return hits


# ── 第②層：逃生門掃描 ──────────────────────────────────────────────────────


def _parse(text: str, rel: str) -> ast.Module:
    try:
        return ast.parse(text, filename=rel)
    except SyntaxError as exc:
        raise ToolBroken(f"{rel} 第 {exc.lineno} 行剖不開（{exc.msg}）——我沒看懂就不出結論") from exc


def _comments(text: str, rel: str) -> dict[int, str]:
    """一支程式來源裡每一行的註解（一行最多一個註解 token）。斷不出 token 就回 2。"""
    out: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                out[tok.start[0]] = tok.string
    except (tokenize.TokenError, SyntaxError, IndentationError) as exc:
        raise ToolBroken(f"{rel} 斷不出 token（{exc}）——我沒看懂就不出結論") from exc
    return out


@dataclass(frozen=True)
class Bindings:
    """一份檔把 ``Any`` 與 ``cast`` 綁到哪些名字上。

    **為什麼要有這個。** 立卡當天只比名字的最後一段（``Any``／``cast`` 這兩個字面），
    協調席實測戳出一個洞：``from typing import Any as X`` 之後寫 ``def f(x: X)``，
    第②層 hits=0，第①層也不響（mypy 嚴格模式那一包不含 disallow_any_explicit）
    ——改個名字就整條繞過去。所以判準改成先解析這份檔的 import 綁定，再比名字。

    **解析本身住在 :mod:`governance.names`**（issue #47 抽出來的共用零件）：同一族的洞
    style-guard 的 print 那一條與 uv-single-entrypoint 的 sys.path 那一條也有，
    三張卡走同一份解析，哪一種寫法追不到就是那一份的事，不是三支程式各自的事。
    這裡留下的是「``Any``／``cast`` 這件事怎麼算」的那一層。
    """

    any_names: frozenset[str]
    """在這份檔裡等於 ``Any`` 的每一個名字（含改名 import 進來的與賦值做出來的別名）。"""

    cast_names: frozenset[str]
    """在這份檔裡等於 ``cast`` 的每一個名字。"""

    star_lines: tuple[tuple[int, str], ...]
    """``from <typing 那一族> import *`` 出現在哪幾行：(行號, 模組名)。"""


def _bindings(tree: ast.Module) -> Bindings:
    """解析這份檔的 import 綁定（解析走 :func:`governance.names.resolve`）。

    收進來的名字判準刻意寬鬆：**回指的那一格叫 ``Any``（或 ``cast``）就算，不管出自哪個模組**
    （:meth:`governance.names.Names.local_names_called`）。``from typing import Any as X``、
    ``from typing_extensions import Any as X``、``MyAny = Any``、``MyAny = t.Any``
    全部認得出來；屬性寫法（``typing.Any``／``t.Any``）由 :func:`_named` 直接認最後一段。

    ``from typing import *`` 那一種看不見綁定，只記行號，由 :func:`_star_hits` 判違規；
    別的模組的星號 import 不歸這張卡管，所以在這裡就先篩掉。
    """
    resolved = names.resolve(tree, ASSUMED_NAMES)
    stars = tuple(
        (star.lineno, star.module) for star in resolved.stars if star.module in TYPING_MODULES
    )
    return Bindings(
        resolved.local_names_called(ANY_NAME),
        resolved.local_names_called(CAST_NAME),
        stars,
    )


def _named(node: ast.AST, bound: frozenset[str], attr: str) -> bool:
    """這個節點是不是「那個名字」。

    裸名字比這份檔的綁定表（所以改名 import 與賦值做出來的別名都算）；屬性寫法只比
    最後一段（``typing.Any``／``t.Any``／``te.Any`` 一次全收，不必先知道模組叫什麼）。
    """
    if isinstance(node, ast.Name):
        return node.id in bound
    if isinstance(node, ast.Attribute):
        return node.attr == attr
    return False


def _is_any(node: ast.AST, bindings: Bindings) -> bool:
    """這個節點是不是 ``Any``。"""
    return _named(node, bindings.any_names, ANY_NAME)


def _is_cast(func: ast.expr, bindings: Bindings) -> bool:
    """這個呼叫對象是不是 ``cast``。判準跟 :func:`_is_any` 對稱。"""
    return _named(func, bindings.cast_names, CAST_NAME)


def _string_names_any(text: str, bindings: Bindings) -> bool:
    """字串形式的標註（``"dict[str, Any]"``）裡有沒有 ``Any``。整詞比對。"""
    return any(word in bindings.any_names for word in WORD_RE.findall(text))


def _has_any(expr: ast.expr, bindings: Bindings) -> bool:
    """這一段運算式裡有沒有 ``Any``（巢狀的、以及字串形式的標註都算）。"""
    for node in ast.walk(expr):
        if _is_any(node, bindings):
            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _string_names_any(node.value, bindings)
        ):
            return True
    return False


def _signature_args(args: ast.arguments) -> list[ast.arg]:
    """一個簽章裡的每一個參數（含 ``*args``／``**kwargs``）。"""
    out = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    for extra in (args.vararg, args.kwarg):
        if extra is not None:
            out.append(extra)
    return out


def _annotations(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    """一份檔裡每一個標註位置：(位置的人話, 那一段運算式)。"""
    for node in ast.walk(tree):
        if isinstance(node, FUNCTION_NODES):
            if node.returns is not None:
                yield f"函式 {node.name}() 的回傳標註", node.returns
            for arg in _signature_args(node.args):
                if arg.annotation is not None:
                    yield f"函式 {node.name}() 的參數 {arg.arg} 的標註", arg.annotation
        elif isinstance(node, ast.AnnAssign):
            yield f"{ast.unparse(node.target)} 的變數標註", node.annotation
        elif isinstance(node, ast.TypeAlias):
            yield f"型別別名 {ast.unparse(node.name)}", node.value


def _scoped_annotations(tree: ast.Module) -> list[tuple[str, str, ast.expr]]:
    """每一個標註位置落在哪個函式：(函式全名, 位置的人話, 運算式)。

    函式自己的參數與回傳標註算那個函式；變數標註與型別別名算包住它的那一層（類別、函式或
    模組層 MODULE_SCOPE）。類別與巢狀函式用點連起來。
    """
    found: list[tuple[str, str, ast.expr]] = []

    def walk(node: ast.AST, chain: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (*FUNCTION_NODES, ast.ClassDef)):
                inner = (*chain, child.name)
                if isinstance(child, FUNCTION_NODES):
                    scope = ".".join(inner)
                    if child.returns is not None:
                        found.append((scope, f"函式 {child.name}() 的回傳標註", child.returns))
                    found.extend(
                        (scope, f"函式 {child.name}() 的參數 {arg.arg} 的標註", arg.annotation)
                        for arg in _signature_args(child.args)
                        if arg.annotation is not None
                    )
                walk(child, inner)
                continue
            scope = ".".join(chain) or MODULE_SCOPE
            if isinstance(child, ast.AnnAssign):
                found.append((scope, f"{ast.unparse(child.target)} 的變數標註", child.annotation))
            elif isinstance(child, ast.TypeAlias):
                found.append((scope, f"型別別名 {ast.unparse(child.name)}", child.value))
            walk(child, chain)

    walk(tree, ())
    return found


def _by_design_any_hits(
    tree: ast.Module, rel: str, bindings: Bindings, pinned: dict[str, int], card_rel: str
) -> list[str]:
    """卡頂層 ``[[by_design]]`` 准許的檔：只准登記的函式在標註位置寫 Any，處數要剛好對上。"""
    bad: list[str] = []
    counted: dict[str, int] = {}
    for scope, where, annotation in _scoped_annotations(tree):
        if not _has_any(annotation, bindings):
            continue
        counted[scope] = counted.get(scope, 0) + 1
        if scope not in pinned:
            bad.append(
                f"{rel}:{annotation.lineno} {where}（在 {scope} 裡）出現 {ANY_NAME}，但卡 {card_rel} 頂層的"
                f" [[by_design]] 只准許這支檔的 {sorted(pinned)} 這幾個函式——准許寫死到函式，"
                f"同一支檔裡新寫的 {ANY_NAME} 不會跟著被准許；寫得出具體型別就寫，真的是動態資料就連卡一起改"
            )
    for scope, want in sorted(pinned.items()):
        got = counted.get(scope, 0)
        if got != want:
            bad.append(
                f"{rel} 的 {scope} 有 {got} 個標註位置出現 {ANY_NAME}，卡 {card_rel} 頂層的 [[by_design]] 登記 {want} 個"
                "——資料寫死處數，多一處、少一處都要連卡一起改（對不上就是沒人回頭看的清單）"
            )
    return bad


def _any_count(tree: ast.Module, bindings: Bindings) -> int:
    """這份檔裡有幾個標註位置出現 ``Any``（放行清單那幾個檔用這個數字報告）。"""
    return sum(1 for _, annotation in _annotations(tree) if _has_any(annotation, bindings))


def _star_hits(bindings: Bindings, rel: str) -> list[str]:
    """``from typing import *``：看不見綁定就不准。"""
    return [
        f"{rel}:{lineno} `from {module} import {STAR_IMPORT}` 把一整包名字倒進這個檔"
        f"——{ANY_NAME} 與 {CAST_NAME} 有沒有被綁進來、綁成什麼名字，靜態上看不出來，"
        "第②層在這個檔就量不到東西了。看不見綁定就不准：要用哪個名字就逐個 import 那個名字"
        for lineno, module in bindings.star_lines
    ]


def _any_hits(tree: ast.Module, rel: str, bindings: Bindings) -> list[str]:
    return [
        f"{rel}:{annotation.lineno} {where} 出現 {ANY_NAME}"
        f"（`{ast.unparse(annotation)}`）——{ANY_NAME} 不是一個型別，是「這裡不要檢查」："
        f"標成 {ANY_NAME} 的值之後怎麼用都不會紅，型別檢查在那一格整個讓開。"
        f"寫得出具體型別就寫（連 object 都比 {ANY_NAME} 強，它什麼都不能做但還是型別安全的）；"
        f"真的是讀進來的動態資料，就在卡 {CARD_ID} 頂層的 [[by_design]] 寫死哪幾個函式各准幾處；"
        f"暫時的才進 [[settings.{ALLOW_KEY}]] 具名放行那個檔，寫理由與到期日。改名 import（`from typing import {ANY_NAME} as 別的名字`）不是繞法，"
        "這一條解析過這份檔的 import 綁定"
        for where, annotation in _annotations(tree)
        if _has_any(annotation, bindings)
    ]


def _cast_hits(tree: ast.Module, rel: str, bindings: Bindings) -> list[str]:
    bad: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_cast(node.func, bindings):
            continue
        if node.args and _has_any(node.args[0], bindings):
            bad.append(
                f"{rel}:{node.lineno} {CAST_NAME}({ANY_NAME}, …) 把型別檢查繞過去"
                f"——{CAST_NAME} 是對檢查器說「相信我，這個值是這個型別」，"
                f"轉成 {ANY_NAME} 就是「相信我，它什麼都是」：那不是標註，"
                "是把那個名字之後的每一次使用都放生。這一條沒有放行的寫法，"
                "要嘛轉成具體型別、要嘛用 isinstance 真的收窄"
            )
    return bad


def _ignore_hits(text: str, rel: str, *, forbid_all: bool) -> list[str]:
    bad: list[str] = []
    for lineno, comment in sorted(_comments(text, rel).items()):
        if not IGNORE_MARKER_RE.search(comment):
            continue
        if forbid_all:
            bad.append(
                f"{rel}:{lineno} 型別存根檔出現抑制型別檢查的註解"
                "——存根是我們自己寫的型別宣告，沒有一個錯誤可以合理地從宣告裡壓掉；"
                "帶不帶錯誤碼都一樣，要壓就代表存根寫錯了"
            )
            continue
        if IGNORE_CODE_RE.search(comment):
            continue
        bad.append(
            f"{rel}:{lineno} 抑制型別檢查的註解沒帶錯誤碼"
            "——裸的抑制不是「放過這一個錯誤」，是把那一行的型別檢查整個關掉："
            "明天那一行改成別的寫法，新長出來的錯誤也一起被壓住，而且沒有人會知道。"
            "方括號裡寫明是哪一種錯（檢查器的訊息尾巴就印著那個碼），就只放過那一種。"
            "這一行的理由與到期日由規矩卡 exemptions-need-expiry 守，這裡只守錯誤碼那一格"
        )
    return bad


# ── 主流程 ──────────────────────────────────────────────────────────────────


def _note_allowed(counts: dict[str, int], allowed: list[str]) -> None:
    """放行清單這一跑的實況：哪個檔放過幾處，以及哪幾筆今天沒有對象。"""
    live = sorted(f"{rel}（{count} 處）" for rel, count in counts.items() if count)
    if live:
        note(f"第②層的 {ANY_NAME} 放行清單這一跑放過 {live}——清單長大這件事要看得見")
    stale = sorted(set(allowed) - {rel for rel, count in counts.items() if count})
    if stale:
        note(f"卡上這幾筆放行這一跑沒有對象，可能該從卡上刪掉：{stale}")


def check(scan_root: Path, files: list[Path]) -> list[str]:
    settings, designed, card_rel = _card(scan_root, files)
    suffixes = setting_strings(settings, "scan_suffixes")
    picked = _scanned_sources(
        scan_root, files, suffixes, setting_strings(settings, "scan_exempt_prefixes")
    )
    if not picked:
        raise ToolBroken(
            f"{scan_root} 底下一支要判的 {suffixes} 程式來源都沒有"
            "（扣掉卡上登記的前綴之後是空集合）"
            "——這一跑沒讀到任何程式，「沒問題」這句話不算數"
        )

    # 第①層先跑：mypy 缺席、崩掉、或設定檔不在的時候要回 2，不准被第②層抓到的違規
    # 蓋成 1（回 1 讀起來是「量過了，有問題」，那是說謊）。
    bad = _mypy_hits(scan_root, settings, picked)

    allowed = _allow_paths(settings)
    counts: dict[str, int] = {rel: 0 for rel in allowed}
    present = {path.relative_to(scan_root).as_posix() for path in picked if path.is_file()}
    bad += [
        f"卡 {card_rel} 頂層的 [[by_design]] 准許 {rel} 的 {ANY_NAME}，但這棵樹的掃描面裡沒有這支檔"
        "——資料要跟樹對得上；檔拿掉或搬家了就把那一筆一起改"
        for rel in sorted(designed)
        if rel not in present
    ]
    for path in picked:
        rel = path.relative_to(scan_root).as_posix()
        if not path.is_file():
            # 版控認得、檔案系統上不在（剛被刪掉還沒 commit）。不猜內容，跳過。
            continue
        text = _read_text(path, rel)
        tree = _parse(text, rel)
        bindings = _bindings(tree)
        if rel in designed:
            bad += _by_design_any_hits(tree, rel, bindings, designed[rel], card_rel)
        elif rel in counts:
            counts[rel] = _any_count(tree, bindings)
        else:
            bad += _any_hits(tree, rel, bindings)
        # 星號 import 與 cast 那兩條不吃放行：放行只放過「標註位置出現 Any」那一條。
        bad += _star_hits(bindings, rel)
        bad += _cast_hits(tree, rel, bindings)
        bad += _ignore_hits(
            text,
            rel,
            forbid_all=path.suffix == setting_text(settings, "stub_suffix"),
        )

    _note_allowed(counts, allowed)
    return sorted(bad)


if __name__ == "__main__":
    sys.exit(
        run(
            check,
            description="型別警衛：型別對不上就紅、公開函式一律要有標註、逃生門一律紅",
            targets=targets,
        )
    )
