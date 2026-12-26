#!/usr/bin/env python3
"""新家的 import 只准往下流：下層不准 import 上層、不准成環、只有最底一層准碰機器設定。

掃描面是卡上登記的套件根（今天是 ``src/aosr/``）底下每一支 ``.py``，加上所有規矩卡
（層次表住在卡上，這支檢查要打開每一張卡去找自己那一張）。真的用 :mod:`ast` 解析，
走全樹——**函式裡的延遲 import 一樣算**，那是繞開分層最省事的一種寫法。

**① 每一支 .py 都要對得回層次表裡的一個模組**

模組＝套件根底下的第一段：住在 ``physics`` 那個目錄裡的檔算 ``physics``，直接放在套件根
底下的 ``src/aosr/runtime.py`` 算 ``runtime``。套件自己的 ``__init__.py`` 是門面，不屬於
任何一組，它站在最上面：它可以 import 每一層，任何一層 import 它就是往上。
沒登記在層次表裡的模組一律紅——一支沒有層的檔，這張卡的另外兩條就無從判起。

**② 下層不准 import 上層**

同一組之間互相 import 不算逆向（那是同一層的事），往下引當然可以，只有往上引是違規。
判的是子套件這一級，不是檔這一級（模組內部兩支檔互相引，這一條看不到，理由寫在卡面）。

相對 import 的點數爬出套件根（套件根底下第二層的一支檔裡寫 ``from ...physics import y``）
一律紅，判在 :func:`_escapes_root`：那是**靜態看得一清二楚**的一條往上邊，只是解析器
上一版把它跟「引到套件外面」混為一談、靜默丟掉（找碴席實測 B1，同一條邊寫成三個點就回 0）。

**③ 不准成環**

模組之間的依賴圖不准有環。第②條已經把跨層的環擋掉一半（環一定含一條往上的邊），
這一條真正多咬到的是**同一組裡面**繞回自己的環——那種環第②條放行，但它一樣是
「誰先載入誰」說不清楚的形狀。

**④ 只有最底那一個模組准碰機器設定**

卡上登記 ``machine_module``（今天是 ``runtime``）與 ``machine_origins``（JAX 那幾個會改
全域行為的入口，加上 ``os.environ``／``os.putenv``／``os.unsetenv``）。判準不是比字面，
是問「這個運算式回指哪一個 ``(模組, 名字)``」（共用零件 :mod:`governance.names`），
再把出處接成點號串做前綴比對：``from jax import config`` 之後的 ``config.update(...)``、
``import jax.config as c`` 之後的 ``c.update(...)``、``from os import environ`` 之後的
``environ[...] = ...``，三種都咬。另外咬字串字面值：以卡上 ``machine_env_prefixes``
（``JAX_``／``XLA_``）開頭的環境變數名出現在別的模組裡就紅——名字準備好交給別人去設
（回傳一個 dict、塞進子程序的 ``env=``）繞得過前一格，而名字本身看得見。

**⑤ 只有最底那一個模組准動態取模組**

卡上登記 ``dynamic_import_origins``（``importlib.import_module``、``importlib.__import__``、
``builtins.__import__`` 含裸寫的 ``__import__``、``sys.modules``）。判準跟④同一套
（名字解析＋前綴比對，別名照咬），紅的理由不一樣：動態取模組的目標是執行期才算出來的
字串，靜態上看不出它引到哪一層，前三條全部繞得過去（找碴席實測 B2／B3／B4）。
上一版把這一族寫成「已知的洞」，這一版改成**禁**——新家不需要它。

**⑥ 四塊模組的跨界線只准落在登記過的三類裡**（#2207）

上面五條看的是資料夾一級，方向合法就放行。這一條改看「哪支檔拿哪支檔」：卡上 ``boundary_directions``
列的那幾個方向（網頁拿物理、梯度與搜尋拿報表），每一條線都要對得回下面其中一類，對不回就紅：

* ``[[settings.allow]]``——放錯資料夾的共用資料，有到期日；**檢查日等於或晚於到期日當天就紅**
  （共用的到期檢查是隔天才紅，這一條刻意早一天，見 :func:`_expiry_hits`）。
* 卡頂層 ``[[by_design]]``——凍結線。一桶一組「來源包 → 目的檔」，逐筆寫 ``原讀者=承接檔``：拆檔可以
  多列幾個承接檔，沒登記的讀者、換人、跨資料夾、已經沒有的線還留著登記，都紅。真的 git 工作樹上另外拿
  範圍起點那張卡比一次：原讀者只准少不准多，所以改自己的表放行自己也會紅（:func:`_ratchet_hits`）。
* ``calculation_targets``——合法的計算層下行，``來源包 -> 目的檔`` 一條一行。

**⑦ 第一道硬門：直解的新檔追到底不准碰到舊替身**

新檔、入口、分組、可以直接接的舊檔都具名住在卡上（``direct_*``）。從每一支真的在樹上的新檔、以及接到
新檔的舊檔出發，順著 import（函式內、只給型別用的、父套件、轉手的檔都算）與啟動字串往下追；碰到替身檔、
還沒抽乾淨的混合檔、替身符號、資源檔名或舊路由就紅。幾何／材料／求解那一塊另外禁報表、評分、搜尋與網頁，
也不准用上面三類的任何一條；``gradient`` 裡面的評分、找法、工作三組也守單向。

**⑧ 第二道硬門：04 的物理閉包不准碰到任何直解新檔**

從卡上 ``identity_entries`` 往下追，口徑跟 ``aosr.reporting.import_closure`` 一樣（含父套件）。交集一定要空，
不然加一支新檔就會換掉 04 的物理身分，存下的舊結果全部要重算。

樹上還沒有任何新檔時，⑦ 沒有東西可判：這種「空」只在卡上 ``direct_empty_stages`` 列的階段合法，
而且每一跑都會印出來；過了那個階段，``direct_required_modules`` 少一支就紅。

血債：``core-layer-imports-orchestration-layer``（核心層反過來 import 編排層）與
``import-time-global-flip-poisons-suite``（模組載入時偷改全域設定污染整套測試）。
第三筆 ``same-concern-many-implementations-no-owner`` 只記關聯，理由在卡上。

**沒量到東西就回 2**

讀不到卡的 ``[settings]``、``[settings]`` 形狀壞掉（層次表把同一個模組登記兩層、
``machine_module`` 不在最底那一組、同一條線登記在兩類、名單是空的卻沒寫進 ``declared_empty``）、
套件根底下一支 ``.py`` 都沒有、04 的入口不在樹上、某支 ``.py`` 剖不開，
一律 raise :class:`ToolBroken`。這一跑沒量到東西，「沒問題」這句話就不算數。
"""
from __future__ import annotations

import ast
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from governance import git_range, names
from governance.exit_codes import ToolBroken, note, run
from governance.loader import (
    BY_DESIGN_FIELD,
    RULES_DIR,
    by_design_entries,
    exemption_problems,
    setting_strings,
    setting_tables,
    setting_text,
)

# 這張卡的 id。層次表只從「id 是這個」的那張卡讀。為什麼靠 id 認卡而不靠 check 欄：
# 必紅樣本是一棵棵獨立的迷你掃描根，每棵樹裡都得放一張卡（層次表在卡上），而樣本樹裡
# 沒有 governance/checks/ 底下那支程式——寫了 check 欄，refs-and-links-resolve 會把它
# 當引用去解析。（跟 style-guard 同一個做法。）
CARD_ID = "layers-import-downward-only"

PYTHON_SUFFIX = ".py"
CARD_SUFFIX = ".toml"
INIT_NAME = "__init__.py"

# 卡上 [settings] 的形狀。打錯字的層次表等於沒有層次表，所以多一個鍵、少一個鍵、
# 型別不對，一律回 2。
TEXT_KEYS = ("package_root", "package_name", "machine_module", "scheme_module", "direct_stage", "direct_role_package")
LIST_KEYS = (
    "machine_origins", "machine_env_prefixes", "dynamic_import_origins", "direct_stages", "direct_empty_stages",
)
LAYERS_KEY = "layers"
ALLOW_KEY = "allow"
DECLARED_EMPTY_KEY = "declared_empty"

# 直解名冊的分組：每一支新檔剛好屬於一組；接到新檔的舊檔也要先分好組。
CORE, SCORE, STRATEGY, WORK, TYPES, OUTER = "core", "score", "strategy", "work", "types", "outer"
ROLE_KEYS = {
    CORE: "direct_core_modules",
    SCORE: "direct_score_modules",
    STRATEGY: "direct_strategy_modules",
    WORK: "direct_work_modules",
    TYPES: "direct_type_modules",
    OUTER: "direct_outer_modules",
}
ROLE_WORDS = {
    CORE: "幾何／材料／求解", SCORE: "3.1 評分", STRATEGY: "3.2 找法",
    WORK: "3.3 工作與保存", TYPES: "共用純型別", OUTER: "網頁與外層",
}
# 這幾張名單准是空的，但空了一定要在 declared_empty 明講：漏寫一格跟「真的沒有」在卡上看得出差別。
MAY_BE_EMPTY_KEYS = (
    "boundary_directions", "calculation_targets", "scheme_borrowers", "scheme_borrow_symbols",
    "direct_new_modules", "direct_shared_modules", "direct_core_prefixes", "direct_name_prefixes",
    "direct_required_modules", "direct_entries", "direct_reachable_old",
    "direct_solver_public", "direct_solver_internal", *ROLE_KEYS.values(),
    "core_forbidden", "strategy_forbidden", "forbidden_paths",
    "surrogate_modules", "surrogate_mixed", "surrogate_symbols", "surrogate_resources", "surrogate_strings",
    "identity_entries",
)
SETTINGS_KEYS = (*TEXT_KEYS, *LIST_KEYS, *MAY_BE_EMPTY_KEYS, LAYERS_KEY, ALLOW_KEY, DECLARED_EMPTY_KEY)
ALLOW_FIELDS = ("sources", "target", "reason", "ticket", "expires")
BY_DESIGN_KEYS = {"source": "text", "target": "text", "readers": "texts"}
TICKET_SHAPE = re.compile(r"^#[1-9]\d*$")

DOT = "."
ARROW = " -> "
EQUALS = "="
# 整支模組被拿走（``import a.b``、``from a import b``）時記的符號：看不出它後來用了裡面哪一個名字。
WHOLE_MODULE = "<整支>"


# ── 卡上的層次表 ────────────────────────────────────────────────────────────


def _read_text(path: Path, rel: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolBroken(f"讀不到 {rel}：{exc}") from exc


def _card_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：所有規矩卡（層次表住在其中一張上）。"""
    return sorted(f for f in files if f.parent == scan_root / RULES_DIR and f.suffix == CARD_SUFFIX)


def _card(scan_root: Path, files: list[Path]) -> tuple[dict[str, object], Gates, str]:
    """從掃描根自己的 ``governance/rules/`` 讀這張卡：``[settings]``、四塊邊界的登記、卡的路徑。

    找不到、找到多張、或形狀不對，一律 raise ToolBroken——沒有尺就不出結論。
    """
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
            "——層次表只寫在卡上，讀不到這一跑就不算數"
        )
    rel, data = mine[0]
    settings = data.get("settings")
    if not isinstance(settings, dict):
        raise ToolBroken(f"{rel} 沒有 [settings] 表（層次表、套件根與機器設定名單都寫在那裡）")
    _assert_settings(settings, rel)
    return settings, _gates(data, settings, rel), rel


def _text_problems(settings: dict[str, object]) -> list[str]:
    bad: list[str] = []
    for key in TEXT_KEYS:
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}")
        elif not isinstance(value, str) or not value.strip():
            bad.append(f"{key} 必須是非空字串，實際是 {value!r}")
    root = settings.get("package_root")
    if isinstance(root, str) and root.strip():
        parts = root.strip("/").split("/")
        if root.startswith("/") or ".." in parts or "." in parts:
            bad.append(f"package_root={root!r} 必須是掃描根底下的相對路徑，不准往外指")
    return bad


def _list_problems(settings: dict[str, object]) -> list[str]:
    bad: list[str] = []
    for key in LIST_KEYS:
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}")
        elif not isinstance(value, list) or not all(isinstance(s, str) and s.strip() for s in value):
            bad.append(f"{key} 必須是字串 list，實際是 {value!r}")
        elif not value:
            bad.append(f"{key} 不准是空 list——空的名單等於那一條沒在管")
    return bad


def _open_list_problems(settings: dict[str, object]) -> list[str]:
    """准是空的那幾張名單：鍵一定要在、不准重複，空了要寫進 ``declared_empty``（多寫少寫都不行）。"""
    bad: list[str] = []
    empty: set[str] = set()
    for key in (*MAY_BE_EMPTY_KEYS, DECLARED_EMPTY_KEY):
        value = settings.get(key)
        if key not in settings:
            bad.append(f"缺 {key}（沒有東西也要明寫 []，並把鍵名列進 {DECLARED_EMPTY_KEY}）")
        elif not isinstance(value, list) or not all(isinstance(s, str) and s.strip() for s in value):
            bad.append(f"{key} 必須是字串 list，實際是 {value!r}")
        elif len(set(value)) != len(value):
            bad.append(f"{key} 裡有重複的一項：{sorted({s for s in value if value.count(s) > 1})}")
        elif not value:
            empty.add(key)
    allow = settings.get(ALLOW_KEY)
    if ALLOW_KEY not in settings:
        bad.append(f"缺 {ALLOW_KEY}（沒有共用資料也要明寫 []，並列進 {DECLARED_EMPTY_KEY}）")
    elif not isinstance(allow, list) or not all(isinstance(entry, dict) for entry in allow):
        bad.append(f"{ALLOW_KEY} 必須是 [[settings.{ALLOW_KEY}]] 表陣列，實際是 {allow!r}")
    elif not allow:
        empty.add(ALLOW_KEY)
    if not bad:
        declared = set(setting_strings(settings, DECLARED_EMPTY_KEY))
        empty.discard(DECLARED_EMPTY_KEY)
        if declared != empty:
            bad.append(
                f"{DECLARED_EMPTY_KEY} 跟實際空著的名單對不上：空著沒講 {sorted(empty - declared)}，"
                f"講了卻不是空的 {sorted(declared - empty)}——空的名單等於那一條沒在管，一定要有人明講"
            )
    return bad


def _layer_problems(settings: dict[str, object]) -> list[str]:
    """層次表的形狀：非空的組、每組非空、模組名不准重複出現在兩組。"""
    layers = settings.get(LAYERS_KEY)
    if LAYERS_KEY not in settings:
        return [f"缺 {LAYERS_KEY}（層次表，由下往上一層一組）"]
    if not isinstance(layers, list) or not layers:
        return [f"{LAYERS_KEY} 必須是非空的組清單，實際是 {layers!r}"]
    bad: list[str] = []
    seen: dict[str, int] = {}
    for index, group in enumerate(layers):
        where = f"{LAYERS_KEY} 第 {index + 1} 組"
        if not isinstance(group, list) or not group:
            bad.append(f"{where} 必須是非空的字串 list，實際是 {group!r}")
            continue
        for module in group:
            if not isinstance(module, str) or not module.strip():
                bad.append(f"{where} 裡有一項不是非空字串（{module!r}）")
            elif module in seen:
                bad.append(
                    f"模組 {module!r} 同時登記在第 {seen[module] + 1} 組與第 {index + 1} 組"
                    "——一個模組只准有一層，兩層等於沒有層"
                )
            else:
                seen[module] = index
    machine = settings.get("machine_module")
    if isinstance(machine, str) and machine.strip() and not bad:
        if machine not in seen:
            bad.append(f"machine_module={machine!r} 沒有登記在層次表裡")
        elif seen[machine] != 0:
            bad.append(
                f"machine_module={machine!r} 登記在第 {seen[machine] + 1} 組，不是最底那一組"
                "——唯一准碰機器設定的那一層必須是最底層，不然它上面那些層就沒有人擋得住"
            )
    return bad


def _assert_settings(settings: dict[str, object], rel: str) -> None:
    """[settings] 的形狀。任何一格不對就 raise ToolBroken——尺壞掉的時候不出結論。"""
    bad: list[str] = []
    extra = sorted(k for k in settings if k not in SETTINGS_KEYS)
    if extra:
        bad.append(f"多了不認識的鍵 {extra}，只認 {list(SETTINGS_KEYS)}")
    bad += _text_problems(settings)
    bad += _list_problems(settings)
    bad += _open_list_problems(settings)
    bad += _layer_problems(settings)
    if bad:
        raise ToolBroken(f"{rel} 的 [settings] 形狀不對：" + "；".join(bad))


def _layer_index(settings: dict[str, object]) -> dict[str, int]:
    """模組名 -> 它在第幾層（由下往上，最底是 0）。形狀已經由 :func:`_assert_settings` 驗過。"""
    out: dict[str, int] = {}
    raw = settings.get(LAYERS_KEY)
    groups = raw if isinstance(raw, list) else []
    for index, group in enumerate(groups):
        for module in setting_strings({"g": group}, "g"):
            out[module] = index
    return out


# ── 四塊邊界的登記（⑥⑦⑧）────────────────────────────────────────────────


@dataclass(frozen=True)
class Bucket:
    """一桶凍結線：來源包 → 目的檔，``readers`` 是 ``(原讀者, 承接檔)``。"""

    source: str
    target: str
    readers: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Gates:
    """卡上四塊邊界的登記，讀成比對用的形狀。形狀與互斥已經驗過。"""

    package: str
    directions: frozenset[tuple[str, str]]
    allow: Mapping[tuple[str, str], date]
    buckets: tuple[Bucket, ...]
    calculation: frozenset[tuple[str, str]]
    roles: Mapping[str, str]
    lists: Mapping[str, frozenset[str]]
    mixed: Mapping[str, frozenset[str]]
    forbidden_paths: tuple[tuple[str, str], ...]
    core_prefixes: tuple[str, ...]
    scheme: str
    role_package: str
    stage: str
    stage_may_be_empty: bool

    def is_new(self, module: str) -> bool:
        return module in self.lists["direct_new_modules"] or module.startswith(self.core_prefixes)

    def role(self, module: str) -> str:
        return self.roles.get(module, CORE if module.startswith(self.core_prefixes) else "")

    def top(self, module: str) -> str:
        """完整模組名 → 套件根底下第一段（``aosr.gui.app`` → ``gui``）。"""
        parts = module.split(DOT)
        return parts[1] if len(parts) > 1 else ""

    def named(self) -> set[str]:
        """卡上具名的每一支模組：檔不在樹上時，``from 包 import 名字`` 仍認得出它講的是模組。"""
        found = {module for values in self.lists.values() for module in values}
        found |= {target for _, target in (*self.allow, *self.calculation)} | {b.target for b in self.buckets}
        return {name for name in (*found, *self.mixed, *self.roles) if name.startswith(self.package + DOT)}


def _pair(text: str, mark: str, where: str) -> tuple[str, str]:
    """``左<記號>右`` 拆成兩半；形狀不對就 raise ToolBroken。"""
    left, found, right = text.partition(mark)
    if not found or not left.strip() or not right.strip() or mark.strip() in right or left + mark + right != text:
        raise ToolBroken(f"{where} 裡的 {text!r} 看不懂，要寫成「甲{mark}乙」")
    if left != left.strip() or right != right.strip():
        raise ToolBroken(f"{where} 裡的 {text!r} 前後多了空白")
    return left, right


def _allow_table(settings: dict[str, object], rel: str) -> dict[tuple[str, str], date]:
    """``[[settings.allow]]``：每筆剛好五格。回傳（來源包, 目的檔）→ 到期日。"""
    out: dict[tuple[str, str], date] = {}
    for index, entry in enumerate(setting_tables(settings, ALLOW_KEY)):
        where = f"{rel} 的 [[settings.{ALLOW_KEY}]] 第 {index + 1} 條"
        bad = exemption_problems(entry, where)
        if set(entry) != set(ALLOW_FIELDS):
            bad.append(f"{where} 要剛好 {list(ALLOW_FIELDS)} 五格，實際是 {sorted(entry)}")
        if bad:
            raise ToolBroken("；".join(bad))
        if not TICKET_SHAPE.match(setting_text(entry, "ticket")):
            raise ToolBroken(f"{where} 的 ticket={entry['ticket']!r} 不是 #票號——沒有票就沒有人負責搬走")
        sources = setting_strings(entry, "sources")
        if not sources or not all(source.strip() for source in sources):
            raise ToolBroken(f"{where} 的 sources 必須是非空的來源包清單")
        for source in sources:
            key = (source, setting_text(entry, "target"))
            if key in out:
                raise ToolBroken(f"{where} 的 {source}{ARROW}{key[1]} 登記了兩次")
            out[key] = date.fromisoformat(setting_text(entry, "expires").strip())
    return out


def _bucket_table(data: Mapping[str, object], rel: str) -> tuple[Bucket, ...]:
    """卡頂層 ``[[by_design]]``：凍結線。同一桶登記兩次、同一對讀者寫兩次都算卡壞。"""
    out: list[Bucket] = []
    for index, entry in enumerate(by_design_entries(data, BY_DESIGN_KEYS, rel)):
        where = f"{rel} 的 [[{BY_DESIGN_FIELD}]] 第 {index + 1} 條"
        readers = tuple(_pair(text, EQUALS, where) for text in setting_strings(entry, "readers"))
        if len(set(readers)) != len(readers):
            raise ToolBroken(f"{where} 的 readers 有重複的一筆")
        bucket = Bucket(setting_text(entry, "source"), setting_text(entry, "target"), readers)
        if any((bucket.source, bucket.target) == (other.source, other.target) for other in out):
            raise ToolBroken(f"{where} 的 {bucket.source}{ARROW}{bucket.target} 登記了兩次")
        out.append(bucket)
    return tuple(out)


def _class_problems(gates: Gates) -> list[str]:
    """三類不准互搶同一條線，而且只准登記卡上列管的方向。"""
    frozen = {(bucket.source, bucket.target) for bucket in gates.buckets}
    groups = (("共用資料", set(gates.allow)), ("凍結線", frozen), ("計算目的", set(gates.calculation)))
    bad: list[str] = []
    seen: dict[tuple[str, str], str] = {}
    for word, pairs in groups:
        for source, target in sorted(pairs):
            shown = f"{source}{ARROW}{target}"
            if (source, target) in seen:
                bad.append(f"{shown} 同時登記成{seen[source, target]}與{word}——一條線只准有一種說法")
            seen[source, target] = word
            if not target.startswith(gates.package + DOT) or (source, gates.top(target)) not in gates.directions:
                bad.append(f"{shown} 不在 boundary_directions 列管的方向裡（目的要寫完整模組名）")
    return bad


def _role_problems(gates: Gates) -> list[str]:
    """名冊自己的一致性：新檔剛好一組、各張子名單都指得回名冊、新檔與替身檔不重疊。"""
    lists = gates.lists
    new, core = lists["direct_new_modules"], lists[ROLE_KEYS[CORE]]
    solvers = lists["direct_solver_public"] | lists["direct_solver_internal"]
    old = lists["surrogate_modules"]
    rules: tuple[tuple[str, Iterable[str]], ...] = (
        ("新檔沒有分組", (m for m in new if not gates.role(m))),
        ("求解那一塊只收新檔", core - new),
        ("共用新件要先登記成新檔", lists["direct_shared_modules"] - new),
        ("求解入口與內部檔要登記在求解那一塊", solvers - core),
        ("同時是公開入口又是內部檔", lists["direct_solver_public"] & lists["direct_solver_internal"]),
        ("准借方案的要是工作那一組的新檔", lists["scheme_borrowers"] - (new & lists[ROLE_KEYS[WORK]])),
        ("必到名單要是新檔", (m for m in lists["direct_required_modules"] if not gates.is_new(m))),
        ("入口沒有分組", (m for m in lists["direct_entries"] if not gates.role(m))),
        ("可以直接接的舊檔不准是新檔或替身檔",
         (m for m in lists["direct_reachable_old"] if gates.is_new(m) or m in old)),
        ("替身檔不准同時是新檔或有分組", (m for m in old if gates.is_new(m) or gates.role(m))),
        ("混合檔不准登記成新檔", (m for m in gates.mixed if gates.is_new(m))),
        ("替身整檔與混合檔重疊", lists["surrogate_modules"] & set(gates.mixed)),
    )
    return [f"{word}：{sorted(set(found))}" for word, found in rules if set(found)]


def _gates(data: Mapping[str, object], settings: dict[str, object], rel: str) -> Gates:
    """把卡讀成 :class:`Gates`。缺欄、看不懂、重複、互斥分類一律 raise ToolBroken（回 2）。"""
    lists = {key: frozenset(setting_strings(settings, key)) for key in MAY_BE_EMPTY_KEYS}
    roles: dict[str, str] = {}
    for role, key in ROLE_KEYS.items():
        for module in sorted(lists[key]):
            if module in roles:
                raise ToolBroken(f"{rel} 把 {module} 同時分到 {ROLE_KEYS[roles[module]]} 與 {key}——一支檔只准一組")
            roles[module] = role
    mixed: defaultdict[str, set[str]] = defaultdict(set)
    for text in sorted(lists["surrogate_mixed"]):
        name, symbol = _pair(text, EQUALS, f"{rel} 的 surrogate_mixed")
        mixed[name].add(symbol)
    stages, empties = setting_strings(settings, "direct_stages"), setting_strings(settings, "direct_empty_stages")
    stage = setting_text(settings, "direct_stage")
    if stage not in stages or set(empties) - set(stages):
        raise ToolBroken(f"{rel} 的 direct_stage={stage!r} 或 direct_empty_stages={empties} 不在 direct_stages={stages} 裡")
    gates = Gates(
        package=setting_text(settings, "package_name"),
        directions=frozenset(_pair(t, ARROW, f"{rel} 的 boundary_directions") for t in lists["boundary_directions"]),
        allow=_allow_table(settings, rel),
        buckets=_bucket_table(data, rel),
        calculation=frozenset(_pair(t, ARROW, f"{rel} 的 calculation_targets") for t in lists["calculation_targets"]),
        roles=roles,
        lists=lists,
        mixed={name: frozenset(symbols) for name, symbols in mixed.items()},
        forbidden_paths=tuple(sorted(_pair(t, ARROW, f"{rel} 的 forbidden_paths") for t in lists["forbidden_paths"])),
        core_prefixes=tuple(sorted(lists["direct_core_prefixes"])),
        scheme=setting_text(settings, "scheme_module"),
        role_package=setting_text(settings, "direct_role_package"),
        stage=stage,
        stage_may_be_empty=stage in empties,
    )
    bad = _class_problems(gates) + _role_problems(gates)
    if bad:
        raise ToolBroken(f"{rel} 的四塊邊界登記互相打架：" + "；".join(bad))
    return gates


# ── 掃描面 ─────────────────────────────────────────────────────────────────


def _package_files(scan_root: Path, files: list[Path], settings: dict[str, object]) -> list[Path]:
    """套件根底下每一支 ``.py``。"""
    prefix = setting_text(settings, "package_root").strip("/") + "/"
    return sorted(
        f
        for f in files
        if f.suffix == PYTHON_SUFFIX and f.relative_to(scan_root).as_posix().startswith(prefix)
    )


def targets(scan_root: Path, files: list[Path]) -> list[Path]:
    """這支檢查真的會讀／會判的檔：所有規矩卡 ＋ 套件根底下每一支 .py。

    ``check()`` 自己也是叫這一支拿掃描面，所以 ``--list-files`` 印出來的清單就是真的
    被掃的那一組，不是第二份會各自漂的宣告。
    """
    settings = _card(scan_root, files)[0]
    return sorted({*_card_files(scan_root, files), *_package_files(scan_root, files, settings)})


def _module_of(rel: str, settings: dict[str, object]) -> str:
    """這支檔屬於哪一個模組。套件自己的 ``__init__.py``（門面）回空字串。"""
    prefix = setting_text(settings, "package_root").strip("/") + "/"
    inside = rel[len(prefix):]
    parts = inside.split("/")
    if len(parts) == 1:
        return "" if parts[0] == INIT_NAME else parts[0].removesuffix(PYTHON_SUFFIX)
    return parts[0]


# ── ①②③ import 的方向 ─────────────────────────────────────────────────────


def _here(rel: str, settings: dict[str, object]) -> list[str]:
    """這支檔所在的那個套件，拆成一段一段（``config`` 目錄裡的檔是 ``["aosr", "config"]``）。"""
    package = setting_text(settings, "package_name")
    prefix = setting_text(settings, "package_root").strip("/") + "/"
    return [package, *rel[len(prefix):].split("/")[:-1]]


def _absolute_module(node: ast.ImportFrom, rel: str, settings: dict[str, object]) -> str:
    """把 ``from . import x``／``from ..physics import y`` 的模組名解析成絕對名。

    相對層級從這支檔所在的套件往上數：``physics`` 那個目錄裡的一支檔，一個點是
    ``aosr.physics``，兩個點是 ``aosr``。往上數超過套件根就回空字串，那一種由
    :func:`_escapes_root` 單獨判成違規——**不是「看不到」，是「不准」**（見那支函式）。
    """
    here = _here(rel, settings)
    up = (node.level or 1) - 1
    base = here[: len(here) - up] if up <= len(here) else []
    if not base:
        return ""
    return DOT.join([*base, node.module]) if node.module else DOT.join(base)


def _escapes_root(node: ast.stmt, rel: str, settings: dict[str, object]) -> bool:
    """這一行相對 import 的點數有沒有爬出套件根。

    套件根底下 ``config`` 那個目錄裡的一支檔寫 ``from ...physics import solver`` 就是這一種：
    兩個點已經是套件根，第三個點爬到套件外面去了。Python 會把它解析回這棵樹裡的
    ``aosr.physics``（套件根再上一層就是模組搜尋路徑），所以它跟寫
    ``from aosr.physics import solver`` 是同一件事——**一條靜態、AST 看得一清二楚的往上邊**。

    上一版把它跟「引到套件外面的第三方套件」混為一談、兩種都靜默丟掉，於是這一條路
    整條繞過分層（找碴席實測 B1：同一條往上邊寫成三個點就回 0）。這一版判紅：
    這種寫法沒有任何正當用途，而它算出來的目標取決於套件被裝在哪裡——
    那正是「同一份程式在兩台機器上行為不同」的來源。
    """
    if not isinstance(node, ast.ImportFrom) or not node.level:
        return False
    return node.level - 1 >= len(_here(rel, settings))


def _imported_modules(
    node: ast.stmt, rel: str, settings: dict[str, object], index: dict[str, int]
) -> Iterator[str]:
    """這一行 import 引到套件裡的哪幾個模組。空字串＝引到套件根自己（門面）。

    ``from aosr import physics`` 引到的是子模組 physics，不是門面——只有 ``import aosr``
    與 ``from aosr import <不是模組的名字>`` 才算引到門面（後者拿的是 ``__init__.py``
    自己定義或轉手出去的東西，那正是門面不准放 re-export 的理由）。
    """
    package = setting_text(settings, "package_name")
    if isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(DOT)
            if parts[0] == package:
                yield parts[1] if len(parts) > 1 else ""
        return
    if not isinstance(node, ast.ImportFrom):
        return
    full = _absolute_module(node, rel, settings) if node.level else (node.module or "")
    parts = full.split(DOT)
    if not full or parts[0] != package:
        return
    if len(parts) > 1:
        yield parts[1]
        return
    wanted = [alias.name for alias in node.names if alias.name != names.STAR_IMPORT]
    if not wanted:
        # ``from aosr import *``：拿到的是門面攤開之後的東西，靜態上看不出是哪幾個。
        yield ""
        return
    for alias_name in wanted:
        yield alias_name if alias_name in index else ""


def _import_hits(
    tree: ast.Module,
    rel: str,
    module: str,
    settings: dict[str, object],
    index: dict[str, int],
) -> tuple[list[str], set[str]]:
    """①②：模組登記了沒、這一支檔引到的每一個模組在不在它下面。順便回這支檔的出邊。"""
    bad: list[str] = []
    edges: set[str] = set()
    top = len(set(index.values()))
    mine = top if module == "" else index[module]
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if _escapes_root(node, rel, settings):
            bad.append(
                f"{rel}:{node.lineno} 這是往上數幾層的寫法"
                f"（`{ast.unparse(node)}`）——點的數目比這支檔上面的層數還多，"
                "所以它去拿到什麼要看這個套件被裝在哪裡；而且它繞過了高低順序："
                "同一條往上拿的線，名字寫全會紅，寫成點點點就沒人看得到。"
                "要拿就把名字寫全，讓它被判一次方向"
            )
            continue
        for other in _imported_modules(node, rel, settings, index):
            if other == module:
                continue
            if other != "" and other not in index:
                bad.append(
                    f"{rel}:{node.lineno} 引到模組 {other!r}，但它沒有登記在卡 {CARD_ID} 的層次表裡"
                    "——沒有層的模組判不出方向，先把它登記到某一層（改卡要走 PR）"
                )
                continue
            theirs = top if other == "" else index[other]
            shown = "套件根的門面" if other == "" else f"模組 {other!r}"
            if theirs > mine:
                bad.append(
                    f"{rel}:{node.lineno} 第 {mine + 1} 層的 {module or '門面'} 引到"
                    f"第 {theirs + 1} 層的 {shown}——import 只准往下流。"
                    "依賴倒過來之後，下面那一層就再也不能單獨測、單獨換；"
                    "要嘛把需要的東西下沉到下層，要嘛把方向倒過來（改層次表要走 PR）"
                )
            elif other != "":
                edges.add(other)
    return bad, edges


def _cycle_hits(graph: dict[str, set[str]]) -> list[str]:
    """③：模組之間不准成環。回傳每一個找到的環（同一個環只報一次）。"""
    found: set[tuple[str, ...]] = set()
    stack: list[str] = []
    on_stack: set[str] = set()
    done: set[str] = set()

    def walk(node: str) -> None:
        stack.append(node)
        on_stack.add(node)
        for other in sorted(graph.get(node, set())):
            if other in on_stack:
                ring = stack[stack.index(other):]
                start = ring.index(min(ring))
                found.add(tuple(ring[start:] + ring[:start]))
            elif other not in done:
                walk(other)
        on_stack.discard(node)
        done.add(node)
        stack.pop()

    for node in sorted(graph):
        if node not in done:
            walk(node)
    return [
        "模組之間成環：" + " -> ".join([*ring, ring[0]])
        + "——環裡沒有一個是「下面那一層」，誰先載入誰說不清楚，"
        "拆不出可以單獨測的一塊；把環上某一條邊反過來，或把共用的東西抽成更下面一層"
        for ring in sorted(found)
    ]


# ── ④⑤ 只有最底那一個模組准碰機器設定與動態取模組 ─────────────────────────


def _origin_dotted(found: names.Origin) -> str:
    """把解析出來的出處接成點號串（``Origin("jax", "config.update")`` -> ``jax.config.update``）。"""
    return f"{found.module}{DOT}{found.name}" if found.name else found.module


def _matched_origin(node: ast.expr, resolved: names.Names, wanted: list[str]) -> str:
    """這個運算式回指的出處在不在名單上（前綴比對）。是就回命中的那一條，不是回空字串。"""
    found = resolved.origin(node)
    if found is None:
        return ""
    dotted = _origin_dotted(found)
    for prefix in wanted:
        if dotted == prefix or dotted.startswith(prefix + DOT):
            return prefix
    return ""


def _assumed_names(*groups: list[str]) -> dict[str, names.Origin]:
    """名字解析的打底：登記簿上每一條出處的第一段（``os``、``jax``、``sys``…）。

    ``builtins.`` 開頭的那幾條另外打底裸名字（``__import__`` 寫出來就是內建那一個），
    不然 ``__import__("aosr.physics")`` 這種不必先 import 的寫法追不到。
    清單從登記簿現算，不另外登記一份會漂的名單。
    """
    assumed: dict[str, names.Origin] = {}
    for prefix in [item for group in groups for item in group]:
        parts = prefix.split(DOT)
        assumed.setdefault(parts[0], names.Origin(parts[0], ""))
        if parts[0] == names.BUILTINS and len(parts) > 1:
            bare = DOT.join(parts[1:])
            assumed[bare] = names.Origin(names.BUILTINS, bare)
    return assumed


def _env_name_hits(node: ast.Constant, rel: str, machine: str, prefixes: list[str]) -> list[str]:
    """④的第二格：那一族環境變數的名字寫成字串字面值。"""
    if not isinstance(node.value, str):
        return []
    return [
        f"{rel}:{node.lineno} 出現環境變數名 {node.value!r}"
        f"——那一族機器設定只准 {machine!r} 那個模組碰。"
        "別處提到它的名字，就是準備把設定交給別人去改，"
        "而全域設定被誰改掉，從測試的紅綠上看不出來"
        for prefix in prefixes
        if node.value.startswith(prefix)
    ]


def _privilege_hits(
    tree: ast.Module, rel: str, module: str, settings: dict[str, object]
) -> list[str]:
    """④⑤：機器設定、那幾族環境變數名、以及動態取模組，只准出現在 machine_module 裡。"""
    machine = setting_text(settings, "machine_module")
    if module == machine:
        return []
    machines = setting_strings(settings, "machine_origins")
    dynamics = setting_strings(settings, "dynamic_import_origins")
    resolved = names.resolve(tree, _assumed_names(machines, dynamics))
    # 兩族各一句人話：紅的理由不一樣，訊息就不該長一樣。
    groups = [
        (
            machines,
            f"只准 {machine!r} 那個模組碰。模組載入的時候偷改一次全域設定，"
            "整套測試從此跑在另一組設定上，而紅綠上只看得到「昨天會過今天不過」",
        ),
        (
            dynamics,
            "動態取模組就是分層的逃生門：目標是執行期才算出來的字串，"
            "靜態上看不出它引到哪一層，這張卡的前三條全部繞得過去。"
            f"新家不需要它；真的需要就走 {machine!r} 那一層、開一張票談",
        ),
    ]
    bad: list[str] = []
    seen: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            bad += _env_name_hits(
                node, rel, machine, setting_strings(settings, "machine_env_prefixes")
            )
            continue
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        for wanted, why in groups:
            prefix = _matched_origin(node, resolved, wanted)
            if not prefix or (node.lineno, prefix) in seen:
                continue
            seen.add((node.lineno, prefix))
            bad.append(f"{rel}:{node.lineno} 碰到 {prefix}（`{ast.unparse(node)}`）——{why}")
    return bad


# ── ⑥⑦⑧ 檔對檔的圖 ────────────────────────────────────────────────────────


@dataclass
class FileNode:
    """一支檔往外拿的每一條線。模組一律寫完整名字（``aosr.gui.app``）。"""

    name: str
    rel: str
    is_package: bool
    # 直接拿的模組 → (第一次出現的行號, 拿了哪些符號)。分類用：一條線算「來源檔、目的檔」一次。
    imports: dict[str, tuple[int, set[str]]] = field(default_factory=dict)
    # 載入時真的會跑到的模組：上面那些，加上 from 的那個包本身。父套件由走訪時補。
    loads: set[str] = field(default_factory=set)
    # 字串裡寫著的模組名（子行程、``-m`` 啟動）→ 行號。
    launches: dict[str, int] = field(default_factory=dict)
    # 這支檔自己定義的名字，加上它拿進來的名字（改了別名也記原名）→ 行號。
    symbols: dict[str, int] = field(default_factory=dict)
    # 說明文字以外的字串字面值。
    strings: list[tuple[int, str]] = field(default_factory=list)

    def take(self, target: str, line: int, symbol: str) -> None:
        self.imports.setdefault(target, (line, set()))[1].add(symbol)
        self.loads.add(target)


type Graph = dict[str, FileNode]


def _module_name(rel: str, settings: dict[str, object]) -> tuple[str, bool]:
    """檔案路徑 → 完整模組名，以及它是不是套件的 ``__init__.py``。"""
    parts = [*_here(rel, settings), rel.rsplit("/", 1)[-1].removesuffix(PYTHON_SUFFIX)]
    return (DOT.join(parts[:-1]), True) if rel.endswith("/" + INIT_NAME) else (DOT.join(parts), False)


def _parents(module: str) -> list[str]:
    parts = module.split(DOT)
    return [DOT.join(parts[:end]) for end in range(1, len(parts))]


def _docstrings(tree: ast.Module) -> set[int]:
    """說明文字那幾個字串節點：提到舊檔名不算在用它。"""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def _record_import(out: FileNode, node: ast.stmt, settings: dict[str, object], known: set[str]) -> None:
    """一行 import 引到的每一支檔。``from 包 import 名字`` 的名字是模組時，記那支模組而不是包。"""
    package = setting_text(settings, "package_name")
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(DOT)[0] == package:
                out.take(alias.name, node.lineno, WHOLE_MODULE)
        return
    if not isinstance(node, ast.ImportFrom) or _escapes_root(node, out.rel, settings):
        return
    base = _absolute_module(node, out.rel, settings) if node.level else (node.module or "")
    if base.split(DOT)[0] != package:
        return
    out.loads.add(base)
    for alias in node.names:
        inner = f"{base}{DOT}{alias.name}"
        if inner in known:
            out.take(inner, node.lineno, WHOLE_MODULE)
        else:
            out.take(base, node.lineno, alias.name)
            out.symbols.setdefault(alias.name, node.lineno)


def _file_node(tree: ast.Module, rel: str, settings: dict[str, object], known: set[str]) -> FileNode:
    """走一遍語法樹，收這支檔的線、符號與字串。只讀不載入。"""
    name, is_package = _module_name(rel, settings)
    out = FileNode(name, rel, is_package)
    docs = _docstrings(tree)
    dotted = re.compile(rf"\b{re.escape(setting_text(settings, 'package_name'))}(?:\.[A-Za-z_]\w*)+")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _record_import(out, node, settings, known)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.symbols.setdefault(node.name, node.lineno)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.symbols.setdefault(node.id, node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out.strings.append((node.lineno, node.value))
            for found in dotted.findall(node.value):
                if found in known and found != name:
                    out.launches.setdefault(found, node.lineno)
    return out


def _next(node: FileNode, graph: Graph, launches: bool) -> set[str]:
    """這支檔一步走得到的模組，連同每一支的父套件。"""
    direct = node.loads | (set(node.launches) if launches else set())
    return {step for target in (node.name, *direct) for step in (target, *_parents(target))} - {node.name}


def _reach(start: str, graph: Graph, launches: Callable[[str], bool] = lambda _name: False) -> dict[str, str]:
    """從 ``start`` 追到底：走得到的模組 → 上一站（``start`` 自己的上一站是空字串）。

    ``launches`` 決定哪些檔的啟動字串也當成一條線。樹上沒有的模組停在那裡，不往下走，但一樣算走到。
    """
    came: dict[str, str] = {start: ""}
    queue = [start]
    for name in queue:
        node = graph.get(name)
        if node is None:
            continue
        for other in sorted(_next(node, graph, launches(name)) - came.keys()):
            came[other] = name
            queue.append(other)
    return came


def _route(came: Mapping[str, str], target: str) -> str:
    """走到 ``target`` 的那一條路，給人看。"""
    steps = [target]
    while came[steps[-1]]:
        steps.append(came[steps[-1]])
    return ARROW.join(reversed(steps))


# ── ⑥ 跨界線的三類 ─────────────────────────────────────────────────────────


def _boundary_edges(graph: Graph, gates: Gates) -> dict[tuple[str, str], dict[str, int]]:
    """列管方向上的每一條線：（來源包, 目的檔）→ 讀者 → 行號。"""
    out: defaultdict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for node in graph.values():
        source = gates.top(node.name)
        for target, (line, _symbols) in node.imports.items():
            if (source, gates.top(target)) in gates.directions:
                out[source, target][node.name] = line
    return out


def _bucket_hits(bucket: Bucket, actual: Mapping[str, int], graph: Graph, gates: Gates) -> list[str]:
    shown = f"凍結線 {bucket.source}{ARROW}{bucket.target}"
    if not actual:
        return [f"{shown} 已經沒有任何讀者，登記還留著——歸零就同一批撤掉，留著等於替以後的新讀者先開好門"]
    taken = {heir for _origin, heir in bucket.readers}
    bad = [
        f"{graph[reader].rel}:{actual[reader]} {shown} 沒有登記這個讀者——凍結線只准原來那幾支與審過的承接檔拿，"
        "新用途、換人、拿別桶空出來的名額都不算；真的是拆檔就在卡上寫「原讀者=承接檔」送審"
        for reader in sorted(actual.keys() - taken)
    ]
    bad += [f"{shown} 登記的承接檔 {heir} 已經不拿它了——這一筆同批撤掉" for heir in sorted(taken - actual.keys())]
    bad += [
        f"{shown} 的「{origin}{EQUALS}{heir}」跨出來源包 {bucket.source}——承接檔要跟原讀者住同一個資料夾"
        for origin, heir in bucket.readers
        if {gates.top(origin), gates.top(heir)} != {bucket.source}
    ]
    return bad


def _boundary_hits(graph: Graph, gates: Gates) -> list[str]:
    """⑥：每一條跨界線都要對得回三類之一；登記了卻沒有線的也紅。"""
    edges = _boundary_edges(graph, gates)
    frozen = {(bucket.source, bucket.target): bucket for bucket in gates.buckets}
    counts = {"共用資料": 0, "凍結線": 0, "計算目的": 0}
    bad: list[str] = []
    for key, readers in sorted(edges.items()):
        if key in gates.allow:
            counts["共用資料"] += len(readers)
        elif key in gates.calculation:
            counts["計算目的"] += len(readers)
        elif key in frozen:
            counts["凍結線"] += len(readers)
        else:
            bad += [
                f"{graph[reader].rel}:{line} 新的跨界線 {key[0]}{ARROW}{key[1]} 沒有登記在卡 {CARD_ID} 的任何一類"
                "——先分清楚它是共用資料、計算下行還是要繞開的線，改卡要送審"
                for reader, line in sorted(readers.items())
            ]
    for bucket in gates.buckets:
        bad += _bucket_hits(bucket, edges.get((bucket.source, bucket.target), {}), graph, gates)
    for word, pairs in (("共用資料", gates.allow.keys()), ("計算目的", gates.calculation)):
        bad += [f"{word} {s}{ARROW}{t} 已經沒有任何讀者，登記還留著——同一批撤掉" for s, t in sorted(pairs - edges.keys())]
    if gates.directions:
        note("跨界線 " + "＋".join(f"{word} {n} 條" for word, n in counts.items()) + f"，列管方向合計 {sum(map(len, edges.values()))} 條")
    return bad


def _expiry_hits(gates: Gates, today: date) -> list[str]:
    """共用資料的到期日：**當天就紅**。

    規矩卡 exemptions-need-expiry 判的是 ``到期日 < 今天``（當天仍有效）。這十筆 Florian 2026-12-27 核准的是
    「當日擋」，所以在這裡另判一次、不改那支共用檢查；日期來源同一個（系統今天、卡上同一格）。
    """
    return [
        f"共用資料 {source}{ARROW}{target} 的到期日 {when.isoformat()} 到了（今天 {today.isoformat()}，當日就擋）"
        "——把線搬乾淨撤掉這一筆，或附理由請 Florian 核展期"
        for (source, target), when in sorted(gates.allow.items())
        if today >= when
    ]


def _base_revision(rng: git_range.Range, work_tree: Path) -> str:
    """範圍起點那顆提交：三點差異是共同分支點，兩點差異就是左邊那一顆。"""
    spec = rng.diff_args[0]
    if "..." in spec:
        base, _, head = spec.partition("...")
        return git_range._merge_base(work_tree, base, head)
    return spec.partition("..")[0]


def _ratchet_hits(scan_root: Path, gates: Gates, rel: str) -> list[str]:
    """凍結線的原讀者只准少不准多：跟範圍起點那張卡比。

    不比的話，把新讀者寫成「自己=自己」就等於自己放行自己；已經清掉的線也能再寫回來。樣本樹與考卷的假樹不是
    git 工作樹的根，沒有起點可比；起點那張卡還沒有這一節（第一次落地）也沒有東西可比，兩種都照實印出來。
    """
    if git_range._toplevel(scan_root) != scan_root.resolve():
        return []
    rng = git_range.resolve_range(scan_root)
    base = _base_revision(rng, scan_root)
    shown = git_range._run_git(["show", f"{base}:{rel}"], scan_root, what="讀範圍起點那張層次卡", allow=(0, 128))
    try:
        before = tomllib.loads(shown.stdout) if shown.returncode == 0 else {}
    except tomllib.TOMLDecodeError as exc:
        raise ToolBroken(f"範圍起點的 {rel} 解不開（{exc}）——沒有舊的那一份就看不出誰是新讀者") from exc
    old_settings = before.get("settings")
    if not isinstance(old_settings, dict) or "calculation_targets" not in old_settings:
        note(f"範圍起點 {rng.label} 的卡還沒有凍結線這一節，這一跑是第一次落地，沒有舊名單可比")
        return []
    old = {(b.source, b.target, origin): heir for b in _bucket_table(before, rel) for origin, heir in b.readers}
    new = {(b.source, b.target, origin): heir for b in gates.buckets for origin, heir in b.readers}
    moved = sorted(f"{key[2]}：{old[key]}{ARROW}{heir}" for key, heir in new.items() if key in old and old[key] != heir)
    if moved:
        note("凍結線換了承接檔，審查要核用途沒變：" + "；".join(moved))
    return [
        f"凍結線 {source}{ARROW}{target} 多了原讀者 {origin}，範圍起點那張卡沒有它"
        "——原讀者只准減少；新讀者不准寫成「自己=自己」放行，清掉的線也不准寫回來"
        for source, target, origin in sorted(new.keys() - old.keys())
    ]


# ── ⑦ 直解新檔的硬門 ───────────────────────────────────────────────────────


def _under(module: str, prefixes: Iterable[str]) -> bool:
    """``module`` 是不是名單上的一支、它底下的一支，或開頭寫到底線為止的那一族。"""
    return any(module == p or module.startswith(p if p.endswith("_") else p + DOT) for p in prefixes)


def _unregistered_hits(graph: Graph, gates: Gates) -> list[str]:
    """名字長得像直解新檔、卻沒登記進名冊的檔。"""
    prefixes = tuple(sorted(gates.lists["direct_name_prefixes"]))
    return [
        f"{node.rel} 的名字是直解新檔的樣子，但卡 {CARD_ID} 的 direct_new_modules 沒有它"
        "——沒登記就沒有人替它守那兩道門，先登記並分組"
        for name, node in sorted(graph.items())
        if prefixes and name.rsplit(DOT, 1)[-1].startswith(prefixes) and not gates.is_new(name)
    ]


def _stage_hits(graph: Graph, gates: Gates) -> list[str]:
    present = sorted(name for name in graph if gates.is_new(name))
    if gates.stage_may_be_empty:
        note(f"直解階段 {gates.stage}：實樹新檔 {len(present)} 支（這個階段准許還沒有）")
        return []
    return [
        f"直解階段 {gates.stage} 已經過了可以空著的時候，{module} 卻不在樹上——入口與具名實檔不可缺、不可回零"
        for module in sorted(gates.lists["direct_required_modules"] - graph.keys())
    ]


def _wiring_hits(graph: Graph, gates: Gates) -> tuple[list[str], set[str]]:
    """誰接到新檔、新檔接到哪些舊檔。回傳違規與「第一道門要從哪裡開始追」。"""
    present = {name for name in graph if gates.is_new(name)}
    private = present - gates.lists["direct_shared_modules"]
    reachable, used = gates.lists["direct_reachable_old"], set()
    bad: list[str] = []
    seeds = set(present)
    for name, node in sorted(graph.items()):
        direct = {t for t in (*node.imports, *node.launches) if t != name}
        if name in present:
            olds = {t for t in direct & graph.keys() if not gates.is_new(t) and not graph[t].is_package}
            used |= olds & reachable
            banned = gates.lists["surrogate_modules"] | {m for m in gates.mixed if _still_mixed(m, graph, gates)}
            bad += [
                f"{node.rel} 直接接到舊檔 {old}，卡上的 direct_reachable_old 沒有它——舊檔的新用法要先登記"
                for old in sorted(olds - reachable - banned - {gates.scheme}) if not gates.role(old)
            ]
        elif direct & private:
            seeds.add(name)
            if not gates.role(name):
                bad.append(
                    f"{node.rel} 接到直解新檔 {sorted(direct & private)}，但它自己沒有分組"
                    "——新接線沒分類就不知道該守哪一條方向"
                )
    bad += [f"direct_reachable_old 的 {old} 沒有任何新檔直接接它——不准先開好門" for old in sorted(reachable - used)]
    for entry in sorted(gates.lists["direct_entries"] & graph.keys()):
        if private & _reach(entry, graph, lambda _name: True).keys():
            seeds.add(entry)
    return bad, seeds


def _still_mixed(module: str, graph: Graph, gates: Gates) -> set[str]:
    """混合檔裡還留著哪些替身段的符號。空集合＝已經抽乾淨（或檔不在了）。"""
    node = graph.get(module)
    return gates.mixed[module] & node.symbols.keys() if node else set()


def _surrogate_hits(graph: Graph, gates: Gates, seeds: Iterable[str]) -> tuple[list[str], set[str]]:
    """第一道門：從每個起點追到底（連啟動字串），不准碰到舊替身。也回傳整條鏈走過的檔。"""
    chain: set[str] = set()
    bad: list[str] = []
    for seed in sorted(seeds):
        came = _reach(seed, graph, lambda _name: True)
        chain |= came.keys()
        for old in sorted(came.keys() & gates.lists["surrogate_modules"]):
            bad.append(f"{graph[seed].rel} 通得到舊替身 {old}（{_route(came, old)}）——直解這條路追到底不准有它")
        for old in sorted(came.keys() & gates.mixed.keys()):
            left = _still_mixed(old, graph, gates)
            if left:
                bad.append(
                    f"{graph[seed].rel} 通得到還沒抽乾淨的混合檔 {old}（{_route(came, old)}；還留著 {sorted(left)}）"
                    "——先把要用的抽到乾淨的新檔，整檔不准進新鏈"
                )
    for name in sorted(chain & graph.keys() - gates.mixed.keys() - gates.lists["surrogate_modules"]):
        bad += _surrogate_words(graph[name], gates)
    return bad, chain


def _surrogate_words(node: FileNode, gates: Gates) -> list[str]:
    """新鏈上的一支檔有沒有替身符號、資源檔名、舊路由或舊參數。"""
    resources = {path.rsplit("/", 1)[-1] for path in gates.lists["surrogate_resources"]}
    bad = [
        f"{node.rel}:{node.symbols[symbol]} 新鏈上出現替身符號 {symbol}——換檔名、改別名或轉手都算同一個東西"
        for symbol in sorted(gates.lists["surrogate_symbols"] & node.symbols.keys())
    ]
    for word in sorted(resources | gates.lists["surrogate_strings"]):
        bad += [
            f"{node.rel}:{line} 新鏈上的字串提到 {word}——舊替身的設定檔、網頁檔、路由與參數都不准從這條路去拿"
            for line, text in node.strings if word in text
        ]
    return bad


def _role_bans(gates: Gates) -> dict[str, tuple[Callable[[str], bool], str]]:
    """每一組追到底不准碰到什麼，以及紅的時候怎麼講。"""
    lists, by_role = gates.lists, {role: gates.lists[key] for role, key in ROLE_KEYS.items()}
    solver = lists["direct_solver_public"] | lists["direct_solver_internal"]
    borrowed = {target for _source, target in gates.allow} | {bucket.target for bucket in gates.buckets}
    score = by_role[STRATEGY] | by_role[WORK] | by_role[OUTER] | solver
    strategy = by_role[WORK] | by_role[OUTER] | solver | lists["strategy_forbidden"]
    types = by_role[SCORE] | by_role[STRATEGY] | by_role[WORK] | by_role[OUTER]
    return {
        CORE: (lambda m: m in borrowed or _under(m, lists["core_forbidden"]),
               "只准用更底層的幾何、材料與求解；共用資料、凍結線、報表、評分、搜尋與網頁都不准"),
        SCORE: (lambda m: m in score, "純評分只拿下層資料與純計算，不准回頭拿找法、工作、網頁或求解器"),
        STRATEGY: (lambda m: m in strategy, "找法只收評分與求值介面，不准拿工作、帳本、裝置或求解器"),
        TYPES: (lambda m: m in types, "共用純型別不准反過來拿三組"),
    }


def _role_hits(graph: Graph, gates: Gates, chain: set[str]) -> list[str]:
    """求解那一塊的底線，以及 3.1／3.2／3.3 的單向。只判真的在新鏈上的檔。"""
    bans = _role_bans(gates)
    bad: list[str] = []
    for name in sorted(chain & graph.keys()):
        node, role = graph[name], gates.role(name)
        if not role and gates.top(name) == gates.role_package and not node.is_package:
            if name not in gates.lists["surrogate_modules"] and name not in gates.mixed:
                bad.append(f"{node.rel} 在直解這條鏈上，卡上卻沒有替它分組——先歸到評分、找法、工作或純型別")
        if role in bans:
            banned, why = bans[role]
            came = _reach(name, graph, gates.is_new)
            bad += [
                f"{node.rel}（{ROLE_WORDS[role]}）通得到 {other}（{_route(came, other)}）——{why}"
                for other in sorted(came) if other != name and banned(other)
            ]
        if role != CORE:
            bad += _direct_line_hits(node, role, gates)
    for start, end in gates.forbidden_paths:
        if start in chain & graph.keys():
            came = _reach(start, graph, gates.is_new)
            if end in came:
                bad.append(f"{graph[start].rel} 又回頭拿到 {end}（{_route(came, end)}）——設定與摘要改由參數傳進來")
    return bad


def _direct_line_hits(node: FileNode, role: str, gates: Gates) -> list[str]:
    """求解那一塊以外的檔，自己那幾行 import 還要守的：內部求解檔、共用資料與凍結線。"""
    direct = {**{t: (line, {WHOLE_MODULE}) for t, line in node.launches.items()}, **node.imports}
    bad = [
        f"{node.rel}:{direct[solver][0]} 直接拿內部求解檔 {solver}"
        f"——求解只有 {sorted(gates.lists['direct_solver_public'])} 這一個公開入口"
        for solver in sorted(direct.keys() & gates.lists["direct_solver_internal"])
    ]
    sources = {source for source, _target in gates.directions}
    if gates.top(node.name) not in sources or not (gates.is_new(node.name) or role in (SCORE, STRATEGY, TYPES)):
        return bad
    borrowed = {target for _source, target in gates.allow} | {bucket.target for bucket in gates.buckets}
    for target in sorted(direct.keys() & (borrowed | {gates.scheme})):
        line, symbols = direct[target]
        if target != gates.scheme or node.name not in gates.lists["scheme_borrowers"]:
            bad.append(
                f"{node.rel}:{line} 直解這一側不准借 {target}"
                f"——只有卡上 scheme_borrowers 那幾支准拿 {gates.scheme}，其餘共用資料與凍結線一條都不准沿用"
            )
        elif symbols - gates.lists["scheme_borrow_symbols"]:
            bad.append(
                f"{node.rel}:{line} 從 {target} 多拿了 {sorted(symbols - gates.lists['scheme_borrow_symbols'])}"
                f"——只准具名拿 {sorted(gates.lists['scheme_borrow_symbols'])}，整支拿或用 * 也不行"
            )
    return bad


def _direct_hits(graph: Graph, gates: Gates) -> list[str]:
    """⑦ 全部。樹上沒有任何新檔時只剩名冊與階段兩件可判。"""
    bad = _unregistered_hits(graph, gates) + _stage_hits(graph, gates)
    wiring, seeds = _wiring_hits(graph, gates)
    surrogate, chain = _surrogate_hits(graph, gates, seeds)
    return bad + wiring + surrogate + _role_hits(graph, gates, chain)


# ── ⑧ 04 的物理閉包 ────────────────────────────────────────────────────────


def _identity_hits(graph: Graph, gates: Gates) -> list[str]:
    """第二道門：04 的閉包與新檔的交集一定要空。閉包裡的啟動字串指到新檔也算。"""
    bad: list[str] = []
    for entry in sorted(gates.lists["identity_entries"]):
        if entry not in graph:
            raise ToolBroken(f"卡上 identity_entries 的 {entry} 不在樹上——04 的閉包從哪裡開始都不知道，這一跑不算數")
        came = _reach(entry, graph)
        inside = came.keys() & graph.keys()
        packages = sum(graph[name].is_package for name in inside)
        note(f"04 閉包 {entry}：含父套件 {len(inside)} 支、不含 {len(inside) - packages} 支")
        bad += [
            f"04 的物理閉包碰到直解新檔 {name}（{_route(came, name)}）——會換掉 04 的物理身分，存下的結果全部要重算"
            for name in sorted(came) if gates.is_new(name)
        ]
        bad += [
            f"{graph[name].rel}:{line} 在 04 的物理閉包裡，字串卻指到直解新檔 {target}"
            for name in sorted(inside) for target, line in sorted(graph[name].launches.items()) if gates.is_new(target)
        ]
    return bad


# ── 主流程 ─────────────────────────────────────────────────────────────────


def _parse(path: Path, rel: str) -> ast.Module:
    try:
        return ast.parse(_read_text(path, rel), filename=rel)
    except SyntaxError as exc:
        raise ToolBroken(f"{rel} 第 {exc.lineno} 行剖不開（{exc.msg}）——我沒看懂就不出結論") from exc


def _gate_hits(scan_root: Path, trees: Mapping[str, ast.Module], settings: dict[str, object],
               gates: Gates, rel: str) -> list[str]:
    """⑥⑦⑧：先把整棵樹讀成檔對檔的圖，再逐條判。"""
    known = {_module_name(path, settings)[0] for path in trees} | gates.named()
    graph: Graph = {}
    for path, tree in trees.items():
        node = _file_node(tree, path, settings, known)
        graph[node.name] = node
    return [
        *_boundary_hits(graph, gates),
        *_expiry_hits(gates, date.today()),
        *_ratchet_hits(scan_root, gates, rel),
        *_direct_hits(graph, gates),
        *_identity_hits(graph, gates),
    ]


def check(scan_root: Path, files: list[Path]) -> list[str]:
    settings, gates, card_rel = _card(scan_root, files)
    root = setting_text(settings, "package_root")
    picked = _package_files(scan_root, files, settings)
    if not picked:
        raise ToolBroken(
            f"{scan_root}/{root} 底下一支版控裡的 .py 都沒有"
            "——這一跑沒讀到任何新家的程式，「沒問題」這句話不算數"
        )
    index = _layer_index(settings)
    note(f"層次表這一跑登記了 {sorted(index)}，套件根底下量到 {len(picked)} 支 .py")

    graph: dict[str, set[str]] = {}
    trees: dict[str, ast.Module] = {}
    bad: list[str] = []
    for path in picked:
        rel = path.relative_to(scan_root).as_posix()
        if not path.is_file():
            # 版控認得、檔案系統上不在（剛被刪掉還沒 commit）。不猜內容，跳過。
            continue
        module = _module_of(rel, settings)
        tree = trees[rel] = _parse(path, rel)
        bad += _privilege_hits(tree, rel, module, settings)
        if module != "" and module not in index:
            bad.append(
                f"{rel} 屬於模組 {module!r}，但它沒有登記在卡 {CARD_ID} 的層次表裡"
                "——沒有層就判不出它引的東西是往上還是往下，先把它登記到某一層（改卡要走 PR）"
            )
            continue
        hits, edges = _import_hits(tree, rel, module, settings, index)
        bad += hits
        if module != "":
            graph.setdefault(module, set()).update(edges)
    if not trees:
        raise ToolBroken(f"{scan_root}/{root} 列得出 {len(picked)} 支 .py，磁碟上卻一支都讀不到——這一跑不算數")
    bad += _cycle_hits(graph)
    bad += _gate_hits(scan_root, trees, settings, gates, card_rel)
    return sorted(bad)


if __name__ == "__main__":
    sys.exit(
        run(
            check,
            description="新家的 import 只准往下流：下層不准引上層、不准成環、只有最底一層准碰機器設定、四塊邊界要登記",
            targets=targets,
        )
    )
