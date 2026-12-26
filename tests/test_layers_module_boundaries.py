"""四塊模組界線的考卷（#2207）：跨界線的三類登記、直解新檔的硬門、第四階段物理閉包的硬門。

樣本樹是 ``tmp_path`` 底下現寫的小樹，卡面拿**真卡**改幾格：直解名冊、分組與舊替身清單用的就是真的那一份，
所以這裡綠代表真卡上的名冊真的咬得到，不是只有假名單咬得到。跟版本比名冊的那幾題跟 ``git_sandbox`` 要樹。
"""
from __future__ import annotations

import copy
import json
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest

from governance.checks import layers_import_downward_only as layers
from governance.exit_codes import ToolBroken
from governance.loader import by_design_entries, setting_strings, setting_tables, setting_text
from tests.conftest import GitSandbox

REPO = Path(__file__).resolve().parents[1]
CARD = Path("governance/rules/layers-import-downward-only.toml")
REAL: dict[str, object] = tomllib.loads((REPO / CARD).read_text(encoding="utf-8"))
TODAY = date(2026, 12, 27)

Files = dict[str, str]  # 模組名（不含 aosr.）→ 內容
Entry = dict[str, object]


def _real_settings() -> dict[str, object]:
    settings = REAL["settings"]
    assert isinstance(settings, dict)
    return copy.deepcopy(settings)


@dataclass
class Card:
    """樣本樹上的那張卡。"""

    settings: dict[str, object] = field(default_factory=_real_settings)
    by_design: list[Entry] = field(default_factory=list)


Change = Callable[[Card], None]


# ── 造樹 ───────────────────────────────────────────────────────────────────


def _src(name: str, line: int = 0) -> str:
    """``gui.app`` → 樹裡的路徑；給了行號就接在後面（檢查器報的寫法）。"""
    path = f"src/aosr/{name.replace('.', '/')}.py"
    return f"{path}:{line}" if line else path


def _toml(value: object) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _bare_card() -> Card:
    """真卡，但三類登記與第四階段入口先拿掉：小樹自己要哪幾條就自己加。"""
    card = Card()
    for key in ("allow", "calculation_targets", "identity_entries"):
        card.settings[key] = []
    return card


def _tree(root: Path, files: Files, change: Change | None = None, *, keep_declared: bool = False) -> list[Path]:
    """寫一棵樹，回傳檔案清單。``declared_empty`` 照改完的名單現算，除非那一題就是要考它。"""
    card = _bare_card()
    if change is not None:
        change(card)
    settings = card.settings
    if not keep_declared:
        settings["declared_empty"] = [k for k, v in settings.items() if v == [] and k != "declared_empty"]
    text = f"id = {_toml(REAL['id'])}\n[settings]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in settings.items())
    for entry in card.by_design:
        text += "[[by_design]]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in entry.items())
    for rel, body in {CARD.as_posix(): text, **{_src(name): body for name, body in files.items()}}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def _hits(root: Path, files: Files, change: Change | None = None) -> list[str]:
    return layers.check(root, _tree(root, files, change))


def _only(hits: list[str], *words: str) -> None:
    """剛好一筆，而且講得出是哪一件事。"""
    assert len(hits) == 1, hits
    assert all(word in hits[0] for word in words), hits


def _allow(sources: Iterable[str], target: str, expires: str = "2099-12-31") -> Entry:
    return {"sources": list(sources), "target": target, "reason": "考卷用的共用資料", "ticket": "#2206",
            "expires": expires}


def _bucket(source: str, target: str, *readers: str) -> Entry:
    return {"source": source, "target": target, "readers": list(readers), "reason": "考卷用的凍結線"}


def _set(*, by_design: Iterable[Entry] = (), **values: object) -> Change:
    def change(card: Card) -> None:
        card.by_design = list(by_design)
        card.settings.update(values)

    return change


def _same(*names: str) -> list[str]:
    return [f"{name}={name}" for name in names]


WALL = "aosr.physics.wall_surfaces"
READS_WALL = f"from {WALL} import thing\n"
WALL_FILES: Files = {"physics.wall_surfaces": "thing = 1\n"}


# ── 一、三類登記 ───────────────────────────────────────────────────────────


def test_unclassified_edge_is_red(tmp_path: Path) -> None:
    _only(_hits(tmp_path, {**WALL_FILES, "gui.fresh": READS_WALL}), _src("gui.fresh", 1), WALL, "沒有登記")


def test_every_spelling_of_the_same_edge_counts_once(tmp_path: Path) -> None:
    """拿整支、拿子模組、相對寫法、函式裡、只給型別用：都算同一條線，都要登記。"""
    spellings = {
        "gui.a": f"import {WALL}\n",
        "gui.b": "from aosr.physics import wall_surfaces as other\n",
        "gui.c": "from ..physics.wall_surfaces import thing\n",
        "gui.d": f"def late() -> None:\n    from {WALL} import thing\n",
        "gui.e": f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from {WALL} import thing\n",
        "gui.f": READS_WALL + f"import {WALL}\n",
    }
    hits = _hits(tmp_path, {**WALL_FILES, **spellings})
    assert len(hits) == len(spellings), hits
    assert all(any(_src(name) + ":" in hit for hit in hits) for name in spellings)


def test_split_reader_with_registered_heirs_is_green(tmp_path: Path) -> None:
    readers = ["aosr.gui.old=aosr.gui.old", "aosr.gui.old=aosr.gui.old_text", "aosr.gui.old=aosr.gui.old_draw"]
    files = {**WALL_FILES, "gui.old": READS_WALL, "gui.old_text": READS_WALL, "gui.old_draw": READS_WALL}
    assert _hits(tmp_path, files, _set(by_design=[_bucket("gui", WALL, *readers)])) == []


def test_same_count_with_another_reader_is_red(tmp_path: Path) -> None:
    """條數沒變、換一支檔來拿：新讀者紅，走掉的登記也紅。"""
    hits = _hits(tmp_path, {**WALL_FILES, "gui.newcomer": READS_WALL},
                 _set(by_design=[_bucket("gui", WALL, *_same("aosr.gui.old"))]))
    assert len(hits) == 2, hits
    assert any(_src("gui.newcomer", 1) in hit and "沒有登記這個讀者" in hit for hit in hits)
    assert any("aosr.gui.old 已經不拿它" in hit for hit in hits)


def test_one_bucket_cannot_pay_for_another(tmp_path: Path) -> None:
    """甲桶少一條、乙桶多一條，總數一樣：照樣紅。"""
    other = "aosr.physics.report_io"
    files = {**WALL_FILES, "physics.report_io": "thing = 1\n", "gui.a": READS_WALL,
             "gui.b": f"from {other} import thing\n", "gui.c": f"from {other} import thing\n"}
    hits = _hits(tmp_path, files, _set(by_design=[
        _bucket("gui", WALL, *_same("aosr.gui.a", "aosr.gui.b")), _bucket("gui", other, *_same("aosr.gui.b"))]))
    assert len(hits) == 2, hits
    assert any("aosr.gui.b 已經不拿它" in hit and WALL in hit for hit in hits)
    assert any(_src("gui.c", 1) in hit and other in hit for hit in hits)


def test_heir_in_another_folder_is_red(tmp_path: Path) -> None:
    """承接檔搬去別的來源包：那一支在自己的方向上沒登記，登記本身也紅。"""
    display = "aosr.reporting.display"
    files = {"reporting.display": "thing = 1\n", "gradient.moved": f"from {display} import thing\n"}
    hits = _hits(tmp_path, files, _set(by_design=[_bucket("search", display, "aosr.search.old=aosr.gradient.moved")]))
    assert any(_src("gradient.moved", 1) in hit and "沒有登記" in hit for hit in hits), hits
    hits = _hits(tmp_path / "again", {**files, "search.old": f"from {display} import thing\n"}, _set(by_design=[
        _bucket("search", display, *_same("aosr.search.old"), "aosr.search.old=aosr.gradient.moved"),
        _bucket("gradient", display, *_same("aosr.gradient.moved"))]))
    assert any("跨出來源包 search" in hit for hit in hits), hits


@pytest.mark.parametrize("change,word", [
    (_set(by_design=[_bucket("gui", WALL, *_same("aosr.gui.gone"))]), "凍結線"),
    (_set(allow=[_allow(["gui"], WALL)]), "共用資料"),
    (_set(calculation_targets=["search -> aosr.reporting.result"]), "計算目的"),
])
def test_empty_registration_is_red(tmp_path: Path, change: Change, word: str) -> None:
    """已經沒有人拿了，登記還留著：等於替以後的新讀者先開好門。"""
    _only(_hits(tmp_path, {**WALL_FILES, "gui.idle": ""}, change), word, "登記還留著")


@pytest.mark.parametrize("expires,red", [("2026-12-28", False), ("2026-12-27", True), ("2026-12-26", True)])
def test_shared_data_blocks_on_the_expiry_day_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expires: str, red: bool
) -> None:
    class Fixed(date):
        @classmethod
        def today(cls) -> Fixed:
            return cls(TODAY.year, TODAY.month, TODAY.day)

    monkeypatch.setattr(layers, "date", Fixed, raising=False)
    hits = _hits(tmp_path, {**WALL_FILES, "gui.a": READS_WALL}, _set(allow=[_allow(["gui"], WALL, expires)]))
    if red:
        _only(hits, WALL, expires, "到了")
    else:
        assert hits == []


# ── 二、凍結線跟範圍起點那張卡比 ───────────────────────────────────────────


@pytest.mark.parametrize("before,after,word", [
    ([], _same("aosr.gui.a", "aosr.gui.b"), "多了原讀者"),
    (_same("aosr.gui.a", "aosr.gui.b"), ["aosr.gui.a=aosr.gui.a", "aosr.gui.a=aosr.gui.b"], ""),
    (_same("aosr.gui.a"), ["aosr.gui.a=aosr.gui.a", "aosr.gui.a=aosr.gui.b"], ""),
    (_same("aosr.gui.a"), _same("aosr.gui.a", "aosr.gui.b"), "多了原讀者 aosr.gui.b"),
])
def test_original_readers_only_shrink(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch, before: list[str], after: list[str], word: str
) -> None:
    files = {**WALL_FILES, "gui.a": READS_WALL, "gui.b": READS_WALL}
    for name in ("AOSR_RANGE_HEAD", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    _tree(git_sandbox.root, files, _set(by_design=[_bucket("gui", WALL, *before)] if before else []))
    git_sandbox.git("add", "-A")
    git_sandbox.git("commit", "--quiet", "-m", "起點")
    monkeypatch.setenv("AOSR_RANGE_BASE", git_sandbox.git("rev-parse", "HEAD").stdout.strip())
    picked = _tree(git_sandbox.root, files, _set(by_design=[_bucket("gui", WALL, *after)]))
    hits = layers.check(git_sandbox.root, picked)
    assert bool(hits) is bool(word), hits
    assert all(word in hit for hit in hits)


def test_first_landing_has_no_old_list_to_compare(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AOSR_RANGE_HEAD", raising=False)
    card = git_sandbox.root / CARD
    card.parent.mkdir(parents=True)
    card.write_text(f'id = "{REAL["id"]}"\n[settings]\npackage_name = "aosr"\n', encoding="utf-8")
    git_sandbox.git("add", "-A")
    git_sandbox.git("commit", "--quiet", "-m", "還沒有這一節")
    monkeypatch.setenv("AOSR_RANGE_BASE", git_sandbox.git("rev-parse", "HEAD").stdout.strip())
    picked = _tree(git_sandbox.root, {**WALL_FILES, "gui.a": READS_WALL},
                   _set(by_design=[_bucket("gui", WALL, *_same("aosr.gui.a"))]))
    assert layers.check(git_sandbox.root, picked) == []
    assert "第一次落地" in capsys.readouterr().err


# ── 三、第一道門：直解新檔碰不到舊替身 ─────────────────────────────────────

START = "gradient.direct_start"
CLEAN: Files = {
    "physics.direct_api": "def solve() -> int:\n    return 1\n",
    "reporting.scheme": "class Scheme:\n    pass\n\n\ndef plan_room() -> int:\n    return 1\n",
    START: "from aosr.physics.direct_api import solve\nfrom aosr.reporting.scheme import Scheme\nKEEP = (solve, Scheme)\n",
}


def _with_scheme(card: Card) -> None:
    card.settings["allow"] = [_allow(["gradient"], "aosr.reporting.scheme")]


def _reachable(*modules: str) -> Change:
    def change(card: Card) -> None:
        _with_scheme(card)
        card.settings["direct_reachable_old"] = list(modules)

    return change


def test_clean_direct_chain_is_green(tmp_path: Path) -> None:
    assert _hits(tmp_path, CLEAN, _with_scheme) == []


STORE = "aosr.physics.fem_reduced_store"


@pytest.mark.parametrize("files", [
    {"physics.helper": f"from {STORE} import load\n"},
    {"physics.helper": "from aosr.physics.renamed import load\n",
     "physics.renamed": f"from {STORE} import load as load\n"},
    {"physics.helper": f"def late() -> None:\n    from {STORE} import load as other\n"},
    {"physics.helper": f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import {STORE}\n"},
    {"physics.helper": "from . import fem_reduced_store\n"},
    {"physics.helper": f"ARGV = ['-m', '{STORE}']\n"},
    {"physics.helper": f"CODE = 'from {STORE} import load; load()'\n"},
    {"physics.helper": "from aosr.materials.table import row\n", "materials.table": "row = 1\n",
     "materials.__init__": f"from {STORE} import load\n"},
], ids=["直接", "改名轉匯", "函式裡改名", "只給型別用", "相對寫法", "啟動參數", "整段程式字串", "父套件回引"])
def test_surrogate_behind_any_detour_is_red(tmp_path: Path, files: Files) -> None:
    tree = {**CLEAN, "physics.fem_reduced_store": "load = 1\n", **files,
            "physics.direct_api": "from aosr.physics.helper import anything\nsolve = 1\n"}
    hits = _hits(tmp_path, tree, _reachable("aosr.physics.helper"))
    assert any(_src("gradient.direct_start") + " 通得到舊替身 " + STORE in hit for hit in hits), hits
    assert any(_src("physics.direct_api") + " 通得到舊替身 " + STORE in hit for hit in hits), hits


@pytest.mark.parametrize("module", setting_strings({"surrogate_modules": ["清單不見了"], **_real_settings()}, "surrogate_modules"))
def test_every_listed_surrogate_module_is_blocked(tmp_path: Path, module: str) -> None:
    rel = module.removeprefix("aosr.")
    files = {**CLEAN, rel: "x = 1\n", "gradient.cli": f"import {module}\nfrom aosr.gradient.direct_start import KEEP\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any(_src("gradient.cli") + f" 通得到舊替身 {module}" in hit for hit in hits), hits


def test_old_side_may_keep_its_surrogate(tmp_path: Path) -> None:
    """舊搜尋還沒退役：它自己拿舊替身、順便用抽出來的共用件，都不歸第一道門管。"""
    files = {**CLEAN, "physics.fem_reduced_store": "load = 1\n", "physics.patch_impedance": "value = 1\n",
             "gradient.old_search": f"from {STORE} import load\nfrom aosr.physics.patch_impedance import value\n"}
    assert _hits(tmp_path, files, _with_scheme) == []


@pytest.mark.parametrize("entry", ["gradient.cli", "gradient.worker", "gui.gradient_jobs", "gui.app"])
def test_entry_that_reaches_direct_code_must_drop_the_surrogate(tmp_path: Path, entry: str) -> None:
    """入口隔兩層才碰到新檔，另一邊還牽著舊替身：從入口追一次就看得到。"""
    files = {**CLEAN, "physics.fem_reduced_store": "load = 1\n",
             "gradient.run": "from aosr.gradient.direct_start import KEEP\n",
             entry: f"ARGV = ['-m', 'aosr.gradient.run']\nOLD = '{STORE}'\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any(_src(entry) + f" 通得到舊替身 {STORE}" in hit for hit in hits), hits


MIXED = "aosr.physics.fem_reduced"


@pytest.mark.parametrize("body,red", [
    ("def input_hash() -> int:\n    return 1\n", False),
    ("class ReducedModel:\n    pass\n", True),
    ("from aosr.physics.elsewhere import FullSolver as Solver\n", True),
])
def test_mixed_file_enters_only_after_it_is_stripped(tmp_path: Path, body: str, red: bool) -> None:
    files = {**CLEAN, "physics.fem_reduced": body, "physics.elsewhere": "FullSolver = 1\n",
             "physics.direct_api": f"from {MIXED} import input_hash\nsolve = 1\n"}
    if red:
        hits = _hits(tmp_path, files, _with_scheme)
        assert any("還沒抽乾淨的混合檔 " + MIXED in hit for hit in hits), hits
    else:
        _only(_hits(tmp_path, files, _with_scheme), "direct_reachable_old 沒有它")
        assert _hits(tmp_path / "registered", files, _reachable(MIXED)) == []


def test_mixed_settings_file_is_judged_by_its_retired_keys(tmp_path: Path) -> None:
    """設定檔本身不是程式：看讀它的那個設定類別還有沒有降階段的欄位。"""
    module = "aosr.config.fem_reduced"
    files = {**CLEAN, "physics.direct_api": f"from {module} import Settings\nsolve = 1\n",
             "config.fem_reduced": "class Settings:\n    batch: int = 1\n    greedy_seed: int = 1\n"}
    hits = _hits(tmp_path, files, _reachable())
    assert any("greedy_seed" in hit and module in hit for hit in hits), hits
    files["config.fem_reduced"] = "class Settings:\n    batch: int = 1\n"
    assert _hits(tmp_path / "stripped", files, _reachable(module)) == []


@pytest.mark.parametrize("body,word", [
    ("class ReducedModel:\n    pass\n", "ReducedModel"),
    ("from aosr.physics.other import evaluate_reduced as quick\n", "evaluate_reduced"),
    ("PATH = 'surrogate_training.toml'\n", "surrogate_training.toml"),
    ("PAGE = 'surrogate_reason.js'\n", "surrogate_reason.js"),
    ("ROUTE = '/api/gradient/surrogates/{build_id}'\n", "/api/gradient/surrogate"),
    ("ROUTE = '/api/gradient/schemes/{name}/surrogate/plan'\n", "{name}/surrogate"),
    ("ROUTE = '/api/gradient/prepare/stop'\n", "/api/gradient/prepare"),
    ("ARGV = ['--surrogate', 'x']\n", "--surrogate"),
])
def test_surrogate_words_on_the_new_chain_are_red(tmp_path: Path, body: str, word: str) -> None:
    files = {**CLEAN, "physics.other": "", START: CLEAN[START] + body}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any(_src("gradient.direct_start", 4) in hit and word in hit for hit in hits), hits


def test_docstring_may_talk_about_the_old_way(tmp_path: Path) -> None:
    files = {**CLEAN, START: f'"""取代 {STORE} 與 --surrogate。"""\n' + CLEAN[START]}
    assert _hits(tmp_path, files, _with_scheme) == []


def test_version_tag_is_not_a_launch(tmp_path: Path) -> None:
    """存檔的版本標籤長得像模組名、其實不是那支檔：不算一條線。"""
    files = {**CLEAN, "gradient.surrogate_retired": "",
             START: CLEAN[START] + "FORMAT = 'aosr.gradient.surrogate_retired.v1'\n"}
    assert _hits(tmp_path, files, _with_scheme) == []


# ── 四、求解、評分、找法、工作的單向 ───────────────────────────────────────


@pytest.mark.parametrize("target", [
    "aosr.reporting.result", "aosr.gradient.material_gradient", "aosr.search.pick", "aosr.gui.app",
    "aosr.physics.report_anything", "aosr.physics.zone_fill", "aosr.physics.wall_surfaces", "aosr.scoring.six",
    "aosr.physics.plan_linings",
])
def test_solver_side_reaches_nothing_above_it(tmp_path: Path, target: str) -> None:
    """求解那一塊：隔一支幫手檔去拿也一樣紅。共用資料與凍結線登記了也不准用。"""
    rel = target.removeprefix("aosr.")
    files = {**CLEAN, rel: "x = 1\n", "physics.helper": f"from {target} import x\n",
             "physics.direct_api": "from aosr.physics.helper import x\nsolve = x\n",
             "gui.reader": "from aosr.physics.zone_fill import x\nfrom aosr.physics.wall_surfaces import x as y\n",
             "physics.zone_fill": "x = 1\n", "physics.wall_surfaces": "x = 1\n"}

    def change(card: Card) -> None:
        _reachable("aosr.physics.helper")(card)
        card.settings["allow"] = [_allow(["gradient"], "aosr.reporting.scheme"), _allow(["gui"], "aosr.physics.zone_fill")]
        card.by_design = [_bucket("gui", WALL, *_same("aosr.gui.reader"))]

    hits = _hits(tmp_path, files, change)
    assert any(_src("physics.direct_api") + "（幾何／材料／求解）通得到 " + target in hit for hit in hits), hits


G = "aosr.gradient."


@pytest.mark.parametrize("source,target", [
    ("six_category_chain", G + "material_gradient"),   # 評分回頭拿找法
    ("six_category_chain", G + "material_gradient_ledger"),
    ("impedance_angles", "aosr.physics.direct_api"),
    ("template_rounds", G + "endpoint"),               # 找法拿工作與終點
    ("template_rounds", G + "gpu"),                    # 找法拿裝置
    ("material_gradient", "aosr.physics.direct_api"),
    ("extra_depth", G + "material_gradient_ledger"),
    ("gpu_preflight", G + "run"),                      # 前檢回頭拿總控
])
@pytest.mark.parametrize("detour", [False, True], ids=["直接", "隔一層"])
def test_gradient_groups_flow_one_way(tmp_path: Path, source: str, target: str, detour: bool) -> None:
    rel = target.removeprefix("aosr.")
    step = "aosr.materials.bridge" if detour else target
    files = {"physics.direct_api": "x = 1\n", rel: "x = 1\n", "materials.bridge": f"from {target} import x\n",
             "gradient.direct_cache": f"from {G}{source} import x\n",
             f"gradient.{source}": f"from {step} import x\n"}
    hits = _hits(tmp_path, files)
    assert any(_src(f"gradient.{source}") in hit and f" {target}（" in hit for hit in hits), hits


def test_gradient_groups_in_the_right_direction_are_green(tmp_path: Path) -> None:
    files = {"physics.direct_api": "x = 1\n", "gradient.six_category_chain": "x = 1\n",
             "gradient.material_gradient": f"from {G}six_category_chain import x\n",
             "gradient.material_gradient_loop": f"from {G}material_gradient import x\nfrom {G}direct_start import y\n",
             "gradient.direct_start": "from aosr.physics.direct_api import x as y\n",
             "gradient.cli": f"from {G}material_gradient_loop import x\n"}
    assert _hits(tmp_path, files) == []


@pytest.mark.parametrize("inner", ["fem_slabs", "fem_adjoint", "gpu_factor"])
def test_only_the_public_door_leads_into_the_solver(tmp_path: Path, inner: str) -> None:
    files = {**CLEAN, f"physics.{inner}": "x = 1\n", START: CLEAN[START] + f"from aosr.physics.{inner} import x\n"}
    _only(_hits(tmp_path, files, _with_scheme), _src("gradient.direct_start", 4), f"內部求解檔 aosr.physics.{inner}")


@pytest.mark.parametrize("body,word", [
    ("from aosr.reporting.scheme import plan_room\n", "多拿了 ['plan_room']"),
    ("from aosr.reporting.scheme import *\n", "多拿了 ['*']"),
    ("from aosr.reporting import scheme\n", "多拿了 ['<整支>']"),
])
def test_borrower_takes_only_the_named_symbols(tmp_path: Path, body: str, word: str) -> None:
    _only(_hits(tmp_path, {**CLEAN, START: CLEAN[START] + body}, _with_scheme), _src(START, 2), word)


def test_other_new_files_may_not_borrow_the_scheme(tmp_path: Path) -> None:
    files = {**CLEAN, "gradient.direct_cache": "from aosr.reporting.scheme import Scheme\n"}
    _only(_hits(tmp_path, files, _with_scheme), _src("gradient.direct_cache", 1), "不准借 aosr.reporting.scheme")


def test_borrower_may_not_use_frozen_lines(tmp_path: Path) -> None:
    display = "aosr.reporting.display"
    files = {**CLEAN, "reporting.display": "x = 1\n", START: CLEAN[START] + f"from {display} import x\n"}

    def change(card: Card) -> None:
        _reachable(display)(card)
        card.by_design = [_bucket("gradient", display, *_same("aosr.gradient.direct_start"))]

    _only(_hits(tmp_path, files, change), _src("gradient.direct_start", 4), "不准借 " + display)


@pytest.mark.parametrize("files,word", [
    ({"gradient.direct_surprise": ""}, "direct_new_modules 沒有它"),
    ({"physics.slab_surprise": ""}, "direct_new_modules 沒有它"),
    ({"gradient.newcomer": "from aosr.gradient.direct_start import KEEP\n"}, "它自己沒有分組"),
    ({"search.newcomer": "ARGV = 'aosr.gradient.direct_start'\n"}, "它自己沒有分組"),
    ({"gradient.plain": "x = 1\n", START: CLEAN[START] + "from aosr.gradient.plain import x\n"}, "沒有替它分組"),
    ({"physics.plain": "x = 1\n", START: CLEAN[START] + "from aosr.physics.plain import x\n"},
     "direct_reachable_old 沒有它"),
])
def test_unclassified_new_file_or_wiring_is_red(tmp_path: Path, files: Files, word: str) -> None:
    hits = _hits(tmp_path, {**CLEAN, **files}, _with_scheme)
    assert any(word in hit for hit in hits), hits


def test_reachable_old_file_must_be_in_use(tmp_path: Path) -> None:
    _only(_hits(tmp_path, {**CLEAN, "physics.plain": ""}, _reachable("aosr.physics.plain")), "沒有任何新檔直接接它")


# ── 五、階段：空著只在講好的階段合法 ───────────────────────────────────────


@pytest.mark.parametrize("stage", ["M0", "K"])
def test_empty_direct_tree_is_legal_and_said_out_loud(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    assert _hits(tmp_path, {"config.a": ""}, _set(direct_stage=stage)) == []
    assert f"直解階段 {stage}：實樹新檔 0 支" in capsys.readouterr().err


def test_after_the_skeleton_required_files_may_not_go_missing(tmp_path: Path) -> None:
    hits = _hits(tmp_path, {"config.a": "", "physics.direct_api": ""}, _set(direct_stage="M1"))
    required = set(setting_strings(_real_settings(), "direct_required_modules")) - {"aosr.physics.direct_api"}
    assert len(hits) == len(required)
    assert all(any(f"，{module} 卻不在樹上" in hit for hit in hits) for module in required)


# ── 六、第二道門：第四階段的物理閉包碰不到直解新檔 ─────────────────────────

ENTRY = "aosr.reporting.physics_stage"
_ENTRY_ON = _set(identity_entries=[ENTRY])


@pytest.mark.parametrize("files", [
    {"reporting.physics_stage": "from aosr.physics.solver import x\n",
     "physics.solver": "from aosr.geometry.table import x\n",
     "geometry.table": "from aosr.geometry.patch_keys import x\n"},
    {"reporting.physics_stage": "from aosr.geometry.table import x\n", "geometry.table": "x = 1\n",
     "geometry.__init__": "from aosr.geometry.patch_keys import x\n"},
    {"reporting.physics_stage": "def late() -> None:\n    from aosr.geometry import patch_keys\n"},
    {"reporting.physics_stage": "ARGV = ['-m', 'aosr.geometry.patch_keys']\n"},
], ids=["隔兩層", "父套件回引", "函式裡", "啟動字串"])
def test_stage_four_closure_may_not_touch_new_code(tmp_path: Path, files: Files) -> None:
    hits = _hits(tmp_path, {**files, "geometry.patch_keys": "x = 1\n"}, _ENTRY_ON)
    _only(hits, "物理閉包", "aosr.geometry.patch_keys")


def test_stage_four_closure_without_new_code_is_green(tmp_path: Path) -> None:
    files = {"reporting.physics_stage": "from aosr.physics.solver import x\n", "physics.solver": "x = 1\n",
             "geometry.patch_keys": "x = 1\n"}
    assert _hits(tmp_path, files, _ENTRY_ON) == []


def test_missing_stage_four_entry_is_tool_broken(tmp_path: Path) -> None:
    with pytest.raises(ToolBroken, match="不在樹上"):
        _hits(tmp_path, {"config.a": ""}, _ENTRY_ON)


# ── 七、卡壞、空掃描：這一跑不算數 ─────────────────────────────────────────


def _drop(key: str) -> Change:
    def change(card: Card) -> None:
        del card.settings[key]

    return change


NEW_KEYS = sorted(set(layers.SETTINGS_KEYS) - {
    "package_root", "package_name", "machine_module", "machine_origins", "machine_env_prefixes",
    "dynamic_import_origins", "layers", "declared_empty",
}) or ["新欄還沒長出來"]


@pytest.mark.parametrize("key", NEW_KEYS)
def test_missing_key_is_tool_broken(tmp_path: Path, key: str) -> None:
    with pytest.raises(ToolBroken, match=key):
        _hits(tmp_path, {"config.a": ""}, _drop(key))


def _entry(base: Entry, **values: object) -> Entry:
    return {key: value for key, value in {**base, **values}.items() if value is not None}


_GOOD_ALLOW, _GOOD_BUCKET = _allow(["gui"], WALL), _bucket("gui", WALL, *_same("aosr.gui.a"))


@pytest.mark.parametrize("change,word", [
    (_set(surprise="x"), "不認識的鍵"),
    (_set(allow=[_entry(_GOOD_ALLOW, reason="  ")]), "reason"),
    (_set(allow=[_entry(_GOOD_ALLOW, reason=None)]), "reason"),
    (_set(allow=[_entry(_GOOD_ALLOW, expires="2027-02-30")]), "2027-02-30"),
    (_set(allow=[_entry(_GOOD_ALLOW, expires="永遠")]), "永遠"),
    (_set(allow=[_entry(_GOOD_ALLOW, ticket=None)]), "五格"),
    (_set(allow=[_entry(_GOOD_ALLOW, ticket="之後")]), "不是 #票號"),
    (_set(allow=[_entry(_GOOD_ALLOW, note="多一格")]), "五格"),
    (_set(allow=[_entry(_GOOD_ALLOW, sources=[])]), "sources"),
    (_set(allow=[_GOOD_ALLOW, _GOOD_ALLOW]), "登記了兩次"),
    (_set(allow=[_allow(["config"], WALL)]), "不在 boundary_directions"),
    (_set(by_design=[_entry(_GOOD_BUCKET, reason="")]), "reason"),
    (_set(by_design=[_entry(_GOOD_BUCKET, expires="2027-06-30")]), "expires"),
    (_set(by_design=[_entry(_GOOD_BUCKET, readers=[])]), "readers"),
    (_set(by_design=[_entry(_GOOD_BUCKET, readers=["aosr.gui.a"])]), "看不懂"),
    (_set(by_design=[_entry(_GOOD_BUCKET, readers=_same("aosr.gui.a", "aosr.gui.a"))]), "重複"),
    (_set(by_design=[_entry(_GOOD_BUCKET, surprise="x")]), "surprise"),
    (_set(by_design=[_GOOD_BUCKET, _GOOD_BUCKET]), "登記了兩次"),
    (_set(by_design=[_GOOD_BUCKET], allow=[_GOOD_ALLOW]), "一條線只准有一種說法"),
    (_set(calculation_targets=["search -> aosr.reporting.result"],
          allow=[_allow(["search"], "aosr.reporting.result")]), "一條線只准有一種說法"),
    (_set(calculation_targets=["search -> aosr.reporting.result"] * 2), "重複"),
    (_set(calculation_targets=["search->aosr.reporting.result"]), "看不懂"),
    (_set(calculation_targets=[{"source": "search"}]), "字串 list"),
    (_set(direct_stage="M9"), "M9"),
    (_set(direct_score_modules=["aosr.gradient.material_gradient"]), "一支檔只准一組"),
    (_set(direct_new_modules=["aosr.gradient.nobody"]), "新檔沒有分組"),
])
def test_broken_card_is_tool_broken_not_green(tmp_path: Path, change: Change, word: str) -> None:
    with pytest.raises(ToolBroken) as caught:
        _hits(tmp_path, {**WALL_FILES, "gui.a": READS_WALL}, change)
    assert word in str(caught.value)


@pytest.mark.parametrize("declared", [[], ["allow", "surrogate_modules"]])
def test_empty_list_must_be_declared(tmp_path: Path, declared: list[str]) -> None:
    """名單空著卻沒講，或講了空其實不空：都是卡壞。"""
    picked = _tree(tmp_path, {"config.a": ""}, _set(declared_empty=declared), keep_declared=True)
    with pytest.raises(ToolBroken, match="declared_empty"):
        layers.check(tmp_path, picked)


def test_empty_scan_is_tool_broken(tmp_path: Path) -> None:
    with pytest.raises(ToolBroken, match="一支版控裡的 .py 都沒有"):
        _hits(tmp_path, {})
    picked = _tree(tmp_path / "vanished", {"config.a": ""}, _set())
    (tmp_path / "vanished" / _src("config.a")).unlink()
    with pytest.raises(ToolBroken, match="一支都讀不到"):
        layers.check(tmp_path / "vanished", picked)


# ── 八、真卡釘住的名冊（條數不釘，釘的是「誰」）────────────────────────────

SETTINGS = _real_settings()
FROZEN = {
    ("gradient", "aosr.reporting.display"): "endpoint_six_report holdout_score",
    ("search", "aosr.reporting.display"): "crossover_record labels modal_record report report_calibration "
    "report_comparison report_modal stage_one_post_check stage_one_post_check_report",
    ("search", "aosr.reporting.modal_diagnosis_readout"): "report_modal stage_one_post_check_report",
    ("search", "aosr.reporting.furniture_display"): "report",
    ("search", "aosr.reporting.low_frequency_display"): "report",
    ("gui", "aosr.physics.fem_reduced_store"): "gradient_jobs gradient_resumable gradient_same own_files surrogate_slots",
    ("gui", "aosr.physics.fem_reduced_receipt"): "gradient_jobs gradient_resumable own_files surrogate_slots",
    ("gui", "aosr.physics.wall_surfaces"): "construction_notes_view material_curves measured_view",
    ("gui", "aosr.physics.report_zone_seams"): "measured_view",
    ("gui", "aosr.physics.report_measured"): "measured_view",
    ("gui", "aosr.physics.furniture_paths"): "plan_objects",
    ("gui", "aosr.physics.three_lane_report_plan"): "zone_areas",
    ("gui", "aosr.physics.report_io"): "zone_result",
}
SHARED = {("gui", f"aosr.physics.{name}") for name in (
    "zone_fill", "report_surfaces", "report_plan", "report_furniture", "report_source", "report_research_text",
    "report_validation")} | {("gradient", "aosr.reporting.scheme"), ("search", "aosr.reporting.scheme"),
                             ("search", "aosr.reporting.room_prep_name")}
RETIRING = {f"aosr.{name}" for name in (
    "config.surrogate_training gradient.check_identity gradient.holdout_score gradient.patch_merge "
    "gradient.surrogate_build gradient.surrogate_scoring_change gradient.surrogate_training "
    "gradient.surrogate_validation_text physics.dense_threads physics.fem_reduced_build physics.fem_reduced_subspace "
    "gui.gradient_prepare gui.surrogate_builds gui.surrogate_reason gui.surrogate_slots gradient.surrogate_coverage "
    "gradient.surrogate_files gradient.surrogate_fixed_checks gradient.surrogate_guard gradient.surrogate_retired "
    "physics.fem_reduced_check physics.fem_reduced_jax physics.fem_reduced_receipt physics.fem_reduced_store").split()}


def test_real_card_shared_data_only_shrinks_and_keeps_its_dates() -> None:
    entries = setting_tables(SETTINGS, "allow")
    allow = {(source, setting_text(entry, "target")): setting_text(entry, "expires")
             for entry in entries for source in setting_strings(entry, "sources")}
    assert allow and allow.keys() <= SHARED
    for (_source, target), expires in allow.items():
        assert expires == ("2027-02-26" if target == "aosr.physics.zone_fill" else "2027-06-30")
    assert all(len(setting_strings(entry, "sources")) == 1 and entry["ticket"] == "#2206" for entry in entries)


def test_real_card_frozen_lines_only_name_the_original_readers() -> None:
    entries = by_design_entries(REAL, layers.BY_DESIGN_KEYS, CARD.as_posix())
    assert entries
    for entry in entries:
        source = setting_text(entry, "source")
        allowed = {f"aosr.{source}.{name}" for name in FROZEN[source, setting_text(entry, "target")].split()}
        assert {text.partition("=")[0] for text in setting_strings(entry, "readers")} <= allowed
        assert "expires" not in entry


def test_real_card_names_every_retiring_module_one_by_one() -> None:
    assert set(setting_strings(SETTINGS, "surrogate_modules")) == RETIRING
    mixed = {text.partition("=")[0] for text in setting_strings(SETTINGS, "surrogate_mixed")}
    assert mixed == {"aosr.config.fem_reduced", "aosr.gradient.fixed_candidates", "aosr.gradient.frequency_batch",
                     "aosr.physics.fem_reduced", "aosr.physics.fem_reduced_boundary", "aosr.reporting.fem_reduced_scheme"}
    listed = [item for key in layers.MAY_BE_EMPTY_KEYS for item in setting_strings(SETTINGS, key)]
    assert not [item for item in listed if "*" in item]


def test_real_card_borrowers_and_the_two_doors() -> None:
    assert set(setting_strings(SETTINGS, "scheme_borrowers")) == {
        f"aosr.gradient.{name}" for name in ("material_reach", "direct_start", "legacy_documents", "job_actions")}
    assert set(setting_strings(SETTINGS, "scheme_borrow_symbols")) == {
        "Scheme", "Scene", "load_scheme", "scheme_from_document"}
    assert set(setting_strings(SETTINGS, "direct_entries")) == {
        "aosr.gradient.cli", "aosr.gradient.worker", "aosr.gui.gradient_jobs", "aosr.gui.app"}
    assert setting_strings(SETTINGS, "identity_entries") == ["aosr.reporting.physics_stage"]
    assert setting_strings(SETTINGS, "direct_solver_public") == ["aosr.physics.direct_api"]
    assert setting_strings(SETTINGS, "direct_empty_stages") == ["M0", "K"]
    assert set(setting_strings(SETTINGS, "boundary_directions")) == {
        "gui -> physics", "gradient -> reporting", "search -> reporting"}
