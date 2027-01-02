"""四塊模組界線的考卷（#2207）：跨界線的三類登記、直解新檔的硬門、第四階段物理閉包的硬門。

樣本樹是 ``tmp_path`` 底下現寫的小樹，卡面拿**真卡**改幾格：直解名冊、分組與舊替身清單用的就是真的那一份，
所以這裡綠代表真卡上的名冊真的咬得到，不是只有假名單咬得到。跟版本比名冊的那幾題跟 ``git_sandbox`` 要樹。
"""
from __future__ import annotations

import ast
import copy
import json
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from pathlib import Path

import pytest

from governance.checks import layers_import_downward_only as layers
from governance.exit_codes import ToolBroken
from governance.layer_graph import FileNode, Known, file_node, module_name, relayed
from governance.loader import by_design_entries, setting_strings, setting_tables, setting_text
from tests.conftest import GitSandbox

REPO = Path(__file__).resolve().parents[1]
CARD = Path("governance/rules/layers-import-downward-only.toml")
REAL: dict[str, object] = tomllib.loads((REPO / CARD).read_text(encoding="utf-8"))
TODAY = date(2026, 12, 27)

Files = dict[str, str]  # 模組名（不含 aosr.）→ 內容；帶斜線的是網頁檔的路徑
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
    path = f"src/aosr/{name}" if "/" in name else f"src/aosr/{name.replace('.', '/')}.py"
    return f"{path}:{line}" if line else path


def _toml(value: object) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _bare_card() -> Card:
    """真卡，但三類登記、第四階段入口與已切換的網頁先拿掉、階段退回還沒有新檔的那一個：小樹自己要哪幾條就自己加。"""
    card = Card()
    for key in ("allow", "calculation_targets", "direct_reachable_old", "direct_static_entries", "identity_additions", "identity_entries",
                "surrogate_readers"):
        card.settings[key] = []
    card.settings["direct_stage"] = "M0"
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
    "scoring.scheme": "class Scheme:\n    pass\n\n\ndef plan_room() -> int:\n    return 1\n",
    START: "from aosr.physics.direct_api import solve\nfrom aosr.scoring.scheme import Scheme\nKEEP = (solve, Scheme)\n",
}


def _with_scheme(card: Card) -> None:
    card.settings["direct_reachable_old"] = ["aosr.scoring.scheme"]


def _reachable(*modules: str) -> Change:
    def change(card: Card) -> None:
        _with_scheme(card)
        card.settings["direct_reachable_old"] = ["aosr.scoring.scheme", *modules]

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


@pytest.mark.parametrize("key", ["greedy_seed", "batch"])
def test_mixed_settings_file_is_judged_by_its_retired_keys(tmp_path: Path, key: str) -> None:
    """設定檔本身不是程式：看讀它的那個設定類別還有沒有降階段的欄位。批量也是降階建模的，不能留。"""
    module = "aosr.config.fem_reduced"
    kept = "class Settings:\n    full_solve_max_relative_residual: float = 1e-9\n"
    files = {**CLEAN, "physics.direct_api": f"from {module} import Settings\nsolve = 1\n",
             "config.fem_reduced": f"{kept}    {key}: int = 1\n"}
    hits = _hits(tmp_path, files, _reachable())
    assert any("還沒抽乾淨的混合檔 " + module in hit and key in hit for hit in hits), hits
    files["config.fem_reduced"] = kept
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
    "aosr.reporting.result", "aosr.gradient.descent", "aosr.search.pick", "aosr.gui.app",
    "aosr.physics.report_anything", "aosr.geometry.report_anything", "aosr.physics.zone_fill", "aosr.physics.wall_surfaces", "aosr.scoring.six",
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
        card.settings["allow"] = [_allow(["gui"], "aosr.physics.zone_fill")]
        card.by_design = [_bucket("gui", WALL, *_same("aosr.gui.reader"))]

    hits = _hits(tmp_path, files, change)
    assert any(_src("physics.direct_api") + "（幾何／材料／求解）通得到 " + target in hit for hit in hits), hits


G = "aosr.gradient."


@pytest.mark.parametrize("source,target", [
    ("impedance_angles", G + "descent"),               # 評分回頭拿找法
    ("impedance_angles", G + "material_gradient_ledger"),
    ("impedance_angles", "aosr.physics.direct_api"),
    ("template_rounds", G + "direct_finish"),          # 找法拿工作與終點
    ("template_rounds", G + "gpu"),                    # 找法拿裝置
    ("descent", "aosr.physics.direct_api"),
    ("extra_depth", G + "material_gradient_ledger"),
    ("gpu", G + "search_steps"),                       # 卡上另列的禁走路：同在工作那一組，也不准回頭拿
])
@pytest.mark.parametrize("detour", [False, True], ids=["直接", "隔一層"])
def test_gradient_groups_flow_one_way(tmp_path: Path, source: str, target: str, detour: bool) -> None:
    rel = target.removeprefix("aosr.")
    step = "aosr.materials.bridge" if detour else target
    files = {"physics.direct_api": "x = 1\n", rel: "x = 1\n", "materials.bridge": f"from {target} import x\n",
             "gradient.direct_cache": f"from {G}{source} import x\n",
             f"gradient.{source}": f"from {step} import x\n"}
    hits = _hits(tmp_path, files, _set(forbidden_paths=[f"{G}gpu -> {G}search_steps"]))
    assert any(_src(f"gradient.{source}") in hit and f" {target}（" in hit for hit in hits), hits


def test_gradient_groups_in_the_right_direction_are_green(tmp_path: Path) -> None:
    files = {"physics.direct_api": "x = 1\n", "gradient.impedance_angles": "x = 1\n",
             "gradient.descent": f"from {G}impedance_angles import x\n",
             "gradient.material_gradient_loop": f"from {G}descent import x\nfrom {G}direct_start import y\n",
             "gradient.direct_start": "from aosr.physics.direct_api import x as y\n",
             "gradient.cli": f"from {G}material_gradient_loop import x\n"}
    assert _hits(tmp_path, files) == []


@pytest.mark.parametrize("inner", ["fem_slabs", "fem_adjoint", "gpu_factor"])
def test_only_the_public_door_leads_into_the_solver(tmp_path: Path, inner: str) -> None:
    files = {**CLEAN, f"physics.{inner}": "x = 1\n", START: CLEAN[START] + f"from aosr.physics.{inner} import x\n"}
    _only(_hits(tmp_path, files, _with_scheme), _src("gradient.direct_start", 4), f"內部求解檔 aosr.physics.{inner}")


@pytest.mark.parametrize("body,word", [
    ("from aosr.scoring.scheme import plan_room\n", "多拿了 ['plan_room']"),
    ("from aosr.scoring.scheme import *\n", "多拿了 ['*']"),
    ("from aosr.scoring import scheme\n", "多拿了 ['<整支>']"),
])
def test_borrower_takes_only_the_named_symbols(tmp_path: Path, body: str, word: str) -> None:
    _only(_hits(tmp_path, {**CLEAN, START: CLEAN[START] + body}, _with_scheme), _src(START, 2), word)


def test_other_new_files_may_not_borrow_the_scheme(tmp_path: Path) -> None:
    files = {**CLEAN, "gradient.direct_cache": "from aosr.scoring.scheme import Scheme\n"}
    _only(_hits(tmp_path, files, _with_scheme), _src("gradient.direct_cache", 1), "不准借 aosr.scoring.scheme")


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


# 正本逼著要有的每一格，逐格寫死：從檢查程式的鍵表推出來的話，那邊少一格這裡就跟著少考一題。
REQUIRED_KEYS = """
scheme_module direct_stage direct_role_package direct_stages direct_empty_stages allow
boundary_directions calculation_targets scheme_borrowers scheme_borrow_symbols
direct_new_modules direct_shared_modules direct_core_prefixes direct_name_prefixes direct_required_modules
direct_entries direct_reachable_old direct_solver_public direct_solver_internal direct_static_entries
direct_core_modules direct_score_modules direct_strategy_modules direct_work_modules direct_type_modules direct_outer_modules
core_forbidden strategy_forbidden forbidden_paths launch_declared
surrogate_modules surrogate_mixed surrogate_symbols surrogate_resources surrogate_strings
surrogate_setting_keys surrogate_readers identity_entries identity_additions
""".split()


@pytest.mark.parametrize("key", REQUIRED_KEYS)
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
    (_set(direct_score_modules=["aosr.gradient.descent"]), "一支檔只准一組"),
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


# ── 九、混合檔與降階設定鍵（R1 M1、M2）──────────────────────────────────────

DATA_FOLDER = "src/aosr/config/data"  # 替身那兩份設定檔已撤，這裡的樹是自編的
SMALL = "/".join((DATA_FOLDER, "fem_reduced.toml"))
TRAINING = "/".join((DATA_FOLDER, "surrogate_training.toml"))
READ = f"import tomllib\nDATA = tomllib.load(open('{SMALL}', 'rb'))\n"


@pytest.mark.parametrize("body,word", [
    (READ + "SEED = DATA['build']['greedy_seed']\n", "greedy_seed"),
    (READ + "COUNT = DATA['build']['batch']\n", "build.batch"),
    (READ + "COUNT = DATA['build'].get('batch')\n", "build.batch"),
    (READ + "PART = DATA['build']\nCOUNT = PART['batch']\n", "build.batch"),
    (READ + "STOP = DATA['plan_room']['stop_residual']\n", "stop_residual"),
    (READ + "ALL = dict(**DATA['build'])\n", "整節"),
    ("from types import SimpleNamespace\nMINE = SimpleNamespace(greedy_seed=7)\n", "greedy_seed"),
    ("def seed(settings: object) -> object:\n    return getattr(settings, 'greedy_seed')\n", "greedy_seed"),
    ("KEEP = {'svd_relative_cutoff': 1.0}\n", "svd_relative_cutoff"),
], ids=["兩層鍵", "批量", "get", "先取一節", "切角房那節", "整節倒走", "關鍵字", "getattr", "字典鍵"])
def test_retired_setting_keys_may_not_be_read_directly(tmp_path: Path, body: str, word: str) -> None:
    files = {**CLEAN, "physics.direct_api": body + "solve = 1\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any(_src("physics.direct_api") in hit and word in hit for hit in hits), hits


def test_retired_key_behind_an_attribute_chain_is_red(tmp_path: Path) -> None:
    """設定物件掛在模組底下、一路點下去拿：提供的那一支與讀的那一支都紅。"""
    module = "aosr.config.fem_reduced"
    files = {**CLEAN, "physics.direct_api": f"from {module.rpartition('.')[0]} import fem_reduced as m\nsolve = m.settings.greedy_seed\n",
             "config.fem_reduced": "from types import SimpleNamespace\nsettings = SimpleNamespace(greedy_seed=7)\n"}
    hits = _hits(tmp_path, files, _reachable(module))
    assert any(_src("physics.direct_api", 2) in hit and "greedy_seed" in hit for hit in hits), hits
    assert any("還沒抽乾淨的混合檔 " + module in hit for hit in hits), hits


def test_new_settings_file_may_not_bring_the_retired_keys_back(tmp_path: Path) -> None:
    """抽出來的完整解設定准留殘差上限與自己的批量；把降階的鍵搬過去就紅。"""
    clean = "class FullSolve:\n    full_solve_max_relative_residual: float = 1e-9\n    batch: int = 4\n"
    files = {**CLEAN, "physics.direct_api": "from aosr.config.full_solve import FullSolve\nsolve = FullSolve\n",
             "config.full_solve": clean}
    assert _hits(tmp_path, files, _with_scheme) == []
    files["config.full_solve"] = clean + "    greedy_seed: int = 1\n"
    hits = _hits(tmp_path / "again", files, _with_scheme)
    assert any(_src("config.full_solve", 4) in hit and "greedy_seed" in hit for hit in hits), hits


def test_shared_residual_limit_may_still_be_read(tmp_path: Path) -> None:
    body = (READ + "LIMIT = DATA['build']['full_solve_max_relative_residual']\nPART = DATA['build']\n"
            "AGAIN = PART['full_solve_max_relative_residual']\nOTHER = {'batch': 4}['batch']\nsolve = 1\n")
    assert _hits(tmp_path, {**CLEAN, "physics.direct_api": body}, _with_scheme) == []


def test_batch_of_another_settings_file_is_not_the_retired_one(tmp_path: Path) -> None:
    """完整解自己的設定也可以有一節 build、一格 batch；資料從降階那份設定轉手過來的才紅。"""
    module = "aosr.config.full_solve"
    reads = f"from {module} import DATA\nsolve = DATA['build']['batch']\n"
    own = READ.replace("fem_reduced.toml", "full_solve.toml")
    files = {**CLEAN, "physics.direct_api": reads, "config.full_solve": own + "COUNT = DATA['build']['batch']\n"}
    assert _hits(tmp_path / "own", files, _with_scheme) == []
    files["config.full_solve"] = READ
    hits = _hits(tmp_path / "lent", files, _with_scheme)
    assert any(_src("physics.direct_api", 2) in hit and "build.batch" in hit for hit in hits), hits


@pytest.mark.parametrize("module,name", [
    ("gradient.frequency_batch", "frequency_batch_for"),
    ("gradient.fixed_candidates", "_recheck"),
    ("physics.fem_reduced", "project"),
])
def test_reduction_entries_left_in_a_mixed_file_are_red(tmp_path: Path, module: str, name: str) -> None:
    files = {**CLEAN, module: f"def {name}(model: object) -> object:\n    return model\n",
             START: CLEAN[START] + f"import aosr.{module}\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any(f"還沒抽乾淨的混合檔 aosr.{module}" in hit and name in hit for hit in hits), hits


@pytest.mark.parametrize("module,body,word", [
    ("physics.fem_reduced", f"def safe() -> object:\n    return open('{TRAINING}')\n",
     "surrogate_training.toml"),
    ("physics.fem_reduced", f"def safe() -> object:\n    return open('{SMALL}')['build']['batch']\n", "build.batch"),
    ("gradient.frequency_batch", "class ReducedModel:\n    pass\n\n\ndef predict() -> type:\n    return ReducedModel\n",
     "ReducedModel"),
    ("gradient.frequency_batch", "ROUTE = '/api/gradient/prepare'\n", "/api/gradient/prepare"),
])
def test_mixed_file_obeys_the_common_bans_too(tmp_path: Path, module: str, body: str, word: str) -> None:
    """自己那張短表沒咬到，不等於乾淨：通用的符號、資源與路由禁令混合檔一樣要守。"""
    files = {**CLEAN, module: body, START: CLEAN[START] + f"import aosr.{module}\n"}
    hits = _hits(tmp_path, files, _reachable("aosr.physics.fem_reduced") if module.startswith("physics") else _with_scheme)
    assert any(_src(module) + ":" in hit and "新鏈上" in hit and word in hit for hit in hits), hits


@pytest.mark.parametrize("module,body", [
    ("aosr.physics.fem_reduced", "class FullOperators:\n    pass\n\n\ndef operators_digest() -> str:\n    return ''\n"),
    ("aosr.config.fem_reduced", "class FullSolveLimit:\n    full_solve_max_relative_residual: float = 1e-9\n"),
    ("aosr.gradient.frequency_batch", "GPU_MAX_FREQUENCY_BATCH = 12\n\n\ndef device_memory_budget() -> int:\n    return 1\n"),
    ("aosr.gradient.fixed_candidates", "def candidate_material_digest() -> str:\n    return ''\n"),
])
def test_stripped_mixed_file_keeps_its_shared_names(tmp_path: Path, module: str, body: str) -> None:
    rel = module.removeprefix("aosr.")
    files = {**CLEAN, rel: body, START: CLEAN[START] + f"import {module}\n"}
    change = _with_scheme if rel.startswith("gradient") else _reachable(module)
    assert _hits(tmp_path, files, change) == []


# ── 十、舊工作檔轉借、舊檔啟動（R1 M3、M4）─────────────────────────────────


def _display_on_top(*readers: str) -> Change:
    def change(card: Card) -> None:
        _with_scheme(card)
        card.by_design = [_bucket("gradient", "aosr.reporting.display", *_same(*readers))]

    return change


def test_old_work_file_may_not_lend_the_scheme(tmp_path: Path) -> None:
    files = {**CLEAN, "gradient.search_steps": "from aosr.scoring.scheme import plan_room\n",
             START: CLEAN[START] + "from .search_steps import plan_room\n"}
    borrowed, relayed = sorted(_hits(tmp_path, files, _with_scheme), reverse=True)
    assert _src("gradient.search_steps", 1) in borrowed and "不准借 aosr.scoring.scheme" in borrowed
    assert _src(START, 4) in relayed and "轉手拿到 aosr.scoring.scheme 的 plan_room" in relayed


def test_old_work_file_may_not_lend_a_frozen_line(tmp_path: Path) -> None:
    files = {**CLEAN, "reporting.display": "x = 1\n", "gradient.material_checks": "from aosr.reporting.display import x\n",
             START: CLEAN[START] + "from .material_checks import x\n"}
    _only(_hits(tmp_path, files, _display_on_top("aosr.gradient.material_checks")),
          _src("gradient.material_checks", 1), "不准借 aosr.reporting.display")


def test_entry_that_reaches_direct_code_may_not_lend_either(tmp_path: Path) -> None:
    files = {**CLEAN, "reporting.display": "x = 1\n", "gradient.material_checks": "from aosr.reporting.display import x\n",
             "gradient.cli": "from .direct_start import KEEP\nfrom .material_checks import x\n"}
    _only(_hits(tmp_path, files, _display_on_top("aosr.gradient.material_checks")),
          _src("gradient.material_checks", 1), "不准借 aosr.reporting.display")


def test_scheme_own_insides_and_the_page_layer_stay_legal(tmp_path: Path) -> None:
    """方案那一支自己怎麼寫照原來的層序核；網頁外層讀共用資料也不歸這一條管。"""
    files = {**CLEAN, "scoring.scheme": "from aosr.geometry.report_plan import x\nclass Scheme:\n    pass\n",
             "geometry.report_plan": "x = 1\n", "physics.zone_fill": "x = 1\n",
             "gui.app": "from aosr.gradient.direct_start import KEEP\nfrom aosr.physics.zone_fill import x\n"}

    def change(card: Card) -> None:
        _with_scheme(card)
        card.settings["allow"] = [_allow(["gui"], "aosr.physics.zone_fill")]

    assert _hits(tmp_path, files, change) == []


def test_old_helper_may_not_launch_the_layer_above(tmp_path: Path) -> None:
    files = {**CLEAN, "physics.direct_api": "from . import tool\nsolve = 1\n",
             "physics.tool": "import subprocess\nsubprocess.run(['python', '-m', 'aosr.scoring.scheme'])\n"}
    hits = _hits(tmp_path, files, _reachable("aosr.physics.tool"))
    assert any(_src("physics.direct_api") + "（幾何／材料／求解）通得到 aosr.scoring.scheme" in hit for hit in hits), hits


# ── 十一、腳本路徑、啟動目的、靜態檔（R1 M5）────────────────────────────────


@pytest.mark.parametrize("folders", ["src aosr gradient", ". aosr gradient", "gradient", ""],
                         ids=["整條", "點開頭", "上一層", "只有檔名"])
def test_script_path_counts_as_a_launch(tmp_path: Path, folders: str) -> None:
    path = "/".join((*folders.split(), "surrogate_build.py"))
    files = {**CLEAN, "gradient.surrogate_build": "",
             START: CLEAN[START] + f"import subprocess\nsubprocess.run(['python', '{path}'])\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    assert any("通得到舊替身 aosr.gradient.surrogate_build" in hit for hit in hits), hits


def test_stage_four_may_not_start_new_code_by_path(tmp_path: Path) -> None:
    files = {"physics.direct_api": "", "reporting.physics_stage":
             f"import subprocess\nsubprocess.run(['python', '{_src('physics.direct_api')}'])\n"}
    hits = _hits(tmp_path, files, _ENTRY_ON)
    assert any("物理閉包" in hit and "aosr.physics.direct_api" in hit for hit in hits), hits


LAUNCH = "import subprocess\n\n\ndef go(command: list[str]) -> None:\n    subprocess.run(command)\n"


def _declared(*rows: str) -> Change:
    def change(card: Card) -> None:
        _with_scheme(card)
        card.settings["launch_declared"] = list(rows)

    return change


@pytest.mark.parametrize("body", [
    LAUNCH, "import sys\nfrom subprocess import Popen as go\ngo([sys.executable, '-m', NAME])\n",
    "import os\nos.system(LINE)\n", "import subprocess, sys\nsubprocess.run([sys.executable, *REST])\n",
], ids=["參數傳進來", "模組名是變數", "整行文字", "後半段展開"])
def test_launch_without_a_visible_target_is_red(tmp_path: Path, body: str) -> None:
    files = {**CLEAN, START: CLEAN[START] + body}
    _only(_hits(tmp_path, files, _with_scheme), _src(START) + ":", "看不出目的")


@pytest.mark.parametrize("body", [
    "import subprocess\nsubprocess.run(['nvidia-smi', '-L'])\n",
    "import shutil, subprocess\nCOMMAND = shutil.which('nvidia-smi')\nsubprocess.run([COMMAND, '-L'])\n",
    "import subprocess, sys\nARGV = [sys.executable, '-m', 'aosr.gradient.worker', NAME]\nsubprocess.run(ARGV)\n",
    "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(1)'])\n",
], ids=["外部程式", "先找路徑", "寫明模組", "短程式"])
def test_launch_with_a_visible_target_is_green(tmp_path: Path, body: str) -> None:
    files = {**CLEAN, "gradient.worker": "", START: CLEAN[START] + body}
    assert _hits(tmp_path, files, _with_scheme) == []


def test_declared_launch_is_followed_to_its_real_target(tmp_path: Path) -> None:
    """登記目的不是放行：登記了就當成一條線往下追，追到舊替身照樣紅。"""
    files = {**CLEAN, "gradient.worker": "", START: CLEAN[START] + LAUNCH, "gradient.surrogate_build": ""}
    row = f"aosr.{START} -> "
    assert _hits(tmp_path / "clean", files, _declared(row + "aosr.gradient.worker")) == []
    hits = _hits(tmp_path / "bad", files, _declared(row + "aosr.gradient.surrogate_build"))
    assert any("通得到舊替身 aosr.gradient.surrogate_build" in hit for hit in hits), hits
    files[START] = CLEAN[START]
    _only(_hits(tmp_path / "stale", files, _declared(row + "aosr.gradient.worker")), "沒有看不出目的的啟動")


SITE = "/".join(("gui", "static"))  # 小樹裡的網頁檔都是現寫的，路徑用拼的，免得被當成真的引用
PAGE, NEW_PAGE, OLD_PAGE, OLD_CODE = (f"{SITE}/{name}" for name in ("new.js", "new.html", "index.html", "gradient.js"))


@pytest.mark.parametrize("body,word", [
    ('import "surrogate_reason.js";\n', "surrogate_reason.js"),
    ('fetch("/api/gradient/prepare");\n', "/api/gradient/prepare"),
    ("fetch(`/api/gradient/schemes/${name}/surrogate`);\n", "{name}/surrogate"),
])
@pytest.mark.parametrize("how", ["新鏈讀它", "卡上具名", "隔一頁"])
def test_static_files_on_the_new_chain_are_scanned(tmp_path: Path, body: str, word: str, how: str) -> None:
    files = {**CLEAN, PAGE: body}
    if how == "新鏈讀它":
        files[START] = CLEAN[START] + f"PAGE = '{PAGE}'\n"
    if how == "隔一頁":
        files[NEW_PAGE] = f'<script src="/{PAGE}"></script>\n'

    def change(card: Card) -> None:
        _with_scheme(card)
        if how != "新鏈讀它":
            name = PAGE if how == "卡上具名" else NEW_PAGE
            card.settings["direct_static_entries"] = [f"src/aosr/{name}"]

    hits = _hits(tmp_path, files, change)
    assert any(f"src/aosr/{PAGE}:1" in hit and word in hit for hit in hits), hits


def test_old_pages_nobody_switched_stay_as_they_are(tmp_path: Path) -> None:
    """還沒切換的舊頁、只在註解裡提到舊路由的新頁，都不紅；卡上點名的頁不在樹上就紅。"""
    files = {**CLEAN, OLD_PAGE: '<script src="surrogate_reason.js"></script>\n',
             OLD_CODE: 'fetch("/api/gradient/prepare");\n',
             "gui.app": f"from aosr.gradient.direct_start import KEEP\nPAGE = '{OLD_PAGE}'\n",
             PAGE: '// 以前走 /api/gradient/prepare\n/* surrogate_reason.js */\nfetch("/api/gradient/jobs");\n'}

    def change(card: Card) -> None:
        _with_scheme(card)
        card.settings["direct_static_entries"] = [f"src/aosr/{PAGE}"]

    assert _hits(tmp_path / "clean", files, change) == []
    files.pop(PAGE)
    _only(_hits(tmp_path / "gone", files, change), "direct_static_entries", "不在樹上")


# ── 十二、跟範圍起點比：新檔、新線、鎖住的讀者（R1 M6、M7）─────────────────


@dataclass
class History:
    """一棵有起點的樹：``start`` 落第一版並記成範圍起點，``now`` 換成第二版再跑一次檢查。"""

    sandbox: GitSandbox
    monkeypatch: pytest.MonkeyPatch

    def commit(self, files: Files, change: Change | None = None) -> str:
        for old in (self.sandbox.root / "src").rglob("*.*"):
            old.unlink()
        _tree(self.sandbox.root, files, change)
        self.sandbox.git("add", "-A")
        self.sandbox.git("commit", "--quiet", "--allow-empty", "-m", "一版")
        return self.sandbox.git("rev-parse", "HEAD").stdout.strip()

    def start(self, files: Files, change: Change | None = None) -> None:
        for name in ("AOSR_RANGE_HEAD", "GITHUB_EVENT_NAME"):
            self.monkeypatch.delenv(name, raising=False)
        self.monkeypatch.setenv("AOSR_RANGE_BASE", self.commit(files, change))

    def now(self, files: Files, change: Change | None = None) -> list[str]:
        self.commit(files, change)
        root = self.sandbox.root
        return layers.check(root, sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts))


@pytest.fixture
def history(git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch) -> History:
    return History(git_sandbox, monkeypatch)


STAGE: Files = {"reporting.physics_stage": "from aosr.physics.solver import x\n", "physics.solver": "x = 1\n",
                "physics.idle": "x = 1\n"}
_READS_HELPER = "from aosr.physics import helper\nfrom aosr.physics.solver import x\n"


@pytest.mark.parametrize("entry", [
    _READS_HELPER, "from aosr.physics.solver import x\nARGV = ['-m', 'aosr.physics.helper']\n",
    "from aosr.physics.solver import x\nfrom aosr.physics.idle import x as y\n",
], ids=["匯入新檔", "啟動新檔", "接到舊的別支"])
def test_stage_four_closure_grows_only_by_registration(history: History, entry: str) -> None:
    """名字再普通的新檔也一樣：進了第四階段的物理那一串就要先登記。"""
    history.start(STAGE, _ENTRY_ON)
    after = {**STAGE, "physics.helper": "def solve_slabs() -> int:\n    return 1\n", "reporting.physics_stage": entry}
    added = "aosr.physics.idle" if "idle" in entry else "aosr.physics.helper"
    _only(history.now(after, _ENTRY_ON), "物理閉包", added, "identity_additions")
    assert history.now(after, _set(identity_entries=[ENTRY], identity_additions=[added])) == []
    _only(history.now(STAGE, _set(identity_entries=[ENTRY], identity_additions=[added])), added, "沒有進")


def test_files_the_main_line_brought_are_not_ours(history: History) -> None:
    """雲端簽出的是合併結果：主線自己新增的檔不算這一支的新檔。"""
    history.start(STAGE, _ENTRY_ON)
    git = history.sandbox.git
    git("checkout", "--quiet", "-b", "mine")
    mine = history.commit({**STAGE, "config.note": ""}, _ENTRY_ON)
    git("checkout", "--quiet", "main")
    grown = {**STAGE, "physics.helper": "x = 1\n", "reporting.physics_stage": _READS_HELPER}
    history.monkeypatch.setenv("AOSR_RANGE_BASE", history.commit(grown, _ENTRY_ON))
    history.monkeypatch.setenv("AOSR_RANGE_HEAD", mine)
    git("merge", "--quiet", "--no-edit", "mine")
    assert history.now({**grown, "config.note": ""}, _ENTRY_ON) == []


OLD_RUN: Files = {**CLEAN, "gradient.search_steps": "x = 1\n", "physics.tool": "x = 1\n",
                  START: CLEAN[START] + "from .search_steps import x\n"}


@pytest.mark.parametrize("target", ["helper", "tool"], ids=["全新的檔", "舊檔新用法"])
def test_old_file_on_the_direct_chain_may_not_grow_unclassified_lines(history: History, target: str) -> None:
    history.start(OLD_RUN, _with_scheme)
    after = {**OLD_RUN, "physics.helper": "x = 1\n", "gradient.search_steps": f"from aosr.physics.{target} import x\n"}
    _only(history.now(after, _with_scheme), _src("gradient.search_steps", 1), f"aosr.physics.{target}", "沒有分類")
    assert history.now(after, _reachable(f"aosr.physics.{target}")) == []


def test_lines_that_were_already_there_are_not_new(history: History) -> None:
    before = {**OLD_RUN, "gradient.search_steps": "from aosr.physics.tool import x\n"}
    history.start(before, _with_scheme)
    assert history.now({**before, "gradient.search_steps": "# 改字\nfrom aosr.physics.tool import x\n"}, _with_scheme) == []


SCHEME_FILE = "aosr.reporting.fem_reduced_scheme"
READERS = ("cli", "endpoint_run", "run", "surrogate_build", "surrogate_guard")
LOCKED = [f"{SCHEME_FILE} -> aosr.gradient.{name}=aosr.gradient.{name}" for name in READERS]
READS_OPERATORS = f"from {SCHEME_FILE} import export_operators\n"
OLD_SIDE: Files = {"reporting.fem_reduced_scheme": "def export_operators() -> int:\n    return 1\n",
                   **{f"gradient.{name}": READS_OPERATORS for name in READERS}}


def _locked(*rows: str, roles: Iterable[str] = ()) -> Change:
    def change(card: Card) -> None:
        card.settings["calculation_targets"] = [f"gradient -> {SCHEME_FILE}"]
        card.settings["surrogate_readers"] = [*LOCKED, *rows]
        card.settings["direct_work_modules"] = [*setting_strings(card.settings, "direct_work_modules"), *roles]

    return change


@pytest.mark.parametrize("files,word", [
    ({"gradient.new_reader": READS_OPERATORS, "gradient.cli": READS_OPERATORS + "from .new_reader import export_operators as e\n"},
     SCHEME_FILE),
    ({"gradient.alternative": "from .surrogate_build import export_operators\n",
      "gradient.cli": READS_OPERATORS + "from .alternative import export_operators as e\n"}, "aosr.gradient.surrogate_build"),
], ids=["第二百三十七條", "換檔名轉回舊替身"])
def test_new_reader_of_the_old_surrogate_is_red(history: History, files: Files, word: str) -> None:
    """分好組、登記成合法的計算下行也沒用：舊替身不准再長新讀者。"""
    name = "aosr." + next(iter(files))
    history.start(OLD_SIDE, _locked())
    for roles in ((), (name,)):
        hits = history.now({**OLD_SIDE, **files}, _locked(roles=roles))
        assert any(_src(name.removeprefix("aosr."), 1) in hit and word in hit and "舊替身" in hit for hit in hits), hits
        assert any(name in hit and "沒有分組" in hit for hit in hits) is not bool(roles), hits


def test_split_reader_takes_over_by_registration(history: History) -> None:
    """拆檔：承接檔寫明是接誰的才准；冒名（原讀者本來就沒在讀）照樣紅。"""
    history.start(OLD_SIDE, _locked())
    after = {**OLD_SIDE, "gradient.run_part": READS_OPERATORS}
    heir = f"{SCHEME_FILE} -> aosr.gradient.{{}}=aosr.gradient.run_part"
    roles = ("aosr.gradient.run_part",)
    assert history.now(after, _locked(heir.format("run"), roles=roles)) == []
    hits = history.now(after, _locked(heir.format("run_part"), roles=roles))
    assert any("原讀者 aosr.gradient.run_part" in hit for hit in hits), hits


def test_locked_target_names_every_reader(tmp_path: Path) -> None:
    assert _hits(tmp_path / "all", OLD_SIDE, _locked()) == []
    extra = {**OLD_SIDE, "gradient.report": READS_OPERATORS}
    hits = _hits(tmp_path / "extra", extra, _locked())
    assert any(_src("gradient.report", 1) in hit and "沒有登記這個讀者" in hit for hit in hits), hits
    gone = {**OLD_SIDE, "gradient.run": "x = 1\n"}
    _only(_hits(tmp_path / "gone", gone, _locked()), "aosr.gradient.run", "已經不拿它")
    hits = _hits(tmp_path / "open", OLD_SIDE, _set(calculation_targets=[f"gradient -> {SCHEME_FILE}"], surrogate_readers=[]))
    assert len(hits) == len(READERS), hits


def test_old_file_may_turn_to_a_shared_part_without_registration(history: History) -> None:
    """抽出來的共用件：舊檔單向改用它是核准過的做法，不算沒分類的新線。"""
    history.start(OLD_SIDE, _locked())
    after = {**OLD_SIDE, "physics.patch_impedance": "value = 1\n",
             "gradient.run": READS_OPERATORS + "from aosr.physics.patch_impedance import value\n"}
    assert history.now(after, _locked()) == []


def test_new_file_nobody_guards_is_said_out_loud(history: History, capsys: pytest.CaptureFixture[str]) -> None:
    """跟哪一道門都沒關係的新檔不擋，但要印出名字，不准默默當成舊檔。"""
    history.start(STAGE, _ENTRY_ON)
    assert history.now({**STAGE, "gui.fresh": ""}, _ENTRY_ON) == []
    assert "aosr.gui.fresh" in capsys.readouterr().err


def test_new_static_page_may_not_call_the_old_routes(history: History) -> None:
    old = {**CLEAN, OLD_CODE: 'fetch("/api/gradient/prepare");\n'}
    history.start(old, _with_scheme)
    assert history.now(old, _with_scheme) == []
    _only(history.now({**old, PAGE: 'fetch("/api/gradient/prepare");\n'}, _with_scheme), f"src/aosr/{PAGE}:1")


@pytest.mark.parametrize("change", [
    _set(calculation_targets=[f"gui -> {WALL}"]), _set(allow=[_allow(["gui"], WALL)]),
], ids=["改列計算目的", "改列共用資料"])
def test_frozen_line_may_not_change_its_class_while_it_lives(history: History, change: Change) -> None:
    """換一支檔來拿、同時把凍結桶改列別類：總數一樣，照樣紅。"""
    history.start({**WALL_FILES, "gui.old": READS_WALL}, _set(by_design=[_bucket("gui", WALL, *_same("aosr.gui.old"))]))
    _only(history.now({**WALL_FILES, "gui.fresh": READS_WALL}, change), f"凍結線 gui -> {WALL}", "不准")


def test_frozen_line_retires_only_when_nobody_reads_it(history: History) -> None:
    history.start({**WALL_FILES, "gui.old": READS_WALL}, _set(by_design=[_bucket("gui", WALL, *_same("aosr.gui.old"))]))
    assert history.now({**WALL_FILES, "gui.old": ""}) == []


def test_every_changed_heir_is_listed_for_review(history: History, capsys: pytest.CaptureFixture[str]) -> None:
    """一拆多：每一位承接者的變動都要印出來，不准只剩最後一位。"""
    files = {**WALL_FILES, **{f"gui.{name}": READS_WALL for name in ("a", "b", "c")}}

    def heirs(*names: str) -> Change:
        return _set(by_design=[_bucket("gui", WALL, *(f"aosr.gui.a=aosr.gui.{name}" for name in names))])

    history.start({**files, "gui.c": ""}, heirs("a", "b"))
    assert history.now({**files, "gui.a": ""}, heirs("c", "b")) == []
    said = capsys.readouterr().err
    assert "aosr.gui.c" in said and "換了承接檔" in said


# ── 十三、第二輪複審的八項（R2-1～R2-8）──────────────────────────────────────

BOTH = READ + f"OTHER = tomllib.load(open('{SMALL.replace('fem_reduced', 'full_solve')}', 'rb'))\n"
PICK = "def pick(cfg: dict) -> int:\n    return cfg['build']['batch']\n"


@pytest.mark.parametrize("body,word", [
    ("PART = DATA['build']\nCOUNT = PART['batch']\nPART = DATA['plan_room']\n", "build.batch"),
    ("COUNT = DATA['build'].setdefault('batch', 1)\n", "build.batch"),
    ("COUNT = DATA['build'].__getitem__('batch')\n", "build.batch"),
    ("COUNT = DATA['build'].pop('batch', 1)\n", "build.batch"),
    ("COUNT = DATA['build'].popitem()\n", "整節"),
    ("match DATA:\n    case {'build': {'batch': n}}:\n        COUNT = n\n", "build.batch"),
    (PICK + "COUNT = pick(DATA)\n", "build.batch"),
    ("def go() -> int:\n    PART = DATA['build']\n    return PART['batch']\nPART = OTHER['build']\n", "build.batch"),
], ids=["變數後來換人", "setdefault", "雙底線取鍵", "pop", "不認得的呼叫", "match", "同檔傳參數", "函式裡同名"])
def test_retired_key_is_traced_through_scope_and_order(tmp_path: Path, body: str, word: str) -> None:
    hits = _hits(tmp_path, {**CLEAN, "physics.direct_api": BOTH + body + "solve = 1\n"}, _with_scheme)
    assert hits and all(_src("physics.direct_api") in hit and word in hit for hit in hits), hits


def test_retired_key_is_traced_across_one_call(tmp_path: Path) -> None:
    """設定在甲檔打開、傳給乙檔的函式去讀：紅在真的讀那一格的乙檔；傳別份設定進去就不紅。"""
    files = {**CLEAN, "physics.picker": PICK}
    for name, source in (("lent", "DATA"), ("own", "OTHER")):
        files["physics.direct_api"] = BOTH + f"from aosr.physics.picker import pick\nsolve = pick({source})\n"
        hits = _hits(tmp_path / name, files, _reachable("aosr.physics.picker"))
        if source == "DATA":
            _only(hits, _src("physics.picker", 2), "build.batch")
        else:
            assert hits == []


def test_two_settings_in_one_file_are_told_apart(tmp_path: Path) -> None:
    """同一支檔開兩份設定：從降階那份只拿殘差上限、批量拿的是完整解自己那份，合法。"""
    body = BOTH + "LIMIT = DATA['build']['full_solve_max_relative_residual']\nCOUNT = OTHER['build']['batch']\n"
    body += "PART = DATA['plan_room']\nPART = OTHER['build']\nAGAIN = PART.get('batch')\nsolve = 1\n"
    assert _hits(tmp_path, {**CLEAN, "physics.direct_api": body}, _with_scheme) == []


@pytest.mark.parametrize("name,red", [("DATA", True), ("OTHER", False)])
def test_shared_loader_does_not_mix_up_its_callers(tmp_path: Path, name: str, red: bool) -> None:
    """大家共用一支讀檔函式：開的是降階那份才算，別份從同一支函式出來不會被牽連。"""
    loader = "import tomllib\ndef load(path: str) -> dict:\n    with open(path, 'rb') as file:\n        return tomllib.load(file)\n"
    opened = BOTH.replace("tomllib.load(open(", "load((").replace("import tomllib", "from aosr.config.loader import load")
    body = opened.replace(", 'rb')", ")") + f"solve = {name}['build']['batch']\n"
    hits = _hits(tmp_path, {**CLEAN, "config.loader": loader, "physics.direct_api": body}, _reachable("aosr.config.loader"))
    if red:
        _only(hits, _src("physics.direct_api", 4), "build.batch")
    else:
        assert hits == []


def test_file_and_folder_of_the_same_name_are_red(tmp_path: Path) -> None:
    files = {"physics.report_io": "x = 1\n", "physics.report_io.__init__": "x = 2\n"}
    _only(_hits(tmp_path, files), _src("physics.report_io"), _src("physics.report_io.__init__"), "同一個模組名")


@pytest.mark.parametrize("files,word", [
    ({"gradient.fresh.__init__": "def solve() -> int:\n    return 1\n", START: CLEAN[START] + "from .fresh import solve as s\n"},
     "aosr.gradient.fresh"),
    ({"physics.helper": "def solve_slabs() -> int:\n    return 1\n", "physics.bridge.__init__": "from ..helper import solve_slabs\n",
      START: CLEAN[START] + "from aosr.physics.bridge import solve_slabs\n"}, "aosr.physics.bridge"),
], ids=["新的資料夾入口", "資料夾入口轉手"])
def test_package_door_with_content_counts_as_a_file(history: History, files: Files, word: str) -> None:
    """資料夾入口檔裡有東西就是一支檔；只有說明文字的照舊不管。"""
    history.start(CLEAN, _with_scheme)
    hits = history.now({**CLEAN, **files}, _with_scheme)
    assert any(word in hit or _src(word.removeprefix("aosr.") + ".__init__") in hit for hit in hits), hits
    blank = {name: '"""說明。"""\nfrom __future__ import annotations\n' for name in files if name.endswith("__init__")}
    assert history.now({**CLEAN, **blank}, _with_scheme) == []


VIA = "from aosr.gradient.endpoint_run import "


@pytest.mark.parametrize("name", ["gui.fresh", "gui.app"], ids=["新檔", "掛在舊檔上"])
@pytest.mark.parametrize("body", [
    VIA + "export_operators\n", VIA + "*\n",
    "from aosr.gradient import endpoint_run\nX = endpoint_run.export_operators\n",
    "def late() -> None:\n    from aosr.gui.relay import again\n",
], ids=["具名", "整包", "點屬性", "轉兩手"])
def test_relayed_surrogate_still_has_a_new_reader(history: History, name: str, body: str) -> None:
    """舊檔原封不動轉出來的替身：拿轉手的那個名字，一樣是舊替身的新讀者。"""
    before = {**OLD_SIDE, "gui.app": "x = 1\n", "gui.relay": VIA + "export_operators as again\n"}
    history.start(before, _locked())
    hits = history.now({**before, name: body}, _locked())
    assert hits and all(_src(name) + ":" in hit and SCHEME_FILE in hit and "舊替身" in hit for hit in hits), hits


def test_old_relays_and_plain_new_files_stay_green(history: History) -> None:
    before = {**OLD_SIDE, "gui.app": VIA + "export_operators\n", "gradient.endpoint": "def plain() -> int:\n    return 1\n"}
    history.start(before, _locked())
    after = {**before, "gui.app": "# 改字\n" + VIA + "export_operators\n", "gui.fresh": "from aosr.gradient.endpoint import plain\n"}
    assert history.now(after, _locked()) == []


@pytest.mark.parametrize("word", ["surrogate_training.toml", "surrogate_reason.js"])
def test_new_file_off_the_chain_may_not_read_retired_resources(history: History, word: str) -> None:
    history.start(CLEAN, _with_scheme)
    _only(history.now({**CLEAN, "gui.harmless": f"PATH = 'data/{word}'\n"}, _with_scheme), _src("gui.harmless", 1), word)


def test_borrowing_and_launching_the_scheme_are_both_seen(tmp_path: Path) -> None:
    body = "import subprocess\nsubprocess.run(['python', '-m', 'aosr.scoring.scheme'])\n"
    _only(_hits(tmp_path, {**CLEAN, START: CLEAN[START] + body}, _with_scheme), _src(START, 2), "多拿了 ['<整支>']")


@pytest.mark.parametrize("name,symbol,red", [
    ("direct_cache", "plan_room", True), ("search_steps", "plan_room", True), ("search_steps", "Scheme", True),
    ("direct_start", "plan_room", True), ("direct_start", "Scheme", False),
])
def test_scheme_through_another_report_file_is_still_the_scheme(tmp_path: Path, name: str, symbol: str, red: bool) -> None:
    """直解的工作檔、它走得到的舊檔，隔一支報表檔去拿方案：跟直接拿同一個規矩。"""
    files = {**CLEAN, "reporting.validation": "from aosr.scoring.scheme import Scheme, plan_room\n", "gradient.search_steps": ""}
    files[START] += "from .search_steps import anything\n"
    files[f"gradient.{name}"] = files.get(f"gradient.{name}", "") + f"from aosr.reporting.validation import {symbol}\n"

    def change(card: Card) -> None:
        _reachable("aosr.reporting.validation")(card)
        card.settings["calculation_targets"] = ["gradient -> aosr.reporting.validation"]

    hits = _hits(tmp_path, files, change)
    if red:
        _only(hits, _src(f"gradient.{name}") + ":", "aosr.scoring.scheme", symbol)
    else:
        assert hits == []


FOLDER = "/".join(("src", "aosr"))
FROM_REPORTS = f", cwd='{FOLDER}/reporting')\n"


@pytest.mark.parametrize("tail", [
    f"'{FOLDER}/physics/../{{0}}/{{1}}.py'])\n", f"'{FOLDER}/./{{0}}/{{1}}.py'])\n",
    "'../{0}/{1}.py']" + FROM_REPORTS, f"'-m', '{{1}}'], cwd='{FOLDER}/{{0}}')\n", "'-c', 'from aosr.{0} import {1}'])\n", "'-Ic', CODE.strip()] + REST)\n",
], ids=["中間往上", "中間一點", "換了工作目錄", "到資料夾裡跑模組", "短程式", "看不出的短程式"])
def test_script_path_and_inline_code_are_resolved(tmp_path: Path, tail: str) -> None:
    """路徑先消掉上一層與工作目錄再認；``-c`` 的短程式剖開來看它拿誰。兩道門都要。"""
    run = "import subprocess\nsubprocess.run(['python', "
    hidden = "CODE" in tail
    first = {**CLEAN, "gradient.surrogate_build": "", START: CLEAN[START] + run + tail.format("gradient", "surrogate_build")}
    hits = _hits(tmp_path / "first", first, _with_scheme)
    assert any(("看不出目的" if hidden else "通得到舊替身 aosr.gradient.surrogate_build") in hit for hit in hits), hits
    second = {"physics.direct_api": "", "reporting.physics_stage": run + tail.format("physics", "direct_api")}
    if not hidden:
        hits = _hits(tmp_path / "second", second, _ENTRY_ON)
        assert any("物理閉包" in hit and "aosr.physics.direct_api" in hit for hit in hits), hits


def test_inline_code_obeys_the_same_bans(tmp_path: Path) -> None:
    code = f"import tomllib; print(tomllib.load(open('{SMALL}', 'rb'))['build']['batch'])"
    files = {**CLEAN, START: CLEAN[START] + f'import subprocess\nsubprocess.run(["python", "-c", "{code}"])\n'}
    _only(_hits(tmp_path / "read", files, _with_scheme), _src(START), "build.batch")
    files[START] = CLEAN[START] + "import subprocess\nsubprocess.run(['python', '-c', 'def ('])\n"
    _only(_hits(tmp_path / "broken", files, _with_scheme), _src(START, 5), "看不出目的")


@pytest.mark.parametrize("argv,red", [
    ("'-W', 'ignore', NAME", True), ("'-X', 'utf8', NAME", True), ("'--check-hash-based-pycs', 'always', NAME", True),
    ("'-W', 'ignore', '-m', 'aosr.gradient.worker'", False), ("'-Wignore', '-X', 'utf8', '-c', 'print(1)'", False),
])
def test_interpreter_options_eat_their_own_value(tmp_path: Path, argv: str, red: bool) -> None:
    files = {**CLEAN, "gradient.worker": "", START: CLEAN[START] + f"import subprocess\nsubprocess.run(['python', {argv}])\n"}
    hits = _hits(tmp_path, files, _with_scheme)
    if red:
        _only(hits, _src(START, 5), "看不出目的")
    else:
        assert hits == []


NAMESAKE = "command = ['nvidia-smi', '-L']\ndef probe() -> None:\n    command = ['nvidia-smi']\n    subprocess.run(command)\n"


def test_argument_does_not_borrow_a_namesake(history: History) -> None:
    """別支函式裡、或檔案最上層同名的變數看得出目的，不代表這支函式的參數也看得出；新增一列一樣的也算新的。"""
    before = {**CLEAN, "gradient.cli": "import subprocess\n" + NAMESAKE}
    history.start(before, _with_scheme)
    fresh = "def new_task(command: list[str]) -> None:\n    subprocess.run(command)\n"
    once = {**before, "gradient.cli": before["gradient.cli"] + fresh}
    _only(history.now(once, _with_scheme), _src("gradient.cli", 7), "看不出目的")
    history.start(once, _with_scheme)
    assert history.now(once, _with_scheme) == []
    assert history.now({**once, "gradient.cli": once["gradient.cli"] + fresh.replace("new_task", "again")}, _with_scheme)


def test_outer_entry_that_touches_direct_code_shows_its_launches(history: History) -> None:
    uses = "from aosr.gradient.direct_start import KEEP\n"
    history.start({**CLEAN, "gui.app": "x = 1\n"}, _with_scheme)
    _only(history.now({**CLEAN, "gui.app": uses + LAUNCH}, _with_scheme), _src("gui.app", 6), "看不出目的")
    history.start({**CLEAN, "gui.app": LAUNCH}, _with_scheme)
    assert history.now({**CLEAN, "gui.app": uses + LAUNCH}, _with_scheme) == []


@pytest.mark.parametrize("call,red", [
    ('"/api/gradient/schemes/demo/surrogate/plan"', True), ('"/api/gradient/schemes/" + name + "/surrogate"', True),
    ('"/api/gradient/surrogates/demo/stop"', True), ('"/api/gradient/jobs"', False),
    ('"/api/gradient/schemes/demo/plan"', False),
])
def test_filled_in_route_is_the_same_route(tmp_path: Path, call: str, red: bool) -> None:
    """路由裡 ``{name}`` 那一段填了真的名字、或用加號接起來，還是同一條；程式與網頁檔都算。"""
    page = {**CLEAN, PAGE: f"fetch({call});\n", START: CLEAN[START] + f"PAGE = '{PAGE}'\n"}
    code = {**CLEAN, START: CLEAN[START] + f"def ask(name: str) -> str:\n    return {call}\n"}
    for name, files, where in (("page", page, f"{FOLDER}/{PAGE}:1"), ("code", code, _src(START, 5))):
        hits = _hits(tmp_path / name, files, _with_scheme)
        assert bool(hits) is red and all(where in hit and "surrogate" in hit for hit in hits), hits


# ── 十四、真卡釘住的名冊（釘的是「誰」；凍結線連「哪幾桶」都釘）──────────────

SETTINGS = _real_settings()
FROZEN = {
    ("search", "aosr.reporting.display"): "crossover_record labels modal_record report report_calibration "
    "report_comparison report_modal stage_one_post_check stage_one_post_check_report",
    ("search", "aosr.reporting.modal_diagnosis_readout"): "report_modal stage_one_post_check_report",
    ("search", "aosr.reporting.furniture_display"): "report",
    ("search", "aosr.reporting.low_frequency_display"): "report",
    ("gui", "aosr.physics.wall_surfaces"): "construction_notes_view material_curves measured_view",
    ("gui", "aosr.physics.report_zone_seams"): "measured_view",
    ("gui", "aosr.physics.report_measured"): "measured_view",
    ("gui", "aosr.physics.furniture_paths"): "plan_objects",
    ("gui", "aosr.physics.three_lane_report_plan"): "zone_areas",
    ("gui", "aosr.physics.report_io"): "zone_result",
}
# #2206 搬完的共用資料：舊家 → 新家。一支拆兩半的（report_facts）舊檔留著能量基準那一半，另外判。
MOVED = {f"aosr.physics.{name}": f"aosr.geometry.{name}" for name in (
    "zone_fill", "report_surfaces", "report_plan", "report_furniture", "report_source", "report_research_text",
    "report_validation", "source_axis")} | {
        f"aosr.reporting.{name}": f"aosr.scoring.{name}" for name in ("scheme", "side_panels", "room_prep_name")}
NEW_HOMES = {*MOVED.values(), "aosr.geometry.report_facts", "aosr.geometry.report_whole_walls"}
RETIRING = {f"aosr.{name}" for name in (
    "config.surrogate_training gradient.check_identity gradient.holdout_score gradient.patch_merge "
    "gradient.surrogate_build gradient.surrogate_scoring_change gradient.surrogate_training "
    "gradient.surrogate_validation_text physics.dense_threads physics.fem_reduced_build physics.fem_reduced_subspace "
    "gui.gradient_prepare gui.surrogate_builds gui.surrogate_reason gui.surrogate_slots gradient.surrogate_coverage "
    "gradient.surrogate_files gradient.surrogate_fixed_checks gradient.surrogate_guard gradient.surrogate_retired "
    "physics.fem_reduced_check physics.fem_reduced_jax physics.fem_reduced_receipt physics.fem_reduced_store").split()}


@cache
def _real_graph() -> dict[str, FileNode]:
    paths = {path.relative_to(REPO).as_posix(): path for path in (REPO / "src/aosr").rglob("*.py")}
    known = Known.of(module_name(rel, SETTINGS)[0] for rel in paths)
    nodes = [file_node(ast.parse(path.read_text(encoding="utf-8")), rel, SETTINGS, known) for rel, path in paths.items()]
    return {node.name: node for node in nodes}


def test_real_card_keeps_no_misplaced_shared_data() -> None:
    """放錯資料夾的共用資料十筆搬完、歸零（#2206 第二批）；空著也要在卡上明講，方案的登記跟著新家走。"""
    assert setting_strings(SETTINGS, "allow") == []
    assert "allow" in setting_strings(SETTINGS, "declared_empty")
    assert setting_text(SETTINGS, "scheme_module") == "aosr.scoring.scheme"
    assert "aosr.geometry.report_" in setting_strings(SETTINGS, "core_forbidden")


def test_moved_shared_data_has_one_home_and_is_read_straight_from_it() -> None:
    """真樹：舊檔不在、新家在，沒有人再走舊名字（匯入或啟動都算），也沒有一支檔替新家轉手，讓上層繞回原來的資料夾去拿。"""
    graph = _real_graph()
    assert not MOVED.keys() & graph.keys()
    assert NEW_HOMES <= graph.keys()
    old = [(name, target) for name, node in sorted(graph.items()) for target in sorted({*node.imports, *node.launches} & MOVED.keys())]
    assert old == []
    detours = [(name, *origin) for name, node in sorted(graph.items()) for origin in sorted(relayed(node, graph)) if origin[0] in NEW_HOMES]
    assert detours == []
    handed_on = [(name, alias.name) for name, node in sorted(graph.items()) for tree in node.trees for item in ast.walk(tree)
                 if isinstance(item, ast.ImportFrom) and item.module in NEW_HOMES for alias in item.names if alias.asname == alias.name]
    assert handed_on == []


def test_split_facts_file_keeps_no_second_copy() -> None:
    """一支拆兩半（決策紙指著舊路徑）：同一個名字只准一邊有，網頁與搜尋只拿幾何那一半。"""
    graph = _real_graph()
    energy, shared = graph["aosr.physics.report_facts"], graph["aosr.geometry.report_facts"]
    assert energy.symbols and not energy.symbols.keys() & shared.symbols.keys()
    readers = {name for name, node in graph.items() if "aosr.physics.report_facts" in node.imports}
    assert readers and {name.split(".")[1] for name in readers} == {"physics"}


def test_direct_side_still_borrows_only_the_scheme() -> None:
    """名單歸零之後，檢查程式認不出搬走的那幾支是「共用資料」。整個梯度資料夾（新檔、舊的工作、找法、評分、純型別都算）
    照舊只准名冊上那七支拿方案，其餘搬走的一支都不碰；匯入跟啟動都算。"""
    gates = layers._gates(REAL, SETTINGS, CARD.as_posix())
    borrowed = {(name, target) for name, node in _real_graph().items() if gates.top(name) == "gradient"
                for target in {*node.imports, *node.launches} & NEW_HOMES}
    assert borrowed == {(name, "aosr.scoring.scheme") for name in setting_strings(SETTINGS, "scheme_borrowers")}


def test_real_card_frozen_lines_only_name_the_original_readers() -> None:
    entries = by_design_entries(REAL, layers.BY_DESIGN_KEYS, CARD.as_posix())
    # 桶一個都不准少、也不准改列別類：整桶真的歸零要撤，連這裡一起改、一起送審。
    assert {(setting_text(entry, "source"), setting_text(entry, "target")) for entry in entries} == set(FROZEN)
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
        f"aosr.gradient.{name}" for name in (
            "direct_plan", "direct_start", "legacy_documents", "job_actions", "direct_finish", "formal_04",
            "direct_reach")}
    assert set(setting_strings(SETTINGS, "scheme_borrow_symbols")) == {
        "Scheme", "Scene", "load_scheme", "scheme_from_document"}
    assert set(setting_strings(SETTINGS, "direct_entries")) == {
        "aosr.gradient.cli", "aosr.gradient.worker", "aosr.gui.gradient_jobs", "aosr.gui.app"}
    assert setting_strings(SETTINGS, "identity_entries") == ["aosr.reporting.physics_stage"]
    assert setting_strings(SETTINGS, "direct_solver_public") == ["aosr.physics.direct_api"]
    assert setting_strings(SETTINGS, "direct_empty_stages") == ["M0", "K"]
    # 路由切到直解之後：階段不准退回「可以還沒有新檔」，兩個切換過的網頁也要一直掃（#2208）。
    assert setting_text(SETTINGS, "direct_stage") == "M2"
    assert set(setting_strings(SETTINGS, "direct_static_entries")) == {
        "src/aosr/gui/static/gradient.html", "src/aosr/gui/static/index.html"}
    assert set(setting_strings(SETTINGS, "boundary_directions")) == {
        "gui -> physics", "gradient -> reporting", "search -> reporting"}


def test_real_card_locks_the_old_readers_and_the_retired_settings() -> None:
    """舊替身拆掉之後一個讀者都沒有；檔撤了，它那幾格設定照舊列入退役，誰再寫回來就紅。"""
    assert setting_strings(SETTINGS, "surrogate_readers") == []
    assert not (REPO / SMALL).exists()
    build = ("initial_impedance_count", "initial_frequency_count", "candidates_per_round", "batch", "stop_residual",
             "max_full_solves", "svd_relative_cutoff", "greedy_seed")
    assert set(setting_strings(SETTINGS, "surrogate_setting_keys")) == {
        "fem_reduced.toml=plan_room.stop_residual", *(f"fem_reduced.toml=build.{key}" for key in build)}


def test_the_product_never_reaches_into_the_tests() -> None:
    """產品零切回開關：``src/aosr`` 不匯入考卷，也沒有一個字提到拆掉的舊樹底座。"""
    bad = []
    for path in sorted((REPO / "src/aosr").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "old_stage_three" in text or "_old_base" in text:
            bad.append(f"{path.name} 提到舊底座")
        for node in ast.walk(ast.parse(text)):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            bad += [f"{path.name}:{name}" for name in names if name.split(".")[0] == "tests"]
    assert bad == []
