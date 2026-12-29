"""第三階段舊替身流程的考卷專用底座：具名的舊考卷整支檔跑在「真的舊程式樹」上（#2208，路 D 正本 §6.4）。

最佳化材料頁換成直接解完整模型之後，產品的命令列、工作行程、網頁工作與路由都是新的。考舊流程自己怎麼寫的那些考卷
要到舊替身實體退役（波 3B）才走，在那之前題目、斷言一條不改，改的只有「它們載入哪一棵程式樹」：

- 舊樹＝現在的 ``src/aosr`` 整份抄一份，再把 :data:`FROZEN` 裡逐位凍結的舊原檔蓋上去。沒被改過的舊碼（替身建模、評分、
  03 頁……）就是產品現在那一份，改壞了這些考卷照樣紅；凍結的只有產品已經換掉的那幾支；
- 凍結檔是某一個提交上的原位元組，``manifest.json`` 記提交號、每支的 SHA-256 與 git 物件代號，載入時逐支核，對不上就停；
- 樹放在本輪暫存目錄，``aosr`` 整包從那裡載入，所以網頁、命令列、工作行程、探針開出去的子行程也是同一棵舊樹
  （``aosr.runtime.child_process_env`` 用 ``aosr`` 自己的位置寫子行程的套件來源）。

產品碼不認得這一支，也沒有任何開關；沒有任何假回覆。凍結檔的副檔名是 ``.txt``：它們是歷史原文，不是這棵樹的程式。

同一個 pytest 行程要跑兩種考卷，所以 ``aosr``、``tests.engine`` 底下的模組各有兩份，輪到哪一種就把那一份放進
``sys.modules``：收集（匯入考卷檔）與每一題的準備、本體、收尾都包在 :func:`world_of` 裡，兩邊不共用任何一個模組物件。
"""
from __future__ import annotations

import atexit
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Final

REPO: Final = Path(__file__).resolve().parents[2]
FROZEN: Final = Path(__file__).resolve().parent / "old_stage_three"
MANIFEST: Final = "manifest.json"
PACKAGE: Final = "src/aosr/"
FROZEN_SUFFIX: Final = ".txt"
_ENGINE: Final = "tests.engine"
_SCOPES: Final = ("aosr", _ENGINE)
_PATH_VAR: Final = "PYTHONPATH"
# 整支檔跑在舊樹上的具名考卷；只准變少，波 3B 跟著舊替身實體一起退。
OLD_TESTS: Final[frozenset[str]] = frozenset((
    "slow_gradient_angled_gpu.py", "slow_gradient_endpoint_range_migration.py", "slow_gradient_shared_surrogate.py",
    "slow_gradient_two_cards.py", "slow_gradient_two_starts.py", "slow_gui_gradient_jobs.py",
    "slow_material_gradient_allowed_cli.py", "slow_material_gradient_cli.py", "slow_material_gradient_endpoint_cli.py",
    "slow_material_gradient_fixed_surface_cli.py", "slow_material_gradient_gpu.py",
    "slow_material_gradient_library_cli.py", "slow_material_gradient_mount.py",
    "slow_material_gradient_templates_cli.py", "slow_six_category_endpoint.py", "slow_six_category_search.py",
    "slow_six_search_review_fixes.py", "test_channel_matching_floor_jax.py", "test_compute_devices.py",
    "test_corner_wall_stage_three_r1_2026.py", "test_depth_fit.py", "test_endpoint_input_guards.py",
    "test_endpoint_material_coverage.py", "test_endpoint_result_coverage.py", "test_fixed_checks_reuse.py",
    "test_frequency_batch.py", "test_gradient_gpu_index.py", "test_gradient_ledger_scattering_identity.py",
    "test_gradient_objective_jax.py", "test_gradient_rebuild_controls.py", "test_gradient_report_fallbacks.py",
    "test_gradient_start_inputs.py", "test_gui_gradient_adopt_retry.py", "test_gui_gradient_browser.py",
    "test_gui_gradient_build_replies_browser.py", "test_gui_gradient_card_reminders_browser.py",
    "test_gui_gradient_carry.py", "test_gui_gradient_carry_pair.py", "test_gui_gradient_follow.py",
    "test_gui_gradient_follow_names.py", "test_gui_gradient_frame_browser.py", "test_gui_gradient_gpu_cards.py",
    "test_gui_gradient_gpu_cards_browser.py", "test_gui_gradient_gpu_recheck.py",
    "test_gui_gradient_job_switch_browser.py", "test_gui_gradient_jobs.py", "test_gui_gradient_jobs_launch_edges.py",
    "test_gui_gradient_jobs_launch_unknown.py", "test_gui_gradient_left_browser.py", "test_gui_gradient_prepare.py",
    "test_gui_gradient_prepare_races.py", "test_gui_gradient_prepare_reachable_materials.py",
    "test_gui_gradient_prepare_record_retry.py", "test_gui_gradient_progress.py", "test_gui_gradient_start_checked.py",
    "test_gui_gradient_start_checked_browser.py", "test_gui_gradient_start_slanted.py",
    "test_gui_gradient_switch_browser.py", "test_gui_gradient_switch_late_browser.py",
    "test_gui_gradient_two_starts.py", "test_gui_gradient_two_starts_browser.py", "test_gui_results_review.py",
    "test_gui_search_misleading.py", "test_gui_surrogate_builds.py", "test_gui_surrogate_reason_browser.py",
    "test_gui_vpr_stage3.py", "test_gui_vpr_stage3_browser.py", "test_gui_wall_words.py",
    "test_gui_zone_03_polish_2025_r1_browser.py", "test_gui_zone_backing_old_plan_browser.py",
    "test_gui_zone_cut_refusals_old_line_browser.py", "test_gui_zone_depth_mismatch.py",
    "test_gui_zone_depth_reselect_browser.py", "test_gui_zone_limits_old_plan.py", "test_gui_zone_list_link_browser.py",
    "test_gui_zone_original_walls_old_plan.py", "test_gui_zone_overview_old_page_browser.py",
    "test_gui_zone_page_widths_2010_browser.py", "test_gui_zone_range_old_page_browser.py",
    "test_gui_zone_room_resize_old_page_browser.py", "test_gui_zone_symmetry.py",
    "test_material_family_clash_shared.py", "test_material_gradient.py", "test_material_gradient_allowed.py",
    "test_material_gradient_allowed_runs.py", "test_material_gradient_carryover.py",
    "test_material_gradient_carryover_contract.py", "test_material_gradient_cli.py",
    "test_material_gradient_endpoint_cli.py", "test_material_gradient_endpoint_gpu.py",
    "test_material_gradient_extras.py", "test_material_gradient_fixed_surface.py", "test_material_gradient_gpu.py",
    "test_material_gradient_library.py", "test_material_gradient_loop.py", "test_material_gradient_max_depth.py",
    "test_material_gradient_max_steps.py", "test_material_gradient_mount.py", "test_material_gradient_templates.py",
    "test_material_gradient_ties.py", "test_material_gradient_ties_guards.py", "test_material_gradient_warm_start.py",
    "test_material_gradient_zones.py", "test_old_base_inside.py", "test_old_flow_controls.py",
    "test_opening_phase3_start_old_flow.py", "test_opening_start_old_flow.py", "test_plan_surrogate_stop.py",
    "test_search_thickness_specs.py", "test_six_category_endpoint.py", "test_six_category_gpu.py",
    "test_six_category_search.py", "test_six_search_review_fixes.py", "test_surrogate_build_ranges.py",
    "test_surrogate_coverage.py", "test_surrogate_fixed_build.py", "test_surrogate_gate_followups.py",
    "test_surrogate_original_walls.py", "test_surrogate_purpose_gate.py", "test_surrogate_receipt_fixed_scattering.py",
    "test_template_accept_then_no_alternatives.py", "test_zone_range_search.py",
))


def frozen_files(kept: Path = FROZEN) -> dict[str, bytes]:
    """倉庫路徑 → 舊原檔的位元組；少一支、多一支、雜湊對不上都停下，不拿改過的檔當舊的。"""
    listed = json.loads((kept / MANIFEST).read_text(encoding="utf-8"))["files"]
    found = {}
    for path, sums in listed.items():
        data = _kept(kept, path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sums["sha256"]:
            raise RuntimeError(f"舊底座的 {path} 跟清單的雜湊對不上：這一份不是當年的原檔")
        found[path] = data
    extra = set(kept.rglob(f"*{FROZEN_SUFFIX}")) - {_kept(kept, path) for path in listed}
    if extra:
        raise RuntimeError(f"舊底座多了沒登記的檔：{sorted(path.name for path in extra)}")
    return found


def _kept(kept: Path, path: str) -> Path:
    if not path.startswith(PACKAGE):
        raise RuntimeError(f"舊底座只收 {PACKAGE} 底下的檔：{path}")
    return kept / f"{path.removeprefix(PACKAGE)}{FROZEN_SUFFIX}"


def build_tree(root: Path) -> Path:
    """在 ``root`` 拼出舊樹，回 ``src``。倉庫根的其他東西（專案檔、文件、考卷）用連結指回真的那一份。"""
    shutil.copytree(REPO / PACKAGE, root / PACKAGE, ignore=shutil.ignore_patterns("__pycache__"))
    for path, data in frozen_files().items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    for entry in REPO.iterdir():
        if entry.name not in ("src", ".venv"):
            (root / entry.name).symlink_to(entry)
    return root / "src"


def _in_scope(name: str) -> bool:
    return any(name == scope or name.startswith(f"{scope}.") for scope in _SCOPES)


class _World:
    """一套 ``aosr``＋``tests.engine`` 模組，沒輪到的時候收在這裡。"""

    def __init__(self) -> None:
        self.modules: dict[str, ModuleType] = {}

    def leave(self) -> None:
        self.modules = {name: sys.modules.pop(name) for name in [name for name in sys.modules if _in_scope(name)]}

    def enter(self) -> None:
        sys.modules.update(self.modules)
        engine = self.modules.get(_ENGINE)
        if "tests" in sys.modules:
            # 套件物件身上也掛著子套件：不換的話 ``from tests.engine import …`` 會拿到另一邊的。
            if engine is None:
                vars(sys.modules["tests"]).pop("engine", None)
            else:
                vars(sys.modules["tests"])["engine"] = engine


class _Base:
    now, old = _World(), _World()
    source: Path | None = None
    active = False


def _load_old(prepare: Callable[[], None]) -> None:
    """第一次輪到舊考卷：拼樹、從那裡載入 ``aosr``，再把整輪共用的考卷環境套到這一份。"""
    root = Path(tempfile.mkdtemp(prefix="aosr-old-stage-three-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    source = build_tree(root)
    spec = importlib.util.spec_from_file_location(
        "aosr", source / "aosr" / "__init__.py", submodule_search_locations=[str(source / "aosr")])
    if spec is None or spec.loader is None:
        raise RuntimeError("舊樹的 aosr 載不起來")
    package = importlib.util.module_from_spec(spec)
    sys.modules["aosr"] = package
    spec.loader.exec_module(package)
    _Base.source = source
    prepare()


@contextmanager
def old_world(prepare: Callable[[], None]) -> Iterator[None]:
    """這一段裡 ``aosr`` 是舊樹那一份；巢狀進來照用同一份。離開時換回產品現在那一份。"""
    if _Base.active:
        yield
        return
    _Base.now.leave()
    _Base.active = True
    kept = os.environ.get(_PATH_VAR)
    try:
        _Base.old.enter()
        if _Base.source is None:
            _load_old(prepare)
        os.environ[_PATH_VAR] = os.pathsep.join((str(_Base.source), str(REPO)))
        yield
    finally:
        _Base.old.leave()
        _Base.now.enter()
        _Base.active = False
        if kept is None:
            os.environ.pop(_PATH_VAR, None)
        else:
            os.environ[_PATH_VAR] = kept


def old_module(name: str) -> ModuleType:
    """輪到的那一套裡的模組（夾具在執行時才拿，免得綁到載入那一刻的另一套）。"""
    return importlib.import_module(name)
