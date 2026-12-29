"""一份工作現在准做什麼：統一判權、動作清單，與舊工作另算 04（#2208 K3）。

網頁、命令列、自動接續、直接叫工人都走同一套：先唯讀判權 → 拿鎖 → 再判一次 → 才動手（:func:`acting`）。判權與鎖的正本在
:mod:`aosr.gradient.folder_files`（還沒切淨舊替身的入口直接用那一支），這裡原名轉出，另外加上「這個狀態准哪幾個動作」。

- 舊流程的工作一律唯讀：不准接續、停止、跑終點、清、採用，也不補修尾行；只准看、出報告、另算 04。另算寫在新位置，
  原資料夾一個位元都不變。
- 混版與認不出的什麼都不准，也不猜。
- 直解的工作照狀態給動作；清自己沒跑起來的殘件另外要有持有證明（記著它的那一份同伴，或自己手上的鎖）。

這一支不開行程：另算要開的那一筆計算由呼叫端給（``launch``）。沒有終點的舊工作要先照選定結果重建方案（:func:`rebuilt_choice`），
那一段才載入 JAX，由呼叫端另開行程叫。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal

from pydantic import TypeAdapter

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings, with_max_steps
from aosr.config.paths import config_path
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.folder_files import (
    LEGACY_TEXT as LEGACY_TEXT, PROJECT_FILE, RESULT_FILE, MissingParts as MissingParts, ReadOnlyFolder as ReadOnlyFolder, RecomputeReceipt as RecomputeReceipt,
    RecomputeSource as RecomputeSource, Standing as Standing, admits as admits, holding as holding, job_standing as job_standing,
    read_receipt as read_receipt, recompute, refuse_write_into as refuse_write_into, require_direct as require_direct,
    require_direct_job as require_direct_job, require_writable_version as require_writable_version,
)
from aosr.gradient.fixed_surfaces import fixed_targets_of
from aosr.gradient.legacy_documents import LegacyProject, check_ledgers, read_history, read_legacy_project, read_legacy_result
from aosr.gradient.start_config import presets_table
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import FixedEntry
from aosr.materials.search_library import (
    PresetMaterial, SearchEntry, fixed_candidates, read_snapshot_entries, refuse_family_clash, with_user_materials,
)
from aosr.reporting.scheme import Scheme, scheme_from_document

Action = Literal["stop", "resume", "endpoint", "adopt", "clean", "recompute"]
ACTION_TEXTS: Final[Mapping[Action, str]] = {
    "stop": "停止", "resume": "接著跑", "endpoint": "跑終點", "adopt": "放進 04 結果", "clean": "清掉沒跑起來的那一份",
    "recompute": "另外算 04"}
# 直解工作的狀態 → 准做的動作；沒列到的狀態（查不到、認不出）什麼都不給。
_DIRECT_ACTIONS: Final[Mapping[str, tuple[Action, ...]]] = {
    "checking": ("stop",), "searching": ("stop",), "stopping": ("stop",), "endpoint_running": ("stop",), "endpoint_stopping": ("stop",),
    "stopped": ("resume",), "interrupted": ("resume",), "failed": ("resume",),
    "searched": ("endpoint",), "endpoint_stopped": ("endpoint",), "endpoint_interrupted": ("endpoint",), "endpoint_failed": ("endpoint",),
    "done": ("adopt",), "not_started": ("clean",)}


_RANGES: Final = TypeAdapter(dict[str, dict[str, ZoneRange]])
_MATERIAL: Final[TypeAdapter[SurfaceMaterial]] = TypeAdapter(SurfaceMaterial)


class NotNow(ValueError):
    """這一份能動，但現在這個狀態（或沒有持有證明）做不了這個動作。"""


def available_actions(directory: Path, state: str, *, owned: bool = False) -> tuple[Action, ...]:
    """這一份現在准做哪幾件；只讀。``owned``：呼叫端手上有它的持有證明（只有清殘件要看）。"""
    standing = job_standing(directory)
    if standing == "legacy":
        return ("recompute",) if read_history(directory).recomputable else ()
    if not admits(standing):
        return ()
    return tuple(action for action in _DIRECT_ACTIONS.get(state, ()) if action != "clean" or owned)


def authorize(directory: Path, action: Action, state: str, *, owned: bool = False) -> None:
    """准做才往下走。舊的、混的、認不出的丟 :class:`ReadOnlyFolder`；能動但時候不對丟 :class:`NotNow`。只讀。"""
    if action != "recompute":
        require_direct_job(directory)
    if action not in available_actions(directory, state, owned=owned):
        raise NotNow(f"現在不能{ACTION_TEXTS[action]}")


@contextmanager
def acting(directory: Path, action: Action, state: Callable[[], str], *, owned: bool = False) -> Iterator[None]:
    """做一件會寫檔的事：鎖前判權、鎖住工作資料夾本身、拿到之後連狀態一起重驗。被拒、搶不到、中途失敗都不留下任何檔。"""
    if action == "recompute":
        raise ValueError("另算 04 不動原工作，走 recompute_stage_four")
    authorize(directory, action, state(), owned=owned)
    with holding(directory, require_direct_job):
        authorize(directory, action, state(), owned=owned)
        yield


def recompute_stage_four(directory: Path, store: Path, launch: Callable[[RecomputeSource, Path], tuple[str, str]]) -> RecomputeReceipt:
    """舊工作另算 04：先核整份紀錄讀得懂、前後不矛盾，再到 ``store`` 底下以來源識別去重、上鎖、開計算、記收據。"""
    history = read_history(directory)
    if history.standing == "legacy":
        if history.missing:
            raise MissingParts(history.missing)
        if history.problems:
            raise MissingParts(tuple(f"讀得懂的紀錄（{problem}）" for problem in history.problems))
    return recompute(directory, store, launch)


# ---- 舊工作照選定結果重建方案 ----

def rebuilt_choice(folder: Path) -> Scheme:
    """舊工作另算 04 用：只讀專案、選定結果、方案與材料快照，照選定的規格重建那一份方案；一個檔都不寫、不求值。

    結果檔要跟兩本帳現在的摘要對得上。設定或內建材料之後改過就可能重建成別的東西，所以重建出來每一面的構造摘要、
    變數名都要跟結果檔記的一樣才收；對不上就拒收，不拿現在的材料頂替。要在另開的處理器行程裡叫（會載入 JAX）。"""
    import numpy as np

    from aosr.gradient.descent import design_names
    from aosr.gradient.export_materials import design_digest, materials_from_surfaces
    from aosr.gradient.impedance_angles import design_scattering_overrides
    from aosr.gradient.search_steps import final_designs
    from aosr.reporting.scheme_coordinates import exported_scheme, scene_wall_materials, scene_with_materials

    project, result = read_legacy_project(folder), read_legacy_result(folder)
    if result.gradient_id != project.gradient_id:
        raise ValueError(f"{RESULT_FILE} 跟搜尋的輸入紀錄不是同一次")
    check_ledgers(folder, result)
    if project.settings_path is None or project.capabilities_path is None:
        raise ValueError(f"{PROJECT_FILE} 沒記搜尋設定或能力表放在哪，不能照它另算")
    content = Path(project.scheme_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != project.scheme_sha256:
        raise ValueError("開跑時的房間方案檔變了，不能照它另算")
    scheme = scheme_from_document(json.loads(content))
    kept = scene_wall_materials(scheme, capabilities=load_capabilities(Path(project.capabilities_path)),
                                directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    settings, table = _old_materials(project, Path(project.settings_path))
    designs = final_designs([(spec.surface_id, spec.preset_id) for spec in result.surfaces], settings, kept, mount=project.mount,
                            fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths, table=table,
                            ranges=_RANGES.validate_python(project.ranges))
    recorded = {spec.surface_id: spec.material_digest for spec in result.surfaces}
    if design_names(designs) != result.variable_names or any(design_digest(design) != recorded[design.surface_id] for design in designs):
        raise ValueError("當時用的材料或設定後來改過，照現在的重建不出同一份選定結果")
    theta = np.asarray([float.fromhex(value) for value in result.theta_hex], dtype=np.float64)
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, settings), scattering=scattering)
    return exported_scheme(scheme, scene, project.gradient_id, purpose=project.purpose)


def _old_materials(project: LegacyProject, settings_path: Path) -> tuple[MaterialGradientSettings, tuple[PresetMaterial, ...]]:
    """當時那一跑的搜尋設定與構造清單：設定檔接上資料夾裡的材料快照（SHA-256 照核），再接上准用清單點名的固定材料。

    每個固定材料要跟開跑時驗過的那一份逐位相同；內建構造之後改過內容就拒收。"""
    from aosr.gradient.export_materials import material_digest

    entries: tuple[SearchEntry, ...] = ()
    user_fixed: tuple[FixedEntry, ...] = ()
    if project.materials_path is not None and project.materials_sha256 is not None:
        snapshot = read_snapshot_entries(Path(project.materials_path), project.materials_sha256)
        entries, user_fixed = snapshot.materials, snapshot.fixed
    settings = load_material_gradient_settings(settings_path)
    refuse_family_clash(settings, entries)
    found = with_user_materials(settings, presets_table(), entries)
    settings = found.settings if project.max_steps is None else with_max_steps(found.settings, project.max_steps)
    targets = fixed_targets_of(project.allowed_targets)
    candidates = fixed_candidates(targets, found.presets, user_fixed) if targets else ()
    by_target = {candidate.id: candidate for candidate in candidates}
    for check in project.fixed_candidate_checks:
        if material_digest(_MATERIAL.validate_python(by_target[check.target].material)) != check.material_digest:
            raise ValueError(f"固定材料 {check.target} 的內容跟開跑時驗過的那份不同（材料改過了），不能照它另算")
    return settings, (*found.presets, *candidates)
