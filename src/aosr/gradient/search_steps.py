"""一次材料搜尋從頭到尾的編排：往下走、取規格、重調、候選確認、換樣板，寫兩本帳與 ``result.json``（#2208 M1 從 ``run`` 原樣搬出）。

這裡只看一份 :class:`GradientProblem`（設計清單、設定、目標函式、帳本標頭、換樣板要的材料），不管目標函式背後怎麼求解：
直接求解的 ``direct_start`` 用它，舊流程的 ``run`` 也還用同一份。重建目標、核輸入身分由那兩邊各自做。
帳本標頭是直接求解那一版（v8）時，換樣板帳本寫 v5、結果寫 v10／v11，並從兩本帳的每一列取整場最大殘差與最多修正步數。

前段停在哪裡就從哪裡接（#2217）：連續下降每走完一步就落帳，接續從最後一步往下走；取規格那一點記了就不重取，只重做沒收好的重調。
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, cast

import jax
import numpy as np
from pydantic import TypeAdapter

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, MaterialGradientSettings, Mount, is_fixed_target
from aosr.geometry.patch_keys import BoundaryKey, material_keys, named_materials, surface_ids
from aosr.geometry.shoebox import Wall
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.descent import (
    COMPONENT_NAMES, ChainObjective, DescentProgress, FloatVector, KinkedObjective, ObjectiveAux, SolvedAux, StopCheck, SurfaceDesign,
    Unestimable, baseline_theta, check_stop, depth_limits, design_bounds, design_names, estimable, is_feasible, objective_reading,
    projected_descent, retune_cavities, snap_to_specs, solve_note, split_extras, value_and_slope,
)
from aosr.gradient.descent_stop import rule_conflict
from aosr.gradient.export_materials import design_digest, material_digest
from aosr.gradient.extra_depth import KinkedGradient
from aosr.gradient.fixed_surfaces import designs_with_max_depths, designs_with_ranges, fixed_targets_of, ranged_starts
from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, STOP_FILE, TEMPLATES_FILE
from aosr.gradient.matching_floor import floor_state
from aosr.gradient.material_gradient_ledger import (
    DIRECT_LEDGER_VERSION, LEDGER_VERSION, LEGACY_LEDGER_VERSION, OLD_RULER_LEDGER_VERSION, OLD_RULER_RERUN_TEXT, MaterialGradientHeader,
    MaterialGradientRow, SolvedRow, append_rows, close_descent, descent_rows, read_ledger, snap_row, trim_partial_tail, truncate_rows,
    walked, walking_row, write_ledger,
)
from aosr.gradient.material_gradient_loop import LoopResult, resume_rounds, run_rounds
from aosr.gradient.result_documents import (
    DIRECT_MOUNTED_RESULT_VERSION, DIRECT_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION, LOW_FREQUENCY_RESULT_VERSION,
    MOUNTED_RESULT_VERSION, RESULT_VERSION, Components, GradientResult, SurfaceSpec, file_sha256, write_json_atomic,
)
from aosr.gradient.search_progress import enter
from aosr.gradient.start_config import _uncapped_designs_for
from aosr.gradient.template_ledger import (
    DIRECT_TEMPLATE_LEDGER_VERSION, LEGACY_TEMPLATE_LEDGER_VERSION, OLD_RULER_TEMPLATE_LEDGER_VERSION, PRE_PROXY_TEMPLATE_LEDGER_VERSION,
    TEMPLATE_LEDGER_VERSION, TemplateHeader, TemplateStart, read_template_ledger,
)
from aosr.gradient.template_rounds import TemplateContext
from aosr.gradient.template_segment import TemplateResult, finished_result, resume_template_rounds, run_template_rounds
from aosr.gradient.ties import tied_cells
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.search_library import PresetMaterial


class GradientProblem(NamedTuple):
    """重建好的一次搜尋：每面設計（``project.presets`` 的起點配置）、搜尋設定、目標函式、庚二帳本標頭、
    方案原本六面的牆、換樣板要的固定材料（設計清單 → 目標函式的工廠）。"""

    designs: tuple[SurfaceDesign, ...]
    settings: MaterialGradientSettings
    objective: ChainObjective
    header: MaterialGradientHeader
    kept: dict[BoundaryKey, SurfaceMaterial]
    templates: TemplateContext
    rebuilt_id: str


class Layout(Protocol):
    """帶配置與變數名的東西（庚二帳本標頭、換樣板帳本的列）。"""

    @property
    def surfaces(self) -> tuple[tuple[str, str | None], ...]: ...

    @property
    def variable_names(self) -> tuple[str, ...]: ...


def stop_requested(folder: Path) -> StopCheck:
    """產品的停止判斷：資料夾裡有 ``stop`` 記號就是要停（每次求值之前查一次，只看檔在不在）。"""
    marker = folder / STOP_FILE
    return marker.exists


def _pre_loop(problem: GradientProblem, path: Path, should_stop: StopCheck | None,
              rows: Sequence[MaterialGradientRow] = ()) -> FloatVector:
    """連續下降、取規格、重調三段；回重調完的可行 θ（逐位等於帳本前段最後一列）。``rows`` 是帳本裡已經記好、要接著用的前段列。

    連續下降每走完一步就落帳（#2217），取規格一列、重調整段算完才寫成一批。換了行程重算同一點，顯卡的末幾位會不同，
    所以已經記了分數的那一點不再另給分數，照帳本記的（:func:`_as_recorded`）。"""
    designs, settings, header = problem.designs, problem.settings, problem.header
    walked_rows = tuple(row for row in rows if row.phase == "descent")
    if walked_rows and walked_rows[-1].stop_reason is not None:
        end = np.asarray(walked_rows[-1].theta(), dtype=_precision(problem))
    else:
        enter(should_stop, "descent")
        walked_rows, end = _walk(problem, path, should_stop, walked(walked_rows))
    enter(should_stop, "retune")
    snapped = next((row for row in rows if row.phase == "snap"), None) or _snap(problem, path, should_stop, walked_rows, end)
    retune = retune_cavities(_as_recorded(problem.objective, snapped), np.asarray(snapped.theta(), dtype=_precision(problem)), designs, settings,
                             should_stop=should_stop, ties=header.ties)
    if not retune.steps:
        raise Unestimable("重調不可估：起點當不可行，不寫列")
    append_rows(path, header, descent_rows(retune, "retune", snapped.step + 1))
    return retune.theta


def _walk(problem: GradientProblem, path: Path, should_stop: StopCheck | None,
          done: DescentProgress | None) -> tuple[tuple[MaterialGradientRow, ...], FloatVector]:
    """連續下降：每走完一步就原子落帳一列，走完把這一段收好；``done`` 是帳本裡已經走好的那幾步，從它往下走、一步都不重算。回這一段的列與交出來的 θ。
    起點照標頭記的可調範圍投影（#1199，``baseline_theta`` 的 ``ranged``；開跑與接續都從 ``project.json`` 重建到這裡）。"""
    designs, header = problem.designs, problem.header
    found = projected_descent(problem.objective, baseline_theta(designs, ranged_starts(designs, header.ranges)), design_bounds(designs),
                              problem.settings.descent, limits=depth_limits(designs), should_stop=should_stop,
                              tied_cells=tied_cells(designs, header.ties), resume=done,
                              on_step=lambda now: append_rows(path, header, (walking_row(now),)))
    if not found.steps:
        raise Unestimable(found.stop_reason)
    rows = descent_rows(found, "descent", 0)
    close_descent(path, header, rows)
    return rows, found.theta


def _snap(problem: GradientProblem, path: Path, should_stop: StopCheck | None,
          walked_rows: Sequence[MaterialGradientRow], end: FloatVector) -> MaterialGradientRow:
    """取規格那一點：分數連斜率一次算好（#2286），接著的重調第 0 步就是這一點，不必再解一次；寫一列、交回那一列。"""
    last, header = walked_rows[-1], problem.header
    snapped = snap_to_specs(end, problem.designs, header.ties)
    check_stop(should_stop)
    clock = time.perf_counter()
    (value, aux), _ = value_and_slope(_as_recorded(problem.objective, last), snapped.theta)
    if not estimable(value, aux):
        raise Unestimable("取規格不可估：取規格點當不可行，不寫列")
    reading = objective_reading(aux)
    row = snap_row(snapped, float(value), reading.screening_total, reading.components, time.perf_counter() - clock, len(walked_rows),
                   breached=floor_state(aux), solve=solve_note(aux))
    append_rows(path, header, (row,))
    return row


def _precision(problem: GradientProblem) -> np.dtype:
    """前段的 θ 是哪一種精度：跟起點同一個（帳本記得下每一位，讀回來再換回去）。"""
    return baseline_theta(problem.designs, ranged_starts(problem.designs, problem.header.ranges)).dtype


def _as_recorded(objective: ChainObjective, row: MaterialGradientRow) -> ChainObjective:
    """帳本 ``row`` 那一點已經有分數了：再問到同一點（要斜率）時，分數、分項與超線旗標照帳本那一列，只有斜率是新算的。

    同一個行程裡兩次本來就逐位相同；接續換了行程，顯卡重算的末幾位會不同，帳本裡同一點不准有兩個分數。平滑目標原樣交回。"""
    if not isinstance(objective, KinkedObjective):
        return objective
    place, (value, _, components) = np.asarray(row.theta(), dtype=np.float64).tobytes(), row.scores()
    # 帳本的數字照雙精度放回去，不經 JAX：行程沒開雙精度時它會降精度，跟帳本那一列就對不上。
    given = cast("list[jax.Array]", [np.asarray(number, dtype=np.float64) for number in (value, *components[3:])])

    def recorded(theta: FloatVector, found: tuple[jax.Array, ObjectiveAux]) -> tuple[jax.Array, ObjectiveAux]:
        aux = found[1]
        if not isinstance(aux, SolvedAux) or not estimable(*found) or np.asarray(theta, dtype=np.float64).tobytes() != place:
            return found
        score, *costs, objective_total, product_total = given
        categories = aux.categories._replace(
            **dict(zip(aux.categories._fields[:6], costs, strict=True)), low_frequency_axes=cast(jax.Array, np.asarray(components[:3])),
            objective_total=objective_total, product_total=product_total,
            matching_floor_breached=cast(jax.Array, np.asarray(row.matching_floor_breached is True)))
        return score, aux._replace(categories=categories, objective_total=objective_total, product_total=product_total)

    def evaluate(theta: FloatVector) -> tuple[tuple[jax.Array, ObjectiveAux], KinkedGradient]:
        found, slope = objective.evaluate(theta)
        return recorded(theta, found), slope

    return KinkedObjective(evaluate, lambda theta: recorded(theta, objective(theta)))


def _fresh(problem: GradientProblem, path: Path, should_stop: StopCheck | None,
           rows: Sequence[MaterialGradientRow] = ()) -> LoopResult:
    theta = _pre_loop(problem, path, should_stop, rows)
    return run_rounds(problem.objective, theta, problem.designs, problem.settings, path, problem.header,
                      should_stop=should_stop)


def pre_loop_complete(rows: Sequence[MaterialGradientRow]) -> bool:
    """前段完整：已經有迴圈的列，或最後一列是帶停止原因的重調列（重調段收好了）。"""
    if any(row.round is not None for row in rows):
        return True
    return bool(rows) and rows[-1].phase == "retune" and rows[-1].stop_reason is not None


def ledger_closed(rows: Sequence[MaterialGradientRow]) -> bool:
    """庚二帳本收尾了：最後一列是帶停止原因與決定的決定列。"""
    return bool(rows) and rows[-1].phase == "round_decision" and rows[-1].stop_reason is not None and (
        rows[-1].decision is not None)


def _resume(problem: GradientProblem, path: Path, should_stop: StopCheck | None) -> LoopResult:
    if not path.exists():
        write_ledger(path, problem.header, ())
        return _fresh(problem, path, should_stop)
    _, rows = trim_partial_tail(path, problem.header)
    if pre_loop_complete(rows):
        return resume_rounds(problem.objective, problem.designs, problem.settings, path, problem.header,
                             should_stop=should_stop)
    kept = _usable(rows)
    if len(kept) != len(rows):
        truncate_rows(path, problem.header, len(kept))
    return _fresh(problem, path, should_stop, kept)


def _usable(rows: Sequence[MaterialGradientRow]) -> Sequence[MaterialGradientRow]:
    """前段沒走完的帳本裡接得下去的列：取規格那一列之後沒收好的重調整段重做；舊程式斷電留下、沒記偏導的半段下降從起點重走。"""
    kept = [row for row in rows if row.phase != "retune"]
    return () if kept and kept[-1].phase == "descent" and kept[-1].stop_reason is None and walked(kept) is None else kept


def template_start(header: MaterialGradientHeader, rows: Sequence[MaterialGradientRow]) -> TemplateStart:
    """換樣板的起點：庚二帳本收尾那一列的 θ、值、舊合分與分項，配置是庚二標頭的（＝``project.presets``）；沒收尾就拒收。"""
    if not ledger_closed(rows):
        raise ValueError(f"{LEDGER_FILE} 沒有以帶停止原因的決定列結尾，換樣板段不知道從哪個點起跑")
    last = rows[-1]
    return TemplateStart(header.surfaces, last.theta_hex, *last.scores(), last.matching_floor_breached, last.solve_note())


def template_header_for[K: BoundaryKey](header: MaterialGradientHeader, settings: MaterialGradientSettings,
                        kept: Mapping[K, SurfaceMaterial], *, base_ledger_sha256: str,
                        allowed: Mapping[str, tuple[str, ...]] | None = None,
                        table: Sequence[PresetMaterial] | None = None) -> TemplateHeader:
    """換樣板帳本的標頭：替身身分與評分常數指紋抄庚二標頭、完整設定指紋（含 ``[templates]``）、庚二帳本整份摘要、
    起點配置（庚二標頭的六面）、六面方案原本那面牆的材料摘要；有准用清單（已展開到面片）就再記清單與清單裡每個
    固定材料的材料摘要（材料從 ``table`` 裡同名那一筆來）。"""
    targets = fixed_targets_of(allowed or {})
    by_id = {preset.id: preset for preset in (table or ())}
    missing = [target for target in targets if target not in by_id]
    if missing:
        raise ValueError(f"准用清單的固定材料 {missing} 不在這一場的構造清單裡")
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    candidate_digests = {target: material_digest(adapter.validate_python(by_id[target].material)) for target in targets}
    whole_kept = cast(Mapping[Wall, SurfaceMaterial], kept)
    digests = ({name: material_digest(material) for name, material in named_materials(kept).items()}
               if header.boundary_patches else
               {wall.wall_name(): material_digest(whole_kept[wall]) for wall in Wall.all()})
    return TemplateHeader(
        ledger_version=(DIRECT_TEMPLATE_LEDGER_VERSION if header.ledger_version == DIRECT_LEDGER_VERSION else
                        TEMPLATE_LEDGER_VERSION if header.ledger_version == LEDGER_VERSION else
                        OLD_RULER_TEMPLATE_LEDGER_VERSION if header.ledger_version == OLD_RULER_LEDGER_VERSION else
                        LEGACY_TEMPLATE_LEDGER_VERSION if header.ledger_version == LEGACY_LEDGER_VERSION else
                        PRE_PROXY_TEMPLATE_LEDGER_VERSION), input_hash=header.input_hash, mesh_hash=header.mesh_hash,
        physics_identity=header.physics_identity, settings_fingerprint=settings.full_fingerprint, program_fingerprint=header.program_fingerprint,
        objective_fingerprint=header.objective_fingerprint, base_ledger_sha256=base_ledger_sha256,
        initial_surfaces=header.surfaces, score_constants=header.score_constants,
        kept_digests=digests, mount=header.mount,
        fixed_surfaces=header.fixed_surfaces, max_depths=header.max_depths, boundary_patches=header.boundary_patches,
        allowed_targets=dict(allowed or {}), fixed_candidate_digests=candidate_digests, ties=header.ties, ranges=header.ranges,
        scattering_digests=header.scattering_digests, retune_improvement_stop=header.retune_improvement_stop,
        retune_max_steps=header.retune_max_steps, solver=header.solver, direct_model_digest=header.direct_model_digest,
        input_version=header.input_version, residual_limit=header.residual_limit)


def _template_segment(problem: GradientProblem, folder: Path, should_stop: StopCheck | None, *,
                      before_resume: Callable[[], None] | None = None) -> TemplateResult:
    """庚二收尾之後：沒有 ``templates.jsonl`` 就開、有就接；起點與標頭由現在的庚二帳本算。"""
    path = folder / LEDGER_FILE
    _, rows = read_ledger(path, expected_header=problem.header)
    origin = template_start(problem.header, rows)
    header = template_header_for(problem.header, problem.settings, problem.kept, base_ledger_sha256=file_sha256(path),
                                 allowed=problem.templates.allowed, table=problem.templates.presets)
    templates = folder / TEMPLATES_FILE
    if templates.exists():
        return resume_template_rounds(problem.templates, templates, header, origin, should_stop=should_stop,
                                      before_write=before_resume)
    return run_template_rounds(problem.templates, templates, header, origin, should_stop=should_stop)


def surface_specs(layout: Layout, theta: Sequence[float], *, digests: Mapping[str, str | None] | None = None,
                  mount: Mount | None = None,
                  fixed_surfaces: Mapping[str, str] | None = None, settings: MaterialGradientSettings | None = None) -> tuple[SurfaceSpec, ...]:
    """θ 切回每面規格（版面照 ``layout`` 的配置與變數名：庚二帳本標頭，或換樣板帳本的一列）：每面的變數照「厚度、空腔」排
    （變數名 ``<面代號>.<樣板變數名>``），不貼的面沒有變數。``digests``（面代號 → 材料摘要）給了就照填、缺一面拒收；
    沒給（報告只要厚度與空腔）摘要是 None。``mount`` 每面照抄（貼在原牆上的 v5 結果檔要它；剛背與報告不給是 None）。"""
    if len(theta) != len(layout.variable_names):
        raise ValueError("θ 長度跟版面的變數數不同")
    specs = []
    for surface_id, preset_id in layout.surfaces:
        values, extras = split_extras(layout.variable_names, theta, surface_id, settings, preset_id)
        if (preset_id is None or is_fixed_target(preset_id)) and values:
            raise ValueError(f"不貼或整塊換成固定材料的面 {surface_id} 不該有變數")
        if digests is not None and surface_id not in digests:
            raise ValueError(f"材料摘要缺面 {surface_id}")
        if preset_id is not None and not is_fixed_target(preset_id) and not 1 <= len(values) <= 2:
            raise ValueError(f"面 {surface_id} 的變數要是厚度或厚度加空腔")
        specs.append(SurfaceSpec(surface_id=surface_id, preset_id=preset_id, thickness_m=values[0] if values else None,
                                 cavity_m=values[1] if len(values) > 1 else None,
                                 material_digest=None if digests is None else digests[surface_id], mount=mount,
                                 fixed_material_id=(fixed_surfaces or {}).get(surface_id), extras=extras))
    return tuple(specs)


def ledger_progress(rows: Sequence[MaterialGradientRow]) -> tuple[int, int, float | None, str | None]:
    """帳本記的累計求值次數、做完幾輪、最後一列的值、迴圈收尾的停止原因（沒收尾是 None）。"""
    decisions = [row for row in rows if row.decision is not None]
    evaluations = decisions[-1].decision.total_evaluations if decisions and decisions[-1].decision else 0
    stop_reason = rows[-1].stop_reason if rows and rows[-1].phase == "round_decision" else None
    return evaluations, len(decisions), rows[-1].value if rows else None, stop_reason


def final_designs[K: BoundaryKey](surfaces: Sequence[tuple[str, str | None]], settings: MaterialGradientSettings,
                  kept: Mapping[K, SurfaceMaterial], *, mount: Mount = MOUNT_RIGID,
                  fixed_surfaces: Mapping[str, str] | None = None,
                  max_depths: Mapping[str, float] | None = None,
                  table: Sequence[PresetMaterial] | None = None,
                  ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> tuple[SurfaceDesign, ...]:
    """最後配置（每面 preset 或 None，照 ``Wall.all()``）→ 每面設計；不貼的面帶方案原本那面的牆；安裝方式照 ``mount``。
    ``table`` 同 :func:`_uncapped_designs_for`（有材料快照的搜尋要給 :func:`project_presets`）。

    每面上限已在起跑驗證，換家族後沿用換樣板的 min 規則（放不下的家族換樣板根本不換過去）。
    ``ranges``（#1199）同換樣板那一把收窄（最後那一族有範圍的面，合法厚度與界都只到範圍裡；不核起跑值）。
    """
    if tuple(surface_id for surface_id, _ in surfaces) != surface_ids(material_keys(kept)):
        raise ValueError(f"配置的面要照 Wall.all() 給六面，收到 {[surface_id for surface_id, _ in surfaces]}")
    designs = _uncapped_designs_for(tuple(preset for _, preset in surfaces), settings, kept=kept, mount=mount,
                                    fixed_surfaces=fixed_surfaces, table=table)
    designs = designs_with_ranges(designs, settings, ranges)
    return designs_with_max_depths(designs, settings, max_depths or {}, ranges)


def _worst_solve(rows: Sequence[SolvedRow]) -> tuple[float | None, int | None]:
    """兩本帳所有列裡最大的殘差與最多的修正步數；舊帳本沒記，兩格都是 None。"""
    notes = [note for row in rows if (note := row.solve_note()) is not None]
    return (max(note.max_residual for note in notes), max(note.refinement_steps for note in notes)) if notes else (None, None)


def result_from_ledger[K: BoundaryKey](folder: Path, settings: MaterialGradientSettings, kept: Mapping[K, SurfaceMaterial], *,
                       gradient_id: str,
                       expected_header: MaterialGradientHeader | None = None, expected_template_header: TemplateHeader | None = None, legacy: bool = False,
                       table: Sequence[PresetMaterial] | None = None) -> GradientResult:
    """從兩本帳重建整份結果，不寫檔：庚二帳本要收尾（給了 ``expected_header`` 標頭要逐格相等）；換樣板帳本要收尾、
    標頭記的庚二帳本摘要等於現在那本、起點是庚二收尾那一點（給了 ``expected_template_header`` 要逐格相等），
    最後配置與 θ 取它最後一列決定。每面材料摘要從最後配置重建的設計（``endpoint.design_digest``）來，安裝方式照庚二帳本標頭：
    剛背寫 v8、貼在原牆上寫 v9，直接求解的帳本寫 v10、v11；legacy 唯讀重建仍回 v4／v5（v6／v7 的舊低頻尺不重建，終點不收）。
    寫 ``result.json`` 與終點核結果檔都走這一支（終點拿它跟檔裡那份整個比）。``table`` 同 :func:`final_designs`。"""
    path, templates = folder / LEDGER_FILE, folder / TEMPLATES_FILE
    header, rows = read_ledger(path, expected_header=expected_header, legacy=legacy)
    if header.ledger_version == OLD_RULER_LEDGER_VERSION:
        raise ValueError(OLD_RULER_RERUN_TEXT)
    origin = template_start(header, rows)
    last = rows[-1]
    if not templates.exists():
        raise ValueError(f"沒有 {TEMPLATES_FILE}：換樣板段還沒開，沒有結果可寫")
    template_header, template_rows = read_template_ledger(templates, expected_header=expected_template_header,
                                                          settings=settings, start=origin, legacy=legacy)
    if template_header.base_ledger_sha256 != file_sha256(path):
        raise ValueError(f"{TEMPLATES_FILE} 標頭記的庚二帳本摘要跟現在的 {LEDGER_FILE} 不同，不寫結果")
    if template_header.ties != header.ties:
        raise ValueError(f"{TEMPLATES_FILE} 標頭的綁定表跟 {LEDGER_FILE} 不同，不寫結果")
    if (conflict := rule_conflict(header, template_header)) is not None:
        raise ValueError(f"{conflict}，不寫結果")
    final = finished_result(template_rows)
    if final is None or last.decision is None or last.stop_reason is None:
        raise ValueError(f"{TEMPLATES_FILE} 沒有以帶停止原因的決定列結尾，沒有結果可寫")
    closing = template_rows[-1]
    value, screening, components = closing.scores()
    designs = final_designs(final.surfaces, settings, kept, mount=header.mount, fixed_surfaces=header.fixed_surfaces,
                            max_depths=header.max_depths, table=table, ranges=header.ranges)
    if design_names(designs) != final.variable_names:
        raise ValueError("換樣板帳本最後配置的變數名跟重建的設計不同")
    if not is_feasible(final.theta, designs):
        raise ValueError("換樣板帳本最後配置的 θ 不可行")
    mounted = header.mount == MOUNT_ON_WALL
    direct = header.ledger_version == DIRECT_LEDGER_VERSION
    worst_residual, most_steps = _worst_solve((*rows, *template_rows))
    version = (LOW_FREQUENCY_MOUNTED_RESULT_VERSION if mounted else LOW_FREQUENCY_RESULT_VERSION) if legacy else (
        DIRECT_MOUNTED_RESULT_VERSION if mounted else DIRECT_RESULT_VERSION) if direct else (
        MOUNTED_RESULT_VERSION if mounted else RESULT_VERSION)
    result_components = (Components(own_line_ripple_rms_db=components[0], seat_robustness_rms_db=components[1],
        big_peak_proxy_db=components[2]) if legacy else Components.model_validate(dict(zip(COMPONENT_NAMES, components, strict=True))))
    return GradientResult(
        format_version=cast(Literal["aosr.material_gradient_result.v11", "aosr.material_gradient_result.v10", "aosr.material_gradient_result.v9", "aosr.material_gradient_result.v8", "aosr.material_gradient_result.v5", "aosr.material_gradient_result.v4", "aosr.material_gradient_result.v3"], version), gradient_id=gradient_id,
        surfaces=surface_specs(closing, closing.theta(),
                               digests={design.surface_id: design_digest(design) for design in designs},
                               mount=header.mount if mounted else None, fixed_surfaces=header.fixed_surfaces, settings=settings),
        variable_names=closing.variable_names, theta_hex=closing.theta_hex, value=value, screening_total=screening,
        components=result_components,
        round_stop_reason=last.stop_reason, stop_reason=final.stop_reason, evaluations=last.decision.total_evaluations,
        rounds=sum(1 for row in rows if row.decision is not None), template_rounds=final.rounds,
        template_evaluations=final.evaluations, ledger_sha256=file_sha256(path),
        template_ledger_sha256=file_sha256(templates), max_residual=worst_residual, max_refinement_steps=most_steps)


def write_result(folder: Path, problem: GradientProblem, gradient_id: str) -> GradientResult:
    """:func:`result_from_ledger`（兩本帳的標頭都要等於這一次重建的）重建、原子寫成 ``result.json``。"""
    template_header = template_header_for(problem.header, problem.settings, problem.kept,
                                          base_ledger_sha256=file_sha256(folder / LEDGER_FILE),
                                          allowed=problem.templates.allowed, table=problem.templates.presets)
    result = result_from_ledger(folder, problem.settings, problem.kept, gradient_id=gradient_id, expected_header=problem.header,
                                expected_template_header=template_header, table=problem.templates.presets)
    write_json_atomic(folder / RESULT_FILE, result)
    return result


# ---- 從頭跑與接續 ----

def start_search(folder: Path, problem: GradientProblem, *, should_stop: StopCheck | None) -> GradientResult:
    """開始：帳本獨佔建檔（已有帳本就丟錯）、先寫標頭，再跑前段與迴圈、換樣板段；跑完寫 ``result.json``。"""
    path = folder / LEDGER_FILE
    write_ledger(path, problem.header, ())
    _fresh(problem, path, should_stop)
    _template_segment(problem, folder, should_stop)
    return write_result(folder, problem, problem.rebuilt_id)


def continue_search(folder: Path, problem: GradientProblem, *, should_stop: StopCheck | None) -> GradientResult:
    """接續：看資料夾在哪一段，標頭跟這一次重建的不同就拒收。呼叫端已經核過輸入與搜尋身分。"""
    path, templates = folder / LEDGER_FILE, folder / TEMPLATES_FILE
    if not templates.exists():
        _resume(problem, path, should_stop)
    elif not (path.exists() and ledger_closed(read_ledger(path, expected_header=problem.header)[1])):
        raise ValueError(f"{TEMPLATES_FILE} 在，{LEDGER_FILE} 卻沒收尾：換樣板段只能接在它收尾之後，帳本與資料夾矛盾，不接續")
    _template_segment(problem, folder, should_stop)
    return write_result(folder, problem, problem.rebuilt_id)
