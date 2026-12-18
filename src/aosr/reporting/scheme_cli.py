"""方案求解、存檔與多份並排比較的命令列。

計算中程式或物理身分改變時不寫結果，以 PROGRAM_CHANGED_EXIT 與固定標記回報。
"""
from __future__ import annotations

from aosr import runtime

import argparse
import json
import resource
import signal
import sys
import time
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal

from aosr.reporting.calculation_fingerprint import calculation_fingerprint, short_fingerprint

PROGRAM_CHANGED_EXIT = 3
PROGRAM_CHANGED_MARKER = "AOSR_IDENTITY_CHANGED"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.reporting.scheme_cli")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="求解一份方案並存成結果")
    run.add_argument("scheme", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--capabilities", type=Path, required=True)
    run.add_argument("--engine-commit", required=True)
    run.add_argument("--run-date", type=date.fromisoformat)
    run.add_argument("--search-id")
    run.add_argument("--trial-number", type=int)
    run.add_argument("--placement-shift", help="搜尋擺位移位點的具名移位")
    run.add_argument("--fem-parts", type=Path, nargs="+")
    run.add_argument("--room-prep", type=Path, help="同一間房已經算好的房間預備檔（room-prep 存的）；不給就自己算")
    run.add_argument("--views-out", type=Path, help="另存結果頁要畫的資料（反射路徑、聽位能量、低頻聲壓場）")
    stage = sub.add_parser("stage-one", help="單一方案只算有限元素並存第一階段分數")
    stage.add_argument("scheme", type=Path)
    stage.add_argument("--out", type=Path, required=True)
    stage.add_argument("--capabilities", type=Path, required=True)
    stage.add_argument("--engine-commit", required=True)
    stage.add_argument("--run-date", type=date.fromisoformat)
    stage.add_argument("--fem-parts", type=Path, nargs="+")
    stage.add_argument("--search-id")
    stage.add_argument("--trial-number", type=int)
    stage.add_argument("--placement-shift", help="搜尋擺位移位點的具名移位")
    sliced = sub.add_parser("fem-slice", help="批次求解一段有限元素頻率並原子存檔")
    sliced.add_argument("schemes", type=Path, nargs="+")
    sliced.add_argument("--slice", dest="slice_index", type=int, required=True)
    sliced.add_argument("--slices", type=int, required=True)
    sliced.add_argument("--out", type=Path, required=True)
    sliced.add_argument("--capabilities", type=Path, required=True)
    sliced.add_argument("--engine-commit", required=True)
    sliced.add_argument("--gpu-slots", type=int, default=1, help="這一段同時准幾支上卡（開分片的父行程照規定表寫）")
    _add_room_prep(sub.add_parser("room-prep", help="先算好只看房間與材料的那一段並原子存檔，給同一間房的其他擺位共用"))
    compare = sub.add_parser("compare", help="並排比較多份已存結果")
    compare.add_argument("results", type=Path, nargs="+")
    compare.add_argument("--capabilities", type=Path, required=True)
    compare.add_argument("--run-date", type=date.fromisoformat)
    stage_compare = sub.add_parser("stage-one-compare", help="讀回重評並排比較第一階段結果")
    stage_compare.add_argument("results", type=Path, nargs="+")
    stage_compare.add_argument("--capabilities", type=Path, required=True)
    identity = sub.add_parser("identity", help="印物理身分與整支程式指紋")
    identity.add_argument("--capabilities", type=Path, required=True)
    modal = sub.add_parser("modal", help="低頻模態診斷，不計分；共用快取路徑必給")
    modal.add_argument("scheme", type=Path)
    modal.add_argument("--out", type=Path, required=True)
    modal.add_argument("--cache-dir", type=Path, required=True)
    modal.add_argument("--cache-only", action="store_true")
    modal.add_argument("--engine-commit")
    modal.add_argument("--capabilities", type=Path)
    return parser


def _add_room_prep(prep: argparse.ArgumentParser) -> None:
    prep.add_argument("scheme", type=Path)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--capabilities", type=Path, required=True)
    prep.add_argument("--engine-commit", required=True)
    prep.add_argument("--physics-identity", help="搜尋快照的物理身分；開跑時量到的不同就不算、不寫檔")


def _print_result(result: SchemeResult, ranking: RankingResult, *, emit_furniture_reason: bool = True,
                  own_costs: bool = False, notes: dict[QualityCategory, str] | None = None) -> None:
    from aosr.reporting.display import FURNITURE_REVERBERATION_REPORT_NOTE, LOW_FREQUENCY_DECAY_NOTE, LABELS
    from aosr.reporting.furniture_display import furniture_report_notes
    from aosr.reporting.scheme import has_room_objects
    from aosr.scoring.contract import QualityCategory
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting.low_frequency_display import low_frequency_response_note
    print(f"方案 {result.scheme.scheme_id}：{ranking.status_of(result.scheme.scheme_id).value}")
    costed = _result_costs(result, ranking, own_costs=own_costs) or {}
    for evaluation in result.candidate.evaluations:
        cost = costed.get(evaluation.category)
        print(f"  {evaluation.category.value} | {evaluation.state.value} | "
              f"代價 {cost if cost is not None else '未計'} | "
              f"原因 {','.join(reason.value for reason in evaluation.reason_codes) or '無'}"
              + _category_suffix(evaluation, notes or {})
              + (f" | {FURNITURE_REVERBERATION_REPORT_NOTE}"
                 if has_room_objects(result.scheme) and evaluation.category is QualityCategory.REVERBERATION else ""))
        if evaluation.category is QualityCategory.LOW_FREQUENCY_RESPONSE:
            print(f"  {LABELS[evaluation.category.value]}：" + low_frequency_response_note(evaluation,
                load_quality_targets(config_path("quality_targets.toml")), result.scheme.purpose).replace("\n", "；"))
    if emit_furniture_reason and has_room_objects(result.scheme):
        print("\n".join(furniture_report_notes(result)))
    print(LOW_FREQUENCY_DECAY_NOTE)
    print("低頻模態診斷（不計分）：modal <方案檔> --out <診斷檔> --cache-dir <共用快取資料夾>")


def _result_costs(result: SchemeResult, ranking: RankingResult, *,
                  own_costs: bool = False) -> dict[QualityCategory, float] | None:
    """分表者逐份算自己的類代價；不把單份的總代價拿來跨表排名。"""
    name = result.scheme.scheme_id
    rows = tuple(row for row in ranking.rankable if row.candidate_id == name)
    if own_costs and not rows and any(row.candidate_id == name for row in ranking.not_comparable.rows):
        from aosr.config.paths import config_path
        from aosr.config.quality_targets import load_quality_targets
        from aosr.reporting.compare import compare_results
        own = compare_results((result,), quality_targets=load_quality_targets(config_path("quality_targets.toml")),
                              run_date=ranking.header.run_date)
        rows = own.rankable
        return {line.identity.category: line.category_cost for row in rows for line in row.categories}
    return {line.identity.category: line.category_cost for row in rows for line in row.categories} if rows else None


def _comparison_notes(ranking: RankingResult) -> dict[str, dict[QualityCategory, str]]:
    from aosr.reporting.compare import identity_difference_groups
    from aosr.reporting.display import CONDITIONS_DIFFER_TEXT, FURNITURE_COMPARISON_REASON, reflection_models_differ
    from aosr.scoring.contract import QualityCategory
    notes: dict[str, dict[QualityCategory, str]] = {}
    main = {item.category: item for item in ranking.header.main_table_identity}
    for row in ranking.not_comparable.rows:
        candidate_notes: dict[QualityCategory, str] = {}
        for _, categories in identity_difference_groups(ranking, row.identity):
            for category in categories:
                candidate_notes[category] = CONDITIONS_DIFFER_TEXT
        mine = {item.category: item for item in row.identity}
        reflection = QualityCategory.REFLECTIONS_AND_ECHO
        if reflection in candidate_notes and reflection in main and reflection in mine and reflection_models_differ(
                main[reflection].assessed_support, mine[reflection].assessed_support):
            candidate_notes[reflection] = f"{CONDITIONS_DIFFER_TEXT}；{FURNITURE_COMPARISON_REASON}"
        notes[row.candidate_id] = candidate_notes
    return notes


def _category_suffix(evaluation: CategoryEvaluation, notes: dict[QualityCategory, str]) -> str:
    from aosr.reporting.display import APPROXIMATE_TEXT
    from aosr.scoring.contract import Flag
    condition = f" | {notes[evaluation.category]}" if evaluation.category in notes else ""
    approximate = f" | {APPROXIMATE_TEXT}" if Flag.FURNITURE_MODEL_APPROXIMATE in evaluation.flags else ""
    return condition + approximate


def _calculation_start(capabilities: Path) -> tuple[str, CapabilityTable, DirectivityDefaults, str]:
    """指紋先於計算程式載入，物理身分取自開跑時讀到的設定。"""
    # 先量指紋才載入計算程式；順序顛倒會讓載入後、量指紋前的修改變成「舊程式算、新指紋」。
    # 載入之後的修改由寫檔前第二次量測攔下。
    before = calculation_fingerprint(capabilities_path=capabilities)
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.reporting.physics_identity import physics_identity
    table = load_capabilities(capabilities)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    physics_before = physics_identity(capabilities=table, directivity=directivity)
    return before, table, directivity, physics_before


def _changed(reason: str) -> int:
    """物理或整支程式身分不同，一律留下同一行機器標記。"""
    sys.stderr.write(PROGRAM_CHANGED_MARKER + "\n" + reason + "\n")
    return PROGRAM_CHANGED_EXIT


def _identities_changed(capabilities: Path, before: str, physics_before: str) -> bool:
    """寫檔前重讀設定、重量兩種身分；先完成兩次量測才判斷。"""
    after = calculation_fingerprint(capabilities_path=capabilities)
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.reporting.physics_identity import physics_identity
    physics_after = physics_identity(capabilities=load_capabilities(capabilities),
                                     directivity=load_directivity_defaults(
                                         config_path("directivity_defaults.toml")))
    if physics_before != physics_after:
        _changed("計算中物理計算的程式或設定被改了，這一跑不算，請重算物理")
        return True
    if before != after:
        _changed(f"計算中程式或設定被改了（開跑 {short_fingerprint(before)}／"
                 f"寫檔前 {short_fingerprint(after)}），這一跑不算，請重算")
        return True
    return False


def _read_fem_parts(paths: list[Path]) -> list[FemShard]:
    """讀外層包裝，只把 shard 交給物理模型驗證；資源統計不參與物理身分。"""
    from aosr.reporting.fem_slices import FemShard

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"分片 JSON 有重複鍵：{key}")
            result[key] = value
        return result

    shards = []
    for path in paths:
        envelope = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        if not isinstance(envelope, dict) or "shard" not in envelope:
            raise ValueError(f"分片檔 {path} 缺少 shard 包裝欄位")
        shards.append(FemShard.model_validate(envelope["shard"]))
    if any(shard.device == "gpu" for shard in shards):
        from aosr.reporting.fem_devices import current_gpu_limit, current_gpu_target
        from aosr.reporting.fem_slices import check_gpu_limit
        check_gpu_limit(shards, current_gpu_limit(), current_gpu_target())
    return shards


def _check_room_reflections(search_id: str | None) -> None:
    """搜尋由開候選的父行程報；算這間房由目前這一支行程報。"""
    if search_id is not None:
        return
    from aosr.config.compute_devices import checked_reflections

    for line in checked_reflections("room_run"):
        sys.stderr.write(f"{line}\n")


def _run(args: argparse.Namespace) -> int:
    before, table, directivity, physics_before = _calculation_start(args.capabilities)
    _check_room_reflections(args.search_id)
    _prepare_fem_device()
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting import fem_slices
    from aosr.reporting.compare import compare_results
    from aosr.reporting.fem_identity import fem_identity
    from aosr.reporting.result import save_result
    from aosr.reporting.scheme import load_scheme
    target_path = config_path("quality_targets.toml")
    run_date = args.run_date or date.today()
    scheme = load_scheme(args.scheme)
    energies = None
    fem_device = _own_fem_device()
    if args.fem_parts is not None:
        parts = _read_fem_parts(args.fem_parts)
        try:
            energies = fem_slices.energies_from_shards(
                parts, scheme=scheme, capabilities=table,
                directivity=directivity, physics_identity=physics_before, fem_identity=fem_identity())
        except fem_slices.ShardIdentityMismatch as exc:
            return _changed(str(exc))
        _note_fem_reuse(parts, physics_before)
        fem_device = fem_slices.shard_device(parts) if any(part.device is not None for part in parts) else None
    else:
        # 這一跑自己解有限元素（算這間房）：單一行程，在這裡報實際用了什麼（#1639）。
        from aosr.reporting.fem_devices import in_process_fem_compute
        in_process_fem_compute("room_run_fem")
    preparation = None
    if args.room_prep is not None:
        from aosr.reporting.room_prep_store import RoomPrepIdentityMismatch, load_room_preparation
        try:
            preparation = load_room_preparation(args.room_prep, physics_identity=physics_before)
        except RoomPrepIdentityMismatch as exc:
            return _changed(str(exc))
    if args.views_out is not None:
        # 同一路徑重跑時，上一跑留下的圖不能冒充這一跑的；清不掉只講原因，主結果照算（寫圖那一步會再講一次）。
        try:
            args.views_out.unlink(missing_ok=True)
        except OSError as exc:
            sys.stderr.write(f"舊的結果頁資料清不掉：{exc}\n")
    views, result = _solve_views_and_scheme(
        args, scheme=scheme, table=table, directivity=directivity, target_path=target_path,
        before=before, physics_before=physics_before, run_date=run_date, energies=energies, preparation=preparation,
    )
    if fem_device is not None:
        from aosr.physics.fem_sweep import take_short_of_target
        short = take_short_of_target() if args.fem_parts is None else _shards_short_of_target(parts)
        result = result.model_copy(update={"fem_device": fem_device, "fem_gpu_short_of_target_hz": short})
    # 結果頁資料在最後一次身分檢查之前組好：組的時候會再讀家具材質表，檢查要涵蓋這一步。
    built = None if views is None else _build_views(result, views)
    if _identities_changed(args.capabilities, before, physics_before):
        return PROGRAM_CHANGED_EXIT
    # 會失敗的步驟都做完才寫結果檔：網頁重開後只憑結果檔在不在判完成，寫完結果再失敗會被當成算完（第 1 組 2-20）。
    timing = result.timings
    print(f"秒數：求解 {timing.solve_s:.3f}，輸出與反射 {timing.output_s:.3f}，"
          f"評估 {timing.evaluate_s:.3f}，全程 {timing.total_s:.3f}")
    ranking = compare_results([result], quality_targets=load_quality_targets(target_path),
                              run_date=run_date)
    _print_result(result, ranking)
    # 結果頁資料也排在結果檔前面：它丟出 OSError 以外的錯時，結果檔還沒寫，不會被當成算完（丙丁 Fable L3）。
    if built is not None:
        _save_views(built, args.views_out)
    save_result(result, args.out)
    return 0


def _solve_views_and_scheme(
    args: argparse.Namespace, *, scheme: Scheme, table: CapabilityTable, directivity: DirectivityDefaults,
    target_path: Path, before: str, physics_before: str, run_date: date, energies: dict[tuple[str, str], tuple[float, ...]] | None,
    preparation: RoomPreparation | None = None,
) -> tuple[tuple[dict[tuple[str, str], ReportInput], FieldSolve | None] | None, SchemeResult]:
    """在保護 gmsh 訊號處置下求解結果頁場量與主管線方案（不改動計算指紋與閉包順序）。"""
    from aosr.geometry.gmsh_signals import keep_signal_handlers
    from aosr.reporting.pipeline import run_scheme
    from aosr.reporting.scheme import effective_plan

    # 非長方形房間（#1450）的聲壓切面還照外框取點：不在這裡解有限元素，結果頁少聲壓場那一張，其他照存。
    with keep_signal_handlers():
        views = (None if args.views_out is None
                 else _views_inputs(scheme, table, directivity,
                                    solve_fem=energies is None and effective_plan(scheme.scene.plan, scheme.scene.room_m) is None))
        if views is not None and views[1] is not None:
            energies = views[1].energies
        result = run_scheme(scheme, capabilities=table,
                            directivity=directivity, quality_targets_path=target_path,
                            engine_commit=args.engine_commit, program_fingerprint=before,
                            physics_identity=physics_before,
                            run_date=run_date, origin=_origin(args), fem_energies=energies, preparation=preparation)
    return views, result


def _shards_short_of_target(parts: list[FemShard]) -> tuple[float, ...]:
    """分片記下的「只修到收解上限」頻點，照頻率排、去重。"""
    return tuple(sorted({float.fromhex(value) for part in parts for value in part.gpu_short_of_target_hz}))


def _own_fem_device() -> Literal["cpu", "gpu"] | None:
    """這個行程的低頻有限元素裝置（父行程明寫才算數，#1639）；沒寫的是考卷與手動命令列，不記。"""
    compute = runtime.fem_compute()
    return compute.device if compute.explicit else None


def _views_inputs(scheme: object, table: CapabilityTable, directivity: DirectivityDefaults, *,
                  solve_fem: bool) -> tuple[dict[tuple[str, str], ReportInput], FieldSolve | None]:
    """結果頁資料要的逐對輸入；這一跑自己解有限元素時改在這裡解（順手取聲壓場），能量再注入主管線。"""
    from aosr.reporting.run_views_field import solve_scheme_fem_with_field
    from aosr.reporting.validation import checked_scheme_inputs
    checked, documents = checked_scheme_inputs(scheme, capabilities=table, directivity=directivity)
    field = None
    if solve_fem:
        try:
            field = solve_scheme_fem_with_field(checked, documents)
        except (ValueError, OSError, MemoryError) as exc:
            # 聲壓場這一段出錯（含記憶體不夠）不擋這一跑：改回主管線自己解有限元素，結果頁少聲壓場那一張。
            sys.stderr.write(f"低頻聲壓場沒算成，改用一般算法：{exc}\n")
    return {key: inputs for key, (_document, inputs) in documents.items()}, field


def _build_views(result: SchemeResult,
                 views: tuple[dict[tuple[str, str], ReportInput], FieldSolve | None]) -> RunViews | None:
    """組不出來只講原因，不讓整跑變失敗（結果頁少了圖，分數照樣在）。"""
    from aosr.reporting.run_views import build_views
    try:
        return build_views(result, views[0], views[1])
    except (OSError, ValueError, KeyError, MemoryError) as exc:
        sys.stderr.write(f"結果頁資料沒存成：{exc}\n")
        return None


def _save_views(views: RunViews, out: Path) -> None:
    """寫在結果檔之前（結果檔要是最後一步）；寫不出來（OSError）只講原因，主結果照存。"""
    from aosr.reporting.run_views import save_views
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        save_views(views, out)
    except OSError as exc:
        sys.stderr.write(f"結果頁資料沒存成：{exc}\n")


def _note_fem_reuse(shards: list[FemShard], physics_identity: str) -> None:
    """分片來自別的物理身分（有限元素身分相同才收得進來）時照實印出；結果仍記本次物理身分。"""
    older = sorted({shard.physics_identity for shard in shards} - {physics_identity})
    if older:
        print(f"有限元素沿用分片：分片物理身分 {'、'.join(older)}，本次 {physics_identity}；有限元素身分相同")


def _write_fem_part(shard: FemShard, out: Path, wall_s: float) -> None:
    """原子保存 {"shard": FemShard JSON, "wall_s": 秒數, "max_rss_kib": 峰值記憶體}。

    wall_s 是命令開始到寫檔前的牆鐘秒；max_rss_kib 取本行程 RUSAGE_SELF。
    暫存檔和 OUT 同目錄，完整關檔後才 os.replace；可處理的失敗會清理暫存檔。
    """
    envelope = {"shard": shard.model_dump(mode="json"), "wall_s": wall_s,
                "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(envelope, ensure_ascii=False))
        temporary.replace(out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _fem_slice(args: argparse.Namespace) -> int:
    """批次解一段頻率，身份穩定才原子寫包裝；成功不印字。"""
    start = time.perf_counter()
    before, table, directivity, physics_before = _calculation_start(args.capabilities)
    _prepare_fem_device(gpu_slots=args.gpu_slots)
    from aosr.geometry.gmsh_signals import keep_signal_handlers
    from aosr.reporting import fem_slices
    from aosr.reporting.fem_identity import fem_identity
    from aosr.reporting.scheme import load_scheme
    with keep_signal_handlers():
        shard = fem_slices.solve_slice(
            [load_scheme(path) for path in args.schemes], capabilities=table,
            directivity=directivity, slices=args.slices, slice_index=args.slice_index,
            physics_identity=physics_before, fem_identity=fem_identity())
    if shard.device is not None:
        # 開分片的父行程報整段的排版；這裡只留這一片自己用了哪個裝置，出錯時看 stderr 對得上。
        sys.stderr.write(f"有限元素分片 {args.slice_index}/{args.slices}：{shard.device}\n")
    if _identities_changed(args.capabilities, before, physics_before):
        return PROGRAM_CHANGED_EXIT
    _write_fem_part(shard, args.out, time.perf_counter() - start)
    return 0


def _room_prep(args: argparse.Namespace) -> int:
    """只算跟擺位無關的那一段：開跑與寫檔前各量一次身分，都穩定才原子寫檔；成功不印字。"""
    before, table, directivity, physics_before = _calculation_start(args.capabilities)
    if args.physics_identity is not None and args.physics_identity != physics_before:
        return _changed(f"物理身分跟搜尋快照不同：快照 {args.physics_identity}，本次 {physics_before}；房間預備不算")
    from aosr.reporting.physics_stage import prepare_checked_room
    from aosr.reporting.room_prep_store import save_room_preparation
    from aosr.reporting.scheme import load_scheme
    from aosr.reporting.validation import checked_scheme_inputs
    _scheme, documents = checked_scheme_inputs(load_scheme(args.scheme), capabilities=table, directivity=directivity)
    preparation = prepare_checked_room(documents)
    if _identities_changed(args.capabilities, before, physics_before):
        return PROGRAM_CHANGED_EXIT
    save_room_preparation(preparation, args.out, physics_identity=physics_before)
    return 0


def _stage_one(args: argparse.Namespace) -> int:
    """有限元素第一階段沿用求解前後的兩種身分核對。"""
    before, table, directivity, physics_before = _calculation_start(args.capabilities)
    _prepare_fem_device()
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.geometry.gmsh_signals import keep_signal_handlers
    from aosr.reporting.fem_identity import fem_identity
    from aosr.reporting.fem_slices import ShardIdentityMismatch
    from aosr.reporting.scheme import load_scheme
    from aosr.reporting.stage_one_result import check_stage_one_prerequisites, run_stage_one, save_stage_one_result
    scheme = load_scheme(args.scheme)
    check_stage_one_prerequisites(scheme)
    parts = None if args.fem_parts is None else _read_fem_parts(args.fem_parts)
    try:
        with keep_signal_handlers():
            result = run_stage_one(scheme, capabilities=table, directivity=directivity,
                registry=load_quality_targets(config_path("quality_targets.toml")),
                physics_identity=physics_before, program_fingerprint=before, engine_commit=args.engine_commit,
                run_date=args.run_date or date.today(), origin=_origin(args), shards=parts, fem_identity=fem_identity())
    except ShardIdentityMismatch as exc:
        return _changed(str(exc))
    if parts is not None:
        _note_fem_reuse(parts, physics_before)
    if _identities_changed(args.capabilities, before, physics_before):
        return PROGRAM_CHANGED_EXIT
    save_stage_one_result(result, args.out)
    print(result.wall_assumption_text)
    print(result.score.assumption_text)
    for speaker, channel in zip(result.evaluation.speakers, result.score.channels, strict=True):
        payload = speaker.payload
        if payload is None:
            print(f"{speaker.speaker_id}：不可估；原因 {','.join(reason.value for reason in speaker.reason_codes)}")
        else:
            print(f"{speaker.speaker_id}：主項 {payload.own_line_ripple_rms_db} dB；"
                  f"穩健性 {payload.seat_robustness_rms_db} dB；"
                  f"最差方向 {payload.worst_direction.direction_relative_to_primary}；合分 {channel.screening_subtotal}")
    print(f"第一階段合分 {result.score.screening_total}")
    return 0


def _print_stage_one_comparison_result(result: StageOneResult) -> None:
    """每份列自己的聲道分項與合分，不可估時保留原因碼。"""
    print(f"方案 {result.scheme.scheme_id}")
    channels = {channel.speaker_id: channel for channel in result.score.channels}
    for speaker in result.evaluation.speakers:
        payload = speaker.payload
        channel = channels[speaker.speaker_id]
        if payload is None:
            print(f"{speaker.speaker_id}：不可估；原因 {'、'.join(reason.value for reason in speaker.reason_codes)}")
        else:
            print(f"{speaker.speaker_id}：主項 {payload.own_line_ripple_rms_db} dB；"
                  f"穩健性 {payload.seat_robustness_rms_db} dB；合分小計 {channel.screening_subtotal}")
    if result.score.screening_total is None:
        print(f"第一階段合分 不可估；原因 {'、'.join(reason.value for reason in result.score.reason_codes)}")
    else:
        print(f"第一階段合分 {result.score.screening_total}")


def _stage_one_comparison_table(entries: list[tuple[Path, StageOneResult]]) -> None:
    """用現行合分由小到大排，不可估放最後且不給名次。"""
    ordered = sorted(entries, key=lambda entry: (
        entry[1].score.screening_total is None,
        entry[1].score.screening_total if entry[1].score.screening_total is not None else float("inf")))
    print("名次 | 檔名 | 方案代號 | 合分 | 主項（逐聲道平均） | 穩健性（逐聲道平均） | 最差聲道")
    rank = 0
    for path, result in ordered:
        score = result.score
        if score.screening_total is None:
            print(f"— | {path.name} | {result.scheme.scheme_id} | 不可估 | — | — | —")
            continue
        rank += 1
        values = {item.name: item.value_db for item in score.components}
        worst = score.worst_channel.speaker_id if score.worst_channel is not None else "—"
        print(f"{rank} | {path.name} | {result.scheme.scheme_id} | {score.screening_total} | "
              f"{values['own_line_ripple_rms_db']} | {values['seat_robustness_rms_db']} | {worst}")


def _stage_one_compare(args: argparse.Namespace) -> int:
    """只收第一階段結果，重評後先查身分；拒同表是正常結論。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting.physics_identity import physics_identity
    from aosr.reporting.stage_one_result import identity_differences, reload_stage_one_result, stage_one_comparison_identity
    table = load_capabilities(args.capabilities)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    physics = physics_identity(capabilities=table, directivity=directivity)
    registry = load_quality_targets(config_path("quality_targets.toml"))
    loaded = [reload_stage_one_result(path, registry=registry, physics_identity=physics) for path in args.results]
    # 周圍點座標擺反的舊檔照樣列出、不進比較表（R丙 Fable L2）。
    entries = [(path, item.result) for path, item in zip(args.results, loaded, strict=True) if item.comparable]
    for path, item in zip(args.results, loaded, strict=True):
        print(f"{path.name} | 讀回等級 {item.standing.value}" + (f" | {item.note}" if item.note else ""))
        _print_stage_one_comparison_result(item.result)
    if not entries:
        return 0
    first_path, first = entries[0]
    identity = stage_one_comparison_identity(first)
    comparable = True
    for path, result in entries[1:]:
        differences = identity_differences(identity, stage_one_comparison_identity(result))
        if differences:
            comparable = False
            print(f"不能同表：{path.name} 跟 {first_path.name} 的 {'、'.join(differences)} 不同")
    if comparable:
        _stage_one_comparison_table(entries)
        print(first.wall_assumption_text)
        print(first.score.assumption_text)
    return 0


def _comparison_table(results: list[SchemeResult], ranking: RankingResult, *, own_costs: bool = False,
                      notes: dict[str, dict[QualityCategory, str]] | None = None) -> None:
    """同一類橫向列各份代價；不能同表的格子明印狀態。"""
    from aosr.scoring.contract import QualityCategory
    from aosr.reporting.display import APPROXIMATE_TEXT
    from aosr.scoring.contract import Flag
    costs = {item.scheme.scheme_id: cost for item in results
             if (cost := _result_costs(item, ranking, own_costs=own_costs)) is not None}
    print("類別 | " + " | ".join(item.scheme.scheme_id for item in results))
    for category in QualityCategory:
        if category is QualityCategory.LOW_FREQUENCY_DECAY:
            continue
        cells = []
        for item in results:
            candidate_id = item.scheme.scheme_id
            candidate_notes = (notes or {}).get(candidate_id, {})
            evaluation = next((part for part in item.candidate.evaluations
                               if part.category is category), None)
            if candidate_id not in costs:
                cells.append(ranking.status_of(candidate_id).value)
            elif evaluation is None:
                cells.append("未評估")
            elif category in costs[candidate_id]:
                cells.append(str(costs[candidate_id][category])
                             + (f"；{candidate_notes[category]}" if category in candidate_notes else ""))
            else:
                reasons = ",".join(reason.value for reason in evaluation.reason_codes) or "無"
                cells.append(f"{evaluation.state.value}：{reasons}")
            if evaluation is not None and Flag.FURNITURE_MODEL_APPROXIMATE in evaluation.flags:
                cells[-1] += f"；{APPROXIMATE_TEXT}"
        print(f"{category.value} | " + " | ".join(cells))


def _ranking_reason(ranking: RankingResult, candidate_id: str) -> str:
    """逐份狀態的原因取自排名結果所屬的列。"""
    from aosr.reporting.compare import identity_difference
    for missing_row in ranking.not_evaluated:
        if missing_row.candidate_id == candidate_id:
            return ",".join(f"{part.category.value}:{part.reason.value}" + (
                f"({','.join(reason.value for reason in part.evaluator_reason_codes)})"
                if part.evaluator_reason_codes else "") for part in missing_row.missing)
    for eliminated_row in ranking.eliminated:
        if eliminated_row.candidate_id == candidate_id:
            reasons = [reason.value for reason in eliminated_row.reasons]
            reasons.extend(f"{part.category.value}:{part.reason.value}"
                           for part in eliminated_row.missing)
            return ",".join(reasons)
    for incompatible_row in ranking.not_comparable.rows:
        if incompatible_row.candidate_id == candidate_id:
            return identity_difference(ranking, incompatible_row.identity)
    return "無"


def _compare(args: argparse.Namespace) -> int:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets
    from aosr.reporting.physics_identity import physics_identity
    from aosr.reporting.compare import compare_results
    from aosr.reporting.evaluation import load_result
    table = load_capabilities(args.capabilities)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    target_path = config_path("quality_targets.toml")
    physics = physics_identity(capabilities=table, directivity=directivity)
    loaded = [load_result(path, capabilities=table, directivity=directivity,
                          quality_targets_path=target_path, physics_identity=physics) for path in args.results]
    results = [item.result for item in loaded]
    from aosr.reporting.scheme import has_room_objects
    has_furniture = any(has_room_objects(result.scheme) for result in results)
    for path, item in zip(args.results, loaded, strict=True):
        print(f"{path.name} | 讀回等級 {item.standing.value}" + (f" | {item.note}" if item.note else ""))
    ranking = compare_results(results,
                              quality_targets=load_quality_targets(target_path),
                              run_date=args.run_date or date.today())
    notes = _comparison_notes(ranking) if has_furniture else {}
    first_fingerprint = results[0].scheme.receiver_set.fingerprint
    for path, result in zip(args.results, results, strict=True):
        fingerprint = result.scheme.receiver_set.fingerprint
        relation = "相同" if fingerprint == first_fingerprint else "不同"
        status = ranking.status_of(result.scheme.scheme_id)
        reason = _ranking_reason(ranking, result.scheme.scheme_id)
        print(f"{path.name} | 座位組指紋 {fingerprint} | 與第一份{relation} | "
              f"{status.value} | 原因 {reason}")
    for result in results:
        _print_result(result, ranking, emit_furniture_reason=False, own_costs=has_furniture,
                      notes=notes.get(result.scheme.scheme_id, {}))
    _comparison_table(results, ranking, own_costs=has_furniture, notes=notes)
    if has_furniture:
        from aosr.reporting.furniture_display import furniture_material_lines, furniture_report_notes
        model_notes = furniture_report_notes(None)
        print("\n".join((*model_notes[:3], *(f"{result.scheme.scheme_id}：{line}" for result in results
            for line in furniture_material_lines(result)), *model_notes[3:])))
    return 0


def _identity(args: argparse.Namespace) -> int:
    """只讀設定與靜態原始碼，不求解或評分。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path

    from aosr.reporting.physics_identity import physics_identity

    table = load_capabilities(args.capabilities)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    print(f"物理身分 {physics_identity(capabilities=table, directivity=directivity)}")
    print(f"整支程式指紋 {calculation_fingerprint(capabilities_path=args.capabilities)}")
    return 0


def _origin(args: argparse.Namespace) -> ResultOrigin:
    """搜尋代號單獨指定代表原方案；有試算編號才是候選。"""
    from aosr.reporting.result import ResultOrigin

    kind = "run" if args.search_id is None else "search_baseline" if args.trial_number is None else "search_candidate"
    if args.placement_shift is not None:
        kind = "search_placement_shift"
    return ResultOrigin.model_validate({"kind": kind, "search_id": args.search_id,
                                        "trial_number": args.trial_number, "shift_name": args.placement_shift})


def main(argv: list[str] | None = None) -> int:
    """選擇 run 或 compare；日期只在此層從時鐘取得。亦可印 identity 物理身分。

    fem-slice 存批次分片、room-prep 存同一間房共用的預備；run --fem-parts 讀包裝注入，拒收時不退回有限元素求解。
    """
    runtime.configure_calculation_jax()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "modal":
        return _modal(args)
    if args.command in ("run", "stage-one"):
        if args.trial_number is not None and (args.search_id is None or args.trial_number < 0):
            parser.error("trial_number 必須非負且同時提供 search_id")
        if args.search_id is not None and not args.search_id.strip():
            parser.error("search_id 不可空白")
        views_out = getattr(args, "views_out", None)
        if views_out is not None and views_out.resolve() == args.out.resolve():
            parser.error("--views-out 不可跟 --out 同一個檔")
        if args.placement_shift is not None:
            from pydantic import ValidationError
            try:
                _origin(args)
            except ValidationError as error:
                parser.error(str(error))
        return _execute_calculation(args)
    if args.command in ("fem-slice", "room-prep"):
        return _execute_calculation(args)
    if args.command == "identity":
        return _identity(args)
    if args.command == "stage-one-compare":
        if len(args.results) < 2:
            parser.error("stage-one-compare 至少需要兩份結果")
        try:
            return _stage_one_compare(args)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
    if len(args.results) < 2:
        parser.error("compare 至少需要兩份結果")
    return _compare(args)


def _exit_on_termination(signum: int, frame: object) -> None:
    """終止訊號轉成正常堆疊收尾，保留離開碼且不印錯誤追蹤。"""
    raise SystemExit(128 + signum)


def _modal(args: argparse.Namespace) -> int:
    """診斷四態都寫出並回 0；入口或寫檔本身炸掉則保留原文、回非零。"""
    from aosr.geometry.gmsh_signals import keep_signal_handlers
    from aosr.reporting.modal_lookup import diagnose_scheme, save_diagnosis
    from aosr.reporting.scheme import load_scheme
    previous = signal.signal(signal.SIGTERM, _exit_on_termination)
    try:
        with keep_signal_handlers():
            if not args.cache_only:
                from aosr.reporting.fem_devices import in_process_fem_compute
                in_process_fem_compute("modal_check")
            diagnosis = diagnose_scheme(load_scheme(args.scheme), cache_dir=args.cache_dir, cache_only=args.cache_only)
        save_diagnosis(diagnosis, args.out)
        print(f"低頻模態診斷（不計分）：{diagnosis.state.value}")
        if diagnosis.reason_text or diagnosis.reason_code:
            print(diagnosis.reason_text or diagnosis.reason_code)
        return 0
    except Exception as exc:
        sys.stderr.write(repr(exc) + "\n")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


def _execute_calculation(args: argparse.Namespace) -> int:
    """輸入、分片或檔案錯誤留下原因並非零離開；顯卡不能用（#1639）一律照實報錯，不改用處理器。"""
    try:
        if args.command == "run" and args.fem_parts is None and args.room_prep is None:
            return _run(args)
        try:
            if args.command == "stage-one":
                return _stage_one(args)
            if args.command == "room-prep":
                return _room_prep(args)
            return _fem_slice(args) if args.command == "fem-slice" else _run(args)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
    except RuntimeError as exc:
        # 指紋要先於計算程式載入，所以這裡等出錯才載入例外型別。
        from aosr.config.compute_devices import ComputeSpecMismatch
        from aosr.physics.fem_sweep import FemDeviceUnavailable
        if isinstance(exc, FemDeviceUnavailable):
            sys.stderr.write(f"{exc}；要改用處理器請到「所有參數」頁把「低頻用哪個算」改成處理器\n")
            return 1
        if isinstance(exc, ComputeSpecMismatch):
            sys.stderr.write(f"{exc}\n")
            return 1
        raise


def _prepare_fem_device(*, gpu_slots: int = 1) -> None:
    """量完開跑指紋之後才載入：選了顯卡就登記真的顯卡分解器（#1639）；分片照父行程寫的位子數挑顯卡鎖（#1672）。"""
    from aosr.reporting.fem_devices import prepare_fem_device
    prepare_fem_device(gpu_slots=gpu_slots)


if TYPE_CHECKING:
    from aosr.config.capabilities import CapabilityTable
    from aosr.config.directivity_defaults import DirectivityDefaults
    from aosr.physics.report_io import ReportInput
    from aosr.physics.room_preparation import RoomPreparation
    from aosr.reporting.fem_slices import FemShard
    from aosr.reporting.result import ResultOrigin, SchemeResult
    from aosr.reporting.run_views import RunViews
    from aosr.reporting.run_views_field import FieldSolve
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.stage_one_result import StageOneResult
    from aosr.scoring.ranking_models import RankingResult
    from aosr.scoring.contract import CategoryEvaluation, QualityCategory


if __name__ == "__main__":
    raise SystemExit(main())
