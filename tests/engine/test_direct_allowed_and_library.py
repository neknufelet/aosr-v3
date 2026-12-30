"""直解的准用清單、固定成品與使用者材料庫（#2216）：進得了候選、帳本記得住、匯出就是那一份、撞名與算不出來的要拒收。

整間房那兩場走產品的開跑請求、定名、兩本帳、結果檔與 ``final_schemes``，只有分數是二次式；材料全部是自編的。
"""
from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple, cast

import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.construction_environment import construction_environment
from aosr.config.frequency_axis import (
    FEM_LANE_FREQUENCIES_HZ, GEOMETRIC_LANE_FREQUENCIES_HZ, LowFrequencyAxis, low_frequency_axis_frequencies,
)
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli, direct_plan, direct_reach, direct_start, folder_files, search_steps, worker
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.export_materials import checked_design_identity, material_digest, materials_from_surfaces
from aosr.gradient.impedance_angles import design_materials, design_templates, kept_impedance_rows
from aosr.gradient.material_checks import check_reachable_materials
from aosr.gradient.result_documents import DirectProject, StartRequest, read_direct_project, read_result
from aosr.gradient.start_config import presets_table
from aosr.gradient.surface_design import designs_from_presets
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, ZoneDesign
from aosr.materials import library
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import SNAPSHOT_FILE, LibraryPreset, MaterialsRefused, PresetMaterial, SearchMaterials, fixed_candidates
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import scene_with_materials
from aosr.runtime import double_precision
from tests.engine import _direct_engine_cases as case
from tests.engine._direct_case import NAMES, scheme_document
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._library_entry_cases import FIXED, MEASURED, _fixed, _measured
from tests.engine._old_job_case import Record

USER: Final = "rock_wool_60k"
CARPET: Final = "carpet_on_concrete"
TABLE: Final = f"fixed:{MEASURED}"
_ENTRY: Final[TypeAdapter[library.LibraryEntry]] = TypeAdapter(library.LibraryEntry)


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.doubles(), case.shared_plans():
        yield


def _wool(**changes: object) -> library.OptimizableEntry:
    """使用者自填的一筆可調材料：三種棉厚、空腔 0～10 公分。"""
    document: Record = {
        "kind": "optimizable", "id": USER, "label": "60K 岩棉（自填）", "provenance": "model", "source": "使用者自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}
    return cast(library.OptimizableEntry, _ENTRY.validate_python(document | changes))


def _library(path: Path, *entries: library.LibraryEntry) -> Path:
    path.write_text(library.dump_user_library(entries), encoding="utf-8")
    return path


# ---- 換上固定成品的換樣板帳本 ----

OPEN: Final = {"x0": ("glass_wool_48k", TABLE), "ceiling": ("glass_wool_48k", f"fixed:{CARPET}", "none")}
LISTED: Final = OPEN | {"floor": ("none",)} | {name: ("glass_wool_48k",) for name in ("xL", "y0", "yL")}


def _table(*targets: str) -> tuple[PresetMaterial, ...]:
    return (*presets_table(), *fixed_candidates(targets, presets_table(), (_measured(),)))


class _Swapped(NamedTuple):
    made: case.TemplateCase
    path: Path
    rows: tuple[templates.TemplateRow, ...]
    surfaces: tuple[tuple[str, str | None], ...]
    theta: tuple[float, ...]


@pytest.fixture(scope="module")
def swapped(tmp_path_factory: pytest.TempPathFactory) -> _Swapped:
    """第 0 輪接受 x0 換實測表、第 1 輪接受天花板不貼，輪數到上限。"""
    targets = (TABLE, f"fixed:{CARPET}")
    table = _table(*targets)
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    digests = {item.id: material_digest(adapter.validate_python(item.material)) for item in table if item.id in targets}
    made = case.TemplateCase({"templates": {"max_rounds": 2}, "retune": {"steps": 2}}, offsets={f"x0->{TABLE}": -1.0, "ceiling->none": -0.6},
                             presets=table, context={"allowed": LISTED}, header={"allowed_targets": LISTED, "fixed_candidate_digests": digests})
    path = tmp_path_factory.mktemp("fixed") / "templates.jsonl"
    result = made.run(path)
    return _Swapped(made, path, made.read(path), result.surfaces, tuple(float(value) for value in result.theta))


def test_after_a_fixed_material_the_next_round_stays_inside_the_lists(swapped: _Swapped) -> None:
    """抓固定成品進不了候選、換上去之後換不走、或換到清單外：第 0 輪換上實測表，下一輪從它換得回家族，每一列每一面都在清單內。"""
    decisions = [row.decision for row in swapped.rows if row.decision is not None]
    assert [item.accepted for item in decisions][:2] == [f"x0->{TABLE}", "ceiling->none"]
    second = {str(row.candidate) for row in swapped.rows if row.round == 1 and row.phase == "quick_score"}
    assert second == {"x0->glass_wool_48k", f"ceiling->fixed:{CARPET}", "ceiling->none"}
    for row in swapped.rows:
        assert all(rounds.target_of(preset, swapped.made.settings) in LISTED[face] for face, preset in row.surfaces)
    assert dict(swapped.surfaces) == dict(swapped.made.surfaces) | {"x0": TABLE, "ceiling": None}


def test_every_row_boundary_resumes_to_the_same_ledger(swapped: _Swapped, tmp_path: Path) -> None:
    """有固定成品的帳本，在每一個列界斷掉都接得回同一份（扣秒數逐格相同）。"""
    whole = case.without_seconds(swapped.path)
    for keep in range(len(swapped.rows) + 1):
        cut = case.cut_copy(swapped.path, case.direct_folder(_made(tmp_path / f"{keep:03d}")) / "templates.jsonl", keep)
        swapped.made.resume(cut)
        assert case.without_seconds(cut) == whole, keep


def _made(folder: Path) -> Path:
    folder.mkdir()
    return folder


def _headed(swapped: _Swapped, folder: Path, allowed: Mapping[str, Sequence[str] | None], digests: Sequence[str]) -> Path:
    """標頭換掉准用清單的幾面（None 是整面拿掉）、只留 ``digests`` 那幾份摘要；每一列原樣。"""
    head, *rows = case.documents(swapped.path)
    lists = {**cast(Record, head["allowed_targets"]), **allowed}
    head["allowed_targets"] = {name: list(cast(Sequence[str], item)) for name, item in lists.items() if item is not None}
    kept = cast(dict[str, str], head["fixed_candidate_digests"])
    head["fixed_candidate_digests"] = {name: kept[name] for name in digests}
    return case.write_documents(folder / "templates.jsonl", [head, *rows])


def test_a_ledger_whose_list_no_longer_has_the_fixed_material_is_refused(swapped: _Swapped, tmp_path: Path) -> None:
    """標頭清單劃掉實測表（摘要一起拿掉，標頭自己讀得過），列裡卻換上了它：拒收。原標頭那一份照收。"""
    settings = swapped.made.settings
    assert templates.read_template_ledger(_headed(swapped, _made(tmp_path / "same"), {}, (TABLE, f"fixed:{CARPET}")), settings=settings)[1]
    path = _headed(swapped, _made(tmp_path / "cut"), {"x0": ("glass_wool_48k", "none"), "ceiling": ("glass_wool_48k", "none")}, ())
    with pytest.raises(ValueError, match="標頭沒記這份固定材料|不在准用清單"):
        templates.read_template_ledger(path, settings=settings)


def test_a_ledger_whose_list_no_longer_has_none_is_refused_row_by_row(swapped: _Swapped, tmp_path: Path) -> None:
    """標頭只把天花板清單的「不貼」拿掉、摘要不動：天花板不貼那幾列只有逐列核清單才抓得到，點名是哪一面。"""
    path = _headed(swapped, tmp_path, {"ceiling": ("glass_wool_48k", f"fixed:{CARPET}")}, (TABLE, f"fixed:{CARPET}"))
    with pytest.raises(ValueError, match="面 ceiling 不在准用清單"):
        templates.read_template_ledger(path, settings=swapped.made.settings)


def test_rows_with_a_fixed_material_the_header_never_named_are_refused(swapped: _Swapped, tmp_path: Path) -> None:
    """標頭拿掉 x0 的清單與實測表的摘要（兩邊一致、標頭自己讀得過），不給設定讀也要逐列抓出那一份沒登記的固定材料。"""
    path = _headed(swapped, tmp_path, {"x0": None}, (f"fixed:{CARPET}",))
    with pytest.raises(ValueError, match="標頭沒記這份固定材料"):
        templates.read_template_ledger(path)


def test_the_template_header_binds_the_lists_and_the_fixed_materials() -> None:
    """標頭記准用清單與每一份固定材料的內容摘要；沒有清單就一格都不多寫；清單裡的材料不在構造清單、或摘要缺了都拒收。"""
    made = case.FolderCase()

    def header(allowed: dict[str, tuple[str, ...]] | None, table: Sequence[PresetMaterial] | None) -> templates.TemplateHeader:
        return search_steps.template_header_for(made.header, made.settings, made.kept, base_ledger_sha256="e" * 64, allowed=allowed, table=table)

    plain = header(None, None).model_dump_json()
    assert "allowed_targets" not in plain and "fixed_candidate_digests" not in plain
    allowed: dict[str, tuple[str, ...]] = {"x0": ("glass_wool_48k", TABLE)}
    listed = header(allowed, _table(TABLE))
    assert listed.ledger_version == templates.DIRECT_TEMPLATE_LEDGER_VERSION and listed.allowed_targets == allowed
    assert listed.fixed_candidate_digests == {TABLE: material_digest(_measured().surface_material())}
    with pytest.raises(ValueError, match="不在這一場的構造清單"):
        header(allowed, presets_table())
    with pytest.raises(ValidationError, match="固定材料摘要"):
        listed.model_validate({**listed.model_dump(), "fixed_candidate_digests": {}})


# ---- 固定成品的材料步驟 ----

def test_choosing_the_measured_product_exports_that_very_table(swapped: _Swapped) -> None:
    """選中實測成品時匯出的那一面就是那張表本身，不是原牆、剛性或樣板；寫回方案場景之後逐格相同。"""
    designs = rounds.designs_for_surfaces(swapped.surfaces, swapped.made.context)
    found = materials_from_surfaces(designs, np.asarray(swapped.theta), swapped.made.settings)
    table = _measured().surface_material()
    assert found[Wall.X0] == table and isinstance(table, MeasuredImpedance)
    document = scheme_document()
    scene = cast(Record, document["scene"])
    walls = cast(dict[str, list[Record]], scene["surface_zones_by_wall"])
    walls["x0"] = [{"area": "whole_wall", "material": walls["xL"][0]["material"]}]
    exported = scene_with_materials(scheme_from_document(document).scene, found).surface_zones_by_wall
    assert exported is not None and exported["x0"][0].material == table and exported["x0"][0].area == "whole_wall"


def test_the_search_and_the_formal_run_read_the_same_table_bit_for_bit() -> None:
    """同一張實測阻抗表，搜尋那一列與正式那一支逐位相同；頻點有落在表外的（16、31.5、630 Hz）。"""
    axis = (16.0, 31.5, 50.0, 75.0, 100.0, 160.0, 250.0, 400.0, 630.0)
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    designs = designs_from_presets((("x0", TABLE),), load_material_gradient_settings(config_path("material_gradient.toml")), _table(TABLE))
    (searched,) = kept_impedance_rows(designs, axis, air=air, ranges=ranges)
    formal = np.asarray(surface_impedance(_measured().surface_material(), jnp.asarray(axis), air=air, ranges=ranges)[0])
    assert searched is not None and searched.dtype == formal.dtype == np.complex128
    assert searched.tobytes() == formal.tobytes() and len(set(searched.tolist())) == len(axis)


def test_every_builtin_fixed_product_gets_through_the_material_steps() -> None:
    """每一筆內建構造當固定成品都走得過評分的材料步驟（面片材料、整條低頻加幾何頻軸的樣板），不可跑到一半才壞。"""
    presets = presets_table()
    targets = tuple(f"fixed:{item.id}" for item in presets if not isinstance(item, LibraryPreset))
    table = fixed_candidates(targets, presets, ())
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    axis = np.asarray(sorted({*FEM_LANE_FREQUENCIES_HZ, *GEOMETRIC_LANE_FREQUENCIES_HZ}))
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    assert len(targets) >= 10
    for target in targets:
        designs = designs_from_presets((("x0", target),), settings, table)
        (material,), (row,) = design_materials(designs), kept_impedance_rows(designs, axis, air=air, ranges=ranges)
        design_templates(designs, jnp.asarray(axis), air=air, ranges=ranges)
        assert material_digest(material) == material_digest(TypeAdapter(SurfaceMaterial).validate_python(
            next(item.material for item in table if item.id == target))), target
        assert row is not None and row.shape == axis.shape and np.isfinite(row).all(), target


# ---- 整間房：換過的真的匯出，使用者材料讀資料夾裡凍結的那一份 ----

class _House(NamedTuple):
    folder: Path
    library: Path


@pytest.fixture(scope="module")
def houses(tmp_path_factory: pytest.TempPathFactory) -> dict[str, _House]:
    """``family``：前牆 a 區 24K 換成 48K、後牆一直不貼；``user``：前牆 a 區從使用者岩棉換成實測表、後牆留在使用者岩棉。"""
    base = tmp_path_factory.mktemp("houses")
    settings = case.small_settings(base / "settings.toml")
    family = case.staged_house(base / "family", {"x0@a": "glass_wool_24k_50mm", "xL": None}, settings=settings,
                               allowed={"x0@a": ("glass_wool_24k", "glass_wool_48k"), "xL": ("none", "glass_wool_48k")})
    user = case.staged_house(base / "user", {"x0@a": USER, "xL": USER}, settings=settings, entries=(_wool(),), fixed=(_measured(),),
                             allowed={"x0@a": (USER, TABLE), "xL": (USER,)})
    return {"family": _House(case.searched_house(family, {"x0@a->glass_wool_48k": -1.0, "xL->glass_wool_48k": 1.0}), base / "none"),
            "user": _House(case.searched_house(user, {f"x0@a->{TABLE}": -1.0}), _library(base / "materials.json", _wool(), _measured()))}


def _materials(scheme: Scheme) -> dict[str, SurfaceMaterial]:
    zones = scheme.scene.surface_zones_by_wall
    assert zones is not None
    return {f"{wall}@{zone.id}" if zone.area == "rectangle" else wall: zone.material for wall, found in zones.items() for zone in found}


def test_an_accepted_swap_reaches_the_exported_scheme(houses: dict[str, _House]) -> None:
    """帳本裡真的接受過一次換樣板，改善照重調後的值算、過門檻；結果檔與匯出方案都是換過的那一種。"""
    folder = houses["family"].folder
    _, rows = templates.read_template_ledger(folder / folder_files.TEMPLATES_FILE)
    decision = next(row.decision for row in rows if row.decision is not None)
    outcome = next(item for item in decision.outcomes if item.candidate == decision.accepted)
    assert decision.accepted == "x0@a->glass_wool_48k" and decision.baseline_value is not None and outcome.value is not None
    assert outcome.improvement == decision.baseline_value - outcome.value > decision.threshold
    found = direct_start.final_schemes(folder)
    settings = load_material_gradient_settings(Path(found.project.settings_path))
    chosen = {item.surface_id: item.preset_id for item in found.result.surfaces}
    assert chosen == dict.fromkeys(NAMES) | {"x0@a": settings.family_by_id("glass_wool_48k").template_preset}
    assert found.result.value == rows[-1].value
    exported, before = _materials(found.chosen)["x0@a"], _materials(found.original)["x0@a"]
    assert isinstance(exported, MountedOnWall) and exported.wall == before
    porous = next(item.material for item in presets_table() if item.id == chosen["x0@a"])
    flow = cast(list[Record], porous["layers"])[0]["flow_resistivity_pa_s_m2"]
    assert exported.layers[0].model_dump()["flow_resistivity_pa_s_m2"] == flow


def test_the_exported_scheme_keeps_the_walls_and_writes_the_sizes(houses: dict[str, _House]) -> None:
    """不貼的面留原牆、貼的面寫最終那組尺寸；方案代號換新，房間、喇叭、座位不動。"""
    found = direct_start.final_schemes(houses["family"].folder)
    chosen, original = _materials(found.chosen), _materials(found.original)
    assert {name for name in chosen if chosen[name] != original[name]} == {"x0@a"} and set(chosen) == set(original) == set(NAMES)
    spec = next(item for item in found.result.surfaces if item.surface_id == "x0@a")
    lined = chosen["x0@a"]
    assert isinstance(lined, MountedOnWall)
    assert [layer.model_dump()["thickness_m"] for layer in lined.layers] == [spec.thickness_m, spec.cavity_m]
    assert found.chosen.scheme_id != found.original.scheme_id
    assert (found.chosen.scene.room_m, found.chosen.speakers, found.chosen.receiver_set) == (
        found.original.scene.room_m, found.original.speakers, found.original.receiver_set)


def test_rebuilding_the_result_reads_the_frozen_materials(houses: dict[str, _House], tmp_path: Path) -> None:
    """結果與匯出都讀資料夾裡凍結的那一份材料：材料庫後來改了、刪了都一樣；拿產品構造清單就重建不出來；快照被改就拒收。"""
    folder, shelf = Path(shutil.copytree(houses["user"].folder, tmp_path / houses["user"].folder.name)), houses["user"].library
    project, result = read_direct_project(folder), read_result(folder)
    plan = direct_start.check_inputs(project)
    kept, table = plan.setup.room.kept, plan.setup.table

    def rebuilt(presets: Sequence[PresetMaterial] | None) -> object:
        return search_steps.result_from_ledger(folder, plan.setup.settings, kept, gradient_id=project.gradient_id, table=presets)

    assert rebuilt(table) == result and {item.surface_id: item.preset_id for item in result.surfaces if item.preset_id} == {"x0@a": TABLE, "xL": USER}
    with pytest.raises(ValueError, match=f"不認識：{USER}|{TABLE}"):
        rebuilt(None)
    final = search_steps.final_designs([(item.surface_id, item.preset_id) for item in result.surfaces], plan.setup.settings, kept,
                                       mount=project.mount, fixed_surfaces=project.fixed_surfaces, table=table)
    checked_design_identity(final, table)
    with pytest.raises(ValueError, match=f"preset {USER} 不在構造預設清單裡"):
        checked_design_identity(final, presets_table())
    before = _materials(direct_start.final_schemes(folder).chosen)
    assert before["x0@a"] == _measured().surface_material() and isinstance(before["xL"], MountedOnWall)
    porous = _wool().porous.model_dump(mode="json")
    _library(shelf, _wool(porous={**porous, "flow_resistivity_pa_s_m2": 9000.0}))
    assert _materials(direct_start.final_schemes(folder).chosen) == before
    shelf.unlink()
    assert _materials(direct_start.final_schemes(folder).chosen) == before
    snapshot = Path(str(project.materials_path))
    assert snapshot.name == SNAPSHOT_FILE and snapshot.parent == houses["user"].folder
    content = snapshot.read_bytes()
    snapshot.write_bytes(content.replace(b"20000.0", b"20001.0"))
    try:
        with pytest.raises(ValueError, match="材料快照.*跟開跑時不同"):
            direct_start.final_schemes(folder)
    finally:
        snapshot.write_bytes(content)


# ---- 材料庫：撞名、用不到的壞材料、固定成品當起跑 ----

def _clashing(path: Path) -> Path:
    """搜尋設定裡有一個家族的代號剛好是使用者材料那一個。"""
    return case.small_settings(path, ('"glass_wool_96k"', f'"{USER}"'))


WORDS: Final = f"材料「{_wool().label}」（{USER}）的代號跟搜尋設定的材料家族同名，請到材料庫改代號"


def _jobs(data: Path) -> GradientJobs:
    data.mkdir(exist_ok=True)
    return GradientJobs(data, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=config_path("capabilities.toml"), scheme_lock=threading.RLock())


def test_a_clashing_name_is_told_with_the_words_of_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    """材料代號跟搜尋設定的家族同名：命令列開跑、網頁講同一句，命令列不建資料夾、不起計算行程。同一份材料庫配原本的設定照開，快照凍結那一筆。"""
    shelf, spawned = _library(tmp_path / "materials.json", _wool()), case.fake_worker(monkeypatch)
    extra = ("--materials", str(shelf), "--allowed", f"x0@a=glass_wool_48k,{USER}")
    clashing = _clashing(tmp_path / "clash.toml")
    assert cli.main(case.start_arguments(tmp_path, *extra, "--settings", str(clashing))) == cli.EXIT_FAILED
    assert WORDS in capsys.readouterr().err and spawned == [] and not (tmp_path / "root").exists()
    jobs = _jobs(tmp_path / "data")
    _library(jobs.data_dir / "materials.json", _wool())
    with pytest.raises(PlanRefused) as refused:
        jobs._materials(load_material_gradient_settings(clashing))
    assert str(refused.value) == WORDS
    assert cli.main(case.start_arguments(tmp_path, *extra)) == 0
    ((spawn),) = spawned
    assert [item["id"] for item in json.loads(spawn.files[SNAPSHOT_FILE])["materials"]] == [USER]


def test_a_snapshot_that_clashes_is_refused_with_the_same_words(tmp_path: Path) -> None:
    """接續與終點讀資料夾裡的快照時，同一份快照配撞名的設定拒收、講同一句；配原本的設定照接成家族。"""
    staging = case.staged_house(tmp_path / "root", {"x0@a": USER}, {"x0@a": (USER,)}, settings=case.small_settings(tmp_path / "plain.toml"), entries=(_wool(),))
    request = json.loads((staging / folder_files.REQUEST_FILE).read_bytes())
    asked = StartRequest.model_validate(request)
    assert {USER} < {item.id for item in direct_plan.snapshot_materials(asked).settings.family}
    with pytest.raises(MaterialsRefused) as refused:
        direct_plan.snapshot_materials(asked.model_copy(update={"settings_path": str(_clashing(tmp_path / "clash.toml"))}))
    assert str(refused.value) == WORDS


def test_an_invalid_cavity_only_matters_when_the_material_is_reachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    """空腔下限不合格的材料：准用清單用不到就只提醒、照開、快照不帶它；用得到就拒收、講到材料頁改，不建資料夾。"""
    shelf = _library(tmp_path / "materials.json", _wool(cavity={"adjustable": True, "range_m": [0.0005, 0.1], "initial_m": 0.04}))
    spawned = case.fake_worker(monkeypatch)
    assert cli.main(case.start_arguments(tmp_path, "--materials", str(shelf), "--allowed", f"x0@a=glass_wool_48k,{USER}")) == cli.EXIT_FAILED
    said = capsys.readouterr().err
    assert all(word in said for word in (USER, "空腔", "請到材料頁")) and spawned == [] and not (tmp_path / "root").exists()
    assert cli.main(case.start_arguments(tmp_path, "--materials", str(shelf), "--allowed", "x0@a=glass_wool_48k,none")) == 0
    assert "這一跑用不到這筆材料，略過" in caplog.text and SNAPSHOT_FILE not in spawned[0].files


BAD: Final = _wool(id="idle_rock", label="閒置岩棉", porous=_wool().porous.model_dump(mode="json") | {"flow_resistivity_pa_s_m2": 3000.0})
FIX: Final = ("idle_rock", "3000", "實測阻抗")


def test_physics_only_refuses_a_material_the_lists_can_reach() -> None:
    """流阻 3000 的岩棉物理算不出來：准用清單走不到只回提醒，走得到才擋、同一句原因；離開之後精度設定原樣。"""
    base = SearchMaterials(load_material_gradient_settings(config_path("material_gradient.toml")), presets_table(), ())

    def checked(reachable: set[str]) -> tuple[str, ...]:
        return check_reachable_materials(base, (31.5, 63.0, 125.0), reachable=reachable, density_kg_m3=1.2, sound_speed_m_s=343.0, entries=(BAD, _wool()))

    (note,) = checked({"glass_wool_48k", USER})
    assert note.startswith("這一跑用不到這筆材料，略過") and all(word in note for word in ("閒置岩棉", *FIX))
    with pytest.raises(MaterialsRefused) as refused:
        checked({"glass_wool_48k", BAD.id})
    assert str(refused.value) in note


@pytest.mark.parametrize("used", [False, True], ids=("idle", "used"))
@pytest.mark.parametrize("route", ["command", "page"])
def test_the_command_and_the_page_agree_on_what_is_reachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, used: bool) -> None:
    """同一筆物理算不出來的岩棉，命令列開跑（材料快照＋開跑前核可達材料）與網頁預覽用同一個「用不用得到」：用不到就放、用得到就拒，
    都點名是哪一筆、流阻多少、改用實測阻抗。"""
    allowed = ("glass_wool_48k", BAD.id) if used else ("glass_wool_48k", "none")
    refused, notes = None, list[str]()
    if route == "page":
        jobs = _jobs(tmp_path / "data")
        _library(jobs.data_dir / "materials.json", BAD)
        scheme = scheme_from_document(scheme_document(bare=True))
        zones = {name: {WHOLE_WALL_KEY: ZoneDesign(mode="keep_original")} for name in ("floor", "ceiling", "xL", "y0", "yL")}
        design = DesignSettings(scheme_id="room", zones={**zones, "x0": {"b": ZoneDesign(mode="keep_original"), "a": ZoneDesign(mode="search", allowed=allowed)}})
        try:
            jobs.plan(scheme, design, GradientRequest(), material_warnings=notes)
        except PlanRefused as error:
            refused = str(error)
        assert used or all(word in "\n".join(notes) for word in FIX)
    else:
        spawned, shelf = case.fake_worker(monkeypatch), _library(tmp_path / "materials.json", BAD)
        assert cli.main(case.start_arguments(tmp_path, "--materials", str(shelf), "--allowed", f"x0@a={','.join(allowed)}")) == 0
        files = spawned[0].files
        assert (SNAPSHOT_FILE in files) is used
        request = StartRequest.model_validate_json(files[folder_files.REQUEST_FILE])
        if used:
            (tmp_path / SNAPSHOT_FILE).write_bytes(files[SNAPSHOT_FILE])
            request = request.model_copy(update={"materials_path": str(tmp_path / SNAPSHOT_FILE)})
        plan = direct_start.search_plan(scheme_from_document(json.loads(Path(request.scheme_path).read_bytes())), request, source_version="0" * 64)
        try:
            with double_precision():
                direct_reach.passive_reading(plan.reach(), density_kg_m3=1.2, sound_speed_m_s=343.0)
        except direct_reach.ReachRefused as error:
            refused = str(error)
    assert (refused is not None) is used, refused
    assert not used or all(word in str(refused) for word in FIX), refused


def test_a_fixed_product_cannot_be_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """拿固定成品當起跑構造：當場拒收、講只能整塊選或不選，不建資料夾、不起計算行程。"""
    shelf, spawned = _library(tmp_path / "materials.json", _fixed(), _wool()), case.fake_worker(monkeypatch)
    arguments = case.start_arguments(tmp_path, "--materials", str(shelf))
    place = arguments.index("--presets") + 1
    arguments[place] = arguments[place].replace(case.START_PRESET, FIXED)
    assert cli.main(arguments) == cli.EXIT_FAILED
    assert "整塊選或不選" in capsys.readouterr().err and spawned == [] and not (tmp_path / "root").exists()


# ---- 哪些東西換了要當成另一場；方案的空氣與頻點 ----

@pytest.mark.parametrize("changed", ["template_settings", "score_program"])
def test_other_template_settings_or_scoring_code_is_another_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    """換材料的設定、或評分程式改了一行：同一份輸入再開是另一個搜尋代號；拿舊的那一場接續要拒收、講從頭重跑。"""
    package, settings = tmp_path / "calculation", tmp_path / "settings.toml"
    code = package / "scoring" / "check.py"
    code.parent.mkdir(parents=True)
    code.write_text("def score(value): return value\n", encoding="utf-8")
    real = calculation_fingerprint
    monkeypatch.setattr(direct_start, "calculation_fingerprint", lambda *, capabilities_path: real(capabilities_path=capabilities_path, package_root=package))
    case.small_settings(settings)

    def opened(name: str) -> DirectProject:
        root = tmp_path / name
        staging = case.staged_house(root, {"x0@a": case.START_PRESET}, {"x0@a": ("glass_wool_48k",)}, settings=settings, scheme_path=str(tmp_path / "scheme.json"))
        folder = case.searched_house(staging, {})
        return read_direct_project(folder)

    (tmp_path / "scheme.json").write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    before, same = opened("before"), opened("same")
    if changed == "template_settings":
        text = settings.read_text(encoding="utf-8")
        head, tail = text.split("[templates]", 1)
        settings.write_text(head + "[templates]" + tail.replace("max_rounds = 1", "max_rounds = 2", 1), encoding="utf-8")
    else:
        code.write_text("def score(value): return abs(value)\n", encoding="utf-8")
    after = opened("after")
    assert before.gradient_id == same.gradient_id != after.gradient_id and before.settings_fingerprint == after.settings_fingerprint
    with pytest.raises(ValueError, match=("換樣板設定" if changed == "template_settings" else "評分程式") + ".*從頭重跑"):
        direct_start.check_inputs(before)


def test_the_plan_uses_the_air_the_scheme_wrote(tmp_path: Path) -> None:
    """材料用方案寫的空氣（密度 1.18、音速 340），不拿預設值；同一間房換回 1.2、343 算出來的材料阻抗就不同。"""
    def plan(density: float, speed: float) -> direct_start.SearchPlan:
        document = scheme_document(bare=True)
        cast(Record, document["scene"]).update(density_kg_m3=density, sound_speed_m_s=speed)
        staging = case.staged_house(tmp_path / f"{speed:g}", {"x0@a": case.START_PRESET}, {"x0@a": ("glass_wool_48k",)}, document=document,
                                    settings=case.small_settings(tmp_path / "settings.toml"))
        request = StartRequest.model_validate_json((staging / folder_files.REQUEST_FILE).read_bytes())
        return direct_start.search_plan(scheme_from_document(document), request, source_version="0" * 64)

    def impedance(found: direct_start.SearchPlan) -> bytes:
        (point, *_) = (item for item in found.reach().points if item.surface_id == "x0@a")
        return np.asarray(surface_impedance(point.material, jnp.asarray((63.0, 125.0)), air=found.air, ranges=found.ranges)[0]).tobytes()

    thin, usual = plan(1.18, 340.0), plan(1.2, 343.0)
    assert thin.air == construction_environment(density_kg_m3=1.18, sound_speed_m_s=340.0)[0] != usual.air
    assert (thin.air.air_density_kg_m3, thin.air.sound_speed_m_s) == (1.18, 340.0) and impedance(thin) != impedance(usual)


def test_a_low_frequency_axis_never_breaks_a_search_halfway(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """低頻頻點的設定不會害一場算到一半才壞：寫了不認得的名字，開跑就停、點名那一格、不留搜尋資料夾；沒寫的照正式 04 的預設那一條
    （跟明寫 ``search_octave_24`` 同一組頻點），整場跑得完；寫了 ``search_octave_48`` 就用那一條。"""
    settings, opened = case.small_settings(tmp_path / "settings.toml"), list[int]()
    formal = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)[0]
    for name, wanted in (("no_such_axis", None), (None, formal), (LowFrequencyAxis.SEARCH_48.value, low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH_48)[0])):
        document = scheme_document(bare=True)
        scene = cast(Record, document["scene"])
        scene |= {"low_frequency_axis": name}
        if name is None:
            del scene["low_frequency_axis"]
        root = tmp_path / str(name)
        staging = case.staged_house(root, {"x0@a": case.START_PRESET}, {"x0@a": ("glass_wool_48k",)}, document=document, settings=settings)
        with case.hand_engine(lambda project: case.house_problem(project, {}), worker, before_named=lambda: opened.append(1)):
            code = worker.run_worker(staging, "start")
        named = [path for path in root.iterdir() if path.is_dir() and path != staging]
        said = capsys.readouterr().err
        if wanted is None:
            assert (code, named, opened) == (worker.EXIT_FAILED, [], []) and "low_frequency_axis" in said, said
            continue
        assert code == worker.EXIT_DONE and len(named) == 1, said
        plan = direct_start.check_inputs(read_direct_project(named[0]))
        np.testing.assert_array_equal(plan.six.fem_frequencies_hz, wanted)
