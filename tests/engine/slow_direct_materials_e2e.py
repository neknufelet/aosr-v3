"""直解材料端到端（本機重考卷，雲端快卷不收；處理器雙精度，不用顯卡）：真的命令列，不換任何一段（#2216）。

開跑 → 走到調厚度那一輪停下 → 把材料庫改掉 → 接續 → 報告 → 終點（正式 04 兩次），整條只跑一次，後面每一題都讀同一個資料夾。
房間是公開合成的 3.6 × 2.7 × 1.8 m 小房；地板、天花板換成型錄材料固定不動，x0 從使用者自建的岩棉起跑、准用一張合成的實測表，
xL 從內建玻璃棉起跑、准用一份使用者自組的厚吸音構造，y0、yL 固定在原牆。可調的貼材貼在原牆上。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Final, NamedTuple, cast

import pytest
from pydantic import TypeAdapter

from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL
from aosr.geometry.shoebox import Wall
from aosr.gradient import folder_files
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient.direct_start import final_schemes
from aosr.gradient.export_materials import material_digest
from aosr.gradient.formal_records import FORMAL_CATEGORIES
from aosr.gradient.result_documents import DirectProject, direct_gradient_id, read_direct_endpoint, read_direct_project, read_result
from aosr.gradient.search_steps import pre_loop_complete
from aosr.gradient.start_config import presets_table
from aosr.materials import library
from aosr.materials.construction_models import Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import SNAPSHOT_FILE, snapshot_bytes
from aosr.reporting.scheme import Scheme, load_scheme
from tests.engine import _direct_engine_cases as case
from tests.engine._formal_case import PURPOSE

USER: Final = "rock_wool_60k"
BUILT: Final = "own_thick_absorber"
TABLE: Final = "own_measured_table"
FLOOR, CEILING = "glass_wool_24k_50mm", "slotted_wood_typ9_absorber40_gap98"
FIXED: Final = {"floor": FLOOR, "ceiling": CEILING, "y0": SCHEME_MATERIAL, "yL": SCHEME_MATERIAL}
STARTS: Final = ("none", "none", USER, "glass_wool_48k_50mm_gap50", "none", "none")
ALLOWED: Final = {"x0": (USER, f"fixed:{TABLE}"), "xL": ("glass_wool_48k", f"fixed:{BUILT}")}
# 合成的實測表（不是真實量測）：從 20 Hz 起就接近空氣特性阻抗，沒有虛部，標「近似」。
ROWS: Final = ((20.0, 900.0), (50.0, 700.0), (100.0, 600.0), (400.0, 480.0), (1600.0, 440.0), (6300.0, 430.0))
_ENTRY: Final[TypeAdapter[library.LibraryEntry]] = TypeAdapter(library.LibraryEntry)
_MATERIAL: Final[TypeAdapter[SurfaceMaterial]] = TypeAdapter(SurfaceMaterial)


def _porous(thickness_m: float, flow: float) -> case.Record:
    return {"kind": "porous", "thickness_m": thickness_m, "flow_resistivity_pa_s_m2": flow, "material_class": "fibrous"}


def own_wool(flow: float = 20000.0) -> library.OptimizableEntry:
    return cast(library.OptimizableEntry, _ENTRY.validate_python({
        "kind": "optimizable", "id": USER, "label": "60K 岩棉（自填）", "provenance": "model", "source": "使用者自填流阻", "porous": _porous(0.05, flow),
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}))


def own_products() -> tuple[library.FixedEntry, library.FixedEntry]:
    """使用者自填的兩份固定成品：一份分層構造、一張沒有虛部的實測表。"""
    built = {"kind": "fixed", "id": BUILT, "label": "自組厚吸音板（自填）", "provenance": "model", "source": "自填構造",
             "material": {"kind": "assembly", "layers": [_porous(0.2, 10000.0), {"kind": "air", "thickness_m": 0.2}], "backing": "rigid"}}
    table = {"kind": "fixed", "id": TABLE, "label": "實測吸音板（自填、沒有虛部）", "provenance": "measured", "source": "合成考卷用",
             "material": {"kind": "measured_impedance", "source_and_conditions": "合成考卷用表，非真實量測",
                          "points": [{"frequency_hz": frequency, "real_pa_s_m": value} for frequency, value in ROWS],
                          "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [_porous(0.05, 16000.0)]}}}
    first, second = (cast(library.FixedEntry, _ENTRY.validate_python(document)) for document in (built, table))
    return first, second


def shelf(path: Path, wool: library.OptimizableEntry, *products: library.FixedEntry) -> None:
    path.write_text(library.dump_user_library((wool, *products)), encoding="utf-8")


def walls(scheme: Scheme) -> dict[str, SurfaceMaterial]:
    """方案寫的六面材料，照檔案上的字讀，不經搜尋。"""
    zones = scheme.scene.surface_zones_by_wall
    assert zones is not None
    return {wall: found[0].material for wall, found in zones.items()}


def original_walls() -> dict[str, SurfaceMaterial]:
    """方案原本的六面：每一面一個固定阻抗，照房間檔的數字直接寫成材料。"""
    values = case.scored_room("direct-materials").scene.impedance_pa_s_per_m_by_wall
    assert values is not None
    return {wall: ConstantImpedance(kind="constant_impedance", impedance_pa_s_m=value) for wall, value in values.items()}


def catalogue(name: str) -> SurfaceMaterial:
    return _MATERIAL.validate_python(next(item.material for item in presets_table() if item.id == name))


class Runs(NamedTuple):
    """整條跑完：搜尋資料夾、停下那一刻抄的一份、每一段的輸出。"""

    folder: Path
    stopped: Path
    said: Mapping[str, case.Finished]
    snapshot: bytes

    @property
    def project(self) -> DirectProject:
        return read_direct_project(self.folder)

    @property
    def template_rows(self) -> tuple[templates.TemplateRow, ...]:
        return templates.read_template_ledger(self.folder / folder_files.TEMPLATES_FILE)[1]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    directory = tmp_path_factory.mktemp("direct-materials")
    command, root, own = case.CommandLine(directory), directory / "root", directory / "library.json"
    (directory / "scheme.json").write_text(case.scored_room("direct-materials").model_dump_json(), encoding="utf-8")
    settings = case.small_settings(directory / "settings.toml")
    shelf(own, own_wool(), *own_products())
    fixed = (item for name, material in FIXED.items() for item in ("--fixed-surface", f"{name}={material}"))
    allowed = (item for name, targets in ALLOWED.items() for item in ("--allowed", f"{name}={','.join(targets)}"))
    folder, _ = command.stopped_at_rounds(
        root, "start", "--scheme", str(directory / "scheme.json"), "--purpose", PURPOSE, "--root", str(root), "--input-version", "v-e2e",
        "--presets", ",".join(STARTS), "--mount", "on_wall", "--settings", str(settings), "--materials", str(own), "--max-steps", "1", *fixed, *allowed)
    stopped = Path(shutil.copytree(folder, directory / "stopped" / folder.name))
    # 停著的時候材料庫被改：岩棉換了流阻、實測表整份不見。
    shelf(own, own_wool(30000.0), own_products()[0])
    command.run("resume", "resume", str(folder))
    command.run("report", "report", "--folder", str(folder))
    command.run("endpoint", "endpoint", str(folder))
    command.run("report-endpoint", "report", "--folder", str(folder))
    return Runs(folder, stopped, command.done, (stopped / SNAPSHOT_FILE).read_bytes())


def test_the_start_reads_every_listed_product_and_freezes_them(runs: Runs) -> None:
    """開跑逐份讀准用清單點名的成品：沒有虛部的那張表當場講明是近似；用到的使用者材料整份存進資料夾，標頭記每一份的摘要。"""
    assert runs.said["start"].code == 3, runs.said["start"].said
    assert f"固定材料 {TABLE}" in runs.said["start"].said and "沒有虛部" in runs.said["start"].said and "近似" in runs.said["start"].said
    built, table = own_products()
    assert runs.project.allowed_targets == {name: tuple(targets) for name, targets in ALLOWED.items()} | {
        name: runs.project.allowed_targets[name] for name in runs.project.allowed_targets if name not in ALLOWED}
    assert runs.project.materials_sha256 == hashlib.sha256(runs.snapshot).hexdigest()
    assert {item["id"] for part in json.loads(runs.snapshot).values() if isinstance(part, list) for item in part} == {USER, BUILT, TABLE}
    header, _ = templates.read_template_ledger(runs.folder / folder_files.TEMPLATES_FILE)
    assert {f"fixed:{entry.id}": material_digest(entry.surface_material()) for entry in (built, table)}.items() <= header.fixed_candidate_digests.items()


def test_own_wool_is_searched_from_start_to_result(runs: Runs) -> None:
    """使用者自建的岩棉從開跑到出結果真的走一遍：主帳本標頭的 x0 是它、每一列都有有限的分數，最後寫得出結果檔。"""
    assert runs.said["resume"].code == 0, runs.said["resume"].said
    header, rows = ledger.read_ledger(runs.folder / folder_files.LEDGER_FILE)
    assert dict(header.surfaces) == {name: None if start == "none" else start for name, start in zip(Wall.wall_names(), STARTS, strict=True)}
    assert header.fixed_surfaces == FIXED
    assert {row.phase for row in rows} >= {"descent", "retune", "round_decision"} and all(math.isfinite(row.value) for row in rows)
    result = read_result(runs.folder)
    assert len(result.surfaces) == 6 and result.gradient_id == runs.folder.name and math.isfinite(result.value)


def test_a_changed_library_never_reaches_a_running_search(runs: Runs) -> None:
    """停著的時候材料庫改了流阻、刪了實測表：接續、報告與終點都照資料夾裡那一份算完，快照一個位元沒動。"""
    assert {name: runs.said[name].code for name in ("resume", "report", "endpoint")} == {"resume": 0, "report": 0, "endpoint": 0}
    assert (runs.folder / SNAPSHOT_FILE).read_bytes() == runs.snapshot == snapshot_bytes((own_wool(),), own_products())
    with case.doubles():
        final = walls(final_schemes(runs.folder).chosen)
    assert final == walls(load_scheme(runs.folder / "scheme-endpoint.json"))


def test_a_listed_measured_table_is_tried_and_reaches_the_formal_run(runs: Runs) -> None:
    """准用清單裡的實測表真的被試到、評得出分數，而且換上去；交給正式 04 的方案裡 x0 就是那張表，一個數字都沒變。"""
    first = {row.candidate: row.value for row in runs.template_rows if row.round == 0 and row.phase == "quick_score"}
    assert set(first) == {f"x0->fixed:{TABLE}", f"xL->fixed:{BUILT}"} and all(value is not None and math.isfinite(value) for value in first.values()), first
    accepted = [row.decision.accepted for row in runs.template_rows if row.decision is not None and row.decision.accepted is not None]
    assert f"x0->fixed:{TABLE}" in accepted, accepted
    found = walls(load_scheme(runs.folder / "scheme-endpoint.json"))["x0"]
    assert found == own_products()[1].surface_material()
    assert isinstance(found, MeasuredImpedance) and [(point.frequency_hz, point.real_pa_s_m, point.imag_pa_s_m) for point in found.points] == [
        (frequency, value, 0.0) for frequency, value in ROWS]


def test_a_search_with_lists_reports_and_finishes(runs: Runs) -> None:
    """帶准用清單的案件報告印得出來、終點算得完：選定規格與原牆各一份正式 04，六類都有數字，報告接著印終點那一節。"""
    assert runs.said["endpoint"].code == 0, runs.said["endpoint"].said
    record = read_direct_endpoint(runs.folder)
    assert record.gradient_id == runs.folder.name and record.device == "cpu" and record.exported_scheme == "scheme-endpoint.json"
    for run in (record.chosen, record.original):
        assert (runs.folder / run.report_file).is_file() and run.scores is not None
        assert set(run.scores.model_dump()["categories"]) == set(FORMAL_CATEGORIES)
    before, after = runs.said["report"], runs.said["report-endpoint"]
    assert before.code == after.code == 0 and "終點正式 04 重算" in after.said and "終點正式 04 重算" not in before.said


def test_fixed_faces_stay_untouched_through_a_stop_and_a_resume(runs: Runs) -> None:
    """停在前段收好的地方、接著算不重算；固定的四面從頭到尾沒有變數、材料原封不動，專案檔也沒有改寫。"""
    status = folder_files.GradientStatus.model_validate_json((runs.stopped / folder_files.STATUS_FILE).read_text(encoding="utf-8"))
    assert status.state == "stopped" and not (runs.stopped / folder_files.RESULT_FILE).exists()
    assert pre_loop_complete(ledger.read_ledger(runs.stopped / folder_files.LEDGER_FILE)[1])
    before, after = ((folder / folder_files.LEDGER_FILE).read_bytes() for folder in (runs.stopped, runs.folder))
    assert after.startswith(before) and len(after) > len(before)
    assert (runs.stopped / folder_files.PROJECT_FILE).read_bytes() == (runs.folder / folder_files.PROJECT_FILE).read_bytes()
    result = read_result(runs.folder)
    assert runs.project.fixed_surfaces == FIXED
    assert {item.surface_id: item.fixed_material_id for item in result.surfaces if item.fixed_material_id is not None} == FIXED
    assert {name.partition(".")[0] for name in ledger.read_ledger(runs.folder / folder_files.LEDGER_FILE)[0].variable_names} == {"x0", "xL"}


def test_the_exported_scheme_and_the_report_carry_the_fixed_materials(runs: Runs) -> None:
    """匯出的方案：地板、天花板就是型錄那一份、一個數字都沒變，y0、yL 就是原牆，可調的 xL 貼在自己的原牆上；報告逐面印得出固定用的是哪一份。"""
    original, final = original_walls(), walls(load_scheme(runs.folder / "scheme-endpoint.json"))
    assert (final["floor"], final["ceiling"]) == (catalogue(FLOOR), catalogue(CEILING))
    assert (final["y0"], final["yL"]) == (original["y0"], original["yL"])
    lined = final["xL"]
    assert isinstance(lined, MountedOnWall) and lined.wall == original["xL"]
    lines = runs.said["report-endpoint"].said.splitlines()
    assert all(any(name in line and material in line for line in lines) for name, material in FIXED.items()), lines


def test_every_record_says_the_lining_is_on_the_original_wall(runs: Runs) -> None:
    """專案檔、代號、兩本帳、結果檔都記著貼在原牆上，標頭綁住原牆（主帳本固定型錄材料那兩面綁那一份材料）；改成剛背就是另一個代號。"""
    project = runs.project
    assert project.mount == MOUNT_ON_WALL and direct_gradient_id(project) == runs.folder.name
    assert direct_gradient_id(project.model_copy(update={"mount": "rigid"})) != runs.folder.name
    main = ledger.read_ledger(runs.folder / folder_files.LEDGER_FILE)[0]
    template = templates.read_template_ledger(runs.folder / folder_files.TEMPLATES_FILE)[0]
    assert main.mount == template.mount == MOUNT_ON_WALL
    original = original_walls()
    assert template.kept_digests == {name: material_digest(material) for name, material in original.items()}
    assert main.kept_digests == {name: material_digest(material) for name, material in (
        original | {"floor": catalogue(FLOOR), "ceiling": catalogue(CEILING)}).items()}
    result = read_result(runs.folder)
    lined, = (item for item in result.surfaces if item.surface_id == "xL")
    start = catalogue(str(lined.preset_id))
    assert isinstance(start, Assembly) and isinstance(original["xL"], ConstantImpedance)
    assert lined.material_digest == material_digest(MountedOnWall(kind="mounted_on_wall", layers=start.layers, wall=original["xL"]))
    assert result.mount == MOUNT_ON_WALL and {item.mount for item in result.surfaces} == {MOUNT_ON_WALL}
