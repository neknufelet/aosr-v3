"""直解的成對綁定與牆面分區（#2216）：兩片綁成一對就一起換、一起動；帳本哪一列破壞成對都要認出來；分區的片一片不少。

八片的小房間：地板、天花、x0、xL 整面，y0 與 yL 各切 a、b；交給搜尋的是 y0@a、y0@b、yL@a，其餘固定用原牆。
分數是左右不對稱的二次式（成對兩片的權重與目標都不同），牆與數字全部是自編的。
"""
from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest

from aosr.config.material_gradient import SCHEME_MATERIAL, MaterialGradientSettings
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import BoundaryKey, named_materials, partition_identity, patch_key
from aosr.gradient import cli, direct_plan, direct_start, folder_files, search_steps
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient import template_segment as segment
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.descent import KinkedObjective, design_bounds, design_names
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces
from aosr.gradient.result_documents import (
    GradientResult, direct_gradient_id, file_sha256, read_direct_project, read_result, write_json_atomic,
)
from aosr.gradient.search_steps import GradientProblem
from aosr.gradient.start_config import designs_for, presets_table
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.ties import TieBroken
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import scene_with_materials
from tests.engine import _direct_engine_cases as case
from tests.engine._direct_case import NAMES as HOUSE_NAMES
from tests.engine._direct_case import ROOM, scheme_document
from tests.engine._direct_engine_cases import Record
from tests.engine._material_gradient_cases import PURPOSE

type Ties = tuple[tuple[str, str], ...]

WOOL, WOOL24, WOOL96 = "glass_wool_48k", "glass_wool_24k", "glass_wool_96k"
GAP50, PLAIN24, PLAIN96 = "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm", "glass_wool_96k_50mm"
PATCHES: Final = ("floor", "ceiling", "x0", "xL", "y0@a", "y0@b", "yL@a", "yL@b")
SEARCHED: Final = ("y0@a", "y0@b", "yL@a")
STARTS: Final = tuple(GAP50 if name in SEARCHED else None for name in PATCHES)
FIXED: Final = {name: SCHEME_MATERIAL for name in PATCHES if name not in SEARCHED}
TIES: Final[Ties] = (("y0@a", "yL@a"),)
MIDDLE: Final[Ties] = (("y0@a", "y0@b"),)  # 跟著走的 y0@b 後面還有 yL@a
# 成對兩片都換成 96K 時各扣這麼多，讓「一對一起換」真的被接受一次。
OFFSETS: Final = {f"y0@a->{WOOL96}": -0.5, f"yL@a->{WOOL96}": -0.5}
LEDGERS: Final = (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE)


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.doubles(), case.shared_plans():
        yield


def _settings(per_round: int) -> MaterialGradientSettings:
    """三族棉、各三種厚度，輪數與步數都小；``per_round`` 是每輪最多確認幾個候選。"""
    def family(name: str, presets: list[str], cavity: float | None) -> Record:
        return {"id": name, "presets": presets, "thicknesses_m": [0.05, 0.1, 0.2], "cavity_range_m": [0.0, 0.25], "max_total_depth_m": 0.3,
                "template_preset": presets[-1], "initial_thickness_m": 0.05, "initial_cavity_m": cavity}

    return MaterialGradientSettings.model_validate({
        "descent": {"max_steps": 2, "initial_step": 0.01, "backtrack_ratio": 0.5, "armijo_constant": 1e-4, "gradient_norm_stop": 0.01,
                    "min_step": 1e-6, "warm_start": False},
        "retune": {"steps": 3}, "export": {"min_cavity_m": 0.001},
        "candidates": {"max_per_round": per_round, "improvement_threshold": 0.01, "max_rounds": 4, "max_evaluations": 2000},
        "templates": {"max_per_round": 2, "max_rounds": 3, "max_evaluations": 1500, "max_seconds": 7200},
        "family": [family(WOOL, ["glass_wool_48k_50mm", GAP50], 0.05), family(WOOL24, [PLAIN24], None), family(WOOL96, [PLAIN96], None)]})


class ZoneCase:
    """八片那間房的一場搜尋：棉板權重是片序加一、目標 0.2 m，空腔權重 10、目標 0.03＋0.01×片序；``flat`` 是恆為零的目標。"""

    def __init__(self, ties: Ties = (), *, per_round: int = 3, flat: bool = False, allowed: Mapping[str, tuple[str, ...]] | None = None) -> None:
        self.settings, self.flat, self.counter = _settings(per_round), flat, [0]
        self.kept: dict[BoundaryKey, SurfaceMaterial] = {
            patch_key(name): ConstantImpedance(impedance_pa_s_m=20000.0 + 1000.0 * index) for index, name in enumerate(PATCHES)}
        self.designs = designs_for(STARTS, self.settings, kept=self.kept, fixed_surfaces=FIXED, table=presets_table())
        self.header = case.main_header(self.designs, self.settings, {
            "kept_digests": ledger._kept_digests(self.designs), "ties": ties, "fixed_surfaces": FIXED,
            "boundary_patches": partition_identity(tuple(patch_key(name) for name in PATCHES))})
        self.context = rounds.TemplateContext(self.settings, presets_table(), named_materials(self.kept), self.objective,
                                              fixed_surfaces=expanded_fixed_surfaces(FIXED, PATCHES), max_depths={}, allowed=allowed, ties=ties)

    def objective(self, designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        weight, target, offset = list[float](), list[float](), 0.0
        for index, design in enumerate(designs):
            offset += OFFSETS.get(rounds.candidate_id(design.surface_id, rounds.target_of(design.preset_id, self.settings)), 0.0)
            for name in design.variables:
                hollow = name == design.cavity_variable
                weight.append(0.0 if self.flat else 10.0 if hollow else index + 1.0)
                target.append(0.03 + 0.01 * index if hollow else 0.2)
        return case.Bowl(weight, target, offset=0.0 if self.flat else 20.0 + offset, counter=self.counter).objective()

    def problem(self) -> GradientProblem:
        return GradientProblem(self.designs, self.settings, self.objective(self.designs), self.header, self.kept, self.context, "5" * 32)

    def run(self, folder: Path) -> Path:
        folder.mkdir()
        search_steps.start_search(case.direct_folder(folder), self.problem(), should_stop=None)
        return folder

    def template_header(self, folder: Path | None = None) -> templates.TemplateHeader:
        digest = "e" * 64 if folder is None else file_sha256(folder / folder_files.LEDGER_FILE)
        return search_steps.template_header_for(self.header, self.settings, self.kept, base_ledger_sha256=digest, allowed=self.context.allowed,
                                                table=self.context.presets)

    def origin(self, folder: Path) -> templates.TemplateStart:
        header, rows = ledger.read_ledger(folder / folder_files.LEDGER_FILE, expected_header=self.header)
        return search_steps.template_start(header, rows)

    def resume_templates(self, folder: Path) -> segment.TemplateResult:
        return segment.resume_template_rounds(self.context, folder / folder_files.TEMPLATES_FILE, self.template_header(folder), self.origin(folder))

    def replay(self, folder: Path) -> GradientResult:
        return search_steps.result_from_ledger(folder, self.settings, self.kept, gradient_id="5" * 32, expected_header=self.header,
                                               expected_template_header=self.template_header(folder), table=self.context.presets)


@pytest.fixture(scope="module")
def tied(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """y0@a 與 yL@a 成對跑完的一場；要改帳本的題先抄一份。"""
    return ZoneCase(TIES).run(tmp_path_factory.mktemp("ties") / "tied")


# ---- 帳本的列 ----

def _cells(row: Record) -> list[str]:
    return cast(list[str], row["theta_hex"])


def _presets(row: Record) -> dict[str, str | None]:
    return {name: preset for name, preset in cast(list[tuple[str, str | None]], row["surfaces"])}


def _patch_cells(row: Record, names: Sequence[str], patch: str) -> list[str]:
    return [value for name, value in zip(names, _cells(row), strict=True) if name.partition(".")[0] == patch]


def _set(row: Record, names: Sequence[str], name: str, value: float) -> None:
    _cells(row)[names.index(name)] = value.hex()


def _names(row: Record) -> list[str]:
    return cast(list[str], row["variable_names"])


def _copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


def _after_first_decision(path: Path, phase: str) -> int:
    """留到第一列決定之後再多一列：第二輪只做了一半。"""
    rows = case.documents(path)[1:]
    first = next(index for index, row in enumerate(rows) if row["phase"] == phase)
    assert first + 2 < len(rows), "這一場只有一輪，截不出半輪"
    return first + 2


def _handed_over(rows: Sequence[Record], decision: Record) -> tuple[Record, Record]:
    """那一輪交出去的一點記在兩列：重調的最後一列與決定列。"""
    accepted = cast(Record, decision["decision"])["accepted"]
    phase = "baseline_retune" if accepted is None else "candidate_retune"
    last = next(row for row in reversed(rows) if row["round"] == decision["round"] and row["phase"] == phase and row["candidate"] == accepted)
    return last, decision


def _same_search(folder: Path, whole: Path) -> bool:
    """兩本帳每一列（不算秒數）與結果的每一片都相同；主帳本重寫過，換樣板標頭記的整份摘要會跟著秒數變。"""
    main = case.without_seconds(folder / LEDGERS[0]) == case.without_seconds(whole / LEDGERS[0])
    return main and case.without_seconds(folder / LEDGERS[1])[1:] == case.without_seconds(whole / LEDGERS[1])[1:] and (
        read_result(folder).surfaces == read_result(whole).surfaces)


def _resumed_alike(zones: ZoneCase, whole: Path, scratch: Path) -> bool:
    """兩本帳各截在第二輪中間，接著跑都要跟一口氣跑完的相同。"""
    alike = []
    for name, phase in zip(LEDGERS, ("round_decision", "template_decision"), strict=True):
        folder = _copy(whole, scratch / f"{whole.name}-{name}")
        (folder / folder_files.RESULT_FILE).unlink()
        if name == LEDGERS[0]:
            (folder / LEDGERS[1]).unlink()
        case.cut_copy(whole / name, folder / name, _after_first_decision(whole / name, phase))
        search_steps.continue_search(folder, zones.problem(), should_stop=None)
        alike.append(_same_search(folder, whole))
    return all(alike)


# ---- 命令列與整間房 ----

HOUSE_STARTS: Final = {"y0": GAP50, "yL": GAP50, "xL": PLAIN24}
HOUSE_OFFSETS: Final = {f"y0->{WOOL96}": -1.0, f"yL->{WOOL96}": -1.0}


def _command(folder: Path, *ties: str) -> list[str]:
    """命令列：y0、yL 兩面同一個樣板，xL 是另一個，其餘固定用方案的材料。"""
    folder.mkdir(exist_ok=True)
    (folder / "scheme.json").write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    listed = (item for name in HOUSE_STARTS for item in ("--allowed", f"{name}={WOOL},{WOOL96}" if name != "xL" else f"{name}={WOOL24}"))
    fixed = (item for name in HOUSE_NAMES if name not in HOUSE_STARTS for item in ("--fixed-surface", f"{name}={SCHEME_MATERIAL}"))
    return ["start", "--scheme", str(folder / "scheme.json"), "--purpose", PURPOSE, "--root", str(folder / "root"), "--input-version", "v-a",
            "--presets", ",".join(HOUSE_STARTS.get(name) or "none" for name in HOUSE_NAMES), "--mount", "on_wall",
            "--settings", str(case.small_settings(folder / "settings.toml")), *listed, *fixed, *(item for tie in ties for item in ("--tie", tie))]


@pytest.fixture
def commanded() -> Iterator[Callable[..., int]]:
    """跑一次命令列；它起的計算行程就在這個行程裡跑。"""
    with case.in_process_command(HOUSE_OFFSETS) as run:
        yield run


@pytest.fixture(scope="module")
def house(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """命令列綁了 y0 與 yL 真的跑完的一場；改檔的題先抄一份。"""
    folder = tmp_path_factory.mktemp("house")
    with case.in_process_command(HOUSE_OFFSETS) as run:
        assert run(*_command(folder, "yL=y0")) == 0
    (found,) = case.search_folders(folder / "root")
    return found


def test_a_badly_written_tie_is_refused_before_anything_is_read(tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """說明裡查得到 ``--tie``；同一片寫進兩對，方案還沒讀就拒收、連根資料夾都不建（方案檔根本不存在）。
    只寫一對的對照組會走到讀方案那一步才失敗。"""
    with pytest.raises(SystemExit):
        cli.main(["start", "--help"])
    explained = capsys.readouterr().out
    assert "--tie" in explained and "成對" in explained

    def attempt(root: str, *ties: str) -> str:
        arguments = ["start", "--scheme", str(tmp_path / "none.json"), "--purpose", PURPOSE, "--root", str(tmp_path / root), "--input-version",
                     "v-a", "--presets", ",".join(["none"] * 5 + [GAP50] * 2), *(item for tie in ties for item in ("--tie", tie))]
        assert commanded(*arguments) == cli.EXIT_FAILED
        return capsys.readouterr().err

    assert "y0@a 同時在兩對綁定裡" in attempt("twice", "y0@a=yL@a", "y0@a=y0@b") and not (tmp_path / "twice").exists()
    once = attempt("once", "y0@a=yL@a")
    assert "none.json" in once and "兩對" not in once


def test_a_tie_from_the_command_reaches_the_project_the_name_and_both_ledgers(
        house: Path, tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """命令列的 ``--tie`` 進專案檔、進資料夾名、進兩本帳；沒綁的那一場哪裡都不多寫。起跑樣板不同的一對拒收、點名，不留搜尋資料夾。"""
    assert commanded(*_command(tmp_path)) == 0
    (plain,) = case.search_folders(tmp_path / "root")
    files = (folder_files.PROJECT_FILE, *LEDGERS)

    def written(folder: Path) -> list[object]:
        project, *headers = (json.loads((folder / name).read_text(encoding="utf-8").splitlines()[0]) if name != folder_files.PROJECT_FILE
                             else json.loads((folder / name).read_bytes()) for name in files)
        return [document.get("ties") for document in (project, *headers)]

    assert written(plain) == [None, None, None] and written(house) == [[["y0", "yL"]]] * 3
    assert plain.name != house.name == read_direct_project(house).gradient_id
    assert commanded(*_command(tmp_path, "xL=yL")) == cli.EXIT_FAILED
    assert "綁定 xL=yL：家族不同" in capsys.readouterr().err and case.search_folders(tmp_path / "root") == [plain]


def test_the_final_schemes_accept_a_tied_search(house: Path) -> None:
    """綁過的搜尋走得過「結果要由兩本帳重建」那一道、交得出終點要的方案；成對兩面在匯出方案裡是同一種構造。只讀，不改檔。"""
    before = {path.name: path.read_bytes() for path in house.iterdir() if path.is_file()}
    final = direct_start.final_schemes(house)
    specs = {spec.surface_id: spec for spec in final.result.surfaces}
    assert (specs["y0"].preset_id, specs["y0"].thickness_m, specs["y0"].cavity_m) == (specs["yL"].preset_id, specs["yL"].thickness_m, specs["yL"].cavity_m)
    assert specs["y0"].preset_id == PLAIN96 and final.project.ties == (("y0", "yL"),)
    zones = final.chosen.scene.surface_zones_by_wall
    assert zones is not None
    layers = [json.loads(zones[wall][0].model_dump_json())["material"]["layers"] for wall in ("y0", "yL")]
    assert layers[0] == layers[1]
    assert {path.name: path.read_bytes() for path in house.iterdir() if path.is_file()} == before


def test_a_resume_that_lost_the_tie_opens_no_ledger(house: Path, tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """專案檔的綁定被拿掉、帳本還沒開：接續在建第一本帳之前就拒收，專案檔一個位元組不動；原檔放回去照跑完。"""
    folder = _copy(house, tmp_path / house.name)
    for name in (*LEDGERS, folder_files.RESULT_FILE):
        (folder / name).unlink()
    path = folder / folder_files.PROJECT_FILE
    original, document = path.read_bytes(), json.loads(path.read_bytes())
    assert document.pop("ties") == [["y0", "yL"]]
    path.write_text(json.dumps(document), encoding="utf-8")
    asked = path.read_bytes()
    assert commanded("resume", str(folder)) == cli.EXIT_FAILED and "跟它記的輸入算出來的不同" in capsys.readouterr().err
    assert path.read_bytes() == asked and not any((folder / name).exists() for name in LEDGERS)
    path.write_bytes(original)
    assert commanded("resume", str(folder)) == 0 and _same_search(folder, house)


def test_a_resume_whose_tie_differs_from_the_ledgers_is_refused(house: Path, tmp_path: Path, commanded: Callable[..., int],
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """專案檔連代號一起改成沒綁的那一場：重建出來的跟帳本標頭不同，拒收，兩本帳與結果不動。"""
    folder = _copy(house, tmp_path / house.name)
    changed = read_direct_project(folder).model_copy(update={"ties": ()})
    write_json_atomic(folder / folder_files.PROJECT_FILE, changed.model_copy(update={"gradient_id": direct_gradient_id(changed)}))
    kept = (*LEDGERS, folder_files.RESULT_FILE)
    before = [(folder / name).read_bytes() for name in kept]
    assert commanded("resume", str(folder)) == cli.EXIT_FAILED and "帳本標頭跟這一次對不上：['ties']" in capsys.readouterr().err
    assert [(folder / name).read_bytes() for name in kept] == before


def test_a_broken_tie_ends_the_worker_as_failed(house: Path, tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """帳本前段最後一列的成對兩格差一個最小浮點單位：計算行程回失敗、寫明哪兩片，狀態檔記失敗，帳本不動、不寫結果。"""
    folder = _copy(house, tmp_path / house.name)
    path = folder / folder_files.LEDGER_FILE
    header, *rows = case.documents(path)
    front = [row for row in rows if row["round"] is None]
    names = _names(header)
    for name in (folder_files.TEMPLATES_FILE, folder_files.RESULT_FILE):
        (folder / name).unlink()
    case.write_documents(path, [header, *front])
    assert commanded("resume", str(folder)) == 0 and _same_search(folder, house)  # 沒動過成對的對照組
    for name in (folder_files.TEMPLATES_FILE, folder_files.RESULT_FILE):
        (folder / name).unlink()
    cell = "yL.layer2.thickness_m"
    _set(front[-1], names, cell, math.nextafter(float.fromhex(_cells(front[-1])[names.index(cell)]), math.inf))
    case.write_documents(path, [header, *front])
    before = path.read_bytes()
    capsys.readouterr()
    assert commanded("resume", str(folder)) == cli.EXIT_FAILED
    told = capsys.readouterr().err
    assert "TieBroken" in told and "yL.layer2" in told
    assert json.loads((folder / folder_files.STATUS_FILE).read_bytes())["state"] == "failed"
    assert path.read_bytes() == before and not (folder / folder_files.RESULT_FILE).exists()


# ---- 代號與標頭 ----

def test_ties_are_part_of_the_search_id_and_written_only_when_given(house: Path, tmp_path: Path) -> None:
    """綁了就是另一場搜尋；產品組標頭那兩支都把綁定寫進去，沒綁的兩本帳與專案檔都沒有這一格。綁到這一場沒有的片，標頭拒收。"""
    project = read_direct_project(house)
    loose = project.model_copy(update={"ties": ()})
    assert "ties" not in loose.model_dump(mode="json") and len({direct_gradient_id(item) for item in (project, loose)}) == 2
    starts: dict[str, str | None] = dict(HOUSE_STARTS)
    plain = case.planned_house(tmp_path / "plain", starts)
    bound = case.planned_house(tmp_path / "bound", starts, ties=(("y0", "yL"),))
    for written, empty in ((bound.main, plain.main), (bound.template, plain.template)):
        assert written.model_dump(mode="json")["ties"] == [["y0", "yL"]] and "ties" not in empty.model_dump(mode="json")
        assert written.model_copy(update={"ties": ()}) == empty
    with pytest.raises(ValueError, match=r"綁定表的片 .*yL@c.* 不在.*的面裡"):
        ledger.MaterialGradientHeader.model_validate(plain.main.model_dump() | {"ties": (("y0", "yL@c"),)})


def test_the_template_header_refuses_a_tie_onto_a_fixed_face() -> None:
    """換樣板帳本的綁定只准綁在起點可換的片：綁到固定的 yL@b 拒收，原來那一對照收。"""
    header = ZoneCase(TIES).template_header()
    document = header.model_dump()
    assert templates.TemplateHeader.model_validate(document) == header and header.ties == TIES
    with pytest.raises(ValueError, match=r"綁定表的片 .*yL@b.* 不在起點配置可換的面裡"):
        templates.TemplateHeader.model_validate(document | {"ties": (("y0@a", "yL@b"),)})


# ---- 成對一起換、一起動 ----

def test_a_tied_pair_is_swapped_together_from_search_to_result(tied: Path, tmp_path: Path) -> None:
    """每一列成對兩片同一個樣板、θ 逐位相同；第一輪快速評分 6 個（不綁是 9 個）、沒有 yL@a 自己的候選；
    一對一起換成 96K 被接受；截在兩本帳中間接著跑都一樣；重播回同一份結果，成對兩片的數字相同。"""
    zones = ZoneCase(TIES)
    header, *rows = case.documents(tied / folder_files.LEDGER_FILE)
    assert all(_patch_cells(row, _names(header), "y0@a") == _patch_cells(row, _names(header), "yL@a") for row in rows)
    swaps = case.documents(tied / folder_files.TEMPLATES_FILE)[1:]
    for row in swaps:
        assert _presets(row)["y0@a"] == _presets(row)["yL@a"]
        assert _patch_cells(row, _names(row), "y0@a") == _patch_cells(row, _names(row), "yL@a")

    def first_round(folder: Path) -> list[str]:
        return [str(row["candidate"]) for row in case.documents(folder / folder_files.TEMPLATES_FILE)[1:]
                if row["phase"] == "quick_score" and row["round"] == 0]

    quick = first_round(tied)
    assert len(quick) == 6 and not any(name.startswith("yL@a") for name in quick)
    assert len(first_round(ZoneCase().run(tmp_path / "loose"))) == 9
    decision = next(row for row in swaps if row["phase"] == "template_decision")
    assert cast(Record, decision["decision"])["accepted"] == f"y0@a->{WOOL96}" and _presets(decision)["yL@a"] == PLAIN96
    result = read_result(tied)
    specs = {spec.surface_id: spec for spec in result.surfaces}
    left, right = specs["y0@a"], specs["yL@a"]
    assert (left.preset_id, left.thickness_m, left.cavity_m, left.material_digest) == (PLAIN96, right.thickness_m, right.cavity_m, right.material_digest)
    assert right.preset_id == PLAIN96 and zones.replay(tied) == result
    assert _resumed_alike(zones, tied, tmp_path)


def test_a_row_that_swaps_half_a_pair_is_refused(tied: Path, tmp_path: Path) -> None:
    """快速評分那一列只換了 y0@a、或兩片換成不同的樣板：都不是「只換一個單位」，重播拒收；沒改的那幾列照收。"""
    header, *rows = case.documents(tied / folder_files.TEMPLATES_FILE)
    index = next(index for index, row in enumerate(rows) if row["candidate"] == f"y0@a->{WOOL96}")
    place, target = PATCHES.index("yL@a"), tmp_path / folder_files.TEMPLATES_FILE
    case.write_documents(target, [header, *rows[:index + 1]])
    assert len(templates.read_template_ledger(target)[1]) == index + 1
    half, other = (json.loads(json.dumps(rows[index])) for _ in range(2))
    half["surfaces"][place][1] = GAP50
    half["variable_names"].append("yL@a.layer2.thickness_m")
    half["theta_hex"].append(0.05.hex())
    other["surfaces"][place][1] = PLAIN24
    for row in (half, other):
        case.write_documents(target, [header, *rows[:index], row])
        with pytest.raises(ValueError, match="不是起點配置只換那一個單位"):
            templates.read_template_ledger(target)


def test_a_surface_after_the_follower_gets_candidates_from_its_own_cells(tmp_path: Path) -> None:
    """綁 y0@a 與 y0@b、後面還有 yL@a：yL@a 往薄一格的位移寫在自己的格、從自己的厚度算。
    整場兩本帳每一列成對相同、沒有 y0@b 自己的候選、yL@a 照常有，接著跑也一樣。"""
    zones = ZoneCase(MIDDLE)
    theta, slope = np.asarray([0.05, 0.05, 0.05, 0.05, 0.1, 0.05]), np.asarray([-1.0, 0.0, -1.0, 0.0, 1.0, 0.0])
    found = loop.candidates_from_gradient(theta, slope, zones.designs, zones.settings, MIDDLE)
    thinner = next(item for item in found if item.candidate_id == "yL@a:thinner")
    assert thinner.delta[4] == 0.05 - 0.1 and thinner.delta[0] == thinner.delta[2] == 0.0
    assert [item.candidate_id for item in found if item.surface_id != "yL@a"] == ["y0@a:thicker"]
    folder = zones.run(tmp_path / "middle")
    header, *rows = case.documents(folder / folder_files.LEDGER_FILE)
    assert all(_patch_cells(row, _names(header), "y0@a") == _patch_cells(row, _names(header), "y0@b") for row in rows)
    quick = [row for row in case.documents(folder / folder_files.TEMPLATES_FILE)[1:] if row["phase"] == "quick_score"]
    for listed in (rows, quick):
        names = {str(row["candidate"]) for row in listed if row["candidate"] is not None}
        assert any(name.startswith("yL@a") for name in names) and not any(name.startswith("y0@b") for name in names)
    assert _resumed_alike(zones, folder, tmp_path)


def test_the_round_budget_counts_a_pair_once(tmp_path: Path) -> None:
    """每輪候選上限放寬到 10，記下來的「下一輪最多幾次」是照單位算的：成對那一對還能加厚時，比照片數少一整段重調。接續也收。"""
    zones = ZoneCase(TIES, per_round=10)
    folder = zones.run(tmp_path / "wide")
    decisions = [row for row in case.documents(folder / folder_files.LEDGER_FILE)[1:] if row["phase"] == "round_decision"]
    assert len(decisions) >= 2
    spared = list[int]()
    for row in decisions:
        if (bound := cast(Record, row["decision"])["next_round_bound"]) is None:
            continue
        theta = np.asarray([float.fromhex(value) for value in _cells(row)])
        units, pieces = (len(loop.candidates_from_gradient(theta, np.zeros(6), zones.designs, zones.settings, ties)) for ties in (TIES, ()))
        assert bound == 1 + (units + 1) * loop.retune_evaluation_bound(zones.settings)
        spared.append(pieces - units)
    assert spared and max(spared) > 0
    assert _resumed_alike(zones, folder, tmp_path)


# ---- 哪一列破壞成對都要認出來 ----

def test_the_last_row_before_the_rounds_is_named_when_it_breaks_the_tie(tied: Path, tmp_path: Path) -> None:
    """重播與接續都從前段最後一列開始：那一列的成對差一個最小浮點單位就拒收、講明是哪一列；沒改的照讀。"""
    header, *rows = case.documents(tied / folder_files.LEDGER_FILE)
    front, path = [row for row in rows if row["round"] is None], tmp_path / folder_files.LEDGER_FILE
    case.write_documents(path, [header, *front])
    assert len(ledger.read_ledger(path)[1]) == len(front)
    names, cell = _names(header), "yL@a.layer2.thickness_m"
    _set(front[-1], names, cell, math.nextafter(float.fromhex(_cells(front[-1])[names.index(cell)]), 1.0))
    case.write_documents(path, [header, *front])
    with pytest.raises(TieBroken, match="帳本前段最後一列（重播與接續都從這一點開始）.*y0@a.*yL@a"):
        ledger.read_ledger(path)


@pytest.mark.parametrize(("name", "phase"), [(LEDGERS[0], "descent"), (LEDGERS[1], "baseline_retune")])
def test_any_row_in_between_that_breaks_the_tie_is_refused(name: str, phase: str, tied: Path, tmp_path: Path) -> None:
    """兩本帳中間任一列的成對差一個最小浮點單位：從帳本重建結果要拒收，點名第幾列與哪兩片；沒改的重建得回來。"""
    zones, folder = ZoneCase(TIES), _copy(tied, tmp_path / "replay")
    assert zones.replay(folder) == read_result(tied)
    header, *rows = case.documents(folder / name)
    row = [item for item in rows if item["phase"] == phase][1]
    names, cell = _names(header if name == LEDGERS[0] else row), "yL@a.layer2.thickness_m"
    _set(row, names, cell, math.nextafter(float.fromhex(_cells(row)[names.index(cell)]), math.inf))
    case.write_documents(folder / name, [header, *rows])
    if name == LEDGERS[0]:  # 換樣板標頭記著主帳本整份的摘要，跟著換，拒收的才是成對
        template, *others = case.documents(folder / LEDGERS[1])
        case.write_documents(folder / LEDGERS[1], [template | {"base_ledger_sha256": file_sha256(folder / name)}, *others])
    with pytest.raises(TieBroken, match=rf"第 {row['step']} 列.*y0@a.*yL@a"):
        zones.replay(folder)


def test_a_closed_ledger_whose_pair_differs_writes_no_result(tied: Path, tmp_path: Path) -> None:
    """已收尾的換樣板帳本，最後交出去那一點的 yL@a 改成另一個合法厚度（那幾列前後一致）：寫結果那一支拒收，不留結果檔。"""
    zones, folder = ZoneCase(TIES), _copy(tied, tmp_path / "closed")
    path = folder / folder_files.TEMPLATES_FILE
    header, *rows = case.documents(path)
    last, cell = rows[-1], "yL@a.layer1.thickness_m"
    handed = [row for row in rows if row["theta_hex"] == last["theta_hex"] and row["surfaces"] == last["surfaces"]]
    now = float.fromhex(_cells(last)[_names(last).index(cell)])
    other = next(value for value in zones.settings.family_by_id(WOOL96).thicknesses_m if value != now)
    assert len(handed) >= 2
    for row in handed:
        _set(row, _names(row), cell, other)
    case.write_documents(path, [header, *rows])
    (folder / folder_files.RESULT_FILE).unlink()
    with pytest.raises(TieBroken, match=r"換樣板帳本第 \d+ 列：成對的 y0@a.layer1.thickness_m 與 yL@a.layer1"):
        search_steps.write_result(folder, zones.problem(), "5" * 32)
    assert not (folder / folder_files.RESULT_FILE).exists()


def _half_round(tied: Path, folder: Path) -> tuple[Path, Record, list[Record], Record]:
    """換樣板帳本截在第二輪中間：路徑、標頭、各列、第一輪的決定列。"""
    path = _copy(tied, folder) / folder_files.TEMPLATES_FILE
    (folder / folder_files.RESULT_FILE).unlink()
    case.cut_copy(tied / path.name, path, _after_first_decision(tied / path.name, "template_decision"))
    header, *rows = case.documents(path)
    decision = next(row for row in rows if row["phase"] == "template_decision")
    assert rows[-1]["phase"] == "quick_score" and rows[-1]["round"] != decision["round"] and decision["stop_reason"] is None
    return path, header, rows, decision


def test_a_refused_resume_keeps_the_half_round_when_the_tie_is_broken(tied: Path, tmp_path: Path) -> None:
    """接續的起點（上一輪決定）成對被破壞：拒收，而且還沒把做到一半的那一輪截掉，檔案逐位不變。"""
    zones, folder = ZoneCase(TIES), tmp_path / "partial"
    path, header, rows, decision = _half_round(tied, folder)
    cell = "yL@a.layer1.thickness_m"
    now = float.fromhex(_cells(decision)[_names(decision).index(cell)])
    other = next(value for value in zones.settings.family_by_id(WOOL96).thicknesses_m if value != now)
    for row in _handed_over(rows, decision):
        _set(row, _names(row), cell, other)
    case.write_documents(path, [header, *rows])
    before = path.read_bytes()
    with pytest.raises(TieBroken, match="成對.*y0@a.*yL@a"):
        zones.resume_templates(folder)
    assert path.read_bytes() == before, "拒收前截掉了下一輪的快速評分列"


def test_a_refused_resume_keeps_the_half_round_when_the_start_is_infeasible(tied: Path, tmp_path: Path) -> None:
    """接續的起點超出盒界一個最小浮點單位（兩片一起，成對沒壞）：先核完再截，拒收之後檔案逐位不變；沒改的那份接得完。"""
    zones, folder = ZoneCase(TIES), tmp_path / "outside"
    control = tmp_path / "control"
    _half_round(tied, control)
    zones.resume_templates(control)
    assert case.without_seconds(control / LEDGERS[1]) == case.without_seconds(tied / LEDGERS[1])
    path, header, rows, decision = _half_round(tied, folder)
    designs = rounds.designs_for_surfaces(tuple(_presets(decision).items()), zones.context)
    names, (_, upper) = design_names(designs), design_bounds(designs)
    cells = [f"{patch}.layer1.thickness_m" for patch in TIES[0]]
    assert upper[names.index(cells[0])] == upper[names.index(cells[1])]
    for row in _handed_over(rows, decision):
        for cell in cells:
            _set(row, names, cell, math.nextafter(float(upper[names.index(cell)]), math.inf))
    case.write_documents(path, [header, *rows])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="θ 超出盒界"):
        zones.resume_templates(folder)
    assert path.read_bytes() == before, "拒收前截掉了下一輪的快速評分列"


def test_an_empty_template_ledger_still_checks_the_tie_at_its_start(tied: Path, tmp_path: Path) -> None:
    """換樣板帳本只有標頭：接續也要先核起點的成對；差一個最小浮點單位拒收，帳本不動。"""
    zones, folder = ZoneCase(TIES), _copy(tied, tmp_path / "empty")
    path, header, origin = folder / folder_files.TEMPLATES_FILE, zones.template_header(tied), zones.origin(tied)
    path.unlink()
    templates.create_template_ledger(path, header)
    before, cell = path.read_bytes(), design_names(zones.designs).index("yL@a.layer2.thickness_m")
    theta = list(origin.theta_hex)
    theta[cell] = math.nextafter(float.fromhex(theta[cell]), math.inf).hex()
    with pytest.raises(TieBroken, match="^換樣板接續或開跑的起點：成對"):
        segment.resume_template_rounds(zones.context, path, header, origin._replace(theta_hex=tuple(theta)))
    assert path.read_bytes() == before
    assert segment.resume_template_rounds(zones.context, path, header, origin).stop_reason == read_result(tied).stop_reason


@pytest.mark.parametrize("entry", ["resume", "replay"])
def test_a_closed_ledger_outside_the_zone_range_is_refused(entry: str, tied: Path, tmp_path: Path) -> None:
    """y0@b 的空腔限在 8 公分內，已收尾的帳本卻交出多一個最小浮點單位：接續與重建結果都拒收、點名那一片，檔案不動；剛好 8 公分照收。"""
    zones, folder, patch = ZoneCase(TIES), _copy(tied, tmp_path / "ranged"), "y0@b"
    thick = zones.settings.family_by_id(WOOL).thicknesses_m
    ranges = {patch: {WOOL: ZoneRange(porous_m=(thick[0], thick[-1]), cavity_m=(0.0, 0.08))}}
    zones.header = zones.header.model_copy(update={"ranges": ranges})
    zones.context = zones.context._replace(ranges=ranges)
    base, path = (folder / name for name in LEDGERS)
    ledger_rows = case.documents(base)[1:]
    case.write_documents(base, [zones.header.model_dump(mode="json"), *ledger_rows])
    rows = case.documents(path)[1:]
    assert rows[-1]["stop_reason"] is not None

    def attempt(cavity: float) -> object:
        for row in _handed_over(rows, rows[-1]):
            _set(row, _names(row), f"{patch}.layer2.thickness_m", cavity)
        case.write_documents(path, [zones.template_header(folder).model_dump(mode="json"), *rows])
        return zones.resume_templates(folder) if entry == "resume" else zones.replay(folder)

    assert attempt(0.08) is not None
    with pytest.raises(ValueError, match=rf"θ 超出盒界.*{patch}"):
        attempt(math.nextafter(0.08, math.inf))
    assert case.documents(path)[1:] == rows


# ---- 停止的字樣 ----

def test_the_stop_of_a_tied_run_speaks_of_swaps_not_single_walls(tmp_path: Path) -> None:
    """只准成對那一對換：每個試過的配置都是兩片一起換；一輪沒進步就停，字樣講「換樣板候選」，不講單牆。"""
    zones = ZoneCase(TIES, flat=True, allowed={"y0@b": (WOOL,)})
    folder = zones.run(tmp_path / "flat")
    rows = case.documents(folder / folder_files.TEMPLATES_FILE)[1:]
    quick, tuned = ([row for row in rows if row["phase"] == phase] for phase in ("quick_score", "candidate_retune"))
    assert len(quick) == 3 and len({row["candidate"] for row in tuned}) == zones.settings.templates.max_per_round
    start = dict(zones.header.surfaces)
    assert all({name for name, preset in _presets(row).items() if preset != start[name]} == set(TIES[0]) for row in (*quick, *tuned))
    result = read_result(folder)
    assert result.template_rounds == 1
    assert result.stop_reason == rows[-1]["stop_reason"] == rounds.TEMPLATE_STOP_NO_IMPROVEMENT_TIED
    assert result.stop_reason == "在本輪已確認的換樣板候選與計算預算內，未找到超過改善門檻的方案"


def test_an_untied_ledger_refuses_the_stop_of_a_tied_run(tmp_path: Path) -> None:
    """沒綁的那一場停在單牆的字樣；把最後一列換成成對的字樣，重播拒收。"""
    path = ZoneCase(flat=True).run(tmp_path / "loose") / folder_files.TEMPLATES_FILE
    header, *rows = case.documents(path)
    assert "ties" not in header and rows[-1]["stop_reason"] == rounds.TEMPLATE_STOP_NO_IMPROVEMENT
    assert len(templates.read_template_ledger(path)[1]) == len(rows)
    case.write_documents(path, [header, *rows[:-1], rows[-1] | {"stop_reason": rounds.TEMPLATE_STOP_NO_IMPROVEMENT_TIED}])
    with pytest.raises(ValueError, match="不可記停止原因.*換樣板候選"):
        templates.read_template_ledger(path)


# ---- 分區 ----

def test_a_partitioned_search_keeps_every_patch_and_never_swaps_a_fixed_one(tmp_path: Path) -> None:
    """八片、五片固定、沒綁：兩本帳每一列都有八片，固定的片從頭到尾不動、沒有它的候選；每一列記的分數等於照那一列的配置另外手算的。"""
    zones = ZoneCase()
    folder = zones.run(tmp_path / "zones")
    header, *rows = case.documents(folder / folder_files.LEDGER_FILE)
    swaps = case.documents(folder / folder_files.TEMPLATES_FILE)[1:]
    assert [name for name, _ in cast(list[list[str]], header["surfaces"])] == list(PATCHES) and header["fixed_surfaces"] == dict(sorted(FIXED.items()))
    for row in swaps:
        assert list(_presets(row)) == list(PATCHES) and all(_presets(row)[name] is None for name in FIXED)
    tried = {str(row["candidate"]).partition("->")[0].partition(":")[0] for row in (*rows, *swaps) if row["candidate"] is not None}
    assert tried == set(SEARCHED)
    seen = list[tuple[float, float]]()
    for row in swaps:
        value = 20.0 + sum(OFFSETS.get(f"{name}->{WOOL96}", 0.0) for name, preset in _presets(row).items() if preset == PLAIN96)
        for name, text in zip(_names(row), _cells(row), strict=True):
            patch, hollow = name.partition(".")[0], name.endswith("layer2.thickness_m")
            index = PATCHES.index(patch)
            value += (10.0 if hollow else index + 1.0) * (float.fromhex(text) - (0.03 + 0.01 * index if hollow else 0.2)) ** 2
        if row["value"] is not None:
            seen.append((cast(float, row["value"]), value))
    assert len(seen) > 10
    recorded, expected = np.asarray(seen).T
    np.testing.assert_allclose(recorded, expected, rtol=1e-12, atol=0.0)
    kept = {spec.surface_id: spec for spec in read_result(folder).surfaces}
    assert list(kept) == list(PATCHES) and all(kept[name].preset_id is None and kept[name].fixed_material_id == SCHEME_MATERIAL for name in FIXED)


def _zoned_scheme() -> Scheme:
    """前牆與左牆各切兩區，每一區的原牆刻意不同。"""
    document = scheme_document(bare=True)
    zones = cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])
    half = ROOM.Lx / 2.0
    zones["y0"] = [{"area": "rectangle", "id": name, "u_m": span, "v_m": [0.0, ROOM.Lz], "material": {}}
                   for name, span in (("left", [0.0, half]), ("right", [half, ROOM.Lx]))]
    for index, zone in enumerate((*zones["x0"], *zones["y0"])):
        zone["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 2100.0 + 1100.0 * index}
    return scheme_from_document(document)


def test_zone_names_and_order_are_part_of_the_search_and_survive_the_export(house: Path) -> None:
    """分區改名、換順序都是另一場搜尋；整間不貼時匯出的方案，每一區的代號、座標與原牆都跟原方案相同。"""
    project = read_direct_project(house)
    patches = project.boundary_patches
    first, second = (index for index, (wall, _) in enumerate(patches) if wall == "x0")
    renamed = tuple((wall, "renamed" if index == second else zone) for index, (wall, zone) in enumerate(patches))
    swapped = list(patches)
    swapped[first], swapped[second] = swapped[second], swapped[first]
    named = {direct_gradient_id(project.model_copy(update={"boundary_patches": keys})) for keys in (patches, renamed, tuple(swapped))}
    assert len(named) == 3 and project.gradient_id in named

    scheme = _zoned_scheme()
    capabilities, directivity = direct_plan.product_tables(config_path("capabilities.toml"))
    room = direct_plan.checked_room(scheme, capabilities=capabilities, directivity=directivity, purpose=PURPOSE)
    settings = _settings(3)
    designs = designs_for((None,) * len(room.names), settings, kept=room.kept)
    exported = scene_with_materials(room.scheme.scene, materials_from_surfaces(designs, np.asarray([]), settings))
    assert exported.surface_zones_by_wall == scheme.scene.surface_zones_by_wall
    zones = exported.surface_zones_by_wall
    assert zones is not None and [len(zones[wall]) for wall in ("x0", "y0")] == [2, 2]
