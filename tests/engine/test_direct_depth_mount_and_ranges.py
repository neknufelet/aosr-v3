"""直解的固定面、深度上限、安裝方式與可調範圍（#2216）：進搜尋代號、進兩本帳的標頭、匯出照它、寫錯在開跑前擋下。

命令列那幾題的計算行程就在這個行程裡跑（產品的 ``run_worker``），只有前檢與分數是手寫的。材料全部是自編的。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple, cast

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter

from aosr.config.construction_environment import construction_environment
from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, MaterialGradientSettings, Mount, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import BoundaryKey, named_materials
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli, direct_plan, direct_start, folder_files, search_steps, worker
from aosr.gradient import fixed_surfaces as faces
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.descent import baseline_theta, depth_limits, design_names, is_feasible
from aosr.gradient.export_materials import design_digest, material_digest, materials_from_surfaces
from aosr.gradient.impedance_angles import four_route_impedances
from aosr.gradient.result_documents import (
    DirectProject, StartRequest, direct_gradient_id, read_direct_project, read_result, write_json_atomic,
)
from aosr.gradient.start_config import designs_for, presets_table
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import (
    AirLayer, Assembly, ConstantImpedance, MeasuredImpedance, MeasuredImpedancePoint, MountedOnWall, PorousLayer, SurfaceMaterial,
)
from aosr.reporting.scheme import Scheme, scheme_from_document
from tests.engine import _direct_engine_cases as case
from tests.engine._direct_case import NAMES, scheme_document
from tests.engine._old_job_case import Record

WOOL, WOOL24, WOOL96 = "glass_wool_48k", "glass_wool_24k", "glass_wool_96k"
SPLIT_PRESET, PLAIN24, CARPET = "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm", "carpet_on_concrete"
# 傳遞矩陣移植那把阻抗尺：實部、虛部各自相對 5e-12 加絕對 2e-10 Pa·s/m。
IMPEDANCE_REL, IMPEDANCE_ABS = 5e-12, 2e-10
IMPEDANCE_PA_S_M: Final = 12348.0


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.doubles(), case.shared_plans():
        yield


@pytest.fixture(scope="module")
def settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _walls(value: float = IMPEDANCE_PA_S_M) -> dict[BoundaryKey, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=value) for wall in Wall.all()}


def _box(design: SurfaceDesign) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    return design.lower, design.upper, design.legal_thicknesses_m


# ---- 一場的計畫與兩本帳標頭：只排設定，不求解 ----

def _refused(folder: Path, written: case.PlannedHouse, expected: case.PlannedHouse, field: str) -> None:
    """兩本帳各用 ``written`` 的標頭寫、拿 ``expected`` 的標頭讀：都要拒收並點名那一格；拿自己的讀照收。"""
    folder.mkdir()
    main, template = case.direct_folder(folder) / folder_files.LEDGER_FILE, folder / folder_files.TEMPLATES_FILE
    ledger.write_ledger(main, written.main, ())
    templates.create_template_ledger(template, written.template)
    assert ledger.read_ledger(main, expected_header=written.main)[0] == written.main
    assert templates.read_template_ledger(template, expected_header=written.template)[0] == written.template
    with pytest.raises(ValueError, match=f"^帳本標頭跟這一次對不上：.*'{field}'"):
        ledger.read_ledger(main, expected_header=expected.main)
    with pytest.raises(ValueError, match=f"^換樣板帳本標頭跟這一次對不上：.*'{field}'"):
        templates.read_template_ledger(template, expected_header=expected.template)


def _differing(one: ledger.MaterialGradientHeader, other: ledger.MaterialGradientHeader) -> set[str]:
    return {name for name in type(one).model_fields if getattr(one, name) != getattr(other, name)}


# ---- 命令列：計算行程就在這個行程裡 ----

@pytest.fixture
def commanded() -> Iterator[Callable[..., int]]:
    """跑一次命令列；它起的計算行程就在這個行程裡跑。"""
    with case.in_process_command() as run:
        yield run


# ---- 固定面 ----

class _House(NamedTuple):
    folder: Path
    project: DirectProject


@pytest.fixture(scope="module")
def fixed_house(tmp_path_factory: pytest.TempPathFactory) -> _House:
    """地板固定成地毯，後牆與其他面固定成方案自己的材料，只搜前牆 a 區；a 區換過一次種類。"""
    root = tmp_path_factory.mktemp("fixed")
    others = {name: "scheme-material" for name in NAMES if name not in ("x0@a", "floor")}
    staging = case.staged_house(root, {"x0@a": SPLIT_PRESET}, {"x0@a": (WOOL, WOOL24)}, settings=case.small_settings(root / "settings.toml"),
                                fixed_surfaces={"floor": CARPET} | others)
    folder = case.searched_house(staging, {f"x0@a->{WOOL24}": -1.0})
    return _House(folder, read_direct_project(folder))


def _identity(project: DirectProject, **changes: object) -> str:
    return direct_gradient_id(project.model_copy(update=changes))


def test_fixed_faces_and_their_materials_are_part_of_the_search_id(fixed_house: _House) -> None:
    """固定哪一面、固定成什麼都進搜尋代號，固定成「方案自己的材料」跟沒固定也不同；寫的先後不算。"""
    def named(fixed: dict[str, str]) -> str:
        return _identity(fixed_house.project, fixed_surfaces=fixed)

    floor = {"floor": PLAIN24}
    assert len({named({}), named(floor), named({"floor": "glass_wool_96k_50mm"}), named({"ceiling": PLAIN24})}) == 4
    assert len({named({}), named(floor), named({"floor": "scheme-material"})}) == 3
    assert named({**floor, "x0": "glass_wool_96k_50mm"}) == named({"x0": "glass_wool_96k_50mm", **floor})


def test_a_carpet_floor_uses_the_catalogue_material_and_its_own_id(fixed_house: _House) -> None:
    """地毯：命令列收得下、材料是型錄那一份、搜尋代號不跟玻璃棉撞。"""
    fixed = faces.parse_fixed_surfaces([f"floor={CARPET}"])
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    catalogue = adapter.validate_python(next(item.material for item in presets_table() if item.id == CARPET))
    assert fixed == {"floor": CARPET} and faces.fixed_materials(fixed) == {"floor": catalogue}
    assert _identity(fixed_house.project, fixed_surfaces=fixed) != _identity(fixed_house.project, fixed_surfaces={"floor": PLAIN24})


def _materials(scheme: Scheme) -> dict[str, SurfaceMaterial]:
    zones = scheme.scene.surface_zones_by_wall
    assert zones is not None
    return {f"{wall}@{zone.id}" if zone.area == "rectangle" else wall: zone.material for wall, found in zones.items() for zone in found}


def test_a_fixed_material_survives_every_row_and_the_export(fixed_house: _House) -> None:
    """兩本帳的標頭都記固定面，每一列那幾面都沒有構造代號；匯出的地板就是型錄那張地毯。"""
    header, rows = ledger.read_ledger(fixed_house.folder / folder_files.LEDGER_FILE)
    template_header, template_rows = templates.read_template_ledger(fixed_house.folder / folder_files.TEMPLATES_FILE)
    assert header.fixed_surfaces == template_header.fixed_surfaces == fixed_house.project.fixed_surfaces and header.fixed_surfaces["floor"] == CARPET
    assert rows and any(row.decision is not None and row.decision.accepted == f"x0@a->{WOOL24}" for row in template_rows)
    assert header.kept_digests["floor"] == material_digest(faces.fixed_materials({"floor": CARPET})["floor"])
    for row in template_rows:
        assert {name for name, preset in row.surfaces if preset is not None} == {"x0@a"}
    found = direct_start.final_schemes(fixed_house.folder)
    assert _materials(found.chosen)["floor"] == faces.fixed_materials({"floor": CARPET})["floor"] != _materials(found.original)["floor"]
    assert {item.surface_id: item.fixed_material_id for item in found.result.surfaces if item.fixed_material_id} == fixed_house.project.fixed_surfaces


def test_a_face_fixed_to_its_own_material_never_gets_a_variable(fixed_house: _House) -> None:
    """固定成「方案自己的材料」：整場只有前牆 a 區帶變數，換樣板從來不試那幾面，匯出逐格是方案原本那面牆。"""
    header, _ = ledger.read_ledger(fixed_house.folder / folder_files.LEDGER_FILE)
    _, rows = templates.read_template_ledger(fixed_house.folder / folder_files.TEMPLATES_FILE)
    assert {name.partition(".")[0] for names in (header.variable_names, *(row.variable_names for row in rows)) for name in names} == {"x0@a"}
    assert {str(row.candidate).partition("->")[0] for row in rows if row.candidate is not None} == {"x0@a"}
    found = direct_start.final_schemes(fixed_house.folder)
    chosen, original = _materials(found.chosen), _materials(found.original)
    assert {name for name in NAMES if chosen[name] != original[name]} == {"floor", "x0@a"}


def test_fixed_faces_stay_fixed_from_every_row_a_run_can_stop_at(fixed_house: _House, tmp_path: Path) -> None:
    """有固定面的那一場在兩本帳的每一個列界斷掉，接續都得到同一份帳本與同一份結果。"""
    source, project = fixed_house.folder, fixed_house.project
    main, template = source / folder_files.LEDGER_FILE, source / folder_files.TEMPLATES_FILE
    whole = case.without_seconds(main), case.without_seconds(template)
    problem = case.house_problem(project, {f"x0@a->{WOOL24}": -1.0})
    places = [(main, keep) for keep in range(len(whole[0]) - 1)] + [(template, keep) for keep in range(len(whole[1]))]
    for number, (cut, keep) in enumerate(places):
        folder = tmp_path / f"{number:03d}" / project.gradient_id
        folder.mkdir(parents=True)
        shutil.copy(source / folder_files.PROJECT_FILE, folder)
        if cut == template:
            shutil.copy(main, folder)
        case.cut_copy(cut, folder / cut.name, keep)
        result = search_steps.continue_search(folder, problem, should_stop=None)
        assert case.without_seconds(folder / main.name) == whole[0] and result.surfaces == read_result(source).surfaces, (cut.name, keep)
        rebuilt = case.without_seconds(folder / template.name)
        assert rebuilt[1:] == whole[1][1:], (cut.name, keep)
        # 主帳本重寫過，換樣板標頭記的整份摘要跟著秒數變；其餘每一格相同。
        assert {name for name in rebuilt[0] if rebuilt[0][name] != whole[1][0][name]} <= {"base_ledger_sha256"}, (cut.name, keep)


# ---- 深度上限 ----

def test_the_command_refuses_a_depth_cap_on_a_fixed_face(tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """命令列固定了一面又給它深度上限：拒收、點名那一面，不留搜尋資料夾；上限改給在搜的那一面就開得成。"""
    root = tmp_path / "root"
    assert commanded(*case.start_arguments(tmp_path, "--max-depth", "x0@b=0.05")) == cli.EXIT_FAILED
    assert "固定面 x0@b 不准再給深度上限" in capsys.readouterr().err and case.search_folders(root) == []
    settings_file = case.small_settings(tmp_path / "settings.toml")
    assert commanded(*case.start_arguments(tmp_path, "--max-depth", "x0@a=0.15", "--allowed", f"x0@a={WOOL}", "--settings", str(settings_file))) == 0
    (folder,) = case.search_folders(root)
    assert read_direct_project(folder).max_depths == {"x0@a": 0.15}


@pytest.mark.parametrize(("fixed", "caps"), [({"x0": PLAIN24}, {"x0@a": 0.1}), ({"x0@a": PLAIN24}, {"x0": 0.1})])
def test_a_project_never_caps_a_fixed_face(fixed_house: _House, fixed: dict[str, str], caps: dict[str, float]) -> None:
    """專案檔裡固定面跟深度上限疊到同一面（整面對分區、分區對整面）都拒收；上限給別面照收。"""
    def project(depths: dict[str, float]) -> DirectProject:
        draft = fixed_house.project.model_copy(update={"fixed_surfaces": fixed, "max_depths": depths})
        return DirectProject.model_validate(draft.model_dump() | {"gradient_id": direct_gradient_id(draft)})

    assert project({"yL": 0.1}).max_depths == {"yL": 0.1}
    with pytest.raises(ValueError, match="固定面 .* 不准再給深度上限"):
        project(caps)


def _shallow_24k(settings: MaterialGradientSettings) -> MaterialGradientSettings:
    """24K 自己的總深上限改成 0.15，換樣板只做一輪一個。"""
    document = settings.model_dump()
    document["family"][1]["max_total_depth_m"] = 0.15
    document["templates"].update(max_per_round=1, max_rounds=1)
    return MaterialGradientSettings.model_validate(document)


@pytest.mark.parametrize(("cap", "effective"), [(0.20, 0.15), (0.08, 0.08)])
def test_after_a_swap_the_smaller_of_the_two_depth_limits_counts(settings: MaterialGradientSettings, cap: float, effective: float) -> None:
    """換過材料種類之後，重建的設計與匯出都取「使用者上限、材料上限」較小的；放不下的厚度匯不出去。"""
    used, kept = _shallow_24k(settings), _walls()
    designs = designs_for((SPLIT_PRESET,) * 6, used, kept=kept, max_depths={"x0": cap})
    context = rounds.TemplateContext(used, presets_table(), named_materials(kept), lambda designs: pytest.fail("不應求值"), max_depths={"x0": cap})
    swapped, theta = rounds.swap(designs, baseline_theta(designs), "x0", WOOL24, context)
    rebuilt = search_steps.final_designs(rounds.surfaces_of(swapped), used, kept, max_depths={"x0": cap})
    assert rebuilt == swapped
    assert (rebuilt[2].max_depth_m, rebuilt[2].max_total_depth_m, depth_limits(rebuilt)[2].max_total_m) == (cap, effective, effective)
    material = materials_from_surfaces(rebuilt, theta, used)[Wall.X0]
    assert isinstance(material, Assembly) and isinstance(material.layers[0], PorousLayer) and material.layers[0].thickness_m == 0.05
    theta[design_names(rebuilt).index("x0.layer1.thickness_m")] = 0.20
    with pytest.raises(ValueError, match="x0.layer1.thickness_m"):
        materials_from_surfaces(rebuilt, theta, used)


def test_a_capped_result_that_swapped_materials_is_rebuilt_the_same(tmp_path: Path) -> None:
    """帶深度上限、換過一次材料的一場：結果檔讀回來，跟從兩本帳重建的整份相同；匯出的那一面守較小的上限。"""
    settings_file = case.small_settings(tmp_path / "settings.toml")
    head, tail = settings_file.read_text(encoding="utf-8").split(f'id = "{WOOL24}"')
    settings_file.write_text(head + f'id = "{WOOL24}"' + tail.replace("max_total_depth_m = 0.300", "max_total_depth_m = 0.150", 1), encoding="utf-8")
    staging = case.staged_house(tmp_path / "root", {"x0@a": SPLIT_PRESET}, {"x0@a": (WOOL, WOOL24)}, settings=settings_file, max_depths={"x0@a": 0.20})
    folder = case.searched_house(staging, {f"x0@a->{WOOL24}": -1.0})
    project, result = read_direct_project(folder), read_result(folder)
    setup = direct_start.check_inputs(project).setup
    assert search_steps.result_from_ledger(folder, setup.settings, setup.room.kept, gradient_id=project.gradient_id, table=setup.table) == result
    spec = next(item for item in result.surfaces if item.surface_id == "x0@a")
    final = search_steps.final_designs([(item.surface_id, item.preset_id) for item in result.surfaces], setup.settings, setup.room.kept,
                                       mount=project.mount, fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths, table=setup.table)
    lined = final[NAMES.index("x0@a")]
    assert (lined.family_id, lined.max_depth_m, lined.max_total_depth_m) == (WOOL24, 0.20, 0.15) and spec.material_digest == design_digest(lined)
    exported = _materials(direct_start.final_schemes(folder).chosen)["x0@a"]
    assert isinstance(exported, MountedOnWall) and [layer.model_dump()["thickness_m"] for layer in exported.layers] == [spec.thickness_m]


def test_both_headers_bind_the_depth_caps_of_every_zone(tmp_path: Path) -> None:
    """整面的上限展開到每一區記進兩本帳的標頭；換一份上限或拿掉上限就接不上；沒有上限不多寫那一格。"""
    starts = {"x0@a": SPLIT_PRESET, "x0@b": None}
    plain, capped, other = (case.planned_house(tmp_path / name, starts, max_depths=caps) for name, caps in (
        ("plain", {}), ("capped", {"x0": 0.08}), ("other", {"x0": 0.12})))
    assert capped.main.max_depths == capped.template.max_depths == {"x0@a": 0.08, "x0@b": 0.08}
    assert all("max_depths" not in header.model_dump() for header in (plain.main, plain.template))
    _refused(tmp_path / "removed", plain, capped, "max_depths")
    _refused(tmp_path / "changed", capped, other, "max_depths")


# ---- 安裝方式 ----

LINED: Final = {"x0@a": SPLIT_PRESET, "yL": PLAIN24}


def _mounted(root: Path, mount: Mount, document: Record | None = None) -> case.PlannedHouse:
    return case.planned_house(root, LINED, mount=mount, document=document)


def test_lining_on_the_wall_gets_its_own_id_digests_and_headers(fixed_house: _House, tmp_path: Path) -> None:
    """貼在原牆上跟剛背是兩場：代號不同；貼材料的面摘要是「材料＋原牆」；標頭記安裝方式與每一面原牆的摘要。"""
    assert fixed_house.project.mount == MOUNT_ON_WALL
    assert _identity(fixed_house.project, mount=MOUNT_RIGID) != fixed_house.project.gradient_id
    on_wall, rigid = _mounted(tmp_path / "wall", MOUNT_ON_WALL), _mounted(tmp_path / "rigid", MOUNT_RIGID)
    kept = named_materials(on_wall.plan.setup.room.kept)
    for design, plain in zip(on_wall.plan.designs, rigid.plan.designs, strict=True):
        if design.surface_id not in LINED:
            assert design.backing_material is None and design_digest(design) == design_digest(plain) == material_digest(kept[design.surface_id])
            continue
        assert design.material is not None and design.backing_material == kept[design.surface_id]
        assert design_digest(design) == material_digest(MountedOnWall(layers=design.material.layers, wall=design.backing_material)) != design_digest(plain)
    assert on_wall.main.mount == on_wall.template.mount == MOUNT_ON_WALL
    assert on_wall.main.kept_digests == {name: material_digest(material) for name, material in kept.items()} and set(on_wall.main.kept_digests) == set(NAMES)
    assert b'"mount":"on_wall"' in on_wall.main.model_dump_json().encode() and b'"mount":"on_wall"' in on_wall.template.model_dump_json().encode()
    assert set(rigid.main.kept_digests) == set(NAMES) - set(LINED)


def test_the_header_notices_the_wall_behind_a_lining(tmp_path: Path) -> None:
    """只把貼了材料的那面原牆（前牆 a 區）改兩倍：貼牆的標頭只差那一面的原牆摘要；剛背那一場不看它，標頭不變。"""
    changed = scheme_document(bare=True)
    zones = cast(dict[str, list[Record]], cast(Record, changed["scene"])["surface_zones_by_wall"])["x0"]
    zone = next(item for item in zones if item["id"] == "a")
    wall = cast(Record, zone["material"])
    zone["material"] = wall | {"impedance_pa_s_m": 2.0 * cast(float, wall["impedance_pa_s_m"])}
    same, other = (_mounted(tmp_path / name, MOUNT_ON_WALL, item) for name, item in (("same", None), ("other", changed)))
    assert _differing(same.main, other.main) == {"kept_digests"}
    assert {name for name in NAMES if same.main.kept_digests[name] != other.main.kept_digests[name]} == {"x0@a"}
    rigid, rigid_other = (_mounted(tmp_path / f"rigid-{name}", MOUNT_RIGID, item) for name, item in (("same", None), ("other", changed)))
    assert rigid.main == rigid_other.main


@pytest.mark.parametrize(("written", "expected"), [(MOUNT_ON_WALL, MOUNT_RIGID), (MOUNT_RIGID, MOUNT_ON_WALL)])
def test_ledgers_of_the_other_mount_are_refused(tmp_path: Path, written: Mount, expected: Mount) -> None:
    """一種安裝方式寫的兩本帳不准拿另一種接；別格都一樣、只差安裝方式那一格也拒收，不靠原牆摘要順便擋下。"""
    mine, other = _mounted(tmp_path / "mine", written), _mounted(tmp_path / "other", expected)
    _refused(tmp_path / "both", mine, other, "mount")
    alone = mine._replace(main=mine.main.model_copy(update={"mount": expected}), template=mine.template.model_copy(update={"mount": expected}))
    folder = tmp_path / "alone"
    folder.mkdir()
    ledger.write_ledger(case.direct_folder(folder) / folder_files.LEDGER_FILE, alone.main, ())
    templates.create_template_ledger(folder / folder_files.TEMPLATES_FILE, alone.template)
    with pytest.raises(ValueError, match=re.escape("帳本標頭跟這一次對不上：['mount']")):
        ledger.read_ledger(folder / folder_files.LEDGER_FILE, expected_header=mine.main)
    with pytest.raises(ValueError, match=re.escape("換樣板帳本標頭跟這一次對不上：['mount']")):
        templates.read_template_ledger(folder / folder_files.TEMPLATES_FILE, expected_header=mine.template)


def test_one_export_never_mixes_the_two_mounts(settings: MaterialGradientSettings) -> None:
    """地板貼在原牆上、其餘剛背，六面順序與尺寸都合法也匯不出去；同一種安裝方式的照匯。"""
    presets = (SPLIT_PRESET, None, SPLIT_PRESET, PLAIN24, None, None)
    lined, rigid = (designs_for(presets, settings, kept=_walls(), mount=mount) for mount in (MOUNT_ON_WALL, MOUNT_RIGID))
    mixed = (lined[0], *rigid[1:])
    with pytest.raises(ValueError, match=re.escape("一次搜尋只有一種安裝方式，設計清單有 ['on_wall', 'rigid']")):
        materials_from_surfaces(mixed, baseline_theta(mixed), settings)
    for designs in (lined, rigid):
        assert len(materials_from_surfaces(designs, baseline_theta(designs), settings)) == len(Wall.all())


def _different_walls() -> dict[BoundaryKey, SurfaceMaterial]:
    """三種原牆都上場：地板固定阻抗、前牆多層構造、後牆實測表（50～500 Hz，表外照底構造），其餘固定阻抗。"""
    base = Assembly(layers=(PorousLayer(thickness_m=0.1, flow_resistivity_pa_s_m2=10000.0, material_class="fibrous"),), backing="rigid")
    points = tuple(MeasuredImpedancePoint(frequency_hz=hz, real_pa_s_m=real, imag_pa_s_m=imag)
                   for hz, real, imag in ((50.0, 3000.0, -2000.0), (200.0, 2500.0, -500.0), (500.0, 2000.0, -100.0)))
    table = MeasuredImpedance(points=points, base_assembly=base, source_and_conditions="自編假表：垂直入射、樣品 100 mm")
    layered = Assembly(layers=(PorousLayer(thickness_m=0.03, flow_resistivity_pa_s_m2=15000.0, material_class="fibrous"), AirLayer(thickness_m=0.2)),
                       backing="rigid")
    walls: Sequence[SurfaceMaterial] = (ConstantImpedance(impedance_pa_s_m=IMPEDANCE_PA_S_M), ConstantImpedance(impedance_pa_s_m=15000.0), layered, table,
                                        ConstantImpedance(impedance_pa_s_m=9000.0), ConstantImpedance(impedance_pa_s_m=20000.0))
    return dict(zip(Wall.all(), walls, strict=True))


def test_the_searched_impedance_is_the_impedance_of_the_exported_material(settings: MaterialGradientSettings, tmp_path: Path) -> None:
    """搜尋那一側的牆面阻抗（尺寸放進樣板算）等於匯出的材料交給正式那一支算的：背後是固定阻抗或多層構造時逐位相同，
    背後是實測表時在阻抗尺之內；不貼的面逐位相同；跟同一組尺寸的剛背不是同一個值。"""
    presets, plan = (SPLIT_PRESET, None, PLAIN24, SPLIT_PRESET, None, None), _mounted(tmp_path / "axis", MOUNT_ON_WALL).plan
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    # 只看有限元素那一路：它的頻軸整條照留，其他三路各抽兩格。
    six = plan.six._replace(frequencies_hz=plan.six.frequencies_hz[:2], union_frequencies_hz=plan.six.union_frequencies_hz[:2],
                            angle_offsets=np.arange(len(presets) + 1), angles_deg=np.full(len(presets), 30.0), paris_angles_deg=np.asarray([0.0, 45.0]))

    def searched(mount: Mount) -> tuple[NDArray[np.complex128], Mapping[BoundaryKey, SurfaceMaterial | None]]:
        designs = designs_for(presets, settings, kept=_different_walls(), mount=mount)
        theta = baseline_theta(designs)
        theta[design_names(designs).index("floor.layer1.thickness_m")] = 0.1
        theta[design_names(designs).index("xL.layer2.thickness_m")] = 0.07
        found = four_route_impedances(designs, six, air=air, ranges=ranges)(jnp.asarray(theta), six)[0]
        return np.asarray(found), materials_from_surfaces(designs, theta, settings)

    found, exported = searched(MOUNT_ON_WALL)
    axis = jnp.asarray(six.fem_frequencies_hz)
    formal = np.asarray([surface_impedance(material, axis, air=air, ranges=ranges)[0] for material in exported.values() if material is not None])
    assert found.shape == formal.shape == (6, len(plan.six.fem_frequencies_hz)) and np.isfinite(found).all() and found.dtype == np.complex128
    for part in (np.real, np.imag):
        np.testing.assert_allclose(part(found), part(formal), rtol=IMPEDANCE_REL, atol=IMPEDANCE_ABS)
    behind_table = Wall.all().index(Wall.XL)
    assert [index for index in range(6) if found[index].tobytes() != formal[index].tobytes()] in ([], [behind_table])
    rigid = searched(MOUNT_RIGID)[0]
    assert [index for index in range(6) if rigid[index].tobytes() != found[index].tobytes()] == [index for index, preset in enumerate(presets) if preset]


# ---- 可調範圍 ----

@pytest.mark.parametrize(("value", "extra", "message"), [
    ("x0@a=glass_wool_48k:0.05,0.4", (), "要放寬請到材料頁改那份材料"),
    ("x0@a=glass_wool_48k:0.05,0.12", (), "要是產品厚度之一"),
    ("x0@a=glass_wool_24k:0.05,0.1:0,0.03", (), "不調空腔"),
    ("x0@a=no_such_wool:0.05,0.1", (), "不認識的家族"),
    ("x0@a=glass_wool_24k:0.05,0.1", ("--allowed", "x0@a=glass_wool_48k,none"), "不在這一面的准用清單"),
    ("floor=glass_wool_48k:0.05,0.1", (), "面 floor 是固定面"),
    ("x0@a=glass_wool_24k:0.1,0.2", ("--max-depth", "x0@a=0.08", "--allowed", "x0@a=glass_wool_48k,glass_wool_24k,none"), "照這一面的可調範圍收窄後"),
    ("x0@a=glass_wool_24k:0.1,0.2", ("--max-depth", "x0@a=0.08"), "面 x0@a 照這一面的可調範圍收窄後"),
    ("x0@a=glass_wool_48k:0.05,0.1:0.05,0.1", ("--max-depth", "x0@a=0.08"), "面 x0@a 的深度上限 0.08 m 放不下家族 glass_wool_48k 最淺排法 0.1 m"),
    ("x0@a=glass_wool_48k:0.05", (), "要寫成 下,上"),
    ("x0aglass_wool_48k:0.05,0.1", (), "--range 要寫成 面=家族:棉下,棉上[:空腔下,空腔上]（公尺），收到 'x0aglass_wool_48k:0.05,0.1'"),
    ("x0@a=glass_wool_48k:0.05,abc", (), "不是數字"),
])
def test_a_badly_written_range_never_opens_a_folder(value: str, extra: tuple[str, ...], message: str, tmp_path: Path, commanded: Callable[..., int],
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """十二種寫錯的可調範圍：命令列都回失敗、講明原因，還沒做任何一項前檢就停，不留搜尋資料夾。"""
    # ``commanded`` 自己也換了這一支：要在它收尾之前先還原，不然它的替身會留給後面的檔。
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "run_start_checks", lambda *args, **options: pytest.fail("拒收前不可開始前檢"))
        assert commanded(*case.start_arguments(tmp_path, "--range", value, *extra)) == cli.EXIT_FAILED
    assert message in capsys.readouterr().err
    assert case.search_folders(tmp_path / "root") == []


GIVEN: Final = f"x0@a={WOOL}:0.1,0.2:0.0,0.08"
SAVED: Final = {"x0@a": {WOOL: {"porous_m": [0.1, 0.2], "cavity_m": [0.0, 0.08]}}}


def test_a_resumed_run_keeps_the_ranges_it_started_with(tmp_path: Path, commanded: Callable[..., int], capsys: pytest.CaptureFixture[str]) -> None:
    """命令列帶範圍真的開跑一場：專案檔記原文、代號跟沒寫的不同、兩本帳照它；事後改專案檔的範圍，接續拒收，換回來照接。"""
    root, common = tmp_path / "root", ("--allowed", f"x0@a={WOOL}", "--settings", str(case.small_settings(tmp_path / "settings.toml")))
    assert commanded(*case.start_arguments(tmp_path, *common)) == 0
    (plain,) = case.search_folders(root)
    assert commanded(*case.start_arguments(tmp_path, *common, "--range", GIVEN)) == 0
    (ranged,) = set(case.search_folders(root)) - {plain}
    path = ranged / folder_files.PROJECT_FILE
    document = json.loads(path.read_bytes())
    assert document["ranges"] == SAVED and "ranges" not in json.loads((plain / folder_files.PROJECT_FILE).read_bytes())
    for name in (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE):
        assert case.documents(ranged / name)[0]["ranges"] == SAVED and "ranges" not in case.documents(plain / name)[0]
    before = (ranged / folder_files.LEDGER_FILE).read_bytes()
    document["ranges"]["x0@a"][WOOL]["cavity_m"] = [0.0, 0.06]
    path.write_text(json.dumps(document), encoding="utf-8")  # 只改範圍：跟資料夾名對不上
    assert commanded("resume", str(ranged)) == cli.EXIT_FAILED and "跟它記的輸入算出來的不同" in capsys.readouterr().err
    changed = read_direct_project(plain).model_copy(update={"ranges": {"x0@a": {WOOL: ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.0, 0.06))}}})
    write_json_atomic(path, changed.model_copy(update={"gradient_id": direct_gradient_id(changed)}))  # 連代號一起改：切面跟著範圍變，也接不下去
    assert commanded("resume", str(ranged)) == cli.EXIT_FAILED and "薄層的切面跟開始時不同" in capsys.readouterr().err
    document["ranges"] = SAVED
    path.write_text(json.dumps(document), encoding="utf-8")
    assert commanded("resume", str(ranged)) == 0 and (ranged / folder_files.LEDGER_FILE).read_bytes() == before


def test_a_start_pulled_into_its_range_is_the_same_point_after_a_resume(tmp_path: Path) -> None:
    """樣板 5 公分在範圍 10～20 公分外：起點拉到 10 公分；開跑請求與專案檔各重建一次、開跑與只剩標頭的接續真正走的第一點都是同一組位元。"""
    ranges = faces.parse_ranges([GIVEN])
    staging = case.staged_house(tmp_path / "root", {"x0@a": SPLIT_PRESET, "yL": PLAIN24}, {"x0@a": (WOOL,), "yL": (WOOL24,)},
                                settings=case.small_settings(tmp_path / "settings.toml"), ranges=ranges)
    request = StartRequest.model_validate_json((staging / folder_files.REQUEST_FILE).read_bytes())
    capabilities, directivity = direct_plan.product_tables(Path(request.capabilities_path))
    room = direct_plan.checked_room(scheme_from_document(json.loads(Path(request.scheme_path).read_bytes())), capabilities=capabilities,
                                    directivity=directivity, purpose=request.purpose)
    materials = direct_plan.snapshot_materials(request)
    folder = case.searched_house(staging, {})
    project = read_direct_project(folder)
    starts = [direct_start.start_theta(direct_plan.search_setup(room, inputs, materials)) for inputs in (request, project)]
    names = design_names(direct_plan.search_setup(room, request, materials).designs)
    assert dict(zip(names, starts[0].tolist(), strict=True)) == {
        "x0@a.layer1.thickness_m": 0.1, "x0@a.layer2.thickness_m": 0.05, "yL.layer1.thickness_m": 0.05}
    resumed = tmp_path / "again" / project.gradient_id
    resumed.mkdir(parents=True)
    shutil.copy(folder / folder_files.PROJECT_FILE, resumed)
    case.cut_copy(folder / folder_files.LEDGER_FILE, resumed / folder_files.LEDGER_FILE, 0)
    search_steps.continue_search(resumed, case.house_problem(project, {}), should_stop=None)
    walked = [np.asarray(ledger.read_ledger(place / folder_files.LEDGER_FILE)[1][0].theta()) for place in (folder, resumed)]
    assert len({found.tobytes() for found in (*starts, *walked)}) == 1


def test_final_sizes_only_come_from_the_range(settings: MaterialGradientSettings) -> None:
    """最後換成 24K、它的範圍是棉 10～20 公分：匯出用的設計只剩 10、15、20 三種厚度，範圍外的 5 公分不是可行解；沒給範圍的面照整族。"""
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.02, 0.08)), WOOL24: ZoneRange(porous_m=(0.1, 0.2))}}
    final = (("floor", SPLIT_PRESET), ("ceiling", None), ("x0", PLAIN24), ("xL", None), ("y0", None), ("yL", None))
    designs = search_steps.final_designs(final, settings, _walls(), ranges=ranges)
    assert _box(designs[2]) == ((0.1,), (0.2,), (0.1, 0.15, 0.2)) and designs[2].family_id == WOOL24
    assert _box(designs[0]) == ((0.05, 0.0), (0.2, 0.25), (0.05, 0.1, 0.15, 0.2))
    assert is_feasible(np.asarray([0.05, 0.05, 0.1]), designs)
    assert not is_feasible(np.asarray([0.05, 0.05, 0.12]), designs)
    with pytest.raises(ValueError, match="超出盒界"):
        is_feasible(np.asarray([0.05, 0.05, 0.05]), designs)


def test_ranges_enter_the_search_id_in_a_fixed_order(fixed_house: _House) -> None:
    """範圍不同就是另一場、寫的先後不算；命令列寫法讀回逐位相同；寫錯的各有一句原因。"""
    given = [f"xL={WOOL24}:0.1,0.2", f"x0={WOOL}:0.05,0.1:0.0,0.08", f"x0={WOOL96}:0.05,0.05"]
    first, second = faces.parse_ranges(given), faces.parse_ranges(given[::-1])
    assert first == second and list(first) == ["x0", "xL"] and list(first["x0"]) == [WOOL, WOOL96]
    assert faces.parse_ranges([faces.range_argument("x0", WOOL, first["x0"][WOOL])]) == {"x0": {WOOL: first["x0"][WOOL]}}

    def named(ranges: Mapping[str, Mapping[str, ZoneRange]]) -> str:
        return _identity(fixed_house.project, ranges=ranges)

    shuffled = {"xL": first["xL"], "x0": {WOOL96: first["x0"][WOOL96], WOOL: first["x0"][WOOL]}}
    assert named({}) == fixed_house.project.gradient_id != named(first) == named(second) == named(shuffled)
    assert named(faces.parse_ranges([given[0], f"x0={WOOL}:0.05,0.1:0.0,0.06", given[2]])) != named(first)
    draft = fixed_house.project.model_copy(update={"ranges": first})
    project = draft.model_copy(update={"gradient_id": direct_gradient_id(draft)})
    assert DirectProject.model_validate_json(project.model_dump_json()) == project and "ranges" not in fixed_house.project.model_dump_json()
    one = ZoneRange(porous_m=(0.05, 0.1))
    with pytest.raises(ValueError, match="同一面 x0 的 glass_wool_48k 給了兩次"):
        faces.parse_ranges([f"x0={WOOL}:0.05,0.1", f"x0={WOOL}:0.05,0.2"])
    with pytest.raises(ValueError, match="同時給牆名與面片代號：x0"):
        faces.checked_ranges({"x0": {WOOL: one}, "x0@a": {WOOL: one}})
    with pytest.raises(ValueError, match="面 x0 的可調範圍是空的"):
        faces.checked_ranges({"x0": {}})
    with pytest.raises(ValueError, match=r"只給可最佳化材料（家族代號），收到 \['none'\]"):
        faces.checked_ranges({"x0": {"none": one}})
    with pytest.raises(ValueError, match="可調範圍的面 x0@q 不在搜尋面片清單"):
        faces.expanded_ranges({"x0@q": {WOOL: one}}, ["x0@a", "x0@b"])
    assert faces.expanded_ranges({"x0": {WOOL: one}}, ["floor", "x0@a", "x0@b"]) == {"x0@a": {WOOL: one}, "x0@b": {WOOL: one}}


def test_both_headers_bind_the_ranges_of_every_zone(tmp_path: Path) -> None:
    """兩本帳的標頭記展開到每一區的範圍，換一份範圍就接不上，沒有範圍不多寫那一格；範圍寫在不搜的面、固定面都拒收。"""
    starts = {"x0@a": SPLIT_PRESET, "x0@b": None}
    mine, other = (ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, top)) for top in (0.08, 0.06))
    first, second, plain = (case.planned_house(tmp_path / name, starts, ranges=ranges) for name, ranges in (
        ("mine", {"x0": {WOOL: mine}}), ("other", {"x0": {WOOL: other}}), ("plain", {})))
    expanded = {"x0@a": {WOOL: mine}, "x0@b": {WOOL: mine}}
    assert first.main.ranges == first.template.ranges == expanded
    assert "ranges" not in plain.main.model_dump() and "ranges" not in plain.template.model_dump()
    _refused(tmp_path / "changed", first, second, "ranges")
    stray, frozen = {"x0@q": {WOOL: mine}}, dict(first.main.fixed_surfaces) | {"x0@b": PLAIN24}
    main, template = first.main.model_dump(), first.template.model_dump()
    assert ledger.MaterialGradientHeader.model_validate(main) == first.main and templates.TemplateHeader.model_validate(template) == first.template
    for changes in ({"ranges": stray}, {"fixed_surfaces": frozen}):
        with pytest.raises(ValueError, match="可調範圍的面要在標頭的面裡、而且不是固定面"):
            ledger.MaterialGradientHeader.model_validate(main | changes)
        with pytest.raises(ValueError, match="可調範圍的面要在起點配置裡、而且不是固定面"):
            templates.TemplateHeader.model_validate(template | changes)


def test_a_tied_pair_whose_ranges_were_edited_apart_is_refused(tmp_path: Path) -> None:
    """左右成對的兩面同一份範圍照收、兩本帳都記；只把其中一面多給一族的範圍（起跑那一族的界沒變），重建時點名拒收。"""
    same = {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))}
    tied = case.planned_house(tmp_path / "tied", {"y0": SPLIT_PRESET, "yL": SPLIT_PRESET}, ranges={"y0": same, "yL": same}, ties=(("y0", "yL"),))
    assert tied.main.ties == tied.template.ties == (("y0", "yL"),) and tied.main.ranges == tied.template.ranges == {"y0": same, "yL": same}
    edited = tied.request.model_copy(update={"ranges": {"y0": same, "yL": {**same, WOOL24: ZoneRange(porous_m=(0.05, 0.1))}}})
    setup = tied.plan.setup
    assert direct_plan.search_setup(setup.room, tied.request, setup.materials).designs == tied.plan.designs
    with pytest.raises(ValueError, match="綁定 y0=yL：可調範圍不同"):
        direct_plan.search_setup(setup.room, edited, setup.materials)
