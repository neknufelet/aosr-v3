"""#2026 第二棒 R1 審查三項擋項的回歸考卷（PR #2038）。

1. 外框六面是六個固定阻抗（沒有分區清單）、只切斜牆分區：起跑取原牆、開跑起點、終點寫回原本拋 ``KeyError: 'floor'``；
   只給六面外框、整批漏掉斜牆分區的寫回原本照收。
2. 沒自帶散射的斜牆分區換材後沒跟著側牆當下的散射（側牆整面材料自帶的散射、側牆換了材料的新值）走：搜尋、終點、留出
   三條評分路徑跟匯出方案重建的六類常數不同。
3. 明列固定六面外框、只留斜牆分區可調，原本還沒看到方案就照「六面全固定」拒收。

R2 審查兩處（檔尾那一節）：全部面片都固定的清單在解析與四種現行文件照收（要等展開才拒收）；寫回時同一面片用兩種合法鍵
各給一次，後一筆靜默蓋掉前一筆。

行程內的小題考起跑、寫回、固定面與散射判法；雙精度的鏈尾（``run.load_problem``、終點與留出評分、匯出方案重建）住冷行程探針
``_corner_wall_stage_three_r1_probe``。合成房、合成替身、合成聲壓，不用任何真實房間資料；容差只用既有登記的六類尺
（``test_six_category_jax._tolerances``），不另立門檻。標「對照組」的題在改動前也該綠（守住原本就有的拒收）。
新功能的符號一律在考卷函式裡匯入：改動前的程式收得到這一支，逐題照原本的錯紅。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import pytest
from pydantic import ValidationError

from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstantImpedance
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env, configure_jax
from tests.engine import _corner_stage_three_cases as cases
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._scheme_cache import shared_json
from tests.engine.test_material_gradient import _settings
from tests.engine.test_six_category_jax import _tolerances

if TYPE_CHECKING:
    from pydantic import BaseModel

    from aosr.gradient.boundary import BoundaryKey
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.materials.construction_models import SurfaceMaterial
    from aosr.scoring.six_category_jax import SixCategoryConstants

type Record = dict[str, object]

WOOL = "glass_wool_48k_50mm_gap50"
FRAME = tuple(wall.wall_name() for wall in Wall.all())
ROOMS = {"one": cases.one_corner, "every": cases.all_zoned}
# 改動前「全部固定」的拒收句是「不能全部六面固定」，改動後切了斜牆分區的是「不能全部面片固定」；對照組兩句都收。
ALL_FIXED = re.compile("不能全部(六面|面片)固定")


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Record:
    def produce() -> str:
        directory = tmp_path_factory.mktemp("corner-stage-three-r1-2026")
        output = directory / "measure.json"
        env = forward_cpu_pins(child_process_env(threads=1))
        configure_jax(platforms="cpu", enable_x64=True, env=env)
        env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
        # 單跑約 2 分鐘（2026-12-21 本機量），跟其他建完整模型的探針一起排隊。
        with heavy_probe_slot():
            done = subprocess.run([sys.executable, "-m", "tests.engine._corner_wall_stage_three_r1_probe", str(output)],
                                  cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            return json.dumps({"probe_error": done.stdout + done.stderr})
        return output.read_text(encoding="utf-8")
    data = cast(Record, json.loads(shared_json(tmp_path_factory, worker_id, "corner-stage-three-r1-2026", produce)))
    assert "probe_error" not in data, data.get("probe_error")
    return data


def _part(record: Record, *path: str) -> Record:
    for name in path:
        record = cast(Record, record[name])
        assert "error" not in record, record["error"]
    return record


def _names(item: Scheme) -> tuple[str, ...]:
    from aosr.gradient.boundary import scheme_patch_keys, surface_ids

    return surface_ids(scheme_patch_keys(item))


def _by_name(materials: dict[BoundaryKey, SurfaceMaterial]) -> dict[str, SurfaceMaterial]:
    from aosr.gradient.boundary import named_materials

    return named_materials(materials)


def _zone_materials(item: Scheme) -> dict[str, SurfaceMaterial]:
    assert item.scene.plan is not None
    return {f"{corner}@{cell.id}": cell.material for corner, cells in (item.scene.plan.corner_zones or {}).items()
            for cell in cells}


def _start(item: Scheme, tuned: tuple[str, ...], fixed: tuple[str, ...]) -> tuple[SurfaceDesign, ...]:
    from aosr.gradient import cli
    from aosr.gradient.start_config import presets_table

    presets = tuple(WOOL if name in tuned else None for name in _names(item))
    designs, _ = cli.start_designs(item, _settings(), presets_table(), presets, mount=MOUNT_ON_WALL,  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                   fixed=dict.fromkeys(fixed, SCHEME_MATERIAL), caps={}, allowed={},
                                   capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    return tuple(designs)


# ---- 擋項 1：外框六個固定阻抗、只有斜牆分區 ----

@pytest.mark.parametrize("room", sorted(ROOMS))
def test_fixed_impedance_frame_start_takes_each_patch_from_the_scheme(room: str) -> None:
    """抓起跑取原牆查外框分區清單（六個固定阻抗沒有這一格）拋 KeyError：外框取六個固定阻抗、斜牆分區取各區的材料；
    開跑起點的貼牆片背後是那一區原本的材料、固定的區保留它自己的材料、外框不貼就是原牆。"""
    from aosr.gradient import run

    item = ROOMS[room]()
    assert item.scene.surface_zones_by_wall is None and item.scene.impedance_pa_s_per_m_by_wall is not None
    kept = _by_name(run.scene_wall_materials(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    zones = _zone_materials(item)
    assert tuple(kept) == _names(item)
    assert {name: kept[name] for name in FRAME} == {
        name: ConstantImpedance(impedance_pa_s_m=item.scene.impedance_pa_s_per_m_by_wall[name]) for name in FRAME}
    assert {name: kept[name] for name in zones} == zones
    designs = _start(item, ("front_left@a",), ("front_left@b",))
    by_id = {design.surface_id: design for design in designs}
    assert tuple(by_id) == _names(item)
    assert by_id["front_left@a"].backing_material == zones["front_left@a"]
    assert by_id["front_left@b"].kept_material == zones["front_left@b"]
    assert by_id["front_left@b"].fixed_material_id == SCHEME_MATERIAL
    assert all(by_id[name].kept_material == kept[name] and not by_id[name].variables for name in FRAME)


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_fixed_impedance_frame_writes_corner_zones_back_and_rereads(room: str) -> None:
    """抓寫回查外框分區清單拋 KeyError：換了材料的斜牆分區與外框寫回，方案重讀後面片、材料照寫的；
    外框全是固定阻抗時照方案格式折回六個數字，換了一面就是那一面的新數字。"""
    from aosr.gradient import endpoint, run
    from aosr.gradient.boundary import patch_key

    item = ROOMS[room]()
    kept = run.scene_wall_materials(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    zone, frame = ConstantImpedance(impedance_pa_s_m=4321.0), ConstantImpedance(impedance_pa_s_m=2468.0)
    materials = {**kept, patch_key("front_left@a"): zone, patch_key("floor"): frame}
    scene = endpoint.scene_with_materials(item.scene, materials)
    reread = Scheme.model_validate({**item.model_dump(mode="json"), "scene": scene.model_dump(mode="json")})
    assert _names(reread) == _names(item)
    assert reread.scene.surface_zones_by_wall is None
    assert reread.scene.impedance_pa_s_per_m_by_wall == {**(item.scene.impedance_pa_s_per_m_by_wall or {}), "floor": 2468.0}
    after = _by_name(run.scene_wall_materials(reread, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    assert after == {**_by_name(kept), "front_left@a": zone, "floor": frame}
    assert reread.scene.plan is not None and item.scene.plan is not None
    for corner, cells in (reread.scene.plan.corner_zones or {}).items():
        for cell, original in zip(cells, (item.scene.plan.corner_zones or {})[corner], strict=True):
            assert cell.model_dump(exclude={"material"}) == original.model_dump(exclude={"material"})


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_writing_back_needs_every_corner_zone_in_scheme_order(room: str) -> None:
    """抓寫回只憑傳進來的材料選路：只給六面外框、整批漏掉斜牆分區原本照收（斜牆分區留舊材料）；
    要照場景核完整的面片清單，漏片與斜牆分區排錯序都拒收。"""
    from aosr.gradient import endpoint
    from aosr.gradient.boundary import patch_key

    item = ROOMS[room]()
    fixed = item.scene.impedance_pa_s_per_m_by_wall or {}
    # 材料表自己照方案拼（不經起跑取原牆，那一支另一題考）：外框六個固定阻抗、斜牆分區各區的材料。
    walls_only = {wall: ConstantImpedance(impedance_pa_s_m=fixed[wall.wall_name()]) for wall in Wall.all()}
    with pytest.raises(ValueError, match="缺或剛性：front_left@a"):
        endpoint.scene_with_materials(item.scene, walls_only)
    every: dict[BoundaryKey, SurfaceMaterial] = {
        patch_key(name): ConstantImpedance(impedance_pa_s_m=fixed[name]) for name in FRAME}
    every |= {patch_key(name): material for name, material in _zone_materials(item).items()}
    keys = list(every)
    swapped = {key: every[key] for key in (*keys[:-2], keys[-1], keys[-2])}
    with pytest.raises(ValueError, match="匯出材料的面片清單與輸入方案不同"):
        endpoint.scene_with_materials(item.scene, swapped)
    assert endpoint.scene_with_materials(item.scene, every) == item.scene


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_fixed_impedance_frame_rooms_load_export_and_rebuild(measured: Record, room: str) -> None:
    """鏈尾：真的走 ``run.load_problem``（``project.json`` 照驗證器讀進來）→ 起跑設計 → 匯出 → 方案重驗 → 六類常數重建。
    只切一角那間外框不貼、前左 b 固定；四角那間六面外框與其他斜牆分區全固定、只留前左 a 可調（擋項 3 同一題）。"""
    record = _part(measured, "frame", room)
    surfaces = list(_names(ROOMS[room]()))
    assert record["surfaces"] == record["designs"] == record["exported_patches"] == record["rebuilt_patches"] == surfaces
    assert record["objective_built"] is True
    assert record["variables"] == ["front_left@a.layer1.thickness_m", "front_left@a.layer2.thickness_m"]
    expected_fixed = ["front_left@b"] if room == "one" else [name for name in surfaces if name != "front_left@a"]
    assert record["fixed"] == expected_fixed and record["header_fixed"] == sorted(expected_fixed)
    assert record["frame_kept"] == [{"kind": "constant_impedance", "impedance_pa_s_m": value}
                                    for value in cast(list[float], record["frame_scene"])]
    zones = cast(Record, record["zone_materials"])
    assert record["tuned_backing"] == {"front_left@a": zones["front_left@a"]}
    assert record["fixed_kept"] == {name: zones[name] for name in zones if name != "front_left@a"}
    assert record["exported_frame"] == record["frame_scene"] and record["exported_zones_by_wall"] is False
    assert record["exported_tuned_on_original"] == {"front_left@a": True}
    assert record["exported_others_same"] is True and record["exported_geometry_same"] is True
    assert record["reread_same"] is True


# ---- 擋項 3：明列固定六面外框、留斜牆分區可調 ----

def test_six_frame_walls_fixed_with_a_tunable_corner_zone_start() -> None:
    """抓還沒看到方案就照「六面全固定」拒收：六面外框與前左 b 全固定、只留前左 a 可調，開跑起點照常建；
    固定面解析知道這一場的面片（代號或片數）時照收。同一間連前左 a 也固定（全部面片固定）照舊拒收；
    知道只有六片時，六面全列照舊拒收。"""
    from aosr.gradient.fixed_surfaces import parse_fixed_surfaces

    item = cases.one_corner()
    fixed = (*FRAME, "front_left@b")
    designs = _start(item, ("front_left@a",), fixed)
    assert [design.surface_id for design in designs if design.variables] == ["front_left@a"]
    assert [design.surface_id for design in designs if design.fixed_material_id == SCHEME_MATERIAL] == list(fixed)
    given = [f"{name}={SCHEME_MATERIAL}" for name in fixed]
    expected = dict(sorted(dict.fromkeys(fixed, SCHEME_MATERIAL).items()))
    assert parse_fixed_surfaces(given, surfaces=_names(item)) == expected
    assert parse_fixed_surfaces(given, surfaces=len(_names(item))) == expected
    with pytest.raises(ValueError, match="不能全部面片固定"):
        _start(item, (), _names(item))
    frame = [f"{name}={SCHEME_MATERIAL}" for name in FRAME]
    for surfaces in (FRAME, len(FRAME)):
        with pytest.raises(ValueError, match="不能全部六面固定"):
            parse_fixed_surfaces(frame, surfaces=surfaces)


def test_cli_start_reads_the_scheme_before_judging_six_fixed_frame_walls(tmp_path: Path,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    """抓命令列開跑沒讀方案就照「六面全固定」拒收：``--presets`` 超過六片時（可能切了斜牆分區）先讀方案，
    故意給不存在的方案，錯誤要是讀方案那一步、不是固定面那一句（只給六片照舊在讀方案前拒收，見既有那一題）。"""
    from aosr.gradient import cli

    names = _names(cases.one_corner())
    args = ["start", "--scheme", str(tmp_path / "absent"), "--surrogate", "absent",
            "--presets", ",".join(WOOL if name == "front_left@a" else "none" for name in names),
            "--purpose", "music", "--root", str(tmp_path / "out")]
    for name in (*FRAME, "front_left@b"):
        args.extend(("--fixed-surface", f"{name}={SCHEME_MATERIAL}"))
    try:
        code = cli.main(args)
    except SystemExit as exited:
        assert isinstance(exited.code, int)
        code = exited.code
    assert code == cli.EXIT_FAILED
    error = capsys.readouterr().err
    assert "六面" not in error and "FileNotFoundError" in error
    assert not (tmp_path / "out").exists()


def test_all_patches_fixed_still_refused() -> None:
    """對照組：外框分區又切斜牆分區的那一間十二片全固定、沒切斜牆分區的那一間六面全固定，起跑照舊拒收；
    不知道方案時，固定面解析六面全列也照舊拒收。（外框六個固定阻抗那一間的同一題在上一題：改動前它在起跑就拋 KeyError。）"""
    from aosr.gradient.fixed_surfaces import parse_fixed_surfaces
    from tests.engine._zoned_report_cases import small_scheme

    item = cases.mixed()
    with pytest.raises(ValueError, match=ALL_FIXED):
        _start(item, (), _names(item))
    plain = small_scheme()
    assert _names(plain) == FRAME
    with pytest.raises(ValueError, match="不能全部六面固定"):
        _start(plain, (), FRAME)
    with pytest.raises(ValueError, match="不能全部六面固定"):
        parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in FRAME])


def test_saved_documents_judge_six_fixed_frame_walls_by_their_own_patches() -> None:
    """抓存檔那一格沒看面片就照「六面全固定」拒收：``project.json``（只記面片數）、庚二與換樣板帳本標頭（記面片代號）
    六面外框全固定、還留斜牆分區可調時照收、照 JSON 讀回；沒切斜牆分區的照舊拒收（對照組那半）。"""
    from aosr.gradient import run
    from aosr.gradient import material_gradient_ledger as ledger
    from aosr.gradient import template_ledger as templates
    from tests.engine.test_material_gradient_mount import _project

    names = _names(cases.one_corner())
    fixed = dict.fromkeys((*FRAME, "front_left@b"), SCHEME_MATERIAL)
    document = _project().model_dump(mode="json")
    project = run.GradientProject.model_validate(
        {**document, "presets": [WOOL if name == "front_left@a" else None for name in names], "fixed_surfaces": fixed})
    assert run.GradientProject.model_validate_json(project.model_dump_json()).fixed_surfaces == dict(sorted(fixed.items()))
    with pytest.raises(ValidationError, match="不能全部六面固定"):
        run.GradientProject.model_validate({**document, "presets": [None] * len(FRAME), "fixed_surfaces": fixed})

    def header(surfaces: tuple[str, ...], frozen: dict[str, str]) -> Record:
        return dict(ledger_version=ledger.PRE_PROXY_LEDGER_VERSION, input_hash="synthetic", mesh_hash="synthetic",
                    physics_identity="synthetic", surfaces=[[name, None] for name in surfaces], variable_names=[],
                    settings_fingerprint="synthetic", objective_fingerprint="a" * 64, kept_digests={}, fixed_surfaces=frozen)

    def template(surfaces: tuple[str, ...], frozen: dict[str, str]) -> Record:
        return dict(ledger_version=templates.PRE_PROXY_TEMPLATE_LEDGER_VERSION, input_hash="synthetic", mesh_hash="synthetic",
                    physics_identity="synthetic", settings_fingerprint="c" * 64, objective_fingerprint="a" * 64,
                    base_ledger_sha256="b" * 64, initial_surfaces=[[name, None] for name in surfaces],
                    kept_digests=dict.fromkeys(surfaces, "d"), fixed_surfaces=frozen)

    frame_only = {name: SCHEME_MATERIAL for name in FRAME}
    for model, build in ((ledger.MaterialGradientHeader, header), (templates.TemplateHeader, template)):
        saved = model.model_validate(build(names, fixed))
        assert model.model_validate_json(saved.model_dump_json()) == saved
        with pytest.raises(ValidationError, match="不能全部六面固定"):
            model.model_validate(build(FRAME, frame_only))


# ---- 擋項 2：斜牆分區沒自帶散射時跟側牆當下的散射 ----

class _Constants(NamedTuple):
    """共用判法只讀這四格（同第二棒散射那一題的最小替身）。"""

    scattering_by_patch: np.ndarray
    fixed_scattering_source: np.ndarray
    union_frequencies_hz: np.ndarray
    report_indices: np.ndarray


def _constants(rows: list[float] | list[list[float]]) -> SixCategoryConstants:
    return cast("SixCategoryConstants", _Constants(np.asarray(rows, dtype=np.float64), np.zeros(0, dtype=np.int64),
                                                   np.asarray([500.0, 1000.0]), np.asarray([0, 1])))


def _designs(*rows: tuple[str, str | None]) -> list[SurfaceDesign]:
    """共用判法只讀面片代號、換家族的 preset 與自帶散射三格，用最小替身不用建整份設計。"""
    return cast("list[SurfaceDesign]", [SimpleNamespace(surface_id=name, preset_id=preset, scattering=None)
                                        for name, preset in rows])


def test_unchanged_corner_zone_follows_its_side_wall_when_the_side_wall_changes() -> None:
    """抓側牆整面換了材料，沒換材料、也沒自帶散射的斜牆分區卻留在側牆的舊值（匯出方案重建時它跟著側牆的新值）；
    自帶散射的區不跟；要判斷卻沒給哪幾區沒帶散射就停，不靜默照舊。"""
    from aosr.gradient.six_category_chain import design_scattering

    designs = _designs(("y0", "wool"), ("back_left@a", None), ("back_left@b", None))
    c = _constants([0.76, 0.76, 0.68])
    walls, corners = {"y0": 0.43}, {"back_left": "y0"}
    with pytest.raises(ValueError, match="inherited_corners"):
        design_scattering(designs, c, scattering_by_wall=walls, corner_walls=corners)
    patched = design_scattering(designs, c, scattering_by_wall=walls, corner_walls=corners, inherited_corners={"back_left@a"})
    assert np.asarray(patched.scattering_by_patch).tolist() == [0.43, 0.43, 0.68]


def test_changed_corner_zone_copies_the_side_walls_current_row_band_by_band() -> None:
    """抓斜牆分區換了材料又沒帶散射時退回場景那面填的數：側牆整面沒換，要照抄側牆現在那一列（整面材料自帶的散射、
    逐頻的整列照抄，不攤成一個數）。"""
    from aosr.gradient.six_category_chain import design_scattering

    designs = _designs(("y0", None), ("back_left@b", "wool"))
    c = _constants([[0.2, 0.5], [0.1, 0.1]])
    patched = design_scattering(designs, c, scattering_by_wall={"y0": 0.43}, corner_walls={"back_left": "y0"})
    assert np.asarray(patched.scattering_by_patch).tolist() == [[0.2, 0.5], [0.2, 0.5]]


def test_nothing_changed_returns_the_same_constants() -> None:
    """對照組：沒有一片換材料，散射常數原物交回（單精度重綁與留出評分靠「同一份」判斷要不要另建陣列）。"""
    from aosr.gradient.six_category_chain import design_scattering

    designs = _designs(("y0", None), ("back_left@b", None))
    c = _constants([0.76, 0.76])
    assert design_scattering(designs, c, scattering_by_wall={"y0": 0.43}) is c


# 每一組換材，後左兩區（跟 y0）與後右兩區（a 自帶 0.68、b 跟 yL）在匯出方案重建時的散射（報表第一個頻率）。
EXPECTED = {
    "b": (0.76, 0.76, 0.68, 0.61),
    "y0": (0.43, 0.43, 0.68, 0.61),
    "y0_own": (0.83, 0.83, 0.68, 0.61),
    "y0_b": (0.43, 0.43, 0.68, 0.61),
    "y0_own_b": (0.83, 0.83, 0.68, 0.61),
    "yL": (0.76, 0.76, 0.68, 0.54),
}
CORNER_ZONES = ("back_left@a", "back_left@b", "back_right@a", "back_right@b")


@pytest.mark.parametrize("combo", sorted(EXPECTED))
def test_corner_zone_scattering_matches_the_exported_scheme_on_every_path(measured: Record, combo: str) -> None:
    """抓三條評分路徑的斜牆分區散射跟匯出方案重建不同：搜尋（載入與換樣板的工廠）、終點、留出（含攤成原材的寫法）
    實際用的整份散射陣列，逐位等於匯出方案重驗後重建的六類常數；後左兩區照表跟 y0 當下的散射，後右 a 自帶的不被蓋。"""
    record = _part(measured, "scatter", combo)
    rebuilt = cast(Record, record["rebuilt"])
    paths = ["search", "endpoint", "holdout", *(["holdout_flat"] if "holdout_flat" in record else [])]
    for path in paths:
        assert record[path] == rebuilt, (path, cast(Record, record[path])["first"], rebuilt["first"])
    first = cast(dict[str, float], rebuilt["first"])
    assert tuple(first[name] for name in CORNER_ZONES) == EXPECTED[combo]
    if combo == "y0":
        # 只換側牆時，固定在方案材料的斜牆分區（後左 a）也跟著側牆換。
        assert record["fixed"] == ["back_left@a"] and "holdout_flat" in record


@pytest.mark.parametrize("combo", ("b", "y0_own_b"))
def test_full_endpoint_score_matches_the_exported_scheme_as_built(measured: Record, combo: str) -> None:
    """抓同一份合成聲壓下，終點完整評分跟「拿匯出方案當原牆」的評分不同：六類逐類與合分都在登記的六類尺內；
    終點自己記的 JAX 對匯出方案 NumPy 的差也在同一把尺內（審查原本量到反射類差 1.8e-4）。"""
    record = _part(measured, "scatter", combo)
    scored, control = cast(Record, record["scored"]), cast(Record, record["control"])
    weights = np.asarray(cast(list[float], record["weights"]))
    expected = np.asarray(cast(list[float], control["categories"]))
    tolerance = _tolerances(expected)
    assert np.all(np.abs(np.asarray(cast(list[float], scored["categories"])) - expected) <= tolerance)
    bound = float(np.dot(weights, tolerance))
    assert abs(cast(float, scored["objective_total"]) - cast(float, control["objective_total"])) <= bound
    implementation = cast(list[float | None], scored["implementation"])
    assert None not in implementation  # 低頻兩邊同一把尺（#2142），六類都真的相減
    assert np.all(np.abs(np.asarray(implementation, dtype=float)) <= tolerance)


def test_all_patches_fixed_still_refused_when_loading(measured: Record) -> None:
    """對照組：四角那間全部面片都固定，載入照舊拒收（R2 起讀 ``project.json`` 那一步就拒收，探針停在那裡）。"""
    assert ALL_FIXED.search(cast(str, cast(Record, measured["frame"])["every_all_fixed"]))


# ---- R2：全部面片都固定的清單在解析與存檔就拒收；寫回同一面片給兩次拒收 ----

def _left_one(names: tuple[str, ...]) -> tuple[str, ...]:
    """留最後一片斜牆分區可調（單角 7/8、四角 13/14），其餘照片名全列。"""
    return names[:-1]


def _current_documents(names: tuple[str, ...], fixed: tuple[str, ...]) -> list[tuple[type[BaseModel], Record]]:
    """四種現行版本的合成文件：``project.json`` v1、庚二帳本標頭 v6、換樣板帳本標頭 v3、終點紀錄 v5，面片都照 ``names``。
    終點紀錄借 v4 快照的段落，換成這一場的面片，再補上 v5 的六類那一節（數值全是合成、沒有算過）。"""
    from aosr.gradient import endpoint_run, run
    from aosr.gradient import material_gradient_ledger as ledger
    from aosr.gradient import template_ledger as templates
    from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON
    from tests.engine.test_material_gradient_mount import _project

    frozen = dict.fromkeys(fixed, SCHEME_MATERIAL)
    project: Record = {**_project().model_dump(mode="json"), "presets": [None] * len(names), "fixed_surfaces": frozen}
    scores = dict(low_frequency_axis_weights=[1.0, 1.0, 1.0], category_weights=[1.0] * 6)
    common: Record = dict(input_hash="synthetic", mesh_hash="synthetic", physics_identity="synthetic",
                          settings_fingerprint="a" * 64, objective_fingerprint="b" * 64, score_constants=scores,
                          kept_digests=dict.fromkeys(names, "c" * 64), fixed_surfaces=frozen,
                          boundary_patches=[[name.partition("@")[0], name.partition("@")[2]] for name in names])
    cells = [[name, None] for name in names]
    header: Record = {**common, "ledger_version": ledger.LEDGER_VERSION, "surfaces": cells, "variable_names": []}
    template: Record = {**common, "ledger_version": templates.TEMPLATE_LEDGER_VERSION, "base_ledger_sha256": "d" * 64,
                        "initial_surfaces": cells}
    record = cast(Record, json.loads(SNAPSHOT_JSON)["record"])
    cast(Record, record["report"]).update(surfaces=[[name, None, None, None, "c" * 64] for name in names],
                                          search_theta=[], exported_theta=[])
    empty = [None] * 6
    score = dict(categories=empty, objective_total=None, product_total=None, low_frequency_axes=[None] * 3)
    change: Record = dict(reduced=score, full=score, numpy_categories=empty, numpy_total=None)
    side: Record = {**change, "surrogate_difference": None, "numpy_unavailable_reason": "synthetic",
                    "implementation_difference": None, "implementation_categories": empty,
                    "crossover": dict(schroeder_frequency_hz=None, capped_by_upper_limit=False, reverberation_band_count=0)}
    record.update(format_version=endpoint_run.ENDPOINT_VERSION, fixed_surfaces=frozen,
                  six_category=dict(endpoint=side, baseline=side, improvement=change, search_range_hz=[20, 200],
                                    product_range_hz=[20, 200]))
    return [(run.GradientProject, project), (ledger.MaterialGradientHeader, header),
            (templates.TemplateHeader, template), (endpoint_run.EndpointRecord, record)]


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_parsing_refuses_a_fixed_list_that_covers_every_patch(room: str) -> None:
    """抓全部面片都固定的清單在解析時照收（要等展開才拒收）：知道這一場的面片（代號或片數）時，單角 8/8、四角 14/14
    當場拒收；同一間留一片可調（7/8、13/14）照收。"""
    from aosr.gradient.fixed_surfaces import parse_fixed_surfaces

    names = _names(ROOMS[room]())
    assert len(names) == {"one": 8, "every": 14}[room]
    kept = _left_one(names)
    for surfaces in (names, len(names)):
        given = [f"{name}={SCHEME_MATERIAL}" for name in kept]
        assert parse_fixed_surfaces(given, surfaces=surfaces) == dict(sorted(dict.fromkeys(kept, SCHEME_MATERIAL).items()))
        with pytest.raises(ValueError, match="不能全部面片固定"):
            parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in names], surfaces=surfaces)


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_current_documents_refuse_a_fixed_list_that_covers_every_patch(room: str) -> None:
    """抓四種現行文件在全部面片都固定時照樣讀得回：``project.json``、庚二與換樣板帳本標頭、終點紀錄，單角 8/8、
    四角 14/14 都拒收；同一間留一片可調照收、照 JSON 讀回相同。"""
    names = _names(ROOMS[room]())
    pairs = zip(_current_documents(names, _left_one(names)), _current_documents(names, names), strict=True)
    for (model, kept), (_, every) in pairs:
        saved = model.model_validate_json(json.dumps(kept))
        assert model.model_validate_json(saved.model_dump_json()) == saved
        assert len(saved.model_dump()["fixed_surfaces"]) == len(names) - 1
        with pytest.raises(ValidationError, match="不能全部面片固定"):
            model.model_validate_json(json.dumps(every))


def test_a_frame_wall_name_covers_its_zones_when_judging_every_patch_fixed() -> None:
    """抓牆名沒算成蓋到那面的分區：外框 x0、y0 各切兩區又切前兩角的那一間（12 片），六面牆名加四片斜牆分區
    （10 個鍵）就是全部面片固定，知道面片代號的解析與三種記面片代號的文件（庚二、換樣板帳本標頭、終點紀錄）當場拒收；
    少列一片斜牆分區照收。``project.json`` 只記片數、看不出牆名展成幾片，這一份由載入時的展開拒收（不在這一題）。"""
    from aosr.gradient.fixed_surfaces import parse_fixed_surfaces

    names = _names(cases.mixed())
    assert len(names) == 12 and {"x0@a", "x0@b", "y0@a", "y0@b"} <= set(names)
    corners = tuple(name for name in names if name.partition("@")[0] not in FRAME)
    every, kept = (*FRAME, *corners), (*FRAME, *corners[:-1])
    assert parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in kept], surfaces=names) == dict(
        sorted(dict.fromkeys(kept, SCHEME_MATERIAL).items()))
    with pytest.raises(ValueError, match="不能全部面片固定"):
        parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in every], surfaces=names)
    pairs = zip(_current_documents(names, kept)[1:], _current_documents(names, every)[1:], strict=True)
    for (model, left), (_, covered) in pairs:
        saved = model.model_validate_json(json.dumps(left))
        assert model.model_validate_json(saved.model_dump_json()) == saved
        with pytest.raises(ValidationError, match="不能全部面片固定"):
            model.model_validate_json(json.dumps(covered))


@pytest.mark.parametrize("room", [*sorted(ROOMS), "plain"])
def test_writing_back_refuses_the_same_patch_given_twice(room: str) -> None:
    """抓同一面片用兩種合法鍵（``(Wall.FLOOR, "")`` 與 ``Wall.FLOOR``）各給一次時，寫回先轉成字典、後一筆靜默蓋掉前一筆：
    單角 8＋1 筆、四角 14＋1 筆（走分區寫回）與純六面 6＋1 筆（走整面寫回）都要拒收，不能寫出地板 7777。"""
    from aosr.gradient import endpoint
    from aosr.gradient.boundary import patch_key
    from tests.engine._zoned_report_cases import small_scheme

    item = small_scheme() if room == "plain" else ROOMS[room]()
    fixed = item.scene.impedance_pa_s_per_m_by_wall or {}
    materials: dict[BoundaryKey, SurfaceMaterial]
    if room == "plain":
        materials = {wall: ConstantImpedance(impedance_pa_s_m=fixed[wall.wall_name()]) for wall in Wall.all()}
        materials[(Wall.FLOOR, "")] = ConstantImpedance(impedance_pa_s_m=7777.0)
    else:
        materials = {patch_key(name): ConstantImpedance(impedance_pa_s_m=1100.0 + index)
                     for index, name in enumerate(_names(item))}
        materials[Wall.FLOOR] = ConstantImpedance(impedance_pa_s_m=7777.0)
    assert len(materials) == len(_names(item)) + 1
    with pytest.raises(ValueError, match=re.escape("同一面片給了兩次：['floor']")):
        endpoint.scene_with_materials(item.scene, materials)
