"""共用房間預備（#1974）：跟各算各的逐位相同、鑰匙只認房間與材料、壞檔與別的物理身分照實拒收。

房間、材料與擺位都是 ``_room_prep_cases`` 自己編的；低頻有限元素用注入的合成能量，真的解有限元素、真的開搜尋子行程的那一題
住在 ``slow_search_room_prep.py``。
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import cast

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstantImpedance, ConstructionNote, SurfaceMaterial
from aosr.physics import three_lane_report_batch, three_lane_report_plan
from aosr.physics.report_io import ReportInput, solver_inputs
from aosr.physics.three_lane_report_plan import PlanRoom, solve_plan_reports
from aosr.reporting import physics_stage, scheme_cli
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.runtime import child_process_env
from tests.engine import _room_prep_cases as cases
from tests.engine._cpu_pins import forward_cpu_pins

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
DIRECTIVITY = load_directivity_defaults(config_path("directivity_defaults.toml"))
PHYSICS = "phys-v1:" + "1" * 64
OTHER_PHYSICS = "phys-v1:" + "2" * 64


def documents(item: Scheme) -> dict[tuple[str, str], tuple[dict[str, object], ReportInput]]:
    return checked_scheme_inputs(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)[1]


def _probe(tmp_path: Path, *arguments: str) -> None:
    """構造求值只收雙精度，考卷行程是單精度：照計算子行程的環境另開一支（單緒、純處理器）。"""
    env = forward_cpu_pins(child_process_env(threads=1))
    env["TMPDIR"] = str(tmp_path)
    child = subprocess.run([sys.executable, "-B", "-m", "tests.engine._room_prep_probe", *arguments],
                           cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True, timeout=600)
    assert child.returncode == 0, child.stderr[-4000:]


@pytest.mark.parametrize("kind", cases.KINDS)
def test_shared_room_matches_solving_alone_bit_for_bit(kind: str, tmp_path: Path) -> None:
    """同一份預備（存檔、讀回）給兩組不同擺位用：完整結果跟各自從頭算的逐位相同，而且真的沒有重算房間那一段。"""
    _probe(tmp_path, kind, str(tmp_path))


def test_preparation_of_another_room_is_refused(tmp_path: Path) -> None:
    """拿別間房的預備來用照實拒收，不會悄悄改成自己算。"""
    _probe(tmp_path, "refuse")


def _change(path: tuple[str | int, ...], value: object) -> Callable[[cases.Document], None]:
    def apply(document: cases.Document) -> None:
        node: object = document
        for step in path[:-1]:
            node = cast(dict[str | int, object], node)[step]
        cast(dict[str | int, object], node)[path[-1]] = value

    return apply


def _add_table(document: cases.Document) -> None:
    cast(list[cases.Document], document["furniture"]).append(
        {"furniture_id": "table", "kind": "coffee_table", "material": "wood", "width_m": 0.5, "depth_m": 0.4, "height_m": 0.3,
         "placement": {"forward_m": 0.8, "left_m": 0.0, "bottom_height_m": 0.2, "yaw_deg": 0}})


ZONES = ("scene", "surface_zones_by_wall")
# （說明, 房間, 改法）：每一項都要換掉鑰匙與檔名。
NOT_THE_SAME_ROOM: tuple[tuple[str, str, Callable[[cases.Document], None]], ...] = (
    ("房高", "box-whole", _change(("scene", "room_m", "Lz"), 2.6)),
    ("平面切角", "plan-whole", _change(("scene", "plan", "back_left", "along_end_m"), 0.55)),
    ("長方形變非長方形", "box-whole", _change(("scene", "plan"), cases.plan_document(False))),
    ("整面牆材料", "box-whole", _change((*ZONES, "y0", 0, "material", "impedance_pa_s_m"), 2400.0000000000005)),
    ("非長方形整面牆材料", "plan-whole", _change((*ZONES, "y0", 0, "material", "impedance_pa_s_m"), 2400.0000000000005)),
    ("分區材料", "box-zoned", _change((*ZONES, "yL", 1, "material", "impedance_pa_s_m"), 3200.0)),
    ("非長方形分區材料", "plan-zoned", _change((*ZONES, "yL", 1, "material", "impedance_pa_s_m"), 3200.0)),
    ("斜牆材料", "plan-corner", _change(("scene", "plan", "corner_materials", "back_right", "material", "impedance_pa_s_m"), 1600.0)),
    ("斜牆散射", "plan-corner", _change(("scene", "plan", "corner_materials", "back_right", "scattering", "value"), 0.5)),
    ("分區散射", "box-zoned", _change((*ZONES, "ceiling", 0, "scattering", "value"), 0.2)),
    ("整面散射", "box-whole", _change(("scene", "scattering_by_wall", "floor"), 0.3)),
    ("聲速", "box-whole", _change(("scene", "sound_speed_m_s"), 344.0)),
    ("空氣密度", "plan-whole", _change(("scene", "density_kg_m3"), 1.21)),
    ("反射階數", "box-whole", _change(("scene", "reflection_order_k"), 3)),
    ("低頻軸", "plan-whole", _change(("scene", "low_frequency_axis"), "verification_linear_1hz")),
    ("家具尺寸", "box-whole", _change(("furniture", 0, "width_m"), 1.1)),
    ("家具材質", "plan-whole", _change(("furniture", 0, "material"), "leather")),
    ("多一件家具", "box-whole", _add_table),
    ("沒有家具", "plan-whole", _change(("furniture",), None)),
)


@pytest.fixture
def keys_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """只考鑰匙：不求解，求解那一段回一個假的。"""
    for module in (three_lane_report_plan, three_lane_report_batch):
        monkeypatch.setattr(module, "_solve_room", lambda *_args, **_kwargs: None)


def key_and_name(document: cases.Document) -> tuple[str, str]:
    from aosr.reporting.room_prep_name import room_prep_name

    item = Scheme.model_validate(document)
    return physics_stage.prepare_checked_room(documents(item)).key, room_prep_name(item, PHYSICS)


@pytest.mark.usefixtures("keys_only")
@pytest.mark.parametrize(("kind", "change"), [row[1:] for row in NOT_THE_SAME_ROOM], ids=[row[0] for row in NOT_THE_SAME_ROOM])
def test_any_room_level_change_gets_another_key(kind: str, change: Callable[[cases.Document], None]) -> None:
    document = cases.scheme_document(kind, 0)
    key, name = key_and_name(document)
    change(document)
    other_key, other_name = key_and_name(document)
    assert key != other_key and name != other_name


def _add_chair(document: cases.Document) -> None:
    """座椅只留紀錄、不進計算場景。"""
    cast(list[cases.Document], document["furniture"]).append(
        {"furniture_id": "chair", "kind": "chair", "material": "fabric", "width_m": 0.5, "depth_m": 0.5, "height_m": 0.8,
         "placement": {"forward_m": 0.0, "left_m": 0.0, "bottom_height_m": 0.0, "yaw_deg": 0}})


def _facing(document: cases.Document) -> None:
    """整組轉向：喇叭換到側牆那一邊，主位面向 y0，沙發跟著轉、寬深在房間座標裡對調。"""
    document["speakers"] = {"left": {"x": 2.6, "y": 0.6, "z": 1.1}, "right": {"x": 1.4, "y": 0.6, "z": 1.1}}
    points = cast(dict[str, list[cases.Document]], document["receiver_set"])["points"]
    points[0]["position_m"], points[1]["position_m"] = [2.0, 1.9, 1.1], [2.0, 1.8, 1.1]


SAME_ROOM: tuple[tuple[str, Callable[[cases.Document], None]], ...] = (
    ("面向不同", _facing),
    ("天雲高度", _change(("furniture", 1, "placement", "bottom_center_m"), [1.7, 1.6, 2.0])),
    ("天雲傾角", _change(("furniture", 1, "placement", "tilt_deg"), 8.0)),
    ("沙發離主位", _change(("furniture", 0, "placement", "forward_m"), -0.75)),
    ("聲源模型", _change(("source_model",), "omnidirectional")),
    ("多一張座椅", _add_chair),
    ("方案名", _change(("scheme_id",), "another")),
)


@pytest.mark.usefixtures("keys_only")
@pytest.mark.parametrize("kind", cases.KINDS)
def test_placement_changes_keep_the_same_key(kind: str) -> None:
    """擺位、面向、家具位置、天雲高度與傾角都不換鑰匙，也不換檔名：父行程分在同一組的，候選核鑰匙一定過。"""
    expected = key_and_name(cases.scheme_document(kind, 0))
    assert key_and_name(cases.scheme_document(kind, 1)) == expected
    for label, change in SAME_ROOM:
        document = cases.scheme_document(kind, 0)
        change(document)
        assert key_and_name(document) == expected, label


def test_file_name_follows_physics_identity() -> None:
    from aosr.reporting.room_prep_name import room_prep_name

    item = cases.scheme("box-whole", 0)
    assert room_prep_name(item, PHYSICS) != room_prep_name(item, OTHER_PHYSICS)


def test_key_refuses_types_it_does_not_know() -> None:
    from aosr.physics.room_preparation import room_key

    with pytest.raises(TypeError, match="不認得"):
        room_key("box", room=object())
    assert room_key("box", value=0.0) != room_key("box", value=-0.0) != room_key("box", value=0)


def small_preparation() -> tuple[object, object]:
    """小而型別齊全的一份：空註記、None、帶層號與不帶層號的註記、分不出正負零的字典鍵都有。"""
    from aosr.physics.furniture_scene import FurnitureRows
    from aosr.physics.late_decay import LateDecayBand, LateDecayResult
    from aosr.physics.late_energy import LateEnergyOrderBand, LateEnergyOrderResult
    from aosr.physics.room_preparation import BoxSolved, RoomPreparation
    from aosr.physics.three_lane_report import _BandDecayUnavailable, _ReportLateDecay
    from aosr.physics.wall_surfaces import WallSurfaceResponse

    notes = {Wall.CEILING: (
        ConstructionNote(code="komatsu_frequency_extrapolation", layer_index=1, frequencies_hz=(20.0, 25.0),
                         material_class="fibrous", message="考卷"),
        ConstructionNote(code="measured_table_model_fill", frequencies_hz=(0.1 + 0.2,), message="考卷")), Wall.FLOOR: ()}
    band = {item.name: None for item in fields(LateDecayBand)} | {"frequency_hz": 125.0}
    solved = BoxSolved(
        fem_wall_impedances={Wall.X0: None, Wall.XL: 400.0, Wall.YL: (1.0 - 2.0j, complex(-0.0, 1e-320))},
        surfaces=WallSurfaceResponse((20.0, 1 / 3), {Wall.X0: (0.1, 0.2)}, notes), construction_notes=notes,
        t60={500.0: 0.3, 1000.0: -0.0}, f_s_hz=123.456,
        late_result=LateEnergyOrderResult(2, (LateEnergyOrderBand(20.0, (1.0, 5e-324), 0.5, 0.25),)),
        decay=_ReportLateDecay(LateDecayResult(60, (cast(Callable[..., LateDecayBand], LateDecayBand)(**band),)),
                               {63.0: _BandDecayUnavailable(None, "未達")}),
        furniture_rows=FurnitureRows({"sofa": (1.0, 2.0)}, {"sofa": ()}))
    return RoomPreparation("key", solved), replace(solved, furniture_rows=None)


def _saved(tmp_path: Path) -> Path:
    from aosr.physics.room_preparation import RoomPreparation
    from aosr.reporting.room_prep_store import save_room_preparation

    path = tmp_path / "room.roomprep"
    save_room_preparation(cast(RoomPreparation, small_preparation()[0]), path, physics_identity=PHYSICS)
    return path


def test_round_trip_keeps_types_order_and_bits(tmp_path: Path) -> None:
    from aosr.physics.room_preparation import BoxSolved, RoomPreparation
    from aosr.reporting.room_prep_store import load_room_preparation, save_room_preparation

    original = cast(RoomPreparation, small_preparation()[0])
    cases.assert_same(load_room_preparation(_saved(tmp_path), physics_identity=PHYSICS).solved, original.solved)
    bare = RoomPreparation("key", cast(BoxSolved, small_preparation()[1]))
    save_room_preparation(bare, tmp_path / "bare", physics_identity=PHYSICS)
    cases.assert_same(load_room_preparation(tmp_path / "bare", physics_identity=PHYSICS).solved, bare.solved)
    with pytest.raises(TypeError, match="沒有登記"):
        save_room_preparation(replace(bare, solved=cast(BoxSolved, {1, 2})), tmp_path / "bad", physics_identity=PHYSICS)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bare", "room.roomprep"]


def _flip(position: int) -> Callable[[bytes], bytes]:
    return lambda content: content[:position] + bytes([content[position] ^ 1]) + content[position + 1:]


def _header_edit(name: str, value: object) -> Callable[[bytes], bytes]:
    """改檔頭一格；``sha256`` 照舊，所以一定對不上。"""
    def edit(content: bytes) -> bytes:
        line, _, payload = content.partition(b"\n")
        return json.dumps(json.loads(line) | {name: value}, ensure_ascii=False).encode() + b"\n" + payload

    return edit


BROKEN: tuple[tuple[str, Callable[[bytes], bytes], str], ...] = (
    ("空檔", lambda _content: b"", "檔頭讀不懂"),
    ("檔頭壞掉", _flip(0), "檔頭讀不懂"),
    ("只剩檔頭", lambda content: content.partition(b"\n")[0], "檔頭讀不懂"),
    ("截掉尾巴", lambda content: content[:-40], "內容長度不對"),
    ("多出尾巴", lambda content: content + b"x", "內容長度不對"),
    ("內容翻一個位元", _flip(-200), "摘要不符"),
    ("檔頭的物理身分被改", _header_edit("physics_identity", OTHER_PHYSICS), "摘要不符"),
    ("檔頭的鑰匙被改", _header_edit("room_key", "other"), "摘要不符"),
    ("檔頭的格式被改", _header_edit("format", "aosr.room-prep.v0"), "摘要不符"),
)


@pytest.mark.parametrize(("damage", "message"), [row[1:] for row in BROKEN], ids=[row[0] for row in BROKEN])
def test_broken_file_is_refused_with_its_path(damage: Callable[[bytes], bytes], message: str, tmp_path: Path) -> None:
    from aosr.reporting.room_prep_store import RoomPrepFileError, load_room_preparation

    path = _saved(tmp_path)
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(RoomPrepFileError, match=message) as caught:
        load_room_preparation(path, physics_identity=PHYSICS)
    assert str(path) in str(caught.value)


def test_other_identity_format_and_missing_file_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.reporting import room_prep_store as store

    path = _saved(tmp_path)
    with pytest.raises(store.RoomPrepIdentityMismatch, match=OTHER_PHYSICS):
        store.load_room_preparation(path, physics_identity=OTHER_PHYSICS)
    with pytest.raises(store.RoomPrepFileError, match="讀不到"):
        store.load_room_preparation(tmp_path / "absent", physics_identity=PHYSICS)
    monkeypatch.setattr(store, "ROOM_PREP_FORMAT", "aosr.room-prep.v2")
    with pytest.raises(store.RoomPrepFileError, match="格式是"):
        store.load_room_preparation(path, physics_identity=PHYSICS)


def test_failed_save_leaves_old_file_and_no_temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _saved(tmp_path)
    before = path.read_bytes()

    def broken(_self: Path, _target: Path) -> Path:
        raise OSError("磁碟滿了")

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(OSError, match="磁碟滿了"):
        _saved(tmp_path)
    assert [item.name for item in tmp_path.iterdir()] == [path.name] and path.read_bytes() == before


@pytest.mark.parametrize("shared", [False, True], ids=["自己算", "先預備"])
def test_rigid_wall_is_refused_with_the_same_words(shared: bool) -> None:
    """非長方形房間遇到剛性牆：先預備與直接求解丟同一句。"""
    inputs = next(iter(documents(cases.scheme("plan-whole", 0)).values()))[1]
    assert inputs.plan is not None
    room = PlanRoom.of(inputs.plan, inputs.room_m)
    materials: dict[Wall, SurfaceMaterial] = {wall: ConstantImpedance(kind="constant_impedance", impedance_pa_s_m=900.0)
                                              for wall in Wall.all()}
    materials[Wall.Y0] = cast(SurfaceMaterial, None)
    with pytest.raises(ValueError, match="^非長方形房間還不收剛性牆：y0$"):
        if shared:
            three_lane_report_plan.prepare_plan_room(
                room=room, sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=materials, scattering_by_wall=None,
                reflection_order_k=2, low_frequency_axis=inputs.low_frequency_axis, corner_materials=None, furniture=None)
        else:
            solve_plan_reports(
                room=room, source_model=solver_inputs(inputs).source_model, sources={"s": inputs.source_m}, receivers={"r": inputs.receiver_m},
                sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=materials, scattering_by_wall=None, capability=None,
                reflection_order_k=2, low_frequency_axis=inputs.low_frequency_axis)


def _cli(tmp_path: Path, command: str, *extra: str) -> tuple[int, Path]:
    scheme, out = tmp_path / "scheme.json", tmp_path / "out"
    scheme.write_text(cases.scheme("box-whole", 0).model_dump_json(), encoding="utf-8")
    code = scheme_cli.main([command, str(scheme), "--out", str(out), "--capabilities", str(config_path("capabilities.toml")),
                            "--engine-commit", "0" * 40, *extra])
    return code, out


def test_cli_run_refuses_broken_and_foreign_preparation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """壞檔是一般錯誤（離開碼 1、講哪個檔）；別的物理身分走「程式改了」那個離開碼與標記；兩種都不寫結果。"""
    path = _saved(tmp_path)
    code, out = _cli(tmp_path, "run", "--search-id", "s", "--room-prep", str(path))
    error = capsys.readouterr().err
    assert code == scheme_cli.PROGRAM_CHANGED_EXIT and scheme_cli.PROGRAM_CHANGED_MARKER in error.splitlines()
    path.write_bytes(path.read_bytes()[:-1])
    code, out = _cli(tmp_path, "run", "--search-id", "s", "--room-prep", str(path))
    error = capsys.readouterr().err
    assert code == 1 and str(path) in error and scheme_cli.PROGRAM_CHANGED_MARKER not in error
    assert not out.exists()


def test_cli_room_prep_refuses_another_identity_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _cli(tmp_path, "room-prep", "--physics-identity", OTHER_PHYSICS)
    error = capsys.readouterr().err
    assert code == scheme_cli.PROGRAM_CHANGED_EXIT and scheme_cli.PROGRAM_CHANGED_MARKER in error.splitlines()
    assert not out.exists()


def test_cli_room_prep_writes_nothing_when_program_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    """算到一半程式或設定變了：照其他計算命令的離開碼與標記回報，不留檔。"""
    monkeypatch.setattr(physics_stage, "prepare_checked_room", lambda _documents: small_preparation()[0])
    code, out = _cli(tmp_path, "room-prep")
    assert code == 0 and out.is_file()
    out.unlink()
    values = iter(("calc-v1:" + "1" * 64, "calc-v1:" + "2" * 64))
    monkeypatch.setattr(scheme_cli, "calculation_fingerprint", lambda **_kwargs: next(values))
    code, out = _cli(tmp_path, "room-prep")
    assert code == scheme_cli.PROGRAM_CHANGED_EXIT and scheme_cli.PROGRAM_CHANGED_MARKER in capsys.readouterr().err.splitlines()
    assert not out.exists()
