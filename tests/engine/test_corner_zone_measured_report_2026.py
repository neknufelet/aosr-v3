"""#2026 R1 第 1 項：斜牆分區用實測表時，報表從真接縫一路組到輸出契約（審查 R1 反例 1）。

不替換任何接縫或註記函式：方案照 ``test_stage_two_plan_room._run`` 走完整條管線（只注入低頻能量，報表、接縫與構造註記
都真算），再讀回 JSON、照輸出結構描述的鍵規則核、用命令列那兩支印文字。四種方案：

* 單區實測：後左斜牆 a 區是實測表（100–1000 Hz），b 區固定阻抗；
* 兩區各用不同實測表：a 區 100–1000 Hz、b 區 200–2000 Hz，接縫與補值註記各歸各區；
* 側牆同名分區：左側牆 y0 也切 a、b 兩區且 a 區是另一張實測表，斜牆 a 與側牆 a 不冒名；
* 未分區舊格式（對照組）：整面斜牆實測表照舊報在角名下，命令列文字跟改動前（``74fff304d``）逐字相同。

材料求值走 JAX：同 ``test_plan_corner_measured`` 用 ``runtime.double_precision()`` 那一段開雙精度（不改全域）。
房間與材料都是考卷自己編的合成數字，不是客戶資料。
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable

import pytest

from aosr import runtime
from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.materials.construction_models import ConstructionNote
from aosr.physics import report_io, report_measured_text
from aosr.physics.report_measured import MeasuredSeam, SeamValues
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES, pair
from tests.engine._scheme_cache import shared_json
from tests.engine.test_measured_impedance import measured
from tests.engine.test_plan_corner_measured import _measured_corner_scheme
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run

WIDTH_M = math.hypot(BACK_CUT["along_end_m"], BACK_CUT["along_side_m"])
# 未分區舊格式在改動前（74fff304d）的命令列文字：在那一版實跑一次存下的輸出原文照錄（R1 修補報告附收據）。
WHOLE_NOTE_LINES = [
    "構造註記",
    "back_left：模型補值：實測表涵蓋 100–1000 Hz，表外以底構造計算；模型補值頻點 20–99.5 Hz、1000.5–11313.5 Hz"]
WHOLE_HEADER = ("back_left：實測表涵蓋 100–1000 Hz；100 Hz 以下與 1000 Hz 以上是模型補值（底構造）；實測段假設與角度無關；"
                "實測表只代表樣品在管子裡量到的結果，不代表現場安裝")


def _second_table() -> dict[str, object]:
    """另一張實測表：200–2000 Hz，數字跟 :func:`measured` 都不同。"""
    return measured() | {"points": [
        {"frequency_hz": 200.0, "real_pa_s_m": 600.0, "imag_pa_s_m": -50.0},
        {"frequency_hz": 2000.0, "real_pa_s_m": 1500.0, "imag_pa_s_m": 20.0}]}


def _constant(value: float) -> dict[str, object]:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def _zone(zone_id: str, u_m: tuple[float, float], height_m: float, material: dict[str, object]) -> dict[str, object]:
    return {"area": "rectangle", "id": zone_id, "u_m": list(u_m), "v_m": [0.0, height_m], "material": material}


def _corner_zoned(a: dict[str, object], b: dict[str, object], *, side: bool = False) -> Scheme:
    """後兩角都切、後左斜牆沿寬切 a（前牆那一端 0.4 m）、b 兩區；``side`` 時左側牆 y0 也切同名的 a、b。"""
    data = _scheme("wall-1").model_dump(mode="json")
    height = data["scene"]["room_m"]["Lz"]
    if side:
        walls = data["scene"].pop("impedance_pa_s_per_m_by_wall")
        zones: dict[str, list[dict[str, object]]] = {
            wall: [{"area": "whole_wall", "material": _constant(value)}] for wall, value in walls.items()}
        length = data["scene"]["room_m"]["Lx"]
        zones["y0"] = [_zone("a", (0.0, 3.0), height, _second_table()),
                       _zone("b", (3.0, length), height, _constant(walls["y0"]))]
        data["scene"]["surface_zones_by_wall"] = zones
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT).model_dump(mode="json")
    plan["corner_zones"] = {"back_left": [_zone("a", (0.0, 0.4), height, a), _zone("b", (0.4, WIDTH_M), height, b)]}
    data["scene"]["plan"] = plan
    return Scheme.model_validate(data)


SCHEMES = {
    "single": lambda: _corner_zoned(measured(), _constant(3600.0)),
    "two": lambda: _corner_zoned(measured(), _second_table()),
    "side": lambda: _corner_zoned(measured(), _constant(3600.0), side=True),
    "whole": _measured_corner_scheme,
}


@pytest.fixture(scope="module")
def result_for(
    tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> Callable[[str], SchemeResult]:
    """四個方案各自走完整條管線，同一次 pytest 跨平行工人共用、同一工人內保留反序列化結果。"""
    local_cache: dict[str, SchemeResult] = {}

    def load(case: str) -> SchemeResult:
        if case not in local_cache:
            def produce() -> str:
                with runtime.double_precision():
                    return _run(SCHEMES[case](), load_capabilities(config_path("capabilities.toml"))).model_dump_json()

            text = shared_json(tmp_path_factory, worker_id, f"corner-zone-measured-2026-{case}", produce)
            local_cache[case] = SchemeResult.model_validate_json(text)
        return local_cache[case]

    return load


def _cli(case: str, result_for: Callable[[str], SchemeResult]) -> tuple[list[str], list[str]]:
    """命令列那兩支（註記、實測段表頭）照報表存下的註記印；報表取第一對（各對的材料相同）。"""
    notes = result_for(case).pairs[0].report.construction_notes_by_wall or {}
    inputs = report_io.load_input_document(pair(SCHEMES[case]()), CAPABILITIES, DIRECTIVITY)
    with runtime.double_precision():
        heads = [section.split("\n")[0] for section in report_measured_text.measured_text(inputs, notes)]
        return report_measured_text.construction_note_lines(inputs, notes), heads


def _fill(case: str, key: str, result_for: Callable[[str], SchemeResult]) -> tuple[float, ...]:
    """報表存下的那一格模型補值頻點；也核每一對存的一樣、讀回 JSON 逐位相同。"""
    found = set()
    for item in result_for(case).pairs:
        report = item.report
        assert type(report).model_validate_json(report.model_dump_json()) == report
        notes = report.construction_notes_by_wall or {}
        found.add(next(note.frequencies_hz for note in notes[key] if note.code == "measured_table_model_fill"))
    assert len(found) == 1, found
    return found.pop()


def _seam_ends(
    case: str, result_for: Callable[[str], SchemeResult]
) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """每一對的整面接縫（名字 → 兩端的頻率與實測實部）；各對要一樣。"""
    seen = []
    for item in result_for(case).pairs:
        seams = item.report.measured_seams_by_wall or {}
        seen.append({name: ((low.frequency_hz, low.measured.real_pa_s_m), (high.frequency_hz, high.measured.real_pa_s_m))
                     for name, (low, high) in seams.items()})
    assert seen and all(row == seen[0] for row in seen), seen
    return seen[0]


def test_one_measured_corner_zone_reaches_the_output_contract(result_for: Callable[[str], SchemeResult]) -> None:
    """單區實測：組得出輸出契約、讀回逐位相同；接縫與補值註記都記在「back_left.a」，b 區（固定阻抗）沒有。"""
    assert _seam_ends("single", result_for) == {"back_left.a": ((100.0, 400.0), (1000.0, 800.0))}
    for item in result_for("single").pairs:
        assert set(item.report.construction_notes_by_wall or {}) == {"back_left.a"}
    fill = _fill("single", "back_left.a", result_for)
    assert fill and all(f < 100.0 or f > 1000.0 for f in fill)
    lines, heads = _cli("single", result_for)
    assert lines == ["構造註記", WHOLE_NOTE_LINES[1].replace("back_left：", "back_left.a：", 1)], lines
    assert heads[0] == WHOLE_HEADER.replace("back_left：", "back_left.a：", 1), heads
    assert heads[1] == "back_left.a 接縫報告（差＝底構造減實測）"
    assert not any("None" in line for line in [*lines, *heads])


def test_two_measured_corner_zones_keep_their_own_tables(result_for: Callable[[str], SchemeResult]) -> None:
    """兩區各用不同實測表：接縫、補值頻點與命令列文字都各歸各區，不併成一面斜牆。"""
    assert _seam_ends("two", result_for) == {"back_left.a": ((100.0, 400.0), (1000.0, 800.0)),
                                             "back_left.b": ((200.0, 600.0), (2000.0, 1500.0))}
    low, high = _fill("two", "back_left.a", result_for), _fill("two", "back_left.b", result_for)
    assert all(f < 100.0 or f > 1000.0 for f in low) and all(f < 200.0 or f > 2000.0 for f in high)
    assert low != high and any(100.0 < f < 200.0 for f in high)
    lines, heads = _cli("two", result_for)
    assert lines[0] == "構造註記" and len(lines) == 3, lines
    assert lines[1].startswith("back_left.a：模型補值：實測表涵蓋 100–1000 Hz，表外以底構造計算；模型補值頻點 "), lines
    assert lines[2].startswith("back_left.b：模型補值：實測表涵蓋 200–2000 Hz，表外以底構造計算；模型補值頻點 "), lines
    assert [head for head in heads if "實測表涵蓋" in head] == [
        WHOLE_HEADER.replace("back_left：", "back_left.a：", 1),
        "back_left.b：實測表涵蓋 200–2000 Hz；200 Hz 以下與 2000 Hz 以上是模型補值（底構造）；實測段假設與角度無關；"
        "實測表只代表樣品在管子裡量到的結果，不代表現場安裝"]
    assert not any("None" in line for line in [*lines, *heads])


def test_side_wall_zone_with_the_same_id_keeps_its_own_measured_table(
    result_for: Callable[[str], SchemeResult]
) -> None:
    """側牆 y0 的 a 區與斜牆的 a 區都是實測表、表不同：斜牆接縫在整面那一格的「back_left.a」，側牆的在逐區那一格；
    補值註記各記各的（側牆分區照舊併在外框牆名 y0 下）。直牆矩形分區走不到命令列文字（那一頁先擋），這裡不印。"""
    assert _seam_ends("side", result_for) == {"back_left.a": ((100.0, 400.0), (1000.0, 800.0))}
    for item in result_for("side").pairs:
        zoned = item.measured_seams_by_zone
        assert zoned is not None
        assert {wall: sorted(rows) for wall, rows in zoned.items()} == {"y0": ["a"]}
        low, high = zoned["y0"]["a"]
        assert (low.frequency_hz, high.frequency_hz) == (200.0, 2000.0)
        assert {"back_left.a", "y0"} <= set(item.report.construction_notes_by_wall or {})
    corner, wall = _fill("side", "back_left.a", result_for), _fill("side", "y0", result_for)
    assert all(f < 100.0 or f > 1000.0 for f in corner) and all(f < 200.0 or f > 2000.0 for f in wall)
    assert corner != wall


def test_unzoned_measured_corner_keeps_its_corner_name(result_for: Callable[[str], SchemeResult]) -> None:
    """未分區舊格式（對照組，改動前就綠）：整面斜牆的實測表照舊報在角名下，命令列文字跟改動前逐字相同。"""
    assert _seam_ends("whole", result_for) == {"back_left": ((100.0, 400.0), (1000.0, 800.0))}
    for item in result_for("whole").pairs:
        assert set(item.report.construction_notes_by_wall or {}) == {"back_left"}
    _fill("whole", "back_left", result_for)
    lines, heads = _cli("whole", result_for)
    assert lines == WHOLE_NOTE_LINES
    assert heads == [WHOLE_HEADER, "back_left 接縫報告（差＝底構造減實測）"]


def _accepts(rule: object, name: str) -> bool:
    """輸出結構描述 ``propertyNames`` 收不收這個鍵（只認這兩格用到的 enum、pattern 與 anyOf）。"""
    assert isinstance(rule, dict)
    if "anyOf" in rule:
        return any(_accepts(item, name) for item in rule["anyOf"])
    enum, pattern = rule.get("enum"), rule.get("pattern")
    # JSON 結構描述的正則照 ECMA：``$`` 只配字串結尾（Python 的 ``$`` 會放過結尾換行），所以換成 ``\Z`` 再比。
    text = None if pattern is None else re.sub(r"\$$", r"\\Z", str(pattern))
    return (enum is None or name in enum) and (text is None or re.search(text, name) is not None)


def _seams() -> tuple[MeasuredSeam, ...]:
    values = SeamValues(real_pa_s_m=400.0, imag_pa_s_m=-200.0, normal_absorption=0.5, random_absorption=0.4)
    return (MeasuredSeam(frequency_hz=100.0, measured=values, base_assembly=values),
            MeasuredSeam(frequency_hz=1000.0, measured=values, base_assembly=values))


_NAMES = (("y0", True), ("back_left", True), ("back_left.a", True), ("front_right.b-2_X", True),
          ("y0.a", False), ("back_left.a.b", False), ("back_left.@", False), ("back_left.", False),
          ("front.a", False), ("back_left.a\n", False))


def test_output_schema_names_corner_zone_layers_only() -> None:
    """輸出契約兩格的鍵：六面牆名、四個角名，加上「角名.區代號」（區代號同矩形分區的寫法）；外框牆名接區代號、
    兩層句點、非法字元、結尾換行都不收。結構描述與模型驗證器同一條規則，兩格也同一條。"""
    from tests.engine.test_report_output_contract import _output

    schema = report_io.ReportOutput.model_json_schema()["properties"]
    note = ConstructionNote(code="measured_table_model_fill", message="模型補值", frequencies_hz=(20.0,))
    for name, ok in _NAMES:
        for field in ("construction_notes_by_wall", "measured_seams_by_wall"):
            assert _accepts(schema[field]["propertyNames"], name) is ok, (field, name)
        notes: dict[str, tuple[ConstructionNote, ...]] = {name: (note,)}
        seams: dict[str, tuple[MeasuredSeam, ...]] = {name: _seams()}
        if ok:
            assert _output(construction_notes_by_wall=notes).construction_notes_by_wall == notes
            assert _output(measured_seams_by_wall=seams).measured_seams_by_wall == seams
            continue
        with pytest.raises(ValueError):
            _output(construction_notes_by_wall=notes)
        with pytest.raises(ValueError):
            _output(measured_seams_by_wall=seams)
