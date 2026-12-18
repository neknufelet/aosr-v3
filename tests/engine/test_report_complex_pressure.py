"""#434：報表逐點保留有限元素與鏡像法的複數聲壓（實部／虛部分開）。

這一張考卷只咬「多存」與「舊報表照讀」：既有能量欄、分數與門檻都不動。
能量與聲壓的比對沿用既有同類量測的雙精度相對容差（``rel=1e-12``）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import report_output, three_lane_report
from aosr.physics.crossover import CrossoverWeights
from aosr.physics.geometric_lane import GeometricLaneResult, solve_geometric_early_lane
from aosr.physics.report_io import PointRow, ReportOutput
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from tests.engine._material_flow_cases import fixed_materials as _flow_materials
from tests.engine.test_report_output_contract import _output
from aosr.reporting.validation import furniture_gate


_PRESSURE_FIELDS = (
    "fem_pressure_real",
    "fem_pressure_imag",
    "geometric_pressure_real",
    "geometric_pressure_imag",
)
_OMNIDIRECTIONAL = SourceModelSpec(kind=SourceModelKind.OMNIDIRECTIONAL)


def test_old_report_without_pressure_fields_still_validates() -> None:
    """舊報表（沒有這四欄）照樣載得進新模型；四欄預設是空的，不是零。"""
    point = PointRow(
        frequency_hz=1000.0,
        fem_energy=1.0,
        direct_energy=1.0,
        reflected_energy=1.0,
        interference_energy=0.0,
        late_energy=1.0,
        scattering=0.2,
        geometric_energy=1.0,
        w_fem=0.5,
        w_geo=0.5,
        total_energy=1.0,
    )
    document = _output(points=(point,)).model_dump(mode="json")
    for name in _PRESSURE_FIELDS:
        document["points"][0].pop(name, None)

    parsed = ReportOutput.model_validate(document)

    assert parsed.points is not None
    for name in _PRESSURE_FIELDS:
        assert getattr(parsed.points[0], name) is None


def test_point_row_declares_the_four_pressure_components() -> None:
    """輸出契約的逐點列要有兩個複數（有限元素、幾何）各拆實部與虛部。"""
    assert set(_PRESSURE_FIELDS) <= set(PointRow.model_fields)


def test_stitch_carries_pressure_and_output_keeps_real_and_imag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """接合逐點時把兩路的複數聲壓帶進點列，輸出層再拆成四格。"""
    frequency = 100.0
    fem_pressure = complex(1.25, -0.5)
    geometric_pressure = complex(1.5, 0.5)
    geometric = GeometricLaneResult(
        source_model=_OMNIDIRECTIONAL,
        frequencies_hz=(frequency,),
        direct_energy=(1.0,),
        reflected_energy=(2.0,),
        interference_energy=(-0.5,),
        late_energy=(3.0,),
        scattering=(0.1,),
        geometric_energy=(5.5,),
        reflection_order_k=REFLECTION_ORDER_K,
        geometric_pressure=(geometric_pressure,),
    )
    weights = CrossoverWeights(
        w_fem=(0.4,), w_geo=(0.6,), capped_by_upper_limit=False
    )

    points = three_lane_report.stitch_energy_points(
        frequencies_hz=(frequency,),
        fem_energy_by_frequency={frequency: abs(fem_pressure) ** 2},
        geometric_lane=geometric,
        geometric_indices=(0,),
        weights=weights,
        fem_pressure_by_frequency={frequency: fem_pressure},
    )

    point = points[0]
    assert point.fem_pressure_real == fem_pressure.real
    assert point.fem_pressure_imag == fem_pressure.imag
    assert point.geometric_pressure_real == geometric_pressure.real
    assert point.geometric_pressure_imag == geometric_pressure.imag
    assert abs(complex(point.fem_pressure_real, point.fem_pressure_imag)) ** 2 == (
        pytest.approx(point.fem_energy, rel=1e-12)
    )
    assert abs(
        complex(point.geometric_pressure_real, point.geometric_pressure_imag)
    ) ** 2 == pytest.approx(
        point.direct_energy + point.reflected_energy + point.interference_energy,
        rel=1e-12,
    )

    row = report_output._point_rows(SimpleNamespace(points=points))[0]
    for name in _PRESSURE_FIELDS:
        assert getattr(row, name) == getattr(point, name)


def test_fem_solver_returns_pressure_that_squares_to_the_same_energy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """有限元素包裝不能只回能量：同一批複數聲壓要跟著回來，平方逐位等於能量。"""
    pressure = np.asarray([complex(0.5, -1.5), complex(-2.0, 4.0)], dtype=np.complex128)

    monkeypatch.setattr(
        three_lane_report, "generate_shoebox_mesh", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        three_lane_report,
        "solve_fem_helmholtz",
        lambda *args, **kwargs: pressure,
    )

    values = three_lane_report._solve_fem_energy(
        room=Room(4.0, 3.0, 2.5),
        source=Point(1.0, 1.0, 1.0),
        receiver=Point(2.0, 2.0, 1.2),
        wall_impedances={wall: 4.0 * 1.2 * 343.0 for wall in Wall.all()},
        frequencies_hz=(100.0, 125.0),
        density_kg_m3=1.2,
        sound_speed_m_s=343.0,
    )

    assert tuple(values) == tuple(float(abs(value) ** 2) for value in pressure)
    assert len(values.pressures) == len(pressure)
    for energy, original in zip(values, values.pressures, strict=True):
        assert abs(complex(original.real, original.imag)) ** 2 == pytest.approx(
            energy, rel=1e-12
        )


def test_geometric_early_lane_returns_total_pressure() -> None:
    """鏡像法早期路要交出直達＋反射的總壓力，模平方對得上三欄能量和。"""
    room = Room(4.5, 3.5, 2.6)
    impedance = 4.0 * 1.2 * 343.0
    frequencies = (100.0, 125.0)

    result = solve_geometric_early_lane(
        source_model=_OMNIDIRECTIONAL,
        room=room,
        source=Point(1.0, 1.0, 1.0),
        receiver=Point(2.0, 2.0, 1.2),
        sound_speed_m_s=343.0,
        rho_c_pa_s_per_m=1.2 * 343.0,
        frequencies_hz=frequencies,
        impedance_by_wall={wall.wall_name(): impedance for wall in Wall.all()},
    )

    assert len(result.geometric_pressure) == len(frequencies)
    for index, pressure in enumerate(result.geometric_pressure):
        early_energy = (
            result.direct_energy[index]
            + result.reflected_energy[index]
            + result.interference_energy[index]
        )
        assert abs(complex(pressure.real, pressure.imag)) ** 2 == pytest.approx(
            early_energy, rel=1e-12
        )


def test_box_report_points_carry_both_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    """正式長方體入口：每一點都有兩路複數聲壓，鏡像法壓力也對得上早期能量。"""
    room = Room(4.5, 3.5, 2.6)
    source = Point(1.0, 1.0, 1.0)
    receiver = Point(2.0, 2.0, 1.2)
    impedance = 4.0 * 1.2 * 343.0
    pressure = {
        frequency: complex(0.5 + frequency / 1000.0, -0.25)
        for frequency in (100.0, 125.0, 160.0)
    }

    def fake_fem(**kwargs: object) -> three_lane_report.FemEnergyValues:
        frequencies = kwargs["frequencies_hz"]
        assert isinstance(frequencies, tuple)
        values = tuple(
            pressure.get(
                float(frequency),
                complex(0.5 + float(frequency) / 1000.0, -0.25),
            )
            for frequency in frequencies
        )
        return three_lane_report.FemEnergyValues(
            tuple(float(abs(value) ** 2) for value in values), values
        )

    monkeypatch.setattr(three_lane_report, "_solve_fem_energy", fake_fem)
    report = three_lane_report.solve_three_lane_report(
        source_model=_OMNIDIRECTIONAL,
        room=room,
        source=source,
        receiver=receiver,
        sound_speed_m_s=343.0,
        density_kg_m3=1.2,
        impedance_by_wall={wall: impedance for wall in Wall.all()},
        materials_by_wall=_flow_materials(
            {wall: impedance for wall in Wall.all()}
        ),
    )

    assert report.points
    for point in report.points:
        if point.fem_energy is not None:
            assert point.fem_pressure_real is not None
            assert point.fem_pressure_imag is not None
            assert abs(
                complex(point.fem_pressure_real, point.fem_pressure_imag)
            ) ** 2 == pytest.approx(point.fem_energy, rel=1e-12)
        assert point.geometric_pressure_real is not None
        assert point.geometric_pressure_imag is not None
        assert abs(
            complex(point.geometric_pressure_real, point.geometric_pressure_imag)
        ) ** 2 == pytest.approx(
            point.direct_energy + point.reflected_energy + point.interference_energy,
            rel=1e-12,
        )


def test_injected_fem_energies_keep_pressure_for_the_report_path() -> None:
    """注入有限元素能量（聲壓場那一路）有相位時，報表入口不能把它正規化成純能量。"""
    from aosr.physics.three_lane_report_batch import _injected_energies

    values = {
        ("source", "receiver"): three_lane_report.FemEnergyValues(
            (2.5,), (complex(1.5, 0.5),)
        )
    }

    normalized = _injected_energies(
        values,
        {"source": Point(1.0, 1.0, 1.0)},
        {"receiver": Point(2.0, 2.0, 1.2)},
        1,
    )

    value = normalized[("source", "receiver")]
    assert isinstance(value, three_lane_report.FemEnergyValues)
    assert value.pressures == (complex(1.5, 0.5),)


def test_reused_fem_shards_keep_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    """--fem-parts 重用分片時，分片若有複數聲壓，報表入口要一起帶回來。"""
    from aosr.config import frequency_axis
    from aosr.reporting.fem_slices import energies_from_shards
    from tests.engine import _fem_shared_cases as cases
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine.test_fem_slices import FEM, IDENTITY, _shards, _table

    monkeypatch.setattr(frequency_axis, "FEM_LANE_FREQUENCIES_HZ", cases.FREQUENCIES)
    scheme = cases.small_scheme()
    shards = _shards((scheme,), 1)

    merged = energies_from_shards(
        shards,
        scheme=scheme,
        capabilities=_table(),
        furniture_gate=furniture_gate, directivity=DIRECTIVITY,
        physics_identity=IDENTITY,
        fem_identity=FEM,
    )

    for values in merged.values():
        assert isinstance(values, three_lane_report.FemEnergyValues)
        for energy, pressure in zip(values, values.pressures, strict=True):
            assert abs(complex(pressure.real, pressure.imag)) ** 2 == pytest.approx(
                energy, rel=1e-12
            )


def test_stitch_keeps_geometric_pressure_for_indexed_subset() -> None:
    """接合用索引取幾何軸子集或重排時，鏡像法複數聲壓必須依幾何索引對號保留。"""
    geometric = GeometricLaneResult(
        source_model=_OMNIDIRECTIONAL,
        frequencies_hz=(80.0, 100.0, 125.0),
        direct_energy=(1.0, 4.0, 9.0),
        reflected_energy=(2.0, 5.0, 8.0),
        interference_energy=(0.0, 1.0, 0.0),
        late_energy=(1.0, 1.0, 1.0),
        scattering=(0.1, 0.1, 0.1),
        geometric_energy=(4.0, 11.0, 18.0),
        reflection_order_k=REFLECTION_ORDER_K,
        geometric_pressure=(
            complex(1.0, -2.0),
            complex(3.0, 4.0),
            complex(-4.0, 1.0),
        ),
    )
    points = three_lane_report.stitch_energy_points(
        frequencies_hz=(125.0, 80.0),
        fem_energy_by_frequency={125.0: 2.0, 80.0: 3.0},
        geometric_lane=geometric,
        geometric_indices=(2, 0),
        weights=CrossoverWeights(
            w_fem=(0.25, 0.75), w_geo=(0.75, 0.25), capped_by_upper_limit=False
        ),
    )
    assert (points[0].geometric_pressure_real, points[0].geometric_pressure_imag) == (
        -4.0,
        1.0,
    )
    assert (points[1].geometric_pressure_real, points[1].geometric_pressure_imag) == (
        1.0,
        -2.0,
    )


def test_mixed_pressure_shards_rejected_without_silently_dropping_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """一片有選配聲壓、一片沒有時，合併必須明確拒絕，不准悄悄丟掉已有相位。"""
    from aosr.config import frequency_axis
    from aosr.reporting.fem_slices import FemShard, energies_from_shards
    from tests.engine import _fem_shared_cases as cases
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine.test_fem_slices import FEM, IDENTITY, _shards, _table

    monkeypatch.setattr(frequency_axis, "FEM_LANE_FREQUENCIES_HZ", cases.FREQUENCIES)
    scheme = cases.small_scheme()
    shards = _shards((scheme,), 2)
    stripped = shards[1].model_dump(mode="json")
    for pair in stripped["candidates"][scheme.scheme_id]["energies"]:
        pair.pop("pressure_real_hex", None)
        pair.pop("pressure_imag_hex", None)
    mixed = [shards[0], FemShard.model_validate(stripped)]

    with pytest.raises(ValueError, match="複數聲壓"):
        energies_from_shards(
            mixed,
            scheme=scheme,
            capabilities=_table(),
            furniture_gate=furniture_gate, directivity=DIRECTIVITY,
            physics_identity=IDENTITY,
            fem_identity=FEM,
        )


def test_cli_run_rejects_mixed_pressure_fem_parts_and_keeps_all_present_pressures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """正式 run --fem-parts：整組都有聲壓時完整帶入結果；混用缺聲壓分片時明確拒收且不寫檔。"""
    from aosr.reporting import scheme_cli
    from tests.engine import _fem_cli_cases as cli

    paths, common = cli.prepare(tmp_path, monkeypatch)
    outputs = cli.parts(tmp_path, paths, common)

    # 全組都省略選配聲壓欄（同身分）時照常重用能量、聲壓留 None
    omitted_out = tmp_path / "omitted-result.json"
    calls = cli.forbid_fem(monkeypatch)
    assert scheme_cli.main(cli.run_args(paths[0], common, omitted_out, outputs)) == 0
    assert calls == []
    omitted_point = json.loads(omitted_out.read_text(encoding="utf-8"))["pairs"][0]["report"]["points"][0]
    assert omitted_point["fem_pressure_real"] is None
    assert omitted_point["fem_pressure_imag"] is None
    capsys.readouterr()

    def add_pressures(path: Path) -> None:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        for candidate in envelope["shard"]["candidates"].values():
            for pair in candidate["energies"]:
                energies = [float.fromhex(h) for h in pair["energy_hex"]]
                pair["pressure_real_hex"] = [math.sqrt(e).hex() for e in energies]
                pair["pressure_imag_hex"] = [(0.0).hex() for _ in energies]
        path.write_text(json.dumps(envelope), encoding="utf-8")

    add_pressures(outputs[0])
    mixed_out = tmp_path / "mixed-result.json"
    code = scheme_cli.main(cli.run_args(paths[0], common, mixed_out, outputs))
    assert code != 0
    assert not mixed_out.exists()
    assert calls == []
    assert "複數聲壓" in capsys.readouterr().err

    for path in outputs[1:]:
        add_pressures(path)
    full_out = tmp_path / "full-result.json"
    assert scheme_cli.main(cli.run_args(paths[0], common, full_out, outputs)) == 0
    saved = json.loads(full_out.read_text(encoding="utf-8"))
    point0 = saved["pairs"][0]["report"]["points"][0]
    assert point0["fem_pressure_real"] is not None
    assert point0["fem_pressure_imag"] == 0.0
    assert abs(complex(point0["fem_pressure_real"], point0["fem_pressure_imag"])) ** 2 == (
        pytest.approx(point0["fem_energy"], rel=1e-12)
    )
