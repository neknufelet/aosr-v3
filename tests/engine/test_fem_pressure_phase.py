"""以原始有限元素聲壓核對單次求解、批次分片與逐點報表。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.physics import fem_batch, three_lane_report
from aosr.reporting import fem_slices, scheme_cli
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine import _fem_cli_cases as cli
from tests.engine import _fem_shared_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_fem_slices import _table
from tests.engine.test_three_lane_reports_batch import (
    DENSITY,
    FEM_RECEIVERS,
    FEM_ROOM,
    FEM_SOURCES,
    SOUND_SPEED,
    WALLS,
)
from aosr.reporting.validation import furniture_gate


def test_single_fem_solve_preserves_original_pressure_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_pressure = np.asarray([complex(0.5, -1.5), complex(-2.0, 4.0)])
    monkeypatch.setattr(three_lane_report, "generate_shoebox_mesh", lambda *args, **kwargs: None)
    monkeypatch.setattr(three_lane_report, "solve_fem_helmholtz", lambda *args, **kwargs: raw_pressure.copy())

    result = three_lane_report._solve_fem_energy(
        room=FEM_ROOM,
        source=FEM_SOURCES["left"],
        receiver=FEM_RECEIVERS["front"],
        wall_impedances=WALLS,
        frequencies_hz=cases.FREQUENCIES[: len(raw_pressure)],
        density_kg_m3=DENSITY,
        sound_speed_m_s=SOUND_SPEED,
    )

    assert tuple(value.real for value in result.pressures) == tuple(raw_pressure.real)
    assert tuple(value.imag for value in result.pressures) == tuple(raw_pressure.imag)


@pytest.fixture
def batch_pressure() -> dict[tuple[str, str, str], tuple[complex, ...]]:
    """各候選、聲源、座位和頻率可區分，每點虛部都非零。"""
    return {
        (candidate, source, receiver): tuple(
            complex(frequency + candidate_index, sign * (frequency + receiver_index) / 2)
            for frequency in cases.FREQUENCIES
        )
        for candidate_index, candidate in enumerate(("trial", "other"))
        for source, sign in (("left", -1), ("right", 1))
        for receiver_index, receiver in enumerate(FEM_RECEIVERS)
    }


@pytest.fixture
def saved_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_pressure: dict[tuple[str, str, str], tuple[complex, ...]],
) -> tuple[list[Path], list[str], list[Path]]:
    paths, common = cli.prepare(tmp_path, monkeypatch)

    def solve_raw(
        *args: object,
        pairs: Sequence[tuple[tuple[str, str], tuple[str, str]]],
        frequencies_hz: Sequence[float],
        frequency_indices: Sequence[int],
        **kwargs: object,
    ) -> dict[tuple[tuple[str, str], tuple[str, str]], NDArray[np.complex128]]:
        assert tuple(frequencies_hz) == cases.FREQUENCIES
        return {
            (source, receiver): np.asarray(
                [batch_pressure[source[0], source[1], receiver[1]][index] for index in frequency_indices]
            )
            for source, receiver in pairs
        }

    monkeypatch.setattr(fem_slices, "solve_fem_energies_many", fem_batch.solve_fem_energies_many)
    monkeypatch.setattr(fem_batch, "generate_shoebox_mesh", lambda *args, **kwargs: None)
    monkeypatch.setattr(fem_batch, "assemble_p2_operators", lambda mesh: None)
    monkeypatch.setattr(fem_batch, "point_source_load", lambda operators, point: None)
    monkeypatch.setattr(fem_batch, "solve_frequency_responses_many", solve_raw)
    return paths, common, cli.parts(tmp_path, paths, common)


def test_fem_batch_shards_store_and_restore_original_pressure_components(
    saved_parts: tuple[list[Path], list[str], list[Path]],
    batch_pressure: dict[tuple[str, str, str], tuple[complex, ...]],
) -> None:
    paths, _, outputs = saved_parts
    shards = scheme_cli._read_fem_parts(outputs[::-1])
    for shard in shards:
        for candidate, rows in shard.candidates.items():
            for pair in rows.energies:
                raw = batch_pressure[candidate, pair.speaker_id, pair.receiver_id]
                assert pair.pressure_real_hex == tuple(raw[index].real.hex() for index in shard.indices)
                assert pair.pressure_imag_hex == tuple(raw[index].imag.hex() for index in shard.indices)

    for path in paths:
        scheme = Scheme.model_validate_json(path.read_text(encoding="utf-8"))
        merged = fem_slices.energies_from_shards(
            shards,
            scheme=scheme,
            capabilities=_table(),
            furniture_gate=furniture_gate, directivity=DIRECTIVITY,
            physics_identity=shards[0].physics_identity,
            fem_identity=shards[0].fem_identity,
        )
        expected = {
            (source, receiver): raw
            for (candidate, source, receiver), raw in batch_pressure.items()
            if candidate == scheme.scheme_id
        }
        assert set(merged) == set(expected)
        for pair_key, values in merged.items():
            assert isinstance(values, fem_batch.FemEnergyValues)
            raw = expected[pair_key]
            assert tuple(value.real for value in values.pressures) == tuple(value.real for value in raw)
            assert tuple(value.imag for value in values.pressures) == tuple(value.imag for value in raw)


def test_report_from_fem_parts_saves_original_pressure_components(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved_parts: tuple[list[Path], list[str], list[Path]],
    batch_pressure: dict[tuple[str, str, str], tuple[complex, ...]],
) -> None:
    paths, common, outputs = saved_parts
    calls = cli.forbid_fem(monkeypatch)
    report_path = tmp_path / "result.json"
    assert scheme_cli.main(cli.run_args(paths[0], common, report_path, outputs[::-1])) == 0
    assert calls == []

    result = SchemeResult.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert {(pair.speaker_id, pair.receiver_id) for pair in result.pairs} == {
        (source, receiver) for candidate, source, receiver in batch_pressure if candidate == "trial"
    }
    for pair in result.pairs:
        raw = batch_pressure["trial", pair.speaker_id, pair.receiver_id]
        assert pair.report.points is not None
        fem_points = tuple(point for point in pair.report.points if point.fem_energy is not None)
        assert tuple(point.frequency_hz for point in fem_points) == cases.FREQUENCIES
        assert tuple(point.fem_pressure_real for point in fem_points) == tuple(value.real for value in raw)
        assert tuple(point.fem_pressure_imag for point in fem_points) == tuple(value.imag for value in raw)
