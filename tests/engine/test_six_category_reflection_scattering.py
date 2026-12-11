"""反射類使用全房散射的有效性，兩種合分保留乾淨候選的逐位排名。"""
from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, LowFrequencyAxis
from aosr.physics import geometric_early_jax as early
from aosr.reporting.scheme import Scheme
from aosr.scoring import six_category_jax as six
from aosr.search import constraints, layout
from aosr.search.sampler import SamplerAdapter, SamplerSettings
from aosr.search.settings import SearchSettings
from tests.engine._search_store_cases import settings_document
from tests.engine._six_category_jax_cases import array_inputs, constants, scheme_case


def _candidates(room: str) -> Iterator[Scheme]:
    project = scheme_case(room)
    scene = project.scene.model_copy(update={'low_frequency_axis': LowFrequencyAxis.VERIFICATION})
    project = project.model_copy(update={'scene': scene})
    settings = SearchSettings.model_validate(settings_document() | {'purpose': project.purpose}).layout
    sampler = SamplerAdapter(layout.space_for(settings), SamplerSettings(seed=0, n_startup_trials=200))
    for proposal in sampler.ask_batch(200):
        params = layout.params_from_unit(proposal.params, settings, project=project)
        placement = layout.place(project, settings, params)
        if not constraints.check(project, settings, placement):
            yield layout.to_scheme(project, placement, f'{room}-trial-{proposal.trial_number:06d}')


def _cells(c: six.SixCategoryConstants, paths: np.ndarray) -> set[int]:
    active = c.bounce_mask & paths[:, None]
    return set((c.angle_offsets[c.bounce_patch[active]] + c.bounce_angle[active]).tolist())


def _outside_cell(c: six.SixCategoryConstants) -> int:
    inside = np.zeros_like(c.order, dtype=bool)
    offset = 0
    for pair in c.primary_pair_indices:
        start, end = c.path_offsets[pair:pair + 2]
        inside[start:end] = np.any(c.reflection_zone_mask[:, offset:offset + end - start], axis=0)
        offset += end - start
    first_pair = np.arange(len(c.order)) < c.path_offsets[1]
    return min(_cells(c, first_pair) - _cells(c, inside))


def _score_bits(result: six.SixCategoryArrays) -> tuple[str, str]:
    return float(result.product_total).hex(), float(result.objective_total).hex()


@pytest.mark.parametrize('bad_room_scattering', (False, True), ids=('outside-window', 'invalid-room'))
def test_reflection_validity_follows_room_scattering(bad_room_scattering: bool) -> None:
    with jax.enable_x64():
        scheme = next(_candidates('whole'))
        c = constants(scheme)
        fem, normal, oblique, paris, pressure, material = array_inputs(scheme, c)
        clean = six.six_category_costs(c, fem, normal, oblique, paris, pressure, material)
        frequency = int(np.flatnonzero(c.frequencies_hz == FEM_GEOMETRIC_CROSSOVER_CAP_HZ)[0])
        assert c.reflection_frequency_weights[frequency] > 0
        assert bool(clean.capped_by_upper_limit)
        assert bool(clean.reflections_valid)
        if bad_room_scattering:
            normal = normal.at[0, frequency].set(jnp.nan)
        oblique = oblique.at[frequency, _outside_cell(c)].set(jnp.nan)
        table = six.geometric_early_table(c)
        _, valid = early.room_scattering(table, normal, jnp.asarray(c.scattering_by_patch))
        assert bool(valid[frequency]) is (not bad_room_scattering)
        result = six.six_category_costs(c, fem, normal, oblique, paris, pressure, material)
        assert bool(result.reflections_valid) is (not bad_room_scattering)
        if bad_room_scattering:
            assert bool(jnp.isnan(result.reflections_cost))
            assert bool(jnp.isnan(result.product_total) & jnp.isnan(result.objective_total))
        else:
            assert bool(jnp.isfinite(result.product_total) & jnp.isfinite(result.objective_total))
            assert float(result.reflections_cost).hex() == float(clean.reflections_cost).hex()
            assert _score_bits(result) == _score_bits(clean)


@pytest.mark.parametrize('room', ('whole', 'no_extension'))
def test_clean_scores_and_ranks_match_previous_assembly(room: str, monkeypatch: pytest.MonkeyPatch) -> None:
    current, previous = [], []
    reflect = six._reflections
    with jax.enable_x64():
        for scheme in islice(_candidates(room), 3):
            c = constants(scheme)
            args = array_inputs(scheme, c)
            current.append(_score_bits(six.six_category_costs(c, *args)))
            # 重現主線用第一組聲源與座位的散射值組裝反射類。
            def legacy(
                c: six.SixCategoryConstants, rows: tuple[jax.Array, ...], _scattering: jax.Array,
            ) -> jax.Array:
                geo = early.solve_geometric_early(
                    six.geometric_early_table(c), rows, args[1], jnp.asarray(c.scattering_by_patch))
                return reflect(c, rows, geo.scattering[0, 0])

            with monkeypatch.context() as patch:
                patch.setattr(six, '_reflections', legacy)
                previous.append(_score_bits(six.six_category_costs(c, *args)))
    assert len(current) == 3
    current_scores = np.asarray([[float.fromhex(score) for score in pair] for pair in current])
    previous_scores = np.asarray([[float.fromhex(score) for score in pair] for pair in previous])
    assert np.isfinite(current_scores).all()
    assert current == previous
    np.testing.assert_array_equal(
        np.argsort(current_scores, axis=0, kind='stable'), np.argsort(previous_scores, axis=0, kind='stable'))
