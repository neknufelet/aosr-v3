"""六類單精度審查考卷，量普通與保留構造的位元、分數和運算型別。"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import cast

import numpy as np
import pytest

from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._precision_contracts import contract_value
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine.test_six_category_gpu import _review_probe_env
from tests.engine.test_stage_one_objective_jax import _within_contract


@pytest.fixture(scope='module')
def reviewed(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, object]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('six-gpu-review')
        output = directory/'review.json'
        env = _review_probe_env(jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))
        with heavy_probe_slot():
            done = subprocess.run([sys.executable,'-m','tests.engine._six_category_gpu_review_probe',str(output)],
                cwd=directory,env=env,capture_output=True,text=True,timeout=900)
        assert done.returncode == 0,done.stdout+done.stderr
        return output.read_text(encoding='utf-8')
    return cast(dict[str,object],json.loads(shared_json(tmp_path_factory,worker_id,'six-gpu-review',produce)))


@pytest.mark.parametrize('case',('normal','kept'))
def test_single_total_has_no_extra_low_frequency_term_and_scores_hold(reviewed: dict[str,object],case: str) -> None:
    points = cast(list[dict[str,object]],cast(dict[str,object],reviewed[case])['points'])
    assert len(points) == 9
    assert all(point['same_total'] == [True,True] for point in points)
    for point in points:
        axes,cost = cast(list[float],point['low_axes']),cast(float,point['low_cost'])
        assert len(axes) == 3 and _within_contract(np.asarray([math.fsum(axes)]),np.asarray([cost]),
                                                   contract_value('stage_one_objective_jax_vs_python')),point
    assert all(point['scores_checked'] for point in points)
    assert all(point['forward_scores_checked'] for point in points)


@pytest.mark.parametrize('case',('normal','kept'))
def test_four_material_routes_have_no_double_arithmetic(reviewed: dict[str,object],case: str) -> None:
    assert cast(dict[str,object],reviewed[case])['wide_arithmetic'] == []


def test_kept_assembly_single_chain_matches_double_within_contract(reviewed: dict[str,object]) -> None:
    case = cast(dict[str,object],reviewed['kept'])
    assert case['kept_assembly'] is True
    points = cast(list[dict[str,object]],case['points'])
    for point in points:
        assert all(error <= contract_value('six_category_search_gpu_single_vs_cpu_double')
                   for error in cast(list[float],point['differences']))
        assert all(math.isfinite(value) for value in cast(list[float],point['low_components']))
