"""換材料散射考卷，使用矩形分區幾何。"""
from __future__ import annotations

import pytest

from tests.engine._fixed_scattering_cases import (
    REPLACEMENT_KINDS,
    WALL_VALUES,
    assert_replacement_scattering,
    replacements as replacements,
)


@pytest.mark.parametrize('layout', ('rectangle',), scope='module')
@pytest.mark.parametrize('kind', REPLACEMENT_KINDS)
@pytest.mark.parametrize('wall_value', WALL_VALUES)
def test_replacement_scattering_agrees_in_search_endpoint_export_and_result_page(
        replacements: dict[str, dict[str, object]], layout: str, kind: str, wall_value: float | None) -> None:
    assert_replacement_scattering(replacements, layout, kind, wall_value)
