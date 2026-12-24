"""梯度帳本列的分數恆等式核對（#561 壬一、#2142）：兩本帳本（庚二、換樣板）的考卷共用。"""
from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache

import numpy as np

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.material_gradient_ledger import SCORE_IDENTITY_ULPS, MaterialGradientRow
from aosr.gradient.template_ledger import TemplateRow
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings, gradient_objective_settings

PURPOSE = "dedicated_two_channel_listening_room"


@cache
def registry_objective() -> GradientObjectiveSettings:
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), PURPOSE)


def assert_rows_split_scores(rows: Sequence[MaterialGradientRow | TemplateRow]) -> None:
    """每一列：是這一版（低頻三軸＋六類）、低頻那一格＝低頻那一類的代價、值＝六類照類權重加總，
    搜尋總分與正式總分同一個數（容差是帳本讀回驗證器同一把 ``SCORE_IDENTITY_ULPS`` 個末位）；低頻那一格可以單獨排序。
    三軸照權重相加等於低頻那一格，要標頭的權重才算得出，由讀回驗證器守（``test_gradient_objective_jax`` 的植錯題）。"""
    from tests.engine._six_search_helpers import weights

    def close(actual: float, expected: float) -> bool:
        return abs(actual - expected) <= SCORE_IDENTITY_ULPS * float(np.spacing(max(abs(actual), abs(expected))))
    assert rows
    screening = []
    for row in rows:
        assert not row.is_legacy(), row.step
        value, low, raw = row.scores()
        components = tuple(float(item) for item in raw if item is not None)
        assert len(raw) == len(components) == 11, row.step
        assert all(map(math.isfinite, components[:3])) and close(low, components[8]), (row.step, low, components)
        assert close(value, float(np.sum(np.asarray(weights()) * np.asarray(components[3:9])))), (row.step, value, components)
        assert value == components[9] == components[10] and math.isfinite(low), row.step
        screening.append(low)
    order = sorted(range(len(screening)), key=lambda index: (screening[index], index))
    assert sorted(screening) == [screening[index] for index in order]
