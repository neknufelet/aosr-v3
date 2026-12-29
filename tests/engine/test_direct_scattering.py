"""搜尋打的分就是匯出方案的正式分數（#2216）：換上去的材料帶一個散射值、或沒帶散射，六類與總分都一樣，散射真的讓分數動。

房間是夾具那間自編 8×6×4 公尺房（``_direct_engine_cases.table_house``）；獨立答案是正式 numpy 管線，聲壓是手寫的。
正式管線第一次重評要逐一編譯約 660 個小算式，所以散射與實測牆分成三支考卷。
"""
from __future__ import annotations

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.scoring.six_category_jax import six_category_costs
from tests.engine import _direct_engine_cases as case


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.coarse_scoring():
        yield


@pytest.fixture(scope="module")
def house() -> case.TableHouse:
    return case.table_house()


@pytest.mark.parametrize("form", ("value", "none"))
def test_the_search_score_is_the_score_of_the_exported_scheme(house: case.TableHouse, form: str) -> None:
    """搜尋打的分等於把匯出方案用同一份聲壓交給正式 numpy 管線重評的分：六類各自在尺內、總分在加權和內；房裡同時有實測原牆、
    換上去的實測表與兩片零入射角的牆。逐頻帶散射的那一份在 ``test_direct_scattering_bands.py``。"""
    score = house.score(form)
    house.agrees(np.asarray(score.aux.categories[:6], dtype=np.float64), score.product_total, form)
    assert [bool(flag) for flag in score.aux.categories[6:12]] == [True] * 6


def test_the_scattering_of_the_material_moves_the_score(house: case.TableHouse) -> None:
    """散射從牆值換成 0.85，正式與搜尋兩邊的分數都真的動、動得一樣多：上面那一題不是兩邊都沒接上。"""
    carried, plain = (house.reference(form)[0] for form in ("value", "none"))
    assert np.any(np.abs(carried - plain) > case.six_rulers(plain)), (carried, plain)
    searched = [np.asarray(house.score(form).aux.categories[:6], dtype=np.float64) for form in ("value", "none")]
    np.testing.assert_allclose(searched[0] - searched[1], carried - plain, rtol=0.0, atol=2.0 * float(np.max(case.six_rulers(plain))))


@pytest.mark.parametrize("mode", ("baked", "fed"))
def test_the_six_categories_with_tables_match_the_formal_scores(house: case.TableHouse, mode: str) -> None:
    """房裡有兩張實測表時六類與總分對正式 numpy 管線：直解每一點用的那一份（常數當輸入餵進去），與把常數直接寫進程式的那一份都在尺內。"""
    if mode == "fed":
        score = house.score("none")
        categories, total = score.aux.categories, score.product_total
    else:
        scattering, mask = case.scoring_looks(house.scheme, house.six, house.designs())
        c, pressure = house.six._replace(scattering_by_patch=scattering), np.moveaxis(case.hand_pressure(house.six), 0, -1)
        categories = jax.jit(lambda fem, normal, early, paris: six_category_costs(c, fem, normal, early, paris, jnp.asarray(pressure), jnp.asarray(mask)))(
            *(jnp.asarray(route) for route in house.routes()))
        total = float(categories.product_total)
    house.agrees(np.asarray(categories[:6], dtype=np.float64), total, "none")
