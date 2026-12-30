"""#2024／#2220 顯卡省記憶體：晚期衰減最大根與晚期能量穩態解／逐階轉移逐頻解加反傳重算、高吸音尾巴對正式 Python。

數字住冷行程雙精度探針 ``_gpu_memory_2024_probe``（合成幾何，不用真實房間）；計算圖結構直接在考卷行程看。
容差只用登記簿的尺與既有梯度尺，不另立門檻。舊替身的合併載入與分批題隨舊替身退場（#2216）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.extend import core as jax_core

from aosr.geometry.shoebox import Room
from aosr.physics import late_decay_jax, late_energy_jax, late_family_jax
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._precision_contracts import contract_value
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json

type Record = dict[str, object]


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Record:
    def produce() -> str:
        directory = tmp_path_factory.mktemp("gpu-memory-2024")
        output = directory / "measure.json"
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms="cpu", enable_x64=True, env=env)
        env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
        # 單跑最高約 4.3 GB（2026-12-20 本機量），跟其他吃好幾 GB 的探針一起排隊。
        with heavy_probe_slot():
            done = subprocess.run([sys.executable, "-m", "tests.engine._gpu_memory_2024_probe", str(output)],
                                  cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            return json.dumps({"probe_error": done.stdout + done.stderr})
        return output.read_text(encoding="utf-8")
    data = cast(Record, json.loads(shared_json(tmp_path_factory, worker_id, "gpu-memory-2024", produce)))
    assert "probe_error" not in data, data.get("probe_error")
    return data


def _section(measured: Record, name: str) -> Record:
    data = cast(Record, measured[name])
    assert "error" not in data, data["error"]
    return data


# ---- 晚期衰減逐頻最大根 ----

def _paths(expression: jax_core.ClosedJaxpr, primitive: str | None) -> list[tuple[tuple[int, ...], tuple[str, ...]]]:
    """計算圖（含子圖）裡每一個 ``primitive`` 運算的第一個輸入形狀與它外面包著的運算名（由外到內）；
    ``primitive`` 是 None 時改收每一個運算每一個輸出的形狀。"""
    found: list[tuple[tuple[int, ...], tuple[str, ...]]] = []
    pending: list[tuple[object, tuple[str, ...]]] = [(expression.jaxpr, ())]
    while pending:
        node, inside = pending.pop()
        if isinstance(node, jax_core.ClosedJaxpr):
            pending.append((node.jaxpr, inside))
        elif isinstance(node, jax_core.Jaxpr):
            for equation in node.eqns:
                if primitive is None:
                    found.extend((tuple(cast(ShapedArray, out.aval).shape), inside) for out in equation.outvars)
                elif equation.primitive.name == primitive:
                    found.append((tuple(cast(ShapedArray, equation.invars[0].aval).shape), inside))
                pending.extend((value, (*inside, equation.primitive.name)) for value in equation.params.values())
        elif isinstance(node, (tuple, list)):
            pending.extend((item, inside) for item in node)
    return found


def test_late_decay_roots_are_solved_one_frequency_at_a_time_with_recompute() -> None:
    """抓：最大根又一次吃整個頻率軸（頻點數×P×P 一起分解），或反傳把每頻的 P×P 特徵向量全留著。

    #2220 起最大根走批次 Lanczos，計算圖多了「頻點數×步數×步數」的小矩陣分解（步數上限 32，不隨格數長），反傳也不必靠重算
    才不存 P×P。所以不再規定每個 ``eigh`` 都長成 P×P、也不規定要有重算標記，改直接守原本要防的事：正算與反傳的計算圖裡，
    任何一個運算的輸出都不准是「多一維的 P×P」；整個 P×P 的 ``eigh`` 一次只解一頻、住在逐頻迴圈裡。
    格數挑 54，跟步數 32、頻點數 30 都不同，三種維度才分得開。"""
    geometry = late_decay_jax.late_decay_geometry(Room(4.5, 3.5, 2.6), 3, sound_speed_m_s=343.0)
    patches, frequencies = geometry.form_factors.shape[0], 30
    assert patches == 54
    alpha = jnp.full((patches, frequencies), 0.1)

    def total(values: jax.Array) -> jax.Array:
        return jnp.nansum(late_decay_jax.late_decay_arrays(geometry, values).t20_s)

    for expression in (jax.make_jaxpr(total)(alpha), jax.make_jaxpr(jax.grad(total))(alpha)):
        stacked = [found for found in _paths(expression, None) if len(found[0]) >= 3 and found[0].count(patches) >= 2]
        assert stacked == [], stacked
        whole = [(shape, inside) for shape, inside in _paths(expression, "eigh") if patches in shape]
        assert whole and all(shape == (patches, patches) and "scan" in inside for shape, inside in whole), whole


def test_late_decay_roots_match_all_at_once_values_and_gradients(measured: Record) -> None:
    """逐頻對一次全部（舊寫法）：一般、均勻吸音的立方房（多重特徵值）、擾動 1e-9 的近重根。"""
    late = _section(measured, "late")
    ruler = contract_value("late_decay_t20_jax_vs_numpy")
    for name in ("general", "uniform_cube", "near_repeated_top"):
        case = cast(Record, late[name])
        assert cast(float, case["value_relative"]) <= ruler, (name, case)
        assert cast(float, case["gradient_margin"]) <= 1.0, (name, case)
        assert case["finite"] is True, (name, case)


def test_late_decay_exactly_repeated_top_root_keeps_the_invariant_gradient(measured: Record) -> None:
    """最大根是重根時逐格梯度沒有唯一答案；兩塊相同子系統對應格相加的梯度唯一，新舊都要對得上單獨一塊。"""
    case = cast(Record, _section(measured, "late")["repeated_top"])
    ruler = contract_value("late_decay_t20_jax_vs_numpy")
    assert cast(float, case["value_relative"]) <= ruler and cast(float, case["single_value_relative"]) <= ruler
    assert cast(float, case["summed_margin"]) <= 1.0 and cast(float, case["single_margin"]) <= 1.0
    assert case["finite"] is True


def test_late_decay_t20_and_gradient_match_all_at_once(measured: Record) -> None:
    case = cast(Record, _section(measured, "late")["t20"])
    assert cast(int, case["old_traced"]) > 0
    assert case["valid_bands"] == 30 and case["same_valid"] is True and case["finite"] is True
    assert cast(float, case["value_relative"]) <= contract_value("late_decay_t20_jax_vs_numpy")
    assert cast(float, case["gradient_margin"]) <= 1.0


# ---- 晚期能量穩態解與逐階轉移逐頻 ----

RECOMPUTE = frozenset({"remat", "remat2", "checkpoint"})
STEP = 2
"""逐頻迴圈每步至多幾點：處理器上留兩點的批次維，跟一次疊起來那版走同一個批次乘法核心（審查第 1 輪，尾巴末位）。"""


def test_late_energy_systems_are_solved_one_frequency_at_a_time_with_recompute() -> None:
    """抓：晚期能量穩態解 (I−R_f)y=E 或逐階轉移 T_f 又一次疊成（頻點數×P×P），或反傳不重算、把每頻 LU 全留著。
    任何 P×P 的三維陣列至多兩份（每步兩點；反傳時不隨頻點變的 ``F[None]`` 廣播會被提到迴圈外，只有一份），
    不准出現頻點數那一維；LU 與 P×P 乘法都在逐頻迴圈裡、反傳重算。"""
    geometry = late_energy_jax.late_energy_geometry(Room(4.5, 3.5, 2.6), 2)
    patches = int(np.asarray(geometry.patch_areas).shape[0])
    frequencies = 30
    alpha = jnp.full((6, frequencies), 0.1)

    def per_step(shape: tuple[int, ...]) -> bool:
        return shape == (patches, patches) or (len(shape) == 3 and shape[1:] == (patches, patches) and shape[0] <= STEP)

    def energy(values: jax.Array) -> jax.Array:
        return jnp.sum(late_energy_jax.late_energy_arrays(geometry, values).late_reverberant_energy)

    def orders(values: jax.Array) -> jax.Array:
        result = late_family_jax.late_energy_by_order_arrays(geometry, values)
        return jnp.sum(result.energy_by_order) + jnp.sum(result.tail_energy)

    for function in (energy, orders):
        # 頻率軸擺哪裡都一樣佔記憶體，所以任意兩軸是 P 就收（審查第 1 輪缺陷 4：只看最後兩軸會漏掉 (P,P,頻點數)）。
        forward, backward = jax.make_jaxpr(function)(alpha), jax.make_jaxpr(jax.grad(function))(alpha)
        stacked = [(shape, inside) for expression in (forward, backward) for shape, inside in _paths(expression, None)
                   if len(shape) >= 3 and shape.count(patches) >= 2]
        assert all(per_step(shape) for shape, _ in stacked), (function.__name__, stacked)
        assert not any(frequencies in shape for shape, _ in stacked), (function.__name__, stacked)
        factorizations = _paths(backward, "lu")
        if function is orders:
            # #2220 起逐階與尾巴平常只乘 (P,F)，任何三維的 P×P 都不准有。證不出夠準的頻點才做 LU：一次一頻、住在逐頻迴圈裡，
            # 還要包在條件分支裡（平常一次都不跑）；它是線性解的內部，反傳不必靠重算就不存 LU，由上面「沒有三維 P×P」守住。
            assert stacked == [], stacked
            assert factorizations and all(shape == (patches, patches) and {"cond", "scan"} <= set(inside)
                                          for shape, inside in factorizations), factorizations
            continue
        assert factorizations and all(per_step(shape) for shape, _ in factorizations), factorizations
        assert any(RECOMPUTE & set(inside) for _, inside in factorizations), factorizations
        products = [inside for shape, inside in _paths(backward, "dot_general") if per_step(shape)]
        assert products and all("scan" in inside for inside in products), products
        assert any(RECOMPUTE & set(inside) for inside in products), products


def test_late_energy_per_frequency_matches_all_at_once(measured: Record) -> None:
    """逐頻對一次疊起來（舊寫法）：整面列與逐格吸音率兩種輸入，30 頻、7 頻（奇數，最後一步回頭重疊）與單一頻點，
    晚期能量照 ``late_energy_jax_vs_numpy``、逐階能量與尾巴照 ``late_family_jax_vs_python``，晚期能量、每一階、尾巴各自的梯度在既有梯度尺內。"""
    late = _section(measured, "late_energy")
    assert cast(int, late["old_traced"]) > 0
    energy_ruler, family_ruler = contract_value("late_energy_jax_vs_numpy"), contract_value("late_family_jax_vs_python")
    for name in ("walls", "patches", "walls_odd", "patches_odd", "walls_single"):
        case = cast(Record, late[name])
        relative = cast(dict[str, float], case["value_relative"])
        assert relative["raw"] <= energy_ruler and relative["late"] <= energy_ruler, (name, relative)
        assert max(relative["total"], relative["by_order"], relative["tail"]) <= family_ruler, (name, relative)
        margins = cast(dict[str, float], case["gradient_margin"])
        # 晚期能量一個、每一階各一個、尾巴一個，各自求梯度（同權重加總會抵消逐階分配的變化）。
        assert sorted(margins) == sorted(["energy_gradient", "order_1_gradient", "order_2_gradient", "order_3_gradient",
                                          "tail_gradient"]), margins
        assert all(margin <= 1.0 for margin in margins.values()), (name, case)
        assert case["finite"] is True


def test_high_absorption_tail_matches_python_within_the_family_ruler(measured: Record) -> None:
    """審查第 1 輪擋項 1 的兩個反例（24 格、K=3）：六面兩頻全 α=0.9999，與 rng(2028) 的 α≈0.948～0.970 三頻。
    照審查重現腳本比第一頻：總量與每一階對正式 ``solve_late_energy_by_order``，尾巴對直接解的真值（#2220：正式 Python 的尾巴
    也是相減來的，在這裡自己就差 4e-5），逐格守 ``late_family_jax_vs_python``，不放寬。"""
    high = _section(measured, "high_absorption")
    ruler = contract_value("late_family_jax_vs_python")
    for name in ("uniform_0.9999", "rng_2028"):
        case = cast(Record, cast(Record, high["cases"])[name])
        assert case["invalid"] is False, (name, case)
        error = case["current_error"]
        assert error is not None and cast(float, error) <= ruler, (name, case)


def test_high_absorption_sweep_has_no_regression_against_all_at_once(measured: Record) -> None:
    """110 個高吸音樣本全部都要守 2^-39：總量與每一階對正式 Python，尾巴對直接解的真值（#2220 起；以前只要求不比舊寫法退步，
    因為總量減前幾階的尾巴守不住）。舊寫法那一欄留著當對照：不能全過（不然這一題分不出兩種算法），也不能全壞（那是對照自己壞了）。"""
    high = _section(measured, "high_absorption")
    assert high["samples"] == 110 and cast(int, high["old_traced"]) > 0
    assert high["current_within"] == 110 and high["regressed"] == [], high["regressed"]
    assert 0 < cast(int, high["old_within"]) < 110


# ---- 審查第 2 輪：NumPy 時間差不是整數、np.int32 份數不准在公式裡溢位 ----

"""NumPy 的時間差：型別階層掛在 ``np.signedinteger`` 底下，但它是時間長度、不是序號或份數（``operator.index`` 也拒收）。"""
