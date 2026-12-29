"""#2024 顯卡省記憶體：同材質固定面片與斜牆載入期合併、晚期衰減最大根與晚期能量穩態解／逐階轉移逐頻解加反傳重算、
自動分批照合併後份數。審查第 1 輪補：高吸音尾巴對正式 Python、份數相同組員不同的合併裝置常數拒收、分組序號與
``patches=`` 的型別防呆。

數字住冷行程雙精度探針 ``_gpu_memory_2024_probe``（合成斜牆分區房＋合成替身，不用真實房間）；
計算圖結構與分批公式直接在考卷行程看。容差只用登記簿的尺與既有梯度尺，不另立門檻。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.extend import core as jax_core

from aosr.geometry.shoebox import Room
from aosr.gradient import frequency_batch
from aosr.gradient.frequency_batch import automatic_frequency_batch, frequency_batch_for
from aosr.physics import late_decay_jax, late_energy_jax, late_family_jax
from aosr.physics.fem_reduced import ReducedModel
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._precision_contracts import contract_value
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json

type Record = dict[str, object]

# 2026-11-29 florian-coder 實測的 RTX 3060 JAX 預設記憶體池上限（同 test_frequency_batch_auto）。
RTX_3060_LIMIT = 9_367_830_528
# 34 片的大替身：階數、32 面片加 2 斜牆、188 頻點；合併後常駐份數。
LARGE_RANK, LARGE_PATCHES, LARGE_LAYERS, LARGE_FREQUENCIES = 3973, 32, 2, 188
MERGED = 18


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


def _floats(values: object) -> list[float]:
    return [float(value) for value in cast(list[float], values)]


# ---- 載入期合併 ----

def test_identical_fixed_patches_merge_and_others_stay_apart(measured: Record) -> None:
    """四片固定同材質併成一片；另一種固定材料、可調片、同材質但換樣板會換的片各自一片；兩面同材質斜牆併成一面。"""
    gpu = _section(measured, "gpu")
    assert gpu["groups"] == [["floor", "x0@a", "xL", "yL"], ["ceiling"], ["x0@b"], ["y0"]]
    assert gpu["fixed_groups"] == [[0, 1]]
    assert gpu["group_rows_bitwise"] is True


def test_different_slanted_walls_are_not_merged(measured: Record) -> None:
    split = _section(measured, "split")
    assert split["fixed_groups"] == [[0], [1]]
    assert split["groups"] == [["floor", "x0@a", "xL", "yL"], ["ceiling"], ["x0@b"], ["y0"]]


def test_device_holds_merged_operators_and_batch_counts_them(measured: Record) -> None:
    """顯卡常數只放合併後的份數（7 片＋2 斜牆 → 4＋1），自動分批收到的也是合併後的份數。"""
    gpu = _section(measured, "gpu")
    assert (gpu["patches"], gpu["fixed_layers"]) == (7, 2)
    assert (gpu["device_boundary"], gpu["device_fixed"], gpu["device_dtype"]) == (4, 1, "float32")
    assert gpu["batch_patches"] == gpu["matrix_count"] == 5


def test_merged_single_j_is_within_search_ruler_of_unmerged_double(measured: Record) -> None:
    """開跑精度閘門比的就是這一對：合併後的顯卡單精度鏈對沒合併的處理器雙精度。"""
    gpu = _section(measured, "gpu")
    ruler = contract_value("six_category_search_gpu_single_vs_cpu_double")
    assert abs(cast(float, gpu["single_value"]) - cast(float, gpu["double_value"])) <= ruler
    assert gpu["single_finite"] is True and gpu["double_finite"] is True
    assert len(_floats(gpu["single_gradient"])) == len(_floats(gpu["double_gradient"])) > 0


def test_merged_double_matches_unmerged_double(measured: Record) -> None:
    """合併只換了邊界項相加的次序：雙精度 J 在搜尋尺內、梯度在既有梯度尺內、替身聲壓在 JAX 對 numpy 的尺內。"""
    gpu = _section(measured, "gpu")
    assert abs(cast(float, gpu["merged_double_value"]) - cast(float, gpu["double_value"])) <= contract_value(
        "six_category_search_gpu_single_vs_cpu_double")
    assert gpu["merged_finite"] is True
    assert cast(float, gpu["merged_gradient_margin"]) <= 1.0
    assert cast(float, gpu["pressure_relative"]) <= contract_value("fem_reduced_jax_vs_numpy")


def test_template_candidates_share_merged_constants_and_refuse_changed_fixed_material(measured: Record) -> None:
    """換樣板候選（沒固定的同材質片換成構造）共用同一份合併常數；固定片材料被改了就拒收、不默默沿用。"""
    candidates = cast(Record, _section(measured, "gpu")["candidates"])
    assert candidates["shared"] is True and candidates["finite"] is True
    assert "不能沿用合併的替身常數" in cast(str, candidates["changed_refused"])


def test_bad_groupings_are_refused(measured: Record) -> None:
    rejections = cast(Record, _section(measured, "gpu")["rejections"])
    assert "不全是同一種固定材料" in cast(str, rejections["adjustable"])
    assert "不全是同一種固定材料" in cast(str, rejections["different"])
    assert "各恰好一次" in cast(str, rejections["missing"])
    assert "逐位相同" in cast(str, rejections["layers"])
    # 有分組卻交單獨一份裝置常數（不是 merged_device_constants 綁成的那一包）：不管份數合不合都拒收（審查第 1 輪）。
    assert "merged_device_constants" in cast(str, rejections["device"])


def _refused(case: object, kind: str = "ValueError") -> str:
    record = cast(Record, case)
    assert record["outcome"] == "refused" and record["type"] == kind, record
    return cast(str, record["message"])


def test_stale_merged_constants_with_same_count_but_different_members_are_refused(measured: Record) -> None:
    """審查第 1 輪擋項 2：兩份合法分組都是 5 片加 1 斜牆、組員不同；拿 A 合併的裝置常數配 B 的分組，舊程式只核份數就收下、
    J 靜默算錯。單獨一份常數、或 A 綁成的那一包配 B，都要拒收；B 自己綁的那一包照收，J 跟主機上照 B 相加的逐位相同。"""
    stale = _section(measured, "stale")
    assert stale["counts"] == [6, 6] and stale["good_finite"] is True
    assert "merged_device_constants" in _refused(stale["plain_same_count"])
    assert "組員" in _refused(stale["bound_other_grouping"])
    matching = cast(Record, stale["bound_matching"])
    assert matching["outcome"] == "accepted" and matching["value"] == stale["good_value"], matching


def test_merged_constants_from_another_surrogate_or_without_groups_are_refused(measured: Record) -> None:
    """別份替身（同形狀、矩陣不同）建的那一包，或交了合併包卻沒交分組，都不准用。"""
    stale = _section(measured, "stale")
    assert "替身" in _refused(stale["bound_other_surrogate"])
    assert "分組" in _refused(stale["bound_without_groups"])


def test_group_indices_must_be_plain_complete_ordered_integers(measured: Record) -> None:
    """兩條分組檢查共用同一套規則（審查第 1 輪防呆）：空組、重複、漏片、超界、錯序拒收（ValueError）；布林與非整數序號拒收
    （TypeError，0.9、1.2 不准被截成 0、1）；合法分組與 numpy 整數照收。"""
    indices = _section(measured, "indices")
    for name in ("valid", "numpy_int"):
        for path in ("check", "merge"):
            assert cast(Record, cast(Record, indices[name])[path])["outcome"] == "accepted", (name, path, indices[name])
    structure = ("empty_group", "duplicate", "missing", "out_of_range", "unordered_inside", "unordered_groups",
                 "layers_empty", "layers_unordered")
    types = ("bool", "float_whole", "float_truncated", "numpy_float", "layers_bool", "layers_float")
    for name in (*structure, *types):
        for path in ("check", "merge"):
            _refused(cast(Record, indices[name])[path], "TypeError" if name in types else "ValueError")


def test_processor_double_path_does_not_merge(measured: Record) -> None:
    """處理器雙精度那條（開跑精度閘門的參考也走它）不合併、自動分批照替身原數。"""
    cpu = _section(measured, "cpu")
    assert cpu["patch_groups"] == [True]
    assert cpu["batch_patches"] is None and cpu["merged_calls"] == 0
    assert cpu["finite"] is True
    assert cpu["value"] == _section(measured, "gpu")["double_value"]


def test_stored_surrogates_merge_at_load_without_rebuild(measured: Record) -> None:
    """現行格式（含斜牆）與第 1 版舊檔讀回後在載入期合併：檔案逐位不動，合併結果跟記憶體那份逐位相同。"""
    stored = _section(measured, "stored")
    assert stored["current_unchanged"] is True and stored["current_same"] is True
    assert stored["current_finite"] is True and stored["current_device_boundary"] == 4
    assert stored["current_value"] == _section(measured, "gpu")["single_value"]
    assert stored["legacy_unchanged"] is True
    assert stored["legacy_groups"] == [["floor", "ceiling", "y0", "yL"], ["x0"], ["xL"]]
    assert cast(float, stored["legacy_pressure_relative"]) <= contract_value("fem_reduced_jax_vs_numpy")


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


# ---- 自動分批照合併後份數 ----

class _FakeCard:
    """顯卡的替身：只回答平台名與 JAX 記憶體池上限（雲端沒有顯卡）。"""

    platform = "gpu"

    def memory_stats(self) -> dict[str, int]:
        return {"bytes_limit": RTX_3060_LIMIT}


def _large_model() -> ReducedModel:
    matrices = SimpleNamespace(stiffness=np.zeros((LARGE_RANK, LARGE_RANK)), boundary=np.zeros((LARGE_PATCHES, 1, 1)))
    return cast(ReducedModel, SimpleNamespace(matrices=matrices, frequencies_hz=np.zeros(LARGE_FREQUENCIES),
                                              fixed_layers=("back_left", "back_right")))


def _formula(patches: int) -> int | None:
    return automatic_frequency_batch(rank=LARGE_RANK, patches=patches, frequencies=LARGE_FREQUENCIES, complex_bytes=8,
                                     budget_bytes=int(frequency_batch.GPU_MEMORY_SHARE * RTX_3060_LIMIT),
                                     max_batch=frequency_batch.GPU_MAX_FREQUENCY_BATCH)


def test_large_surrogate_batch_uses_merged_operator_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """34 份（32 片＋2 斜牆）的大替身合併成 13～18 份：每批點數照合併後份數算、比沒合併多，常駐加每批仍在預算內。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    model = _large_model()
    unmerged = frequency_batch_for(None, model, single_precision=True)
    assert unmerged == _formula(LARGE_PATCHES + LARGE_LAYERS) == 3
    matrix = LARGE_RANK * LARGE_RANK * 8
    budget = int(frequency_batch.GPU_MEMORY_SHARE * RTX_3060_LIMIT)
    for merged in range(13, MERGED + 1):
        batch = frequency_batch_for(None, model, single_precision=True, patches=merged)
        assert batch == _formula(merged) and batch is not None and unmerged < batch <= frequency_batch.GPU_MAX_FREQUENCY_BATCH
        resident = (frequency_batch.MATRICES_PER_PATCH * merged + frequency_batch.FIXED_MATRICES) * matrix
        assert resident + frequency_batch.MATRICES_PER_FREQUENCY * batch * matrix <= budget
    assert frequency_batch_for(None, model, single_precision=True, patches=MERGED) == 11


def test_merged_operator_count_must_be_within_the_surrogate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    model = _large_model()
    for patches in (0, LARGE_PATCHES + LARGE_LAYERS + 1):
        with pytest.raises(ValueError, match="合併後的邊界算子份數"):
            frequency_batch_for(None, model, single_precision=True, patches=patches)
    assert frequency_batch_for(None, model, single_precision=True, patches=LARGE_PATCHES + LARGE_LAYERS) == 3
    assert frequency_batch_for(7, model, single_precision=True, patches=MERGED) == 7


def test_merged_operator_count_must_be_an_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    """``patches=`` 只收整數（審查第 1 輪防呆）：1.25、True、numpy 浮點不准默默照公式算出批量；手填批量也一樣先核型別。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    model = _large_model()
    for patches in (1.25, True, False, np.float64(MERGED), "18"):
        with pytest.raises(TypeError, match="整數"):
            frequency_batch_for(None, model, single_precision=True, patches=cast(int, patches))
        with pytest.raises(TypeError, match="整數"):
            frequency_batch_for(7, model, single_precision=True, patches=cast(int, patches))
    assert frequency_batch_for(None, model, single_precision=True, patches=cast(int, np.int64(MERGED))) == 11


# ---- 審查第 2 輪：NumPy 時間差不是整數、np.int32 份數不准在公式裡溢位 ----

DURATION = np.timedelta64(1, "ns")
"""NumPy 的時間差：型別階層掛在 ``np.signedinteger`` 底下，但它是時間長度、不是序號或份數（``operator.index`` 也拒收）。"""


def test_group_index_refuses_numpy_duration() -> None:
    """分組序號收到時間差要拒收，不准被 ``int()`` 轉成 1、當成第 1 片。"""
    from aosr.physics.fem_reduced_jax import checked_index_groups

    with pytest.raises(TypeError, match="整數"):
        checked_index_groups(cast(tuple[tuple[int, ...], ...], ((0, DURATION),)), 2, "test")


def test_requested_batch_refuses_numpy_duration_as_operator_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """手填批量時 ``patches=`` 收到時間差也要先拒收，不准直接回手填的批量。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    with pytest.raises(TypeError, match="整數"):
        frequency_batch_for(7, _large_model(), single_precision=True, patches=cast(int, DURATION))


def test_automatic_batch_refuses_numpy_duration_as_operator_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """自動批量時 ``patches=`` 收到時間差要拒收，不准照公式算出批量。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    with pytest.raises(TypeError, match="整數"):
        frequency_batch_for(None, _large_model(), single_precision=True, patches=cast(int, DURATION))


def test_numpy_int32_operator_count_is_counted_as_a_python_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    """合法的 ``np.int32`` 份數先轉成 Python 整數再代公式：大替身（3973 階、34 份、188 頻、RTX 3060 上限）合併成 18 份
    跟 Python 整數一樣回每批 11 點，不准在 階數²×份數 那一步溢位。"""
    monkeypatch.setattr(jax, "devices", lambda: [_FakeCard()])
    assert frequency_batch_for(None, _large_model(), single_precision=True, patches=cast(int, np.int32(MERGED))) == 11
