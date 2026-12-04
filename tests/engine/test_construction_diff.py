"""可微構造入口（#561）：基準值逐位等於既有入口、梯度對中央差分、jit／vmap、單精度路。

算數全在隔離的雙精度子行程（同 test_construction 的開法），父考卷只讀它寫在 tmp 的結果。
梯度與 jit 的尺沿用傳遞矩陣移植考卷那幾把（從那支考卷 import，不另寫數字）：
梯度比無量綱 p·dL/dp，jit 對直接呼叫比阻抗的相對與絕對兩項；vmap 對逐組呼叫要逐位相同。
單精度只判型別、有限、不報錯；跟雙精度差多少沒有登記尺，量到的數字寫在施工報告。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import TypeAdapter

from aosr.config.construction_presets import load_construction_presets
from aosr.config.paths import config_path
from aosr.materials.construction_models import AirLayer, Assembly, PorousLayer, SurfaceMaterial
from aosr.runtime import child_process_env, configure_jax
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL, IMPEDANCE_ABS, REFERENCE_REL
from tests.engine.test_wall_surfaces import _CPU_PIN_VARS


PROBE = Path(__file__).with_name("_construction_diff_probe.py")
# 預設以外一起考的構造：#1171 黏住鋼板的背襯（骨架壓縮模數與損耗兩格）沒有預設，從這裡交給子行程。
EXTRA = {"test_bonded_vpr": BONDED_VPR}
Bits = dict[str, object]


def _run(mode: str, directory: Path) -> dict[str, object]:
    env = child_process_env(threads=1).copy()
    env.update({name: os.environ[name] for name in _CPU_PIN_VARS if name in os.environ})
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(directory)
    output, extra = directory / f"{mode}.json", directory / f"{mode}-extra.json"
    extra.write_text(json.dumps(EXTRA))
    process = subprocess.run([sys.executable, str(PROBE), mode, str(output), str(extra)], cwd=directory, env=env,
                             capture_output=True, text=True, timeout=600)
    assert process.returncode == 0, process.stdout + process.stderr
    result = cast(dict[str, object], json.loads(output.read_text()))
    assert result["dtype"] == "float64"
    return cast(dict[str, object], result["rows"])


def _presets() -> dict[str, Assembly]:
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    materials = {preset.id: adapter.validate_python(preset.material)
                 for preset in load_construction_presets(config_path("construction_presets.toml"))}
    materials.update({name: adapter.validate_python(document) for name, document in EXTRA.items()})
    assert all(isinstance(material, Assembly) for material in materials.values())
    return cast(dict[str, Assembly], materials)


def _decode(bits: object) -> np.ndarray:
    row = cast(dict[str, list[str]], bits)
    real = np.asarray([float.fromhex(value) for value in row["real"]])
    imag = np.asarray([float.fromhex(value) for value in row["imag"]])
    return real + 1j * imag


@pytest.fixture(scope="module")
def identity(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    return cast(dict[str, dict[str, object]], _run("identity", tmp_path_factory.mktemp("construction-diff")))


def test_baseline_equals_existing_entries_bit_for_bit(identity: dict[str, dict[str, object]]) -> None:
    """每一筆預設在樣板基準值上，垂直與 Paris 角度格都逐位等於 surface_impedance／surface_impedance_at_angles。"""
    assert set(identity) == set(_presets())
    for name, row in identity.items():
        for key in ("normal", "angles"):
            ours, existing = cast(dict[str, object], row[key]), cast(dict[str, object], row[f"{key}_existing"])
            assert ours["dtype"] == existing["dtype"] == "complex128", (name, key)
            assert ours["shape"] == existing["shape"], (name, key)
            np.testing.assert_array_equal(_decode(ours), _decode(existing), err_msg=f"{name}:{key}")


def test_template_exposes_porous_and_cavity_variables(identity: dict[str, dict[str, object]]) -> None:
    """多孔層的厚度與流阻、空腔厚度一定是變數；層號從房間側的一起算。"""
    for name, material in _presets().items():
        names = set(cast(list[str], identity[name]["variables"]))
        for index, layer in enumerate(material.layers, start=1):
            if isinstance(layer, PorousLayer):
                assert {f"layer{index}.thickness_m", f"layer{index}.flow_resistivity_pa_s_m2"} <= names, name
            if isinstance(layer, AirLayer):
                assert f"layer{index}.thickness_m" in names, name


def test_bonded_backing_exposes_frame_variables(identity: dict[str, dict[str, object]]) -> None:
    """#1171 黏住鋼板的背襯：骨架壓縮模數與損耗也是變數（板重、背襯厚度本來就是）。"""
    names = set(cast(list[str], identity["test_bonded_vpr"]["variables"]))
    assert {"layer1.surface_mass_kg_m2", "layer2.thickness_m", "layer2.frame_compression_modulus_pa", "layer2.frame_loss_factor"} <= names


def test_gradients_match_central_difference(tmp_path: Path, identity: dict[str, dict[str, object]]) -> None:
    """每筆預設的每個變數、垂直與 60 度、80 與 1000 Hz：jit(grad) 對中央差分，斷線或抓錯欄位必須紅。

    兩邊同為零也會過容差，所以另守：每個變數至少一個探點自動微分與中央差分都非零。
    「非零」取絕對值大於 GRADIENT_ABS：那是同一把尺給近零導數的絕對項，小於它的量在這把尺下跟零分不開；
    不另立新數字。參數沒接進公式時兩邊都是精確的零，一定落在它底下。
    """
    rows = cast(list[dict[str, object]], _run("gradients", tmp_path))
    assert {cast(str, row["preset"]) for row in rows} == set(_presets())
    nonzero: dict[str, set[str]] = {name: set() for name in identity}
    for row in rows:
        automatic, central = float(cast(float, row["automatic_scaled"])), float(cast(float, row["central_scaled"]))
        assert np.isfinite(automatic) and np.isfinite(central), row
        np.testing.assert_allclose(automatic, central, rtol=GRADIENT_REL, atol=GRADIENT_ABS, err_msg=str(row))
        if abs(automatic) > GRADIENT_ABS and abs(central) > GRADIENT_ABS:
            nonzero[cast(str, row["preset"])].add(cast(str, row["variable"]))
    for name, row in identity.items():
        variables = set(cast(list[str], row["variables"]))
        assert {cast(str, r["variable"]) for r in rows if r["preset"] == name} == variables, name
        assert nonzero[name] == variables, (name, sorted(variables - nonzero[name]))


def test_single_parameter_perturbation_matches_rebuilt_existing_entry(
        tmp_path: Path, identity: dict[str, dict[str, object]]) -> None:
    """每個變數單獨乘 1.01：可微入口對「那一層那一格直接改成同一個值、重新驗證、走既有入口」逐位相同，
    而且阻抗真的變了。換錯層、換錯欄位、參數被忽略都會紅。"""
    rows = cast(dict[str, dict[str, dict[str, object]]], _run("perturb", tmp_path))
    assert set(rows) == set(identity)
    for name, row in rows.items():
        assert set(row) == set(cast(list[str], identity[name]["variables"])), name
        for variable, values in row.items():
            assert values["changed"] is True, (name, variable)
            for key in ("normal", "angles"):
                ours, existing = cast(dict[str, object], values[key]), cast(dict[str, object], values[f"{key}_existing"])
                assert ours["dtype"] == existing["dtype"] == "complex128", (name, variable, key)
                assert ours["shape"] == existing["shape"], (name, variable, key)
                np.testing.assert_array_equal(_decode(ours), _decode(existing), err_msg=f"{name}:{variable}:{key}")


def test_jit_and_vmap_preserve_direct_results(tmp_path: Path) -> None:
    """vmap 對逐組直接呼叫逐位相同；jit 有編譯器合併運算的捨入，用傳遞矩陣移植考卷 jit 那把尺。"""
    rows = cast(dict[str, dict[str, dict[str, Bits]]], _run("transforms", tmp_path))
    assert set(rows) == set(_presets())
    for name, row in rows.items():
        for key, values in row.items():
            assert values["vmap"]["dtype"] == values["pointwise"]["dtype"] == "complex128"
            np.testing.assert_array_equal(_decode(values["vmap"]), _decode(values["pointwise"]), err_msg=f"{name}:{key}:vmap")
            jit, direct = _decode(values["jit"]), _decode(values["direct"])
            for part in (np.real, np.imag):
                np.testing.assert_allclose(part(jit), part(direct), rtol=REFERENCE_REL, atol=IMPEDANCE_ABS, err_msg=f"{name}:{key}:jit")


def test_single_precision_inputs_stay_single(tmp_path: Path) -> None:
    """float32 參數、頻率、角度進去：阻抗是 complex64、有限、梯度是 float32 且有限；不判跟雙精度差多少。"""
    rows = cast(dict[str, dict[str, object]], _run("single", tmp_path))
    assert set(rows) == set(_presets())
    for name, row in rows.items():
        for key in ("normal", "angles"):
            value = cast(dict[str, object], row[key])
            assert value["dtype"] == "complex64" and value["finite"] is True, (name, key, value)
        assert row["gradient_dtypes"] == ["float32"] and row["gradient_finite"] is True, (name, row)


def test_template_and_evaluation_reject_wrong_inputs(tmp_path: Path) -> None:
    """建樣板照舊被既有檢查擋；固定阻抗不收；變數名、參數鍵、批次值錯了說清楚；只放一個變數時基準上逐位不變。"""
    rows = _run("rejections", tmp_path)
    assert "超出手動試算範圍" in cast(str, rows["existing_check"])
    assert "只收多層構造" in cast(str, rows["constant"])
    assert "layer9.thickness_m" in cast(str, rows["unknown_variable"])
    assert "參數鍵要剛好是" in cast(str, rows["missing_key"])
    assert "參數鍵要剛好是" in cast(str, rows["extra_key"])
    assert "零維陣列" in cast(str, rows["batched_value"])
    assert rows["subset_names"] == [rows["first"]]
    assert rows["subset_bitwise"] is True


def test_single_precision_search_hits_measured_row_like_the_double_entry(tmp_path: Path) -> None:
    """g3 2-19：實測表第一列正好是產品頻率軸上的頻率（單精度存不下），第二列只高 0.00003 Hz（阻抗 1000、2000，考卷自編）。
    雙精度既有入口在那一點命中第一列、回表值 1000；單精度搜尋舊寫法只認單精度存得下的表列，命中被丟掉、改走內插，
    回約 1845。兩條搜尋鏈（梯度搜尋、六類的有限元素軸、報表軸、無規入射的聯集軸）在 x0（貼在這張表原牆上）與
    x1（頂層保留這張表）、直接與 jit，整條軸都要等於既有入口照單精度的尺（尺從貼牆考卷 import，不另寫數字）。"""
    from tests.engine.test_mounted_on_wall import SINGLE_REL

    rows = cast(dict[str, dict[str, Bits]], _run("table_hits", tmp_path))
    existing = rows["existing"]
    np.testing.assert_array_equal(_decode(existing["x1"])[2], 1000.)
    for mode in ("eager", "jit"):
        for key, values in rows[mode].items():
            wall = key.rsplit("_", 1)[1]
            expected = _decode(existing[wall + ("_paris" if key.startswith("paris") else "")])
            np.testing.assert_allclose(_decode(values), expected, rtol=SINGLE_REL, atol=0, err_msg=f"{mode}:{key}")
