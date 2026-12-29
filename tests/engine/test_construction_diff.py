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
from aosr.config.frequency_axis import GEOMETRIC_LANE_FREQUENCIES_HZ
from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.materials.construction_models import AirLayer, Assembly, MeasuredImpedance, MeasuredImpedancePoint, PorousLayer, SurfaceMaterial
from aosr.runtime import child_process_env, configure_jax
from tests.engine import _perforated_tube_cases as tube_cases
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL, IMPEDANCE_ABS, REFERENCE_REL
from tests.engine.test_wall_surfaces import _CPU_PIN_VARS


PROBE = Path(__file__).with_name("_construction_diff_probe.py")
# 預設以外一起考的構造：#1171 黏住鋼板的背襯（骨架壓縮模數與損耗兩格）沒有預設，從這裡交給子行程。
EXTRA = {"test_bonded_vpr": BONDED_VPR}
Bits = dict[str, object]


def _run(mode: str, directory: Path, payload: object = None) -> dict[str, object]:
    env = child_process_env(threads=1).copy()
    env.update({name: os.environ[name] for name in _CPU_PIN_VARS if name in os.environ})
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(directory)
    output, extra = directory / f"{mode}.json", directory / f"{mode}-extra.json"
    extra.write_text(json.dumps(EXTRA if payload is None else payload))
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
    """vmap 對逐組直接呼叫逐位相同；jit 有編譯器合併運算的捨入，用傳遞矩陣移植考卷 jit 那把尺。

    「short」那一列是四組參數、三頻點的短軸（#2082 審查第 1 輪）；預設以外另加 #2076 的圓孔板構造與單片方格板。"""
    extra = {**EXTRA, **tube_cases.TRANSFORM_CASES}
    rows = cast(dict[str, dict[str, dict[str, Bits]]], _run("transforms", tmp_path, extra))
    assert set(rows) == set(_presets()) | set(tube_cases.TRANSFORM_CASES)
    for name, row in rows.items():
        assert set(row) == {"normal", "angles", "short"}, name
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


def test_single_precision_search_hits_measured_row_like_the_double_entry() -> None:
    """g3 2-19：實測表第一列正好是產品頻率軸上的頻率（單精度存不下），第二列只高 0.00003 Hz（阻抗 1000、2000，考卷自編）。
    雙精度正式入口在那一點命中第一列、回表值 1000；單精度搜尋舊寫法只認單精度存得下的表列，命中被丟掉、改走內插，
    回約 1845。低頻、垂直、無規入射三路在 x0（貼在這張表原牆上）與 x1（頂層保留這張表）、直接與 jit，
    整條軸都要等於正式入口照單精度的尺（同貼牆考卷那一把）。"""
    from tests.engine import _direct_engine_cases as case

    lane = np.asarray(GEOMETRIC_LANE_FREQUENCIES_HZ, dtype=np.float64)
    at = int(np.flatnonzero((lane > 986.) & (lane < 988.))[0])
    axis = lane[at - 2:at + 3]
    hit = float(axis[2])
    assert float(np.float32(hit)) != hit and float(np.float32(hit)) == float(np.float32(hit + .00003))
    table = MeasuredImpedance(points=(MeasuredImpedancePoint(frequency_hz=hit, real_pa_s_m=1000., imag_pa_s_m=0.),
                                      MeasuredImpedancePoint(frequency_hz=hit + .00003, real_pa_s_m=2000., imag_pa_s_m=0.)),
                              base_assembly=Assembly(layers=(AirLayer(thickness_m=.1),), backing="air"), source_and_conditions="考卷自編")
    single_rel = 4 * float(np.finfo(np.float32).eps)
    for compiled in (False, True):
        with case.doubles():
            found, expected = case.single_table_routes(table, axis, compiled=compiled)
        np.testing.assert_array_equal(expected["fem:1"][2], 1000.)
        assert len(found) == 6
        for key, value in found.items():
            np.testing.assert_allclose(value, expected[key], rtol=single_rel, atol=0, err_msg=f"compiled={compiled}:{key}")


# ---- #2076／#853 一般圓孔板改用圓管黏性解：產品對獨立公式（尺全部從傳遞矩陣移植考卷 import，不另寫數字） ----
# 中央差分相對步長同 _construction_diff_probe.STEP 與 _transfer_matrix_probe.gradients；父行程不載入探針，所以照抄一份。
TUBE_STEP = 1e-5


@pytest.fixture(scope="module")
def tube(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    cases = {"documents": {"cavity": tube_cases.PANEL_CAVITY, "full": tube_cases.PANEL_MELAMINE_CAVITY,
                           **{"wide_" + name: document for name, document in tube_cases.WIDE_SHEETS.items()}},
             "wide": list(tube_cases.WIDE_SHEETS), "frequencies": tube_cases.FREQUENCIES.tolist(),
             "fields": list(tube_cases.GRADIENT_FIELDS), "gradient_frequencies": list(tube_cases.GRADIENT_FREQUENCIES)}
    return _run("tube", tmp_path_factory.mktemp("construction-diff-tube"), cases)


def _close(actual: np.ndarray, expected: np.ndarray, message: str) -> None:
    """阻抗實虛部各自用傳遞矩陣移植考卷的相對與絕對兩項。"""
    for part in (np.real, np.imag):
        np.testing.assert_allclose(part(actual), part(expected), rtol=REFERENCE_REL, atol=IMPEDANCE_ABS, err_msg=message)


def _is_close(actual: np.ndarray, expected: np.ndarray) -> bool:
    return all(np.allclose(part(actual), part(expected), rtol=REFERENCE_REL, atol=IMPEDANCE_ABS) for part in (np.real, np.imag))


def test_perforated_panel_on_cavity_matches_tube_formula_every_hertz(tube: dict[str, object]) -> None:
    """12/3/48 mm 方格圓孔板＋98 mm 空腔剛背，20–300 Hz 每 1 Hz：產品入口＝獨立薄片公式＋空腔解析解 −jρc·cot(kL)。

    舊的集中薄片（`barrier`，高頻薄邊界層近似）在這裡差一到兩成，一定紅；換錯貝索比值、端部電阻或孔口修正也紅。
    """
    air = load_physics_constants(config_path("physics_constants.toml"))
    f = tube_cases.FREQUENCIES
    sheet = tube_cases.square_sheet(f, .012, .003, .048, density=air.air_density_kg_m3, viscosity=air.air_viscosity_pa_s)
    expected = sheet - 1j * air.rho_c / np.tan(2 * np.pi * f / air.sound_speed_m_s * .098)
    actual = _decode(tube["cavity"])
    assert cast(dict[str, object], tube["cavity"])["dtype"] == "complex128"
    _close(actual, expected, "cavity")
    _close(actual[f == 100.], expected[f == 100.], "100 Hz")


def test_perforated_melamine_cavity_matches_independent_report_at_100hz(tube: dict[str, object]) -> None:
    """兩份核對報告的完整構造（板＋40 mm 美耐皿＋98 mm 空腔，剛背）100 Hz：等於報告獨立程式的值（抄 CSV，%.17g）。
    舊程式那一點是 743.6+2150.7j，紅。"""
    _close(_decode(tube["full_100"]), np.asarray([tube_cases.REPORT_100HZ_RIGID]), "100 Hz rigid")


def test_square_end_correction_uses_hole_over_pitch(tube: dict[str, object]) -> None:
    """#853：方格孔口修正的 ξ＝d/p（原文 Table 1），不是 √φ。8/18R 幾何放大兩者的差：d/p 版過尺、√φ 版不過。"""
    air = load_physics_constants(config_path("physics_constants.toml"))
    f, rho, mu = tube_cases.FREQUENCIES, air.air_density_kg_m3, air.air_viscosity_pa_s
    sheet = _decode(tube["wide_square"]) - air.rho_c
    phi = np.pi * .004**2 / .018**2
    _close(sheet, tube_cases.tube_sheet_impedance(f, .0125, .008, phi, .008 / .018, density=rho, viscosity=mu), "d/p")
    assert not _is_close(sheet, tube_cases.tube_sheet_impedance(f, .0125, .008, phi, np.sqrt(phi), density=rho, viscosity=mu))


def test_staggered_end_correction_uses_equivalent_square(tube: dict[str, object]) -> None:
    """交錯 60° 沒有原文方格式：程式用同開孔率的等效方格 ξ＝2√(φ/π)（工程項，決策紙 §五）。"""
    air = load_physics_constants(config_path("physics_constants.toml"))
    f = tube_cases.FREQUENCIES
    phi = np.pi / (2 * np.sqrt(3)) * (.008 / .018) ** 2
    expected = tube_cases.tube_sheet_impedance(f, .0125, .008, phi, 2 * np.sqrt(phi / np.pi),
                                               density=air.air_density_kg_m3, viscosity=air.air_viscosity_pa_s)
    _close(_decode(tube["wide_staggered_60"]) - air.rho_c, expected, "staggered_60")


def test_perforated_tube_gradients_match_independent_central_difference(tube: dict[str, object]) -> None:
    """可微入口對板厚、孔徑、孔距的 jit(grad)，對獨立公式的中央差分；比無量綱 p·dZ/dp（Z 除 ρc），
    尺同本檔 test_gradients_match_central_difference（GRADIENT_REL／GRADIENT_ABS）。空腔項跟這三格無關，
    所以獨立那邊只差分薄片。每一格兩邊都要大於 GRADIENT_ABS，抓參數沒接進公式。"""
    air = load_physics_constants(config_path("physics_constants.toml"))
    rows = cast(list[dict[str, object]], tube["gradients"])
    assert {(row["frequency"], row["part"], row["field"]) for row in rows} == {
        (f, part, field) for f in tube_cases.GRADIENT_FREQUENCIES for part in ("real", "imag")
        for field in tube_cases.GRADIENT_FIELDS}
    base = {"thickness_m": .012, "hole_diameter_m": .003, "hole_spacing_m": .048}
    for row in rows:
        field, value = cast(str, row["field"]), float(cast(float, row["value"]))
        assert value == base[field], row
        take = np.real if row["part"] == "real" else np.imag

        def sheet(x: float, field: str = field) -> float:
            p = {**base, field: x}
            z = tube_cases.square_sheet(np.asarray([cast(float, row["frequency"])]), p["thickness_m"], p["hole_diameter_m"],
                                        p["hole_spacing_m"], density=air.air_density_kg_m3, viscosity=air.air_viscosity_pa_s)
            return float(take(z)[0]) / air.rho_c
        delta = value * TUBE_STEP
        central = (sheet(value + delta) - sheet(value - delta)) / (2 * delta) * value
        automatic = float(cast(float, row["automatic_scaled"]))
        np.testing.assert_allclose(automatic, central, rtol=GRADIENT_REL, atol=GRADIENT_ABS, err_msg=str(row))
        assert abs(automatic) > GRADIENT_ABS and abs(central) > GRADIENT_ABS, row


def test_circular_tube_rejects_end_correction_option(tube: dict[str, object]) -> None:
    """circular_tube 的孔口修正寫死在式內；呼叫端再給 end_correction 要拒收，不准默默忽略。"""
    assert "fixed square-lattice end correction" in cast(str, tube["rejects_end_correction"])
