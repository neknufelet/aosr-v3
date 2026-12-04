"""逐塊審主線第三步「第三階段引擎」Astra 替-01：切角房的斜牆沒給自己的散射、照外框那一面繼承；搜尋（與終點）把那一面
整面換成帶散射的固定材料時，修前只換設計面片那一列，斜牆留舊值；匯出方案交給正式評分時斜牆又從新材料重新繼承，同一個終點
兩邊散射不同（0.36 對 0.9）。修後搜尋的散射等於匯出方案重建的六類常數；斜牆自己給了散射的照舊用自己的。

六類常數要雙精度，在冷子行程裡量（tests/engine/_plan_corner_scattering_probe）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    directory = tmp_path_factory.mktemp("plan-corner-scattering")
    output = directory / "measure.json"
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    run = subprocess.run([sys.executable, "-m", "tests.engine._plan_corner_scattering_probe", str(output)],
                         cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stdout + run.stderr
    return cast(dict[str, dict[str, object]], json.loads(output.read_text(encoding="utf-8")))


@pytest.mark.parametrize(("case", "slanted"), [("inherited", .9), ("own", .3)])
def test_a_scattering_material_on_the_side_wall_reaches_its_slanted_wall_as_in_the_export(
        measured: dict[str, dict[str, object]], case: str, slanted: float) -> None:
    result = measured[case]
    searched = cast(list[float], result["searched"])
    assert searched == pytest.approx(cast(list[float], result["exported"]))
    assert searched[cast(int, result["slanted"])] == pytest.approx(slanted)
