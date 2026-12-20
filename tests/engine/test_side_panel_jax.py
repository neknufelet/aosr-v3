"""固定側反射板（#2013）第三階段：JAX 六類跟正式 numpy 單一方案管線對答案，長方形與切角平面各一。

側板不調參數，只是固定的家具路徑、遮擋與吸音；尺跟六類考卷同一組精度契約，不另放寬。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._heavy_probe import heavy_probe_slot
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine.test_six_category_jax import _tolerances


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> dict[str, object]:
    def produce() -> str:
        directory = tmp_path_factory.mktemp("side-panel-jax")
        output = directory / "measure.json"
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms="cpu", enable_x64=True, env=env)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with heavy_probe_slot():
            run = subprocess.run([sys.executable, "-m", "tests.engine._side_panel_jax_probe", str(output)],
                                 cwd=directory, env=env, capture_output=True, text=True, timeout=1800)
        assert run.returncode == 0, run.stdout + run.stderr
        return output.read_text(encoding="utf-8")
    return cast(dict[str, object], json.loads(shared_json(tmp_path_factory, worker_id, "side-panel-jax-measure", produce)))


@pytest.mark.parametrize("room", ("box", "plan"))
def test_stage_three_matches_numpy_with_side_panels(measured: dict[str, object], room: str) -> None:
    """抓：側板的路徑、遮擋或正面吸音沒進第三階段常數，或進了但跟 numpy 不一樣；逐頻與編譯兩條都比。"""
    record = cast(dict[str, object], measured[room])
    expected = np.asarray(record["reference"], dtype=float)
    tolerances = _tolerances(expected)
    assert record["has_furniture"] is True
    for key in ("double", "compiled"):
        actual = np.asarray(record[key], dtype=float)
        assert np.all(np.isfinite(actual) & (np.abs(actual - expected) <= tolerances)), (room, key, actual - expected)
    assert abs(float(cast(float, record["product_total"])) - float(cast(float, record["reference_total"]))) <= np.dot(
        np.asarray(record["weights"]), tolerances)
    assert record["flags"] == [True] * 6
    # 考卷咬得到：同一份聲壓拿掉側板，五類裡至少一類超過尺（側板真的進了算式）；低頻一類照設計不動（不進有限元素）。
    bare = np.asarray(record["bare_reference"], dtype=float)
    assert np.any(np.abs(bare[:5] - expected[:5]) > tolerances[:5]), bare - expected
    assert bare[5] == expected[5]
