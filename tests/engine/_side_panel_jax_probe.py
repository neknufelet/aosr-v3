"""固定側反射板（#2013）第三階段六類的冷行程雙精度實量：JAX 跟正式 numpy 單一方案管線對答案。

房間跟六類考卷同一間 4.5×3.5×2.6 小房（長方形與後兩角切 0.8 m 的平面各一）；加一組轉 15 度、仰 5 度的吸音側板。
側板不調參數，只進固定的家具路徑、遮擋與吸音面積；有限元素注入同一份聲壓（側板本來就不進有限元素）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import numpy as np

from aosr.reporting.scheme import Scheme
from aosr.scoring.six_category_jax import six_category_costs
from tests.engine import _six_category_jax_cases as cases
from tests.engine._six_category_plan_probe import constants, plan_case

PAIR = {"pair_id": "sp", "front_wall": "x0", "axis_m": 1.9, "distance_from_front_wall_m": 2.0,
        "offset_from_axis_m": 1.3, "center_height_m": 1.2, "width_m": 1.0, "height_m": 1.0,
        "thickness_m": 0.05, "yaw_deg": 15.0, "tilt_deg": 5.0, "material": "absorptive_cloud"}


def with_panels(scheme: Scheme) -> Scheme:
    document = scheme.model_dump(mode="json")
    document["side_panels"] = [PAIR]
    return Scheme.model_validate(document)


def measure(bare: Scheme) -> dict[str, object]:
    scheme = with_panels(bare)
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)
    result = six_category_costs(c, *inputs)
    compiled = jax.jit(lambda *args: six_category_costs(c, *args))(*inputs)
    pressure = np.asarray(inputs[4])
    values, total = cases.numpy_costs(cases.numpy_result(scheme, pressure))
    bare_values, _ = cases.numpy_costs(cases.numpy_result(bare, pressure))
    return dict(reference=values.tolist(), reference_total=total, bare_reference=bare_values.tolist(),
                double=np.asarray(result[:6]).tolist(), compiled=np.asarray(compiled[:6]).tolist(),
                product_total=float(result.product_total), flags=np.asarray(result[6:12]).tolist(),
                weights=c.category_weights.tolist(), has_furniture=bool(c.has_furniture),
                absorption=np.asarray(c.furniture_absorption_area_m2).tolist())


def main(output: Path) -> None:
    records = {"box": measure(cases.scheme_case("whole")), "plan": measure(plan_case("whole"))}
    output.write_text(json.dumps(records, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
