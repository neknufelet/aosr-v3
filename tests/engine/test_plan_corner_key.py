"""有限元素分片鑰匙裡的斜牆阻抗列（#1453 回頭審）：整條軸的實部與虛部存讀逐位不變，殘缺或空的列在寫鑰匙時就擋，
錯誤訊息點名那一面斜牆。
"""
from __future__ import annotations

import dataclasses

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.reporting import fem_slices
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_plan_corner_materials import SOFT, _cut
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import _with_plan
from aosr.reporting.validation import furniture_gate


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _inputs(capabilities: CapabilityTable, corner: dict[str, object] = SOFT) -> fem_slices.FemInputs:
    item: Scheme = _with_plan(_scheme("wall-1"), _cut(back_left=corner))
    return fem_slices._checked_fem_inputs(item, capabilities=capabilities, furniture_gate=furniture_gate, directivity=DIRECTIVITY)[1]


def test_key_keeps_the_real_and_imaginary_part_of_each_frequency(capabilities: CapabilityTable,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：從材料到鑰匙哪一段把斜牆阻抗的虛部寫成 0（回頭審：0.1 m 空氣層加剛背，20 Hz 約 −11229.6j）。

    頻變構造要雙精度的算數環境（這一行程沒開），所以只換掉最底下那一支求值，回一條逐頻不同、虛部很大的列；
    從方案、斜牆求值、鑰匙到存讀，每一頻的實部與虛部都要原樣讀回。"""
    from aosr.physics import plan_corner_impedances

    def reactive(materials: dict[Wall, object], frequencies_hz: tuple[float, ...], **kwargs: object) -> dict[Wall, object]:
        row = tuple(complex(400.0 + frequency, -11229.6 * 20.0 / frequency) for frequency in frequencies_hz)
        return {wall: None if material is None else row for wall, material in materials.items()}

    monkeypatch.setattr(plan_corner_impedances, "wall_normal_impedances", reactive)
    inputs = _inputs(capabilities)
    expected = tuple(complex(400.0 + frequency, -11229.6 * 20.0 / frequency) for frequency in inputs.frequencies_hz)
    assert inputs.corner_impedances == {"back_left": expected}
    key = fem_slices.FemKey.from_inputs(inputs)
    back = fem_slices.FemKey.model_validate_json(key.model_dump_json())
    assert back == key
    [(name, stored)] = back.corner_impedance_hex
    assert name == "back_left" and stored is not None
    assert tuple(complex(float.fromhex(real), float.fromhex(imag)) for real, imag in stored) == expected
    real_only = dataclasses.replace(inputs, corner_impedances={"back_left": tuple(complex(z.real, 0.0) for z in expected)})
    assert fem_slices.FemKey.from_inputs(real_only) != key


@pytest.mark.parametrize("row", [(), "mixed"], ids=["empty", "rigid-then-values"])
def test_key_refuses_a_partial_corner_row(capabilities: CapabilityTable, row: object) -> None:
    """抓：殘缺的列（第一格剛性、後面有值）被當整條剛性寫進鑰匙；空列丟 IndexError 不是看得懂的錯誤。"""
    inputs = _inputs(capabilities)
    count = len(inputs.frequencies_hz)
    values = (None, *(1200.0,) * (count - 1)) if row == "mixed" else ()
    with pytest.raises(ValueError, match="back_left"):
        fem_slices.FemKey.from_inputs(dataclasses.replace(inputs, corner_impedances={"back_left": values}))


def test_bad_corner_impedance_names_the_corner(capabilities: CapabilityTable) -> None:
    """抓：鑰匙裡斜牆那一列改成負值，錯誤訊息寫「floor 在 20 Hz」（借六面那一支驗時第一面是地板）。"""
    key = fem_slices.FemKey.from_inputs(_inputs(capabilities)).model_dump(mode="json")
    [[name, row]] = key["corner_impedance_hex"]
    row[0][0] = (-float.fromhex(row[0][0])).hex()
    with pytest.raises(ValueError, match="斜牆 back_left") as caught:
        fem_slices.FemKey.model_validate(key | {"corner_impedance_hex": [[name, row]]})
    assert "floor" not in str(caught.value)
