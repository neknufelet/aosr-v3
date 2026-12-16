"""共用房間預備（#1974）考卷與耗時對照共用的合成房間；材料、尺寸、擺位全是考卷自己編的，不是任何實際案子。

每一種房間各給兩組擺位：喇叭、主位、沙發（跟著主位走）、天雲（位置與傾角）都不同，材料與房間完全一樣。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass
from typing import Final

import numpy as np
from pydantic import BaseModel

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.reporting.scheme import Scheme

Document = dict[str, object]

ROOM: Final = (4.0, 3.2, 2.5)
SIZES: Final = {"floor": (4.0, 3.2), "ceiling": (4.0, 3.2), "x0": (3.2, 2.5), "xL": (3.2, 2.5),
                "y0": (4.0, 2.5), "yL": (4.0, 2.5)}
PANEL: Document = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "board", "surface_mass_kg_m2": 4.0, "resistance_pa_s_m": 60.0}, {"kind": "air", "thickness_m": 0.1}]}
# 流阻低於原研究樣品範圍、低頻在外推區：構造註記一定會出現，註記的頻點與順序也跟著考。
POROUS: Document = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 9000.0, "model": "komatsu",
     "material_class": "fibrous"}, {"kind": "air", "thickness_m": 0.05}]}
MEASURED: Document = {
    "kind": "measured_impedance", "base_assembly": PANEL, "source_and_conditions": "考卷自己編的表，不是量測",
    "points": [{"frequency_hz": f, "real_pa_s_m": r, "imag_pa_s_m": x} for f, r, x in (
        (100.0, 900.0, -1400.0), (400.0, 620.0, -300.0), (1600.0, 480.0, 150.0))]}
NO_CUT: Document = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT: Document = {"along_end_m": 0.5, "along_side_m": 0.6}


def constant(value: float) -> Document:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def _whole(material: Document, scattering: float | None = None) -> list[Document]:
    cell: Document = {"area": "whole_wall", "material": deepcopy(material)}
    if scattering is not None:
        cell["scattering"] = {"value": scattering, "source": "考卷用"}
    return [cell]


def whole_zones() -> dict[str, list[Document]]:
    """六面整面一區：板、多孔、實測、固定阻抗都有。"""
    return {"floor": _whole(constant(9000.0)), "ceiling": _whole(POROUS, 0.3), "x0": _whole(PANEL),
            "xL": _whole(MEASURED), "y0": _whole(constant(2400.0)), "yL": _whole(POROUS)}


def rectangle_zones() -> dict[str, list[Document]]:
    """天花、後牆、兩面側牆各切兩塊，其餘整面；同一面上放不同構造，後牆一塊是實測表。"""
    zones = whole_zones()
    pairs = {"ceiling": (POROUS, PANEL), "xL": (MEASURED, POROUS), "y0": (constant(2400.0), POROUS),
             "yL": (PANEL, constant(3100.0))}
    for index, (wall, materials) in enumerate(pairs.items()):
        width, height = SIZES[wall]
        cut = 0.43 * width
        zones[wall] = [
            {"area": "rectangle", "id": "a", "u_m": [0.0, cut], "v_m": [0.0, height], "material": deepcopy(materials[0]),
             "scattering": {"value": 0.1 + 0.05 * index, "source": "考卷用"}},
            {"area": "rectangle", "id": "b", "u_m": [cut, width], "v_m": [0.0, height], "material": deepcopy(materials[1])}]
    return zones


def plan_document(corner_materials: bool) -> Document:
    """後兩角切掉；``corner_materials`` 給兩面斜牆自己的材質（一面構造、一面固定阻抗加散射）。"""
    plan: Document = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                      "right": {"front_inset_m": 0.0, "back_inset_m": 0.0}, "front_left": NO_CUT, "front_right": NO_CUT,
                      "back_left": CUT, "back_right": CUT}
    if corner_materials:
        plan["corner_materials"] = {
            "back_left": {"material": deepcopy(POROUS)},
            "back_right": {"material": constant(1500.0), "scattering": {"value": 0.4, "source": "考卷用"}}}
    return plan


def _furniture(placement: int) -> list[Document]:
    """沙發跟著主位走；天雲第二組換位置也換傾角。"""
    cloud = ({"bottom_center_m": [1.7, 1.6, 2.1], "yaw_deg": 90, "tilt_deg": 0.0},
             {"bottom_center_m": [1.8, 1.7, 2.05], "yaw_deg": 90, "tilt_deg": 5.0})[placement]
    return [{"furniture_id": "sofa", "kind": "sofa", "material": "fabric", "width_m": 1.2, "depth_m": 0.6, "height_m": 0.7,
             "placement": {"forward_m": -0.7, "left_m": 0.0, "bottom_height_m": 0.0, "yaw_deg": 0}},
            {"furniture_id": "cloud", "kind": "ceiling_cloud", "material": "wood", "width_m": 1.0, "depth_m": 1.2,
             "height_m": 0.05, "placement": cloud}]


def scheme_document(kind: str, placement: int) -> Document:
    """``kind``：``box-whole``、``box-zoned``、``plan-whole``、``plan-corner``、``plan-zoned``。"""
    shape, surface = kind.split("-")
    zones = rectangle_zones() if surface == "zoned" else whole_zones()
    scene: Document = {"room_m": dict(zip(("Lx", "Ly", "Lz"), ROOM, strict=True)), "sound_speed_m_s": 343.0,
                       "density_kg_m3": 1.2, "surface_zones_by_wall": zones,
                       "scattering_by_wall": {wall: 0.1 + 0.02 * index for index, wall in enumerate(SIZES)},
                       "reflection_order_k": 2, "low_frequency_axis": LowFrequencyAxis.SEARCH.value}
    if shape == "plan":
        scene["plan"] = plan_document(surface != "whole")
    x, y = ((2.4, 1.6), (2.55, 1.7))[placement]
    speaker_x = (0.8, 0.7)[placement]
    return {
        "schema_version": "aosr.scheme.v1", "scheme_id": f"{kind}-p{placement}", "scene": scene,
        "purpose": "dedicated_two_channel_listening_room", "source_model": "product_default",
        "speakers": {"left": {"x": speaker_x, "y": 0.9, "z": 1.1}, "right": {"x": speaker_x, "y": 2.3, "z": 1.1}},
        "channel_group": {"channels": [{"role": "left", "speaker_id": "left"}, {"role": "right", "speaker_id": "right"}],
                          "comparisons": [{"left_role": "left", "right_role": "right"}], "feature_match_tolerance_hz": 10.0},
        "receiver_set": {"points": [
            {"receiver_id": "main", "position_m": [x, y, 1.1], "role": "primary", "importance": 1.0},
            {"receiver_id": "front", "position_m": [x - 0.1, y, 1.1], "role": "surrounding", "importance": 1.0,
             "direction_relative_to_primary": "front"}]},
        "furniture": _furniture(placement)}


KINDS: Final = ("box-whole", "box-zoned", "plan-whole", "plan-corner", "plan-zoned")


def scheme(kind: str, placement: int) -> Scheme:
    return Scheme.model_validate(scheme_document(kind, placement))


def injected_energies(item: Scheme) -> dict[tuple[str, str], tuple[float, ...]]:
    """低頻不是這一組考卷要驗的：每一對注入一條跟頻率、配對有關的合成能量。"""
    axis = low_frequency_axis_frequencies(item.scene.low_frequency_axis or LowFrequencyAxis.SEARCH)[0]
    pairs = [(speaker, point.receiver_id) for speaker in item.speakers for point in item.receiver_set.points]
    return {pair: tuple(1e-3 * (1.0 + 0.1 * index + frequency / 1000.0) for frequency in axis)
            for index, pair in enumerate(pairs)}


def assert_same(left: object, right: object, where: str = "solved") -> None:
    """型別、鍵的順序、陣列的位元與記憶體排法、沒給的欄位全部要一樣；不用 ``==`` 帶過。"""
    assert type(left) is type(right), where
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        assert (left.dtype, left.shape, left.tobytes()) == (right.dtype, right.shape, right.tobytes()), where
        assert left.flags.c_contiguous == right.flags.c_contiguous, where
    elif isinstance(left, float) and isinstance(right, float):
        assert left.hex() == right.hex(), where
    elif isinstance(left, complex) and isinstance(right, complex):
        assert (left.real.hex(), left.imag.hex()) == (right.real.hex(), right.imag.hex()), where
    elif isinstance(left, BaseModel) and isinstance(right, BaseModel):
        assert left == right and left.model_fields_set == right.model_fields_set, where
    elif isinstance(left, dict) and isinstance(right, dict):
        assert list(left) == list(right), where
        for name in left:
            assert_same(left[name], right[name], f"{where}[{name!r}]")
    elif isinstance(left, tuple) and isinstance(right, tuple):
        assert len(left) == len(right), where
        for index, (one, two) in enumerate(zip(left, right, strict=True)):
            assert_same(one, two, f"{where}[{index}]")
    elif is_dataclass(left) and not isinstance(left, type):
        for item in fields(left):
            assert_same(getattr(left, item.name), getattr(right, item.name), f"{where}.{item.name}")
    else:
        assert left == right, where
