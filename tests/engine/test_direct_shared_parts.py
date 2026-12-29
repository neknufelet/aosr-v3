"""直解共用新件的抽離考卷（#2208 K1）：面片鍵、面片阻抗、完整算子與喇叭座位座標搬到新家，值與舊路徑逐位相同。

期望的指紋是在搬家前那一版（7199e5bf0）用同一份手寫小樣本錄的：只有寫死的陣列，不切網格、不求解，換機器也同一個值。
舊路徑交出去的必須是同一個物件，不是抄本——替身那一側的考卷還在舊路徑上打替身、比型別。
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.geometry.room_shell_mesh import ShellMesh
from aosr.geometry.shoebox import Point, Wall
from aosr.geometry.shoebox_mesh import ShoeboxMesh
from aosr.physics.fem_helmholtz import P2Operators
from aosr.reporting.scheme import Scheme
from tests.engine._furniture_cases import reference_document

if TYPE_CHECKING:
    from skfem import Basis

    from aosr.physics.full_operators import FullOperators

KEYS = ("CORNER_WALLS", "CornerWall", "PatchKey", "PatchKeys", "PatchSurface", "WallPatchKey", "boundary_patches", "checked_patch_keys",
        "surface_of", "wall_patch_keys")
IMPEDANCE = ("BoundaryImpedances", "FrequencyBoundaryImpedances", "FrequencyPatchImpedances", "ImpedanceRows",
             "checked_patch_rows", "patch_values")
FULL = ("FullOperators", "ShellLayers", "fixed_coefficients", "mesh_hash", "operators_digest", "shell_mesh_hash")
MOVED = [
    *(("aosr.geometry.patch_keys", "aosr.physics.fem_reduced_boundary", name) for name in KEYS),
    *(("aosr.physics.patch_impedance", "aosr.physics.fem_reduced_boundary", name) for name in IMPEDANCE),
    *(("aosr.physics.full_operators", "aosr.physics.fem_reduced", name) for name in FULL),
    *(("aosr.geometry.patch_keys", "aosr.physics.fem_reduced", name) for name in ("boundary_patches", "PatchKeys")),
    *(("aosr.physics.patch_impedance", "aosr.physics.fem_reduced", name) for name in ("FrequencyPatchImpedances", "ImpedanceRows")),
    ("aosr.geometry.patch_keys", "aosr.gradient.boundary", "boundary_patches"),
    ("aosr.geometry.patch_keys", "aosr.gradient.start_config", "boundary_patches"),
    ("aosr.geometry.patch_keys", "aosr.scoring._six_category_build", "boundary_patches"),
    ("aosr.reporting.scheme_coordinates", "aosr.reporting.fem_reduced_scheme", "scheme_points"),
]

# 搬家前那一版錄的（見檔頭）；這幾個值變了，存過的替身與算子戳記全部對不上，不要重錄。
DIGESTS = {
    "整面網格": "79c41812fbb248afa97d514b582515c9df68bd739003d26d9083873197d0f3fa",
    "分區網格": "03f9b7e16285a3f52214025bed5730fcbea0a4e78aac9e65936ee31d6fae04d3",
    "房間殼網格": "e743dbd9e6fc6444510c7724c569f41f11f149fca15dcaa5f6c74b310b7938e8",
    "長方體算子": "6afe171d62080cc45feef19043debe6fdcf71f19ce9a9e9d47febdcee93f502e",
    "房間殼算子": "6a9dd346ded019ad1b54611c7af374349ffc16b4ff98412f8c2a001171ca565f",
}


@pytest.mark.parametrize("home,old,name", MOVED, ids=[f"{old.rpartition('.')[2]}.{name}" for _, old, name in MOVED])
def test_old_path_hands_out_the_same_object(home: str, old: str, name: str) -> None:
    moved = getattr(import_module(home), name)
    assert getattr(import_module(old), name) is moved
    if isinstance(moved, type) or callable(moved) and hasattr(moved, "__code__"):
        assert moved.__module__ == home  # 本體真的住在新家，不是新家反過來從舊檔轉手


# ---- 完整算子與指紋：手寫小陣列 ----

def _mesh(zones: bool) -> ShoeboxMesh:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)
    return ShoeboxMesh(nodes, np.array([[0, 1, 2, 3]], dtype=np.int64), faces, np.array([0, 4, 2, 2], dtype=np.int64),
                       np.array(["", "", "b", "a"]) if zones else None)


def _operators(*, shell: bool) -> FullOperators:
    """兩個未知數：長方體那一份 x0 分 b、a 兩區；房間殼那一份斜牆 a 是面片、後右斜牆是固定圖層。"""
    from aosr.geometry.patch_keys import CornerWall, boundary_patches
    from aosr.physics.full_operators import FullOperators, ShellLayers

    def mass(value: float) -> csr_matrix[np.float64]:
        return csr_matrix(np.array([[value, 0.0], [0.0, 2.0 * value]]))

    walls = {wall: mass(1.0 + index) for index, wall in enumerate(Wall.all())}
    zoned = {Wall.X0: {"a": mass(0.25), "b": mass(0.75)}}
    keys = boundary_patches(None, {"front_left": ("a",)}) if shell else boundary_patches({Wall.X0: ("b", "a")})
    layers = None
    if shell:
        layers = ShellLayers(
            {**{wall.wall_name(): item for wall, item in walls.items()}, "front_left.a": mass(9.0), "back_right": mass(11.0)},
            {**{(wall, ""): wall.wall_name() for wall in Wall.all()}, (CornerWall("front_left"), "a"): "front_left.a"},
            {"back_right": {40.0: 900.0 + 5.0j, 20.0: 800.0}})
    return FullOperators(
        P2Operators(cast("Basis", None), csr_matrix(np.array([[1.0, -0.25], [-0.25, 1.0]])), mass(0.5), walls,
                    {} if shell else zoned),
        {"left": Point(0.1, 0.2, 0.3)}, {"seat": Point(0.4, 0.5, 0.6)}, {"left": np.array([0.75, -0.25], dtype=np.complex128)},
        {"seat": np.array([1.0, 0.0])}, 1.2, 343.0, "mesh", "phys-v1:" + "0" * 64, keys, layers)


def test_operator_and_mesh_digests_are_the_ones_from_before_the_move() -> None:
    from aosr.physics.full_operators import mesh_hash, operators_digest, shell_mesh_hash

    whole = _mesh(False)
    shell = ShellMesh(whole.nodes, whole.tetrahedra, whole.boundary_triangles, whole.boundary_wall_indices, ("牆", "b", "c", "d", "e"))
    assert {"整面網格": mesh_hash(whole), "分區網格": mesh_hash(_mesh(True)), "房間殼網格": shell_mesh_hash(shell),
            "長方體算子": operators_digest(_operators(shell=False)), "房間殼算子": operators_digest(_operators(shell=True))} == DIGESTS


def test_boundary_matrices_follow_the_patch_order_and_fixed_layers_stay_separate() -> None:
    box, shell = _operators(shell=False), _operators(shell=True)
    assert [matrix[0, 0] for matrix in box.boundary] == [1.0, 2.0, 0.75, 0.25, 4.0, 5.0, 6.0]  # x0 的 b 在 a 前面
    assert [matrix[0, 0] for matrix in shell.boundary] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0]
    assert (box.fixed_boundary, [matrix[0, 0] for matrix in shell.fixed_boundary]) == ((), [11.0])
    # jωρ/Z：ω = 2π·20、ρ = 1.2、Z = 800。
    assert shell.fixed_coefficients(20.0).tolist() == pytest.approx([1j * 2.0 * np.pi * 20.0 * 1.2 / 800.0], rel=1e-15)
    assert box.fixed_coefficients(20.0).size == 0
    with pytest.raises(ValueError, match="沒有 21.0 Hz 的阻抗"):
        shell.fixed_coefficients(21.0)


# ---- 面片阻抗 ----

def test_patch_impedances_need_exactly_the_listed_patches() -> None:
    from aosr.geometry.patch_keys import CornerWall, boundary_patches
    from aosr.physics.patch_impedance import checked_patch_rows, patch_values

    keys = boundary_patches({Wall.X0: ("b", "a")}, {"front_left": ("a",)})
    values = {key: 400.0 + index for index, key in enumerate(keys)}
    shuffled = dict(reversed(values.items()))
    assert list(patch_values(shuffled, keys).items()) == list(values.items())  # 給的次序不算數，回來照面片序
    assert list(checked_patch_rows(shuffled, (20.0, 40.0), keys).items()) == [(key, (value, value)) for key, value in values.items()]
    wrong = {(Wall.X0, "c") if key == (Wall.X0, "a") else key: value for key, value in values.items()}
    assert len(wrong) == len(values)
    rigid = {**values, (CornerWall("front_left"), "a"): None}
    for call in (lambda given: patch_values(given, keys), lambda given: checked_patch_rows(given, (20.0, 40.0), keys)):
        with pytest.raises(ValueError, match="必須恰好覆蓋面片清單"):
            call(wrong)
        with pytest.raises(ValueError, match="分區面片一定要有材料阻抗"):
            call(rigid)


# ---- 喇叭與座位座標 ----

def test_scheme_points_are_the_written_coordinates_in_the_written_order() -> None:
    from aosr.reporting.scheme_coordinates import scheme_points

    document = reference_document()
    speakers, receivers = cast(dict[str, dict[str, float]], document["speakers"]), cast(dict[str, list[dict[str, object]]], document["receiver_set"])
    found_speakers, found_seats = scheme_points(Scheme.model_validate(document))
    assert found_speakers == {name: Point(**point) for name, point in speakers.items()}
    written = [(str(item["receiver_id"]), Point(*cast(tuple[float, float, float], item["position_m"]))) for item in receivers["points"]]
    assert len(written) > 1 and list(found_seats.items()) == written
