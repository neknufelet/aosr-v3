"""#1612 第二步：逐輪長大的基底與投影，跟整份重做 SVD、整份投影只差捨入。

用非長方形房間（有斜牆固定圖層、牆面分區）的真完整解當快照，分三批長大；對照組是同一份快照一次 SVD、一次投影。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics import fem_reduced as reduced
from aosr.physics.fem_reduced_subspace import GrowingSubspace
from tests.engine import test_fem_reduced_plan as plan
from tests.engine import test_fem_reduced_zones as zones

ROUNDING = 64 * np.finfo(np.float64).eps
# 兩種基底張同一個子空間時，小系統解換算回座位只差捨入經小系統條件數放大；#1612 分區那一題實量 2.3e-12，
# 1e-9 比留出驗證的分貝尺小好幾個數量級，只用來抓「張的不是同一個子空間」。
SAME_SPAN_RELATIVE = 1e-9
CUTOFF = 1e-12


@pytest.fixture(scope="module")
def operators() -> reduced.FullOperators:
    return plan._operators()


@pytest.fixture(scope="module")
def snapshots(operators: reduced.FullOperators) -> list[NDArray[np.complex128]]:
    solver = reduced.FullSolver(operators, max_relative_residual=plan.SETTINGS.full_solve_max_relative_residual)
    rows = reduced.impedance_rows(plan._materials(1, 8), plan.AXIS, patch_keys=operators.patch_keys)
    return [solution for row in rows for index, frequency in enumerate(plan.AXIS)
            for solution in solver.solve(frequency, reduced.walls_at(row, index))]


def _grown(operators: reduced.FullOperators, blocks: list[list[NDArray[np.complex128]]]) -> GrowingSubspace:
    subspace = GrowingSubspace(operators, CUTOFF)
    for block in blocks:
        subspace.extend(subspace.directions(block))
    return subspace


def _pressures(operators: reduced.FullOperators, matrices: reduced.ReducedMatrices) -> NDArray[np.complex128]:
    rows = reduced.impedance_rows(plan._materials(99, 2), plan.AXIS, patch_keys=operators.patch_keys)
    out = []
    for row in rows:
        for index, frequency in enumerate(plan.AXIS):
            k_squared, coefficients = reduced.system_coefficients(
                frequency, reduced.walls_at(row, index), density_kg_m3=operators.density_kg_m3,
                sound_speed_m_s=operators.sound_speed_m_s, patch_keys=operators.patch_keys)
            out.append(reduced.evaluate_reduced(matrices, k_squared, coefficients, operators.fixed_coefficients(frequency)))
    return np.asarray(out)


def test_grown_subspace_matches_full_rebuild(
    operators: reduced.FullOperators, snapshots: list[NDArray[np.complex128]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓漏掉舊基底分量、左下角轉置錯、面片支撐錯、斜牆漏接：替身聲壓對整份重做只差捨入，面片不乘整個自由度。"""
    assert operators.fixed_boundary, "這題要有斜牆固定圖層"
    full_matrices = (*operators.boundary, *operators.fixed_boundary)
    original = csr_matrix.__matmul__

    def multiply(matrix: csr_matrix[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
        assert not any(matrix is item for item in full_matrices), "面片不應用整個自由度乘新欄"
        return np.asarray(original(matrix, values), dtype=np.float64)

    with monkeypatch.context() as patch:
        patch.setattr(csr_matrix, "__matmul__", multiply)
        grown = _grown(operators, [snapshots[:12], snapshots[12:24], snapshots[24:]])
    basis = grown.basis
    assert grown.rank == basis.shape[1] > 0
    assert np.max(np.abs(basis.T @ basis - np.eye(grown.rank))) <= ROUNDING * grown.rank

    reference = reduced.project(operators, basis)
    for field in dataclasses.fields(reference):
        expected, actual = getattr(reference, field.name), getattr(grown.matrices, field.name)
        assert expected is not None and actual is not None, field.name
        assert actual.shape == expected.shape, field.name
        assert np.max(np.abs(actual - expected)) <= ROUNDING * np.max(np.abs(expected)), field.name

    rebuilt = reduced.snapshot_basis(snapshots, CUTOFF)
    expected_pressure = _pressures(operators, reduced.project(operators, rebuilt))
    actual_pressure = _pressures(operators, grown.matrices)
    assert np.max(np.abs(actual_pressure - expected_pressure)) <= SAME_SPAN_RELATIVE * np.max(np.abs(expected_pressure))


def test_block_inside_span_adds_nothing(operators: reduced.FullOperators, snapshots: list[NDArray[np.complex128]]) -> None:
    """抓舊子空間裡的方向被重複接上：已在基底裡的快照與它們的組合不加欄，空批也不加。"""
    grown = _grown(operators, [snapshots[:12]])
    rank, matrices = grown.rank, grown.matrices
    mixed = [snapshots[0] + 2j * snapshots[3], 0.5 * snapshots[7] - snapshots[11]]
    for block in ([], snapshots[:12], mixed):
        fresh = grown.directions(block)
        assert fresh.shape == (grown.basis.shape[0], 0)
        grown.extend(fresh)
    assert grown.rank == rank
    assert grown.matrices is matrices


def test_cutoff_uses_largest_block_singular_value(operators: reduced.FullOperators) -> None:
    """抓截斷基準被後來的小批重設：小於歷來最大奇異值 × 截斷值的新方向丟掉，大於的留下。"""
    size = operators.stiffness.shape[0]
    rng = np.random.default_rng(1612)
    first = [rng.normal(size=size) + 1j * rng.normal(size=size) for _ in range(3)]
    grown = _grown(operators, [first])
    top = grown.top
    assert top > 0 and grown.rank == 6

    def tiny(scale: float) -> list[NDArray[np.complex128]]:
        direction = rng.normal(size=size)
        direction -= grown.basis @ (grown.basis.T @ direction)
        direction /= np.linalg.norm(direction)
        return [np.asarray(scale * top * direction, dtype=np.complex128)]

    assert grown.directions(tiny(CUTOFF / 10)).shape[1] == 0
    assert grown.top == top
    kept = grown.directions(tiny(CUTOFF * 10))
    assert kept.shape[1] == 1
    grown.extend(kept)
    assert grown.rank == 7


def test_rectangle_with_empty_patch_matches_full_projection() -> None:
    """抓長方體（沒有斜牆）與空面片那兩條岔路：空面片投影全零、斜牆格維持 None，其餘對整份投影只差捨入。"""
    operators = zones._zoned_operators()
    size = operators.stiffness.shape[0]
    boundary = dict(operators.p2.boundary_mass)
    boundary[next(iter(boundary))] = csr_matrix((size, size), dtype=np.float64)
    operators = dataclasses.replace(operators, p2=dataclasses.replace(operators.p2, boundary_mass=boundary))
    assert not operators.fixed_boundary
    assert any(not matrix.nnz for matrix in operators.boundary)
    rng = np.random.default_rng(1612)
    blocks = [[rng.normal(size=size) + 1j * rng.normal(size=size) for _ in range(count)] for count in (3, 2, 4)]
    grown = _grown(operators, blocks)
    assert grown.rank == 18
    reference = reduced.project(operators, grown.basis)
    assert grown.matrices.fixed_boundary is None and reference.fixed_boundary is None
    for field in ("stiffness", "mass", "boundary", "sources", "receivers"):
        expected, actual = getattr(reference, field), getattr(grown.matrices, field)
        assert actual.shape == expected.shape, field
        assert np.max(np.abs(actual - expected)) <= ROUNDING * np.max(np.abs(expected)), field
    empty = [index for index, matrix in enumerate(operators.boundary) if not matrix.nnz]
    assert not np.any(grown.matrices.boundary[empty])




def test_handed_over_matrices_drop_noise_directions_like_a_full_rebuild() -> None:
    """抓逐批截斷多留雜訊方向：奇異值從 1 一路掉到 1e-15 的快照分四批長大，長大中的基底會多留貼著截斷值的方向
    （主線 #1625 之後長方體那一場秩 472 對 451，固定材料核對帶能量差 0.0130 對 0.0099 dB）；交出去的小矩陣
    （``compressed``）要跟同一份快照整份重做 SVD 同秩，而且就是留下那幾個方向的整份投影（只差捨入）。"""
    operators = zones._zoned_operators()
    size = operators.stiffness.shape[0]
    rng = np.random.default_rng(1612)
    directions, _ = np.linalg.qr(rng.normal(size=(size, 60)))
    scales = np.logspace(0, -15, 60)
    snapshots = [np.asarray(directions @ (scales * (rng.normal(size=60) + 1j * rng.normal(size=60))), dtype=np.complex128)
                 for _ in range(40)]
    grown = _grown(operators, [snapshots[:10], snapshots[10:20], snapshots[20:30], snapshots[30:]])
    rebuilt = reduced.snapshot_basis(snapshots, CUTOFF)
    assert grown.rank > rebuilt.shape[1], "這組快照要讓逐批截斷多留方向，不然考不到"

    kept = grown.kept_coordinates(snapshots)
    assert kept.shape == (grown.rank, rebuilt.shape[1])
    _assert_handed(operators, grown, snapshots, kept)
    # 留下的方向要張到整份重做的主要方向（奇異值離截斷值遠的那些；貼著截斷值的本來就是雜訊，不比）。
    columns = np.concatenate([[item.real, item.imag] for item in snapshots]).T
    left, singular, _ = np.linalg.svd(columns, full_matrices=False)
    leading = left[:, singular > singular[0] * 1e-6]
    span = grown.basis @ kept
    assert np.max(np.abs(leading - span @ (span.T @ leading))) <= 1e-6
    assert grown.compressed([]) is grown.matrices


def _assert_handed(operators: reduced.FullOperators, grown: GrowingSubspace, snapshots: list[NDArray[np.complex128]],
                   kept: NDArray[np.float64]) -> None:
    """交出去的小矩陣就是留下那幾個方向的整份投影（只差捨入）；同一份快照再叫一次回同一份。"""
    handed = grown.compressed(snapshots)
    assert grown.compressed(snapshots) is handed
    reference = reduced.project(operators, grown.basis @ kept)
    for field in dataclasses.fields(reference):
        expected, actual = getattr(reference, field.name), getattr(handed, field.name)
        if expected is None:
            assert actual is None, field.name
            continue
        assert actual.shape == expected.shape, field.name
        assert np.max(np.abs(actual - expected)) <= ROUNDING * grown.rank * np.max(np.abs(expected)), field.name


def test_handed_over_matrices_keep_the_cut_corner_layer(
    operators: reduced.FullOperators, snapshots: list[NDArray[np.complex128]],
) -> None:
    """抓收基底漏了斜牆固定圖層那一格：切角房間的真快照分三批長大，交出去的固定圖層也是留下方向的整份投影；
    整份重做同秩。"""
    assert operators.fixed_boundary
    grown = _grown(operators, [snapshots[:12], snapshots[12:24], snapshots[24:]])
    kept = grown.kept_coordinates(snapshots)
    assert kept.shape[1] == reduced.snapshot_basis(snapshots, CUTOFF).shape[1]
    _assert_handed(operators, grown, snapshots, kept)
    assert grown.compressed(snapshots).fixed_boundary is not None
