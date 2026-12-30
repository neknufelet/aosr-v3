"""完整模型逐位指紋與跨物理身分沿用；獨立完整解守算式漂移。"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.physics import fem_reduced as reduced
from aosr.physics.fem_reduced import FullOperators
from tests.engine._full_operator_cases import operators as operators

OTHER_IDENTITY = "phys-v1:" + "1" * 64


def test_digest_canonical_sparse_and_identity(operators: FullOperators) -> None:
    """抓顯式零、索引寬度、映射順序或身分造成假差異；不能改動原矩陣。"""
    original = reduced.operators_digest(operators)
    matrix = operators.stiffness.copy()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    absent = next((i, j) for i in range(matrix.shape[0]) for j in range(matrix.shape[1]) if matrix[i, j] == 0)
    extra = csr_matrix((np.append(matrix.data, 0.0),
                        (np.append(rows, absent[0]), np.append(matrix.indices, absent[1]))), shape=matrix.shape)
    extra.indices = extra.indices.astype(np.int64)
    extra.indptr = extra.indptr.astype(np.int64)
    changed = dataclasses.replace(operators, p2=dataclasses.replace(operators.p2, stiffness=extra),
                                  physics_identity=OTHER_IDENTITY, sources=dict(reversed(tuple(operators.sources.items()))))
    assert reduced.operators_digest(changed) == original == reduced.operators_digest(operators)
    assert extra.nnz == matrix.nnz + 1


@pytest.mark.parametrize("field", ("stiffness", "patch_keys", "sources", "receivers", "density", "speed", "mesh"))
def test_digest_changes_with_full_model(operators: FullOperators, field: str) -> None:
    """抓漏雜湊任何一個完整模型輸出。"""
    changed = operators
    if field == "stiffness":
        matrix = operators.stiffness.copy()
        matrix.data[0] = np.nextafter(matrix.data[0], np.inf)
        changed = dataclasses.replace(operators, p2=dataclasses.replace(operators.p2, stiffness=matrix))
    elif field == "patch_keys":
        changed = dataclasses.replace(operators, patch_keys=tuple(reversed(operators.patch_keys)))
    elif field == "sources":
        loads = {name: row.copy() for name, row in operators.sources.items()}
        loads[next(iter(loads))][0] += 1
        changed = dataclasses.replace(operators, sources=loads)
    elif field == "receivers":
        probes = {name: row.copy() for name, row in operators.receivers.items()}
        probes[next(iter(probes))][0] += 1
        changed = dataclasses.replace(operators, receivers=probes)
    elif field == "density":
        changed = dataclasses.replace(operators, density_kg_m3=np.nextafter(operators.density_kg_m3, np.inf))
    elif field == "speed":
        changed = dataclasses.replace(operators, sound_speed_m_s=np.nextafter(operators.sound_speed_m_s, np.inf))
    else:
        changed = dataclasses.replace(operators, mesh_hash="different")
    assert reduced.operators_digest(changed) != reduced.operators_digest(operators)
