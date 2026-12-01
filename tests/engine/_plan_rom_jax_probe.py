"""非長方形房間替身的雙精度可微求值探針（#1403 第四刀 e1）；由父行程提供隔離後的 JAX 環境。"""
from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from aosr.physics.fem_reduced_jax import reduced_constants, reduced_pressures
from aosr.physics.fem_reduced_store import load_reduced


def main(directory: Path) -> None:
    constants = reduced_constants(load_reduced(directory / "model.npz"))
    values = jnp.asarray(np.load(directory / "z.npy", allow_pickle=False))
    rigid = jnp.zeros(constants.boundary.shape[0], dtype=bool)
    np.save(directory / "pressure.npy", np.asarray(reduced_pressures(constants, values, rigid_mask=rigid)),
            allow_pickle=False)
    np.save(directory / "batched.npy",
            np.asarray(reduced_pressures(constants, values, rigid_mask=rigid, frequency_batch=3)), allow_pickle=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
