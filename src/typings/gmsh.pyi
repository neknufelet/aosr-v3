from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__version__: str

class option:
    @staticmethod
    def setNumber(name: str, value: float) -> None: ...

class model:
    @staticmethod
    def add(name: str) -> None: ...
    @staticmethod
    def getEntities(dim: int = ...) -> list[tuple[int, int]]: ...
    @staticmethod
    def getBoundary(
        dimTags: list[tuple[int, int]], combined: bool = ..., oriented: bool = ..., recursive: bool = ...,
    ) -> list[tuple[int, int]]: ...

    class occ:
        @staticmethod
        def fragment(
            objectDimTags: list[tuple[int, int]], toolDimTags: list[tuple[int, int]],
            tag: int = ..., removeObject: bool = ..., removeTool: bool = ...,
        ) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]: ...
        @staticmethod
        def cut(
            objectDimTags: list[tuple[int, int]], toolDimTags: list[tuple[int, int]],
            tag: int = ..., removeObject: bool = ..., removeTool: bool = ...,
        ) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]: ...
        @staticmethod
        def intersect(
            objectDimTags: list[tuple[int, int]], toolDimTags: list[tuple[int, int]],
            tag: int = ..., removeObject: bool = ..., removeTool: bool = ...,
        ) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]: ...
        @staticmethod
        def getMass(dim: int, tag: int) -> float: ...
        @staticmethod
        def getCenterOfMass(dim: int, tag: int) -> tuple[float, float, float]: ...
        @staticmethod
        def remove(dimTags: list[tuple[int, int]], recursive: bool = ...) -> None: ...
        @staticmethod
        def addPoint(x: float, y: float, z: float, meshSize: float = ..., tag: int = ...) -> int: ...
        @staticmethod
        def addLine(startTag: int, endTag: int, tag: int = ...) -> int: ...
        @staticmethod
        def addCurveLoop(curveTags: list[int], tag: int = ...) -> int: ...
        @staticmethod
        def addPlaneSurface(wireTags: list[int], tag: int = ...) -> int: ...
        @staticmethod
        def extrude(
            dimTags: list[tuple[int, int]], dx: float, dy: float, dz: float,
            numElements: list[int] = ..., heights: list[float] = ..., recombine: bool = ...,
        ) -> list[tuple[int, int]]: ...
        @staticmethod
        def addBox(
            x: float,
            y: float,
            z: float,
            dx: float,
            dy: float,
            dz: float,
            tag: int = ...,
        ) -> int: ...
        @staticmethod
        def synchronize() -> None: ...

    class geo:
        @staticmethod
        def addPoint(x: float, y: float, z: float, meshSize: float = ..., tag: int = ...) -> int: ...
        @staticmethod
        def addLine(startTag: int, endTag: int, tag: int = ...) -> int: ...
        @staticmethod
        def addCurveLoop(curveTags: list[int], tag: int = ..., reorient: bool = ...) -> int: ...
        @staticmethod
        def addPlaneSurface(wireTags: list[int], tag: int = ...) -> int: ...
        @staticmethod
        def addSurfaceLoop(surfaceTags: list[int], tag: int = ...) -> int: ...
        @staticmethod
        def addVolume(shellTags: list[int], tag: int = ...) -> int: ...
        @staticmethod
        def synchronize() -> None: ...

    class mesh:
        @staticmethod
        def generate(dim: int = ...) -> None: ...
        @staticmethod
        def optimize(
            method: str = ..., force: bool = ..., niter: int = ..., dimTags: list[tuple[int, int]] = ...,
        ) -> None: ...
        @staticmethod
        def getNodes(
            dim: int = ...,
            tag: int = ...,
            includeBoundary: bool = ...,
            returnParametricCoord: bool = ...,
        ) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64]]: ...
        @staticmethod
        def getElements(
            dim: int = ...,
            tag: int = ...,
        ) -> tuple[
            NDArray[np.int32],
            list[NDArray[np.uint64]],
            list[NDArray[np.uint64]],
        ]: ...

def initialize(
    argv: list[str] = ...,
    readConfigFiles: bool = ...,
    run: bool = ...,
    interruptible: bool = ...,
) -> None: ...
def finalize() -> None: ...
