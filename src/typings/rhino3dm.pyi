from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import overload
from uuid import UUID

__version__: str

class UnitSystem:
    Meters: UnitSystem
    def __init__(self, value: int) -> None: ...
    @property
    def name(self) -> str: ...

class ActiveSpace:
    ModelSpace: ActiveSpace
    PageSpace: ActiveSpace
    def __init__(self, value: int) -> None: ...

class ObjectMode:
    Normal: ObjectMode
    InstanceDefinitionObject: ObjectMode
    def __init__(self, value: int) -> None: ...

class Point3d:
    X: float
    Y: float
    Z: float
    def __init__(self, x: float, y: float, z: float) -> None: ...

class Transform:
    def __init__(self, diagonalValue: float) -> None: ...
    @staticmethod
    def Translation(x: float, y: float, z: float) -> Transform: ...
    M01: float
    M03: float
    M11: float
    M13: float
    M21: float
    M23: float

class Point4d:
    def __init__(self, x: float, y: float, z: float, w: float) -> None: ...

class Vector3d:
    X: float
    Y: float
    Z: float
    def __init__(self, x: float, y: float, z: float) -> None: ...

class Interval:
    T0: float
    T1: float
    def __init__(self, t0: float, t1: float) -> None: ...

class BoundingBox:
    Min: Point3d
    Max: Point3d
    @overload
    def __init__(self, minPoint: Point3d, maxPoint: Point3d) -> None: ...
    @overload
    def __init__(self, minX: float, minY: float, minZ: float, maxX: float, maxY: float, maxZ: float) -> None: ...

class Box:
    def __init__(self, bbox: BoundingBox) -> None: ...

class Sphere:
    def __init__(self, center: Point3d, radius: float) -> None: ...

class GeometryBase:
    def GetBoundingBox(self) -> BoundingBox: ...

class Curve(GeometryBase):
    def IsLinear(self, tolerance: float = ...) -> bool: ...

class PolylineCurve(Curve):
    def __init__(self, points: Sequence[Point3d]) -> None: ...

class Plane:
    def __init__(self) -> None: ...
    @staticmethod
    def WorldXY() -> Plane: ...

class Surface(GeometryBase):
    def Domain(self, direction: int) -> Interval: ...
    def NormalAt(self, u: float, v: float) -> Vector3d: ...
    def IsPlanar(self, tolerance: float = ...) -> bool: ...

class NurbsSurfacePointList:
    def __setitem__(self, arg0: tuple[int, int], arg1: Point4d, /) -> None: ...

class NurbsSurfaceKnotList:
    def CreateUniformKnots(self, knotSpacing: float) -> bool: ...

class NurbsSurface(Surface):
    Points: NurbsSurfacePointList
    KnotsU: NurbsSurfaceKnotList
    KnotsV: NurbsSurfaceKnotList
    @staticmethod
    def Create(dimension: int, isRational: bool, order0: int, order1: int, controlPointCount0: int,
               controlPointCount1: int) -> NurbsSurface: ...

class BrepTrim:
    EdgeIndex: int
    StartVertexIndex: int

class BrepTrimList:
    def __getitem__(self, arg0: int, /) -> BrepTrim: ...

class BrepLoop:
    TrimCount: int
    Trims: BrepTrimList

class BrepLoopList:
    def __len__(self) -> int: ...

class BrepFace(Surface):
    Loops: BrepLoopList
    OuterLoop: BrepLoop
    OrientationIsReversed: bool
    def UnderlyingSurface(self) -> Surface: ...

class BrepFaceList:
    def __len__(self) -> int: ...
    def __getitem__(self, arg0: int, /) -> BrepFace: ...

class BrepEdge(Curve): ...

class BrepEdgeList:
    def __getitem__(self, arg0: int, /) -> BrepEdge: ...

class BrepVertex:
    Location: Point3d

class BrepVertexList:
    def __getitem__(self, arg0: int, /) -> BrepVertex: ...

class Brep(GeometryBase):
    Faces: BrepFaceList
    Edges: BrepEdgeList
    Vertices: BrepVertexList
    @staticmethod
    def CreateFromSurface(surface: Surface) -> Brep: ...
    @staticmethod
    def CreateFromBox(box: Box) -> Brep: ...
    @staticmethod
    def CreateFromSphere(sphere: Sphere) -> Brep: ...
    @staticmethod
    def CreateTrimmedPlane(plane: Plane, curve: Curve) -> Brep: ...

class Extrusion(Surface):
    def ToBrep(self, splitKinkyFaces: bool) -> Brep: ...

class MeshVertexList:
    def __len__(self) -> int: ...
    def Point3dAt(self, index: int) -> Point3d: ...
    def Add(self, x: float, y: float, z: float) -> int: ...

class MeshFaceList:
    def __len__(self) -> int: ...
    def __getitem__(self, arg0: int, /) -> tuple[int, int, int, int]: ...
    @overload
    def AddFace(self, vertex1: int, vertex2: int, vertex3: int) -> int: ...
    @overload
    def AddFace(self, vertex1: int, vertex2: int, vertex3: int, vertex4: int) -> int: ...

class Mesh(GeometryBase):
    Vertices: MeshVertexList
    Faces: MeshFaceList
    def __init__(self) -> None: ...

class InstanceReference(GeometryBase):
    ParentIdefId: UUID
    Xform: Transform
    def __init__(self, arg0: UUID, arg1: Transform, /) -> None: ...

class ObjectAttributes:
    LayerIndex: int
    Name: str
    Mode: ObjectMode
    ActiveSpace: ActiveSpace
    Id: UUID
    def __init__(self) -> None: ...

class File3dmObject:
    Geometry: GeometryBase
    Attributes: ObjectAttributes

class Layer:
    FullPath: str

class File3dmLayerTable:
    def __len__(self) -> int: ...
    def __getitem__(self, arg0: int, /) -> Layer: ...

class File3dmObjectTable:
    def __iter__(self) -> Iterator[File3dmObject]: ...
    def AddPoint(self, point: Point3d, attributes: ObjectAttributes) -> UUID: ...
    def AddBrep(self, brep: Brep, attributes: ObjectAttributes = ...) -> object: ...
    def AddSurface(self, surface: Surface, attributes: ObjectAttributes = ...) -> object: ...
    @overload
    def Delete(self, id: object) -> None: ...
    @overload
    def Delete(self, id: str) -> None: ...
    def AddInstanceObject(self, idef: InstanceReference, attributes: ObjectAttributes | None = ...) -> object: ...

class InstanceDefinition:
    Name: str
    Id: UUID

class File3dmInstanceDefinitionTable:
    def FindId(self, id: UUID) -> InstanceDefinition | None: ...
    def FindIndex(self, index: int) -> InstanceDefinition | None: ...
    def Add(self, name: str, description: str, url: str, urlTag: str, basePoint: Point3d,
            geometry: tuple[GeometryBase, ...], attributes: tuple[ObjectAttributes, ...]) -> int: ...

class File3dmSettings:
    ModelUnitSystem: UnitSystem

class File3dm:
    Settings: File3dmSettings
    Layers: File3dmLayerTable
    Objects: File3dmObjectTable
    InstanceDefinitions: File3dmInstanceDefinitionTable
    @staticmethod
    def Read(path: str) -> File3dm | None: ...
    def Write(self, path: str, version: int = ...) -> bool: ...
