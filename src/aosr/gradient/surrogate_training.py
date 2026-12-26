"""任意切法的替身訓練材料與留出材料（#1098）：網頁替新切法建替身時用，全走產品函式。

照 #990 r4 與 #561 分區示範房那兩次的做法推廣到任意面片清單（面片序照 ``scheme_patch_keys``）。每一片三種之一：
- 原牆（original）：方案那一片「貼上去之前」的牆。方案存的是貼在原牆上的構造（``MountedOnWall``）就取它記的原牆，
  其他材料本身就是原牆；
- 方案存檔（saved）：方案那一片現在存的材料，原樣（固定區放的那一組材料就在這裡）；
- 貼某家族的樣板（mounted）：家族與樣板照搜尋設定 ``[[family]]`` 的 ``template_preset``，厚度、空腔在搜尋的盒界內，
  總深度照家族上限切（:func:`depth_room`）；背後接那一片的原牆（``on_wall``）或剛背（``rigid``），一組一種。
阻抗路徑跟終點同一條：``run.designs_for`` → θ → ``endpoint.materials_from_surfaces`` → ``endpoint.material_impedances``。

訓練：全部原牆、方案存檔（跟全部原牆不同時）、每個家族的角點（每一片同一個角點）、一組混搭、設定檔那幾組隨機。
留出：全部原牆、方案存檔（跟全部原牆不同時）、一組厚度與空腔都取中間值的混搭、每個產品家族夾在最薄與最厚之間的每個合法規格
（例如 100、150 mm，#2162）指名各放一次、另一個種子的隨機組。
留出只拿來驗、不拿來建；替身准不准用照舊由精度契約那兩把尺判（:mod:`aosr.physics.fem_reduced_check`）。

材料庫的可最佳化材料（#1082 段 2-3c）：跟開跑同一份家族清單（設定檔的在前、使用者的接在後），樣板構造照那一份構造清單找。
使用者家族的抽樣權重：設定檔那幾個家族照抽法設定的權重；每個使用者家族分到「它的連續變數數（厚度能調算一個、有空腔算一個，
至少算一個）×設定檔家族平均每個變數分到的權重」，全部再一起正規化成 1——跟設定檔 48K 兩個變數抽兩倍同一條規則。
每個使用者家族另外保證一組留出（每一片都取那個家族的中間值）：混搭只輪得到面片數那麼多格，隨機組又可能一片都沒抽到。
每區准用清單的固定材料候選（2-3b 的 ``fixed:<代號>``，整塊取代那一片的牆、不管安裝方式）：每個候選兩組訓練
（准用它的面片放它，其他片原牆／其他片各家族最薄輪流）、一組留出（其他片各家族中間值輪流）。
補訓練（#1082 段 2-8，:meth:`TrainingSets.extension_sets`）：建好的替身在開跑那一組起跑配置對某個固定材料候選不夠準時，
再補幾組「候選放在准用它的片、其他片圍著起跑配置變」的訓練材料（交給搜尋的片換原牆／各家族最薄／隨機，其他片多半照方案
存檔）；核對用的那一組本身不准進訓練（呼叫端比過阻抗剔除），它要留著當留出。
沒有使用者家族、也沒有固定材料候選時權重不動；有的話訓練說明換 v2、多記 ``coverage``（:mod:`aosr.gradient.surrogate_coverage`）。

家族的其他可調參數（#1564：板厚、縫寬、縫距、孔徑、孔距）也抽：角點多兩組「其他參數都取上限」（最薄棉、空腔下界與放得下的最深），
原本的角點、最薄與混搭取下限，中間值取中間，隨機組各自在範圍裡均勻抽；權重照「連續變數數」多算這幾格。板厚佔深度，
棉厚與空腔照放得下的切（:meth:`_FamilyBox.fit`）。沒有這幾格的家族抽法逐位照舊。

一份切法換材料共用同一份替身（``aosr.gui.surrogate_slots``）：原牆與方案存檔取的是觸發建模那一份方案的材料。
別份同切法的方案換了原牆、或固定區存的材料，開跑與預覽照訓練說明記的這兩組核（``surrogate_coverage.check_original_walls``，
#1100），換過就要重建；終點用完整模型重算，最後的數字不靠替身。
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
from pydantic import TypeAdapter

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, MaterialGradientSettings, Mount
from aosr.config.surrogate_training import SurrogateTrainingSettings
from aosr.gradient import run
from aosr.gradient.boundary import BoundaryKey, WallBoundaryKey, surface_id
from aosr.gradient.endpoint import material_impedances, materials_from_surfaces
from aosr.gradient.material_gradient import (SurfaceDesign, cavity_with, checked_theta, depth_limits, depth_room,
                                             design_top, fits_with, fitted_cavity, layered, limit_exceeds, limit_total)
from aosr.gradient.surrogate_coverage import COVERAGE_VERSION, TRAINING_VERSION, Coverage, FixedTarget
from aosr.materials.search_library import PresetMaterial
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.physics.fem_reduced_boundary import FrequencyBoundaryImpedances

FaceKind = Literal["original", "saved", "mounted", "fixed"]


@dataclass(frozen=True)
class FaceSpec:
    kind: FaceKind
    family: str | None = None
    thickness_m: float | None = None
    cavity_m: float | None = None
    target: str | None = None
    # 其他可調參數（#1564），照家族列的順序；沒有是 None（訓練說明也不寫這一格）。
    extras: tuple[float, ...] | None = None

    def document(self) -> dict[str, object]:
        if self.kind == "fixed":
            return {"kind": self.kind, "target": self.target}
        if self.kind != "mounted":
            return {"kind": self.kind}
        document: dict[str, object] = {"kind": self.kind, "family": self.family, "thickness_m": self.thickness_m,
                                       "cavity_m": self.cavity_m}
        if self.extras is not None:
            document["extras"] = list(self.extras)
        return document


@dataclass(frozen=True)
class MaterialSet:
    label: str
    mount: Mount
    faces: tuple[FaceSpec, ...]


@dataclass(frozen=True)
class _FamilyBox:
    """一個家族樣板的盒界（不帶使用者深度上限：替身要涵蓋整個家族範圍，上限只會切小）。"""

    thickness: tuple[float, float]
    cavity: tuple[float, float] | None
    max_total_m: float | None
    # 其他可調參數（#1564）：每格範圍、算不算深度；``top_m`` 是「棉＋空腔＋板厚」的上限（總深度上限扣掉不調的層，
    # 同 ``depth_limits``），None 就是 ``max_total_m``（舊家族）。``max_total_m`` 照舊是家族的總深度上限（訓練說明記它）。
    # ``top_m`` 只產生數值（切棉厚、空腔）；收不收把不調的層 ``fixed_m`` 加回去對 ``max_total_m`` 判（#1468 審查 M1）。
    extras: tuple[tuple[float, float], ...] = ()
    extra_depth: tuple[bool, ...] = ()
    top_m: float | None = None
    fixed_m: float = 0.0

    @property
    def top(self) -> float | None:
        return self.max_total_m if self.top_m is None else self.top_m

    @property
    def variables(self) -> int:
        """連續變數數：厚度能調算一個、有空腔算一個、其他參數各算一個（至少算一個，抽樣權重用）。"""
        return max(1, int(self.thickness[1] > self.thickness[0]) + int(self.cavity is not None) + len(self.extras))

    def depth_extras(self, extras: Sequence[float]) -> list[np.float64]:
        return [np.float64(value) for value, depth in zip(extras, self.extra_depth, strict=True) if depth]

    def fit(self, thickness: float, cavity: float | None, extras: tuple[float, ...]) -> tuple[float, float | None, tuple[float, ...]]:
        """其他參數佔了深度之後放得下的一面（#1564）：最薄棉也放不下這組板時板先退（見下），棉厚再切到放得下
        （照取規格同一條加法），空腔切到 :meth:`room`。沒有其他參數的家族不走這裡。"""
        assert self.top is not None and self.max_total_m is not None
        top, low = np.float64(self.top), np.float64(self.cavity[0] if self.cavity is not None else 0.0)
        fixed, cap = self.fixed_m, self.max_total_m
        thinnest = np.float64(self.thickness[0])
        if not fits_with(top, thinnest, low, self.depth_extras(extras), fixed, cap):
            # 最薄棉也放不下這組板：板依序退到「剩下的空間」（剛好塞滿那一條邊也抽得到），捨入還放不下才全退到下限。
            spare = float(top) - float(thinnest) - float(low) - sum(bounds[0] for bounds, depth in zip(self.extras, self.extra_depth, strict=True) if depth)
            kept: list[float] = []
            for value, bounds, depth in zip(extras, self.extras, self.extra_depth, strict=True):
                give = max(0.0, min(value - bounds[0], spare)) if depth else 0.0
                kept.append(bounds[0] + give if depth else value)
                spare -= give
            lows = tuple(bounds[0] if depth else value for value, bounds, depth in zip(extras, self.extras, self.extra_depth, strict=True))
            extras = tuple(kept) if fits_with(top, thinnest, low, self.depth_extras(tuple(kept)), fixed, cap) else lows
        plates = self.depth_extras(extras)
        chosen = np.float64(thickness)
        while chosen > self.thickness[0] and not fits_with(top, chosen, low, plates, fixed, cap):
            room = top - low
            for value in plates:
                room = room - value
            chosen = max(np.float64(self.thickness[0]), min(np.nextafter(chosen, -np.inf), room))
        if cavity is None or self.cavity is None:
            return float(chosen), None, extras
        return float(chosen), min(float(cavity), self.room(float(chosen), extras)), extras

    def room(self, thickness: float, extras: tuple[float, ...] = ()) -> float:
        """這個厚度底下空腔最多到哪（家族空腔上界與總深度上限取小）。

        放得進（「厚度＋空腔下界 ≤ 上限」）時跟取規格同一條（:func:`fitted_cavity`）：相減捨入掉到下界以下就放在下界，
        不讓角點與亂抽落到盒外（0.25 − 0.20 ＝ 0.04999… 小於 0.05，Astra 補審第十二批 #1101 第 1 條審查）。"""
        assert self.cavity is not None
        if self.top is None:
            return self.cavity[1]
        total, depth, low = np.float64(self.top), np.float64(thickness), np.float64(self.cavity[0])
        if self.extras:
            plates = self.depth_extras(extras or tuple(bounds[0] for bounds in self.extras))
            if fits_with(total, depth, low, plates, self.fixed_m, self.max_total_m):
                return float(cavity_with(total, depth, np.float64(self.cavity[1]), low, plates))
            return float(low)
        if fits_with(total, depth, low, [], self.fixed_m, self.max_total_m):  # 沒有不調的層就是 thickness_fits
            return float(fitted_cavity(total, depth, np.float64(self.cavity[1]), low))
        return min(self.cavity[1], float(depth_room(total, depth)))


ORIGINAL = FaceSpec("original")
SAVED = FaceSpec("saved")


def original_walls[K: BoundaryKey](saved: Mapping[K, SurfaceMaterial]) -> dict[K, SurfaceMaterial]:
    """每一片貼上去之前的牆：貼在原牆上的構造取它記的原牆，其他材料原樣。"""
    return {key: material.wall if isinstance(material, MountedOnWall) else material for key, material in saved.items()}


class TrainingSets:
    """一份方案（面片序、存檔材料）＋搜尋設定＋抽法設定 → 訓練組、留出組、每組的材料與阻抗。"""

    def __init__(self, saved: Mapping[BoundaryKey, SurfaceMaterial] | Mapping[WallBoundaryKey, SurfaceMaterial],
                 settings: MaterialGradientSettings,
                 sampling: SurrogateTrainingSettings, *, air: PhysicsConstants, ranges: PorousModelRanges,
                 frequencies_hz: Sequence[float], presets: Sequence[PresetMaterial] | None = None,
                 user_families: Sequence[str] = (), fixed: Sequence[FixedTarget] = ()) -> None:
        """``presets`` 是這一場的構造清單（不給是產品構造預設）；``user_families`` 是其中接進來的使用者家族代號；
        ``fixed`` 是准用清單的固定材料候選（材料與准用它的面片）。只有外框牆鍵的材料表（長方體）照收。"""
        given = cast(Mapping[BoundaryKey, SurfaceMaterial], saved)
        self.keys = tuple(given)
        self.names = tuple(surface_id(key) for key in self.keys)
        self.saved = dict(given)
        self.originals = original_walls(given)
        self.settings = settings
        self.sampling = sampling
        self.air, self.ranges = air, ranges
        self.axis = tuple(float(value) for value in frequencies_hz)
        self.presets = None if presets is None else tuple(presets)
        families = tuple(family.id for family in settings.family)
        users = tuple(user_families)
        if not set(users) <= set(families):
            raise ValueError(f"使用者家族 {sorted(set(users) - set(families))} 不在搜尋設定的家族裡")
        builtin = tuple(family for family in families if family not in users)
        weights = sampling.sampling.family_weights
        if set(weights) != set(builtin):
            raise ValueError(f"抽法設定的家族 {sorted(weights)} 跟搜尋設定的家族 {sorted(builtin)} 不同，"
                             "兩邊要一樣（每個搜尋家族都要抽得到）")
        self.families = families
        self.user_families = users
        self.boxes = {family: self._box(family) for family in families}
        self.weights = self._weights(builtin, weights)
        self.fixed = tuple(fixed)
        adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
        self.fixed_materials = {item.target: adapter.validate_python(dict(item.material)) for item in self.fixed}
        self.fixed_scattering = {item.target: item.scattering for item in self.fixed}
        for item in self.fixed:
            outside = sorted(set(item.surfaces) - set(self.names))
            if outside:
                raise ValueError(f"固定材料 {item.target} 准用的面片 {outside} 不在方案的面片裡")

    def _weights(self, builtin: Sequence[str], configured: Mapping[str, float]) -> tuple[float, ...]:
        """抽樣權重（規則見模組說明）；沒有使用者家族就是抽法設定原樣。"""
        if not self.user_families:
            return tuple(configured[family] for family in self.families)
        unit = sum(configured[family] for family in builtin) / sum(self.boxes[family].variables for family in builtin)
        raw = {**{family: configured[family] for family in builtin},
               **{family: unit * self.boxes[family].variables for family in self.user_families}}
        total = sum(raw.values())
        return tuple(raw[family] / total for family in self.families)

    # ---- 家族盒界 ----

    def _box(self, family_id: str) -> _FamilyBox:
        preset = self.settings.family_by_id(family_id).template_preset
        design = run.designs_for([preset] * len(self.keys), self.settings, kept=self.originals, mount=MOUNT_ON_WALL,
                                 table=self.presets)[0]
        cavity = (design.lower[1], design.upper[1]) if design.cavity_variable is not None else None
        low, high = design.lower[0], design.upper[0]
        top = design.max_total_depth_m
        first = len(design.variables) - len(design.extras)
        extras = tuple(zip(design.lower[first:], design.upper[first:], strict=True))
        if top is not None and layered(design):
            top = float(design_top(design, np.float64))
        # 厚度上界跟搜尋同一份設計：``run.designs_for`` 已經把它對齊放得進總深度上限（加空腔下界、最薄的板、不調的層）的
        # 最厚合法規格（``fixed_surfaces.depth_fitted_design``，#2162），角點、中點、隨機點才都抽得到可行配置（#1113 r1-7），
        # 也不會訓練搜尋走不到的厚度。
        return _FamilyBox((low, high), cavity, design.max_total_depth_m, extras, tuple(extra.depth for extra in design.extras),
                          top if layered(design) else None, design.fixed_depth_m)

    def _mounted(self, family: str, thickness: float, cavity: float | None = None,
                 extras: tuple[float, ...] | None = None) -> FaceSpec:
        box = self.boxes[family]
        if box.extras:
            wanted = extras if extras is not None else tuple(bounds[0] for bounds in box.extras)
            depth, room, kept = box.fit(thickness, None if box.cavity is None else
                                        (box.cavity[0] if cavity is None else cavity), wanted)
            return FaceSpec("mounted", family, depth, room, extras=tuple(float(value) for value in kept))
        if box.cavity is None:
            return FaceSpec("mounted", family, float(thickness), None)
        return FaceSpec("mounted", family, float(thickness), float(box.cavity[0] if cavity is None else cavity))

    def _corners(self, family: str) -> list[FaceSpec]:
        box = self.boxes[family]
        low, high = box.thickness
        thicknesses = [low] if high <= low else [low, high]
        if box.cavity is None:
            plain = [self._mounted(family, t) for t in thicknesses]
            if box.extras:  # #1564：其他參數都取上限
                plain.append(self._mounted(family, low, None, tuple(bounds[1] for bounds in box.extras)))
            return plain
        corners = [self._mounted(family, low, box.cavity[0]),
                   self._mounted(family, low, (box.cavity[0] + box.room(low)) / 2),
                   self._mounted(family, low, box.room(low))]
        if high > low:
            corners += [self._mounted(family, high, box.cavity[0]), self._mounted(family, high, box.room(high))]
        if box.extras:  # #1564：其他參數都取上限，最薄棉、空腔下界與放得下的最深
            top = tuple(bounds[1] for bounds in box.extras)
            corners += [self._mounted(family, low, box.cavity[0], top), self._mounted(family, low, box.room(low, top), top)]
        return corners

    def _thinnest(self, family: str) -> FaceSpec:
        box = self.boxes[family]
        low = box.thickness[0]
        if box.cavity is None:
            return self._mounted(family, low)
        return self._mounted(family, low, (box.cavity[0] + box.room(low)) / 2)

    def _middle(self, family: str) -> FaceSpec:
        box = self.boxes[family]
        thickness = (box.thickness[0] + box.thickness[1]) / 2
        extras = tuple((low + high) / 2 for low, high in box.extras) if box.extras else None
        if box.cavity is None:
            return self._mounted(family, thickness, None, extras)
        return self._mounted(family, thickness, (box.cavity[0] + box.room(thickness, extras or ())) / 2, extras)

    def _random_face(self, rng: np.random.Generator) -> FaceSpec:
        family = self.families[int(rng.choice(len(self.families), p=list(self.weights)))]
        box = self.boxes[family]
        low, high = box.thickness
        thickness = float(rng.uniform(low, high)) if high > low else float(low)
        # 其他參數（#1564）在棉厚之後才抽：沒有這幾格的家族亂數序列逐位照舊。
        extras = tuple(float(rng.uniform(a, b)) for a, b in box.extras) if box.extras else None
        if box.cavity is None:
            return self._mounted(family, thickness, None, extras)
        return self._mounted(family, thickness, float(rng.uniform(box.cavity[0], box.room(thickness, extras or ()))), extras)

    # ---- 組 ----

    def _uniform(self, label: str, face: FaceSpec, mount: Mount = MOUNT_ON_WALL) -> MaterialSet:
        return MaterialSet(label, mount, tuple(face for _ in self.keys))

    def _cycle(self, label: str, faces: Sequence[FaceSpec]) -> MaterialSet:
        return MaterialSet(label, MOUNT_ON_WALL, tuple(faces[index % len(faces)] for index in range(len(self.keys))))

    def _fixed_set(self, label: str, item: FixedTarget, others: Sequence[FaceSpec]) -> MaterialSet:
        """准用它的面片放這個固定材料，其他片照 ``others`` 輪流。"""
        face = FaceSpec("fixed", target=item.target)
        return MaterialSet(label, MOUNT_ON_WALL, tuple(face if name in item.surfaces else others[index % len(others)]
                                                       for index, name in enumerate(self.names)))

    def _random_sets(self, seed: int, count: int, word: str) -> list[MaterialSet]:
        rng = np.random.default_rng(seed)
        probabilities = self.sampling.sampling.bare_probabilities
        every = self.sampling.sampling.rigid_every
        sets = []
        for index in range(count):
            bare = probabilities[index % len(probabilities)]
            mount: Mount = MOUNT_RIGID if index % every == every - 1 else MOUNT_ON_WALL
            faces = tuple(ORIGINAL if rng.random() < bare else self._random_face(rng) for _ in self.keys)
            sets.append(MaterialSet(f"{word}隨機 {index}（原牆機率 {bare:g}、{_mount_word(mount)}）", mount, faces))
        return sets

    def extension_sets(self, item: FixedTarget, *, search: Collection[str], mount: Mount, batch: int,
                       only: Sequence[str] | None = None) -> list[MaterialSet]:
        """補訓練的第 ``batch`` 批（從 0 起）：候選 ``item`` 放在准用它的片；``search`` 是開跑時交給搜尋的片（候選那幾片除外），
        換原牆、各家族最薄或隨機家族；其他片照方案存檔（開跑那一組固定的、不貼的都是存檔那一份），隨機組裡有幾組也把其中
        幾片換成隨機家族。安裝方式照開跑的 ``mount``。種子由抽法設定的訓練種子、候選與批次決定（同一組輸入同一批）；
        第 0 批先有原牆與各家族最薄那幾組，之後每批只抽新的隨機組。跟核對那一組相同的由呼叫端剔除。

        ``only``：核對沒過的是單獨換那幾片的那一組（#1103 r1-1）時只把它放在那幾片，准用它的其他片跟搜尋的片一樣換；
        種子跟標籤也帶上那幾片（一起換那一組照舊，逐位不變）。"""
        placed = item.surfaces if only is None else tuple(only)
        names = set(self.names)
        if not set(placed) <= set(item.surfaces) <= names or not set(search) <= names:
            raise ValueError(f"固定材料 {item.target} 的補訓練面片不在方案的面片裡")
        others = [name for name in self.names if name in search and name not in placed]
        alone = "" if placed == item.surfaces else f"|{'+'.join(placed)}"
        target_seed = int.from_bytes(hashlib.sha256(f"{item.target}{alone}".encode()).digest()[:8], "big")
        rng = np.random.default_rng([self.sampling.training.seed, target_seed, batch])
        fixed = FaceSpec("fixed", target=item.target)

        def faces(searched: Callable[[], FaceSpec], swap: float = 0.0) -> tuple[FaceSpec, ...]:
            return tuple(fixed if name in placed else searched() if name in others else
                         self._random_face(rng) if swap and rng.random() < swap else SAVED for name in self.names)

        word = f"補訓練第 {batch} 批 固定 {item.target}{alone and f'（只放 {alone[1:]}）'}"
        sets = []
        if batch == 0:
            sets.append(MaterialSet(f"{word}（搜尋的片原牆、其他照存檔）", mount, faces(lambda: ORIGINAL)))
            for family in self.families:
                face = self._thinnest(family)
                sets.append(MaterialSet(f"{word}（搜尋的片 {family} 最薄、其他照存檔）", mount, faces(lambda: face)))
        for index in range(self.sampling.extension.random_saved):
            sets.append(MaterialSet(f"{word}（搜尋的片隨機 {index}、其他照存檔）", mount,
                                    faces(lambda: self._random_face(rng))))
        for index in range(self.sampling.extension.random_mixed):
            sets.append(MaterialSet(f"{word}（搜尋的片隨機 {index}、其他幾片也換隨機家族）", mount,
                                    faces(lambda: self._random_face(rng), self.sampling.extension.swap_probability)))
        return sets

    def single_swap_sets(self, item: FixedTarget, *, search: Collection[str],
                         ties: Iterable[Sequence[str]] = ()) -> list[MaterialSet]:
        """固定材料那兩組初始訓練都被剔掉時的補位組（3a 替-04 第 2 條）：候選准用全部面片時，那兩組都是「准用的片全放它」，
        等於核對配置、會被剔掉，隨機組又不抽固定材料，訓練就一片都沒放過它。照現成的「單獨換那幾片」
        （surrogate_fixed_checks.check_units）用現成的補訓練第 0 批規則各放一組：候選放在那一片，其他片照原牆或各家族最薄；
        一起換那一組就是那兩組本身，不重複放。"""
        from aosr.gradient.surrogate_fixed_checks import check_units

        return [group for unit in check_units(item.surfaces, ties) if tuple(unit) != tuple(item.surfaces)
                for group in self.extension_sets(item, search=search, mount=MOUNT_ON_WALL, batch=0, only=unit)]

    def _base_sets(self) -> list[MaterialSet]:
        sets = [self._uniform("全部原牆", ORIGINAL)]
        if any(self.saved[key] != self.originals[key] for key in self.keys):
            sets.append(self._uniform("方案存檔那一份", SAVED))
        return sets

    def _spec_sets(self) -> list[MaterialSet]:
        """每個產品家族夾在最薄與最厚之間的每一個合法規格（例如 100、150 mm，#2162）指名各放一次，不靠隨機碰巧抽到；
        各片輪流放，一組放不完接著放下一組。空腔取中間、其他參數取下限。使用者家族照舊只有保證的那一組中間值。
        放得下的最厚一格也要放的情況：被總深上限切短了（150 mm 在上限 150～199 mm 時）、最薄以外只有一兩格、或它是疊出來的規格
        （設定檔 ``[[stacked]]``；不靠那一節有沒有寫）。那時訓練只有整房同一種的角點，這裡各片輪流、不會跟它重複。一組只剩這一種面時
        會跟訓練的角點逐位相同、被剔掉，所以夾一片原牆。其餘（預設的 200 mm）照舊只有訓練的角點。"""
        stacked = {(family, item.thickness_m) for item in self.settings.stacked for family in item.families}
        faces = []
        for family in self.families:
            low, high = self.boxes[family].thickness
            if family in self.user_families:
                continue
            listed = self.settings.family_by_id(family).thicknesses_m
            above = [value for value in listed if low < value <= high]
            top = high < max(listed) or len(above) <= 2 or (family, high) in stacked
            for value in above:
                if value < high or top:
                    box = self.boxes[family]
                    faces.append(self._mounted(family, value, None if box.cavity is None else (box.cavity[0] + box.room(value)) / 2))
        size = len(self.keys)
        chunks = [faces[start:start + size] for start in range(0, len(faces), size)]
        return [self._cycle(f"各家族中間規格輪流 {index}（{'、'.join(_face_word(face) for face in chunk)}）",
                            chunk if len(set(chunk)) > 1 or chunk[0].thickness_m != self.boxes[chunk[0].family or ""].thickness[1]
                            else [chunk[0], ORIGINAL]) for index, chunk in enumerate(chunks)]

    def training_sets(self) -> list[MaterialSet]:
        sets = self._base_sets()
        for family in self.families:
            for corner in self._corners(family):
                sets.append(self._uniform(f"{family} 角點（{_face_word(corner)}）", corner))
        sets.append(self._cycle("混搭（原牆與各家族最薄、空腔中間輪流）",
                                [ORIGINAL, *(self._thinnest(family) for family in self.families)]))
        for item in self.fixed:
            sets.append(self._fixed_set(f"固定 {item.target}（准用的面片放它、其他原牆）", item, [ORIGINAL]))
            sets.append(self._fixed_set(f"固定 {item.target}（准用的面片放它、其他各家族最薄輪流）", item,
                                        [self._thinnest(family) for family in self.families]))
        training = self.sampling.training
        return sets + self._random_sets(training.seed, training.random_sets, "訓練")

    def holdout_sets(self) -> list[MaterialSet]:
        sets = self._base_sets()
        sets.append(self._cycle("混搭（原牆與各家族厚度、空腔都取中間值輪流）",
                                [*(self._middle(family) for family in self.families), ORIGINAL]))
        for family in self.user_families:
            sets.append(self._uniform(f"{family} 中間值（材料庫的可最佳化材料，保證留出驗到）", self._middle(family)))
        for item in self.fixed:
            sets.append(self._fixed_set(f"固定 {item.target}（准用的面片放它、其他各家族中間值輪流，保證留出驗到）", item,
                                        [self._middle(family) for family in self.families]))
        sets += self._spec_sets()
        holdout = self.sampling.holdout
        return sets + self._random_sets(holdout.seed, holdout.random_sets, "留出")

    # ---- 材料與阻抗 ----

    def _designs(self, material_set: MaterialSet) -> tuple[SurfaceDesign, ...]:
        presets = [self.settings.family_by_id(face.family).template_preset if face.kind == "mounted" and face.family
                   else None for face in material_set.faces]
        return run.designs_for(presets, self.settings, kept=self.originals, mount=material_set.mount, table=self.presets)

    def materials(self, material_set: MaterialSet) -> dict[BoundaryKey, SurfaceMaterial | None]:
        if len(material_set.faces) != len(self.keys):
            raise ValueError(f"「{material_set.label}」有 {len(material_set.faces)} 片，方案有 {len(self.keys)} 片")
        designs = self._designs(material_set)
        values: list[float] = []
        for face, design in zip(material_set.faces, designs, strict=True):
            if design.material is None:
                continue
            assert face.thickness_m is not None
            values.append(face.thickness_m)
            if design.cavity_variable is not None:
                assert face.cavity_m is not None
                values.append(face.cavity_m)
            if design.extras:
                assert face.extras is not None and len(face.extras) == len(design.extras)
                values.extend(face.extras)
        theta = checked_theta(np.asarray(values, dtype=np.float64), designs)
        for limit in depth_limits(designs):
            # 跟搜尋的可行判準同一條比法（#1202-1）：剛好等於上限、相加多出的那一格浮點尾數照收（盒界的 room 會把空腔放在下界）。
            # 多層的面（#1564）同一把（#1468 審查 M1）：不調的層加回去對原上限判（limit_exceeds），不拿扣過的頂比。
            if limit_exceeds(limit_total(theta, limit), limit):
                raise ValueError(f"「{material_set.label}」厚度加空腔（加板厚）超過總深度上限")
        exported = materials_from_surfaces(designs, theta, self.settings)
        if tuple(exported) != self.keys:
            raise ValueError(f"「{material_set.label}」匯出的面片序 {list(exported)} 跟方案的 {list(self.keys)} 不同")
        return {key: self.saved[key] if face.kind == "saved" else
                self.fixed_materials[face.target] if face.kind == "fixed" and face.target is not None else exported[key]
                for key, face in zip(self.keys, material_set.faces, strict=True)}

    def scoring_designs(self, material_set: MaterialSet) -> tuple[SurfaceDesign, ...]:
        """留出分數誤差用的設計（#1603、#1841，:mod:`aosr.gradient.holdout_score`）：面片序照搜尋那一份，每一片都換成保留
        這一組的材料本身（沒有樣板、沒有變數），跟留出驗證算阻抗的是同一份材料；換過材料的片同時保留它的散射與置換記號，
        讓評分套用跟正式搜尋同一套散射。剛性（沒有材料）的片評不了分，拒收。"""
        materials = self.materials(material_set)
        designs = self._designs(material_set)
        kept = []
        for key, face, design in zip(self.keys, material_set.faces, designs, strict=True):
            material = materials[key]
            if material is None:
                raise ValueError(f"「{material_set.label}」{surface_id(key)} 是剛性面、沒有材料，留出分數算不出來")
            if face.kind == "fixed" and face.target is not None:
                preset_id: str | None = face.target
                scattering = self.fixed_scattering.get(face.target)
                replaced = True
            elif face.kind == "mounted":
                preset_id = None
                scattering = design.scattering
                replaced = True
            else:
                preset_id = None
                scattering = None
                replaced = False
            kept.append(SurfaceDesign(
                design.surface_id, preset_id, None, None, (), (), (), None, None, (), None,
                kept_material=material, scattering=scattering, replaced_scattering=replaced,
            ))
        return tuple(kept)

    def impedances(self, material_set: MaterialSet) -> FrequencyBoundaryImpedances:
        rows = material_impedances(self.materials(material_set), self.axis, air=self.air, ranges=self.ranges)
        for key, row in rows.items():
            if row is not None and not np.all(np.isfinite(np.asarray(row))):
                raise ValueError(f"「{material_set.label}」{surface_id(key)} 的阻抗不是有限數")
        return rows

    def independent_sets(self, training: Sequence[FrequencyBoundaryImpedances], candidates: Sequence[MaterialSet],
                         *, deduplicate: bool = False
                         ) -> tuple[list[MaterialSet], list[FrequencyBoundaryImpedances]]:
        """逐位排除訓練組；初始留出可另開 deduplicate 去重、保留首組，預設補訓練行為不變。

        去重時指名放規格的那幾組（:meth:`_spec_sets`）撞到訓練或前面的留出（例如存檔的方案剛好就是那一組，#2162），改把同一批面
        換位子放、照同一把比對找到第一個不重複的補上；每一種換法都重複就拋錯，不讓那幾個規格沒驗到。"""
        from aosr.geometry.shoebox import Wall
        from aosr.physics.fem_reduced import group_digest, impedance_rows

        keys = tuple((key, "") if isinstance(key, Wall) else key for key in self.keys)

        def digest(configuration: FrequencyBoundaryImpedances) -> str:
            return group_digest(impedance_rows([configuration], self.axis, patch_keys=keys)[0], keys)

        excluded = {digest(configuration) for configuration in training}
        kept: list[MaterialSet] = []
        impedances: list[FrequencyBoundaryImpedances] = []
        named = self._spec_sets() if deduplicate else []
        for item in candidates:
            moved = [replace(item, label=f"{item.label}（跟別組重複，往後挪 {shift} 片放）", faces=(*item.faces[-shift:], *item.faces[:-shift]))
                     for shift in range(1, len(item.faces))] if item in named else []
            for option in (item, *moved):
                configuration = self.impedances(option)
                identity = digest(configuration)
                if identity not in excluded:
                    kept.append(option)
                    impedances.append(configuration)
                    if deduplicate:
                        excluded.add(identity)
                    break
            else:
                if item in named:
                    raise ValueError(f"留出「{item.label}」怎麼換位子都跟訓練或別組留出逐位相同：這幾個規格沒有獨立的驗證點")
        return kept, impedances

    def require_every_family(self, training: Sequence[MaterialSet], holdout: Sequence[MaterialSet]) -> None:
        """只數傳入訓練與留出是否涵蓋每個家族、固定材料；呼叫端須先用 independent_sets 剔掉留出重疊，本函式不算阻抗。"""
        for word, group in (("訓練", training), ("留出", holdout)):
            seen = {face.family for item in group for face in item.faces if face.kind == "mounted"}
            missing = [family for family in self.families if family not in seen]
            if missing:
                raise ValueError(f"{word}材料一片都沒貼過家族 {missing}：替身不能說涵蓋它們")
            placed = {face.target for item in group for face in item.faces if face.kind == "fixed"}
            absent = [item.target for item in self.fixed if item.target not in placed]
            if absent:
                raise ValueError(f"{word}材料一片都沒放過固定材料 {absent}：替身不能說涵蓋它們")

    def document(self, training: Sequence[MaterialSet], holdout: Sequence[MaterialSet],
                 coverage: Coverage | None = None) -> dict[str, object]:
        """寫在替身旁邊的訓練說明：抽法設定、每一組每一片是什麼、匯出的材料；``coverage`` 給了（這一場有產品設定檔
        以外的家族）就換 v2、多記訓練過的家族與範圍與實際用的抽樣權重，沒給逐位照 v1。"""
        self.require_every_family(training, holdout)
        def entry(material_set: MaterialSet) -> dict[str, object]:
            materials = self.materials(material_set)
            return {"label": material_set.label, "mount": material_set.mount,
                    "faces": {name: face.document() for name, face in zip(self.names, material_set.faces, strict=True)},
                    "materials": {name: None if (material := materials[key]) is None else material.model_dump(mode="json")
                                  for name, key in zip(self.names, self.keys, strict=True)}}

        document: dict[str, object] = {
            "version": TRAINING_VERSION if coverage is None else COVERAGE_VERSION, "patches": list(self.names),
            "axis_points": len(self.axis), "families": list(self.families),
            # 補訓練那一節不記：沒補過的訓練說明逐位照舊；補了的組各自寫在 training 裡（標籤「補訓練第 N 批」）。
            # 完整解裝置那兩格（#1591）也不記：它不改抽法；這一次真的用哪個裝置記在 progress／result。
            "sampling": self.sampling.model_dump(mode="json", exclude={
                "extension": True, "compute": {"device": True, "gpu_min_free_mib": True}}),
            "training": [entry(item) for item in training], "holdout": [entry(item) for item in holdout]}
        if coverage is not None:
            trained = {family.id for family in coverage.families}
            if trained != set(self.families):
                raise ValueError(f"涵蓋那一節的家族 {sorted(trained)} 跟這一次抽的 {sorted(self.families)} 不同")
            floor = self.settings.export.min_cavity_m
            for family in coverage.families:
                box = self.boxes[family.id]
                # 涵蓋記的是匯出後真的留下空氣層的那一段（比匯出下限淺的拿掉，``surrogate_coverage._cavities``）。
                kept = None if box.cavity is None or box.cavity[1] < floor else (max(box.cavity[0], floor), box.cavity[1])
                if (box.thickness, kept, box.max_total_m) != (family.thickness_m, family.cavity_m, family.max_total_depth_m):
                    raise ValueError(f"涵蓋那一節記的家族 {family.id} 範圍跟這一次真的抽的盒界不同，不能照記")
            if coverage.fixed != tuple(item.coverage() for item in self.fixed):
                raise ValueError("涵蓋那一節記的固定材料候選跟這一次真的放的不同，不能照記")
            document["coverage"] = coverage.model_dump(mode="json")
            document["family_weights"] = dict(zip(self.families, self.weights, strict=True))
        return document


def _mount_word(mount: Mount) -> str:
    return "剛背" if mount == MOUNT_RIGID else "貼在原牆上"


def _face_word(face: FaceSpec) -> str:
    extras = "" if face.extras is None else "、其他 " + "／".join(f"{value:g}" for value in face.extras) + " m"
    if face.cavity_m is None:
        return f"厚 {face.thickness_m:g} m{extras}"
    return f"厚 {face.thickness_m:g} m、空腔 {face.cavity_m:g} m{extras}"


def same_configuration(left: FrequencyBoundaryImpedances, right: FrequencyBoundaryImpedances) -> bool:
    """兩組材料是不是同一組（每片、每個頻點的阻抗相對差都在 1e-9 內；剛性對剛性）：補訓練的組跟核對那一組相同就剔除——
    核對那一組要留著當留出，不准進訓練。訓練鏈與搜尋鏈算同一份材料可能差在最後幾位，所以不比逐位。
    面片鍵照求解器那一份比：整面的 ``Wall`` 跟 ``(Wall, "")`` 是同一片（訓練那一側用前者、開跑核對用後者，3a 替-04）。"""
    import numpy as np

    from aosr.geometry.shoebox import Wall

    def solver_keys(rows: FrequencyBoundaryImpedances) -> Mapping[object, object]:
        return {(key, "") if isinstance(key, Wall) else key: value for key, value in rows.items()}

    first_rows, second_rows = solver_keys(left), solver_keys(right)
    if set(first_rows) != set(second_rows):
        return False
    for key in first_rows:
        a, b = first_rows[key], second_rows[key]
        if a is None or b is None:
            if a is not b:
                return False
            continue
        first, second = np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128)
        if first.shape != second.shape or not np.all(np.abs(first - second) <= 1e-9 * np.abs(second)):
            return False
    return True
