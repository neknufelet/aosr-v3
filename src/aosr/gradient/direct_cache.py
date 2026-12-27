"""固定模型的磁碟快取（#2208 B3）：一個受管根最多一份材料無關的 ``FixedModel.v1``，放不安全就只用記憶體。

存的就是求解那一側的格式（:func:`~aosr.physics.direct_api.save_fixed_model` 的 ``arrays.npz`` 加 ``manifest.json``），這裡只多放一份
``owner.json`` 證明是自己建的；候選聲壓、梯度、顯卡物件一律不進來。位置是 ``<受管根>/cache/stage3-direct/v1/<鍵>/``。

**根**由外層傳進來（網頁那一側用 ``src/aosr/gui/own_files.py`` 核過的資料夾，命令列傳同一個）。沒有根、根或任何一層是連結、不是這個使用者的、
別人也寫得進來，都不落盤。

**讀**（:func:`lookup`）只讀：整份重驗摘要、軸與鍵，壞了就當沒有，不修、不刪、不搬。**寫**（:func:`hold_fixed_model` 沒命中時）才會動檔案：
拿到寫入鎖 → 回收舊的 → 寫進唯一的暫存夾 → 整份讀回核過 → 原子換名。別的行程正在寫、舊份有人使用、沒有清理授權、
證明不了是自己的、空間不夠或量不到，都略過落盤，工作照舊用記憶體那一份跑。

**使用中**　拿著命中那一份的人握著 ``owner.json`` 的共用鎖，到 :meth:`HeldModel.close`；回收的人要先拿到它的獨佔鎖。
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast

import numpy as np

from aosr.geometry.patch_keys import SlabRoomInput
from aosr.geometry.slab_room_mesh import SlabMeshRules, slab_build_digest
from aosr.physics.direct_api import (
    ARRAYS_NAME, FIXED_MODEL_VERSION, MANIFEST_NAME, FixedModel, FixedModelError, load_fixed_model, save_fixed_model,
)

CACHE_PARTS: Final = ("cache", "stage3-direct", "v1")
STAGING_NAME: Final = ".staging"
LOCK_NAME: Final = ".writer.lock"
OWNER_NAME: Final = "owner.json"
_KEY_VERSION: Final = "stage3-direct-key.v1"
_OWNER: Final = "aosr.stage3-direct-cache.v1"
_ENTRY_FILES: Final = frozenset({ARRAYS_NAME, MANIFEST_NAME, OWNER_NAME})
_KEY_SHAPE: Final = re.compile(r"[0-9a-f]{64}")


class UnsafeRootError(ValueError):
    """受管根或它底下某一層不能證明是自己的；訊息不帶本機路徑。"""


class _NotStored(Exception):
    """這一次不落盤；訊息就是要寫進證據的理由。"""


# ---- 鍵 ----

@dataclass(frozen=True)
class CacheKey:
    """決定固定模型內容的全部輸入。``build_digest`` 是整份房間輸入（殼、面片與分區序、切面、座標、頻軸、網格設定、來源版本）加切法設定
    （最小間距、哪幾區要先分裂給布、哪幾區可能有空腔）的摘要；密度不在裡面，另外列。``frequencies_hex`` 重複寫出頻軸：模型本身不含頻率，命中時要拿它跟房間再核一次。"""

    build_digest: str
    frequencies_hex: str
    sources: str
    receivers: str
    sound_speed_hex: str
    density_hex: str
    program_fingerprint: str
    model_version: str

    @property
    def digest(self) -> str:
        text = json.dumps({"key": _KEY_VERSION, **asdict(self)}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(room: SlabRoomInput, rules: SlabMeshRules, *, density_kg_m3: float, program_fingerprint: str) -> CacheKey:
    if not program_fingerprint.strip():
        raise ValueError("快取鍵要有計算程式的指紋")
    return CacheKey(
        build_digest=slab_build_digest(room, rules), frequencies_hex=" ".join(float(value).hex() for value in room.frequencies_hz),
        sources=json.dumps([name for name, _ in room.sources], ensure_ascii=False),
        receivers=json.dumps([name for name, _ in room.receivers], ensure_ascii=False),
        sound_speed_hex=float(room.mesh.sound_speed_m_s).hex(), density_hex=float(density_kg_m3).hex(),
        program_fingerprint=program_fingerprint, model_version=FIXED_MODEL_VERSION)


def _mismatch(model: FixedModel, key: CacheKey) -> str | None:
    """模型是不是這一把鍵要的那一題；不是就回哪一格不同。"""
    own = {"房間輸入或切法": (model.input_digest, key.build_digest),
           "喇叭": (json.dumps(list(model.source_keys), ensure_ascii=False), key.sources),
           "座位": (json.dumps(list(model.receiver_keys), ensure_ascii=False), key.receivers),
           "聲速": (model.sound_speed_m_s.hex(), key.sound_speed_hex), "密度": (model.density_kg_m3.hex(), key.density_hex),
           "格式版本": (model.version, key.model_version)}
    wrong = [name for name, (held, wanted) in own.items() if held != wanted]
    return "、".join(wrong) if wrong else None


# ---- 受管根 ----

@dataclass(frozen=True)
class ManagedRoot:
    """外層核過、交進來的根。``may_clean`` 是清理授權：沒有就一份舊的都不回收。"""

    path: Path
    may_clean: bool


def _check_layer(path: Path, shown: str) -> None:
    status = path.lstat()
    if stat.S_ISLNK(status.st_mode):
        raise UnsafeRootError(f"{shown}是連結，可能連到別處")
    if not stat.S_ISDIR(status.st_mode):
        raise UnsafeRootError(f"{shown}不是資料夾")
    if status.st_uid != os.getuid():
        raise UnsafeRootError(f"{shown}不是這個使用者的")
    if status.st_mode & stat.S_IWOTH:
        raise UnsafeRootError(f"{shown}別人也寫得進來")


def checked_directory(root: Path) -> Path:
    """核根與底下每一層，回快取資料夾的位置（還不存在也照回，不建）。"""
    if not root.is_absolute() or ".." in root.parts:
        raise UnsafeRootError("受管根要是沒有「..」的絕對路徑")
    try:
        _check_layer(root, "受管根")
        here = root
        for part in CACHE_PARTS:
            here = here / part
            if here.is_symlink() or here.exists():
                _check_layer(here, f"快取資料夾的「{part}」那一層")
    except OSError as exc:
        raise UnsafeRootError(f"受管根讀不到（{type(exc).__name__}）") from exc
    return root.joinpath(*CACHE_PARTS)


def _made_directory(root: Path) -> Path:
    checked_directory(root)
    here = root
    for part in CACHE_PARTS:
        here = here / part
        here.mkdir(mode=0o700, exist_ok=True)
    return checked_directory(root)


# ---- 大小 ----

def serialized_bytes(model: FixedModel) -> int:
    """這一份存成檔剛好多少位元組：照清單裡每個陣列的名稱、型別與形狀核算，不先寫出來量。

    陣列檔是不壓縮的 zip：每個陣列有自己的本地檔頭（含 20 位元組的 64 位元大小欄）、``npy`` 檔頭、內容與一筆目錄，最後一段收尾。
    寫完之後拿實際大小核這個數：多一個位元組就不發布，所以這裡算少了只會改用記憶體，不會越界。"""
    manifest = model.manifest()
    total = 22
    for name, row in cast(Mapping[str, Mapping[str, object]], manifest["arrays"]).items():
        header, shape = io.BytesIO(), tuple(cast(list[int], row["shape"]))
        dtype = np.dtype(str(row["dtype"]))
        np.lib.format.write_array_header_1_0(header, {"descr": dtype.str, "fortran_order": False, "shape": shape})
        member = len(f"{name}.npy".encode())
        total += 30 + member + 20 + len(header.getvalue()) + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize + 46 + member
    return total + len(json.dumps({"digest": model.digest, "content": manifest}, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _owner_text(key: CacheKey, model: FixedModel | None) -> str:
    return json.dumps({"owner": _OWNER, "key": key.digest, "model_digest": None if model is None else model.digest,
                       "inputs": asdict(key)}, ensure_ascii=False, sort_keys=True)


# ---- 交出去的那一份 ----

class HeldModel:
    """拿在手上的固定模型：``origin`` 是從磁碟命中還是這次建的，``stored`` 是磁碟上有沒有一份核過的，``reason`` 給證據用。"""

    def __init__(self, model: FixedModel, origin: Literal["disk", "built"], reason: str, lease: int | None) -> None:
        self.model, self.origin, self.reason = model, origin, reason
        self.stored = lease is not None
        self._lease = lease

    def close(self) -> None:
        """放掉使用中的登記；可以重複叫。"""
        lease, self._lease = self._lease, None
        if lease is not None:
            os.close(lease)

    def __enter__(self) -> HeldModel:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class Lookup(NamedTuple):
    held: HeldModel | None
    reason: str


def _flock(path: Path, *, exclusive: bool, create: bool = False) -> int | None:
    """不等人的檔案鎖；拿不到回 None。鎖到之後核路徑還是同一個檔，不是剛被換掉的舊檔。"""
    flags = (os.O_RDWR | os.O_CREAT if create else os.O_RDONLY) | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(path, flags, 0o600)
    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        held, seen = os.fstat(descriptor), path.lstat()
    except OSError:  # 含 BlockingIOError：別人握著，或檔剛被收走
        os.close(descriptor)
        return None
    if (held.st_dev, held.st_ino) != (seen.st_dev, seen.st_ino):
        os.close(descriptor)
        return None
    return descriptor


def _read_owner(folder: Path) -> Mapping[str, object] | None:
    """``owner.json`` 證明得了是這支程式建的才回內容。"""
    path = folder / OWNER_NAME
    try:
        if path.is_symlink():
            return None
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return document if isinstance(document, dict) and document.get("owner") == _OWNER else None


def _check_own_files(folder: Path) -> None:
    """三個檔都要是這個使用者自己的普通檔：連結讀得到的內容再對，也不是這裡存下來的那一份。"""
    for name in sorted(_ENTRY_FILES):
        try:
            status = (folder / name).lstat()
        except OSError as exc:
            raise FixedModelError(f"快取的 {name} 讀不到（{type(exc).__name__}）") from exc
        if stat.S_ISLNK(status.st_mode):
            raise FixedModelError(f"快取的 {name} 是連結，可能連到別處")
        if not stat.S_ISREG(status.st_mode) or status.st_uid != os.getuid():
            raise FixedModelError(f"快取的 {name} 不是這個使用者自己的普通檔")


def _verified(folder: Path, key: CacheKey) -> FixedModel:
    """整份讀回重驗：檔案是不是自己的、歸屬、鍵、格式自己的全部摘要、軸。任何一項不合就丟 :class:`FixedModelError`。"""
    _check_own_files(folder)
    owner = _read_owner(folder)
    if owner is None or owner.get("key") != key.digest or owner.get("inputs") != asdict(key):
        raise FixedModelError("快取的歸屬或鍵對不上")
    model = load_fixed_model(folder)
    wrong = _mismatch(model, key)
    if wrong is not None or model.digest != owner.get("model_digest"):
        raise FixedModelError(f"快取的內容不是這一題（{wrong or '模型摘要'}）")
    return model


def lookup(key: CacheKey, root: ManagedRoot | None) -> Lookup:
    """只讀的查找。沒有、壞了、錯鍵或正在被換掉都回沒有；不建資料夾，也不清任何東西。"""
    if root is None:
        return Lookup(None, "沒有安全的受管根")
    try:
        place = checked_directory(root.path) / key.digest
        if not (place.is_symlink() or place.exists()):
            return Lookup(None, "磁碟上沒有這一題")
        _check_layer(place, "快取那一份")
        lease = _flock(place / OWNER_NAME, exclusive=False)
    except (UnsafeRootError, OSError) as exc:
        return Lookup(None, str(exc) if isinstance(exc, UnsafeRootError) else f"快取讀不到（{type(exc).__name__}）")
    if lease is None:
        return Lookup(None, "快取正在被換掉")
    try:
        model = _verified(place, key)
    except FixedModelError as exc:
        os.close(lease)
        return Lookup(None, f"磁碟上那一份不能用：{exc}")
    except BaseException:
        os.close(lease)
        raise
    return Lookup(HeldModel(model, "disk", "命中磁碟快取，整份摘要與軸核過", lease), "")


# ---- 寫入與回收：只有握著寫入鎖的人進得來 ----

@contextmanager
def _writer_lock(folder: Path) -> Iterator[None]:
    try:
        descriptor = _flock(folder / LOCK_NAME, exclusive=True, create=True)
    except OSError as exc:
        raise _NotStored(f"寫入鎖開不了（{type(exc).__name__}）") from exc
    if descriptor is None:
        raise _NotStored("別的行程正在寫快取")
    try:
        yield
    finally:
        os.close(descriptor)


def _discard(folder: Path) -> None:
    """刪一份已經證明是自己的資料夾：只刪認得的檔名，裡面多了東西就停在非空的資料夾，不往下硬刪。"""
    if not folder.is_dir() or folder.is_symlink():
        return
    for name in (ARRAYS_NAME, MANIFEST_NAME, OWNER_NAME):
        (folder / name).unlink(missing_ok=True)
    folder.rmdir()


def _own_files_only(folder: Path) -> bool:
    return not folder.is_symlink() and folder.is_dir() and all(
        path.name in _ENTRY_FILES and stat.S_ISREG(path.lstat().st_mode) for path in folder.iterdir())


def _discard_staging(staging: Path) -> None:
    for path in tuple(staging.iterdir()):
        if path.name != OWNER_NAME:
            _discard(path)
    _discard(staging)


def _reclaim_staging(staging: Path, *, may_clean: bool) -> None:
    """上一個寫入者半路死掉留下的暫存夾。寫入鎖在自己手上，所以一定沒有人在用；只收證明得了的。"""
    children = [path for path in staging.iterdir() if path.name != OWNER_NAME]
    if (children or (staging / OWNER_NAME).exists()) and (
            _read_owner(staging) is None or any(not _KEY_SHAPE.fullmatch(path.name) or not _own_files_only(path) for path in children)):
        raise _NotStored("暫存夾裡有證明不了是自己的東西")
    if not may_clean:
        raise _NotStored("上次寫到一半的暫存還在，沒有清理授權")
    _discard_staging(staging)


def _reclaim_entry(entry: Path, *, may_clean: bool) -> None:
    if _KEY_SHAPE.fullmatch(entry.name) and entry.is_dir() and not entry.is_symlink() and may_clean and not any(entry.iterdir()):
        entry.rmdir()  # 上次回收到最後一步才死掉：空的資料夾，刪了不會丟任何東西
        return
    owner = _read_owner(entry) if _KEY_SHAPE.fullmatch(entry.name) and _own_files_only(entry) else None
    if owner is None:
        raise _NotStored("快取資料夾裡有證明不了是自己的東西")
    if not may_clean:
        raise _NotStored("磁碟上已有一份舊的，沒有清理授權")
    lease = _flock(entry / OWNER_NAME, exclusive=True)
    if lease is None:
        raise _NotStored("舊的那一份還在使用中")
    try:
        _discard(entry)
    finally:
        os.close(lease)


def _entry_bytes(folder: Path) -> int:
    return sum(path.lstat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink())


def _require_space(folder: Path, need: int, old: Mapping[Path, int]) -> None:
    """可用空間（含等一下要回收的舊份）放得下暫存那一份才開始；量不到就不寫。"""
    try:
        free = shutil.disk_usage(folder).free
    except OSError as exc:
        raise _NotStored(f"量不到磁碟可用空間（{type(exc).__name__}）") from exc
    if free + sum(old.values()) < need:
        raise _NotStored(f"磁碟可用空間不夠：要 {need} 位元組")


def _sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(folder: Path, key: CacheKey, model: FixedModel) -> None:
    """唯一的暫存夾 → 整份讀回核過 → 一次換名。中途任何一步不成就收掉自己的暫存，正式位置從頭到尾看不到半份。"""
    staging, limit = folder / STAGING_NAME, serialized_bytes(model)
    staged = staging / key.digest
    try:
        staging.mkdir(mode=0o700)
        (staging / OWNER_NAME).write_text(_owner_text(key, None), encoding="utf-8")
        save_fixed_model(model, staged)
        size = _entry_bytes(staged)
        if size > limit:
            raise _NotStored(f"存出來 {size} 位元組，超過單份上限 {limit}")
        (staged / OWNER_NAME).write_text(_owner_text(key, model), encoding="utf-8")
        if _verified(staged, key).digest != model.digest:
            raise FixedModelError("模型摘要不同")
        for name in sorted(_ENTRY_FILES):
            _sync(staged / name)
        _sync(staged)
        staged.rename(folder / key.digest)
        _sync(folder)
    except FixedModelError as exc:
        raise _NotStored(f"暫存那一份核不過，沒有發布：{exc}") from exc
    except OSError as exc:
        raise _NotStored(f"寫快取失敗（{type(exc).__name__}）") from exc
    finally:
        if staging.is_dir():
            _discard_staging(staging)


def _store(key: CacheKey, model: FixedModel, root: ManagedRoot) -> None:
    folder = _made_directory(root.path)
    with _writer_lock(folder):
        entries = [path for path in folder.iterdir() if path.name != LOCK_NAME]
        place = folder / key.digest
        if place in entries:
            try:
                _verified(place, key)
            except (FixedModelError, OSError):
                pass  # 壞的那一份照舊份回收，下面重寫
            else:
                return  # 等鎖的時候別人已經發布同一份
        _require_space(folder, serialized_bytes(model) + 2 * len(_owner_text(key, model).encode("utf-8")),
                       {path: _entry_bytes(path) for path in entries})
        for path in entries:
            (_reclaim_staging if path.name == STAGING_NAME else _reclaim_entry)(path, may_clean=root.may_clean)
        _publish(folder, key, model)


def hold_fixed_model(key: CacheKey, build: Callable[[], FixedModel], root: ManagedRoot | None) -> HeldModel:
    """命中就用磁碟那一份，不然建一份；能安全落盤才落。回來的那一份用完要 :meth:`~HeldModel.close`。

    ``build`` 交來的不是這把鍵的那一題就停：那是接線錯，不是快取的事。"""
    found = lookup(key, root)
    if found.held is not None:
        return found.held
    model = build()
    wrong = _mismatch(model, key)
    if wrong is not None:
        raise ValueError(f"建出來的固定模型不是這一題：{wrong}對不上")
    if root is None:
        return HeldModel(model, "built", f"只用記憶體：{found.reason}", None)
    try:
        _store(key, model, root)
    except (_NotStored, UnsafeRootError) as exc:
        return HeldModel(model, "built", f"只用記憶體：{exc}", None)
    except OSError as exc:
        return HeldModel(model, "built", f"只用記憶體：寫快取失敗（{type(exc).__name__}）", None)
    stored = lookup(key, root)
    if stored.held is None:
        return HeldModel(model, "built", f"只用記憶體：{stored.reason}", None)
    lease, stored.held._lease = stored.held._lease, None
    return HeldModel(model, "built", "這次建的，已核過並存進磁碟", lease)
