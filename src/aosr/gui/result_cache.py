"""結果頁、逐區結果與比較頁共用的讀回快取，和程式樹雜湊的省算（#2261）。

**為什麼。** 一份結果檔近 18 MB，讀回、重驗再重評要兩秒多、組結果頁資料再半秒多；開一次結果頁，三個入口各讀一次，
切換方案又整份重來。程式樹雜湊每個請求也整套重讀一次。

**結果檔。** 同一版檔案只讀回、重評一次，三個入口拿同一份 :class:`OpenedResult`：

- 哪一版：解析後路徑、修改時間、大小、檔案編號、狀態變更時間（後兩格的理由同 ``search_best.BestCache``：時間與大小
  可以照原樣搬回來，這兩格不行），加上評分登記簿整份內容的雜湊。每次請求都重新量，檔案不在或讀不動照原樣丟出去。
- 讀到一半檔案或登記簿換了：這一次照樣交出讀到的，但不留。出錯（拒收、讀不動）也不留，下一次照樣重讀。
- 交出去的一律先凍起來（:func:`frozen`）：模型本來就不准改，裡面的清單與對照表換成唯讀的，誰也改不到別人那一份。
- 同一版同時有好幾個請求：第一個去讀，其餘等它；別份結果不受影響（總鎖只管登記，不包住讀檔）。
- 只留最近 :data:`CAPACITY` 份；同一個檔換了新版，舊版當場丟掉。

只存「同一份檔案與登記簿算出來一定一樣」的東西。計算狀態、原牆算到哪、設計設定、材料庫、搜尋推薦都每次現讀，不在這裡。

**程式樹雜湊。** :func:`calculation_fingerprint` 跟 :mod:`aosr.reporting.calculation_fingerprint` 那一支同名、同答案；
每次都看過套件裡每支檔的檔案狀態、能力表與精度契約的內容、相依套件版本，跟上次完全一樣才沿用上次的答案。
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import Final, NamedTuple, NoReturn, TypeVar, cast

from packaging.requirements import Requirement
from pydantic import BaseModel

from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.gui.result_view import ResultView
from aosr.reporting import calculation_fingerprint as program
from aosr.reporting.evaluation import LoadedResult
from aosr.reporting.result import SchemeResult

# 一份 18 MB 的結果檔讀回後約佔 95 MB（2026-12-31 本機量）；六份夠兩間房各自的設計、原牆與另外兩份比較對象，合計約 0.6 GB。
CAPACITY: Final = 6
# 一份結果推出來的東西最多留幾樣：結果頁資料一樣，其餘是跟不同原牆的比較。
DERIVED_KEPT: Final = 4
# 程式檔剛改過這麼久以內不沿用雜湊：檔案系統的時間有刻度，同一格刻度裡改兩次、大小又一樣，檔案狀態會分不出來。
SETTLE_NS: Final = 2_000_000_000
_FINGERPRINTS_KEPT: Final = 4

_T = TypeVar("_T")
_PLAIN: Final = frozenset({str, float, int, bool, type(None)})


class FileStamp(NamedTuple):
    """一個檔案現在是哪一版。"""

    mtime_ns: int
    size: int
    inode: int
    ctime_ns: int


def file_stamp(path: Path) -> FileStamp:
    """檔案不在、讀不動照原樣丟出去。"""
    return _stamp(path.stat())


def _stamp(stat: os.stat_result) -> FileStamp:
    return FileStamp(stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns)


def _refuse(self: object, *args: object, **kwargs: object) -> NoReturn:
    raise TypeError("這一份結果是大家共用的，不能就地改；要改請先複製（copy.deepcopy）")


class FrozenDict(dict[object, object]):
    """唯讀的對照表：讀、比較、轉 JSON 都跟 ``dict`` 一樣；複製出來的是一般的 ``dict``。"""

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self) -> tuple[type[dict[object, object]], tuple[dict[object, object]]]:
        return dict, (dict(self),)


class FrozenList(list[object]):
    """唯讀的清單：讀、比較、轉 JSON 都跟 ``list`` 一樣；複製出來的是一般的 ``list``。"""

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = clear = extend = insert = pop = remove = reverse = sort = _refuse

    def __reduce__(self) -> tuple[type[list[object]], tuple[list[object]]]:
        return list, (list(self),)


def frozen(value: _T) -> _T:
    """同樣內容、裡面沒有任何可以就地改的容器；原本那一份不動，沒有東西要換的部分直接沿用。"""
    return cast(_T, _frozen(value))


def _frozen(value: object) -> object:
    if type(value) in _PLAIN or isinstance(value, FrozenDict | FrozenList):
        return value
    if isinstance(value, BaseModel):
        if _all_plain(value.__dict__.values()):
            return value
        changed = {name: new for name, old in value.__dict__.items() if (new := _frozen(old)) is not old}
        if not changed:
            return value
        copied = value.model_copy()
        copied.__dict__.update(changed)  # 內容相同、只換容器：不重驗，也不動「哪幾格有給」的紀錄
        return copied
    if isinstance(value, dict):
        return FrozenDict({key: _frozen(item) for key, item in value.items()})
    if isinstance(value, list):
        return FrozenList(_frozen(item) for item in value)
    if isinstance(value, set):
        return frozenset(value)
    if isinstance(value, tuple):
        if _all_plain(value):
            return value
        items = [_frozen(item) for item in value]
        if all(new is old for new, old in zip(items, value, strict=True)):
            return value
        make = getattr(value, "_make", tuple)  # 具名元組照原本那一種做
        return make(items)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        found = {field.name: getattr(value, field.name) for field in dataclasses.fields(value) if field.init}
        changed = {name: new for name, old in found.items() if (new := _frozen(old)) is not old}
        return dataclasses.replace(value, **changed) if changed else value
    return value


def _all_plain(values: Iterable[object]) -> bool:
    """整串都是數字與字（逐點資料幾乎都是）：一眼看完，不逐個進去。"""
    return _PLAIN.issuperset(map(type, values))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OpenedResult:
    """讀回好的一份結果；``loaded`` 與 :meth:`saved` 都已凍起來，這一層自己的格子也換不掉（``loaded`` 唯讀、不收新屬性）。
    由它推出來的東西（結果頁資料、跟原牆的比較）要用才算，算好留著。"""

    __slots__ = ("_loaded", "_targets", "_registry", "_saved", "_derived", "_lock", "_token")

    def __init__(self, loaded: LoadedResult, targets: Path, registry: str | None = None) -> None:
        self._loaded = frozen(loaded)
        self._targets = targets
        self._registry = registry if registry is not None else _digest(targets)
        self._saved: SchemeResult | None = None
        self._derived: OrderedDict[tuple[str, object], object] = OrderedDict()
        self._lock = Lock()
        self._token = object()  # 只認得出「就是這一次讀回」，不抓著整份

    @property
    def loaded(self) -> LoadedResult:
        return self._loaded

    def view(self, build: Callable[..., ResultView]) -> ResultView:
        """這一份的結果頁資料；``build`` 就是 ``build_result_view``。拒收照原樣丟出去、不留。"""
        return self.derived("view", lambda: build(self.loaded.result, quality_targets_path=self._targets))

    def derived(self, name: str, make: Callable[[], _T], *, other: OpenedResult | None = None) -> _T:
        """由這一份（加上 ``other`` 那一份）與評分登記簿算出來、別的都不看的東西；同一份只算一次。

        ``make`` 裡不要再去拿別份的 ``derived``：兩份互相等會卡住，要用的先拿好。"""
        key = (name, None if other is None else other._token)
        with self._lock:
            if key in self._derived:
                self._derived.move_to_end(key)
                return cast(_T, self._derived[key])
            made = frozen(make())
            # 讀回之後登記簿才換：這一份是照新的登記簿算的，跟這一格記的不是同一版，不留。
            if _digest(self._targets) == self._registry:
                self._derived[key] = made
                while len(self._derived) > DERIVED_KEPT:
                    self._derived.popitem(last=False)
            return made

    def saved(self) -> SchemeResult | None:
        """照存檔讀的那一份：候選包是存下的、不是現在重評的。跟直接讀檔一樣要過全部核對；過不了回 ``None``，由呼叫端重讀拿原因。"""
        with self._lock:
            if self._saved is None and (stored := self.loaded.stored_candidate) is not None:
                result = self.loaded.result
                parts = {name: getattr(result, name) for name in SchemeResult.model_fields}
                try:
                    # 重驗會把方案那幾格重建成一般的對照表與清單：跟 loaded 一樣凍好才留、才交出去。
                    self._saved = frozen(SchemeResult.model_validate({**parts, "candidate": stored}))
                except ValueError:
                    return None
            return self._saved


class _Key(NamedTuple):
    path: Path
    targets: Path
    stamp: FileStamp
    registry: str


class ResultCache:
    """最近打開的幾份結果，每個網頁伺服器自己一份。"""

    def __init__(self, capacity: int = CAPACITY) -> None:
        if capacity < 1:
            raise ValueError("快取容量必須為正整數")
        self.capacity = capacity
        self._items: OrderedDict[_Key, OpenedResult] = OrderedDict()
        self._busy: dict[_Key, tuple[Lock, int]] = {}
        self._lock = Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def open(self, path: Path, targets: Path, load: Callable[[Path, Path], LoadedResult]) -> OpenedResult:
        """這一版讀過就拿現成的，沒有才叫 ``load``。"""
        key = self._key(path, targets)
        found = self._get(key)
        if found is not None:
            return found
        with self._alone(key):
            found = self._get(key)  # 等的時候前一個已經讀好了
            if found is not None:
                return found
            opened = OpenedResult(load(path, targets), targets, key.registry)
            if self._key(path, targets) == key:
                self._keep(key, opened)
            return opened

    def ready(self, path: Path, targets: Path) -> OpenedResult | None:
        """這一版已經讀好（或別的請求正在讀，等它）就拿；都沒有回 ``None``，不自己去讀。檔案不在照原樣丟出去。"""
        key = self._key(path, targets)
        found = self._get(key)
        if found is not None:
            return found
        with self._lock:
            reading = key in self._busy
        if not reading:
            return None
        with self._alone(key):
            return self._get(key)

    @staticmethod
    def _key(path: Path, targets: Path) -> _Key:
        return _Key(path.resolve(), targets.resolve(), file_stamp(path), _digest(targets))

    def _get(self, key: _Key) -> OpenedResult | None:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def _keep(self, key: _Key, opened: OpenedResult) -> None:
        with self._lock:
            for old in [item for item in self._items if item[:2] == key[:2]]:
                del self._items[old]
            self._items[key] = opened
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)

    @contextmanager
    def _alone(self, key: _Key) -> Iterator[None]:
        """同一版一次只放一個進去；最後一個離開時把那把鎖收掉。"""
        with self._lock:
            lock, waiting = self._busy.get(key, (Lock(), 0))
            self._busy[key] = (lock, waiting + 1)
        try:
            with lock:
                yield
        finally:
            with self._lock:
                lock, waiting = self._busy[key]
                if waiting == 1:
                    del self._busy[key]
                else:
                    self._busy[key] = (lock, waiting - 1)


class _ProgramState(NamedTuple):
    """雜湊吃的每一樣東西現在是哪一版。"""

    files: tuple[tuple[str, FileStamp], ...]
    named: tuple[str, ...]  # 另外點名的能力表與精度契約：只有兩支小檔，直接看內容
    dependencies: tuple[tuple[str, str], ...]

    def settled(self) -> bool:
        return max((stamp.ctime_ns for _, stamp in self.files), default=0) < time.time_ns() - SETTLE_NS


_fingerprints: OrderedDict[tuple[Path, Path], tuple[_ProgramState, str]] = OrderedDict()
_fingerprints_lock = Lock()


def _tree_files(folder: Path, *, top: bool = True) -> Iterator[tuple[str, FileStamp]]:
    """跟真的那一支收同一批檔：最上層的 gui 與每一層的 ``__pycache__`` 不收。"""
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name == "__pycache__" or (top and entry.name == "gui"):
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from _tree_files(Path(entry.path), top=False)
            elif entry.is_file():
                yield entry.path, _stamp(entry.stat())


def _dependency_versions() -> tuple[tuple[str, str], ...]:
    """相依套件現在裝的版本；沒裝的（選用的那幾個）記空的。真的那一支要哪幾個由它自己挑，這裡全看只會多算、不會漏。"""
    found: list[tuple[str, str]] = []
    for text in metadata.distribution(program.DIST_NAME).requires or ():
        try:
            found.append((text, metadata.version(Requirement(text).name)))
        except metadata.PackageNotFoundError:
            found.append((text, ""))
    return tuple(found)


def _program_state(root: Path, capabilities_path: Path) -> _ProgramState:
    named = tuple(_digest(path) for path in (capabilities_path, default_precision_contracts_path()))
    return _ProgramState(tuple(sorted(_tree_files(root))), named, _dependency_versions())


def calculation_fingerprint(*, capabilities_path: Path, package_root: Path | None = None) -> str:
    """跟 :func:`aosr.reporting.calculation_fingerprint.calculation_fingerprint` 同一個答案；什麼都沒動過就不重讀內容。"""
    def measure() -> str:
        return program.calculation_fingerprint(capabilities_path=capabilities_path, package_root=package_root)

    root = package_root if package_root is not None else Path(program.__file__).resolve().parents[1]
    if not root.is_dir():
        return measure()  # 照真的那一支講原因
    state = _program_state(root, capabilities_path)
    key = (root, capabilities_path)
    with _fingerprints_lock:
        known = _fingerprints.get(key)
        if known is not None and known[0] == state:
            _fingerprints.move_to_end(key)
            return known[1]
    found = measure()
    if state.settled() and _program_state(root, capabilities_path) == state:
        with _fingerprints_lock:
            _fingerprints[key] = (state, found)
            _fingerprints.move_to_end(key)
            while len(_fingerprints) > _FINGERPRINTS_KEPT:
                _fingerprints.popitem(last=False)
    return found
