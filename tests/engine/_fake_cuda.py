"""沒有顯卡的機器上跑 ``gpu_resident_sweep`` 用的假 CUDA：cuda-core、cuda-bindings、nvmath 的 cuDSS 與 cuSPARSE 四樣，介面照真的綁定。

「顯存」是一般記憶體，所以產品交出去的每一個裸位址都看得見：配的時候前後加護欄、內容填非數字，放掉之後位址不再借人，誰拿放掉的或
不是起點的位址來用當場就報。這條執行緒沒有切到這張卡就叫程式庫，也當場報。**卡上的工作先排隊、等到同步才做**：忘了等就讀主機那一塊，讀到的是舊的；還有工作在排就放顯存，也會報。

核心是**真的那一份原始碼**，用 g++ 編：乘加准不准併成一步照產品給的編譯選項，每個參數是位址、整數還是小數也逐個核（真的 cuda-core 只管
塞進去）。cuDSS 換成 scipy 的單精度分解，cuSPARSE 換成 scipy 的矩陣乘法：**只證明接線、記憶體與修正規則，不證明真卡的數字**，
那兩份在 ``slow_gpu_resident_card.py`` 與 ``slow_gpu_adjoint_card.py``。``CSR_ALG2`` 在這裡每次都差在末位，因為官方文件不保證它可以重現。

用錯的地方除了丟錯，還會記在 :attr:`FakeCuda.misuses`：產品會把求解途中的錯包起來，考卷要另外核這一格是空的。
"""
from __future__ import annotations

import ctypes
import enum
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import SuperLU, splu

type Single = NDArray[np.complex64]

_GUARD, _ALIGN = 256, 256
_ANYWHERE = frozenset({"Device", "set_current", "Program", "compile", "放掉編譯"})  # 還沒切到這張卡也能叫的
_BEFORE = """
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>
#define __global__
#define __device__
#define __forceinline__ inline
struct double2 { double x, y; };
struct double4 { double x, y, z, w; };
struct float2 { float x, y; };
static inline double2 make_double2(double x, double y) { return {x, y}; }
static inline double4 make_double4(double x, double y, double z, double w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
struct Place { unsigned int x; };
static thread_local Place blockIdx, threadIdx, blockDim;
"""
_AFTER = """
template <class A> static bool take(char kind, uint64_t word, A& out) {
    static_assert(sizeof(A) == 8, "cuda-core hands every int and float over as eight bytes");
    std::memcpy(&out, &word, 8);
    return kind == (std::is_pointer_v<A> ? 'p' : std::is_floating_point_v<A> ? 'd' : 'i');
}
template <class... A, std::size_t... I>
static int spread(void (*kernel)(A...), long long grid, unsigned block, const char* kinds, const uint64_t* words, int count, std::index_sequence<I...>) {
    if (count != (int)sizeof...(A)) return 1;
    std::tuple<A...> held;
    if (!(take(kinds[I], words[I], std::get<I>(held)) && ...)) return 2;
    blockDim.x = block;
    for (long long b = 0; b < grid; ++b)
        for (unsigned t = 0; t < block; ++t) {
            blockIdx.x = (unsigned)b; threadIdx.x = t;
            kernel(std::get<I>(held)...);
        }
    return 0;
}
template <class... A>
static int start(void (*kernel)(A...), long long grid, unsigned block, const char* kinds, const uint64_t* words, int count) {
    return spread(kernel, grid, block, kinds, words, count, std::index_sequence_for<A...>{});
}
"""


@lru_cache(maxsize=None)
def compiled(source: str, fma: bool, loose: bool = False) -> ctypes.CDLL:
    """真的核心原始碼編成處理器的程式庫；``fma`` 是准不准把乘加併成一步（顯卡編譯器預設准），``loose`` 是准不准把加減重排、約分。

    快速數學只開重排這幾個，不開整包：整包會連帶把這個行程的極小數全部當零，別的考卷跟著變。"""
    names = re.findall(r'extern "C" __global__ void (\w+)\(', source)
    exports = "\n".join(f'extern "C" int start_{name}(long long g, unsigned b, const char* k, const uint64_t* w, int n) '
                        f"{{ return start({name}, g, b, k, w, n); }}" for name in names)
    contract = ["-mfma", "-ffp-contract=fast"] if fma else ["-ffp-contract=off"]
    contract += ["-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"] * loose
    with tempfile.TemporaryDirectory(prefix="aosr-kernels-") as folder:
        code, library = Path(folder) / "kernels.cpp", Path(folder) / "kernels.so"
        code.write_text(_BEFORE + source + _AFTER + exports, encoding="utf-8")
        done = subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", *contract, str(code), "-o", str(library)],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"核心編不過：{done.stderr}")
        return ctypes.CDLL(str(library))


class Misuse(AssertionError):
    """真的卡會默默讀寫到別人的記憶體、或行為沒有定義的用法。"""


class LibraryFailure(Exception):
    """排定的失敗；真的 cuDSSError、cuSPARSEError 也直接繼承 Exception。"""


@dataclass(eq=False)
class Block:
    """一塊假顯存：前後各一段護欄。"""

    size: int
    raw: NDArray[np.uint8] = field(init=False)
    offset: int = field(init=False)

    def __post_init__(self) -> None:
        self.raw = np.full(self.size + 2 * _GUARD + _ALIGN, 0xA5, dtype=np.uint8)
        self.offset = _GUARD + (-(self.raw.ctypes.data + _GUARD)) % _ALIGN
        self.raw[self.offset:self.offset + self.size] = 0xFF  # 當成小數讀就是非數字：沒寫過就拿來用，答案會壞掉

    @property
    def address(self) -> int:
        return self.raw.ctypes.data + self.offset

    @property
    def intact(self) -> bool:
        return bool(np.all(self.raw[:self.offset] == 0xA5) and np.all(self.raw[self.offset + self.size:] == 0xA5))

    def view[Scalar: np.generic](self, dtype: type[Scalar], count: int) -> NDArray[Scalar]:
        return self.raw[self.offset:self.offset + count * np.dtype(dtype).itemsize].view(dtype)


class CudaError(enum.IntEnum):
    cudaSuccess = 0
    cudaErrorMemoryAllocation = 2
    cudaErrorUnknown = 999


class CopyKind(enum.IntEnum):
    cudaMemcpyHostToDevice = 1
    cudaMemcpyDeviceToHost = 2


class FakeCuda:
    """一張假卡的全部狀態。``fail_at`` 排定第幾次叫程式庫時失敗；``spoil`` 可以弄壞 cuDSS 的解（第幾次回代由 1 起，每頻重數）。"""

    def __init__(self) -> None:
        self.blocks: dict[int, Block] = {}
        self.retired: list[Block] = []
        self.handles: dict[int, tuple[str, object]] = {}
        self.refused: list[str] = []
        self.misuses: list[str] = []
        self.calls: list[str] = []
        self.kernels: list[str] = []
        self.options: list[dict[str, object]] = []
        self.algorithms: list[int] = []
        self.queue: list[Callable[[], None]] = []
        self.fail_at: int | None = None
        self.fail_on: str | None = None
        self.full_after: int | None = None
        self.spoil: Callable[[Single, int], Single] | None = None
        self.live_bytes = self.peak_bytes = 0
        self.current = False  # 這條執行緒現在是不是切在這張卡；考卷設成 False 就是別的程式庫換走了
        self.core, self.runtime, self.cudss, self.cusparse = FakeCore(self), FakeRuntime(self), FakeCudss(self), FakeCusparse(self)
        self._next = 1000

    # ---- 共用 ----
    def misuse(self, what: str) -> Misuse:
        self.misuses.append(what)
        return Misuse(what)

    def broken(self, name: str) -> bool:
        """記一次呼叫，並回它是不是排定要失敗的那一次。"""
        self.calls.append(name)
        if not self.current and name not in _ANYWHERE:
            raise self.misuse(f"沒切到這張卡就叫 {name}")
        return len(self.calls) == self.fail_at or name == self.fail_on

    def reach(self, name: str) -> None:
        if self.broken(name):
            raise LibraryFailure(f"排定在 {name} 失敗")

    def open(self, kind: str, thing: object) -> int:
        self._next += 1
        self.handles[self._next] = kind, thing
        return self._next

    def held(self, handle: int, kind: str) -> object:
        found = self.handles.get(handle)
        if found is None or found[0] != kind:
            raise self.misuse(f"{handle} 不是開著的 {kind}：{found}")
        return found[1]

    def shut(self, handle: int, kind: str) -> None:
        self.held(handle, kind)
        self.idle(f"放掉{kind}")
        del self.handles[handle]
        if self.broken(f"放掉{kind}"):
            self.refused.append(kind)
            raise LibraryFailure(f"排定放不掉 {kind}")

    def idle(self, what: str) -> None:
        if self.queue:
            raise self.misuse(f"{what}時還有 {len(self.queue)} 件工作在排")

    def block(self, address: int, nbytes: int | None = None) -> Block:
        """``address`` 要剛好是一塊還活著的顯存的起點；有給 ``nbytes`` 就要剛好那麼長。"""
        found = self.blocks.get(address)
        if found is None:
            raise self.misuse(f"{address:#x} 不是任何一塊活著的顯存的起點")
        if nbytes is not None and found.size != nbytes:
            raise self.misuse(f"那一塊是 {found.size} 位元組，被當成 {nbytes} 用")
        return found

    def alive(self, *blocks: Block) -> None:
        for block in blocks:
            if self.blocks.get(block.address) is not block:
                raise self.misuse("描述裡記的那一塊已經放掉")

    def drain(self) -> None:
        while self.queue:
            work = self.queue.pop(0)
            try:
                work()
            except BaseException:
                self.queue.clear()
                raise
        if not all(block.intact for block in self.blocks.values()):
            raise self.misuse("有一塊顯存的護欄被寫壞：讀寫超出範圍")

    @property
    def leaks(self) -> list[str]:
        return [f"顯存 {block.size}" for block in self.blocks.values()] + [kind for kind, _ in self.handles.values()] + [
            "還在排的工作"] * len(self.queue)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        modules = cast("dict[str, object]", sys.modules)
        bindings, nvbindings = _Package(runtime=self.runtime), _Package(cudss=self.cudss, cusparse=self.cusparse)
        for name, module in {
                "cuda": _Package(core=self.core, bindings=bindings), "cuda.core": self.core, "cuda.bindings": bindings,
                "cuda.bindings.runtime": self.runtime, "nvmath": _Package(bindings=nvbindings), "nvmath.bindings": nvbindings,
                "nvmath.bindings.cudss": self.cudss, "nvmath.bindings.cusparse": self.cusparse}.items():
            monkeypatch.setitem(modules, name, module)


class _Package:
    def __init__(self, **members: object) -> None:
        for name, member in members.items():
            setattr(self, name, member)


# ---- cuda.bindings.runtime ----

class FakeRuntime:
    cudaError_t, cudaMemcpyKind = CudaError, CopyKind

    def __init__(self, fake: FakeCuda) -> None:
        self._fake = fake

    def cudaMalloc(self, size: int) -> tuple[CudaError, int | None]:
        fake = self._fake
        if fake.broken("cudaMalloc"):
            return CudaError.cudaErrorUnknown, None
        if fake.full_after is not None and fake.live_bytes + size > fake.full_after:
            return CudaError.cudaErrorMemoryAllocation, None
        if size < 1:
            raise fake.misuse("配了零位元組")
        block = Block(size)
        fake.blocks[block.address] = block
        fake.live_bytes += size
        fake.peak_bytes = max(fake.peak_bytes, fake.live_bytes)
        return CudaError.cudaSuccess, block.address

    def cudaFree(self, address: int) -> tuple[CudaError]:
        fake = self._fake
        block = fake.block(address)
        fake.idle("放顯存")
        if not block.intact:
            raise fake.misuse("護欄被寫壞")
        del fake.blocks[address]
        fake.live_bytes -= block.size
        fake.retired.append(block)  # 留著不還系統：同一個位址不會再配給別人，放掉之後再用一定抓得到
        if fake.broken("cudaFree"):
            fake.refused.append("顯存")
            return (CudaError.cudaErrorUnknown,)
        return (CudaError.cudaSuccess,)

    def cudaMemcpyAsync(self, to: int, source: int, count: int, kind: int, stream: int) -> tuple[CudaError]:
        fake = self._fake
        fake.held(stream, "工作序列")
        up = kind == CopyKind.cudaMemcpyHostToDevice
        block, host = fake.block(to if up else source, count), source if up else to
        if fake.broken("cudaMemcpyAsync"):
            return (CudaError.cudaErrorUnknown,)

        def copy() -> None:
            fake.alive(block)
            ctypes.memmove(block.address if up else host, host if up else block.address, count)

        fake.queue.append(copy)
        return (CudaError.cudaSuccess,)


# ---- cuda.core ----

class FakeStream:
    def __init__(self, fake: FakeCuda) -> None:
        self._fake, self.handle = fake, fake.open("工作序列", None)

    def sync(self) -> None:
        self._fake.held(self.handle, "工作序列")
        if self._fake.broken("同步"):
            self._fake.queue.clear()  # 卡壞了：排著的不會再做
            raise LibraryFailure("排定在 同步 失敗")
        self._fake.drain()

    def close(self) -> None:
        self._fake.shut(self.handle, "工作序列")


class FakeDevice:
    arch = "86"

    def __init__(self, fake: FakeCuda) -> None:
        self._fake = fake

    def set_current(self) -> None:
        self._fake.reach("set_current")
        self._fake.current = True

    def create_stream(self) -> FakeStream:
        self._fake.reach("create_stream")
        return FakeStream(self._fake)


@dataclass(frozen=True)
class FakeKernel:
    library: ctypes.CDLL
    name: str


class FakeModule:
    def __init__(self, library: ctypes.CDLL) -> None:
        self._library = library

    def get_kernel(self, name: str) -> FakeKernel:
        assert hasattr(self._library, f"start_{name}"), name
        return FakeKernel(self._library, name)


@dataclass(frozen=True, eq=False)
class FakeOptions:
    """編譯選項；:meth:`as_bytes` 照真的 cuda-core 換成 NVRTC 的旗標：沒交代的不寫（真的編譯器就用它自己的預設，乘加是准併的）。

    跟真的逐字相同由 ``slow_gpu_adjoint_card.py`` 在有卡的機器上核。"""

    given: dict[str, object]

    def as_bytes(self, backend: str) -> list[bytes]:
        assert backend == "nvrtc"
        names = {"arch": "-arch", "ftz": "--ftz", "prec_sqrt": "--prec-sqrt", "prec_div": "--prec-div", "fma": "--fmad", "std": "--std"}
        assert set(self.given) <= {*names, "use_fast_math"}, self.given
        flags = [f"{flag}={str(self.given[name]).lower() if isinstance(self.given[name], bool) else self.given[name]}"
                 for name, flag in names.items() if name in self.given]
        return [flag.encode() for flag in flags + ["--use_fast_math"] * bool(self.given.get("use_fast_math"))]


class FakeProgram:
    def __init__(self, fake: FakeCuda, code: str, options: FakeOptions) -> None:
        self._fake, self._code, self._options = fake, code, options.given
        self._handle = fake.open("編譯", None)

    def compile(self, target_type: str) -> FakeModule:
        assert target_type == "cubin"
        self._fake.reach("compile")
        loose = bool(self._options.get("use_fast_math"))
        return FakeModule(compiled(self._code, self._options.get("fma") is not False or loose, loose))

    def close(self) -> None:
        self._fake.shut(self._handle, "編譯")


class FakeCore:
    def __init__(self, fake: FakeCuda) -> None:
        self._fake = fake

    def Device(self, device_id: int) -> FakeDevice:
        assert device_id == 0
        self._fake.reach("Device")
        return FakeDevice(self._fake)

    def ProgramOptions(self, **options: object) -> FakeOptions:
        self._fake.options.append(options)
        return FakeOptions(options)

    def Program(self, code: str, code_type: str, options: FakeOptions) -> FakeProgram:
        assert code_type == "c++"
        self._fake.reach("Program")
        return FakeProgram(self._fake, code, options)

    def LaunchConfig(self, *, grid: int, block: int) -> tuple[int, int]:
        assert type(grid) is int and type(block) is int and grid > 0 and block > 0
        return grid, block

    def launch(self, stream: FakeStream, config: tuple[int, int], kernel: FakeKernel, *arguments: int | float) -> None:
        fake = self._fake
        fake.held(stream.handle, "工作序列")
        kinds, words, blocks = "", (ctypes.c_uint64 * len(arguments))(), []
        for place, argument in enumerate(arguments):
            if type(argument) is float:
                kinds += "d"
                words[place] = ctypes.c_uint64.from_buffer_copy(ctypes.c_double(argument)).value
            elif type(argument) is int:
                block = fake.blocks.get(argument)
                kinds += "i" if block is None else "p"
                blocks += [] if block is None else [block]
                words[place] = argument
            else:
                raise fake.misuse(f"{kernel.name} 的第 {place} 個參數是 {type(argument).__name__}")
        fake.reach(kernel.name)
        fake.kernels.append(kernel.name)

        def work() -> None:
            fake.alive(*blocks)
            code = getattr(kernel.library, f"start_{kernel.name}")(ctypes.c_longlong(config[0]), ctypes.c_uint(config[1]), kinds.encode(), words, len(words))
            if code != 0:
                raise fake.misuse(f"{kernel.name} 的參數{'個數不對' if code == 1 else '種類不對（位址、整數、小數）'}：{kinds}")

        fake.queue.append(work)


# ---- nvmath.bindings.cudss ----

class CudssPhase(enum.IntEnum):
    ANALYSIS = 3
    FACTORIZATION = 4
    SOLVE = 1008


class DataType(enum.IntEnum):
    R_32I = 2
    C_32F = 4


class MatrixType(enum.IntEnum):
    SYMMETRIC = 1


class MatrixViewType(enum.IntEnum):
    FULL = 0


class IndexBase(enum.IntEnum):
    ZERO = 0


class Layout(enum.IntEnum):
    COL_MAJOR = 0


@dataclass(eq=False)
class Dense:
    """描述裡記的一塊稠密向量：第 (i, c) 格在 ``i*row + c*column``。"""

    block: Block
    size: int
    columns: int
    row: int
    column: int
    dtype: type[np.complex64 | np.complex128]

    def _places(self) -> NDArray[np.int64]:
        return np.arange(self.size)[:, None] * self.row + np.arange(self.columns)[None, :] * self.column

    def read(self) -> NDArray[np.complex64 | np.complex128]:
        return self.block.view(self.dtype, self.size * self.columns)[self._places()]

    def write(self, values: NDArray[np.generic]) -> None:
        self.block.view(self.dtype, self.size * self.columns)[self._places()] = values


@dataclass(eq=False)
class Sparse:
    blocks: tuple[Block, Block, Block]
    size: int
    count: int
    dtype: type[np.complex64 | np.complex128]

    def read(self) -> csr_matrix[np.complex64 | np.complex128]:
        indptr, indices, values = self.blocks
        return csr_matrix((values.view(self.dtype, self.count).copy(), indices.view(np.int32, self.count).copy(), indptr.view(np.int32, self.size + 1).copy()),
                          shape=(self.size, self.size))


@dataclass(eq=False)
class Factored:
    """cuDSS 的一份分解資料。"""

    planned: bool = False
    pattern: tuple[bytes, bytes] | None = None
    factor: SuperLU | None = None
    solves: int = 0


class FakeCudss:
    Phase, DataType, MatrixType, MatrixViewType, IndexBase, Layout = CudssPhase, DataType, MatrixType, MatrixViewType, IndexBase, Layout

    def __init__(self, fake: FakeCuda) -> None:
        self._fake = fake
        self.phases: list[int] = []
        self._streams: dict[int, int] = {}

    def create(self) -> int:
        self._fake.reach("cudss.create")
        return self._fake.open("cuDSS", None)

    def destroy(self, handle: int) -> None:
        if any(kind.startswith("cuDSS ") for kind, _ in self._fake.handles.values()):
            raise self._fake.misuse("cuDSS 的資料、設定或描述還沒放，就先放了總開關")
        self._fake.shut(handle, "cuDSS")

    def set_stream(self, handle: int, stream: int) -> None:
        self._fake.held(handle, "cuDSS")
        self._fake.held(stream, "工作序列")
        self._fake.reach("cudss.set_stream")
        self._streams[handle] = stream

    def config_create(self) -> int:
        self._fake.reach("cudss.config_create")
        return self._fake.open("cuDSS 設定", None)

    def config_destroy(self, config: int) -> None:
        self._fake.shut(config, "cuDSS 設定")

    def data_create(self, handle: int) -> int:
        self._fake.held(handle, "cuDSS")
        self._fake.reach("cudss.data_create")
        return self._fake.open("cuDSS 資料", Factored())

    def data_destroy(self, handle: int, data: int) -> None:
        self._fake.held(handle, "cuDSS")
        self._fake.shut(data, "cuDSS 資料")

    def matrix_create_csr(self, nrows: int, ncols: int, nnz: int, row_start: int, row_end: int, col_indices: int, values: int, offset_type: int,
                          index_type: int, value_type: int, mtype: int, mview: int, index_base: int) -> int:
        asked = row_end, offset_type, index_type, value_type, mtype, mview, index_base
        if nrows != ncols or asked != (0, DataType.R_32I, DataType.R_32I, DataType.C_32F, MatrixType.SYMMETRIC, MatrixViewType.FULL, IndexBase.ZERO):
            raise self._fake.misuse(f"要完整的對稱矩陣、32 位元位置、複數單精度，收到 {asked}")
        blocks = self._fake.block(row_start, 4 * (nrows + 1)), self._fake.block(col_indices, 4 * nnz), self._fake.block(values, 8 * nnz)
        self._fake.reach("cudss.matrix_create_csr")
        return self._fake.open("cuDSS 描述", Sparse(blocks, nrows, nnz, np.complex64))

    def matrix_create_dn(self, nrows: int, ncols: int, ld: int, values: int, value_type: int, layout: int) -> int:
        if (ld, value_type, layout) != (nrows, DataType.C_32F, Layout.COL_MAJOR):
            raise self._fake.misuse(f"cuDSS 的右側要一欄一欄放、複數單精度，收到 {(ld, value_type, layout)}")
        block = self._fake.block(values, 8 * nrows * ncols)
        self._fake.reach("cudss.matrix_create_dn")
        return self._fake.open("cuDSS 描述", Dense(block, nrows, ncols, 1, ld, np.complex64))

    def matrix_destroy(self, matrix: int) -> None:
        self._fake.shut(matrix, "cuDSS 描述")

    def execute(self, handle: int, phase: int, config: int, data: int, matrix: int, solution: int, rhs: int) -> None:
        fake = self._fake
        fake.held(handle, "cuDSS")
        fake.held(config, "cuDSS 設定")
        if handle not in self._streams:
            raise fake.misuse("cuDSS 沒有指定工作序列")
        held, a = fake.held(data, "cuDSS 資料"), fake.held(matrix, "cuDSS 描述")
        x, b = fake.held(solution, "cuDSS 描述"), fake.held(rhs, "cuDSS 描述")
        assert isinstance(held, Factored) and isinstance(a, Sparse) and isinstance(x, Dense) and isinstance(b, Dense)
        step = CudssPhase(phase)
        fake.reach(f"cudss.{step.name}")
        self.phases.append(step)

        def work() -> None:
            fake.alive(*a.blocks, x.block, b.block)
            self._work(step, held, a, x, b)

        fake.queue.append(work)

    def _work(self, step: CudssPhase, held: Factored, a: Sparse, x: Dense, b: Dense) -> None:
        matrix = a.read()
        pattern = matrix.indptr.tobytes(), matrix.indices.tobytes()
        if step is CudssPhase.ANALYSIS:
            held.pattern, held.planned = pattern, True
            return
        if held.pattern != pattern:
            raise self._fake.misuse("沒排程就分解，或排程之後換了非零位置")
        if step is CudssPhase.FACTORIZATION:
            if not np.all(np.isfinite(matrix.data)):
                raise LibraryFailure("矩陣有非有限數")
            held.factor, held.solves = splu(csc_matrix(matrix)), 0
            return
        if held.factor is None:
            raise self._fake.misuse("還沒分解就回代")
        held.solves += 1
        found = np.asarray(held.factor.solve(np.asarray(b.read(), dtype=np.complex64)), dtype=np.complex64)
        x.write(found if self._fake.spoil is None else self._fake.spoil(found, held.solves))


# ---- nvmath.bindings.cusparse ----

class SpMMAlg(enum.IntEnum):
    CSR_ALG2 = 6
    CSR_ALG3 = 12


class FakeCusparse:
    SpMMAlg = SpMMAlg

    def __init__(self, fake: FakeCuda) -> None:
        self._fake = fake
        self._streams: dict[int, int] = {}
        self._prepared: dict[tuple[int, ...], tuple[Block, bytes]] = {}
        self.prepared, self.products = 0, 0

    def create(self) -> int:
        self._fake.reach("cusparse.create")
        return self._fake.open("cuSPARSE", None)

    def destroy(self, handle: int) -> None:
        self._fake.shut(handle, "cuSPARSE")

    def set_stream(self, handle: int, stream: int) -> None:
        self._fake.held(handle, "cuSPARSE")
        self._fake.held(stream, "工作序列")
        self._fake.reach("cusparse.set_stream")
        self._streams[handle] = stream

    def create_csr(self, rows: int, cols: int, nnz: int, row_offsets: int, col_ind: int, values: int, offsets_type: int, ind_type: int,
                   idx_base: int, value_type: int) -> int:
        if rows != cols or (offsets_type, ind_type, idx_base, value_type) != (2, 2, 0, 5):
            raise self._fake.misuse(f"要 32 位元位置、從 0 起、複數雙精度，收到 {(offsets_type, ind_type, idx_base, value_type)}")
        blocks = self._fake.block(row_offsets, 4 * (rows + 1)), self._fake.block(col_ind, 4 * nnz), self._fake.block(values, 16 * nnz)
        self._fake.reach("cusparse.create_csr")
        return self._fake.open("cuSPARSE 矩陣", Sparse(blocks, rows, nnz, np.complex128))

    def destroy_sp_mat(self, matrix: int) -> None:
        self._fake.shut(matrix, "cuSPARSE 矩陣")

    def create_dn_mat(self, rows: int, cols: int, ld: int, values: int, value_type: int, order: int) -> int:
        if value_type != 5 or (order, ld) not in ((1, rows), (2, cols)):
            raise self._fake.misuse(f"排法跟步距不合，或不是複數雙精度：{(ld, value_type, order)}")
        block = self._fake.block(values, 16 * rows * cols)
        self._fake.reach("cusparse.create_dn_mat")
        return self._fake.open("cuSPARSE 向量", Dense(block, rows, cols, *((1, ld) if order == 1 else (ld, 1)), np.complex128))

    def destroy_dn_mat(self, matrix: int) -> None:
        self._fake.shut(matrix, "cuSPARSE 向量")

    def _checked(self, arguments: tuple[int, ...]) -> tuple[Sparse, Dense, Dense]:
        handle, op_a, op_b, alpha, matrix, given, beta, taken, kind, algorithm = arguments
        self._fake.held(handle, "cuSPARSE")
        if handle not in self._streams:
            raise self._fake.misuse("cuSPARSE 沒有指定工作序列")
        numbers = [ctypes.cast(place, ctypes.POINTER(ctypes.c_double * 2)).contents[:] for place in (alpha, beta)]
        if (op_a, op_b, kind) != (0, 0, 5) or numbers != [[1.0, 0.0], [0.0, 0.0]]:
            raise self._fake.misuse(f"要的是 p = 1·A·u + 0·p，收到 {(op_a, op_b, kind, numbers)}")
        SpMMAlg(algorithm)
        a, u = self._fake.held(matrix, "cuSPARSE 矩陣"), self._fake.held(given, "cuSPARSE 向量")
        p = self._fake.held(taken, "cuSPARSE 向量")
        assert isinstance(a, Sparse) and isinstance(u, Dense) and isinstance(p, Dense)
        return a, u, p

    def sp_mm_buffer_size(self, *arguments: int) -> int:
        self._checked(arguments)
        self._fake.reach("cusparse.sp_mm_buffer_size")
        return 640

    def sp_mm_preprocess(self, *arguments: int) -> None:
        a, u, p = self._checked(arguments[:-1])
        buffer = self._fake.block(arguments[-1], 640)
        self._fake.reach("cusparse.sp_mm_preprocess")
        self.prepared += 1

        def work() -> None:
            self._fake.alive(*a.blocks, u.block, p.block, buffer)
            content = np.random.default_rng(self.prepared).integers(0, 256, 640, dtype=np.uint8)
            buffer.view(np.uint8, 640)[:] = content
            self._prepared[arguments[:-1]] = buffer, content.tobytes()

        self._fake.queue.append(work)

    def sp_mm(self, *arguments: int) -> None:
        a, u, p = self._checked(arguments[:-1])
        buffer, algorithm = self._fake.block(arguments[-1], 640), SpMMAlg(arguments[-2])
        self._fake.reach("cusparse.sp_mm")
        self._fake.algorithms.append(int(algorithm))
        self.products += 1
        turn = self.products

        def work() -> None:
            self._fake.alive(*a.blocks, u.block, p.block, buffer)
            prepared = self._prepared.get(arguments[:-1])
            if prepared is None or prepared[0] is not buffer or prepared[1] != buffer.view(np.uint8, 640).tobytes():
                raise self._fake.misuse("沒做過前處理，或前處理那一塊暫存換過、被寫過")
            product = np.asarray(a.read() @ np.ascontiguousarray(u.read()), dtype=np.complex128)
            p.write(product if algorithm is SpMMAlg.CSR_ALG3 else product * (1.0 + turn * 2.0**-52))

        self._fake.queue.append(work)
