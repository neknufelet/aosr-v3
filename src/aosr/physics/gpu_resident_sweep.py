"""固定薄層直解全程留在顯存的掃頻（#2221）：組裝、單精度分解與回代、雙精度殘差修正都在卡上原地做完，只把收下的解拉回主機。
要導數的那一次連伴隨縮約也在卡上就地做完（#2226），整份解不拉回來。

:mod:`aosr.physics.fem_slabs` 那一條每頻都把矩陣、右側、殘差在主機與顯卡之間搬來搬去，修正也在處理器算；大房的時間大半花在那裡。
這一支只換「在哪裡算」，規則一條都沒改，而且跟它共用同一份：

- 矩陣　倍率與 ``k²`` 由 :meth:`~aosr.physics.fem_slabs.SlabSystem.numbers` 在處理器算好才送上卡，核心照同一個次序加，跟
  :class:`~aosr.physics.fem_slabs.ReusedSystem` 逐位相同。前提是編譯時不准把乘加併成一步（``fma=False``），也不開快速數學。
- 收不收　:func:`~aosr.physics.fem_slabs.refine`：至少修一步、修到目標、最多幾步、超過上限就拒。
- 縮放　全部右側共用同一個最大值，跟原來一樣；分解照樣吃完整的對稱矩陣（不是只給上三角）。

**交出去的殘差一定是拿交出去的那個解、用雙精度重算的。** 矩陣乘解用 cuSPARSE 的 ``CSR_ALG3``、一列一個自由度：官方文件只對這一種保證
重跑逐位相同。長度分兩層固定段落相加，重跑也相同。cuDSS 自己不保證逐位重現，所以整條的解每次可以差在末位，殘差照樣過得了同一把尺。

**顯卡的程式庫只收裸位址，長短、型別、排法錯了都不會講，只會讀寫到別人的記憶體。** 所以位址不單獨在外面流動：每一塊都是
:class:`DeviceArray`，每次要交出去都先過 :meth:`Card.places`，核它還活著、是這張卡的、型別形狀排法剛好、要寫的不疊到要讀的。
固定模型裡的非零位置更是程式庫照著去讀寫的，所以第一次上卡之前從頭核過一次（:meth:`~aosr.physics.fem_slabs.FixedParts.check`）。

**拿到的東西全部登記在 :class:`Scope`**，照相反次序放掉，一個放不掉不擋其他的；建到一半出事也走同一條，往外丟的是原本那個錯
（:func:`_given_back`）。登記的那一格先備好才去拿（:meth:`Scope.take`），收的時候也不再臨時排：主機記憶體不夠，正是要收的時候。
分兩段壽命：固定模型跟著整個掃頻，右側與解跟著欄數（只求值跟求值加伴隨的欄數不同，一變就先放再建，兩份分解不同時佔顯存）。

**按中斷可以落在任何一條 Python 指令前面。** 所以拿到與記下是同一次呼叫、拿掉與放掉也是（:func:`_fetch`、:func:`_hand_back`），中間沒有
指令可以插；收尾的每一步都做成可以接著做，被打斷就再叫一次（:func:`_insist`）。卡上還有工作在排的時候一塊都不放：先等到做完
（:meth:`Card.settle`），等不到就整張卡隔離、留到行程結束，不拿還在讀寫的記憶體去還，也不再收新的配置、編譯與工作（:meth:`Card._usable`）。

**伴隨縮約 ``uᵀ S_k w``（:class:`Contraction`）用兩個雙精度數接起來加**（高位＋低位，約 106 位）。貼牆的薄片每一項約 1、加總只剩千萬
分之一，直接用雙精度加會丟掉七位，顯卡上又沒有處理器那種 80 位元可用。做法是把每一次加、乘的捨入誤差原樣量出來、另外累加；兩段乘法
與小段合併都要帶著低位走，中間不准先收回雙精度。這整套靠「加完再減回來」，編譯器一重排或約分就全垮，併乘加也會改掉低位，所以編之前先核
真正交出去的旗標（:func:`_require_strict`）。每一格只由一條緒寫、加的次序由排好的表固定，跟卡怎麼排班無關：同一份解重跑逐位相同。

顯卡的套件是選用依賴、雲端不裝：全部等到真的要解第一題才載入。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import starmap
from operator import itemgetter, methodcaller
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics.fem_adjoint import BasisBlock, DirectContractError
from aosr.physics.fem_slabs import (
    BackendSettings, DirectSolveError, FixedParts, SlabSystem, SolvedColumns, SolverBackend, _check_places, _index_type, _require, named_failure,
    record_steps, refine, require_unregistered, require_within,
)
from aosr.physics.fem_sweep import FemDeviceUnavailable, GpuSweep

# ---- 卡上跑的核心 ----

# 兩層固定段落：第一層幾列一段、第二層幾段一組。段界不看卡、不看緒數，所以重跑逐位相同；剩下的幾十個數字由處理器收尾。
_SPAN, _GROUP = 64, 96
_BLOCK = 256
_KERNEL_NAMES = ("assemble", "lower_matrix", "lower_columns", "raise_columns", "residual_parts", "gather_parts")
_EACH = r"""
typedef long long i64;
#define EACH(n) const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (t >= (n)) return
"""

# 雙精度的向量一列一個自由度：第 (i, c) 格在 i*columns + c。單精度那兩塊給 cuDSS，一欄一欄放：在 c*size + i。
_KERNELS = f"#define SPAN {_SPAN}\n#define GROUP {_GROUP}\n" + _EACH + r"""
// A = K - k2*M + sum_k w_k*S_k。每個非零格只加自己的，係數由小到大；倍率的那一部剛好是零就跳過，跟處理器那一支相同。
extern "C" __global__ void assemble(i64 held, const double* stiffness, const double* mass, const int* offsets, const int* owners,
                                    const double* entries, const double2* weights, double k2, double2* out) {
    EACH(held);
    const double base = stiffness[t] - mass[t] * k2;
    double re = 0.0, im = 0.0;
    for (int p = offsets[t]; p < offsets[t + 1]; ++p) {
        const double2 w = weights[owners[p]];
        if (w.x != 0.0) re += entries[p] * w.x;
        if (w.y != 0.0) im += entries[p] * w.y;
    }
    out[t] = make_double2(base + re, 0.0 + im);
}

extern "C" __global__ void lower_matrix(i64 held, const double2* values, float2* out) {
    EACH(held);
    out[t] = make_float2((float)values[t].x, (float)values[t].y);
}

// 雙精度的右側或殘差乘上 factor、轉成單精度，順便換成一欄一欄放。
extern "C" __global__ void lower_columns(i64 size, i64 columns, const double2* from, double factor, float2* out) {
    EACH(size * columns);
    const i64 c = t / size, i = t - c * size;
    const double2 v = from[i * columns + c];
    out[t] = make_float2((float)(v.x * factor), (float)(v.y * factor));
}

// fresh：u = scale*x；不然 u += scale*x。
extern "C" __global__ void raise_columns(i64 size, i64 columns, const float2* from, double scale, i64 fresh, double2* u) {
    EACH(size * columns);
    const i64 c = t / size, i = t - c * size;
    double2* at = u + i * columns + c;
    const double x = (double)from[t].x * scale, y = (double)from[t].y * scale;
    *at = fresh ? make_double2(x, y) : make_double2(at->x + x, at->y + y);
}

// r = b - A u，順便逐欄加平方和（x）、找最大的模平方（y）。非有限數由平方和帶出去：最大值那一格留不住非數字。
extern "C" __global__ void residual_parts(i64 size, i64 columns, const double2* loads, const double2* product, double2* residual, double2* parts) {
    const i64 chunks = (size + SPAN - 1) / SPAN;
    EACH(chunks * columns);
    const i64 chunk = t / columns, c = t - chunk * columns, stop = (chunk + 1) * SPAN < size ? (chunk + 1) * SPAN : size;
    double sum = 0.0, most = 0.0;
    for (i64 i = chunk * SPAN; i < stop; ++i) {
        const i64 at = i * columns + c;
        const double x = loads[at].x - product[at].x, y = loads[at].y - product[at].y, square = x * x + y * y;
        residual[at] = make_double2(x, y);
        sum += square;
        if (square > most) most = square;
    }
    parts[t] = make_double2(sum, most);
}

extern "C" __global__ void gather_parts(i64 chunks, i64 columns, const double2* parts, double2* out) {
    const i64 groups = (chunks + GROUP - 1) / GROUP;
    EACH(groups * columns);
    const i64 group = t / columns, c = t - group * columns, stop = (group + 1) * GROUP < chunks ? (group + 1) * GROUP : chunks;
    double sum = 0.0, most = 0.0;
    for (i64 chunk = group * GROUP; chunk < stop; ++chunk) {
        const double2 v = parts[chunk * columns + c];
        sum += v.x;
        if (v.y > most) most = v.y;
    }
    out[t] = make_double2(sum, most);
}
"""

# 伴隨縮約：全部的列照長短排過，幾列一片、片裡交錯著放（顯卡一次就是 32 條緒走同一步）；第二段幾列一小段，不跨係數。
_LANES, _PIECE = 32, 32
# 位置表的型別裝得下多少，超過就不排：小矩陣裡的欄號與列長各兩個位元組，片的起點四個位元組。
_MOST_ROWS, _LONGEST_ROW, _MOST_STORED = 65_536, 65_535, 2**31 - 1
# 上卡的自由度號碼是有號的四個位元組，最大只到這一號；再大一號轉過去就變成負的，核心照著讀到別人的記憶體。
_LAST_NODE = 2**31 - 1
_EXACT_NAMES = ("pick_rows", "multiply_rows", "multiply_pieces", "merge_pieces")
_EXACT_KERNELS = f"#define LANES {_LANES}\n" + _EACH + r"""
#define INLINE static __device__ __forceinline__

struct pair { double high, low; };
struct corner { pair rr, ir, ri, ii; };  // Re v·Re w、Im v·Re w、Re v·Im w、Im v·Im w

// a + b 收成雙精度，丟掉的那一點原樣放進 lost。
INLINE double two_sum(double a, double b, double* lost) {
    const double sum = a + b, back = sum - a;
    *lost = (a - (sum - back)) + (b - back);
    return sum;
}

// a * b 收成雙精度，丟掉的那一點原樣放進 lost。併成一步的乘加只准明寫在這裡。
INLINE double two_prod(double a, double b, double* lost) {
    const double product = a * b;
    *lost = fma(a, b, -product);
    return product;
}

INLINE void add_product(pair* sum, double s, double x) {
    double added, multiplied;
    const double product = two_prod(s, x, &multiplied);
    sum->high = two_sum(sum->high, product, &added);
    sum->low += added + multiplied;
}

INLINE void add_pair_product(pair* sum, double high, double low, double y) {
    double added, multiplied;
    const double product = two_prod(high, y, &multiplied);
    sum->high = two_sum(sum->high, product, &added);
    sum->low += (added + multiplied) + low * y;
}

INLINE void add_pair(pair* sum, pair part) {
    double added;
    sum->high = two_sum(sum->high, part.high, &added);
    sum->low += added + part.low;
}

// a + b，到這裡才收回雙精度。
INLINE double collapse(pair a, pair b) {
    double added;
    const double sum = two_sum(a.high, b.high, &added);
    return sum + ((a.low + b.low) + added);
}

// 解的前 taken 欄、指名的那幾列，排成連續。
extern "C" __global__ void pick_rows(i64 rows, i64 taken, i64 columns, const int* nodes, const double2* solutions, double2* out) {
    EACH(rows * taken);
    const i64 row = t / taken, c = t - row * taken;
    out[t] = solutions[(i64)nodes[row] * columns + c];
}

// 第一段 v = S u：一條緒做一列、一個聲源，實虛兩條道。列裡照小矩陣自己的次序加，跟這一列排在第幾片無關。
extern "C" __global__ void multiply_rows(i64 rows, i64 sources, const int* slices, const unsigned short* lengths, const int* places, const int* firsts,
                                         const unsigned short* inside, const double* values, const double2* near, double4* v) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x, bundle = t / LANES, lane = t - bundle * LANES;
    const i64 slice = bundle / sources, s = bundle - slice * sources, slot = slice * LANES + lane;
    if (slot >= rows) return;
    const double2* x = near + (i64)firsts[slot] * sources + s;
    const int length = lengths[slot];
    i64 at = slices[slice] + lane;
    pair re = {0.0, 0.0}, im = {0.0, 0.0};
    for (int step = 0; step < length; ++step, at += LANES) {
        const double value = values[at];
        const double2 u = x[(i64)inside[at] * sources];
        add_product(&re, value, u.x);
        add_product(&im, value, u.y);
    }
    v[(i64)places[slot] * sources + s] = make_double4(re.high, im.high, re.low, im.low);
}

// 第二段 v·w：一條緒做一小段、一個聲源、一個座位，高低位都帶進乘法。解的欄先聲源、後座位。
extern "C" __global__ void multiply_pieces(i64 pieces, i64 sources, i64 seats, const int* starts, const int* counts, const int* nodes, const double4* v,
                                           const double2* solutions, corner* parts) {
    const i64 cells = sources * seats, columns = sources + seats;
    EACH(pieces * cells);
    const i64 piece = t / cells, cell = t - piece * cells, s = cell / seats, r = cell - s * seats;
    corner sum = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    const int stop = starts[piece] + counts[piece];
    for (int row = starts[piece]; row < stop; ++row) {
        const double4 a = v[(i64)row * sources + s];
        const double2 w = solutions[(i64)nodes[row] * columns + sources + r];
        add_pair_product(&sum.rr, a.x, a.z, w.x);
        add_pair_product(&sum.ir, a.y, a.w, w.x);
        add_pair_product(&sum.ri, a.x, a.z, w.y);
        add_pair_product(&sum.ii, a.y, a.w, w.y);
    }
    parts[t] = sum;
}

// 一個係數的各小段由前往後接起來：實＝rr−ii、虛＝ir＋ri，不取共軛。out 是 [聲源, 座位, 係數]；一小段都沒有的係數就是零。
extern "C" __global__ void merge_pieces(i64 blocks, i64 sources, i64 seats, const int* firsts, const corner* parts, double2* out) {
    const i64 cells = sources * seats;
    EACH(blocks * cells);
    const i64 k = t / cells, cell = t - k * cells;
    corner sum = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    for (int piece = firsts[k]; piece < firsts[k + 1]; ++piece) {
        const corner part = parts[(i64)piece * cells + cell];
        add_pair(&sum.rr, part.rr);
        add_pair(&sum.ir, part.ir);
        add_pair(&sum.ri, part.ri);
        add_pair(&sum.ii, part.ii);
    }
    const pair minus = {-sum.ii.high, -sum.ii.low};
    out[cell * blocks + k] = make_double2(collapse(sum.rr, minus), collapse(sum.ir, sum.ri));
}
"""

# ---- 程式庫的常數：綁定沒給名字的才寫在這裡 ----

_INDEX_32I = 2  # cusparseIndexType_t：32 位元整數
_COMPLEX_DOUBLE = 5  # cudaDataType_t：複數雙精度
_BY_ROW = 2  # cusparseOrder_t：1 一欄一欄放、2 一列一列放
_AS_IS = 0  # cusparseOperation_t：不轉置

# 平方和直接相加，右側太小時殘差的平方會掉成零、看起來像解對了；離真的右側（約 1）差一百個數量級才拒。
_SMALLEST_LOAD = 1e-100


# ---- 選用套件：只描述用到的那幾支 ----

type _Order = Literal["C", "F"]


class _Address(Protocol):
    def __int__(self) -> int: ...


class _Stream(Protocol):
    @property
    def handle(self) -> _Address: ...
    def sync(self) -> None: ...
    def close(self) -> None: ...


class _Device(Protocol):
    @property
    def arch(self) -> str: ...
    def set_current(self) -> object: ...
    def create_stream(self) -> _Stream: ...


class _Module(Protocol):
    def get_kernel(self, name: str) -> object: ...


class _Options(Protocol):
    def as_bytes(self, backend: str) -> list[bytes]: ...


class _Program(Protocol):
    def compile(self, target_type: str) -> _Module: ...
    def close(self) -> None: ...


class _Core(Protocol):
    """cuda-core：拿卡、開工作序列、編譯與發射核心。"""

    def Device(self, device_id: int) -> _Device: ...
    def ProgramOptions(self, *, std: str, arch: str, fma: bool, ftz: bool, prec_div: bool, prec_sqrt: bool) -> _Options: ...
    def Program(self, code: str, code_type: str, options: _Options) -> _Program: ...
    def LaunchConfig(self, *, grid: int, block: int) -> object: ...
    def launch(self, stream: _Stream, config: object, kernel: object, *arguments: int | float) -> None: ...


class _ErrorCodes(Protocol):
    cudaSuccess: int
    cudaErrorMemoryAllocation: int


class _CopyKinds(Protocol):
    cudaMemcpyHostToDevice: int
    cudaMemcpyDeviceToHost: int


class _Runtime(Protocol):
    """cuda-bindings 的 runtime：每一支都回（錯誤碼, 值…）。"""

    cudaError_t: _ErrorCodes
    cudaMemcpyKind: _CopyKinds

    def cudaMalloc(self, size: int) -> tuple[int, int]: ...
    def cudaFree(self, address: int) -> tuple[int]: ...
    def cudaMemcpyAsync(self, to: int, source: int, count: int, kind: int, stream: int) -> tuple[int]: ...


class _Phases(Protocol):
    ANALYSIS: int
    FACTORIZATION: int
    SOLVE: int


class _DataTypes(Protocol):
    R_32I: int
    C_32F: int


class _MatrixTypes(Protocol):
    SYMMETRIC: int


class _Views(Protocol):
    FULL: int


class _Bases(Protocol):
    ZERO: int


class _Layouts(Protocol):
    COL_MAJOR: int


class _Cudss(Protocol):
    """nvmath.bindings.cudss：稀疏直接解的底層。失敗時綁定自己丟錯。"""

    Phase: _Phases
    DataType: _DataTypes
    MatrixType: _MatrixTypes
    MatrixViewType: _Views
    IndexBase: _Bases
    Layout: _Layouts

    def create(self) -> int: ...
    def destroy(self, handle: int) -> None: ...
    def set_stream(self, handle: int, stream: int) -> None: ...
    def config_create(self) -> int: ...
    def config_destroy(self, config: int) -> None: ...
    def data_create(self, handle: int) -> int: ...
    def data_destroy(self, handle: int, data: int) -> None: ...
    def matrix_create_csr(self, nrows: int, ncols: int, nnz: int, row_start: int, row_end: int, col_indices: int, values: int, offset_type: int,
                          index_type: int, value_type: int, mtype: int, mview: int, index_base: int) -> int: ...
    def matrix_create_dn(self, nrows: int, ncols: int, ld: int, values: int, value_type: int, layout: int) -> int: ...
    def matrix_destroy(self, matrix: int) -> None: ...
    def execute(self, handle: int, phase: int, config: int, data: int, matrix: int, solution: int, rhs: int) -> None: ...


class _Algorithms(Protocol):
    CSR_ALG3: int


class _Cusparse(Protocol):
    """nvmath.bindings.cusparse：稀疏矩陣乘一整塊向量。失敗時綁定自己丟錯。"""

    SpMMAlg: _Algorithms

    def create(self) -> int: ...
    def destroy(self, handle: int) -> None: ...
    def set_stream(self, handle: int, stream: int) -> None: ...
    def create_csr(self, rows: int, cols: int, nnz: int, row_offsets: int, col_ind: int, values: int, offsets_type: int, ind_type: int,
                   idx_base: int, value_type: int) -> int: ...
    def destroy_sp_mat(self, matrix: int) -> None: ...
    def create_dn_mat(self, rows: int, cols: int, ld: int, values: int, value_type: int, order: int) -> int: ...
    def destroy_dn_mat(self, matrix: int) -> None: ...
    def sp_mm_buffer_size(self, *arguments: int) -> int: ...
    def sp_mm_preprocess(self, *arguments: int) -> None: ...
    def sp_mm(self, *arguments: int) -> None: ...


class _Tools(NamedTuple):
    core: _Core
    runtime: _Runtime
    cudss: _Cudss
    cusparse: _Cusparse


def _tools() -> _Tools:
    """真的要上卡才載入；少了哪一個，錯誤照原樣往外丟，由建立那一步講成「顯卡不能用」。"""
    if TYPE_CHECKING:
        core: _Core
        runtime: _Runtime
        cudss: _Cudss
        cusparse: _Cusparse
    else:
        from cuda import core
        from cuda.bindings import runtime
        from nvmath.bindings import cudss, cusparse

    return _Tools(core, runtime, cudss, cusparse)


# ---- 拿了要還 ----

class DeviceError(RuntimeError):
    """顯卡回報失敗，或有一塊顯存、一把 handle 用錯了：錯在這一支，不是輸入，也不是卡壞了。"""


# 收尾的一步被打斷、或等卡等到一半出事，最多做幾次。按一下中斷只打斷得了一次；有上限，才不會卡死在一張壞掉的卡上。
_TRIES = 8


def _insist(step: Callable[[], object], troubles: list[BaseException]) -> None:
    """把收尾的一步做到它好好回來為止，最多 ``_TRIES`` 次；途中的每一個錯都記進 ``troubles``。交進來的都要能接著做：做過的那一半再叫不會重做。"""
    for _ in range(_TRIES):
        try:
            step()
            return
        except BaseException as exc:
            troubles.append(exc)


def _foremost(troubles: Sequence[BaseException]) -> BaseException:
    """往外丟的是哪一個：第一個，但按中斷優先於一般的錯。"""
    return next((trouble for trouble in troubles if not isinstance(trouble, Exception)), troubles[0])


def _told(extra: BaseException) -> str:
    """收拾時又遇到的那一個，附註在原本的錯後面怎麼寫。"""
    what = "又有東西放不掉" if isinstance(extra, Exception) else "又被按中斷"
    return "\n".join([f"收拾時{what}（{type(extra).__name__}: {extra}）", *getattr(extra, "__notes__", ())])


def _put_away(close: Callable[[], object], failure: BaseException, troubles: list[BaseException], kept: list[list[str]]) -> None:
    """``close`` 到完，途中遇到的全部附註在 ``failure`` 後面。被打斷就從頭再來：``close`` 接著做，附註從 ``kept``（它原本的附註）整份重寫，不會重複。"""
    for _ in range(_TRIES):
        try:
            if not kept:
                kept.append([*getattr(failure, "__notes__", ())])
            _insist(close, troubles)
            if troubles:
                failure.__notes__ = [*kept[0], *map(_told, troubles)]
            return
        except BaseException as struck:
            troubles.append(struck)


def _given_back[Thing](close: Callable[[], object], work: Callable[[], Thing]) -> Thing:
    """做 ``work``；出了事就先 ``close`` 到完，再把原本那個錯原樣往外丟；收拾時又出錯、又被按中斷，都只附註在它後面，不蓋掉它。

    不寫成 ``with``：那樣一出事要先叫進 ``__exit__``，剛進去就會查中斷，那時候還沒有人接得住，丟出去的就變成中斷。這裡接到錯之後的每一次呼叫
    都在 ``try`` 裡面，要記的兩份清單也在開工之前就備好；沒包住的只剩剛接到錯、與最後把它丟出去的那幾條，直譯器在那裡不查中斷。"""
    troubles, kept = list[BaseException](), list[list[str]]()
    try:
        return work()
    except BaseException as failure:
        try:
            _put_away(close, failure, troubles, kept)
        except BaseException as struck:
            troubles.append(struck)
            _put_away(close, failure, troubles, kept)
        raise failure  # 點名丟它：光寫 raise 丟的是「目前正在處理的那一個」，收拾途中被打斷過，那一格可能已經換人


def _fetch[Thing](got: list[Thing], acquire: Callable[[], Thing]) -> Thing:
    """拿一樣，拿到的那一刻就已經在 ``got`` 裡：串列先備好位子，再由它自己去叫 ``acquire``，中間沒有一條 Python 指令。"""
    got.extend(starmap(acquire, ((),)))
    return got[0]


def _hand_back[Thing](release: Callable[[Thing], object], got: list[Thing]) -> None:
    """放掉 ``got`` 裡的那一樣。拿出來跟放掉是同一次呼叫，中間插不進東西，所以剛好放一次；沒拿成或放過的，再叫什麼都不做。"""
    list(map(release, map(got.pop, [0] * len(got))))


class Scope:
    """一段壽命：在這裡拿到的東西照相反次序放掉。可以重複收；收掉之後不能再放新的進來。"""

    def __init__(self) -> None:
        self._held: list[Callable[[], object]] = []
        self._closed = False

    def keep(self, close: Callable[[], object]) -> None:
        """登記一步收尾。它要可以重複叫、被打斷再叫一次就從剩下的做起：收的時候沒好好回來就會再叫。"""
        if self._closed:
            raise DeviceError("這一段已經收掉，不能再拿顯卡資源")
        self._held.append(close)

    def take[Thing, **Given](self, release: Callable[[Thing], object], acquire: Callable[Given, Thing], *given: Given.args,
                             **named: Given.kwargs) -> Thing:
        """拿一樣東西：``acquire(…)``，放的時候 ``release(它)``。先登記好才去拿，拿到的那一刻就在登記的那一格裡。"""
        got: list[Thing] = []
        self.keep(partial(_hand_back, release, got))
        return _fetch(got, partial(acquire, *given, **named))

    def own[Thing](self, thing: Thing, release: Callable[[Thing], object]) -> Thing:
        """登記已經在手上的 ``thing`` 怎麼放，原樣交回；登記不成就當場放掉，往外丟的仍是登記不成的那個錯。"""
        back = partial(_hand_back, release, [thing])
        _given_back(back, partial(self.keep, back))
        return thing

    @property
    def done(self) -> bool:
        """收過了、一樣都不剩：再收也沒有事做。"""
        return self._closed and not self._held

    def close(self) -> None:
        """全部都放過一次才報第一個錯：前面放不掉、或放到一半被按中斷，後面的照樣要還。中斷優先於一般的錯。"""
        self._closed = True
        troubles = list[BaseException]()
        while self._held:
            _insist(self._held[-1], troubles)
            self._held.pop()  # 放完才忘掉它：剛好在這兩步之間被打斷，再關一次還找得到
        if troubles:
            raise _foremost(troubles)


# ---- 顯存裡的一塊，與要用它之前的檢查 ----

@dataclass(frozen=True, eq=False)
class DeviceArray:
    """顯存裡連著放的一塊。``order`` 是 C（一列一列放）或 F（一欄一欄放）。位址只從 :meth:`Card.places` 拿。"""

    what: str
    address: int
    dtype: np.dtype[np.generic]
    shape: tuple[int, ...]
    order: _Order

    @property
    def count(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.count * self.dtype.itemsize

    @property
    def lead(self) -> int:
        """跨到下一列（C）或下一欄（F）要走幾格；二維才有。"""
        if len(self.shape) != 2:
            raise DeviceError(f"{self.what}不是二維的，沒有步距")
        return self.shape[1] if self.order == "C" else self.shape[0]


class Use(NamedTuple):
    """這一次要怎麼用哪一塊：用的人照自己的算式寫型別、形狀與排法，不是把那一塊自己記的再抄一次。"""

    array: DeviceArray
    dtype: type[np.generic]
    shape: tuple[int, ...]
    order: _Order = "C"
    written: bool = False


def _host_address(what: str, array: NDArray[np.generic], like: DeviceArray, *, written: bool) -> int:
    """主機那一頭也要型別、形狀、排法一格不差，才能整塊搬。"""
    if not isinstance(array, np.ndarray) or array.dtype != like.dtype or array.shape != like.shape:
        found = f"{array.shape} 的 {array.dtype}" if isinstance(array, np.ndarray) else type(array).__name__
        raise DeviceError(f"{what}要跟主機的 {like.shape} {like.dtype} 對搬，收到 {found}")
    if not (array.flags.c_contiguous if like.order == "C" else array.flags.f_contiguous) or (written and not array.flags.writeable):
        raise DeviceError(f"{what}在主機那一頭要照 {like.order} 排法連著放{'、可寫' if written else ''}")
    return array.ctypes.data


def _require_strict(flags: Sequence[bytes], arch: str) -> None:
    """真正交給編譯器的旗標要剛好是這一組；多一個、少一個、換一個都不編：併乘加與快速數學准編譯器改寫量捨入誤差的那幾步，而答案照樣像樣、
    看不出來。只有這一組拿真卡跟處理器核過逐位相同。"""
    wanted = [b"--fmad=false", b"--ftz=false", b"--prec-div=true", b"--prec-sqrt=true", b"--std=c++17", f"-arch={arch}".encode()]
    if sorted(flags) != sorted(wanted):
        raise DeviceError(f"伴隨縮約的編譯旗標不合，不編：要剛好是 {sorted(wanted)}，實際是 {sorted(flags)}")


def _only_read[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    """同一塊的一份不可寫的檢視。"""
    view = array.view()
    view.flags.writeable = False
    return view


class Card:
    """一張卡、一條自己的工作序列、編好的核心，與這條掃頻配出去的每一塊顯存。

    工作序列是自己開的，不用行程預設那一條：同一個行程裡 JAX 也在用卡，各排各的。

    位址一交出去就當作有工作在排，等到做完（:meth:`sync`）才算閒；要放任何一樣之前都先看這一格。"""

    def __init__(self) -> None:
        self._busy = self._stranded = False
        self._lent: list[NDArray[np.generic]] = []  # 還在搬的主機那一塊：記到做完為止，叫的人先放手也不會被回收
        self._live: dict[int, DeviceArray] = {}
        self._scope = Scope()
        self.tools = _tools()
        self._device = self.tools.core.Device(0)
        self.enter()
        _given_back(self._scope.close, self._open)

    def _open(self) -> None:
        self._stream = self._scope.take(methodcaller("close"), self._device.create_stream)
        self.stream = int(self._stream.handle)
        self._kernels = self._compiled(self.tools.core, _KERNELS, _KERNEL_NAMES)

    def _usable(self) -> None:
        """隔離了的卡什麼都不再給：配置、編核心、交位址之前都先過這一關，不然新拿的那一份從此也還不掉。收尾那幾支不過，它們照舊安靜地什麼都不做。"""
        if self._stranded:
            raise DeviceError("這張卡一直等不到做完，已經隔離，不能再用")

    def _compiled(self, core: _Core, source: str, names: tuple[str, ...], *, strict: bool = False) -> dict[str, object]:
        """不准把乘加併成一步、不准把極小數當零、除法開根照標準：組裝才跟處理器逐位相同。``strict``：編之前再核一次真正交出去的旗標。"""
        self._usable()
        arch = f"sm_{self._device.arch}"
        options = core.ProgramOptions(std="c++17", arch=arch, fma=False, ftz=False, prec_div=True, prec_sqrt=True)
        if strict:
            _require_strict(options.as_bytes("nvrtc"), arch)
        building = Scope()
        self._scope.keep(building.close)  # 平常在這裡就收掉了；萬一沒收成，收那張卡的時候還找得到

        def work() -> _Module:
            program = building.take(methodcaller("close"), core.Program, source, "c++", options)
            module = program.compile("cubin")
            building.close()  # 編好了才輪到它報自己放不掉；編不過或被按中斷，往外丟的是那一個
            return module

        module = _given_back(building.close, work)
        return {name: module.get_kernel(name) for name in names}

    def ready_exact(self) -> None:
        """伴隨縮約那一份核心：第一次要導數才編、一張卡只編一次；只求值的不付這一份。"""
        self._usable()
        if _EXACT_NAMES[0] not in self._kernels:
            self._kernels |= self._compiled(self.tools.core, _EXACT_KERNELS, _EXACT_NAMES, strict=True)

    def enter(self) -> None:
        """把這條執行緒切回這張卡：同一個行程裡別的程式庫可能換過。"""
        self._device.set_current()

    def sync(self) -> None:
        """等排進去的全部做完。"""
        self._stream.sync()
        self._busy = False
        self._lent.clear()

    def settle(self) -> None:
        """要放東西之前的最後一關：還有工作在排就等到真的做完。等到一半出錯或被按中斷就再等，最多 ``_TRIES`` 次，等到了才把途中那個錯往外丟。

        每一次都等不到，就把這張卡隔離：在途的工作隨時還會讀寫，所以顯存、主機那一塊、工作序列與程式庫的描述從此都不放，留到行程結束，
        也不再給人用。之後再叫就直接回，要不要放由叫的人看 ``_stranded``。"""
        if self._stranded or not self._busy:
            return
        troubles = list[BaseException]()
        _insist(self.sync, troubles)
        if not troubles:
            return
        trouble = _foremost(troubles)
        if len(troubles) == _TRIES:
            _STRANDED.append(self)
            self._stranded = True
            trouble.add_note(f"等了 {_TRIES} 次，卡上的工作都沒有做完：這張卡隔離，{len(self._live)} 塊顯存與工作序列都不放，留到行程結束")
        raise trouble

    def release(self, scope: Scope) -> None:
        """先等卡做完再放 ``scope`` 那一段：還排在工作序列裡的那幾步要用到它們。等的時候出錯或被按中斷，照樣全部放掉，往外丟的是那一個。"""
        if self._stranded or scope.done:
            return

        def work() -> None:
            self.sync()
            self._release_idle(scope)

        _given_back(partial(self._release_idle, scope), work)

    def _release_idle(self, scope: Scope) -> None:
        self.settle()
        if not self._stranded:
            scope.close()

    def close(self) -> None:
        """放掉核心與工作序列；顯存由各自的 :class:`Scope` 先放掉，還有沒還的就是漏了，照實報。被打斷再叫一次就從剩下的做起。"""
        if "_scope" not in vars(self):  # 還是空殼：一樣都還沒拿
            return
        self.settle()
        if self._stranded:
            return
        self._kernels = {}
        self._scope.close()
        if self._live:
            raise DeviceError(f"還有 {len(self._live)} 塊顯存沒放掉：{[array.what for array in self._live.values()]}")

    # ---- 顯存 ----
    def _must(self, code: int, what: str) -> None:
        codes = self.tools.runtime.cudaError_t
        if code == codes.cudaErrorMemoryAllocation:
            raise MemoryError(f"顯存不夠：{what}")
        if code != codes.cudaSuccess:
            raise DeviceError(f"{what}失敗：CUDA 回 {code!r}")

    def empty(self, scope: Scope, what: str, dtype: type[np.generic], shape: tuple[int, ...], order: _Order = "C") -> DeviceArray:
        """配一塊、登記到 ``scope``；內容還沒寫。先登記好怎麼還才去配，配到的那一刻位址就在登記的那一格裡；之後哪一步出事都當場還掉。"""
        self._usable()
        if not shape or any(length < 1 for length in shape):
            raise DeviceError(f"{what}是空的（{shape}），不配")
        kind, got = np.dtype(dtype), list[tuple[int, int]]()
        size, back = math.prod(shape) * kind.itemsize, partial(self._free, what, got)
        scope.keep(back)

        def work() -> DeviceArray:
            code, address = _fetch(got, partial(self.tools.runtime.cudaMalloc, size))
            self._must(code, f"{what}要 {size} 位元組")
            array = DeviceArray(what, int(address), kind, shape, order)
            self._live[array.address] = array
            return array

        return _given_back(back, work)

    def _free(self, what: str, got: list[tuple[int, int]]) -> None:
        """還掉 ``got`` 裡的那一塊（配的時候回的錯誤碼與位址）；沒配成或還過的，再叫什麼都不做。卡上還有工作在排就先等到做完。"""
        if not got or not got[0][1]:
            return
        self.settle()
        if self._stranded:
            return
        self._live.pop(got[0][1], None)
        (code,), = map(self.tools.runtime.cudaFree, map(itemgetter(1), map(got.pop, (0,))))  # 拿出來跟還掉是同一次呼叫：剛好還一次
        self._must(code, f"放掉{what}")

    def places(self, *uses: Use) -> list[int]:
        """要交給程式庫的裸位址；一塊不合就全部不給。交出去就當作有工作在排。"""
        self._usable()
        for array, dtype, shape, order, _ in uses:
            if not array.address or self._live.get(array.address) is not array:
                raise DeviceError(f"{array.what}已經放掉、是空位址，或不是這張卡配的")
            if array.dtype != dtype or array.shape != shape or array.order != order or not array.count:
                raise DeviceError(f"{array.what}要當成 {shape} 的 {dtype.__name__}、{order} 排法用，它是 {array.shape} 的 {array.dtype}、{array.order} 排法")
        for one, use in enumerate(uses):
            start, stop = use.array.address, use.array.address + use.array.nbytes
            for other, against in enumerate(uses):
                if use.written and one != other and start < against.array.address + against.array.nbytes and against.array.address < stop:
                    raise DeviceError(f"要寫的{use.array.what}疊到{against.array.what}：一寫就蓋掉還沒讀的")
        self._busy = True
        return [use.array.address for use in uses]

    def _copy(self, what: str, to: int, source: int, count: int, kind: int, host: NDArray[np.generic]) -> None:
        """排進去、等搬完才回：主機那一塊回去之後可能馬上被改寫或放掉。從排進去之前就開始保護，哪一步出錯或被按中斷都等到做完才往外丟。"""
        def work() -> None:
            self._lent.append(host)
            self._must(self.tools.runtime.cudaMemcpyAsync(to, source, count, kind, self.stream)[0], what)
            self.sync()

        _given_back(self.settle, work)

    def write(self, array: DeviceArray, host: NDArray[np.generic]) -> None:
        """主機 → 顯存，整塊。"""
        place, = self.places(Use(array, array.dtype.type, array.shape, array.order, written=True))
        source = _host_address(array.what, host, array, written=False)
        self._copy(f"寫進{array.what}", place, source, array.nbytes, self.tools.runtime.cudaMemcpyKind.cudaMemcpyHostToDevice, host)

    def read(self, array: DeviceArray, host: NDArray[np.generic]) -> None:
        """顯存 → 主機，整塊。"""
        place, = self.places(Use(array, array.dtype.type, array.shape, array.order))
        to = _host_address(array.what, host, array, written=True)
        self._copy(f"讀回{array.what}", to, place, array.nbytes, self.tools.runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost, host)

    def upload(self, scope: Scope, what: str, host: NDArray[np.generic]) -> DeviceArray:
        """照主機那一塊配一塊一樣的、搬上去。"""
        array = self.empty(scope, what, host.dtype.type, host.shape)
        self.write(array, host)
        return array

    def run(self, kernel: str, count: int, *arguments: int | float | Use) -> None:
        """發射一支核心，``count`` 個元素各跑一次；要用到的每一塊顯存先核過。"""
        places = iter(self.places(*(argument for argument in arguments if isinstance(argument, Use))))
        numbers = [next(places) if isinstance(argument, Use) else argument for argument in arguments]
        config = self.tools.core.LaunchConfig(grid=-(-count // _BLOCK), block=_BLOCK)
        self.tools.core.launch(self._stream, config, self._kernels[kernel], *numbers)


# 怎麼等都等不到做完的卡，連同還在搬的主機那幾塊：記在這裡，到行程結束都不回收。
_STRANDED: list[Card] = []


# ---- 固定模型與逐頻的矩陣 ----

class _Matrix:
    """顯存裡的固定模型，與每頻原地重寫的那一張雙精度矩陣、給分解器的單精度矩陣。跟整條掃頻同壽命。"""

    def __init__(self, card: Card, scope: Scope, parts: FixedParts, coefficients: int) -> None:
        parts.check(coefficients)  # 搬第一塊之前；不管這一份是誰交來的
        self._card = card
        self.size, self.held, self._stacked, self._coefficients = len(parts.indptr) - 1, len(parts.indices), len(parts.entries), coefficients
        self.indptr, self.indices = card.upload(scope, "矩陣的段界", parts.indptr), card.upload(scope, "矩陣的欄號", parts.indices)
        self._stiffness, self._mass = card.upload(scope, "剛度", parts.stiffness), card.upload(scope, "質量", parts.mass)
        # 一個係數都沒有（整間都是硬牆）時疊表是空的：核心一格都不會讀，但空位址不准交出去，所以留一格零。
        owners, entries = (parts.owners, parts.entries) if self._stacked else (np.zeros(1, dtype=np.int32), np.zeros(1))
        self._offsets, self._owners, self._entries = (
            card.upload(scope, what, array) for what, array in (("疊表的段界", parts.offsets), ("疊表的係數", owners), ("疊表的數值", entries)))
        self._weights = card.empty(scope, "係數的倍率", np.complex128, (max(1, coefficients),))
        self.values = card.empty(scope, "雙精度矩陣", np.complex128, (self.held,))
        self.single = card.empty(scope, "單精度矩陣", np.complex64, (self.held,))

    def fill(self, wave_number_squared: float, weights: NDArray[np.complex128]) -> None:
        """一個頻點：雙精度組好，再轉一份單精度給分解器。"""
        card, held, stacked = self._card, self.held, max(1, self._stacked)
        card.write(self._weights, weights if self._coefficients else np.zeros(1, dtype=np.complex128))
        card.run("assemble", held, held, Use(self._stiffness, np.float64, (held,)), Use(self._mass, np.float64, (held,)),
                 Use(self._offsets, np.int32, (held + 1,)), Use(self._owners, np.int32, (stacked,)), Use(self._entries, np.float64, (stacked,)),
                 Use(self._weights, np.complex128, (max(1, self._coefficients),)), float(wave_number_squared),
                 Use(self.values, np.complex128, (held,), written=True))
        card.run("lower_matrix", held, held, Use(self.values, np.complex128, (held,)), Use(self.single, np.complex64, (held,), written=True))


# ---- 跟欄數同壽命：右側、解、分解與雙精度乘積 ----

class _Product:
    """``p = A u``：雙精度、一列一個自由度、``CSR_ALG3``。

    前處理只做一次。它把整理好的東西放在自己那塊暫存裡，之後每次乘都要交同一塊、內容沒被動過，所以那塊暫存跟這個物件同生共死；
    矩陣的數值與兩塊向量每頻換內容沒關係，換位址就要重建。"""

    def __init__(self, card: Card, scope: Scope, matrix: _Matrix, source: DeviceArray, out: DeviceArray) -> None:
        self._card, self._sparse = card, card.tools.cusparse
        sparse, shape = self._sparse, (matrix.size, source.shape[1])
        self._uses = (Use(matrix.indptr, np.int32, (matrix.size + 1,)), Use(matrix.indices, np.int32, (matrix.held,)),
                      Use(matrix.values, np.complex128, (matrix.held,)), Use(source, np.complex128, shape), Use(out, np.complex128, shape, written=True))
        indptr, indices, values, u, p = card.places(*self._uses)
        handle = scope.take(sparse.destroy, sparse.create)
        sparse.set_stream(handle, card.stream)
        system = scope.take(sparse.destroy_sp_mat, sparse.create_csr, matrix.size, matrix.size, matrix.held, indptr, indices, values,
                            _INDEX_32I, _INDEX_32I, 0, _COMPLEX_DOUBLE)
        given, taken = (scope.take(sparse.destroy_dn_mat, sparse.create_dn_mat, *shape, array.lead, place, _COMPLEX_DOUBLE, _BY_ROW)
                        for array, place in ((source, u), (out, p)))
        self._one, self._zero = np.array([1.0 + 0.0j]), np.array([0.0 + 0.0j])  # 程式庫每次都來讀，要跟這個物件一樣久
        self._arguments = (handle, _AS_IS, _AS_IS, self._one.ctypes.data, system, given, self._zero.ctypes.data, taken, _COMPLEX_DOUBLE,
                           int(sparse.SpMMAlg.CSR_ALG3))
        self._length = max(1, int(sparse.sp_mm_buffer_size(*self._arguments)))
        self._buffer = card.empty(scope, "矩陣乘法的暫存", np.uint8, (self._length,))
        sparse.sp_mm_preprocess(*self._arguments, self._work())
        card.sync()

    def _work(self) -> int:
        """乘之前全部再核一次：描述裡記的是裸位址，哪一塊先被放掉都要在這裡擋下。"""
        return self._card.places(*self._uses, Use(self._buffer, np.uint8, (self._length,), written=True))[-1]

    def __call__(self) -> None:
        self._sparse.sp_mm(*self._arguments, self._work())


class _Factor:
    """cuDSS 的單精度對稱分解：排程一次，之後每頻換數值重新分解；設定全用預設，跟 nvmath 高階那一層交給它的一樣。"""

    def __init__(self, card: Card, scope: Scope, matrix: _Matrix, right: DeviceArray, left: DeviceArray) -> None:
        self._card, self._direct = card, card.tools.cudss
        direct, kinds, shape = self._direct, card.tools.cudss.DataType, (matrix.size, right.shape[1])
        self._uses = (Use(matrix.indptr, np.int32, (matrix.size + 1,)), Use(matrix.indices, np.int32, (matrix.held,)),
                      Use(matrix.single, np.complex64, (matrix.held,)), Use(right, np.complex64, shape, "F"), Use(left, np.complex64, shape, "F", written=True))
        indptr, indices, values, b, x = card.places(*self._uses)
        handle = scope.take(direct.destroy, direct.create)
        direct.set_stream(handle, card.stream)
        config = scope.take(direct.config_destroy, direct.config_create)
        data = scope.take(partial(direct.data_destroy, handle), direct.data_create, handle)
        system = scope.take(
            direct.matrix_destroy, direct.matrix_create_csr, matrix.size, matrix.size, matrix.held, indptr, 0, indices, values, kinds.R_32I,
            kinds.R_32I, kinds.C_32F, direct.MatrixType.SYMMETRIC, direct.MatrixViewType.FULL, direct.IndexBase.ZERO)
        rhs, solution = (scope.take(direct.matrix_destroy, direct.matrix_create_dn, *shape, array.lead, place, kinds.C_32F, direct.Layout.COL_MAJOR)
                         for array, place in ((right, b), (left, x)))
        self._head, self._tail = handle, (config, data, system, solution, rhs)
        self._planned = False

    def _phase(self, phase: int) -> None:
        self._card.places(*self._uses)  # 描述裡記的是裸位址：哪一塊先被放掉都要在這裡擋下
        self._direct.execute(self._head, phase, *self._tail)

    def factorize(self) -> None:
        """第一次先排程；每一頻都從頭分解，不沿用上一頻的換軸。"""
        if not self._planned:
            self._phase(self._direct.Phase.ANALYSIS)
            self._planned = True
        self._phase(self._direct.Phase.FACTORIZATION)

    def solve(self) -> None:
        self._phase(self._direct.Phase.SOLVE)


class _Columns:
    """一種欄數的右側、解、殘差與分解；欄數一變就整份換掉。``solutions`` 是目前的解，一直在顯存裡，要不要拉回主機由外面決定。

    建這個物件還沒拿卡上任何東西，:meth:`build` 才拿；拿到一半出事就全部還掉。"""

    def __init__(self, card: Card, matrix: _Matrix, columns: int) -> None:
        self._card, self._matrix, self.columns = card, matrix, columns
        self._scope = Scope()
        self._chunks = -(-matrix.size // _SPAN)
        self._groups = -(-self._chunks // _GROUP)
        # 主機那一塊先配：還沒拿卡上任何東西，配不到就沒有東西要還。
        self._found = np.empty((self._groups, columns), dtype=np.complex128)
        self._lengths: list[np.floating] = []

    def build(self) -> None:
        _given_back(self.close, self._take_all)

    def _take_all(self) -> None:
        card, matrix, columns = self._card, self._matrix, self.columns
        shape = matrix.size, columns
        self._loads = card.empty(self._scope, "右側", np.complex128, shape)
        self.solutions = card.empty(self._scope, "解", np.complex128, shape)
        self._multiplied = card.empty(self._scope, "矩陣乘解", np.complex128, shape)
        self._residual = card.empty(self._scope, "殘差", np.complex128, shape)
        self._right = card.empty(self._scope, "單精度右側", np.complex64, shape, "F")
        self._left = card.empty(self._scope, "單精度解", np.complex64, shape, "F")
        self._parts = card.empty(self._scope, "殘差的分段", np.complex128, (self._chunks, columns))
        self._sums = card.empty(self._scope, "殘差的分組", np.complex128, (self._groups, columns))
        self._product = _Product(card, self._scope, matrix, self.solutions, self._multiplied)
        self._factor = _Factor(card, self._scope, matrix, self._right, self._left)

    def take(self, loads: NDArray[np.complex128]) -> None:
        """換一批右側（欄數一樣）。"""
        self._card.write(self._loads, loads)
        self._lengths = [np.linalg.norm(loads[:, column]) for column in range(self.columns)]

    def first(self) -> None:
        """分解目前這一頻的矩陣，單精度解一次，當作初解。"""
        self._factor.factorize()
        self._again(self._loads, 1.0, fresh=True)

    def _again(self, source: DeviceArray, scale: float, *, fresh: bool) -> None:
        """``source`` 除以 ``scale`` 轉單精度、解一次，乘回 ``scale`` 放進（或加到）目前的解。"""
        size, columns = shape = self._matrix.size, self.columns
        self._card.run("lower_columns", size * columns, size, columns, Use(source, np.complex128, shape), 1.0 / scale,
                       Use(self._right, np.complex64, shape, "F", written=True))
        self._factor.solve()
        self._card.run("raise_columns", size * columns, size, columns, Use(self._left, np.complex64, shape, "F"), scale, int(fresh),
                       Use(self.solutions, np.complex128, shape, written=True))

    def measure(self) -> tuple[float, ...]:
        """拿目前的解重算 ``r = b − A u``，回逐欄 ``‖r‖₂/‖b‖₂``；殘差留在顯存給 :meth:`correct` 用。"""
        size, columns = shape = self._matrix.size, self.columns
        chunks, groups = (self._chunks, columns), (self._groups, columns)
        self._product()
        self._card.run("residual_parts", self._chunks * columns, size, columns, Use(self._loads, np.complex128, shape),
                       Use(self._multiplied, np.complex128, shape), Use(self._residual, np.complex128, shape, written=True),
                       Use(self._parts, np.complex128, chunks, written=True))
        self._card.run("gather_parts", self._groups * columns, self._chunks, columns, Use(self._parts, np.complex128, chunks),
                       Use(self._sums, np.complex128, groups, written=True))
        self._card.read(self._sums, self._found)
        return tuple(math.sqrt(total) / float(length) for total, length in zip(self._found.real.sum(axis=0).tolist(), self._lengths, strict=True))

    def correct(self) -> bool:
        """拿剛量的殘差再解一次、加回目前的解；殘差剛好全是零就不解（不除零），回 False：解沒動。"""
        scale = math.sqrt(float(np.max(self._found.imag)))
        if scale <= 0.0:
            return False
        self._again(self._residual, scale, fresh=False)
        return True

    def close(self) -> None:
        """先等卡做完再放；可以重複叫。"""
        self._card.release(self._scope)


# ---- 伴隨縮約：排表在主機、乘與加在卡上 ----

def _row_lengths(blocks: Sequence[BasisBlock]) -> NDArray[np.int64]:
    """每一塊的每一列有幾個非零元，照塊的次序接成一條。"""
    return np.concatenate([np.zeros(0, dtype=np.int64), *(np.diff(block.matrix.indptr).astype(np.int64) for block in blocks)])


def _slice_bounds(ordered: NDArray[np.int64]) -> NDArray[np.int64]:
    """由長到短排好的列幾列一片，每一片的寬就是片裡最長那一列；回每一片從第幾格起，最後一個是總格數。"""
    return np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(ordered[::_LANES] * _LANES)])


def oversized(blocks: Sequence[BasisBlock], sampled: NDArray[np.int64] | None = None) -> str | None:
    """這幾塊（與取樣的自由度）排不排得進卡上那幾張位置表；排不進就講是哪一項超過。全部用 64 位元算好才比，不會先繞回去再比。"""
    rows, lengths = max((len(block.nodes) for block in blocks), default=0), _row_lengths(blocks)
    longest, stored = int(lengths.max(initial=0)), int(_slice_bounds(np.sort(lengths)[::-1])[-1])
    for what, found, most in (("一個係數碰到的自由度", rows, _MOST_ROWS), ("一列的非零元", longest, _LONGEST_ROW),
                              ("排好之後的總格數", stored, _MOST_STORED), ("全部的列數", len(lengths), _MOST_STORED)):
        if found > most:
            return f"{what} {found} 個，最多排得下 {most} 個"
    for what, places in (("係數碰到的自由度", [block.nodes for block in blocks]), ("取樣的自由度", [] if sampled is None else [sampled])):
        last = max((int(held.max()) for held in places if len(held)), default=0)
        if last > _LAST_NODE:
            return f"{what}到第 {last} 號，最多只到第 {_LAST_NODE} 號"
    return None


def _check_block(what: str, block: BasisBlock, size: int) -> None:
    """一塊小矩陣排表之前從頭核過：核心只收裸位址，位置錯了不會講，只會讀到別人的記憶體。"""
    matrix, rows = block.matrix, np.size(block.nodes)
    if not isinstance(matrix, csr_matrix) or matrix.shape != (rows, rows):
        raise DirectContractError(f"{what}要是 {(rows, rows)} 的 csr_matrix，收到 {np.shape(matrix)} 的 {type(matrix).__name__}")
    kind, stored = _index_type(matrix.indptr), np.size(matrix.indices)
    _require(f"{what}的自由度", block.nodes, np.int64, (rows,))
    _require(f"{what}的段界", matrix.indptr, kind, (rows + 1,))
    _require(f"{what}的欄號", matrix.indices, kind, (stored,))
    _require(f"{what}的數值", matrix.data, np.float64, (stored,))
    _check_places(what, matrix.indptr, matrix.indices, rows)
    last = min(size - 1, _LAST_NODE)
    if rows and not (block.nodes.min() >= 0 and block.nodes.max() <= last):
        raise DirectContractError(f"{what}的自由度要在 0 到 {last} 之間")


class _Packed(NamedTuple):
    """一組小矩陣排成卡上要的表。「列」照塊的次序接成一條；「格位」是照長短重排之後的第幾列。"""

    nodes: NDArray[np.int32]  # 每一列是哪個自由度
    slices: NDArray[np.int32]  # 每一片的數值從第幾格起
    lengths: NDArray[np.uint16]  # 每個格位那一列有幾個非零元
    places: NDArray[np.int32]  # 每個格位是第幾列
    firsts: NDArray[np.int32]  # 每個格位那一塊從第幾列起
    inside: NDArray[np.uint16]  # 每一格是那一塊裡的第幾欄
    values: NDArray[np.float64]
    starts: NDArray[np.int32]  # 每一小段從第幾列起
    counts: NDArray[np.int32]  # 每一小段有幾列
    bounds: NDArray[np.int32]  # 每個係數從第幾小段起，最後一個是總段數


def _pack(blocks: Sequence[BasisBlock], size: int) -> _Packed:
    """排表。只決定哪一條緒做哪一列、哪幾列一小段；每一列自己的次序照抄，小段照列的次序切、不跨塊。"""
    for index, block in enumerate(blocks):
        _check_block(f"第 {index} 個係數的小矩陣", block, size)
    lengths, too_big = _row_lengths(blocks), oversized(blocks)
    if too_big is not None or not len(lengths):
        raise DirectContractError(f"卡上的縮約排不了這一組係數：{too_big or '一個自由度都沒碰到'}")
    order = np.argsort(-lengths, kind="stable")
    ordered, rows = lengths[order], np.arange(len(lengths))
    slices, taken = _slice_bounds(ordered), np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])[order]
    base, stored = slices[rows // _LANES] + rows % _LANES, max(1, int(slices[-1]))  # 每一列都空的時候留一格零：空位址不准交出去
    inside, values = np.zeros(stored, dtype=np.uint16), np.zeros(stored)
    indices, data = np.concatenate([block.matrix.indices for block in blocks]), np.concatenate([block.matrix.data for block in blocks])
    shorter = -ordered
    for step in range(int(ordered[0])):  # 一步填一格深：不必先攤出跟全部非零元一樣長的位置表
        held = int(np.searchsorted(shorter, -step))  # 由長到短，前面這幾列還有第 step 個
        to, source = base[:held] + step * _LANES, taken[:held] + step
        inside[to], values[to] = indices[source], data[source]
    sizes = np.array([len(block.nodes) for block in blocks], dtype=np.int64)
    ends, pieces = np.cumsum(sizes), -(-sizes // _PIECE)
    bounds = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(pieces)])
    starts = np.repeat(ends - sizes, pieces) + (np.arange(bounds[-1]) - np.repeat(bounds[:-1], pieces)) * _PIECE
    return _Packed(
        nodes=np.concatenate([block.nodes for block in blocks]).astype(np.int32), slices=slices.astype(np.int32), lengths=ordered.astype(np.uint16),
        places=order.astype(np.int32), firsts=np.repeat(ends - sizes, sizes)[order].astype(np.int32), inside=inside, values=values,
        starts=starts.astype(np.int32), counts=np.minimum(np.repeat(ends, pieces) - starts, _PIECE).astype(np.int32), bounds=bounds.astype(np.int32))


@dataclass(frozen=True, eq=False)
class Wanted:
    """要導數的那一次要什麼：哪幾個係數的小矩陣、解的前幾欄是聲源（其餘是座位）、聲壓取樣碰得到哪幾個自由度。"""

    blocks: tuple[BasisBlock, ...]
    sources: int
    sampled: NDArray[np.int64]

    def check(self, size: int, columns: int) -> None:
        if type(self.sources) is not int or not 0 < self.sources < columns:
            raise DirectContractError(f"{columns} 欄裡聲源與座位都至少要一欄，聲源收到 {self.sources!r}")
        _require("取樣的自由度", self.sampled, np.int64, (np.size(self.sampled),))
        last = min(size - 1, _LAST_NODE)
        if not self.sampled.size or self.sampled.min() < 0 or self.sampled.max() > last:
            raise DirectContractError(f"取樣的自由度不能是空的，而且要在 0 到 {last} 之間")

    def same_as(self, other: Wanted) -> bool:
        """排好的表能不能接著用。小矩陣只看是不是同一個物件：它跟著模型、建好就不改，不必逐格比。"""
        return (len(self.blocks) == len(other.blocks) and all(one is another for one, another in zip(self.blocks, other.blocks, strict=True))
                and self.sources == other.sources and np.array_equal(self.sampled, other.sampled))


class Contraction:
    """一組係數 × 一種聲源數與座位數：卡上要的表與暫存都在這裡，整場重用。解每次從外面借，做完就還，不記它的位址。

    建這個物件還沒拿任何東西，:meth:`build` 才拿；拿到一半出事就全部還掉。"""

    def __init__(self, card: Card, wanted: Wanted, *, size: int, columns: int) -> None:
        wanted.check(size, columns)
        self._card, self._size, self._columns = card, size, columns
        self._wanted = replace(wanted, sampled=wanted.sampled.copy())  # 自己一份：外面那一條之後改了，要認得出跟排好的表不同
        self._scope = Scope()

    def fits(self, wanted: Wanted, columns: int) -> bool:
        return columns == self._columns and self._wanted.same_as(wanted)

    def build(self) -> None:
        """排表、編核心、搬上卡、配暫存。排表與主機那兩塊在前：那時候還沒拿卡上任何東西，出事就沒有東西要還。"""
        sources, seats = self._wanted.sources, self._columns - self._wanted.sources
        packed, sampled = _pack(self._wanted.blocks, self._size), self._wanted.sampled.astype(np.int32)
        blocks, rows, pieces = len(packed.bounds) - 1, len(packed.nodes), len(packed.starts)
        self._bundles, self._rows, self._stored, self._pieces, self._blocks = len(packed.slices) - 1, rows, len(packed.values), pieces, blocks
        self._picked_host = np.empty((len(sampled), sources), dtype=np.complex128)
        self._products_host = np.empty((sources, seats, blocks), dtype=np.complex128)
        _given_back(self.close, partial(self._take_all, packed, sampled))

    def _take_all(self, packed: _Packed, sampled: NDArray[np.int32]) -> None:
        card, scope, sources, seats = self._card, self._scope, self._wanted.sources, self._columns - self._wanted.sources
        rows, pieces, blocks = self._rows, self._pieces, self._blocks
        card.ready_exact()
        self._sampled = card.upload(scope, "取樣的自由度", sampled)
        self._nodes = card.upload(scope, "縮約的自由度", packed.nodes)
        self._slices, self._lengths = card.upload(scope, "片的起點", packed.slices), card.upload(scope, "列的長度", packed.lengths)
        self._places, self._firsts = card.upload(scope, "列的次序", packed.places), card.upload(scope, "列那一塊的起點", packed.firsts)
        self._inside, self._values = card.upload(scope, "小矩陣的欄號", packed.inside), card.upload(scope, "小矩陣的數值", packed.values)
        self._starts, self._counts = card.upload(scope, "小段的起點", packed.starts), card.upload(scope, "小段的列數", packed.counts)
        self._bounds = card.upload(scope, "係數的段界", packed.bounds)
        self._near = card.empty(scope, "縮約要的解", np.complex128, (rows, sources))
        self._wide = card.empty(scope, "小矩陣乘解", np.float64, (rows, sources, 4))
        self._parts = card.empty(scope, "小段的部分和", np.float64, (pieces, sources * seats, 8))
        self._picked = card.empty(scope, "取樣的解", np.complex128, (len(sampled), sources))
        self._products = card.empty(scope, "伴隨乘積", np.complex128, (sources, seats, blocks))

    def __call__(self, solutions: DeviceArray) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """回（取樣那幾列、聲源那幾欄的解, ``[聲源, 座位, 係數]`` 的 ``uᵀ S_k w``）。

        回來的時候卡已經做完，那份解可以改寫或還掉；交出來的兩塊不可寫、整場重用，下一次就被蓋掉。"""
        card, sources, seats, rows = self._card, self._wanted.sources, self._columns - self._wanted.sources, self._rows
        picks, cells, pieces, blocks = len(self._picked_host), sources * seats, self._pieces, self._blocks
        solved = Use(solutions, np.complex128, (self._size, self._columns))
        near, picked = Use(self._near, np.complex128, (rows, sources)), Use(self._picked, np.complex128, (picks, sources))
        wide, parts = Use(self._wide, np.float64, (rows, sources, 4)), Use(self._parts, np.float64, (pieces, cells, 8))
        nodes = Use(self._nodes, np.int32, (rows,))
        card.run("pick_rows", picks * sources, picks, sources, self._columns, Use(self._sampled, np.int32, (picks,)), solved, picked._replace(written=True))
        card.run("pick_rows", rows * sources, rows, sources, self._columns, nodes, solved, near._replace(written=True))
        card.run("multiply_rows", self._bundles * _LANES * sources, rows, sources, Use(self._slices, np.int32, (self._bundles + 1,)),
                 Use(self._lengths, np.uint16, (rows,)), Use(self._places, np.int32, (rows,)), Use(self._firsts, np.int32, (rows,)),
                 Use(self._inside, np.uint16, (self._stored,)), Use(self._values, np.float64, (self._stored,)), near, wide._replace(written=True))
        card.run("multiply_pieces", pieces * cells, pieces, sources, seats, Use(self._starts, np.int32, (pieces,)),
                 Use(self._counts, np.int32, (pieces,)), nodes, wide, solved, parts._replace(written=True))
        card.run("merge_pieces", blocks * cells, blocks, sources, seats, Use(self._bounds, np.int32, (blocks + 1,)), parts,
                 Use(self._products, np.complex128, (sources, seats, blocks), written=True))
        card.read(self._picked, self._picked_host)
        card.read(self._products, self._products_host)
        return _only_read(self._picked_host), _only_read(self._products_host)

    def close(self) -> None:
        """先等卡做完再放，跟右側那一段一樣；可以重複叫。"""
        self._card.release(self._scope)


# ---- 對外的那一個 ----

@dataclass(frozen=True, eq=False)
class CardSolution:
    """解完一頻、還留在顯存裡的解與它的逐欄殘差。解下一頻、換右側或關掉就失效；要在卡上接著算的人從這裡接。"""

    solutions: DeviceArray
    residuals: tuple[float, ...]
    refinement_steps: int


class SolvedGradient(NamedTuple):
    """要導數的那一頻拉回主機的全部。``picked`` 只有取樣碰得到的那幾列、聲源那幾欄（殘差仍是全部右側的）；``products`` 是
    ``[聲源, 座位, 係數]`` 的 ``uᵀ S_k w``，倍率還沒乘。"""

    picked: SolvedColumns
    products: NDArray[np.complex128]


class ResidentSweep:
    """一個固定模型在一張卡上的全部資源。先 :meth:`load` 右側，再逐頻 :meth:`solve` 或 :meth:`solve_gradient`；出任何事就自己放掉、不再收題。

    交回的陣列都是整場重用的主機記憶體，解下一頻就被蓋掉；要留的人自己複製。"""

    def __init__(self, slabs: SlabSystem, settings: BackendSettings) -> None:
        if settings.backend is not SolverBackend.GPU_CUDSS or settings.factor_factory is None or settings.refinement_target is None:
            raise DirectContractError("留在顯存的求解只給 gpu_cudss，而且要有分解器工廠與修正目標")
        self.settings, self._goal = settings, settings.refinement_target
        self._slabs = slabs
        # 沒到目標的頻點記在哪、收掉時怎麼講，用 04 那一支同一份；它不解題，也不碰卡。
        self._ledger = GpuSweep(max_relative_residual=settings.max_relative_residual, factor_factory=settings.factor_factory,
                                refinement_target=settings.refinement_target)
        self._card: Card | None = None
        self._scope = Scope()  # 照相反次序放：右側那一段、固定模型、那張卡，最後才把沒到目標的頻點講出來
        self._scope.own(self._ledger, lambda ledger: ledger.close())
        self._matrix: _Matrix | None = None
        self._columns: _Columns | None = None
        self._contraction: Contraction | None = None
        self._names: tuple[str, ...] = ()
        self._loads: NDArray[np.complex128] | None = None
        self._fresh = False
        self._host: NDArray[np.complex128] | None = None
        self._closed = False

    def __enter__(self) -> ResidentSweep:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def refinement_steps(self) -> list[int]:
        return self._ledger.refinement_steps

    @property
    def short_of_target(self) -> list[float]:
        return self._ledger.short_of_target

    def load(self, loads: Sequence[NDArray[np.complex128]], *, names: Sequence[str]) -> None:
        """換上一批具名右側，之後每一頻都解這幾個。只核、只在主機排好，下一次 :meth:`solve` 才上卡。"""
        if self._closed:
            raise DirectSolveError("求解資源已關閉")
        if not loads or len(loads) != len(names):
            raise DirectContractError(f"右側 {len(loads)} 個、名字 {len(names)} 個，要一樣多而且不是空的")
        size = self._slabs.size
        if any(np.shape(load) != (size,) for load in loads):  # 只有一格的右側會被攤成整條一樣
            raise DirectContractError(f"每一個右側都要是 {(size,)} 的一條，收到 {[np.shape(load) for load in loads]}")
        block = np.stack([np.asarray(load, dtype=np.complex128) for load in loads], axis=1)
        for name, length in zip(names, np.linalg.norm(block, axis=0).tolist(), strict=True):
            if not (math.isfinite(length) and length > _SMALLEST_LOAD):
                raise DirectContractError(f"右側 {name} 的長度是 {length}，算不出相對殘差")
        self._loads, self._names, self._fresh = block, tuple(names), True

    def solve(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> SolvedColumns:
        """一個頻點全部右側的解（已經拉回主機）、逐欄殘差與修正步數。"""
        wave_number_squared, weights = self._numbers(coefficients, frequency_hz)

        def work() -> SolvedColumns:
            require_unregistered()
            with named_failure(frequency_hz):
                found = self._solved(wave_number_squared, weights, frequency_hz)
                solved = SolvedColumns(self._fetched(found), found.residuals, found.refinement_steps)
            require_within(solved, self._names, frequency_hz=frequency_hz, limit=self.settings.max_relative_residual)
            return solved

        return _given_back(self.close, work)

    def solve_gradient(self, coefficients: NDArray[np.complex128], frequency_hz: float, wanted: Wanted) -> SolvedGradient:
        """一個頻點的聲壓要的那幾列與全部伴隨乘積：解留在顯存、就地縮約，整份解不拉回來。右側要先聲源、後座位。"""
        wave_number_squared, weights = self._numbers(coefficients, frequency_hz)
        wanted.check(self._slabs.size, len(self._names))

        def work() -> SolvedGradient:
            require_unregistered()
            with named_failure(frequency_hz):
                contraction = self._contracting(wanted)
                found = self._solved(wave_number_squared, weights, frequency_hz)
                picked, products = contraction(found.solutions)
                solved = SolvedGradient(SolvedColumns(picked, found.residuals, found.refinement_steps), products)
            require_within(solved.picked, self._names, frequency_hz=frequency_hz, limit=self.settings.max_relative_residual)
            return solved

        return _given_back(self.close, work)

    def _numbers(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> tuple[float, NDArray[np.complex128]]:
        """還收不收題、組這一頻要的兩樣；都不碰卡，不合就照原樣丟，資源留著。"""
        if self._closed:
            raise DirectSolveError("求解資源已關閉")
        if self._loads is None:
            raise DirectContractError("還沒交右側")
        return self._slabs.numbers(coefficients, frequency_hz)

    def _contracting(self, wanted: Wanted) -> Contraction:
        """這一組係數的縮約在卡上；換了一組就先放掉舊的再建，兩份不同時佔顯存。放在求解前面：排不了、放不下就不必白解一頻。"""
        self._ready()
        try:
            if self._contraction is not None and not self._contraction.fits(wanted, len(self._names)):
                self._drop_contraction()
            held, card = self._contraction, self._card
            if card is None:
                raise DirectSolveError("求解資源已關閉")
            if held is None:
                # 先記在自己身上才去拿：建到一半被按中斷，收掉的時候也找得到。
                held = self._contraction = Contraction(card, wanted, size=self._slabs.size, columns=len(self._names))
                held.build()
        except (DirectContractError, DirectSolveError):
            raise
        except Exception as exc:
            raise FemDeviceUnavailable(f"顯卡不能用：建顯存裡的伴隨縮約失敗（{type(exc).__name__}: {exc}）") from exc
        return held

    def _solved(self, wave_number_squared: float, weights: NDArray[np.complex128], frequency_hz: float) -> CardSolution:
        """在卡上從組裝做到修好；解留在顯存。"""
        matrix, columns = self._ready()
        try:
            matrix.fill(wave_number_squared, weights)
            columns.first()
            residuals, steps = refine(columns.measure, columns.correct, names=self._names, frequency_hz=frequency_hz, goal=self._goal,
                                      limit=self.settings.max_relative_residual)
        except (ValueError, OSError, MemoryError) as exc:
            raise FemDeviceUnavailable(f"顯卡計算失敗：{frequency_hz} Hz（{type(exc).__name__}: {exc}）") from exc
        record_steps(self._ledger, steps, residuals, goal=self._goal, frequency_hz=frequency_hz)
        return CardSolution(columns.solutions, residuals, steps)

    def _ready(self) -> tuple[_Matrix, _Columns]:
        """這一題要的東西都在卡上：第一次才拿卡、搬固定模型，欄數變了才換掉右側那一段。

        固定模型在碰卡之前就攤開、核過；那裡不對是輸入壞了，照原樣丟，不報成「顯卡不能用」。"""
        loads = self._loads
        if loads is None:
            raise DirectContractError("還沒交右側")
        try:
            card, matrix = self._card, self._matrix
            if card is None or matrix is None:
                parts = self._slabs.parts()
                card = Card.__new__(Card)
                self._scope.keep(card.close)  # 還是空殼就先登記怎麼收，才讓它去拿：連最後一步剛做完就被按中斷，也收得到
                Card.__init__(card)
                self._card = card
                matrix = self._matrix = _Matrix(card, self._scope, parts, self._slabs.coefficients)
                self._scope.keep(self._drop_columns)
                self._scope.keep(self._drop_contraction)
            card.enter()
            if self._columns is not None and self._columns.columns != loads.shape[1]:
                self._drop_columns()  # 先放掉再建，兩份分解不同時佔顯存
            columns = self._columns
            if columns is None:
                # 先記在自己身上才去拿：建到一半被按中斷，收掉的時候也找得到。
                columns = self._columns = _Columns(card, matrix, loads.shape[1])
                columns.build()
                self._fresh = True
            if self._fresh:
                columns.take(loads)
                self._fresh = False
        except DirectContractError:
            raise
        except Exception as exc:
            raise FemDeviceUnavailable(f"顯卡不能用：建顯存裡的求解器失敗（{type(exc).__name__}: {exc}）") from exc
        return matrix, columns

    def _fetched(self, found: CardSolution) -> NDArray[np.complex128]:
        """把顯存裡的解拉回主機那一塊，交出不可寫的一份檢視。"""
        card = self._card
        if card is None:
            raise DirectSolveError("求解資源已關閉")
        if self._host is None or self._host.shape != found.solutions.shape:
            self._host = np.empty(found.solutions.shape, dtype=np.complex128)
        card.read(found.solutions, self._host)
        return _only_read(self._host)

    def _drop_columns(self) -> None:
        """放掉右側那一段；沒有就沒事。放完才忘掉它：放到一半出事，收掉的時候還找得到。"""
        if self._columns is not None:
            self._columns.close()
            self._columns = None

    def _drop_contraction(self) -> None:
        """放掉伴隨縮約那一段；規矩同上。"""
        if self._contraction is not None:
            self._contraction.close()
            self._contraction = None

    def close(self) -> None:
        """全部還給顯卡；可以重複叫。一樣放不掉不擋其他的，最後才報第一個錯。要放什麼、什麼次序，拿到的時候就登記好了。"""
        self._closed = True
        self._loads = self._host = None
        card, self._card, self._matrix = self._card, None, None

        def work() -> None:
            if card is not None:
                card.enter()
            self._scope.close()

        _given_back(self._scope.close, work)
