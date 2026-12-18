"""低頻有限元素分片的公開入口：固定先過方案的家具擺放關，再原樣交給 :mod:`aosr.reporting._fem_slices_core`。

這一支只是薄門面（#2000）：輸入、連續切段、鑰匙、求解、分片序列化與讀回全部住核心，這裡不留任何會影響低頻數值的程式。
家具擺放關（直達被擋、喇叭高度、家具越界）固定用 :func:`aosr.reporting.validation.furniture_gate`，呼叫端換不掉也省不了；
簽名跟 #2000 以前一樣，既有呼叫端不用改。

有限元素分片身分 ``fem-v1``（:mod:`aosr.reporting.fem_identity`）的閉包從核心算起，不從這一支：家具關要用家具盒子與遮擋幾何，
算進去的話只改家具反射、板邊或路徑表，存下的低頻分片就全部作廢。家具關只丟 :class:`~aosr.reporting.validation.SchemeValidationError`、
不回傳任何東西，改不到求解輸入。
"""
from __future__ import annotations

from collections.abc import Sequence

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.reporting import _fem_slices_core as _core
from aosr.reporting._fem_slices_core import (
    FROZEN as FROZEN,
    CornerRow as CornerRow,
    FemCandidate as FemCandidate,
    FemInputs as FemInputs,
    FemKey as FemKey,
    FemPair as FemPair,
    FemShard as FemShard,
    HexPoint as HexPoint,
    Index as Index,
    ShardIdentityMismatch as ShardIdentityMismatch,
    _corner_impedances as _corner_impedances,
    check_gpu_limit as check_gpu_limit,
    fem_inputs as fem_inputs,
    plan_from_hex as plan_from_hex,
    plan_hex as plan_hex,
    shard_device as shard_device,
    slice_indices as slice_indices,
)
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import furniture_gate


def _checked_fem_inputs(scheme: Scheme, *, capabilities: CapabilityTable,
                        directivity: DirectivityDefaults) -> tuple[Scheme, FemInputs]:
    """先過 ``checked_inputs``（含家具擺放關），再從第一對驗過的輸入取有限元素的值。"""
    return _core._checked_fem_inputs(scheme, capabilities=capabilities, directivity=directivity,
                                     furniture_gate=furniture_gate)


def solve_slice(
    schemes: Sequence[Scheme], *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
    slices: int, slice_index: int, physics_identity: str, fem_identity: str | None = None,
) -> FemShard:
    """整批先驗（含家具擺放關）再比較有限元素鑰匙；不同就報錯，不偷偷拆批或換求解法。"""
    return _core.solve_slice(schemes, capabilities=capabilities, directivity=directivity, slices=slices,
                             slice_index=slice_index, physics_identity=physics_identity,
                             furniture_gate=furniture_gate, fem_identity=fem_identity)


def energies_from_shards(
    shards: Sequence[FemShard], *, scheme: Scheme, capabilities: CapabilityTable,
    directivity: DirectivityDefaults, physics_identity: str, fem_identity: str | None = None,
) -> dict[tuple[str, str], tuple[float, ...]]:
    """先驗方案（含家具擺放關），再核對身分、鑰匙、座標與完整覆蓋，依索引放回整條軸，檔案順序無關。"""
    return _core.energies_from_shards(shards, scheme=scheme, capabilities=capabilities, directivity=directivity,
                                      physics_identity=physics_identity, furniture_gate=furniture_gate,
                                      fem_identity=fem_identity)
