"""終點那兩份正式 04 留下的紀錄長什麼樣：哪一版 04 算的、六類評分結論、能不能互相比的身分、聲壓差（#2208）。

這裡只認資料，不跑 04、不讀檔；怎麼算在 :mod:`aosr.gradient.formal_04`，怎麼判勝負在 :mod:`aosr.gradient.formal_verdict`，
寫進哪個檔在 :mod:`aosr.gradient.result_documents`。
"""
from __future__ import annotations

import hashlib
import json
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.scoring.category_registry import CATEGORY_REGISTRY
from aosr.scoring.ranking_models import CandidateStatus

FORMAL_RECEIPT_VERSION: Final = "aosr.gradient.formal_04.v1"
FORMAL_COMPARISON_VERSION: Final = "aosr.gradient.formal_comparison.v1"
# 分數表的列序（類別代號）；跟六類常數那一份逐字相同由考卷守，這裡不為了六個字載入 JAX。
FORMAL_CATEGORIES: Final = tuple(category.value for category in CATEGORY_REGISTRY)
LOW_BAND_HZ: Final = 100.0  # 報表另列「100 Hz 以下」的最大差，只報不判
SHA256: Final = r"^[0-9a-f]{64}$"
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def content_digest(content: object) -> str:
    """一份內容的摘要：鍵排好、不留空白的 JSON 取 SHA-256。"""
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FloorBreach(BaseModel):
    """正式評分淘汰時踩到的一條硬底線（#1795）：原因代碼、最差值、上限、單位、哪兩支聲道、哪個座位。
    只有聲道匹配四條帶數字；其他原因只有代碼，數字那幾格是空的。"""

    model_config = _FROZEN
    reason: str = Field(min_length=1)
    worst: float | None = None
    limit: float | None = None
    unit: str | None = None
    roles: tuple[str, str] | None = None
    receiver_id: str | None = None


class FormalVersion(BaseModel):
    """「同一版 04」是哪幾樣：計算程式的指紋、物理身分、這個用途的評分設定指紋。"""

    model_config = _FROZEN
    program_fingerprint: str = Field(pattern=r"^calc-v1:[0-9a-f]{64}$")
    physics_identity: str = Field(pattern=r"^phys-v1:[0-9a-f]{64}$")
    purpose_settings_fingerprint: str = Field(pattern=SHA256)


class FormalComparisonIdentity(BaseModel):
    """兩份規格能不能在同一張正式排名上比：整份相等才准比。

    ``setting_digest`` 是方案去掉代號與牆面材料之後的內容（房間、平面、用途、喇叭、座位、聲道組、家具、反射板、分區怎麼切、
    低頻軸、整面的散射）；``original_key`` 是原牆那一份正式 04 的鑰匙。"""

    model_config = _FROZEN
    format_version: Literal["aosr.gradient.formal_comparison.v1"] = FORMAL_COMPARISON_VERSION
    purpose: str = Field(min_length=1)
    setting_digest: str = Field(pattern=SHA256)
    original_key: str = Field(pattern=SHA256)
    receiver_set_fingerprint: str = Field(min_length=1)
    channel_group_fingerprint: str = Field(min_length=1)
    version: FormalVersion

    @property
    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


class FormalScores(BaseModel):
    """一份正式 04 的評分結論，照抄既有正式排名：排名狀態、總分（沒進排名是 None）、六類代價、每一類有沒有評出來與原因代碼、
    踩到的硬底線。"""

    model_config = _FROZEN
    status: CandidateStatus
    total: float | None
    categories: dict[str, float | None]
    states: dict[str, str]
    reasons: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    floor_breaches: tuple[FloorBreach, ...] = ()


class PressureGap(BaseModel):
    """兩份低頻複數聲壓逐喇叭、逐座位、逐頻的差：音量差（dB）的平均、最大與 100 Hz 以下最大，另列複數相對差的最大。只報不判。"""

    model_config = _FROZEN
    points: int = Field(ge=1, strict=True)
    mean_db: float = Field(ge=0.0)
    max_db: float = Field(ge=0.0)
    max_at_hz: float = Field(gt=0.0)
    max_below_100_hz_db: float | None = Field(ge=0.0)
    max_relative: float = Field(ge=0.0)


class FormalReceipt(BaseModel):
    """共用夾裡一份算好的 04 的收據：哪一把鑰匙、哪一版、結果檔的 SHA-256。沒有收據的結果檔是寫到一半的，不採信。"""

    model_config = _FROZEN
    format_version: Literal["aosr.gradient.formal_04.v1"] = FORMAL_RECEIPT_VERSION
    key: str = Field(pattern=SHA256)
    version: FormalVersion
    result_sha256: str = Field(pattern=SHA256)
    finished_at: str
