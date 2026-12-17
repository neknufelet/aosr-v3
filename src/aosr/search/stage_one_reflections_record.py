"""決賽早反射提醒單的存檔契約（#1991）：那一席帶的摘要，與自己那一份完整存檔；不讀檔、不計算。"""
from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.reporting.early_reflection_advisory import (
    NOTICE, AdvisorySummary, CeilingAdvice, CornerAdvice, EarlyReflectionAdvisory, WallOpening,
)

REFLECTIONS_SCHEMA_VERSION: Final = "aosr.stage_one_early_reflections.v1"
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ReflectionDigest(BaseModel):
    """掛在決賽那一席上的摘要；逐條路徑留在自己的存檔裡。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.stage_one_early_reflections.v1"] = REFLECTIONS_SCHEMA_VERSION
    notice: Literal["只提醒、不計分、不淘汰"] = NOTICE
    trial_number: int
    state: Literal["pending", "done", "failed"] = "pending"
    record_file: str = Field(description="完整提醒單（含逐條路徑）的存檔")
    advisory_schema_version: str | None = None
    geometry_digest: str | None = Field(default=None, description="提醒單綁的幾何指紋")
    openings: tuple[WallOpening, ...] = Field(default=(), description="這次當成門窗的分區")
    unrecognized_zones: tuple[str, ...] = Field(default=(), description="認不出是不是門窗、沒算進門窗的分區（牆面:代號）")
    summary: AdvisorySummary | None = None
    ceiling: CeilingAdvice | None = None
    corners: CornerAdvice | None = None
    reason: str = ""

    @model_validator(mode="after")
    def _parts_or_reason(self) -> Self:
        parts = (self.advisory_schema_version, self.geometry_digest, self.summary, self.ceiling, self.corners)
        if any((value is not None) != (self.state == "done") for value in parts):
            raise ValueError("早反射提醒：算出來才有指紋、摘要、天花與切角，而且要齊")
        if (self.state == "failed") != bool(self.reason):
            raise ValueError("早反射提醒：沒算成要寫原因，其餘不寫")
        return self


class ReflectionFile(BaseModel):
    """自己的存檔：摘要加完整提醒單；兩份對不上就拒收。"""

    model_config = _FROZEN
    digest: ReflectionDigest
    advisory: EarlyReflectionAdvisory

    @model_validator(mode="after")
    def _digest_of_advisory(self) -> Self:
        digest, advisory = self.digest, self.advisory
        if (digest.advisory_schema_version, digest.openings, digest.summary, digest.ceiling, digest.corners) != (
                advisory.schema_version, advisory.openings, advisory.summary, advisory.ceiling, advisory.corners):
            raise ValueError("摘要跟完整提醒單對不上")
        return self
