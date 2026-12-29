"""兩份規格哪一份比較好：只照未注入的正式 04 判（#2208）。

能不能比看 :func:`aosr.gradient.formal_04.formal_comparison_identity`（同房間、同用途、同擺法、同原牆、同評分設定、同一版 04）；
分高下照既有正式六類排名。搜尋分數只列出來給人看，不參與。載入這一支不拉 JAX：網頁行程要用。
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.folder_files import ENDPOINT_FILE
from aosr.gradient.formal_04 import (
    InjectedFem, checked_formal, formal_comparison_identity, formal_key, formal_scores, ranked_results, refuse_injected, relabelled,
    result_version,
)
from aosr.gradient.formal_records import FormalComparisonIdentity, FormalScores
from aosr.gradient.result_documents import FormalRun, endpoint_stale_reasons, read_direct_endpoint, read_direct_project
from aosr.reporting.result import SchemeResult
from aosr.scoring.ranking_models import CandidateStatus

_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
VerdictState = Literal["decided", "tied", "same_spec", "stopped", "failed", "incomplete", "not_comparable", "unranked"]


class FormalCandidate(NamedTuple):
    """參加比較的一份規格：名字（畫面與回報用）、它與它那份原牆的正式 04；沒算成、被停的照實帶著。
    ``search_total`` 是搜尋時的總分，只給人看。"""

    name: str
    chosen: SchemeResult | None = None
    original: SchemeResult | None = None
    error: str | None = None
    stopped: bool = False
    search_total: float | None = None


class FormalRow(BaseModel):
    """一份規格在比較裡的那一列；沒算成的分數是空的。``improvement`` 是原牆減選定（正的是比原牆好）。"""

    model_config = _FROZEN
    name: str
    key: str | None = None
    scores: FormalScores | None = None
    original_total: float | None = None
    improvement: float | None = None
    search_total: float | None = None
    search_gap: float | None = None
    error: str | None = None


class FormalVerdict(BaseModel):
    """兩份（或更多份）規格的正式比較。``winner`` 只在 ``state`` 是 ``decided`` 時有；其他狀態一律沒有勝者，``reason`` 講為什麼。"""

    model_config = _FROZEN
    state: VerdictState
    reason: str = Field(min_length=1)
    winner: str | None = None
    identity: FormalComparisonIdentity | None = None
    rows: tuple[FormalRow, ...]

    @model_validator(mode="after")
    def _winner_only_when_decided(self) -> Self:
        if (self.winner is not None) != (self.state == "decided"):
            raise ValueError("分出高下才有勝者，其他狀態一律沒有")
        if self.winner is not None and self.winner not in {row.name for row in self.rows}:
            raise ValueError("勝者要是參加比較的那幾份之一")
        return self


def _difference(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else first - second


def _row(candidate: FormalCandidate, quality_targets_path: Path) -> FormalRow:
    if candidate.chosen is None or candidate.original is None:
        return FormalRow(name=candidate.name, search_total=candidate.search_total, error=candidate.error)
    refuse_injected(candidate.chosen)
    refuse_injected(candidate.original)
    scores = formal_scores(candidate.chosen, quality_targets_path=quality_targets_path)
    base = formal_scores(candidate.original, quality_targets_path=quality_targets_path).total
    return FormalRow(name=candidate.name, key=formal_key(candidate.chosen.scheme, result_version(candidate.chosen)), scores=scores,
                     original_total=base, improvement=_difference(base, scores.total), search_total=candidate.search_total,
                     search_gap=_difference(candidate.search_total, scores.total), error=candidate.error)


def _shared_identity(candidates: Sequence[FormalCandidate], quality_targets_path: Path) -> FormalComparisonIdentity | str:
    """大家共同的比較身分；對不上就回一句為什麼不能比。"""
    identities: list[FormalComparisonIdentity] = []
    for candidate in candidates:
        assert candidate.chosen is not None and candidate.original is not None
        version = result_version(candidate.chosen)
        if version != result_version(candidate.original):
            return f"{candidate.name} 的選定規格與原牆不是同一版 04 算的"
        try:
            identities.append(formal_comparison_identity(candidate.chosen.scheme, candidate.original.scheme, version))
        except ValueError as error:
            return f"{candidate.name}：{error}"
    first = identities[0]
    for candidate, identity in zip(candidates[1:], identities[1:], strict=True):
        if identity.version != first.version:
            return f"{candidates[0].name} 與 {candidate.name} 不是同一版 04 算的，要用同一版重算才能比"
        if identity.original_key != first.original_key:
            return f"{candidates[0].name} 與 {candidate.name} 的原牆不是同一份，不能比"
        if identity != first:
            return f"{candidates[0].name} 與 {candidate.name} 的房間、擺法、用途或分區不同，不能比"
    current = load_quality_targets(quality_targets_path).purpose(first.purpose).fingerprint
    return first if current == first.version.purpose_settings_fingerprint else "評分設定在算完之後改過，要重新評分才能比"


def formal_verdict(candidates: Sequence[FormalCandidate], *, expected: int = 2, stopped: bool = False,
                   quality_targets_path: Path | None = None) -> FormalVerdict:
    """哪一份規格比較好，只看正式 04。全部算完、比較身分整份相等、沒有停止也沒有失敗，才照既有正式六類排名取第一名；
    總分一樣是平手，不另立規則。搜尋分數不參與：04 反過來就照 04。"""
    targets = quality_targets_path or config_path("quality_targets.toml")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("參加比較的名字不可重複")
    rows = tuple(_row(candidate, targets) for candidate in candidates)

    def undecided(state: VerdictState, reason: str, identity: FormalComparisonIdentity | None = None) -> FormalVerdict:
        return FormalVerdict(state=state, reason=reason, identity=identity, rows=rows)

    if stopped or any(candidate.stopped for candidate in candidates):
        return undecided("stopped", "有一份被停掉了，不判哪一份比較好")
    failed = [candidate.name for candidate in candidates if candidate.error is not None]
    if failed:
        return undecided("failed", f"{'、'.join(failed)} 的正式 04 沒算成，不判哪一份比較好")
    if len(candidates) != expected or expected < 2 or any(row.scores is None for row in rows):
        return undecided("incomplete", "正式 04 還沒全部算完，先不判哪一份比較好")
    identity = _shared_identity(candidates, targets)
    if isinstance(identity, str):
        return undecided("not_comparable", identity)
    distinct = {row.key: candidate for row, candidate in reversed(list(zip(rows, candidates, strict=True)))}
    if len(distinct) == 1:
        return undecided("same_spec", "選定的是同一份規格，結果相同", identity)
    return _ranked_verdict(list(distinct.values()), targets, identity, rows)


def _ranked_verdict(candidates: Sequence[FormalCandidate], quality_targets_path: Path, identity: FormalComparisonIdentity,
                    rows: tuple[FormalRow, ...]) -> FormalVerdict:
    """不同規格放進同一張正式排名：有一份沒評完或落到別張表就不判；淘汰的沒有名次，剩下的照名次。"""
    results = [relabelled(candidate.chosen, candidate.chosen.scheme.model_copy(update={"scheme_id": candidate.name}))
               for candidate in candidates if candidate.chosen is not None]
    ranked = ranked_results(results, quality_targets_path)
    status = {candidate.name: ranked.status_of(candidate.name) for candidate in candidates}
    unranked: tuple[tuple[CandidateStatus, VerdictState, str], ...] = (
        (CandidateStatus.NOT_EVALUATED, "incomplete", "有必評的類別評不出來"),
        (CandidateStatus.NOT_COMPARABLE, "not_comparable", "評分條件不同，不在同一張排名表"))
    for wanted, state, words in unranked:
        if found := [name for name, value in status.items() if value is wanted]:
            return FormalVerdict(state=state, reason=f"{'、'.join(found)} {words}，不判哪一份比較好", identity=identity, rows=rows)
    if not ranked.rankable:
        return FormalVerdict(state="unranked", reason="每一份都踩到正式評分的硬底線，沒有名次", identity=identity, rows=rows)
    out = [name for name, value in status.items() if value is CandidateStatus.ELIMINATED]
    best = min(row.total_cost for row in ranked.rankable)
    leaders = [row.candidate_id for row in ranked.rankable if row.total_cost == best]
    if len(leaders) > 1:
        return FormalVerdict(state="tied", reason=f"{'、'.join(leaders)} 的正式總分相同，分不出哪一份比較好", identity=identity, rows=rows)
    return FormalVerdict(state="decided", reason=f"正式 04 的總分 {leaders[0]} 最低" + (
        f"（{'、'.join(out)} 踩到硬底線，沒有名次）" if out else ""), winner=leaders[0], identity=identity, rows=rows)


# ---- 從搜尋資料夾讀出參加比較的一份 ----

def _run_result(folder: Path, run: FormalRun, words: str) -> SchemeResult:
    content = (folder / run.report_file).read_bytes()
    if hashlib.sha256(content).hexdigest() != run.report_sha256:
        raise ValueError(f"{words}的 04 報告檔跟終點綁的不同")
    result = SchemeResult.model_validate_json(content)
    if run.key is None:
        refuse_injected(result)
        return result
    return checked_formal(result, run.key)


def formal_candidate(folder: Path, name: str) -> FormalCandidate:
    """把一個直解搜尋資料夾的終點讀成參加比較的一份（只讀）：還沒做終點就是還沒算完；檔對不上、讀不開都算沒算成，照講原因。"""
    if not (folder / ENDPOINT_FILE).is_file():
        return FormalCandidate(name)
    try:
        record, project = read_direct_endpoint(folder), read_direct_project(folder)
        if stale := endpoint_stale_reasons(folder, project.gradient_id, record):
            raise ValueError("、".join(stale))
        return FormalCandidate(name, _run_result(folder, record.chosen, "選定規格"), _run_result(folder, record.original, "原牆"),
                               search_total=record.search_total)
    except InjectedFem:
        raise
    except (OSError, ValueError) as error:
        return FormalCandidate(name, error=str(error))
