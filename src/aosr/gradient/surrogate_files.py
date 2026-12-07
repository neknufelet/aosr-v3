"""替身建模服務（``aosr.gradient.surrogate_build``）寫的檔、離開碼與「要等多久」的推估（#1098）。

這一支不載入 JAX 與物理（網頁行程照它讀進度）。一次建模＝一個工作資料夾：
- ``progress.json``：階段、完整解次數對預算、秩、每一輪的殘差與秒數、留出驗證解到第幾點（每一輪換名寫一次）；
- ``result.json``：建完才有：判決（放進格子／留出驗證沒過／閘門拒收）、停止原因、逐座位的兩個差、兩把尺；
- ``fixed_check_rounds.jsonl``：有固定材料候選時，開跑那一道固定材料核對每做一次（建模完一次、之後每補一輪重核一次）
  就加一列（每個候選一列：到這裡解了幾次、兩個差、過了沒；#1128，中間幾輪過不過、差多少事後查得到）；
- 格子裡的 ``retired.json``：換掉舊替身時留在新的那份旁邊（格式與找回那一份住 ``aosr.gradient.surrogate_retired``）；
- ``stage/``：先在這裡建好替身四件（模型、manifest、留出驗證收據、完整模型指紋）與訓練說明，閘門核過才整個換名進格子。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.material_gradient import FIXED_TARGET_PREFIX

if TYPE_CHECKING:
    from aosr.physics.fem_reduced_check import HoldoutScore

PROGRESS_FILE: Final = "progress.json"
RESULT_FILE: Final = "result.json"
STAGE_DIR: Final = "stage"
MODEL_FILE: Final = "surrogate.npz"
TRAINING_FILE: Final = "training.json"
FIXED_ROUNDS_FILE: Final = "fixed_check_rounds.jsonl"
PROGRESS_VERSION: Final = "aosr.gradient.surrogate_progress.v1"
RESULT_VERSION: Final = "aosr.gradient.surrogate_result.v1"

EXIT_INSTALLED: Final = 0
EXIT_FAILED: Final = 1
EXIT_STOPPED: Final = 3
EXIT_NOT_USABLE: Final = 4

Phase = Literal["preparing", "building", "fixed_checking", "validating", "checking", "installing"]
Verdict = Literal["installed", "not_validated", "gate_refused"]
ESTIMATE_LABEL: Final = "推估"
HOLDOUT_SKIP_REASON: Final = "這幾組的材料組合，分數本來就算不出來（完整計算也一樣），不算替身不準"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class RoundRecord(_Frozen):
    """一輪量完候選殘差的那一刻：到這裡解了幾次、秩、抽到的最大殘差、從建模開始過了幾秒。"""

    round: int = Field(ge=0)
    full_solves: int = Field(ge=0)
    rank: int = Field(ge=0)
    max_residual: float
    elapsed_s: float = Field(ge=0.0)


class SurrogateProgress(_Frozen):
    schema_version: Literal["aosr.gradient.surrogate_progress.v1"] = PROGRESS_VERSION
    phase: Phase
    started_at: float
    phase_started_at: float
    updated_at: float
    workers: int = Field(ge=1)
    dense_threads: int | None = None
    device: Literal["cpu", "gpu"] = "cpu"  # 完整解裝置（#1591）；舊檔沒有這一格就是 CPU
    device_reason: str | None = None  # 為什麼是這個裝置（auto 怎麼選的、或指定）；舊檔沒有這一格
    patches: int = Field(ge=1)
    dofs: int | None = None
    axis_points: int | None = None
    training_sets: int | None = None
    holdout_sets: int | None = None
    max_full_solves: int = Field(ge=1)
    stop_residual: float
    full_solves: int = Field(default=0, ge=0)
    rank: int | None = None
    rounds: tuple[RoundRecord, ...] = ()
    snapshot_seconds: float | None = None
    stop_reason: str | None = None
    build_seconds: float | None = None
    validation_done: int | None = None
    validation_total: int | None = None


class FixedCheckRound(_Frozen):
    """開跑那一道固定材料核對做一次、一個候選一列（#1128）：第幾次核、到這裡解了幾次完整解、秩、兩個差（dB）、
    差最多的頻點（過了是 None）、過了沒、這一次核花幾秒。"""

    check: int = Field(ge=1)
    full_solves: int = Field(ge=0)
    rank: int = Field(ge=0)
    target: str
    only: tuple[str, ...] | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None,
                                         description="准用好幾片時、單獨換的那一組（#1103 r1-1）；一起換那一組不寫這一格")
    frequency_db: float | None = Field(default=None, ge=0.0, description="算不出來（非有限數，判決照沒過）是 None")
    band_db: float | None = Field(default=None, ge=0.0, description="同上")
    worst_hz: float | None = None
    passed: bool
    seconds: float = Field(ge=0.0)


def read_fixed_rounds(path: Path) -> tuple[FixedCheckRound, ...]:
    """``fixed_check_rounds.jsonl`` 每一列；檔不在是空的，讀不懂的列不算（只給網頁看，判決照 ``result.json``）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    except OSError:
        return ()
    rows: list[FixedCheckRound] = []
    for line in text.splitlines():
        try:
            rows.append(FixedCheckRound.model_validate_json(line))
        except ValueError:
            continue
    return tuple(rows)


def _db(value: float | None) -> str:
    return "算不出來" if value is None else f"{value:.4g} dB"


def _only_words(only: Sequence[str] | None) -> str:
    from aosr.gradient.surrogate_fixed_checks import unit_words

    return "" if only is None else unit_words(only)


def fixed_round_lines(rows: Sequence[FixedCheckRound], labels: Mapping[str, str] | None = None) -> list[str]:
    """每一次核一行白話（建模日誌與網頁同一句）。``labels`` 給了（網頁：材料代號→材料庫顯示名）就印「名字」，
    對不到的照印目標代號（建模日誌不載入材料庫，印代號）。"""
    names = labels or {}

    def shown(target: str) -> str:
        code = target.removeprefix(FIXED_TARGET_PREFIX)
        return f"「{names[code]}」" if code in names else f"{target} "

    lines: list[str] = []
    for check in sorted({row.check for row in rows}):
        block = [row for row in rows if row.check == check]
        words = "；".join(
            f"{shown(row.target)}{_only_words(row.only)}逐頻 {_db(row.frequency_db)}、帶能量 {_db(row.band_db)}"
            + ("，過了" if row.passed else f"，沒過（最差在 {row.worst_hz:g} Hz）" if row.worst_hz is not None else "，沒過")
            for row in block)
        lines.append(f"固定材料核對第 {check} 次（完整解合計 {block[0].full_solves} 次、秩 {block[0].rank}）：{words}")
    return lines


class SurrogateResult(_Frozen):
    schema_version: Literal["aosr.gradient.surrogate_result.v1"] = RESULT_VERSION
    verdict: Verdict
    message: str
    stop_reason: str
    full_solves: int
    rank: int
    build_seconds: float
    validation_seconds: float | None = None
    device: Literal["cpu", "gpu"] = "cpu"  # 這份替身的完整解在哪個裝置解的（#1591）；舊檔沒有這一格就是 CPU
    device_reason: str | None = None
    # 每座位的差；固定材料核對算不出有限數的那一格寫 None（不可估，3a 替-25：修前整份判決寫不出來、整件變一般失敗）。
    frequency_db_by_seat: dict[str, float | None] = Field(default_factory=dict)
    band_db_by_seat: dict[str, float | None] = Field(default_factory=dict)
    # 只取「算得出」的組的最大分數差；沒有算得出的組才是 None。判決另看完整逐組證據與帶能量。
    score_error: float | None = Field(default=None, ge=0.0)
    # #1468 選填摘要：總組數含算得出、略過與判不過；略過原因用統一的產品句、不列類別。
    # 舊結果檔沒有這三格時照讀為 None，不推測略過數、不補略過句；這些格只供顯示，准用依據仍是驗證收據。
    holdout_total: int | None = Field(default=None, ge=0)
    holdout_skipped: int | None = Field(default=None, ge=0)
    holdout_skip_reason: str | None = None
    rulers: dict[str, float] = Field(default_factory=dict)
    within_contract: bool | None = None
    slot: str | None = None
    retired: str | None = None
    finished_at: float


def holdout_summary(records: Sequence[HoldoutScore]) -> tuple[float | None, int, str | None]:
    """只整理顯示用的最大差、略過數與統一白話原因，不參與准用重判。"""
    maximum = max((row.error for row in records if row.status == "算得出" and math.isfinite(row.error)), default=None)
    skipped = sum(row.status == "略過" for row in records)
    # 收據的逐組原因留作證據，產品不從它猜具體成因、也不截掉括號。
    return maximum, skipped, HOLDOUT_SKIP_REASON if skipped else None


def holdout_skip_text(total: int | None, skipped: int | None, reason: str | None) -> str:
    """結果與網頁共用的一句話；舊檔缺摘要或這次沒有略過，就不加句子。"""
    return f"{total} 組裡略過 {skipped} 組：{HOLDOUT_SKIP_REASON}" if total is not None and skipped and reason else ""


def device_warning(device: Literal["cpu", "gpu"], reason: str | None) -> str | None:
    """完整解沒用顯卡時給網頁的一句白話提醒（老闆 12-03：沒用顯卡要提醒，不然一直用 CPU 算也沒人發現）；用了顯卡回 None。"""
    if device == "gpu":
        return None
    return f"這次替身的完整解用處理器算、沒用顯卡（{reason or '舊紀錄沒寫原因'}），會慢好幾倍。"


def _per_round(progress: SurrogateProgress) -> tuple[float, int] | None:
    """最近一輪「真的有補完整解」的那一輪的秒數與補了幾次（一輪都還沒有就 None）。

    補訓練換一池時會先記一輪只量殘差、沒解（完整解次數跟上一輪一樣，秒數還含那一道固定材料核對）；拿它外推會變成
    「每輪補 1 次」（2-6c 示範推成 407317 秒，#1128），所以往前找有補的那一輪。"""
    rounds = progress.rounds
    for index in range(len(rounds) - 1, 0, -1):
        last, before = rounds[index], rounds[index - 1]
        if last.full_solves > before.full_solves:
            return last.elapsed_s - before.elapsed_s, last.full_solves - before.full_solves
    return (rounds[0].elapsed_s, rounds[0].full_solves) if rounds else None


def _per_solve(progress: SurrogateProgress) -> float | None:
    if progress.snapshot_seconds is None or progress.full_solves == 0:
        return None
    return progress.snapshot_seconds / progress.full_solves


def estimate(progress: SurrogateProgress, now: float, *, extending: bool = False) -> dict[str, object]:
    """還要等多久（推估）：照這一跑已經量到的秒數外推，不是保證。

    建模段：最近一輪的秒數 × 預算內最多還要幾輪（每輪補的次數照最近一輪），加上留出驗證那一段（點數 × 建模量到的
    每次完整解秒數）；輪越後越慢（秩越大，投影與殘差越貴），殘差先達標會提早停，所以兩頭都可能偏。
    ``extending``（已經核過一次固定材料、在補訓練）：每補一輪就重核、全過就停，所以只推「再補一輪」加留出驗證，
    另寫預算內最多還能補幾輪（#1128：照預算推成上百小時，實際補三輪約 18 分）。
    固定材料核對段（#1128：原本借用留出驗證的名字、也沒算後面那一段）：照這一段已解的速度外推剩下的點，加上留出驗證。
    留出驗證段：照這一段已解的速度外推剩下的點。
    """
    elapsed = max(0.0, now - progress.started_at)  # 系統時間被往回調時不給負秒數
    base: dict[str, object] = {"label": ESTIMATE_LABEL, "elapsed_s": elapsed, "remaining_s": None}
    validation_points = (None if progress.holdout_sets is None or progress.axis_points is None
                         else progress.holdout_sets * progress.axis_points)
    per_solve = _per_solve(progress)
    if progress.phase == "preparing":
        return base | {"basis": "還在匯出完整模型與算材料阻抗；建模第一輪做完才量得到速度"}
    if progress.phase == "building":
        measured = _per_round(progress)
        if measured is None or per_solve is None or validation_points is None:
            return base | {"basis": "建模第一輪還沒做完（起點那一批完整解在算），量到速度才推得出來"}
        seconds, solved = measured
        left = max(0, progress.max_full_solves - progress.full_solves)
        rounds_left = 0 if left == 0 else math.ceil(left / max(1, solved))
        validation_left = validation_points * per_solve
        if extending:
            build_left = seconds if rounds_left else 0.0
            return base | {"remaining_s": build_left + validation_left, "build_remaining_s": build_left,
                           "validation_remaining_s": validation_left,
                           "basis": (f"補訓練：每補一輪（最近一輪 {seconds:.0f} 秒）就重核固定材料、過了就停，先算再補一輪；"
                                     f"預算內最多再 {rounds_left} 輪。加留出驗證 {validation_points} 點 × 每次完整解 "
                                     f"{per_solve:.2f} 秒")}
        build_left = rounds_left * seconds
        return base | {"remaining_s": build_left + validation_left, "build_remaining_s": build_left,
                       "validation_remaining_s": validation_left,
                       "basis": (f"最近一輪 {seconds:.0f} 秒 × 預算內最多再 {rounds_left} 輪，加留出驗證 {validation_points} 點 × "
                                 f"每次完整解 {per_solve:.2f} 秒；輪越後越慢，殘差先達標會提早停")}
    if progress.phase == "fixed_checking":
        done, total = progress.validation_done or 0, progress.validation_total
        after = None if validation_points is None or per_solve is None else validation_points * per_solve
        if total is None or after is None or (done == 0 and per_solve is None):
            return base | {"basis": "固定材料核對剛開始，還量不到速度"}
        rate = max(0.0, now - progress.phase_started_at) / done if done > 0 else per_solve
        assert rate is not None
        check_left = max(0, total - done) * rate
        return base | {"remaining_s": check_left + after, "validation_remaining_s": after,
                       "basis": (f"固定材料核對已解 {done}／{total} 點（照這一段的速度外推），之後還有留出驗證 "
                                 f"{validation_points} 點 × 每次完整解 {per_solve:.2f} 秒；沒過要先補訓練再核，會再加")}
    if progress.phase == "validating":
        done, total = progress.validation_done or 0, progress.validation_total or validation_points
        if total is None:
            return base | {"basis": "留出驗證點數還沒記下"}
        if done > 0:
            rate = max(0.0, now - progress.phase_started_at) / done
            basis = f"留出驗證已解 {done}／{total} 點，照這一段的速度外推"
        elif per_solve is not None:
            rate = per_solve
            basis = f"留出驗證 {total} 點 × 建模量到的每次完整解 {per_solve:.2f} 秒"
        else:
            return base | {"basis": "留出驗證剛開始，還量不到速度"}
        remaining = max(0, total - done) * rate
        return base | {"remaining_s": remaining, "validation_remaining_s": remaining, "basis": basis}
    return base | {"remaining_s": 0.0, "basis": "建完、驗完，正在用搜尋開跑那一道閘門核對並放進格子"}
