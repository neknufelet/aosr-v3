"""把相容方案交給既有排名器並保留不相容分表。"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date
import json

from aosr.config.quality_targets import QualityTargets
from aosr.scoring.ranking import rank_candidates
from aosr.scoring.contract import QualityCategory
from aosr.scoring.ranking_models import ComparisonIdentity, RankingContext, RankingResult
from aosr.reporting.calculation_fingerprint import short_fingerprint
from aosr.reporting.result import SchemeResult


def comparison_problems(results: Sequence[SchemeResult]) -> tuple[str, ...]:
    """列出所有固定身分不符，讓每個入口給同一份拒收理由。"""
    if not results:
        return ("比較至少需要一份方案結果",)
    first = results[0]
    seen: dict[str, int] = {}
    problems: list[str] = []
    for index, result in enumerate(results, start=1):
        name = f"第 {index} 份 {result.scheme.scheme_id}"
        if result.scheme.scheme_id in seen:
            problems.append(f"{name} 的候選代號重複："
                            f"第 {seen[result.scheme.scheme_id]} 份 {result.scheme.scheme_id}／{name}")
        seen[result.scheme.scheme_id] = index
        if result.scheme.purpose != first.scheme.purpose:
            problems.append(f"{name} 的用途（purpose）不同：{first.scheme.purpose}／{result.scheme.purpose}")
        if result.scheme.channel_group.fingerprint != first.scheme.channel_group.fingerprint:
            problems.append(f"{name} 的聲道組指紋不同："
                            f"{first.scheme.channel_group.fingerprint[:7]}／"
                            f"{result.scheme.channel_group.fingerprint[:7]}")
        if result.physics_identity != first.physics_identity:
            # 兩份互比、不是跟現在比：兩份都點名，避免把第 N 份誤認為唯一舊的。
            problems.append(f"第 1 份 {first.scheme.scheme_id} 與{name} 的物理計算的程式或設定不同：物理身分 "
                            f"{short_fingerprint(first.physics_identity)}／"
                            f"{short_fingerprint(result.physics_identity)}——要重算物理才能比")
    return tuple(problems)


def identity_difference_groups(ranking: RankingResult, identity: Sequence[ComparisonIdentity]
                               ) -> tuple[tuple[str, tuple[QualityCategory, ...]], ...]:
    """不能同表的原因分三組：主表有、這一份沒有；這一份有、主表沒有；同一類但身分不同。空的組不列。"""
    main = {part.category: part for part in ranking.header.main_table_identity}
    mine = {part.category: part for part in identity}
    groups = (
        ("少了", tuple(category for category in main if category not in mine)),
        ("多了", tuple(category for category in mine if category not in main)),
        ("同一類但身分不同", tuple(category for category in mine
                                  if category in main and mine[category] != main[category])),
    )
    return tuple((label, categories) for label, categories in groups if categories)


def sampling_axes_differ(ranking: RankingResult, identity: Sequence[ComparisonIdentity]) -> bool:
    """只看低頻評估實際使用的軸，不拿方案宣告的軸替代。舊支撐沒有軸時保留一般條件差異說明。"""
    category = QualityCategory.LOW_FREQUENCY_RESPONSE
    main = next((part for part in ranking.header.main_table_identity if part.category is category), None)
    other = next((part for part in identity if part.category is category), None)
    if main is None or other is None:
        return False
    try:
        # 比較支撐是既有的 JSON 字串邊界；先核形狀再讀取樣軸。
        left: object = json.loads(main.assessed_support)
        right: object = json.loads(other.assessed_support)
    except json.JSONDecodeError:
        return False
    first_axis = left.get("low_frequency_axis") if isinstance(left, dict) else None
    second_axis = right.get("low_frequency_axis") if isinstance(right, dict) else None
    return isinstance(first_axis, str) and isinstance(second_axis, str) and first_axis != second_axis


def identity_difference(ranking: RankingResult, identity: Sequence[ComparisonIdentity]) -> str:
    """不能同表的原因（命令列用類別代號）。"""
    detail = "；".join(f"{label} {','.join(category.value for category in categories)}"
                      for label, categories in identity_difference_groups(ranking, identity))
    return "與主表的比較身分不同" + (f"：{detail}" if detail else "")


def compare_results(results: Sequence[SchemeResult], *, quality_targets: QualityTargets,
                    run_date: date) -> RankingResult:
    """先核固定身分；主表仍由排名層依比較身分決定。"""
    problems = comparison_problems(results)
    if problems:
        raise ValueError("；".join(problems))
    first = results[0]
    context = RankingContext(
        purpose=first.scheme.purpose,
        receiver_set_fingerprint=first.scheme.receiver_set.fingerprint,
        channel_group_fingerprint=first.scheme.channel_group.fingerprint,
        run_date=run_date, engine_version=first.program_fingerprint,
    )
    return rank_candidates([result.candidate for result in results], quality_targets, context)
