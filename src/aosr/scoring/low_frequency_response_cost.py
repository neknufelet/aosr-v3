"""低頻頻響類代價：三項低頻尺的三軸相加（``sum3``）；外層類權重由排名登記簿提供，這裡不碰。"""
from __future__ import annotations

import hashlib
import json

from aosr.config.quality_targets import EntryStatus, QualityPurpose, WeightTable
from aosr.scoring.contract import CategoryCost, CategoryEvaluation, EvaluationState
from aosr.scoring.cost_shapes import shape_cost
from aosr.scoring.low_frequency_response_contract import LegacyLowFrequencyResponsePayload, LowFrequencyResponsePayload
from aosr.scoring.low_frequency_three_axis import score_three_axis
from aosr.scoring.low_frequency_three_axis_contract import AXIS_COMPONENTS
from aosr.scoring.low_frequency_three_axis_settings import SETTING_KEYS, three_axis_settings_from_section

# 這類的尺住第一階段那一段；排名註冊表據此選同用途的 section（設定段）。
settings_scope = "stage_one"
evaluator_keys = SETTING_KEYS


def settings_fingerprint(section: QualityPurpose) -> str:
    """現在的登記簿量這一類會記下的設定指紋；結果清單與搜尋報告拿它比存檔，跟評估器記的是同一個。"""
    return three_axis_settings_from_section(section).fingerprint


def component_weights(section: QualityPurpose) -> dict[str, float]:
    """每個細項在類代價裡的權重：細項自己的權重 × 它那一軸的權重。"""
    settings = three_axis_settings_from_section(section)
    return {name: settings.weight(name) * settings.axis_weight(axis)
            for axis, names in AXIS_COMPONENTS.items() for name in names}


def comparison_support(evaluation: CategoryEvaluation) -> str:
    """回低頻實際計分的量法之可讀正規 JSON：左右各自量或相加後量、取樣軸、各頻段與平滑截尾、主位與周圍點、各聲道。

    兩邊任一格不同就不是同一把尺，排名表分表、改善表不相減（逐塊審主線第六步 Astra 高 6-01：
    修前沒有這一格，每八度 24 點與每 1 Hz 細算被當同一把尺）。``basis`` 一定要在：相加後量的少左右差那一項，
    設定指紋卻一樣，只靠指紋分不開。"""
    payload = evaluation.payload
    if not isinstance(payload, LowFrequencyResponsePayload) or payload.evaluation.payload is None:
        return ""
    measured = payload.evaluation
    # 量測契約已守住每條曲線同一組六點，所以聯集就是每一條自己的那一組，遮不住哪一條缺件。
    seats = sorted({(seat.receiver_id, seat.direction_relative_to_primary)
                    for curve in payload.evaluation.payload.curves for seat in curve.seats})
    return json.dumps(
        {
            "basis": payload.basis,
            "channel_summation": payload.channel_summation,
            "low_frequency_axis": measured.low_frequency_axis.value,
            "measure": measured.measure.model_dump(mode="json"),
            "primary_receiver_id": payload.primary_receiver_id,
            "seats": [list(seat) for seat in seats],
            "speakers": sorted([speaker, measured.state] for speaker in payload.speaker_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def cost_evaluation(
    evaluation: CategoryEvaluation, purpose: QualityPurpose, cost_settings_fingerprint: str,
) -> CategoryEvaluation:
    """用當次登記簿重算三軸相加，不信上游代價；不另外抄公式或另設淘汰條件。"""
    if evaluation.state is not EvaluationState.MEASURED:
        raise ValueError("低頻頻響代價只接 measured 評估")
    payload = evaluation.payload
    if isinstance(payload, LegacyLowFrequencyResponsePayload):
        raise ValueError("這份低頻頻響是舊版兩項合分量的，要先照現在的三項低頻尺重新量過才能排名")
    if not isinstance(payload, LowFrequencyResponsePayload):
        raise TypeError("低頻頻響代價必須收到 LowFrequencyResponsePayload")
    settings = three_axis_settings_from_section(purpose)
    # 左右差還沒平滑的舊版（#2161 之前）在這裡被拒收：頻段設定相同，靠量法版本認。
    score = score_three_axis(payload.evaluation, settings)
    if score.sum3 is None:
        raise ValueError("可估的低頻頻響沒有三項和")
    fingerprint = hashlib.sha256(
        (cost_settings_fingerprint + ":" + settings.fingerprint).encode("utf-8")).hexdigest()
    return CategoryEvaluation.model_validate({**evaluation.model_dump(),
        "state": EvaluationState.COSTED,
        # 類代價直接取核准的三項和：先在每一軸裡加總，三軸再乘軸權重加總。七個細項攤平一次加總在數學上相等，浮點上不保證
        # 逐位相同（登記的權重實測至多差最後一位，軸權重不是 1 時更多）；要逐位重建就照這個層次。
        "category_cost": CategoryCost(value=score.sum3,
            # 分項跟別類同一個寫法：未乘權重的代價，權重另列（``component_weights``）；分項乘權重加總才是類代價。
            components={item.name: shape_cost(settings.target(item.name), (item.value_db,))
                        for item in score.components},
            cost_settings_fingerprint=fingerprint)})


def registry_sources(purpose: QualityPurpose) -> tuple[tuple[str, EntryStatus], ...]:
    """排名表頭列出真正使用的三項尺條目；沒有資格、底線或複核警戒。"""
    records: list[tuple[str, EntryStatus]] = []
    for key in SETTING_KEYS:
        entry = purpose.entry(key)
        if isinstance(entry, WeightTable):
            records.extend((f"{key}.{item.name}", item.status) for item in entry.item)
        else:
            records.append((key, entry.status))
    return tuple(records)
