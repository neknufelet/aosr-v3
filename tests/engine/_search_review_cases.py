"""審查補題的聲道底線樣本；淘汰由正式排名層判定。"""

from aosr.scoring.contract import CandidateEvaluation, ChannelMatchingPayload
from tests.engine.test_channel_matching_cost import _safe_measured, _with_metric_summary


def with_matching(candidate: CandidateEvaluation, *, breached: bool) -> CandidateEvaluation:
    evaluation = _safe_measured(direct_time_cost_enabled=False)
    if breached:
        evaluation = _with_metric_summary(evaluation, metric="broadband_level_difference", mean=0.0, worst=100.0)
    payload = evaluation.payload
    assert isinstance(payload, ChannelMatchingPayload)
    # 六甲起排名會核聲道組指紋：樣本沿用候選自己音色宣告的聲道組，才不會被當成錯組評估。
    groups = {
        group for item in candidate.evaluations
        if (group := getattr(item.payload, "channel_group_fingerprint", None)) is not None
    }
    update: dict[str, object] = {"candidate_id": candidate.candidate_id}
    if len(groups) == 1:
        update["channel_group_fingerprint"] = groups.pop()
    evaluation = evaluation.model_copy(update={
        "candidate_id": candidate.candidate_id,
        "payload": payload.model_copy(update=update),
    })
    return CandidateEvaluation.model_validate(candidate.model_dump() | {
        "evaluations": (*candidate.evaluations, evaluation),
    })
