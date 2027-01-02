"""方案進求解前不看家具幾何的那幾關（#2000 從 :mod:`aosr.reporting.validation` 搬出，那一支照舊轉出同名）。

順序照舊：方案格式 → 非長方形房間的平面 → 家具擺放 → 逐對報表輸入 → 共用場景指紋。家具那一關（直達被擋、
喇叭高度）要用家具盒子與遮擋幾何，由呼叫端以 ``furniture_gate`` 交進來，在原來的位置呼叫；這一支不匯入家具幾何，
低頻有限元素分片身分 ``fem-v1`` 的閉包才不會把家具反射與路徑一族收進去。家具關只會丟 :class:`SchemeValidationError`、
不回傳任何東西，所以交進哪一支都不會改到求解輸入。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.geometry.shoebox import Point
from aosr.physics import report_input
from aosr.geometry import report_validation
from aosr.geometry.report_source import default_source_model
from aosr.scoring.scheme import Scheme, expected_pairs, pair_input_document, scheme_from_document
from aosr.geometry.report_plan import effective_plan, plan_limits


@dataclass(frozen=True)
class SchemeProblem:
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}：{self.message}"


class SchemeValidationError(ValueError):
    def __init__(self, problems: tuple[SchemeProblem, ...]) -> None:
        self.problems = problems
        super().__init__("；".join(str(problem) for problem in problems))


# 家具擺放關：有家具或喇叭擺法時呼叫；有問題就丟 SchemeValidationError，沒問題什麼都不回。
FurnitureGate = Callable[[Scheme], None]


def validated_scheme(document: object) -> Scheme:
    try:
        return scheme_from_document(document)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            message = " ".join(str(error["msg"]).removeprefix("Value error, ").split())
            if error.get("input") is None and error["type"] not in ("missing", "wall_input"):
                message = "必填"
            path = ".".join(map(str, error["loc"]))
            if not path:
                path = "scheme_id" if message.startswith("scheme_id") else "scheme"
            problems.append(SchemeProblem(path, message))
        raise SchemeValidationError(tuple(problems)) from exc


def check_inside_plan(scheme: Scheme) -> None:
    """喇叭與每個座位都要在平面圍出來的房間裡（外框裡、被切掉的角上不算）。

    跟長方形一樣收閉區間：貼在牆上算在裡面，斜牆換座標的進位誤差用平面的長度容差吸收
    （搜尋的限制檢查用同一個帶號距離，判合法的這裡一定收）。
    """
    plan = scheme.scene.plan
    if plan is None:
        return
    room = scheme.scene.room_m
    walls, frame = plan.plan_walls(room), plan.frame(room)
    limits = plan_limits()
    points = {f"speakers.{name}": (point.x, point.y) for name, point in scheme.speakers.items()}
    points.update({f"receiver_set.{point.receiver_id}": (point.position_m[0], point.position_m[1])
                   for point in scheme.receiver_set.points})
    problems = tuple(SchemeProblem(path, "在房間平面外（外框裡被切掉或推進去的那一塊）")
                     for path, xy in points.items() if walls.inside_distance(frame.to_plan(xy), limits) < -limits.tolerance_m)
    if problems:
        raise SchemeValidationError(problems)


def checked_inputs(document: object, *, capabilities: CapabilityTable,
                   directivity: DirectivityDefaults, furniture_gate: FurnitureGate, allow_plan: bool = False,
                   ) -> tuple[Scheme, dict[tuple[str, str],
                                           tuple[dict[str, object], report_input.ReportInput]]]:
    """驗方案和每一對輸入；失敗時同一種欄位路徑訊息。

    非長方形房間（``scene.plan``）只有低頻有限元素、單一方案入口與第三階段（建替身、搜尋、終點，#1403 第四刀 e3）
    算得了，那幾路傳 ``allow_plan=True`` 或走 :func:`~aosr.reporting.validation.checked_scheme_inputs`；其餘每一路
    （模態解析解等）都只會算長方形，在這裡擋下，不讓它們把外框當成房間算出一個看起來正常的數字。
    ``furniture_gate`` 是家具擺放關，在平面之後、逐對輸入之前呼叫（見檔頭）。
    """
    scheme = validated_scheme(document)
    if effective_plan(scheme.scene.plan, scheme.scene.room_m) is not None:
        if not allow_plan:
            raise SchemeValidationError((SchemeProblem(
                "scene.plan", "非長方形房間目前只接第一階段的低頻有限元素，這一路還只會算長方形"),))
        check_inside_plan(scheme)
    if scheme.furniture is not None or scheme.speaker_setup is not None or scheme.side_panels is not None:
        furniture_gate(scheme)
    model = ({"kind": "omnidirectional"} if scheme.source_model == "omnidirectional"
             else default_source_model(Point(*scheme.receiver_set.primary.position_m),
                                       directivity).model_dump(mode="json"))
    receivers = {point.receiver_id: Point(*point.position_m)
                 for point in scheme.receiver_set.points}
    documents: dict[tuple[str, str], tuple[dict[str, object], report_input.ReportInput]] = {}
    problems: list[SchemeProblem] = []
    for speaker_id, receiver_id, _ in expected_pairs(scheme):
        pair = pair_input_document(scheme, scheme.speakers[speaker_id],
                                   receivers[receiver_id], model)
        try:
            inputs = report_input.load_input_document(pair, capabilities, directivity)
        except report_validation.ReportInputError as exc:
            for field, message, pair_specific in exc.issues:
                path = (f"pairs.{speaker_id}.{receiver_id}.{field}" if pair_specific
                        else f"scene.{field}" if field else "scene")
                problem = SchemeProblem(path, message)
                if pair_specific or problem not in problems:
                    problems.append(problem)
        else:
            documents[speaker_id, receiver_id] = (pair, inputs)
    if problems:
        raise SchemeValidationError(tuple(problems))
    fingerprints = {report_input.scene_fingerprint(item[1]) for item in documents.values()}
    if len(fingerprints) != 1:
        raise SchemeValidationError((SchemeProblem("scene", "方案各對報表的場景指紋不同"),))
    return scheme, documents
