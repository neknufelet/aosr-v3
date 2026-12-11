"""方案與逐對報表輸入共用的無求解驗證入口。"""
from __future__ import annotations

from aosr.physics import report_validation

from dataclasses import dataclass

from pydantic import ValidationError

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import FurnitureKind, contact_margin_m
from aosr.geometry.shoebox import Point, Room
from aosr.physics import report_io
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.physics.report_source import default_source_model
from aosr.reporting.furniture_layout import direct_blockers, furniture_boxes
from aosr.reporting.scheme import (ListenerPlacement, RoomPlan, Scheme, effective_plan, expected_pairs,
                                   pair_input_document, plan_limits, scheme_from_document)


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


def furniture_problems(scheme: Scheme) -> tuple[SchemeProblem, ...]:
    """方案與搜尋共用的擺放問題族，含喇叭高度；沒有家具仍須核落地高度。"""
    contact_rel = furniture_contact_rel(default_precision_contracts_path())
    heights = _speaker_height_problems(scheme, contact_rel=contact_rel)
    try:
        layout = furniture_boxes(scheme, contact_rel=contact_rel)
        blockers = direct_blockers(scheme, layout)
    except ValueError as exc:
        return heights + (SchemeProblem("furniture", str(exc)),)
    return heights + tuple(SchemeProblem(
        f"pairs.{speaker}.{receiver}", f"不符合擺位要求：喇叭 {speaker} 到座位 {receiver} 的直達路徑被家具 {'、'.join(ids)} 擋住")
        for (speaker, receiver), ids in blockers.items() if ids)


def _speaker_height_problems(scheme: Scheme, *, contact_rel: float) -> tuple[SchemeProblem, ...]:
    """施工單第 3 條的公式與主對話定稿訊息；數字 repr 原樣印，座標不覆寫。"""
    setup = scheme.speaker_setup
    if setup is None or setup.mount == "stand":
        return ()
    center = setup.cabinet.acoustic_center_above_bottom_m
    if setup.mount == "desk":
        table = next(item for item in scheme.furniture or ()
                     if item.kind in (FurnitureKind.COFFEE_TABLE, FurnitureKind.DESK))
        placement = table.placement
        if not isinstance(placement, ListenerPlacement):
            raise ValueError("桌面必須跟著主位")
        top = placement.bottom_height_m + table.height_m
        expected = top + center
        reason = f"桌面頂 {top!r} m＋聲學中心離箱底 {center!r} m＝{expected!r} m"
    else:
        expected = center
        reason = f"落地喇叭聲學中心離地 {center!r} m"
    room = scheme.scene.room_m
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz), contact_rel=contact_rel)
    return tuple(SchemeProblem(f"speakers.{speaker_id}.z",
                 f"喇叭 {speaker_id} 的高度 {point.z!r} m 跟擺法推出值不同：{reason}")
                 for speaker_id, point in scheme.speakers.items() if abs(point.z - expected) > margin)


def _checked_furniture(scheme: Scheme) -> None:
    """先查喇叭高度、家具擺放與直達。"""
    problems = furniture_problems(scheme)
    if problems:
        raise SchemeValidationError(problems)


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
                   directivity: DirectivityDefaults, allow_plan: bool = False,
                   ) -> tuple[Scheme, dict[tuple[str, str],
                                           tuple[dict[str, object], report_io.ReportInput]]]:
    """驗方案和每一對輸入；失敗時同一種欄位路徑訊息。

    非長方形房間（``scene.plan``）只有低頻有限元素、單一方案入口與第三階段（建替身、搜尋、終點，#1403 第四刀 e3）
    算得了，那幾路傳 ``allow_plan=True`` 或走 :func:`checked_scheme_inputs`；其餘每一路（模態解析解等）都只會
    算長方形，在這裡擋下，不讓它們把外框當成房間算出一個看起來正常的數字。
    """
    scheme = validated_scheme(document)
    if effective_plan(scheme.scene.plan, scheme.scene.room_m) is not None:
        if not allow_plan:
            raise SchemeValidationError((SchemeProblem(
                "scene.plan", "非長方形房間目前只接第一階段的低頻有限元素，這一路還只會算長方形"),))
        check_inside_plan(scheme)
    if scheme.furniture is not None or scheme.speaker_setup is not None:
        _checked_furniture(scheme)
    model = ({"kind": "omnidirectional"} if scheme.source_model == "omnidirectional"
             else default_source_model(Point(*scheme.receiver_set.primary.position_m),
                                       directivity).model_dump(mode="json"))
    receivers = {point.receiver_id: Point(*point.position_m)
                 for point in scheme.receiver_set.points}
    documents: dict[tuple[str, str], tuple[dict[str, object], report_io.ReportInput]] = {}
    problems: list[SchemeProblem] = []
    for speaker_id, receiver_id, _ in expected_pairs(scheme):
        pair = pair_input_document(scheme, scheme.speakers[speaker_id],
                                   receivers[receiver_id], model)
        try:
            inputs = report_io.load_input_document(pair, capabilities, directivity)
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
    fingerprints = {report_io.scene_fingerprint(item[1]) for item in documents.values()}
    if len(fingerprints) != 1:
        raise SchemeValidationError((SchemeProblem("scene", "方案各對報表的場景指紋不同"),))
    return scheme, documents


def checked_scheme_inputs(document: object, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
                          ) -> tuple[Scheme, dict[tuple[str, str], tuple[dict[str, object], report_io.ReportInput]]]:
    """單一方案入口（第二階段那一跑）的驗證：長方形照舊；非長方形房間（#1403）走房間殼那一路
    （家具與天雲要整件在平面裡，見 :func:`~aosr.reporting.furniture_layout.furniture_boxes`；牆面分區在方案那一層就擋了）。"""
    scheme, documents = checked_inputs(document, capabilities=capabilities, directivity=directivity, allow_plan=True)
    if effective_plan(scheme.scene.plan, scheme.scene.room_m) is not None:
        check_clear_of_shell(scheme)
    return scheme, documents


# 非長方形房間的反射那一路（房間殼鏡像法）要點離每一面（含地板天花）超過這個距離；搜尋預篩、建目錄與求解入口共用。
SHELL_CLEARANCE_M = 2.0 * SHELL_GEOMETRY_TOL_M


def shell_clearance_m(plan: RoomPlan, room: Room, point: tuple[float, float, float]) -> float:
    """點離平面圍出來的每一面牆、地板與天花最近的距離（在房間外是負的）；不大於 :data:`SHELL_CLEARANCE_M` 就是貼面。

    房間殼那一路要點離每一面超過 ``SHELL_GEOMETRY_TOL_M``。這裡用平面量、要離兩倍容差：平面換成房間殼的座標只差捨入
    （公尺級座標約 1e-15 m），這裡收了的點求解一定收。不在這裡建房間殼：有限元素身分的閉包會掃進這一支，房間殼那一路
    一進來，只改反射或晚期也會換有限元素身分（#1066）。
    """
    x, y, z = point
    inside = plan.plan_walls(room).inside_distance(plan.frame(room).to_plan((x, y)), plan_limits())
    return min(inside, z, room.Lz - z)


def check_clear_of_shell(scheme: Scheme) -> None:
    """非長方形房間的喇叭與每個座位都要離每一面超過 :data:`SHELL_CLEARANCE_M`（見 :func:`shell_clearance_m`）。

    :func:`check_inside_plan` 跟長方形一樣收閉區間（貼牆算在裡面），房間殼那一路卻不收貼面的點；
    單一方案入口與建搜尋目錄都在求解前擋（#1449 回頭審：建目錄放行貼地的測點，要到算原方案才失敗）。
    """
    plan = scheme.scene.plan
    assert plan is not None
    room = scheme.scene.room_m
    points = {f"speakers.{name}": point.as_tuple() for name, point in scheme.speakers.items()}
    points.update({f"receiver_set.{point.receiver_id}": (point.position_m[0], point.position_m[1], point.position_m[2])
                   for point in scheme.receiver_set.points})
    problems = tuple(SchemeProblem(path, "貼在牆、地板或天花上：非長方形房間的反射要點在房間裡面、不貼面")
                     for path, xyz in points.items() if shell_clearance_m(plan, room, xyz) <= SHELL_CLEARANCE_M)
    if problems:
        raise SchemeValidationError(problems)


def validate_scheme(document_or_scheme: object, *, capabilities: CapabilityTable,
                    directivity: DirectivityDefaults) -> tuple[SchemeProblem, ...]:
    """跟執行入口同路驗證，但不求解。"""
    try:
        checked_scheme_inputs(document_or_scheme, capabilities=capabilities,
                              directivity=directivity)
    except SchemeValidationError as exc:
        return exc.problems
    return ()
