"""方案與逐對報表輸入共用的無求解驗證入口。

不看家具幾何的那幾關（方案格式、平面、逐對輸入、場景指紋）住 :mod:`aosr.reporting.scheme_inputs`（#2000），這裡照舊轉出同名；
家具擺放關（直達被擋、喇叭高度）住這一支，:func:`checked_inputs` 在原來的位置把它交進去，訊息與順序跟搬出以前一樣。
低頻有限元素分片的入口由呼叫端把 :func:`furniture_gate` 交進去，分片身分 ``fem-v1`` 才不收家具反射與路徑一族。
"""
from __future__ import annotations

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import FurnitureKind, contact_margin_m
from aosr.geometry.shoebox import Room
from aosr.physics import report_input
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.reporting import scheme_inputs
from aosr.reporting.furniture_layout import (
    PANEL_PAIR_NOTE, FurnitureLayout, direct_blockers, furniture_boxes, speaker_panel_clashes,
)
from aosr.scoring.scheme import ListenerPlacement, Scheme
from aosr.geometry.report_plan import RoomPlan, effective_plan, plan_limits
from aosr.reporting.scheme_inputs import (
    SchemeProblem as SchemeProblem,
    SchemeValidationError as SchemeValidationError,
    check_inside_plan as check_inside_plan,
    validated_scheme as validated_scheme,
)


def furniture_problems(scheme: Scheme) -> tuple[SchemeProblem, ...]:
    """方案與搜尋共用的擺放問題族，含喇叭高度；沒有家具仍須核落地高度。"""
    contact_rel = furniture_contact_rel(default_precision_contracts_path())
    heights = _speaker_height_problems(scheme, contact_rel=contact_rel)
    try:
        layout = furniture_boxes(scheme, contact_rel=contact_rel)
        blockers = direct_blockers(scheme, layout)
    except ValueError as exc:
        return heights + (SchemeProblem("furniture", str(exc)),)
    panels = {item.furniture_id for item in layout.furniture if item.box.kind == FurnitureKind.SIDE_PANEL}
    return heights + _cabinet_panel_problems(scheme, layout) + tuple(SchemeProblem(
        f"pairs.{speaker}.{receiver}", f"不符合擺位要求：喇叭 {speaker} 到座位 {receiver} 的直達路徑被{_blocker_names(ids, panels)}擋住"
        + (PANEL_PAIR_NOTE if panels.intersection(ids) else ""))
        for (speaker, receiver), ids in blockers.items() if ids)


def _cabinet_panel_problems(scheme: Scheme, layout: FurnitureLayout) -> tuple[SchemeProblem, ...]:
    """方案給了箱體尺寸又有固定側板時，箱體（放腳架另含腳架下方的空間）跟每片側板做真實盒對盒（#2013 第 1 輪審查 F2）。

    跟搜尋預篩同一份箱體盒與門檻（:func:`~aosr.reporting.furniture_layout.speaker_panel_clashes`）；
    沒給箱體尺寸只驗聲學中心點不在板內（:func:`~aosr.reporting.furniture_layout.furniture_boxes`），沒有側板的方案不走這裡。
    """
    setup = scheme.speaker_setup
    if scheme.side_panels is None or setup is None:
        return ()
    try:
        clashes = speaker_panel_clashes(scheme, layout, setup.cabinet)
    except ValueError as exc:
        return (SchemeProblem("speakers", str(exc)),)
    return tuple(SchemeProblem(
        f"speakers.{clash.speaker_id}.side_panels.{clash.panel_id}",
        f"喇叭 {clash.speaker_id} {'的箱體' if clash.part == 'cabinet' else '腳架下方的空間'}與側板 {clash.panel_id} "
        f"的間隙必須超過接觸界線{PANEL_PAIR_NOTE}") for clash in clashes)


def _blocker_names(ids: tuple[str, ...], panels: set[str]) -> str:
    """只有家具時照舊「家具 a、b 」；牽涉側板時逐件點名是家具還是側板。"""
    if not panels.intersection(ids):
        return f"家具 {'、'.join(ids)} "
    return "、".join(f"{'側板' if item in panels else '家具'} {item}" for item in ids) + " "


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


def furniture_gate(scheme: Scheme) -> None:
    """先查喇叭高度、家具擺放與直達；有問題丟 :class:`SchemeValidationError`，沒問題什麼都不回。"""
    problems = furniture_problems(scheme)
    if problems:
        raise SchemeValidationError(problems)


def checked_inputs(document: object, *, capabilities: CapabilityTable,
                   directivity: DirectivityDefaults, allow_plan: bool = False,
                   ) -> tuple[Scheme, dict[tuple[str, str],
                                           tuple[dict[str, object], report_input.ReportInput]]]:
    """驗方案和每一對輸入，含家具擺放關；規則與順序見 :func:`aosr.reporting.scheme_inputs.checked_inputs`。"""
    return scheme_inputs.checked_inputs(document, capabilities=capabilities, directivity=directivity,
                                        furniture_gate=furniture_gate, allow_plan=allow_plan)


def checked_scheme_inputs(document: object, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
                          ) -> tuple[Scheme, dict[tuple[str, str], tuple[dict[str, object], report_input.ReportInput]]]:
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
    （公尺級座標約 1e-15 m），這裡收了的點求解一定收。不在這裡建房間殼：當初（#1066）有限元素身分的閉包會掃進這一支，
    房間殼那一路一進來，只改反射或晚期也會換有限元素身分；#2000 起有限元素只收 :mod:`~aosr.reporting.scheme_inputs`，寫法照舊。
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
