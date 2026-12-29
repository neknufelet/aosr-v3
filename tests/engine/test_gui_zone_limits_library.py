"""分區限制檢查讀材料庫的三件事（#1468 補審 #1216 第 2、4 條、#1247 第 3 條）。

材料與方案都是考卷自己編的（``test_gui_vpr_reference`` 那一套：前牆切兩塊、a 那一塊最佳化材料）。
- 有一區寫了准用清單、材料庫讀不進來：限制檢查不能回「通過」（開跑那邊同一份輸入會拒收）；沒寫清單的搜尋區也一樣
  （#1468 分區線審查 M3）。
- 一次限制檢查（含開跑會拒收的那幾句）只讀一次材料庫：深度與「鋼板直接貼在棉上」判同一份。
- 清單裡有背後要接原牆的構造：分區頁當場紅、句子跟開跑拒收那一句一樣。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import DepthTargets, zone_limit_routes
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME, symmetry_document
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _jobs
from tests.engine.test_gui_vpr_reference import ENTRIES, HIT, SETTINGS, Doc, _client, _design, _limits

LISTED = ["glass_wool_48k", HIT, "none"]


def test_an_unreadable_library_is_not_reported_as_passing_when_a_zone_has_a_list(tmp_path: Path) -> None:
    """抓讀失敗當沒有（補審 #1216 第 2 條）：材料庫壞掉、一區寫了清單、不設上限也不寫範圍，修前回 ``red=0``。"""
    path = user_library_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("這不是材料庫 [[[\n", encoding="utf-8")
    reply = _limits(_client(tmp_path), LISTED)
    assert reply["red"] == len(cast(list[str], reply["refusals"])) == 1, reply
    assert [row["code"] for row in cast(list[Doc], reply["design"])] == ["materials_unreadable"]


def test_an_unreadable_library_is_not_reported_as_passing_for_a_search_zone_without_a_list(tmp_path: Path) -> None:
    """抓只修一半（#1468 分區線審查 M3）：材料庫壞掉、一區交給搜尋但沒寫准用清單（照全部可調材料與不貼），不設上限也不寫範圍；
    開跑那邊（``GradientJobs.plan``）照樣拒收，修前限制檢查沒讀材料庫、回 ``red=0``。"""
    path = user_library_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("這不是材料庫 [[[\n", encoding="utf-8")
    design = DesignSettings.model_validate({"schema_version": "aosr.zone_design.v1", "scheme_id": NAME,
                                            "zones": {"x0": {"a": {"mode": "search"}}}})
    reply = _limits(_client(tmp_path), [], design.model_dump(mode="json"))
    try:
        _jobs(tmp_path, FakeLauncher()).plan(Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR})), design, GradientRequest())
    except PlanRefused:
        pass
    else:
        raise AssertionError("材料庫讀不進來，開跑應該拒收")
    assert reply["red"] == len(cast(list[str], reply["refusals"])) == 1, reply
    assert [row["code"] for row in cast(list[Doc], reply["design"])] == ["materials_unreadable"]


def test_one_limits_request_reads_the_library_once() -> None:
    """抓同一請求讀兩次（補審 #1216 第 4 條）：深度判法與開跑會拒收的那幾句各叫一次材料庫，中間材料庫改了就兩邊判不同版本。"""
    calls: list[int] = []

    def provider() -> DepthTargets:
        calls.append(1)
        return library_depth_targets(SETTINGS, ENTRIES)

    app = Starlette(routes=zone_limit_routes(None, provider))
    body = {"scheme": symmetry_document({"x0": FRONT_PAIR}), "design": _design(LISTED, max_depth_m=0.2).model_dump(mode="json")}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        reply = client.post("/api/zone-limits", json=body)
    assert reply.status_code == 200 and "reference_only" in reply.json(), reply.text
    assert calls == [1]


def test_a_construction_that_needs_the_zone_wall_is_red_on_the_zone_page_like_the_plan(tmp_path: Path) -> None:
    """抓前後端判準不一（補審 #1247 第 3 條）：清單裡有一筆背後接這一區原牆的構造，不設上限也不寫範圍；開跑立刻拒收，
    修前分區頁卻回 ``red=0``。分區頁要當場紅、句子跟開跑拒收那一句一樣；清單拿掉它就不紅。"""
    panel = construction("zone_wall", id="wall_panel", label="自編接牆面板")
    with _client(tmp_path) as client:
        assert client.put("/api/materials/wall_panel", json=panel).status_code == 200
        listed = _limits(client, ["glass_wool_48k", "wall_panel", "none"])
        plain = _limits(client, ["glass_wool_48k", "none"])
    scheme = Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR}))
    jobs = _jobs(tmp_path, FakeLauncher())
    try:
        jobs.plan(scheme, _design(["glass_wool_48k", "wall_panel", "none"]), GradientRequest())
    except PlanRefused as error:
        refused = str(error)
    else:
        raise AssertionError("開跑應該拒收背後接原牆的構造")
    assert plain["red"] == 0, plain
    assert listed["red"] == 1, json.dumps(listed, ensure_ascii=False)
    assert cast(list[str], listed["refusals"]) == [f"A-2：{refused}"], (listed["refusals"], refused)


def test_the_zone_wall_refusal_names_the_material_without_its_library_code(tmp_path: Path) -> None:
    """#1468 分區線審查 L3：背後接原牆那一句是給人看的，分區頁標紅與開跑拒收都只寫材料庫裡的名字「自編接牆面板」，
    不露材料代號 ``wall_panel``；修前兩句都寫成「材料「自編接牆面板」（wall_panel）…」。"""
    panel = construction("zone_wall", id="wall_panel", label="自編接牆面板")
    with _client(tmp_path) as client:
        assert client.put("/api/materials/wall_panel", json=panel).status_code == 200
        listed = _limits(client, ["glass_wool_48k", "wall_panel", "none"])
    scheme = Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR}))
    try:
        _jobs(tmp_path, FakeLauncher()).plan(scheme, _design(["glass_wool_48k", "wall_panel", "none"]), GradientRequest())
    except PlanRefused as error:
        refused = str(error)
    else:
        raise AssertionError("開跑應該拒收背後接原牆的構造")
    page = cast(list[str], listed["refusals"])[0]
    for words in (refused, page):
        assert "自編接牆面板" in words and "wall_panel" not in words, words
