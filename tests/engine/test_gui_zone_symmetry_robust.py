"""左右對稱配對的強健（#1468）：兩種合法輸入照實回「配不了、為什麼」，不讓整份 ``/api/zone-limits`` 回 500。

問題 1（#1213-3）：舊格式方案（``scene.impedance_pa_s_per_m_by_wall``，沒有 ``surface_zones_by_wall``）少寫一面牆時，
``_zones`` 讀 ``modes[wall]`` 丟 ``KeyError``；配對要在叫 ``_zones`` 之前先點名缺哪幾面，``_zones`` 自己也不丟例外。
問題 2（#1213-2）：合法的長區代號（超過 ``CutBox.id`` 的 64 字）拿去建切牆的框時丟 ``ValidationError``；試切那一步要攔下來、
講一句代號收不了的原因，其他結果照舊。

房間仍是 ``_zone_symmetry_room`` 那間自編房（5.0 × 4.0 × 2.7 m）。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_symmetry import Symmetry, pair_zones
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import NAME, Doc, searching, symmetry_document


def _check(first: str, second: str) -> str | None:
    """假的設定檢查：位置對上的那一對一律照過（回 None）。"""
    return None


def _old_format_missing_yL() -> Doc:
    """舊格式方案：只有五面牆的固定阻抗（缺 ``yL``），``Scheme`` 收得下、``_zones`` 卻會讀不到 ``modes["yL"]``。"""
    document = symmetry_document({})
    scene = cast(Doc, document["scene"])
    assert "surface_zones_by_wall" in scene
    del scene["surface_zones_by_wall"]
    scene["impedance_pa_s_per_m_by_wall"] = {wall: 71500.0 for wall in ("floor", "ceiling", "x0", "xL", "y0")}
    return document


def test_a_legacy_scheme_missing_one_wall_pairs_nothing_instead_of_key_error() -> None:
    """問題 1（#1213-3）：舊格式少一面牆時，配對先點名缺哪幾面（``reason`` 裡有 ``yL``）、``searched`` 空、``alone`` 為 0；
    對稱開與關兩種設計設定都不丟 ``KeyError``。"""
    document = _old_format_missing_yL()
    scheme = Scheme.model_validate(document)  # 草稿收得下才往下比；收不下就停在這一行
    words = wall_words(scheme)
    on = pair_zones(scheme, DesignSettings.model_validate(searching({})), _check)
    assert on.enabled is True and on.reason is not None and words["yL"] in on.reason and "yL" not in on.reason
    assert on.searched == () and on.alone == 0 and on.pairs == () and on.missed == ()
    off = pair_zones(scheme, DesignSettings.model_validate(searching({}, left_right_symmetry="off")), _check)
    assert off.enabled is False and off.reason is not None and words["yL"] in off.reason and "yL" not in off.reason
    assert off.searched == () and off.alone == 0


def test_the_limits_route_answers_200_for_a_legacy_scheme_missing_one_wall(tmp_path: Path) -> None:
    """問題 1（#1213-3）網頁那條路：同一份舊格式草稿送 ``/api/zone-limits``，回 200、不對稱的 ``reason`` 裡有 ``yL``。"""
    document = _old_format_missing_yL()
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/zone-limits", json={"scheme": document, "design": searching({})})
    assert response.status_code == 200, response.text
    found = response.json()["symmetry"]
    words = wall_words(Scheme.model_validate(document))
    assert found["available"] is True and found["enabled"] is True
    assert words["yL"] in found["reason"] and "yL" not in found["reason"] and found["searched"] == []


_LONG_ID = "a" * 65


def test_a_zone_id_the_cut_tool_rejects_is_said_plainly_instead_of_validation_error() -> None:
    """問題 2（#1213-2）：``x0`` 兩區高度相同、接近鏡像，第二區代號 65 個 ``a``。試切建議建 ``CutBox`` 收不了這個代號，
    不丟 ``ValidationError``，那一對列進 ``missed``、講得出「代號」那一句；不影響整份結果算得出來。"""
    cuts: dict[str, list[tuple[str, tuple[float, float], tuple[float, float]]]] = {
        "x0": [("a", (0.4, 1.5), (0.3, 2.2)), (_LONG_ID, (2.5, 3.4), (0.3, 2.2))],
    }
    scheme = Scheme.model_validate(symmetry_document(cuts))
    design = DesignSettings.model_validate(searching({"x0": ["a", _LONG_ID]}))
    found = pair_zones(scheme, design, _check)
    assert found.enabled is True and found.pairs == () and found.alone == 2
    missed = [(item.first, item.second, item.kind) for item in found.missed]
    assert missed == [("x0@a", f"x0@{_LONG_ID}", "position")]
    detail = found.missed[0].detail
    assert "代號" in detail
    assert "房間方案輸入" in detail
    assert found.missed[0].cuts == ()


def test_the_limits_route_answers_200_for_a_long_zone_id(tmp_path: Path) -> None:
    """問題 2（#1213-2）網頁那條路：長代號草稿送 ``/api/zone-limits`` 回 200，``missed`` 講得出「代號」。"""
    cuts = {"x0": [("a", (0.4, 1.5), (0.3, 2.2)), (_LONG_ID, (2.5, 3.4), (0.3, 2.2))]}
    document = symmetry_document(cuts)
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/zone-limits", json={"scheme": document, "design": searching({"x0": ["a", _LONG_ID]})})
    assert response.status_code == 200, response.text
    found = response.json()["symmetry"]
    assert found["available"] is True and found["pairs"] == []
    assert [item["kind"] for item in found["missed"]] == ["position"]
    assert "代號" in found["missed"][0]["detail"]
    assert "房間方案輸入" in found["missed"][0]["detail"]
