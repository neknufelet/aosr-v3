"""鏡像放不下時給的修法要試到「牆邊多收＋靠軸一緣收」的組合（#1468 補審 #1275 第 3 條）。

考卷自編的假房間（``_zone_symmetry_room``）整組橫移 −0.05：前牆（x0，u 沿 y）寬 4 公尺、對稱軸在 1.95。在軸右邊畫
2.0～4.0（貼右牆），鏡像 −0.1～1.9 超出左牆 0.1；照差多少挪或收會剩窄條（差不到一個最小邊），多收一個最小邊又讓兩框
在軸兩邊只隔 0.1。修前伺服器回「試過挪和收都不行」、一個修法都沒有；其實靠牆一緣多收、靠軸一緣也收一點（2.05～3.7）
兩邊都切得出來。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_edit import zone_edit_routes
from tests.engine._zone_symmetry_room import Box, symmetry_document

V = [0.3, 2.4]


def test_a_box_too_close_to_both_the_wall_and_the_axis_still_gets_the_combined_repair(tmp_path: Path) -> None:
    document = symmetry_document(None, across_shift_m=-0.05)
    drawn = {"id": "z1", "u_m": [2.0, 4.0], "v_m": V}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        reply = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "boxes": [drawn],
                                                   "mirror": {"before": None, "after": drawn}}).json()
        repairs = cast(list[dict[str, object]], reply.get("repairs"))
        assert reply.get("refusal") == "超出牆面" and repairs, reply
        assert any(repair["u_m"] == pytest.approx([2.05, 3.7]) for repair in repairs), repairs
        for repair in repairs:
            box = {"id": "z1", "u_m": repair["u_m"], "v_m": repair["v_m"]}
            paired = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "boxes": [box],
                                                        "mirror": {"before": None, "after": box}}).json()
            assert paired.get("paired") == "x0@z2", (repair, paired)


@pytest.mark.parametrize(("existing", "shift", "span", "causes"), [
    # 新框 z1 排第三，挪到置中會撞到第二塊，收邊又會太小。
    ([("left", (0.0, 0.4), (0.3, 2.4)), ("z2", (0.7, 1.7), (0.3, 2.4))], 0.0, (1.95, 2.85),
     ("A-2、A-3：矩形重疊", "A-3：框的寬或高不到最小邊")),
    # 軸偏左，鏡像超出牆面，挪和收都會壓到第一塊。
    ([("z2", (0.0, 1.3), (0.3, 2.4))], -0.25, (3.0, 4.0), ("壓到 A-1",)),
])
def test_failed_mirror_repairs_name_the_blocks_on_the_elevation(
    existing: list[Box], shift: float, span: tuple[float, float], causes: tuple[str, ...],
) -> None:
    """轉向後 yL 是前牆。預覽和放開後都用立面圖的分塊號。"""
    document = symmetry_document({"yL": existing}, across_shift_m=shift, turned=True)
    drawn = {"id": "z1", "u_m": span, "v_m": V}
    boxes = [{"id": key, "u_m": u, "v_m": v} for key, u, v in existing] + [drawn]
    body = {"scheme": document, "wall": "yL", "boxes": boxes, "mirror": {"before": None, "after": drawn}}
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        preview = client.post("/api/zone-mirror-check", json=body).json()
        result = client.post("/api/zone-cut", json=body).json()
    assert preview["repairs"] == result["repairs"] == []
    for text in (preview["reason"], result["reason"], result["message"]):
        assert "試過挪和收都不行" in text
        for cause in causes:
            assert cause in text
        assert all(code not in text for code in ("yL", "z1", "z2"))
