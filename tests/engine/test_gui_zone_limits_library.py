"""分區限制檢查讀材料庫的三件事（#1468 補審 #1216 第 2、4 條、#1247 第 3 條）。

材料與方案都是考卷自己編的（``test_gui_vpr_reference`` 那一套：前牆切兩塊、a 那一塊最佳化材料）。
- 有一區寫了准用清單、材料庫讀不進來：限制檢查不能回「通過」（開跑那邊同一份輸入會拒收）。
- 一次限制檢查（含開跑會拒收的那幾句）只讀一次材料庫：深度與「鋼板直接貼在棉上」判同一份。
- 清單裡有背後要接原牆的構造：分區頁當場紅、句子跟開跑拒收那一句一樣。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from aosr.gui.material_editor import user_library_path
from tests.engine.test_gui_vpr_reference import HIT, Doc, _client, _limits

LISTED = ["glass_wool_48k", HIT, "none"]


def test_an_unreadable_library_is_not_reported_as_passing_when_a_zone_has_a_list(tmp_path: Path) -> None:
    """抓讀失敗當沒有（補審 #1216 第 2 條）：材料庫壞掉、一區寫了清單、不設上限也不寫範圍，修前回 ``red=0``。"""
    path = user_library_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("這不是材料庫 [[[\n", encoding="utf-8")
    reply = _limits(_client(tmp_path), LISTED)
    assert reply["red"] == len(cast(list[str], reply["refusals"])) == 1, reply
    assert [row["code"] for row in cast(list[Doc], reply["design"])] == ["materials_unreadable"]
