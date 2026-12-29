"""門窗鎖（第 3 波）裡要真的走到舊流程開跑預覽的那幾題（#2208）：從 test_opening_phase3_lock.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from tests.engine._opening_cases import (
    GLASS,
    GYPSUM,
    PLAIN,
    WOOL,
    Doc,
    design,
    room,
    surface,
)
from tests.engine.test_opening_phase3_lock import (
    BEFORE,
    LOCKED,
    _saved_preview,
)
from tests.engine.test_opening_phase3_lock import client as client


def test_the_start_preview_refuses_a_saved_design_the_same_way(client: TestClient, tmp_path: Path) -> None:
    """從存檔走完整條網頁開跑預覽：使用者材料庫有一筆自己的材料，鎖照樣在，跟分區頁標紅同一句；沒寫清單的照樣開得了。"""
    document, locked = room(), design({"mode": "search", "allowed": [WOOL, "none"]})
    status, body = _saved_preview(tmp_path, document, locked)
    assert status == 400 and LOCKED in cast(str, body["error"]), body
    response = client.post("/api/zone-limits", json={"scheme": document, "design": locked})
    red, = (text for text in response.json()["refusals"] if LOCKED in text)
    # 兩頁叫這一區的名字不同（分區頁「A-2（門）」、開跑「前牆「a」」），後面那一句一樣。
    assert red.partition("：")[2] in cast(str, body["error"])
    status, body = _saved_preview(tmp_path, document, design({"mode": "search"}))
    assert status == 200, body


@pytest.mark.parametrize("wall", [surface(GYPSUM), PLAIN], ids=["builtin_wall", "unknown_wall"])
def test_the_start_preview_reads_the_saved_original_scheme_to_check_the_record(tmp_path: Path, wall: Doc) -> None:
    """原方案真的從存檔讀：同一個位置是玻璃，做法檔卻把現在的牆記成處置之前的門窗。"""
    before = room(surface(GLASS), scheme_id=BEFORE)
    good = design({"mode": "fixed", "opening": {"original": surface(GLASS)}}, original_scheme_id=BEFORE)
    status, body = _saved_preview(tmp_path, room(surface(GLASS)), good, before)
    assert status == 200, body
    status, body = _saved_preview(
        tmp_path, room(wall), design({"mode": "fixed", "opening": {"original": wall}}, original_scheme_id=BEFORE), before)
    assert status == 400 and "門窗" in cast(str, body["error"]), body
