"""從範本開一間新的：六面的初始材質是一般硬牆面（老闆 11-30 定的預設），不帶參考範本測試用的 4ρc（1,646.4 帕·秒／公尺）。
開頁的預設表單（不帶 new）照舊讀範本，舊考卷拿它當固定答案；範本檔本身不改。"""
from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.materials.library import builtin_entries, fixed_surface

WALLS = {"x0", "xL", "y0", "yL", "floor", "ceiling"}


def _hard() -> object:
    entry, = [item for item in builtin_entries() if item.id == "hard_surface_average"]
    material = fixed_surface(entry)
    assert material is not None
    return material.model_dump(mode="json")


def test_a_new_room_from_the_reference_template_starts_on_hard_walls(tmp_path: Path) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        scene = client.get("/api/example", params={"template": "reference", "new": "1"}).json()["scheme"]["scene"]
        assert scene.get("impedance_pa_s_per_m_by_wall") is None
        zones = scene["surface_zones_by_wall"]
        assert set(zones) == WALLS
        assert all(entries == [{"area": "whole_wall", "material": _hard()}] for entries in zones.values())
        plain = client.get("/api/example").json()["scheme"]["scene"]
        assert set(plain["impedance_pa_s_per_m_by_wall"]) == WALLS
