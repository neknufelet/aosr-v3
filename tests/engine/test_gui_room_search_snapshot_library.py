"""搜房型快照與採用候選房共用使用者材料庫的回歸考卷。"""
from __future__ import annotations

from pydantic import TypeAdapter

from aosr.geometry.shoebox import Room
from aosr.gui.room_search import adopt_room, stage_one_snapshot
from aosr.materials.library import FixedEntry, LibraryEntry, builtin_entries, fixed_surface
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine.test_gui_room_search import _zoned_user_scheme


def test_custom_wall_panel_does_not_become_snapshot_or_adopted_blank_base() -> None:
    """自製剛背吸音板與普通空白並列時，快照和延長房間新空隙都取普通底材。"""
    panel: LibraryEntry = TypeAdapter(LibraryEntry).validate_python(SAMPLE_USER_ENTRIES[-1])
    assert isinstance(panel, FixedEntry)
    panel_surface = fixed_surface(panel).model_dump(mode="json")
    library = (*builtin_entries(), panel)
    user_doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    user_doc["scene"].pop("impedance_pa_s_per_m_by_wall", None)
    blank = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    user_doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "panel", "u_m": [0.0, 2.0], "v_m": [0.0, 3.0], "material": panel_surface},
        {"area": "rectangle", "id": "plain", "u_m": [2.0, 6.0], "v_m": [0.0, 3.0], "material": blank},
    ]
    user_doc["scene"]["surface_zones_by_wall"]["xL"] = [
        {"area": "whole_wall", "material": panel_surface},
    ]
    user = Scheme.model_validate(user_doc)
    assert user.scene.surface_zones_by_wall is not None
    snapshot = stage_one_snapshot(user, library=library)
    assert snapshot.scene.surface_zones_by_wall is not None
    assert snapshot.scene.surface_zones_by_wall["y0"][0].material.model_dump(mode="json") == blank

    longer = Room(6.5, snapshot.scene.room_m.Ly, snapshot.scene.room_m.Lz)
    projected = snapshot.model_copy(update={"scene": snapshot.scene.model_copy(update={"room_m": longer})})
    moved, short = refit_walls(projected, snapshot, plan_searched=False)
    assert short == 0.0
    candidate = Scheme.model_validate(moved.model_dump(mode="json"))
    adopted = adopt_room(user, candidate, library=library)
    assert adopted.scene.surface_zones_by_wall is not None
    grown = [zone for zone in adopted.scene.surface_zones_by_wall["y0"]
             if isinstance(zone, RectangleZone) and zone.u_m[1] > user.scene.room_m.Lx]
    assert grown
    assert all(zone.material.model_dump(mode="json") == blank for zone in grown)
