"""#559 家具列與表頭輸出契約；無反射的家具仍在表頭、欄位四件事不漏。"""
from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from aosr.physics import report_io
from aosr.physics.report_io import PathRow, PathTableSection
from tests.engine.test_furniture_path_table import built_table


def furniture_row() -> dict[str, object]:
    # 獨立手定輸出範例；不拿被測 builder 製造驗證器的答案。
    return dict(order=1, wall_sequence=("furniture",), delay_s=1.5 / 343.0, distance_m=1.5,
        direction_vector=(-0.8, 0.0, -0.6), direction_angles={"azimuth_deg": 180.0, "elevation_deg": -36.86989764584402},
        departure_off_axis_deg=None, relative_direct_energy=(0.1, 0.2, 0.3),
        furniture_id="desk", furniture_face="top", reflection_point_m=(3.0, 2.0, 0.6))


def header(**changes: object) -> dict[str, object]:
    return dict(reflection_order_k=1, frequencies_hz=(125.0, 500.0, 2000.0), scattering_coefficient=(0.36, 0.36, 0.36),
        source_model_kind="omnidirectional", rows=(furniture_row(),), furniture_ids=("desk",),
        furniture_model="single_bounce_fresnel_edge_v2", blocked_wall_paths=(("floor",),), blocked_wall_path_loss_db=(6.0,),
        furniture_materials=({"furniture_id": "desk", "material": "wood", "unknown_bands_hz": (63.0, 8000.0)},),
    ) | changes


@pytest.mark.parametrize("face", ("top", "bottom", "+x", "-x", "+y", "-y"))
def test_valid_furniture_row_round_trips_with_structured_face(face: str) -> None:
    row = PathRow.model_validate(furniture_row() | {"furniture_face": face})
    assert row.wall_sequence == ("furniture",)
    assert row.furniture_face == face
    assert PathRow.model_validate_json(row.model_dump_json()) == row


@pytest.mark.parametrize("change", ({"order": 2}, {"wall_sequence": ("x0",)},
    {"wall_sequence": ("furniture", "x0")}, {"furniture_id": None}, {"furniture_face": None}, {"reflection_point_m": None},
    # 牆序混了 furniture 而三格全空：只認「== (furniture,)」的寫法會把它當牆面列放行。
    {"wall_sequence": ("furniture", "x0"), "furniture_id": None, "furniture_face": None, "reflection_point_m": None},
    {"wall_sequence": ("x0", "furniture"), "furniture_id": None, "furniture_face": None, "reflection_point_m": None}))
def test_furniture_row_rejects_invalid_shape(change: dict[str, object]) -> None:
    PathRow.model_validate(furniture_row())
    with pytest.raises(ValueError, match="家具|牆面"):
        PathRow.model_validate(furniture_row() | change)


@pytest.mark.parametrize("field,value", (("furniture_id", "desk"), ("furniture_face", "top"),
    ("reflection_point_m", (3.0, 2.0, 0.6))))
def test_wall_row_rejects_any_furniture_field(field: str, value: object) -> None:
    row = furniture_row() | {"wall_sequence": ("floor",), "furniture_id": None,
        "furniture_face": None, "reflection_point_m": None}
    PathRow.model_validate(row)
    with pytest.raises(ValueError, match="牆面"):
        PathRow.model_validate(row | {field: value})


def test_header_without_furniture_rejects_furniture_rows() -> None:
    PathTableSection.model_validate(header())
    with pytest.raises(ValueError, match="家具"):
        PathTableSection.model_validate(header(furniture_ids=None, furniture_model=None,
            blocked_wall_paths=None, blocked_wall_path_loss_db=None, furniture_materials=None))


@pytest.mark.parametrize("change", ({"furniture_ids": ("other",)}, {"furniture_ids": ("desk", "desk")},
    {"furniture_model": None}, {"furniture_materials": None}, {"blocked_wall_paths": None},
    {"rows": (furniture_row() | {"furniture_id": "other"},)},
    {"furniture_materials": ({"furniture_id": "other", "material": "wood", "unknown_bands_hz": ()},)}))
def test_header_rejects_mismatched_input_materials_or_row_ids(change: dict[str, object]) -> None:
    PathTableSection.model_validate(header())
    with pytest.raises(ValueError, match="家具"):
        PathTableSection.model_validate(header(**change))


def test_header_rejects_ids_out_of_order_even_when_materials_follow_them() -> None:
    # 代號與材質都逆序、列在清單內：只有「按代號排序」這一條擋得住。
    materials = ({"furniture_id": "glassdesk", "material": "glass", "unknown_bands_hz": (63.0, 125.0, 8000.0)},
                 {"furniture_id": "back", "material": "leather", "unknown_bands_hz": (63.0, 8000.0)})
    rows = (furniture_row() | {"furniture_id": "back"},)
    PathTableSection.model_validate(header(furniture_ids=("back", "glassdesk"), furniture_materials=materials[::-1], rows=rows))
    with pytest.raises(ValueError, match="排序"):
        PathTableSection.model_validate(header(furniture_ids=("glassdesk", "back"), furniture_materials=materials, rows=rows))


def test_header_rejects_repeated_ids_even_when_materials_repeat_them() -> None:
    # 代號與材質一起重複：只有「唯一」這一條擋得住。
    wood = {"furniture_id": "desk", "material": "wood", "unknown_bands_hz": (63.0, 8000.0)}
    with pytest.raises(ValueError, match="唯一"):
        PathTableSection.model_validate(header(furniture_ids=("desk", "desk"), furniture_materials=(wood, wood)))


@pytest.mark.parametrize("change", ({"furniture_model": "single_bounce_fresnel_edge_v2"}, {"blocked_wall_paths": ()},
    {"blocked_wall_path_loss_db": ()},
    {"furniture_materials": ({"furniture_id": "desk", "material": "wood", "unknown_bands_hz": (63.0, 8000.0)},)}))
def test_header_without_ids_rejects_any_furniture_metadata(change: dict[str, object]) -> None:
    empty = {"rows": (), "furniture_ids": None, "furniture_model": None, "blocked_wall_paths": None,
             "blocked_wall_path_loss_db": None, "furniture_materials": None}
    PathTableSection.model_validate(header(**empty))
    with pytest.raises(ValueError, match="表頭沒有家具時"):
        PathTableSection.model_validate(header(**(empty | change)))


def test_input_furniture_with_no_visible_reflections_stays_in_header() -> None:
    section = PathTableSection.model_validate(header(rows=()))
    assert section.furniture_ids == ("desk",)
    assert section.furniture_model == "single_bounce_fresnel_edge_v2"
    assert PathTableSection.model_validate_json(section.model_dump_json()) == section


def test_unfurnished_rows_and_header_omit_every_new_field() -> None:
    section = PathTableSection.model_validate(asdict(built_table(items=None)))
    payload = section.model_dump(mode="json")
    assert not {"furniture_ids", "furniture_model", "blocked_wall_paths", "blocked_wall_path_loss_db",
                "furniture_materials"} & payload.keys()
    for row in payload["rows"]:
        assert not {"furniture_id", "furniture_face", "reflection_point_m"} & row.keys()


def test_furniture_facts_include_material_unknown_bands_and_coordinate_basis() -> None:
    table = report_io.quantity_table()
    fields = {
        "path_table.rows.furniture_id", "path_table.rows.furniture_face", "path_table.rows.reflection_point_m",
        "path_table.furniture_ids", "path_table.furniture_model", "path_table.blocked_wall_paths", "path_table.blocked_wall_path_loss_db",
        "path_table.furniture_materials",
        "path_table.furniture_materials.furniture_id", "path_table.furniture_materials.material", "path_table.furniture_materials.unknown_bands_hz",
    }
    assert fields <= table.keys()
    for name in fields:
        assert all(table[name])
    assert table["path_table.rows.reflection_point_m"].unit == "m"
    assert "原點" in table["path_table.rows.reflection_point_m"].reference
    assert table["path_table.furniture_materials.unknown_bands_hz"].unit == "Hz"
    assert "相鄰頻帶延伸代算" in table["path_table.furniture_materials.unknown_bands_hz"].reference



def test_first_version_tables_without_losses_are_still_read() -> None:
    """第 1 版存檔（整條移除、沒有分貝那一格）照樣讀得回。"""
    section = PathTableSection.model_validate(header(furniture_model="single_bounce_finite_size_v1",
                                                     blocked_wall_path_loss_db=None))
    assert section.blocked_wall_path_loss_db is None
    assert "blocked_wall_path_loss_db" not in section.model_dump(mode="json")


@pytest.mark.parametrize("change", ({"blocked_wall_path_loss_db": None}, {"blocked_wall_path_loss_db": (6.0, 3.0)},
    {"blocked_wall_path_loss_db": ()}, {"furniture_model": "single_bounce_finite_size_v1"}))
def test_losses_match_the_blocked_paths_one_to_one_only_in_the_second_version(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="一條一個少掉的分貝"):
        PathTableSection.model_validate(header(**change))


@pytest.mark.parametrize("loss", (-3.0, -1e-9, math.nan, math.inf, -math.inf))
def test_second_version_rejects_negative_or_non_finite_losses(loss: float) -> None:
    """遮擋倍率夾在 0 到 1、只減不加：少掉的分貝不會是負的，也不會是 NaN 或無限大（PR #2002 審查）。"""
    # NaN 與無限大原本就被 pydantic 的有限數檢查擋下（訊息是英文）；負數是這次才補擋的。
    with pytest.raises(ValueError, match="少掉的分貝|finite number"):
        PathTableSection.model_validate(header(blocked_wall_path_loss_db=(loss,)))


def test_second_version_accepts_zero_loss() -> None:
    """控制組（新舊都綠）：倍率恰為 1 是 0 dB，照收。"""
    assert PathTableSection.model_validate(header(blocked_wall_path_loss_db=(0.0,))).blocked_wall_path_loss_db == (0.0,)
